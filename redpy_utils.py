# LICENSE
#
# This file is part of psysmon_redpy.
#
'''
Shared utilities, geometry/SCNL extraction, config materialization, JSON preset
I/O, ResultBag publishers, and bulk SQL EventCatalog exporters for psysmon_redpy.

NOTE: This module intentionally avoids top-level `redpy` imports so pSysmon's
GUI process (wxPython / WXAgg) is never affected by REDPy's matplotlib.use('agg').
'''

import configparser
import json
import logging
import os

import numpy as np
from obspy.core.utcdatetime import UTCDateTime
from scipy.fft import next_fast_len

import psysmon
import psysmon.core.result as psy_result

from psysmon_redpy.redpy_duration import (
    DURATION_FILTER_DEFAULTS,
    DURATION_PRESET_KEYS,
    normalize_duration_params,
)

logger = logging.getLogger(__name__)

# Default correlation window length [s] across TraceDisplay and RedpyDetectorNode.
DEFAULT_WINLEN_SEC = 10.0

# Complete set of valid REDPy v1.2.0 [Settings] keys and their default values.
# Mirrors redpy/config.py so config generation works without importing redpy
# in GUI contexts, while staying 100% compliant with redpy.Config._update_from_cfg().
REDPY_DEFAULTS = {
    # Name / Path
    'title': 'REDPy Catalog',
    'outputpath': './runs/',
    'groupname': 'default',
    'filename': './h5/redpytable.h5',
    # Data Source
    'server': 'file',
    'searchdir': './',
    'filepattern': '*',
    'preload': 0.0,
    # Sensor Metadata
    'nsta': 1,
    'station': 'STA1',
    'channel': 'EHZ',
    'network': 'XX',
    'location': '',
    'offset': '0',
    # Filtering
    'samprate': 100.0,
    'fmin': 1.0,
    'fmax': 10.0,
    # Frequency Index
    'filomin': 1.0,
    'filomax': 2.5,
    'fiupmin': 5.0,
    'fiupmax': 10.0,
    # Triggering
    'trigalg': 'classicstalta',
    'nstac': 1,
    'swin': 0.7,
    'lwin': 8.0,
    'trigon': 3.0,
    'trigoff': 2.0,
    # Quality Control
    'kurtwin': 5.0,
    'kurtmax': 80.0,
    'kurtfmax': 150.0,
    'oratiomax': 0.20,
    'telefi': -1.5,
    'teleok': 1,
    # Correlation
    'winlen': 1024,
    'cmin': 0.7,
    'ncor': 1,
    'use_nthcor': False,
    'corr_permit': 0.05,
    'corr_nrecent': 0,
    'corr_nyoungest': 0,
    'corr_nlargest': 0,
    # Run
    'minorph': 0.05,
    'maxorph': 7.0,
    'nsec': 3600,
    'max_famlen': 30000,
    'merge_ratio': 0.0,
    'always_verbose': False,
    # Timeline
    'plotformat': 'eqrate,fi,occurrence+occurrencefi,longevity',
    'bokehendtime': 'trigger',
    'timeline_vs': 'orphans',
    'minplot': 5,
    'mminplot': 0,
    'recplot': 14.0,
    'mrecplot': 30.0,
    'dybin': 1.0,
    'hrbin': 1.0,
    'mhrbin': 1.0,
    'occurbin': 1.0,
    'recbin': 1.0,
    'mrecbin': 1.0,
    'fixedheight': False,
    'fispanlow': -0.5,
    'fispanhigh': 0.5,
    'anotfile': '',
    # Family Plot
    'printsta': 0,
    'amplims': 'global',
    # Text Catalog
    'verbosecatalog': False,
    # External Catalog
    'checkcomcat': False,
    'datacenter': 'USGS',
    'stalats': '0.0',
    'stalons': '0.0',
    'serr': 5.0,
    'locdeg': 0.5,
    'regdeg': 2.0,
    'regmag': 2.5,
    'telemag': 4.5,
    'matchmax': 0,
}

# Keys that are transferred between TraceDisplay's RedpyTriggerView preset
# and RedpyDetectorNode (includes psysmon_redpy keys such as winlen_sec and
# adapter-only duration keys, which write_redpy_config() omits from .cfg).
TRIGGER_PRESET_KEYS = (
    'trigalg',
    'swin',
    'lwin',
    'trigon',
    'trigoff',
    'nstac',
    'winlen_sec',
    'samprate',
    'fmin',
    'fmax',
    'filomin',
    'filomax',
    'fiupmin',
    'fiupmax',
    'kurtwin',
    'kurtmax',
    'kurtfmax',
    'oratiomax',
    'telefi',
    'teleok',
) + DURATION_PRESET_KEYS

# Tag marker used to confirm an SQL EventCatalog is managed by psysmon_redpy.
REDPY_CATALOG_MARKER = '[psysmon_redpy]'


# ---------------------------------------------------------------------------
# Correlation Window & Native Sampling Rate Helpers
# ---------------------------------------------------------------------------

def winlen_sec_to_samples(winlen_sec, samprate, min_samples=64):
    ''' Convert correlation window length [s] to the smallest even PocketFFT
    fast length >= max(min_samples, round(winlen_sec * samprate)).

    Satisfies all upstream REDPy even-sample invariants (``irfft`` output
    length, ``start_sample = 1.5 * winlen``, family plot ``2 * winlen``) while
    delivering full mixed-radix PocketFFT speed and 0.0% duration distortion
    for standard seismic sampling rates and decimal durations.
    '''
    sr = float(samprate)
    if not np.isfinite(sr) or sr <= 0.0:
        raise ValueError(f"samprate must be a finite positive number, got {samprate!r}")
    wsec = float(winlen_sec)
    if not np.isfinite(wsec) or wsec <= 0.0:
        raise ValueError(f"winlen_sec must be a finite positive number, got {winlen_sec!r}")
    min_s = max(2, int(min_samples))
    if min_s % 2 != 0:
        min_s += 1
    raw = max(min_s, int(round(wsec * sr)))
    n = int(next_fast_len(raw, real=True))
    while n % 2 != 0:
        n = int(next_fast_len(n + 1, real=True))
    return max(min_s, n)


def detect_stream_samprate(stream, expected_scnls=None, log=None):
    ''' Detect the effective native sampling rate [Hz] from an ObsPy Stream.

    Restricts inspection to ``expected_scnls`` (sequence of ``(sta, cha, net, loc)``
    tuples from ``extract_channel_metadata``) when provided so unselected
    auxiliary/SOH traces cannot skew the rate. Snaps sub-1e-5 MiniSEED float
    jitter to exact integers and selects ``min(rates)`` with a warning on
    heterogeneous multi-rate streams.
    '''
    _log = log or logger
    if stream is None or len(stream) == 0:
        return None

    expected_set = None
    if expected_scnls:
        expected_set = {
            (
                str(net or '').strip() or 'XX',
                str(sta).strip(),
                normalize_location(loc),
                str(cha).strip(),
            )
            for (sta, cha, net, loc) in expected_scnls
        }

    rates = []
    for tr in stream:
        if tr.stats.npts < 2:
            continue
        if expected_set is not None:
            key = (
                str(tr.stats.network or '').strip() or 'XX',
                str(tr.stats.station).strip(),
                normalize_location(tr.stats.location),
                str(tr.stats.channel).strip(),
            )
            if key not in expected_set:
                continue
        sr = float(tr.stats.sampling_rate)
        if np.isfinite(sr) and sr > 0.0:
            if abs(sr - round(sr)) < 1e-5:
                sr = float(round(sr))
            rates.append(sr)

    if not rates:
        return None

    min_sr = min(rates)
    unique_rates = []
    for r in sorted(rates):
        if not unique_rates or not np.isclose(r, unique_rates[-1], rtol=1e-5, atol=1e-6):
            unique_rates.append(r)

    if len(unique_rates) > 1:
        _log.warning(
            "Heterogeneous stream sampling rates detected (%s Hz); "
            "REDPy HDF5 requires a uniform rate -> using lowest rate %.2f Hz.",
            ', '.join(f"{r:g}" for r in unique_rates),
            min_sr,
        )
    return float(min_sr)


# ---------------------------------------------------------------------------
# GUI Preferences Dialog Helper
# ---------------------------------------------------------------------------

def show_node_preferences(pref_manager, title='Preferences', size=(620, 720)):
    ''' Open the standard pSysmon tabbed Listbook preference dialog. '''
    if not psysmon.wx_available:
        return None
    import psysmon.gui.dialog.pref_listbook as psy_lb

    dlg = psy_lb.ListbookPrefDialog(
        preferences=pref_manager,
        title=title,
        size=size,
    )
    result = dlg.ShowModal()
    dlg.Destroy()
    return result


# ---------------------------------------------------------------------------
# Directory & Path Management
# ---------------------------------------------------------------------------

def normalize_location(loc):
    ''' Normalize pSysmon / ObsPy location codes: None or "--" -> "". '''
    if loc is None:
        return ''
    loc_str = str(loc).strip()
    if loc_str == '--':
        return ''
    return loc_str


def get_redpy_dirs(base_dir):
    ''' Ensure and return standard directories for REDPy data and outputs.

    If ``base_dir`` already ends with ``redpy``, uses it directly;
    otherwise creates and uses ``<base_dir>/redpy``.
    '''
    norm_base = os.path.normpath(os.path.abspath(base_dir))
    if os.path.basename(norm_base) == 'redpy':
        redpy_base = norm_base
    else:
        redpy_base = os.path.join(norm_base, 'redpy')

    dirs = {
        'base': redpy_base,
        'h5': os.path.join(redpy_base, 'h5'),
        'runs': os.path.join(redpy_base, 'runs'),
        'log': os.path.join(redpy_base, 'log'),
    }
    for path in dirs.values():
        os.makedirs(path, exist_ok=True)
    return dirs


def _read_h5_from_cfg(cfg_path):
    ''' Read the ``filename`` entry from a REDPy .cfg file without importing redpy. '''
    parser = configparser.ConfigParser()
    try:
        parser.read(cfg_path, encoding='utf-8-sig')
        if parser.has_option('Settings', 'filename'):
            raw = parser.get('Settings', 'filename').strip()
            if os.path.isabs(raw):
                return raw
            return os.path.abspath(os.path.join(os.path.dirname(cfg_path), raw))
    except Exception:
        pass
    return None


def resolve_redpy_dir(input_path):
    ''' Resolve REDPy process directories and configuration from a user path.

    Accepts:
      1. Direct path to a ``.cfg`` file (e.g. ``.../redpy/redpy_settings.cfg``)
      2. Direct ``redpy`` folder containing ``redpy_settings.cfg`` or ``h5/``
      3. Looper process folder containing ``redpy/redpy_settings.cfg``
      4. ``h5`` subfolder inside ``redpy/``

    Returns
    -------
    tuple
        ``(proc_dir, redpy_dir, configfile, h5_file)`` — elements are ``None``
        if not found / invalid.
    '''
    if not input_path:
        return None, None, None, None

    input_path = os.path.abspath(str(input_path).strip())

    # Case 1: User selected a .cfg file directly
    if os.path.isfile(input_path) and input_path.endswith('.cfg'):
        redpy_dir = os.path.dirname(input_path)
        proc_dir = (
            os.path.dirname(redpy_dir)
            if os.path.basename(redpy_dir) == 'redpy'
            else redpy_dir
        )
        h5_file = _read_h5_from_cfg(input_path)
        return proc_dir, redpy_dir, input_path, h5_file

    if not os.path.isdir(input_path):
        return None, None, None, None

    # Case 2: User selected 'h5' subfolder
    if os.path.basename(input_path) == 'h5':
        redpy_dir = os.path.dirname(input_path)
        proc_dir = (
            os.path.dirname(redpy_dir)
            if os.path.basename(redpy_dir) == 'redpy'
            else redpy_dir
        )
    # Case 3: User selected 'redpy' folder
    elif os.path.basename(input_path) == 'redpy':
        redpy_dir = input_path
        proc_dir = os.path.dirname(input_path)
    # Case 4: User selected looper process folder containing 'redpy/'
    elif os.path.isdir(os.path.join(input_path, 'redpy')):
        proc_dir = input_path
        redpy_dir = os.path.join(input_path, 'redpy')
    else:
        proc_dir = input_path
        redpy_dir = input_path

    cfg_path = os.path.join(redpy_dir, 'redpy_settings.cfg')
    if not os.path.isfile(cfg_path):
        # Search for any .cfg file in redpy_dir
        cfgs = sorted(
            f for f in os.listdir(redpy_dir)
            if f.endswith('.cfg') and os.path.isfile(os.path.join(redpy_dir, f))
        )
        cfg_path = os.path.join(redpy_dir, cfgs[0]) if cfgs else None

    h5_file = _read_h5_from_cfg(cfg_path) if cfg_path else None
    if not h5_file or not os.path.isfile(h5_file):
        h5_dir = os.path.join(redpy_dir, 'h5')
        if os.path.isdir(h5_dir):
            h5s = sorted(f for f in os.listdir(h5_dir) if f.endswith('.h5'))
            if h5s:
                h5_file = os.path.join(h5_dir, h5s[0])

    return proc_dir, redpy_dir, cfg_path, h5_file


# ---------------------------------------------------------------------------
# Geometry Inventory & Virtual Array Centroid Extraction
# ---------------------------------------------------------------------------

def _collect_inventory_coords(project):
    ''' Build coordinate lookup maps:
      - ``coords_by_net_sta_loc``: exact ``{(net, sta, norm_loc): (lat, lon)}``
      - ``coords_by_net_sta``: station-level centroid ``{(net, sta): (lat, lon)}``
      - ``coords_by_sta``: station-name fallback centroid ``{sta: (lat, lon)}``

    Automatically computes arithmetic centroids for both multi-location arrays
    (e.g. ``AP231`` with locations ``A, B, C``) and suffix sub-arrays
    (e.g. ``AP232A, AP232B`` -> ``AP232``).
    '''
    coords_by_net_sta_loc = {}
    coords_by_net_sta = {}
    coords_by_sta = {}
    if not project or not getattr(project, 'geometry_inventory', None):
        return coords_by_net_sta_loc, coords_by_net_sta, coords_by_sta

    p_inv = project.geometry_inventory
    raw_stations = []
    if hasattr(p_inv, 'networks') and p_inv.networks:
        for net in p_inv.networks:
            net_code = getattr(net, 'name', '') or ''
            for sta in getattr(net, 'stations', []):
                raw_stations.append((net_code, sta))
    elif hasattr(p_inv, 'stations') and p_inv.stations:
        for sta in p_inv.stations:
            parent_net = getattr(sta, 'parent_network', None)
            net_code = getattr(parent_net, 'name', '') if parent_net else ''
            raw_stations.append((net_code, sta))

    sta_points_net = {}
    sta_points_name = {}
    array_groups = {}
    for net_code, sta in raw_stations:
        try:
            lon, lat = sta.get_lon_lat()
        except Exception:
            lon = getattr(sta, 'x', 0.0)
            lat = getattr(sta, 'y', 0.0)
        lat = float(lat) if lat is not None else 0.0
        lon = float(lon) if lon is not None else 0.0

        sta_name = getattr(sta, 'name', '')
        norm_loc = normalize_location(getattr(sta, 'location', ''))
        coords_by_net_sta_loc[(net_code, sta_name, norm_loc)] = (lat, lon)
        sta_points_net.setdefault((net_code, sta_name), []).append((lat, lon))
        sta_points_name.setdefault(sta_name, []).append((lat, lon))

        # Detect sub-array stations (e.g. AP231A -> AP231)
        if len(sta_name) >= 3 and sta_name[-1].isalpha() and sta_name[-2].isdigit():
            base_sta = sta_name[:-1]
            array_groups.setdefault((net_code, base_sta), []).append((lat, lon))

    # Station-level centroids (averages multi-location arrays like AP231 A/B/C)
    for (net_code, sta_name), pts in sta_points_net.items():
        coords_by_net_sta[(net_code, sta_name)] = (
            float(np.mean([p[0] for p in pts])),
            float(np.mean([p[1] for p in pts])),
        )
    for sta_name, pts in sta_points_name.items():
        coords_by_sta[sta_name] = (
            float(np.mean([p[0] for p in pts])),
            float(np.mean([p[1] for p in pts])),
        )

    # Populate virtual centroid coordinates where suffix base station isn't explicit
    for (net_code, base_sta), pts in array_groups.items():
        if (net_code, base_sta) not in coords_by_net_sta:
            avg_lat = float(np.mean([p[0] for p in pts]))
            avg_lon = float(np.mean([p[1] for p in pts]))
            coords_by_net_sta[(net_code, base_sta)] = (avg_lat, avg_lon)
            if base_sta not in coords_by_sta:
                coords_by_sta[base_sta] = (avg_lat, avg_lon)

    return coords_by_net_sta_loc, coords_by_net_sta, coords_by_sta


def extract_channel_metadata(project, channels=None, stream=None, station_order=None):
    ''' Extract deterministic ordered SCNL and coordinate lists for REDPy.

    Handles:
      - Normal looper ``channels`` (complete list even if a station has a gap)
      - Virtual stacked beams produced upstream by ``ArrayStackingNode``
        (automatically computing centroid coordinates from constituent geophones)
      - Standalone streams without ``channels`` (e.g., unit tests)
      - Optional ``station_order`` override (comma-separated station codes)

    Returns
    -------
    dict
        Keys: ``nsta``, ``station``, ``channel``, ``network``, ``location``,
        ``stalats``, ``stalons``, ``scnl_list``.
    '''
    coords_net_sta_loc, coords_net_sta, coords_sta = _collect_inventory_coords(project)

    # Extract SCNLs from looper channels if provided
    chan_entries = []
    if channels:
        seen = set()
        for ch in channels:
            scnl = getattr(ch, 'scnl', None)
            if scnl and len(scnl) == 4:
                sta, cha, net, loc = scnl
            else:
                parent_sta = getattr(ch, 'parent_station', None)
                sta = getattr(parent_sta, 'name', '') if parent_sta else ''
                cha = getattr(ch, 'name', '')
                net = getattr(parent_sta, 'network', '') if parent_sta else ''
                loc = getattr(parent_sta, 'location', '') if parent_sta else ''
            loc = normalize_location(loc)
            key = (str(sta), str(cha), str(net), loc)
            if key not in seen:
                seen.add(key)
                chan_entries.append(key)

    # Extract SCNLs present in the actual incoming stream
    stream_entries = []
    if stream and len(stream) > 0:
        seen = set()
        for tr in stream:
            sta = str(tr.stats.station)
            cha = str(tr.stats.channel)
            net = str(tr.stats.network or 'XX')
            loc = normalize_location(tr.stats.location)
            key = (sta, cha, net, loc)
            if key not in seen:
                seen.add(key)
                stream_entries.append(key)

    # Detect whether upstream ArrayStackingNode replaced constituent channels
    # with virtual stations (stations in stream that don't appear in channels).
    use_stream = False
    if not chan_entries and stream_entries:
        use_stream = True
    elif chan_entries and stream_entries:
        chan_stas = {e[0] for e in chan_entries}
        stream_stas = {e[0] for e in stream_entries}
        # If stream contains stations not in looper channels, or stream has
        # empty locations while channels all have non-empty sub-array locations
        if not stream_stas.issubset(chan_stas):
            use_stream = True
        else:
            chan_keys = set(chan_entries)
            stream_keys = set(stream_entries)
            if not stream_keys.issubset(chan_keys):
                use_stream = True

    entries = list(stream_entries) if use_stream else list(chan_entries)
    if not entries:
        raise ValueError(
            "Cannot determine station/channel metadata: both looper 'channels' "
            "and incoming 'stream' are empty."
        )

    # Deterministic default sort: (network, station, location, channel)
    entries.sort(key=lambda e: (e[2], e[0], e[3], e[1]))

    # Apply optional user station_order override (e.g., "HSR,SEP,YEL")
    if station_order and str(station_order).strip():
        order_list = [s.strip() for s in str(station_order).split(',') if s.strip()]
        rank = {sta: idx for idx, sta in enumerate(order_list)}
        entries.sort(key=lambda e: (rank.get(e[0], len(order_list)), e[2], e[0], e[3], e[1]))

    stations = [e[0] for e in entries]
    chan_names = [e[1] for e in entries]
    networks = [e[2] for e in entries]
    locations = [e[3] for e in entries]

    stalats = []
    stalons = []
    for sta, _cha, net, loc in entries:
        lat_lon = (
            coords_net_sta_loc.get((net, sta, loc))
            or coords_net_sta.get((net, sta))
            or coords_sta.get(sta)
            or (0.0, 0.0)
        )
        stalats.append(float(lat_lon[0]))
        stalons.append(float(lat_lon[1]))

    return {
        'nsta': len(entries),
        'station': stations,
        'channel': chan_names,
        'network': networks,
        'location': locations,
        'stalats': stalats,
        'stalons': stalons,
        'scnl_list': entries,
    }


# ---------------------------------------------------------------------------
# JSON Trigger Preset I/O (TraceDisplay <-> RedpyDetectorNode)
# ---------------------------------------------------------------------------

def save_trigger_preset(filepath, params):
    ''' Save visually optimized REDPy trigger/filter/QC parameters to JSON. '''
    payload = {}
    for key in TRIGGER_PRESET_KEYS:
        if key in params:
            val = params[key]
            if isinstance(val, float) and np.isfinite(val):
                val = round(val, 6)
            payload[key] = val
    parent_dir = os.path.dirname(os.path.abspath(filepath))
    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)
    with open(filepath, 'w', encoding='utf-8') as fp:
        json.dump(payload, fp, indent=2, sort_keys=True)
    return filepath


def load_trigger_preset(filepath):
    ''' Load a JSON trigger preset exported from TraceDisplay RedpyTriggerView. '''
    if not filepath or not os.path.isfile(filepath):
        raise FileNotFoundError(f"REDPy trigger preset file not found: {filepath}")
    with open(filepath, 'r', encoding='utf-8') as fp:
        raw = json.load(fp)
    if not isinstance(raw, dict):
        raise ValueError(f"Invalid REDPy trigger preset format in {filepath}: expected JSON object.")
    return {k: v for k, v in raw.items() if k in TRIGGER_PRESET_KEYS}


def resolve_duration_filter_params(
    pref_source=None,
    trigger_preset_file=None,
    log=None,
    preset_vals=None,
):
    ''' Resolve the 9 psysmon_redpy duration-filter parameters with precedence:
      1. ``DURATION_FILTER_DEFAULTS`` (all bounds 0.0 = disabled)
      2. ``pref_source`` (``PreferencesManager`` or ``dict``)
      3. Optional ``preset_vals`` or ``trigger_preset_file`` (.json from TraceDisplay)
    '''
    resolved = dict(DURATION_FILTER_DEFAULTS)
    if pref_source is not None:
        get_val = (
            pref_source.get_value
            if hasattr(pref_source, 'get_value')
            else pref_source.get
        )
        for key in DURATION_PRESET_KEYS:
            try:
                val = get_val(key)
            except Exception:
                val = None
            if val is not None:
                resolved[key] = val

    loaded_preset = preset_vals
    if loaded_preset is None and trigger_preset_file and str(trigger_preset_file).strip():
        preset_path = os.path.abspath(str(trigger_preset_file).strip())
        if os.path.isfile(preset_path):
            try:
                loaded_preset = load_trigger_preset(preset_path)
            except Exception as exc:
                if log is not None:
                    log.warning(
                        "Failed reading duration params from trigger preset %s: %s",
                        preset_path,
                        exc,
                    )
        elif log is not None:
            log.warning(
                "Configured trigger_preset_file does not exist and will be ignored: %s",
                preset_path,
            )

    if isinstance(loaded_preset, dict):
        for key in DURATION_PRESET_KEYS:
            if key in loaded_preset and loaded_preset[key] is not None:
                resolved[key] = loaded_preset[key]

    return normalize_duration_params(resolved)


# ---------------------------------------------------------------------------
# REDPy settings.cfg Materialization (5-Level Merge Precedence)
# ---------------------------------------------------------------------------

def _coerce_redpy_value(key, raw_value):
    ''' Coerce a value to match the expected type in REDPY_DEFAULTS. '''
    default = REDPY_DEFAULTS[key]
    if isinstance(default, bool):
        if isinstance(raw_value, bool):
            return raw_value
        return str(raw_value).strip().lower() in ('true', '1', 'yes', 'on')
    if isinstance(default, int):
        return int(round(float(raw_value)))
    if isinstance(default, float):
        return float(raw_value)
    return str(raw_value)


def write_redpy_config(
    pref_source,
    cfg_path,
    h5_path,
    runs_dir,
    groupname,
    channel_meta,
    base_config_file=None,
    trigger_preset_file=None,
    extra_overrides=None,
    detected_samprate=None,
    skip_redpy_filter=False,
    log=None,
):
    ''' Write a validated REDPy ``redpy_settings.cfg`` file to disk.

    Strict 5-level merge precedence (lowest -> highest):
      1. REDPy built-in defaults (``REDPY_DEFAULTS``)
      2. Optional ``base_config_file`` (.cfg template for advanced/niche keys)
      3. ``pref_source`` GUI preferences (``PreferencesManager`` or ``dict``)
      4. Optional ``trigger_preset_file`` (.json from TraceDisplay)
      5. Authoritative pSysmon-managed fields (paths, ``server``, geometry/SCNL)

    Sampling rate & correlation window resolution:
      - ``samprate == 0.0`` (default auto mode) resolves to ``detected_samprate``
        from the actual incoming data stream.
      - ``winlen_sec`` (default ``10.0 s``) converts dynamically via
        ``winlen_sec_to_samples(winlen_sec, eff_samprate)`` to an even PocketFFT
        fast length written strictly as integer ``winlen`` (``winlen_sec`` is
        never written into ``redpy_settings.cfg``).

    Guarantees:
      - Absolute paths for ``outputpath`` (with trailing ``os.sep`` to satisfy
        ``redpy/config.py:266`` raw string concatenation) and ``filename``.
      - Clamped & valid REDPy invariants (``nstac``, ``ncor``, ``teleok``,
        ``printsta``, strict ``< Nyquist``, and FI passband bounds).
    '''
    _log = log or logger
    get_val = (
        pref_source.get_value
        if hasattr(pref_source, 'get_value')
        else pref_source.get
    )

    # Level 1: REDPy defaults
    settings = dict(REDPY_DEFAULTS)

    # Level 2: Optional base_config_file (.cfg template)
    template_keys = []
    if base_config_file and str(base_config_file).strip():
        base_cfg_path = os.path.abspath(str(base_config_file).strip())
        if os.path.isfile(base_cfg_path):
            parser = configparser.ConfigParser(
                inline_comment_prefixes=('#', ';'),
                interpolation=None,
            )
            parser.read(base_cfg_path, encoding='utf-8-sig')
            if parser.has_section('Settings'):
                for key, raw_val in parser.items('Settings'):
                    if key in settings:
                        settings[key] = _coerce_redpy_value(key, raw_val)
                        template_keys.append(key)
                    else:
                        _log.warning(
                            "Ignoring unrecognized setting '%s' in base_config_file %s",
                            key,
                            base_cfg_path,
                        )
            _log.info(
                "Loaded %d base settings from template %s",
                len(template_keys),
                base_cfg_path,
            )
        else:
            _log.warning(
                "Configured base_config_file does not exist and will be ignored: %s",
                base_cfg_path,
            )

    # Level 3: GUI preferences from RedpyDetectorNode (samprate & winlen_sec
    # are resolved explicitly below so auto samprate=0.0 and dynamic winlen work cleanly)
    gui_keys = [
        'title', 'groupname', 'nsec', 'minorph', 'maxorph', 'max_famlen',
        'merge_ratio', 'fmin', 'fmax', 'filomin', 'filomax',
        'fiupmin', 'fiupmax', 'trigalg', 'nstac', 'swin', 'lwin', 'trigon',
        'trigoff', 'kurtwin', 'kurtmax', 'kurtfmax', 'oratiomax', 'telefi',
        'teleok', 'cmin', 'ncor', 'use_nthcor', 'corr_permit',
        'corr_nrecent', 'corr_nyoungest', 'corr_nlargest', 'printsta',
        'plotformat', 'minplot', 'recplot', 'dybin', 'hrbin', 'occurbin',
        'amplims', 'verbosecatalog',
    ]
    for key in gui_keys:
        val = get_val(key)
        if val is not None and (not isinstance(val, str) or val.strip() != '' or key == 'anotfile'):
            settings[key] = _coerce_redpy_value(key, val)

    # Map station_offsets preference -> REDPy 'offset'
    offsets_pref = get_val('station_offsets')
    if offsets_pref is not None and str(offsets_pref).strip() != '':
        settings['offset'] = str(offsets_pref).strip()

    # NOTE: GUI `verbose` is passed directly to Detector(..., verbose=verbose);
    # preserve `always_verbose` if explicitly configured in base_config_file.

    # Log which non-GUI niche keys were preserved from base_config_file
    preserved_template = sorted(set(template_keys) - set(gui_keys) - {
        'outputpath', 'filename', 'server', 'searchdir', 'filepattern',
        'preload', 'nsta', 'station', 'channel', 'network', 'location',
        'stalats', 'stalons', 'offset', 'samprate', 'winlen',
    })
    if preserved_template:
        _log.info(
            "Preserved advanced REDPy keys from base_config_file: %s",
            ', '.join(preserved_template),
        )

    # Level 4: Optional TraceDisplay JSON trigger preset
    preset_vals = {}
    preset_path = None
    cfg_applied = {}
    adapter_only = {}
    if trigger_preset_file and str(trigger_preset_file).strip():
        preset_path = os.path.abspath(str(trigger_preset_file).strip())
        if os.path.isfile(preset_path):
            preset_vals = load_trigger_preset(preset_path)
            for key, val in preset_vals.items():
                if key in ('samprate', 'winlen_sec'):
                    continue
                if key in settings:
                    settings[key] = _coerce_redpy_value(key, val)
                    cfg_applied[key] = settings[key]
                elif key in DURATION_PRESET_KEYS:
                    adapter_only[key] = val
        else:
            _log.warning(
                "Configured trigger_preset_file does not exist and will be ignored: %s",
                preset_path,
            )
            preset_path = None

    # Resolve effective sampling rate [Hz]: Preset -> GUI -> auto (detected_samprate)
    preset_sr = preset_vals.get('samprate')
    pref_sr = get_val('samprate')
    if preset_sr is not None:
        eff_sr = float(preset_sr)
    elif pref_sr is not None:
        eff_sr = float(pref_sr)
    else:
        eff_sr = 0.0

    if eff_sr <= 0.0:
        if detected_samprate is not None and np.isfinite(float(detected_samprate)) and float(detected_samprate) > 0.0:
            eff_sr = float(detected_samprate)
        else:
            raise ValueError(
                "Cannot resolve samprate=0.0 (auto native rate) without a valid "
                "detected_samprate from an input waveform stream."
            )
    settings['samprate'] = eff_sr
    if preset_sr is not None:
        cfg_applied['samprate'] = eff_sr

    # Resolve effective correlation window [s] -> even PocketFFT fast sample count
    preset_wsec = preset_vals.get('winlen_sec')
    pref_wsec = get_val('winlen_sec')
    if preset_wsec is not None:
        eff_winlen_sec = float(preset_wsec)
    elif pref_wsec is not None:
        eff_winlen_sec = float(pref_wsec)
    else:
        eff_winlen_sec = DEFAULT_WINLEN_SEC

    settings['winlen'] = winlen_sec_to_samples(eff_winlen_sec, eff_sr)
    if preset_wsec is not None:
        cfg_applied['winlen'] = (
            f"{settings['winlen']} ({settings['winlen'] / eff_sr:.2f}s "
            f"from winlen_sec={eff_winlen_sec:g}s)"
        )

    if preset_path is not None:
        if cfg_applied:
            _log.info(
                "Applied %d REDPy .cfg trigger/QC preset overrides from %s: %s",
                len(cfg_applied),
                preset_path,
                ', '.join(f"{k}={cfg_applied[k]}" for k in sorted(cfg_applied)),
            )
        if adapter_only:
            _log.info(
                "Loaded %d psysmon_redpy duration-filter preset keys (adapter-only, omitted from .cfg): %s",
                len(adapter_only),
                ', '.join(f"{k}={adapter_only[k]}" for k in sorted(adapter_only)),
            )

    # Optional programmatic overrides (e.g., from RedpyOutputNode timeline refresh)
    if extra_overrides:
        for key, val in extra_overrides.items():
            if key in settings and val is not None:
                settings[key] = _coerce_redpy_value(key, val)

    # Level 5: Authoritative pSysmon-managed paths & station geometry
    abs_runs_dir = os.path.join(os.path.abspath(runs_dir), '')  # guaranteed trailing os.sep!
    abs_h5_path = os.path.abspath(h5_path)
    abs_search_dir = os.path.join(os.path.dirname(os.path.abspath(cfg_path)), '')

    nsta = int(channel_meta['nsta'])
    settings['outputpath'] = abs_runs_dir
    settings['groupname'] = str(groupname).strip() or 'default'
    settings['filename'] = abs_h5_path
    settings['server'] = 'file'
    settings['searchdir'] = abs_search_dir
    settings['filepattern'] = '*'
    settings['preload'] = 0.0
    settings['nsta'] = nsta
    settings['station'] = ','.join(channel_meta['station'])
    settings['channel'] = ','.join(channel_meta['channel'])
    settings['network'] = ','.join(channel_meta['network'])
    settings['location'] = ','.join(channel_meta['location'])
    settings['stalats'] = ','.join(f"{lat:.6f}" for lat in channel_meta['stalats'])
    settings['stalons'] = ','.join(f"{lon:.6f}" for lon in channel_meta['stalons'])

    # Validate & clamp REDPy invariants (matching redpy/config.py _enforce())
    for key in ('nstac', 'ncor', 'teleok'):
        val = int(settings[key])
        if val > nsta:
            _log.warning(
                "REDPy parameter '%s' (%d) exceeds nsta (%d); clamping to %d.",
                key, val, nsta, nsta,
            )
            settings[key] = nsta
        elif val < 1:
            settings[key] = 1

    printsta = int(settings['printsta'])
    if printsta < 0 or printsta >= nsta:
        clamped = max(0, min(printsta, nsta - 1))
        _log.warning(
            "REDPy parameter 'printsta' (%d) outside [0, %d]; clamping to %d.",
            printsta, nsta - 1, clamped,
        )
        settings['printsta'] = clamped

    samprate = float(settings['samprate'])
    nyquist = samprate / 2.0
    if float(settings['fmax']) >= nyquist:
        new_fmax = nyquist * 0.95
        _log.warning(
            "REDPy 'fmax' (%.2f Hz) >= Nyquist (%.2f Hz); clamping to %.2f Hz.",
            settings['fmax'], nyquist, new_fmax,
        )
        settings['fmax'] = new_fmax
    if float(settings['fmin']) >= float(settings['fmax']):
        settings['fmin'] = max(0.01, float(settings['fmax']) * 0.1)
        _log.warning(
            "REDPy 'fmin' >= 'fmax'; adjusting fmin to %.3f Hz.",
            settings['fmin'],
        )

    # When REDPy's own bandpass is skipped, expand unused config fmin/fmax
    # (strictly < Nyquist) to encompass FI bands so upstream config._enforce()
    # does not clip high-rate FI bands tuned in TraceDisplay.
    if skip_redpy_filter:
        fi_vals = [float(settings[k]) for k in ('filomin', 'filomax', 'fiupmin', 'fiupmax')]
        fi_lo = min(fi_vals)
        fi_hi = max(fi_vals)
        max_safe = nyquist * 0.99
        if fi_hi > float(settings['fmax']):
            old_fmax = float(settings['fmax'])
            new_fmax = min(fi_hi, max_safe)
            if new_fmax > old_fmax:
                settings['fmax'] = new_fmax
                _log.info(
                    "skip_redpy_filter=True: expanded REDPy config fmax from %.2f Hz to %.2f Hz "
                    "to encompass FI bands without clipping.",
                    old_fmax, new_fmax,
                )
        if 0.0 < fi_lo < float(settings['fmin']):
            old_fmin = float(settings['fmin'])
            new_fmin = max(0.01, min(fi_lo, float(settings['fmax']) * 0.9))
            if new_fmin < old_fmin:
                settings['fmin'] = new_fmin
                _log.info(
                    "skip_redpy_filter=True: expanded REDPy config fmin from %.2f Hz to %.2f Hz "
                    "to encompass FI bands without clipping.",
                    old_fmin, new_fmin,
                )

    fmin = float(settings['fmin'])
    fmax = float(settings['fmax'])
    for key in ('filomin', 'filomax', 'fiupmin', 'fiupmax'):
        v = float(settings[key])
        if v < fmin or v > fmax:
            clamped = min(max(v, fmin), fmax)
            _log.warning(
                "REDPy FI bound '%s' (%.2f Hz) outside [%.2f, %.2f] Hz; clamping to %.2f Hz.",
                key, v, fmin, fmax, clamped,
            )
            settings[key] = clamped
    if settings['filomin'] >= settings['filomax']:
        settings['filomin'] = fmin
        settings['filomax'] = fmin + 0.3 * (fmax - fmin)
    if settings['fiupmin'] >= settings['fiupmax']:
        settings['fiupmin'] = fmin + 0.5 * (fmax - fmin)
        settings['fiupmax'] = fmax

    eff_win_sec = float(settings['winlen']) / samprate
    lo_s = int(float(settings['filomin']) * eff_win_sec)
    lo_e = int(float(settings['filomax']) * eff_win_sec)
    up_s = int(float(settings['fiupmin']) * eff_win_sec)
    up_e = int(float(settings['fiupmax']) * eff_win_sec)
    if lo_e <= lo_s or up_e <= up_s:
        _log.warning(
            "Resolved winlen=%d smp (%.2f s, df=%.3f Hz) has < 1 FFT bin in an FI band "
            "([%.2f, %.2f] Hz or [%.2f, %.2f] Hz); increase winlen_sec or widen FI bands.",
            settings['winlen'], eff_win_sec, 1.0 / eff_win_sec,
            settings['filomin'], settings['filomax'],
            settings['fiupmin'], settings['fiupmax'],
        )

    if settings['amplims'] not in ('global', 'family'):
        settings['amplims'] = 'global'

    # Validate station offsets count
    offset_str = str(settings['offset']).strip()
    if offset_str and offset_str != '0':
        parts = [p.strip() for p in offset_str.split(',') if p.strip()]
        if len(parts) != nsta:
            _log.warning(
                "station_offsets has %d values but nsta=%d; resetting offset to '0'.",
                len(parts), nsta,
            )
            settings['offset'] = '0'

    # Write INI file
    os.makedirs(os.path.dirname(os.path.abspath(cfg_path)), exist_ok=True)
    with open(cfg_path, 'w', encoding='utf-8') as fp:
        fp.write('[Settings]\n')
        for key, val in settings.items():
            fp.write(f'{key}={val}\n')

    return cfg_path, settings


# ---------------------------------------------------------------------------
# pSysmon ResultBag Exporter
# ---------------------------------------------------------------------------

def _rtable_aligned_times(detector):
    ''' Compute aligned UTCDateTime trigger times for all rows in rtable. '''
    import matplotlib.dates as mdates

    rtable = detector.get('rtable')
    if len(rtable) == 0:
        return []
    rtimes_mpl = detector.get('rtable', 'startTimeMPL')
    win_starts = detector.get('rtable', 'windowStart')
    samprate = float(detector.get('samprate'))
    aligned_mpl = rtimes_mpl + win_starts / (samprate * 86400.0)
    return [UTCDateTime(mdates.num2date(t)) for t in aligned_mpl]


def publish_redpy_results(
    detector,
    result_bag,
    origin_name='REDPy Detector',
    origin_resource=None,
    save_dir=None,
):
    ''' Export REDPy repeaters and family summaries as pSysmon ``TableResult`` CSVs.

    Safely skips empty tables (avoiding ``TableResult.filename`` crash on None
    timestamps) and optionally saves immediately when ``save_dir`` is provided
    (used by standalone ``CollectionNode``s).
    '''
    groupname = str(detector.get('groupname'))
    n_rep = len(detector.get('rtable'))
    n_fam = len(detector)

    if n_rep == 0 or n_fam == 0:
        logger.info(
            "psysmon_redpy: Skipping ResultBag TableResult export (repeaters=%d, families=%d).",
            n_rep, n_fam,
        )
        return []

    aligned_times = _rtable_aligned_times(detector)
    t_min = min(aligned_times)
    t_max = max(aligned_times)
    if t_max <= t_min:
        t_max = t_min + 1.0

    r_ids = detector.get('rtable', 'id')
    fi_arr = detector.get('rtable', 'FI')
    amp_arr = detector.get('rtable', 'windowAmp')
    printsta = int(detector.get('printsta'))

    with np.errstate(invalid='ignore'):
        fi_mean = np.nanmean(fi_arr, axis=1)

    created = []

    # 1. Repeaters TableResult
    rep_res = psy_result.TableResult(
        key_name='event_id',
        column_names=['trigger_time', 'family', 'is_core', 'fi', 'max_amp', 'rtable_id'],
        name='redpy_repeaters',
        start_time=t_min,
        end_time=t_max,
        origin_name=origin_name,
        origin_resource=origin_resource,
        sub_directory=('redpy', groupname),
    )

    # 2. Families Summary TableResult
    fam_res = psy_result.TableResult(
        key_name='family_id',
        column_names=['family', 'n_members', 'core_time', 'start_time', 'longevity_days', 'mean_fi'],
        name='redpy_families',
        start_time=t_min,
        end_time=t_max,
        origin_name=origin_name,
        origin_resource=origin_resource,
        sub_directory=('redpy', groupname),
    )

    import matplotlib.dates as mdates

    for fnum in range(n_fam):
        members = detector.get_members(fnum)
        core_idx = int(detector.get('ftable', 'core', fnum))
        fam_start_mpl = float(detector.get('ftable', 'startTime', fnum))
        fam_longevity = float(detector.get('ftable', 'longevity', fnum))
        fam_fi = float(np.nanmean(fi_mean[members])) if len(members) > 0 else float('nan')

        fam_res.add_row(
            key=f'fam_{fnum:05d}',
            family=int(fnum),
            n_members=int(len(members)),
            core_time=aligned_times[core_idx].isoformat(),
            start_time=UTCDateTime(mdates.num2date(fam_start_mpl)).isoformat(),
            longevity_days=fam_longevity,
            mean_fi=fam_fi,
        )

        # Sort members chronologically (tie-broken by rtable_id) for clean deterministic CSV output
        member_order = sorted(
            members,
            key=lambda idx: (aligned_times[int(idx)].timestamp, int(r_ids[int(idx)])),
        )
        for m_idx in member_order:
            m_idx = int(m_idx)
            rid = int(r_ids[m_idx])
            amp_val = float(amp_arr[m_idx, printsta]) if amp_arr.ndim == 2 else float(amp_arr[m_idx])
            rep_res.add_row(
                key=f'fam{fnum}_id{rid}',
                trigger_time=aligned_times[m_idx].isoformat(),
                family=int(fnum),
                is_core=bool(m_idx == core_idx),
                fi=float(fi_mean[m_idx]),
                max_amp=amp_val,
                rtable_id=rid,
            )

    result_bag.add(rep_res)
    result_bag.add(fam_res)
    created.extend([rep_res, fam_res])

    if save_dir:
        for res in created:
            res.base_output_dir = save_dir
            res.save()

    return created


# ---------------------------------------------------------------------------
# Dedicated pSysmon SQL EventCatalog Integration (Existing Tables)
# ---------------------------------------------------------------------------

def export_to_psysmon_event_catalog(
    detector,
    project,
    catalog_name='',
    export_mode='replace_catalog',
    include_orphans=False,
    log=None,
):
    ''' Bulk-export REDPy repeaters (and optionally orphans) into a dedicated
    catalog inside pSysmon's existing ``event_catalog`` / ``event`` SQL tables.

    Safety & Seamlessness Guarantees:
      - Never creates custom SQL tables or mutates ``.ppr`` schema versions.
      - Uses ``Catalog.write_to_database(..., bulk_insert=True)`` for speed.
      - Inserts events grouped by family (``fam 0 .. fam N-1``) in contiguous
        ``db_id`` blocks, sorted strictly chronologically within each family
        (tie-broken by ``rtable_id``), followed optionally by orphans sorted
        chronologically (tie-broken by ``otable_id``).
      - Sets ``end_time = start_time + max(1.01, winlen / samprate)`` so events
        always pass ``EventLooper``'s hardcoded ``min_event_length=1`` s filter.
      - Zero-pads family tags (``fam_00001``) to prevent SQL ``LIKE '%tag%'``
        substring collisions between ``fam_1`` and ``fam_10``.
      - Writes concise family/core/FI summary into ``description`` (which
        ``Event.from_db_event`` loads and ``TraceDisplay`` displays directly).
      - In ``replace_catalog`` mode, refuses to overwrite any catalog not marked
        with ``author_uri == 'redpy'`` or ``[psysmon_redpy]`` in its description.
    '''
    _log = log or logger
    if project is None or not hasattr(project, 'getDbSession') or not getattr(project, 'dbTables', None):
        _log.warning(
            "psysmon_redpy: Cannot export to pSysmon EventCatalog (no active project database)."
        )
        return 0

    if 'event_catalog' not in project.dbTables or 'event' not in project.dbTables:
        _log.warning(
            "psysmon_redpy: Project database does not expose 'event_catalog'/'event' tables."
        )
        return 0

    import matplotlib.dates as mdates
    import psysmon.packages.event.core as event_core

    groupname = str(detector.get('groupname'))
    title = str(detector.get('title'))
    cat_name = str(catalog_name or '').strip() or f'redpy_{groupname}'

    samprate = float(detector.get('samprate'))
    winlen = int(detector.get('winlen'))
    # Ensure strictly >= 1.01 s so EventLooper's min_event_length=1 never skips events
    event_duration = max(1.01, float(winlen) / samprate)
    printsta = int(detector.get('printsta'))

    agency_uri = None
    if getattr(project, 'activeUser', None) is not None:
        agency_uri = getattr(project.activeUser, 'agency_uri', None)

    # Check if catalog already exists in DB
    db_cat_orm = project.dbTables['event_catalog']
    db_ev_orm = project.dbTables['event']
    existing_public_ids = set()

    db_session = project.getDbSession()
    try:
        db_cat = db_session.query(db_cat_orm).filter(db_cat_orm.name == cat_name).first()
        if db_cat is not None:
            is_redpy_managed = (
                (db_cat.author_uri == 'redpy')
                or (REDPY_CATALOG_MARKER in (db_cat.description or ''))
            )
            if export_mode == 'replace_catalog':
                if not is_redpy_managed:
                    _log.error(
                        "Refusing to replace existing non-REDPy EventCatalog '%s' "
                        "(author_uri='%s'). Choose a dedicated catalog name or "
                        "use 'append_new' mode.",
                        cat_name, db_cat.author_uri,
                    )
                    return 0
                deleted_count = (
                    db_session.query(db_ev_orm)
                    .filter(db_ev_orm.ev_catalog_id == db_cat.id)
                    .delete(synchronize_session=False)
                )
                db_session.commit()
                _log.info(
                    "Cleared %d previous events from REDPy catalog '%s' before refresh.",
                    deleted_count, cat_name,
                )
            else:
                rows = (
                    db_session.query(db_ev_orm.public_id)
                    .filter(db_ev_orm.ev_catalog_id == db_cat.id)
                    .all()
                )
                existing_public_ids = {r[0] for r in rows if r[0]}

            catalog = event_core.Catalog(
                name=db_cat.name,
                db_id=db_cat.id,
                description=f"{REDPY_CATALOG_MARKER} REDPy catalog ({title}, group={groupname})",
                agency_uri=db_cat.agency_uri or agency_uri,
                author_uri=db_cat.author_uri or 'redpy',
            )
        else:
            catalog = event_core.Catalog(
                name=cat_name,
                description=f"{REDPY_CATALOG_MARKER} REDPy catalog ({title}, group={groupname})",
                agency_uri=agency_uri,
                author_uri='redpy',
            )
    finally:
        db_session.close()

    # Build Event instances for repeaters
    events_to_add = []
    n_fam = len(detector)
    if n_fam > 0 and len(detector.get('rtable')) > 0:
        aligned_times = _rtable_aligned_times(detector)
        r_ids = detector.get('rtable', 'id')
        fi_arr = detector.get('rtable', 'FI')
        amp_arr = detector.get('rtable', 'windowAmp')
        with np.errstate(invalid='ignore'):
            fi_mean = np.nanmean(fi_arr, axis=1)

        for fnum in range(n_fam):
            members = detector.get_members(fnum)
            n_mem = len(members)
            core_idx = int(detector.get('ftable', 'core', fnum))
            fam_tag = f'fam_{fnum:05d}'
            member_order = sorted(
                members,
                key=lambda idx: (aligned_times[int(idx)].timestamp, int(r_ids[int(idx)])),
            )

            for m_idx in member_order:
                m_idx = int(m_idx)
                rid = int(r_ids[m_idx])
                pub_id = f'redpy:{groupname}:fam{fnum}:id{rid}'
                if pub_id in existing_public_ids:
                    continue
                is_core = (m_idx == core_idx)
                role = 'core' if is_core else 'repeater'
                t_start = aligned_times[m_idx]
                t_end = t_start + event_duration
                fi_val = float(fi_mean[m_idx])
                fi_str = f'{fi_val:.2f}' if np.isfinite(fi_val) else 'nan'
                amp_val = float(amp_arr[m_idx, printsta]) if amp_arr.ndim == 2 else float(amp_arr[m_idx])

                ev = event_core.Event(
                    start_time=t_start,
                    end_time=t_end,
                    public_id=pub_id,
                    description=f'REDPy fam {fnum} ({role}, N={n_mem}, FI={fi_str})',
                    comment=f'group={groupname}, rtable_id={rid}, amp={amp_val:.2f}',
                    tags=['redpy', fam_tag, role],
                    agency_uri=agency_uri,
                    author_uri='redpy',
                )
                events_to_add.append(ev)

    # Optionally include current orphans
    if include_orphans and len(detector.get('otable')) > 0:
        o_ids = detector.get('otable', 'id')
        o_times_mpl = detector.get('otable', 'startTimeMPL')
        o_fi_arr = detector.get('otable', 'FI')
        ptrig = float(detector.get('ptrig'))
        with np.errstate(invalid='ignore'):
            o_fi_mean = np.nanmean(o_fi_arr, axis=1)

        orphan_order = sorted(
            range(len(o_ids)),
            key=lambda i: (float(o_times_mpl[i]), int(o_ids[i])),
        )
        for idx in orphan_order:
            oid = int(o_ids[idx])
            pub_id = f'redpy:{groupname}:orphan:id{oid}'
            if pub_id in existing_public_ids:
                continue
            t_start = UTCDateTime(mdates.num2date(float(o_times_mpl[idx]))) + ptrig
            t_end = t_start + event_duration
            fi_val = float(o_fi_mean[idx])
            fi_str = f'{fi_val:.2f}' if np.isfinite(fi_val) else 'nan'
            ev = event_core.Event(
                start_time=t_start,
                end_time=t_end,
                public_id=pub_id,
                description=f'REDPy orphan (FI={fi_str})',
                comment=f'group={groupname}, otable_id={oid}',
                tags=['redpy', 'orphan'],
                agency_uri=agency_uri,
                author_uri='redpy',
            )
            events_to_add.append(ev)

    if not events_to_add:
        _log.info("psysmon_redpy: No new events to export to EventCatalog '%s'.", cat_name)
        return 0

    catalog.add_events(events_to_add)
    catalog.write_to_database(project, bulk_insert=True)
    _log.info(
        "Exported %d REDPy events into pSysmon EventCatalog '%s' (mode=%s).",
        len(events_to_add), cat_name, export_mode,
    )
    return len(events_to_add)


def load_psysmon_event_times(project, catalog_name, start_time=None, end_time=None, log=None):
    ''' Load sorted ``UTCDateTime`` start times from a pSysmon SQL EventCatalog. '''
    _log = log or logger
    if not catalog_name or not str(catalog_name).strip():
        return []
    if project is None or not hasattr(project, 'getDbSession'):
        _log.warning("Cannot load pSysmon EventCatalog '%s': no active project DB.", catalog_name)
        return []

    import psysmon.packages.event.core as event_core

    cat_name = str(catalog_name).strip()
    lib = event_core.Library('redpy_loader')
    lib.load_catalog_from_db(project, name=cat_name)
    if cat_name not in lib.catalogs:
        _log.warning("pSysmon EventCatalog '%s' not found in database.", cat_name)
        return []

    catalog = lib.catalogs[cat_name]
    catalog.load_events(
        project=project,
        start_time=UTCDateTime(start_time) if start_time is not None else None,
        end_time=UTCDateTime(end_time) if end_time is not None else None,
    )
    times = sorted(ev.start_time for ev in catalog.events)
    _log.info("Loaded %d events from pSysmon EventCatalog '%s'.", len(times), cat_name)
    return times
