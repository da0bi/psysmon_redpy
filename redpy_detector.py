# LICENSE
#
# This file is part of psysmon_redpy.
#
'''
REDPy Detector Looper Child Node for pSysmon.

Supports both:
  - TimeWindowLooper -> continuous ``backfill`` (or ``bothfill`` when paired
    with a pSysmon SQL EventCatalog or CSV catalog)
  - EventLooper      -> event-driven ``catfill`` (STA/LTA or forced triggers)

NOTE: Zero top-level `redpy` imports (strictly lazy inside execute/cleanup).
'''

import configparser
import os
import time

import numpy as np
from obspy.core.utcdatetime import UTCDateTime

import psysmon
import psysmon.core.packageNodes as package_nodes
from psysmon.core.preferences_manager import (
    CheckBoxPrefItem,
    DirBrowsePrefItem,
    FileBrowsePrefItem,
    FloatSpinPrefItem,
    IntegerSpinPrefItem,
    SingleChoicePrefItem,
    TextEditPrefItem,
)

from psysmon_redpy.redpy_adapter import (
    create_psysmon_waveform_adapter,
    redpy_runtime_context,
)
from psysmon_redpy.redpy_duration import (
    has_active_duration_filters,
    has_active_envelope_filter,
    validate_duration_bounds,
)
from psysmon_redpy.redpy_utils import (
    DEFAULT_WINLEN_SEC,
    detect_stream_samprate,
    export_to_psysmon_event_catalog,
    extract_channel_metadata,
    get_redpy_dirs,
    load_psysmon_event_times,
    load_trigger_preset,
    publish_redpy_results,
    resolve_duration_filter_params,
    resolve_redpy_dir,
    show_node_preferences,
    winlen_sec_to_samples,
    write_redpy_config,
)


class RedpyDetectorNode(package_nodes.LooperCollectionChildNode):
    ''' REDPy Repeating Earthquake Detector Looper Child Node.

    Ingests continuous (TimeWindowLooper) or event-windowed (EventLooper)
    in-memory ObsPy Streams from pSysmon, executes REDPy triggering, junk QC,
    cross-correlation, and OPTICS family clustering with zero disk waveform
    staging, and writes native REDPy HDF5 + HTML/PNG outputs along with
    optional pSysmon ResultBag CSVs and SQL EventCatalog entries.
    '''
    name = 'REDPy Detector'
    mode = 'looper child'
    category = 'Repeating Earthquakes'
    tags = ['redpy', 'repeating earthquakes', 'clustering', 'trigger', 'looper child']

    def __init__(self, **kwargs):
        package_nodes.LooperCollectionChildNode.__init__(self, **kwargs)
        self._reset_runtime_state()
        self.create_preferences()

    def _reset_runtime_state(self):
        self._detector = None
        self._adapter = None
        self._redpy_dirs = None
        self._cfg_path = None
        self._window_count = 0
        self._chunked_aborted = False
        self._overlap_warned = False
        self._catalog_events = None
        self._catalog_loaded = False
        self._last_output_dir = None
        self._cached_timing_params = None

    def __getstate__(self):
        state = package_nodes.LooperCollectionChildNode.__getstate__(self)
        for attr in (
            '_detector',
            '_adapter',
            '_catalog_events',
            '_cached_timing_params',
            'project',
        ):
            state.pop(attr, None)
        return state

    def __setstate__(self, d):
        package_nodes.LooperCollectionChildNode.__setstate__(self, d)
        if not hasattr(self, 'project'):
            self.project = None
        self._reset_runtime_state()

    # ------------------------------------------------------------------
    # Dynamic Pre/Post Stream Buffer Sizing (Dual-Looper Aware)
    # ------------------------------------------------------------------

    @staticmethod
    def _compute_env_padding(dur_params):
        ''' Compute pre/post envelope buffer padding [s] for active Layer 2 filters. '''
        if not has_active_envelope_filter(dur_params):
            return 0.0, 0.0
        pre_guard = max(1.0, 0.5 * dur_params['env_smooth_sec'])
        env_pre = min(dur_params['env_noise_pre_sec'] + pre_guard + 5.0, 600.0)
        env_horizon = max(
            dur_params['env_max_duration'],
            dur_params['env_min_duration'],
            15.0,
        )
        env_post = min(
            env_horizon + dur_params['env_gap_tolerance_sec'] + 5.0,
            600.0,
        )
        return env_pre, env_post

    def _effective_timing_params(self):
        if self._cached_timing_params is not None:
            return self._cached_timing_params

        preset_file = str(self.pref_manager.get_value('trigger_preset_file') or '').strip()
        preset_vals = {}
        if preset_file and os.path.isfile(preset_file):
            try:
                preset_vals = load_trigger_preset(preset_file)
            except Exception:
                preset_vals = {}

        dur_params = resolve_duration_filter_params(
            self.pref_manager,
            preset_vals=preset_vals,
        )
        env_pre, env_post = self._compute_env_padding(dur_params)

        offsets_str = str(self.pref_manager.get_value('station_offsets') or '0').strip()
        try:
            offsets = np.fromstring(offsets_str, sep=',')
            maxdt = float(np.max(offsets)) if offsets.size > 0 else 0.0
        except Exception:
            maxdt = 0.0

        # In resume_existing mode (before Window 1 opens _detector), read exact
        # winlen/samprate/lwin from the existing redpy_settings.cfg when present.
        run_mode = str(self.pref_manager.get_value('run_mode') or 'initialize_new').strip()
        if run_mode == 'resume_existing':
            existing_dir = str(self.pref_manager.get_value('existing_redpy_dir') or '').strip()
            _, _, cfg_path, _ = resolve_redpy_dir(existing_dir)
            if cfg_path and os.path.isfile(cfg_path):
                try:
                    parser = configparser.ConfigParser(
                        inline_comment_prefixes=('#', ';'),
                        interpolation=None,
                    )
                    parser.read(cfg_path, encoding='utf-8-sig')
                    if parser.has_section('Settings'):
                        cfg_w = float(parser.get('Settings', 'winlen', fallback='1024'))
                        cfg_sr = float(parser.get('Settings', 'samprate', fallback='100.0'))
                        cfg_lwin = float(parser.get('Settings', 'lwin', fallback='8.0'))
                        if cfg_sr > 0.0 and cfg_w > 0.0:
                            eff_sec = cfg_w / cfg_sr
                            return (
                                3.0 * eff_sec,
                                1.5 * eff_sec,
                                cfg_lwin,
                                max(0.0, maxdt),
                                env_pre,
                                env_post,
                            )
                except Exception:
                    pass

        raw_w = self.pref_manager.get_value('winlen_sec')
        winlen_sec = DEFAULT_WINLEN_SEC if raw_w is None else float(raw_w)
        raw_sr = self.pref_manager.get_value('samprate')
        samprate = 0.0 if raw_sr is None else float(raw_sr)
        raw_lwin = self.pref_manager.get_value('lwin')
        lwin = 8.0 if raw_lwin is None else float(raw_lwin)

        if preset_vals.get('winlen_sec') is not None:
            winlen_sec = float(preset_vals['winlen_sec'])
        if preset_vals.get('samprate') is not None:
            samprate = float(preset_vals['samprate'])
        if preset_vals.get('lwin') is not None:
            lwin = float(preset_vals['lwin'])

        if samprate > 0.0:
            eff_sec = winlen_sec_to_samples(winlen_sec, samprate) / samprate
        else:
            # Auto native sampling rate before Window 1 arrives:
            # next_fast_len(..., real=True) even ceiling expands by <= 1.1163x
            # across [64..65536], and min_samples=64 at 20 Hz is 3.2 s.
            eff_sec = max(winlen_sec * 1.12, 3.2)

        atrig = 3.0 * eff_sec
        ptrig = 1.5 * eff_sec

        return atrig, ptrig, lwin, max(0.0, maxdt), env_pre, env_post

    def _is_under_event_looper(self):
        parent = getattr(self, 'parent', None)
        if parent is None:
            return False
        slug = getattr(parent, 'name_slug', '') or getattr(parent, 'name', '') or ''
        cls_name = parent.__class__.__name__.lower()
        return ('event' in slug.lower()) or ('event' in cls_name)

    @property
    def pre_stream_length(self):
        ''' Pre-window buffer requested from TimeWindowLooper or EventLooper [s]. '''
        atrig, ptrig, lwin, _maxdt, env_pre, _env_post = self._effective_timing_params()
        if self._is_under_event_looper():
            # catfill slices [event - 3*atrig, ...] and get_data pads another -atrig
            return float(max(4.0 * atrig, env_pre) + 5.0)
        return float(max(atrig + max(lwin, ptrig), env_pre) + 5.0)

    @property
    def post_stream_length(self):
        ''' Post-window buffer requested from TimeWindowLooper or EventLooper [s]. '''
        atrig, _ptrig, _lwin, maxdt, _env_pre, env_post = self._effective_timing_params()
        if self._is_under_event_looper():
            # catfill slices [..., event + 4*atrig + maxdt] and get_data pads +atrig
            return float(max(5.0 * atrig, env_post) + maxdt + 5.0)
        return float(max(atrig, env_post) + maxdt + 5.0)

    # ------------------------------------------------------------------
    # Preferences (5 Streamlined Tabs, Pure JSON-Serializable PrefItems)
    # ------------------------------------------------------------------

    def create_preferences(self):
        # === TAB 1: Run ===
        run_page = self.pref_manager.add_page('Run')

        id_group = run_page.add_group('Identity & Mode')
        id_group.add_item(TextEditPrefItem(
            name='title',
            label='catalog title',
            value='REDPy Catalog',
            tool_tip='Title displayed on REDPy webpages, timelines, and HDF5 metadata.',
        ))
        id_group.add_item(TextEditPrefItem(
            name='groupname',
            label='group name',
            value='default',
            tool_tip='Run subfolder and HDF5 group identifier (no spaces).',
        ))
        id_group.add_item(SingleChoicePrefItem(
            name='run_mode',
            label='run mode',
            value='initialize_new',
            limit=('initialize_new', 'resume_existing'),
            tool_tip=(
                'initialize_new: Create a fresh HDF5 catalog inside the looper output folder.\n'
                'resume_existing: Open and append new data to an existing REDPy run.'
            ),
        ))
        id_group.add_item(DirBrowsePrefItem(
            name='existing_redpy_dir',
            label='existing REDPy directory',
            value='',
            tool_tip='Used when run_mode=resume_existing. Select looper folder, redpy/, or redpy_settings.cfg.',
        ))
        id_group.add_item(FileBrowsePrefItem(
            name='base_config_file',
            label='base settings.cfg template',
            value='',
            filemask='REDPy config (*.cfg)|*.cfg|All files (*.*)|*.*',
            tool_tip=(
                'Optional REDPy settings.cfg template supplying advanced/niche keys\n'
                '(e.g. anotfile, checkcomcat, fispanlow/high). GUI preferences override\n'
                'exposed fields; pSysmon always controls paths and station geometry.'
            ),
        ))
        id_group.add_item(FileBrowsePrefItem(
            name='trigger_preset_file',
            label='TraceDisplay trigger preset (.json)',
            value='',
            filemask='JSON presets (*.json)|*.json|All files (*.*)|*.*',
            tool_tip=(
                'Optional JSON preset exported from TraceDisplay REDPy STA/LTA plugin.\n'
                'Overrides matching trigger, filter, and QC parameters at runtime.'
            ),
        ))

        sta_group = run_page.add_group('Stations & Catalog (Bothfill / Catfill)')
        sta_group.add_item(TextEditPrefItem(
            name='station_order',
            label='station order override',
            value='',
            tool_tip='Optional comma-separated station order (e.g. AP231,AP232,AP233). Blank = alphabetical.',
        ))
        sta_group.add_item(TextEditPrefItem(
            name='station_offsets',
            label='station time offsets [s]',
            value='0',
            tool_tip='Optional comma-separated left time-shift per channel in seconds, or 0 to disable.',
        ))
        sta_group.add_item(IntegerSpinPrefItem(
            name='printsta',
            label='preview station index',
            value=0,
            limit=(0, 500),
            tool_tip='0-based channel index used for core preview thumbnails and amplitude timelines.',
        ))
        sta_group.add_item(SingleChoicePrefItem(
            name='catalog_source',
            label='bothfill catalog source',
            value='none',
            limit=('none', 'psysmon_event_catalog', 'csv_file'),
            tool_tip=(
                'Optional catalog for TimeWindowLooper bothfill mode (forces catalog events\n'
                'plus continuous STA/LTA triggering). Ignored under EventLooper.'
            ),
        ))
        sta_group.add_item(TextEditPrefItem(
            name='event_catalog_name',
            label='pSysmon event catalog',
            value='',
            tool_tip='Name of pSysmon SQL EventCatalog when catalog_source=psysmon_event_catalog.',
        ))
        sta_group.add_item(FileBrowsePrefItem(
            name='catalog_csv_file',
            label='catalog CSV file',
            value='',
            filemask='CSV files (*.csv)|*.csv|All files (*.*)|*.*',
            tool_tip='Path to CSV catalog (with Time column) when catalog_source=csv_file.',
        ))
        sta_group.add_item(CheckBoxPrefItem(
            name='force_trigger',
            label='force trigger (EventLooper catfill)',
            value=False,
            tool_tip='Under EventLooper, force a trigger at each event start_time and bypass junk QC.',
        ))
        sta_group.add_item(CheckBoxPrefItem(
            name='use_arrival_time',
            label='estimate P-arrival (CSV catalog)',
            value=False,
            tool_tip='Estimate P-wave arrival time to network center for CSV catalogs with Latitude/Longitude/Depth.',
        ))

        rt_group = run_page.add_group('Runtime & Scaling')
        rt_group.add_item(IntegerSpinPrefItem(
            name='nsec',
            label='sub-window size (nsec) [s]',
            value=3600,
            limit=(60, 86400),
            tool_tip='Internal REDPy processing sub-chunk in seconds (default 3600 s = 1 hour).',
        ))
        rt_group.add_item(FloatSpinPrefItem(
            name='minorph',
            label='min orphan age [days]',
            value=0.05,
            limit=(0.001, 365.0),
            increment=0.05,
            digits=3,
            tool_tip='Minimum days to retain low-SNR orphans before expiration.',
        ))
        rt_group.add_item(FloatSpinPrefItem(
            name='maxorph',
            label='max orphan age [days]',
            value=7.0,
            limit=(0.01, 3650.0),
            increment=1.0,
            digits=2,
            tool_tip='Maximum days to retain high-SNR orphans before expiration.',
        ))
        rt_group.add_item(SingleChoicePrefItem(
            name='expire_orphans',
            label='expire orphans',
            value='auto',
            limit=('auto', 'true', 'false'),
            tool_tip='auto: True for TimeWindowLooper (backfill/bothfill), False for EventLooper (catfill).',
        ))
        rt_group.add_item(IntegerSpinPrefItem(
            name='max_famlen',
            label='initial max_famlen [bytes]',
            value=30000,
            limit=(1000, 10000000),
            tool_tip='Initial byte allocation for family member strings (auto-expands if needed).',
        ))
        rt_group.add_item(FloatSpinPrefItem(
            name='merge_ratio',
            label='OPTICS merge_ratio',
            value=0.0,
            limit=(0.0, 1.0),
            increment=0.1,
            digits=2,
            tool_tip='Force OPTICS core re-selection on merges if largest family < merge_ratio (recommended 0.6 for large runs).',
        ))
        rt_group.add_item(IntegerSpinPrefItem(
            name='fft_workers',
            label='SciPy FFT workers',
            value=4,
            limit=(1, 32),
            tool_tip='Worker threads for batched 2D cross-correlation irfft (1D pairs always use 1 worker).',
        ))
        rt_group.add_item(IntegerSpinPrefItem(
            name='checkpoint_outputs_every_n_windows',
            label='checkpoint outputs every N windows',
            value=0,
            limit=(0, 10000),
            tool_tip='0 = generate outputs only on cleanup. Set e.g. 7 on daily windows to update overview.html weekly.',
        ))
        rt_group.add_item(CheckBoxPrefItem(
            name='verbose',
            label='verbose REDPy console logging',
            value=False,
            tool_tip='Enable REDPy internal stdout print statements in addition to pSysmon summary logs.',
        ))

        # === TAB 2: Trigger & Filter ===
        tf_page = self.pref_manager.add_page('Trigger & Filter')

        filt_group = tf_page.add_group('Filtering & Resampling')
        filt_group.add_item(CheckBoxPrefItem(
            name='skip_redpy_filter',
            label='skip REDPy bandpass (already filtered in ProcessingStack)',
            value=False,
            tool_tip=(
                'Enable when upstream ProcessingStackLooperChild already detrended and bandpassed\n'
                'the stream. Still verifies samprate (using fast integer decimation when exact).'
            ),
        ))
        filt_group.add_item(FloatSpinPrefItem(
            name='samprate',
            label='target samprate [Hz] (0=native)',
            value=0.0,
            limit=(0.0, 2000.0),
            increment=10.0,
            digits=1,
            tool_tip=(
                'Uniform sampling rate stored in REDPy HDF5 tables [Hz].\n'
                '0.0 = auto-detect native sampling rate from incoming data stream.\n'
                'Set e.g. 100.0 to downsample high-rate (400-500 Hz) data for smaller HDF5s.'
            ),
        ))
        filt_group.add_item(FloatSpinPrefItem(
            name='fmin',
            label='bandpass fmin [Hz]',
            value=1.0,
            limit=(0.01, 500.0),
            increment=0.5,
            digits=2,
            tool_tip='Lower bandpass corner frequency (Hz; 2-corner zero-phase).',
        ))
        filt_group.add_item(FloatSpinPrefItem(
            name='fmax',
            label='bandpass fmax [Hz]',
            value=10.0,
            limit=(0.1, 1000.0),
            increment=0.5,
            digits=2,
            tool_tip='Upper bandpass corner frequency (Hz). Must be < samprate / 2.',
        ))

        fi_group = tf_page.add_group('Frequency Index (FI) Bands')
        fi_group.add_item(FloatSpinPrefItem(
            name='filomin',
            label='FI lower band min [Hz]',
            value=1.0,
            limit=(0.01, 500.0),
            increment=0.5,
            digits=2,
            tool_tip='Lower bound of lower FI band (within [fmin, fmax]).',
        ))
        fi_group.add_item(FloatSpinPrefItem(
            name='filomax',
            label='FI lower band max [Hz]',
            value=2.5,
            limit=(0.05, 500.0),
            increment=0.5,
            digits=2,
            tool_tip='Upper bound of lower FI band (within [fmin, fmax]).',
        ))
        fi_group.add_item(FloatSpinPrefItem(
            name='fiupmin',
            label='FI upper band min [Hz]',
            value=5.0,
            limit=(0.05, 500.0),
            increment=0.5,
            digits=2,
            tool_tip='Lower bound of upper FI band (within [fmin, fmax]).',
        ))
        fi_group.add_item(FloatSpinPrefItem(
            name='fiupmax',
            label='FI upper band max [Hz]',
            value=10.0,
            limit=(0.1, 1000.0),
            increment=0.5,
            digits=2,
            tool_tip='Upper bound of upper FI band (within [fmin, fmax]).',
        ))

        trig_group = tf_page.add_group('STA/LTA Coincidence Trigger')
        trig_group.add_item(SingleChoicePrefItem(
            name='trigalg',
            label='trigger algorithm',
            value='classicstalta',
            limit=('classicstalta', 'recstalta', 'delayedstalta'),
            tool_tip='ObsPy STA/LTA algorithm used by coincidence_trigger().',
        ))
        trig_group.add_item(IntegerSpinPrefItem(
            name='nstac',
            label='min stations (nstac)',
            value=3,
            limit=(1, 500),
            tool_tip='Minimum coinciding channels required for a trigger (auto-clamped to nsta).',
        ))
        trig_group.add_item(FloatSpinPrefItem(
            name='swin',
            label='STA window (swin) [s]',
            value=0.7,
            limit=(0.05, 600.0),
            increment=0.1,
            digits=2,
            tool_tip='Short-term average window length in seconds.',
        ))
        trig_group.add_item(FloatSpinPrefItem(
            name='lwin',
            label='LTA window (lwin) [s]',
            value=8.0,
            limit=(0.5, 3600.0),
            increment=0.5,
            digits=2,
            tool_tip='Long-term average window length in seconds.',
        ))
        trig_group.add_item(FloatSpinPrefItem(
            name='trigon',
            label='trigger ON ratio',
            value=3.0,
            limit=(0.1, 100.0),
            increment=0.2,
            digits=2,
            tool_tip='STA/LTA trigger-on threshold.',
        ))
        trig_group.add_item(FloatSpinPrefItem(
            name='trigoff',
            label='trigger OFF ratio',
            value=2.0,
            limit=(0.1, 100.0),
            increment=0.2,
            digits=2,
            tool_tip='STA/LTA trigger-off threshold.',
        ))
        trig_group.add_item(FloatSpinPrefItem(
            name='min_trigger_length',
            label='min trigger length [s] (0=off)',
            value=0.0,
            limit=(0.0, 600.0),
            increment=0.5,
            digits=2,
            tool_tip=(
                'Drop single-station STA/LTA triggers shorter than this duration [s] before\n'
                'network coincidence (0.0 = disabled / exact upstream REDPy behavior).'
            ),
        ))
        trig_group.add_item(FloatSpinPrefItem(
            name='max_trigger_length',
            label='max trigger length [s] (0=off)',
            value=0.0,
            limit=(0.0, 3600.0),
            increment=1.0,
            digits=2,
            tool_tip=(
                'Maximum single-station STA/LTA trigger duration [s] (0.0 = disabled / exact\n'
                'upstream REDPy behavior). Active in psysmon_redpy adapter only (omitted from .cfg).'
            ),
        ))
        trig_group.add_item(CheckBoxPrefItem(
            name='delete_long_trigger',
            label='delete long triggers (vs. truncate)',
            value=True,
            tool_tip=(
                'Active only when max_trigger_length > 0. Checked: delete entire long single-station\n'
                'trigger before coincidence sum. Unchecked: ObsPy truncate/force-release at max length.'
            ),
        ))

        # === TAB 3: Quality Control ===
        qc_page = self.pref_manager.add_page('Quality Control')

        spike_group = qc_page.add_group('Spike & Harmonic Rejection')
        spike_group.add_item(FloatSpinPrefItem(
            name='kurtwin',
            label='kurtosis window [s]',
            value=5.0,
            limit=(0.5, 120.0),
            increment=0.5,
            digits=1,
            tool_tip='Window centered on trigger for waveform kurtosis calculation (s).',
        ))
        spike_group.add_item(FloatSpinPrefItem(
            name='kurtmax',
            label='kurtmax (waveform)',
            value=80.0,
            limit=(1.0, 100000.0),
            increment=5.0,
            digits=1,
            tool_tip='Time-domain kurtosis threshold above which a channel is flagged as a spike.',
        ))
        spike_group.add_item(FloatSpinPrefItem(
            name='kurtfmax',
            label='kurtfmax (spectrum)',
            value=150.0,
            limit=(1.0, 100000.0),
            increment=10.0,
            digits=1,
            tool_tip='Amplitude-spectrum kurtosis threshold for harmonic noise / calibration pulses.',
        ))
        spike_group.add_item(FloatSpinPrefItem(
            name='oratiomax',
            label='outlier ratio max',
            value=0.20,
            limit=(0.01, 1.0),
            increment=0.05,
            digits=2,
            tool_tip='Maximum MAD outlier ratio (set to 1.0 to disable kurtosis/outlier rejection).',
        ))

        tele_group = qc_page.add_group('Teleseism Rejection')
        tele_group.add_item(FloatSpinPrefItem(
            name='telefi',
            label='teleseism FI threshold',
            value=-1.5,
            limit=(-10.0, 10.0),
            increment=0.1,
            digits=2,
            tool_tip='Frequency index below which a channel flags teleseismic energy.',
        ))
        tele_group.add_item(IntegerSpinPrefItem(
            name='teleok',
            label='teleseism channel count (teleok)',
            value=2,
            limit=(1, 500),
            tool_tip='Channels below telefi required to flag as teleseism (auto-clamped to nsta).',
        ))

        env_group = qc_page.add_group('Envelope Duration Filter')
        env_group.add_item(FloatSpinPrefItem(
            name='env_min_duration',
            label='min envelope duration [s] (0=off)',
            value=0.0,
            limit=(0.0, 600.0),
            increment=0.5,
            digits=2,
            tool_tip=(
                'Reject network triggers whose median physical waveform envelope duration\n'
                'D_env < env_min_duration [s] (0.0 = disabled). Catches sub-swin clicks/glitches.'
            ),
        ))
        env_group.add_item(FloatSpinPrefItem(
            name='env_max_duration',
            label='max envelope duration [s] (0=off)',
            value=0.0,
            limit=(0.0, 3600.0),
            increment=5.0,
            digits=2,
            tool_tip=(
                'Reject network triggers whose median physical waveform envelope duration\n'
                'D_env > env_max_duration [s] (0.0 = disabled). Catches tremor/rockfalls even\n'
                'when STA/LTA LTA adapts early.'
            ),
        ))
        env_group.add_item(FloatSpinPrefItem(
            name='env_snr_factor',
            label='envelope SNR threshold',
            value=2.5,
            limit=(1.1, 50.0),
            increment=0.25,
            digits=2,
            tool_tip='Envelope amplitude multiplier above frozen pre-event noise median (E_thr = factor * E_noise).',
        ))
        env_group.add_item(FloatSpinPrefItem(
            name='env_smooth_sec',
            label='envelope RMS smoothing [s]',
            value=0.25,
            limit=(0.05, 10.0),
            increment=0.05,
            digits=2,
            tool_tip='Moving-RMS smoothing window W_smooth [s]. Keep below 0.5 * env_min_duration for crisp short rejection.',
        ))
        env_group.add_item(FloatSpinPrefItem(
            name='env_gap_tolerance_sec',
            label='envelope dip tolerance [s]',
            value=2.0,
            limit=(0.1, 30.0),
            increment=0.5,
            digits=2,
            tool_tip='Maximum quiet dip below E_thr bridged inside an event (P-S gaps & coda troughs; never added to D_env).',
        ))
        env_group.add_item(FloatSpinPrefItem(
            name='env_noise_pre_sec',
            label='pre-event noise baseline [s]',
            value=10.0,
            limit=(1.0, 300.0),
            increment=2.0,
            digits=1,
            tool_tip='Length of isolated pre-event noise baseline window ending max(1.0, 0.5*W_smooth) before trigger.',
        ))

        # === TAB 4: Correlation ===
        corr_page = self.pref_manager.add_page('Correlation')

        xcorr_group = corr_page.add_group('Cross-Correlation Matching')
        xcorr_group.add_item(FloatSpinPrefItem(
            name='winlen_sec',
            label='corr window length [s]',
            value=DEFAULT_WINLEN_SEC,
            limit=(0.2, 600.0),
            increment=0.5,
            digits=2,
            tool_tip=(
                'Repeating-family cross-correlation window [trig - 0.1*W, trig + 0.9*W] in seconds.\n'
                'Converted dynamically from the effective sampling rate to an even fast-FFT sample count.'
            ),
        ))
        xcorr_group.add_item(FloatSpinPrefItem(
            name='cmin',
            label='min correlation (cmin)',
            value=0.70,
            limit=(0.1, 1.0),
            increment=0.05,
            digits=2,
            tool_tip='Minimum normalized cross-correlation coefficient to join a family.',
        ))
        xcorr_group.add_item(IntegerSpinPrefItem(
            name='ncor',
            label='min correlated channels (ncor)',
            value=3,
            limit=(1, 500),
            tool_tip='Channels that must exceed cmin (auto-clamped to nsta).',
        ))
        xcorr_group.add_item(CheckBoxPrefItem(
            name='use_nthcor',
            label='use ncor-th correlation instead of max',
            value=False,
            tool_tip='Store and compare the ncor-th channel correlation instead of the maximum across stations.',
        ))
        xcorr_group.add_item(FloatSpinPrefItem(
            name='corr_permit',
            label='corr_permit margin',
            value=0.05,
            limit=(0.0, 0.5),
            increment=0.05,
            digits=2,
            tool_tip='Margin below cmin permitted for deeper family/orphan lag checks (0.05-0.2).',
        ))

        scale_group = corr_page.add_group('Large-Family Scaling Limits')
        scale_group.add_item(IntegerSpinPrefItem(
            name='corr_nrecent',
            label='corr_nrecent (0 = all)',
            value=0,
            limit=(0, 100000),
            tool_tip='Correlate against N most recently added family members (recommended 500 for large runs).',
        ))
        scale_group.add_item(IntegerSpinPrefItem(
            name='corr_nyoungest',
            label='corr_nyoungest (0 = all)',
            value=0,
            limit=(0, 100000),
            tool_tip='Correlate against N chronologically youngest family members (recommended 500).',
        ))
        scale_group.add_item(IntegerSpinPrefItem(
            name='corr_nlargest',
            label='corr_nlargest (0 = all)',
            value=0,
            limit=(0, 100000),
            tool_tip='Correlate against N largest-amplitude family members (recommended 1000).',
        ))

        # === TAB 5: Outputs ===
        out_page = self.pref_manager.add_page('Outputs')

        redpy_out_group = out_page.add_group('REDPy Native Outputs (on Cleanup)')
        redpy_out_group.add_item(CheckBoxPrefItem(
            name='generate_outputs',
            label='generate REDPy outputs on cleanup',
            value=True,
            tool_tip='Generate HTML timelines, family PNG/HTML pages, and text catalogs when looper completes.',
        ))
        redpy_out_group.add_item(CheckBoxPrefItem(
            name='output_catalogs',
            label='write text catalogs (catalog.txt, swarm.csv)',
            value=True,
        ))
        redpy_out_group.add_item(CheckBoxPrefItem(
            name='output_timelines',
            label='generate interactive Bokeh HTML timelines',
            value=True,
        ))
        redpy_out_group.add_item(CheckBoxPrefItem(
            name='output_images',
            label='render family waveform PNG plots',
            value=True,
        ))
        redpy_out_group.add_item(CheckBoxPrefItem(
            name='output_html',
            label='write individual family HTML pages',
            value=True,
        ))
        redpy_out_group.add_item(TextEditPrefItem(
            name='plotformat',
            label='Bokeh plotformat',
            value='eqrate,fi,occurrence+occurrencefi,longevity',
            tool_tip='Comma-separated rows (+ for tabs): eqrate, fi, occurrence, occurrencefi, longevity.',
        ))
        redpy_out_group.add_item(IntegerSpinPrefItem(
            name='minplot',
            label='min members to plot (minplot)',
            value=5,
            limit=(2, 10000),
            tool_tip='Minimum family size to appear on overview timeline.',
        ))
        redpy_out_group.add_item(FloatSpinPrefItem(
            name='recplot',
            label='recent timeline span [days]',
            value=14.0,
            limit=(0.5, 3650.0),
            increment=1.0,
            digits=1,
            tool_tip='Days shown on overview_recent.html.',
        ))
        redpy_out_group.add_item(FloatSpinPrefItem(
            name='dybin',
            label='overview rate bin [days]',
            value=1.0,
            limit=(0.01, 365.0),
            increment=0.5,
            digits=2,
        ))
        redpy_out_group.add_item(FloatSpinPrefItem(
            name='hrbin',
            label='recent rate bin [hours]',
            value=1.0,
            limit=(0.05, 168.0),
            increment=0.5,
            digits=2,
        ))
        redpy_out_group.add_item(FloatSpinPrefItem(
            name='occurbin',
            label='occurrence bar bin [hours]',
            value=1.0,
            limit=(0.05, 720.0),
            increment=1.0,
            digits=2,
        ))
        redpy_out_group.add_item(SingleChoicePrefItem(
            name='amplims',
            label='amplitude axis scaling',
            value='global',
            limit=('global', 'family'),
        ))
        redpy_out_group.add_item(CheckBoxPrefItem(
            name='verbosecatalog',
            label='write verbose text catalog',
            value=False,
        ))

        psy_out_group = out_page.add_group('pSysmon Native Exports')
        psy_out_group.add_item(CheckBoxPrefItem(
            name='export_result_bag',
            label='publish ResultBag TableResult CSVs',
            value=True,
            tool_tip='Publishes redpy_repeaters and redpy_families TableResult CSVs into the looper output dir.',
        ))
        psy_out_group.add_item(CheckBoxPrefItem(
            name='export_psysmon_event_catalog',
            label='export repeaters to pSysmon SQL EventCatalog',
            value=False,
            tool_tip=(
                'Opt-in bulk export into a dedicated catalog (redpy_<groupname>) inside pSysmon\'s\n'
                'existing event_catalog/event SQL tables for TraceDisplay show events & EventLooper.'
            ),
        ))
        psy_out_group.add_item(TextEditPrefItem(
            name='psysmon_output_catalog_name',
            label='output EventCatalog name',
            value='',
            tool_tip='Leave blank to auto-name "redpy_<groupname>".',
        ))
        psy_out_group.add_item(SingleChoicePrefItem(
            name='psysmon_export_mode',
            label='EventCatalog export mode',
            value='replace_catalog',
            limit=('replace_catalog', 'append_new'),
            tool_tip=(
                'replace_catalog: Refreshes REDPy-managed catalog so family renumbering stays in sync.\n'
                'append_new: Inserts only events whose public_id is not yet present.'
            ),
        ))
        psy_out_group.add_item(CheckBoxPrefItem(
            name='include_orphans_in_catalog',
            label='also export current orphans',
            value=False,
            tool_tip='If checked, also exports ungrouped orphans (tagged "orphan") into the SQL EventCatalog.',
        ))

    def edit(self):
        ''' Show the node tabbed preferences dialog. '''
        show_node_preferences(self.pref_manager, title='REDPy Detector Preferences')

    # ------------------------------------------------------------------
    # Execution Lifecycle
    # ------------------------------------------------------------------

    def initialize(self, **kwargs):
        ''' Called by TimeWindowLooper or EventLooper at loop start. '''
        package_nodes.LooperCollectionChildNode.initialize(self, **kwargs)
        self._reset_runtime_state()

    def _check_looper_configuration_guards(self, channels, event):
        ''' Guard against single-channel chunked mode and warn on overlap > 0. '''
        parent = getattr(self, 'parent', None)
        if event is None and parent is not None and hasattr(parent, 'pref_manager'):
            try:
                is_chunked = bool(parent.pref_manager.get_value('chunked'))
            except Exception:
                is_chunked = False
            if is_chunked:
                self.logger.error(
                    "RedpyDetectorNode: TimeWindowLooper 'chunked' mode iterates one channel "
                    "at a time, which is incompatible with multi-station REDPy coincidence "
                    "triggering and correlation. Please disable 'chunked' in TimeWindowLooper."
                )
                self._chunked_aborted = True
                return False

            if not self._overlap_warned:
                try:
                    overlap = float(parent.pref_manager.get_value('window_overlap') or 0.0)
                except Exception:
                    overlap = 0.0
                if overlap > 0.0:
                    self.logger.warning(
                        "RedpyDetectorNode: TimeWindowLooper window_overlap=%.1f%% is > 0. "
                        "REDPy already receives exact boundary padding via pre/post_stream_length; "
                        "set window_overlap=0 to avoid redundant processing.",
                        overlap,
                    )
                    self._overlap_warned = True

        # Secondary chunked guard if detector is already initialized with nsta > 1
        if (
            self._detector is not None
            and channels is not None
            and len(channels) == 1
            and int(self._detector.get('nsta')) > 1
        ):
            self.logger.error(
                "RedpyDetectorNode: Received single-channel call (len(channels)=1) "
                "while REDPy HDF5 schema expects nsta=%d. Disable chunked mode.",
                int(self._detector.get('nsta')),
            )
            self._chunked_aborted = True
            return False

        return True

    def _ensure_detector_ready(self, stream, channels, output_dir, process_limits):
        ''' Lazily initialize or resume REDPy Detector on the first valid window. '''
        if self._detector is not None:
            return True

        import redpy
        from redpy.detector import Detector

        run_mode = str(self.pref_manager.get_value('run_mode') or 'initialize_new').strip()
        verbose = bool(self.pref_manager.get_value('verbose'))
        skip_filter = bool(self.pref_manager.get_value('skip_redpy_filter'))

        if run_mode == 'resume_existing':
            existing_dir = str(self.pref_manager.get_value('existing_redpy_dir') or '').strip()
            proc_dir, redpy_dir, cfg_path, h5_file = resolve_redpy_dir(existing_dir)
            if not cfg_path or not os.path.isfile(cfg_path):
                self.logger.error(
                    "RedpyDetectorNode: run_mode='resume_existing' requires a valid "
                    "existing REDPy directory containing redpy_settings.cfg (got '%s').",
                    existing_dir,
                )
                return False
            if not h5_file or not os.path.isfile(h5_file):
                self.logger.error(
                    "RedpyDetectorNode: Could not find existing REDPy .h5 file for '%s'.",
                    cfg_path,
                )
                return False

            self._cfg_path = cfg_path
            self._redpy_dirs = get_redpy_dirs(redpy_dir)
            self._last_output_dir = proc_dir
            self._detector = Detector(configfile=cfg_path, verbose=verbose, opened=True)
            res_sr = float(self._detector.get('samprate'))
            res_w = int(self._detector.get('winlen'))
            self.logger.info(
                "RedpyDetectorNode: Resumed existing REDPy HDF5 catalog %s "
                "(sr=%.2f Hz, winlen=%d smp [%.2f s], orphans=%d, repeaters=%d, families=%d).",
                h5_file,
                res_sr,
                res_w,
                res_w / res_sr,
                len(self._detector.get('otable')),
                len(self._detector.get('rtable')),
                len(self._detector),
            )

            # Check chronological ordering against rtable.attrs.ptime
            ptime = self._detector.get('rtable').table.attrs.ptime
            if ptime and process_limits and process_limits[0] is not None:
                try:
                    last_t = UTCDateTime(ptime)
                    if UTCDateTime(process_limits[0]) < last_t:
                        self.logger.warning(
                            "RedpyDetectorNode: Resuming with window start %s earlier than "
                            "existing rtable ptime %s. If gap-filling historical data, set "
                            "expire_orphans='false' to prevent premature orphan expiration.",
                            UTCDateTime(process_limits[0]).isoformat(),
                            last_t.isoformat(),
                        )
                except Exception:
                    pass
        else:
            if output_dir:
                target_base = output_dir
            else:
                target_base = (
                    getattr(self.project, 'dataDir', None)
                    or getattr(self.project, 'data_directory', None)
                    or os.path.abspath('./psysmon_data')
                )
            self._last_output_dir = target_base
            self._redpy_dirs = get_redpy_dirs(target_base)
            groupname = str(self.pref_manager.get_value('groupname') or 'default').strip() or 'default'
            h5_path = os.path.join(self._redpy_dirs['h5'], f'{groupname}.h5')
            cfg_path = os.path.join(self._redpy_dirs['base'], 'redpy_settings.cfg')

            channel_meta = extract_channel_metadata(
                project=self.project,
                channels=channels,
                stream=stream,
                station_order=self.pref_manager.get_value('station_order'),
            )
            base_cfg = self.pref_manager.get_value('base_config_file')
            preset_file = self.pref_manager.get_value('trigger_preset_file')

            detected_sr = detect_stream_samprate(
                stream,
                expected_scnls=channel_meta['scnl_list'],
                log=self.logger,
            )
            raw_sr_pref = self.pref_manager.get_value('samprate')
            pref_sr_val = 0.0 if raw_sr_pref is None else float(raw_sr_pref)
            if detected_sr is None and pref_sr_val <= 0.0:
                preset_has_sr = False
                if preset_file and os.path.isfile(str(preset_file).strip()):
                    try:
                        pv = load_trigger_preset(str(preset_file).strip())
                        preset_has_sr = (
                            pv.get('samprate') is not None
                            and float(pv['samprate']) > 0.0
                        )
                    except Exception:
                        preset_has_sr = False
                if not preset_has_sr:
                    self.logger.warning(
                        "RedpyDetectorNode: Could not auto-detect sampling rate (no valid matching "
                        "traces in this window); deferring HDF5 initialization to next valid window."
                    )
                    return False

            cfg_path, written_settings = write_redpy_config(
                pref_source=self.pref_manager,
                cfg_path=cfg_path,
                h5_path=h5_path,
                runs_dir=self._redpy_dirs['runs'],
                groupname=groupname,
                channel_meta=channel_meta,
                base_config_file=base_cfg,
                trigger_preset_file=preset_file,
                detected_samprate=detected_sr,
                skip_redpy_filter=skip_filter,
                log=self.logger,
            )
            self._cfg_path = cfg_path
            self._detector = Detector(configfile=cfg_path, verbose=verbose, opened=False)
            self._detector.initialize(overwrite=True)
            eff_sr = float(written_settings['samprate'])
            eff_w = int(written_settings['winlen'])
            self.logger.info(
                "RedpyDetectorNode: Initialized REDPy HDF5 catalog at %s "
                "(nsta=%d, sr=%.2f Hz, winlen=%d smp [%.2f s], nstac=%d, ncor=%d, cmin=%.2f).",
                h5_path,
                written_settings['nsta'],
                eff_sr,
                eff_w,
                eff_w / eff_sr,
                written_settings['nstac'],
                written_settings['ncor'],
                written_settings['cmin'],
            )

        self._detector._set_update_remembers()
        preset_file = self.pref_manager.get_value('trigger_preset_file')
        duration_params = resolve_duration_filter_params(
            self.pref_manager,
            trigger_preset_file=preset_file,
            log=self.logger,
        )
        validate_duration_bounds(
            duration_params,
            trigon=self._detector.get('trigon'),
            trigoff=self._detector.get('trigoff'),
            log=self.logger,
        )
        atrig_val = float(self._detector.get('atrig'))
        if duration_params['max_trigger_length'] > atrig_val:
            self.logger.warning(
                "RedpyDetectorNode: max_trigger_length (%.2f s) exceeds atrig (%.2f s); "
                "long triggers starting near sub-window boundaries may hit sub-window edges.",
                duration_params['max_trigger_length'],
                atrig_val,
            )
        if has_active_duration_filters(duration_params):
            self.logger.info(
                "RedpyDetectorNode: Active duration filters — STA/LTA=[%.2f, %.2f]s "
                "(delete_long=%s), Envelope=[%.2f, %.2f]s (snr=%.2f, smooth=%.2fs, "
                "gap=%.2fs, pre=%.1fs).",
                duration_params['min_trigger_length'],
                duration_params['max_trigger_length'],
                duration_params['delete_long_trigger'],
                duration_params['env_min_duration'],
                duration_params['env_max_duration'],
                duration_params['env_snr_factor'],
                duration_params['env_smooth_sec'],
                duration_params['env_gap_tolerance_sec'],
                duration_params['env_noise_pre_sec'],
            )

        # Cache exact O(1) timing parameters so subsequent looper windows/events
        # never re-read trigger_preset_file or redpy_settings.cfg from disk.
        env_pre, env_post = self._compute_env_padding(duration_params)
        self._cached_timing_params = (
            atrig_val,
            float(self._detector.get('ptrig')),
            float(self._detector.get('lwin')),
            max(0.0, float(self._detector.get('maxdt') or 0.0)),
            env_pre,
            env_post,
        )

        self._adapter = create_psysmon_waveform_adapter(
            self._detector,
            stream=None,
            event_list=None,
            skip_redpy_filter=skip_filter,
            duration_params=duration_params,
        )
        self._detector.waveforms = self._adapter
        return True

    def _load_bothfill_catalog_events(self, tstart, tend):
        ''' Load forced-trigger catalog events for TimeWindowLooper bothfill mode. '''
        source = str(self.pref_manager.get_value('catalog_source') or 'none').strip()
        if source == 'none':
            return []

        if source == 'psysmon_event_catalog':
            cat_name = str(self.pref_manager.get_value('event_catalog_name') or '').strip()
            return load_psysmon_event_times(
                self.project, cat_name, start_time=tstart, end_time=tend, log=self.logger
            )

        if source == 'csv_file':
            if not self._catalog_loaded:
                csv_path = str(self.pref_manager.get_value('catalog_csv_file') or '').strip()
                arrival = bool(self.pref_manager.get_value('use_arrival_time'))
                if csv_path and os.path.isfile(csv_path):
                    try:
                        self._catalog_events = list(
                            self._detector.locate('catalog', csv_path, arrival=arrival)
                        )
                    except Exception as exc:
                        self.logger.warning(
                            "RedpyDetectorNode: Could not load CSV catalog '%s': %s",
                            csv_path, exc,
                        )
                        self._catalog_events = []
                else:
                    self.logger.warning(
                        "RedpyDetectorNode: CSV catalog file not found: '%s'", csv_path
                    )
                    self._catalog_events = []
                self._catalog_loaded = True
            return [t for t in (self._catalog_events or []) if tstart <= t <= tend]

        return []

    def execute(
        self,
        stream,
        process_limits=None,
        origin_resource=None,
        channels=None,
        output_dir=None,
        event=None,
        **kwargs,
    ):
        ''' Execute REDPy triggering & family clustering on an in-memory Stream. '''
        if self._chunked_aborted:
            return
        if not self._check_looper_configuration_guards(channels, event):
            return
        if stream is None or len(stream) == 0:
            self.logger.warning("RedpyDetectorNode: Received empty stream, skipping window.")
            return

        if not self._ensure_detector_ready(stream, channels, output_dir, process_limits):
            return

        import redpy.update

        fft_workers = int(self.pref_manager.get_value('fft_workers') or 4)
        expire_pref = str(self.pref_manager.get_value('expire_orphans') or 'auto').strip().lower()
        checkpoint_n = int(self.pref_manager.get_value('checkpoint_outputs_every_n_windows') or 0)

        t_wall = time.time()
        n_trig_before = len(self._detector.get('ttable'))
        n_junk_before = len(self._detector.get('jtable'))
        self._adapter.reset_window_stats()

        with redpy_runtime_context(fft_workers=fft_workers):
            if event is not None:
                # === EventLooper (catfill) mode ===
                ev_time = UTCDateTime(event.start_time)
                force = bool(self.pref_manager.get_value('force_trigger'))
                expire = False if expire_pref == 'auto' else (expire_pref == 'true')
                atrig = float(self._detector.get('atrig'))
                maxdt = float(self._detector.get('maxdt'))
                self._adapter.set_stream(stream, event_list=[ev_time])
                redpy.update.from_window(
                    self._detector,
                    ev_time - 3.0 * atrig,
                    ev_time + 4.0 * atrig + maxdt,
                    expire,
                    force,
                    both=False,
                )
                label = f"event {getattr(event, 'db_id', '?')} @ {ev_time.isoformat()}"
            else:
                # === TimeWindowLooper (backfill / bothfill) mode ===
                if process_limits and len(process_limits) == 2:
                    tstart = UTCDateTime(process_limits[0])
                    tend = UTCDateTime(process_limits[1])
                else:
                    tstart = min(tr.stats.starttime for tr in stream)
                    tend = max(tr.stats.endtime for tr in stream)

                win_events = self._load_bothfill_catalog_events(tstart, tend)
                both = len(win_events) > 0
                expire = True if expire_pref == 'auto' else (expire_pref == 'true')
                nsec = float(self._detector.get('nsec'))
                self._adapter.set_stream(stream, event_list=win_events if both else None)

                t_cur = tstart
                while t_cur < tend:
                    t_next = min(tend, t_cur + nsec)
                    redpy.update.from_window(
                        self._detector,
                        t_cur,
                        t_next,
                        expire,
                        force=False,
                        both=both,
                    )
                    t_cur = t_next
                label = f"{tstart.isoformat()} -> {tend.isoformat()}"

            dt_wall = time.time() - t_wall
            d_trig = len(self._detector.get('ttable')) - n_trig_before
            d_junk = len(self._detector.get('jtable')) - n_junk_before
            self._window_count += 1

            dstats = dict(getattr(self._adapter, 'window_duration_stats', {}))
            dur_total = (
                dstats.get('stalta_rejected_short', 0)
                + dstats.get('stalta_rejected_long', 0)
                + dstats.get('env_rejected_short', 0)
                + dstats.get('env_rejected_long', 0)
            )
            dur_suffix = ''
            if dur_total > 0:
                parts = []
                if dstats.get('stalta_rejected_short', 0):
                    parts.append(f"short_stalta={dstats['stalta_rejected_short']}")
                if dstats.get('stalta_rejected_long', 0):
                    parts.append(f"long_stalta={dstats['stalta_rejected_long']}")
                if dstats.get('env_rejected_short', 0):
                    parts.append(f"short_env={dstats['env_rejected_short']}")
                if dstats.get('env_rejected_long', 0):
                    parts.append(f"long_env={dstats['env_rejected_long']}")
                dur_suffix = f", -{dur_total} dur [{', '.join(parts)}]"

            self.logger.info(
                "[REDPy] %s | +%d triggers (+%d junk%s) | totals: orphans=%d, "
                "repeaters=%d, families=%d (%.2f s)",
                label,
                d_trig,
                d_junk,
                dur_suffix,
                len(self._detector.get('otable')),
                len(self._detector.get('rtable')),
                len(self._detector),
                dt_wall,
            )

            # Optional mid-run incremental HTML/PNG checkpoint
            if (
                checkpoint_n > 0
                and (self._window_count % checkpoint_n == 0)
                and bool(self.pref_manager.get_value('generate_outputs'))
                and len(self._detector.get('ttable')) > 0
            ):
                self.logger.info(
                    "RedpyDetectorNode: Generating mid-run checkpoint outputs (window %d)...",
                    self._window_count,
                )
                redpy.update.reorder_families(self._detector)
                self._detector.output(
                    catalogs=bool(self.pref_manager.get_value('output_catalogs')),
                    timelines=bool(self.pref_manager.get_value('output_timelines')),
                    images=bool(self.pref_manager.get_value('output_images')),
                    html=bool(self.pref_manager.get_value('output_html')),
                )

        # Release stream reference after window finishes to keep RAM bounded
        self._adapter.set_stream(None, event_list=None)

    def cleanup(self, origin_resource=None):
        ''' Finalize families, generate REDPy & pSysmon outputs, and close HDF5. '''
        if self._detector is None:
            self.initialized = False
            return

        import redpy.update

        fft_workers = int(self.pref_manager.get_value('fft_workers') or 4)
        try:
            with redpy_runtime_context(fft_workers=fft_workers):
                if len(self._detector) > 0:
                    redpy.update.reorder_families(self._detector)

                if bool(self.pref_manager.get_value('generate_outputs')):
                    if len(self._detector.get('ttable')) > 0:
                        self.logger.info("RedpyDetectorNode: Generating final REDPy outputs...")
                        self._detector.output(
                            catalogs=bool(self.pref_manager.get_value('output_catalogs')),
                            timelines=bool(self.pref_manager.get_value('output_timelines')),
                            images=bool(self.pref_manager.get_value('output_images')),
                            html=bool(self.pref_manager.get_value('output_html')),
                        )
                    else:
                        self.logger.info(
                            "RedpyDetectorNode: No triggers recorded; skipping REDPy plot generation."
                        )

                if bool(self.pref_manager.get_value('export_result_bag')):
                    publish_redpy_results(
                        self._detector,
                        self.result_bag,
                        origin_name=self.name,
                        origin_resource=origin_resource,
                    )

                if bool(self.pref_manager.get_value('export_psysmon_event_catalog')):
                    export_to_psysmon_event_catalog(
                        detector=self._detector,
                        project=self.project,
                        catalog_name=self.pref_manager.get_value('psysmon_output_catalog_name'),
                        export_mode=self.pref_manager.get_value('psysmon_export_mode') or 'replace_catalog',
                        include_orphans=bool(self.pref_manager.get_value('include_orphans_in_catalog')),
                        log=self.logger,
                    )
        finally:
            try:
                self._detector.close()
            except Exception as exc:
                self.logger.warning("RedpyDetectorNode: Error closing HDF5 file: %s", exc)
            self._reset_runtime_state()
            self.initialized = False
