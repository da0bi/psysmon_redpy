# LICENSE
#
# This file is part of psysmon_redpy.
#
'''
Interactive REDPy STA/LTA, Network Coincidence, and Quality Control (Junk /
Teleseism) ViewPlugin for pSysmon TraceDisplay.

IMPORTANT: This module intentionally NEVER imports `redpy` (whose
`redpy.outputs.image` calls `matplotlib.use('agg')` on import). All STA/LTA,
coincidence triggering, gap checks, kurtosis, MAD outlier ratios, and
Frequency Index calculations use ObsPy, NumPy, and SciPy directly with exact
mathematical parity to REDPy v1.2.0, keeping TraceDisplay's WXAgg backend safe.
'''

import logging
import os

import numpy as np
from obspy.core.stream import Stream
from obspy.core.utcdatetime import UTCDateTime
from scipy.fft import rfft
from scipy.stats import kurtosis

import psysmon
import psysmon.core.preferences_manager as preferences_manager
from psysmon.core.plugins import ViewPlugin
from psysmon_redpy.redpy_duration import (
    analyze_channel_trigger_onsets,
    compute_obspy_cft,
    evaluate_network_envelope_duration,
    has_active_envelope_filter,
    normalize_duration_params,
    run_coincidence_trigger_with_duration_filters,
    validate_duration_bounds,
)
from psysmon_redpy.redpy_utils import (
    DEFAULT_WINLEN_SEC,
    TRIGGER_PRESET_KEYS,
    detect_stream_samprate,
    load_trigger_preset,
    normalize_location,
    save_trigger_preset,
    winlen_sec_to_samples,
)

if psysmon.wx_available:
    import wx
    from psysmon.artwork.icons import iconsBlack16 as icons
    import psysmon.gui.view.plotpanel as psy_plotpanel
    import psysmon.gui.view.viewnode as psy_viewnode

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Pure ObsPy / NumPy / SciPy REDPy Trigger & QC Math (Zero `redpy` imports)
# ---------------------------------------------------------------------------

def _unmask_and_prepare_stream(
    stream,
    apply_redpy_bandpass=False,
    fmin=1.0,
    fmax=10.0,
    samprate=0.0,
):
    ''' Prepare a copy of ``stream`` for REDPy STA/LTA & coincidence trigger.

    Safely splits/unmasks ``np.ma.MaskedArray`` traces (preserving zero gaps)
    and optionally applies REDPy's exact ``_filter_merge`` conditioning
    (detrend -> merge fill_value=0 -> 2-corner zero-phase bandpass -> restore
    zeros -> optional resample when ``samprate > 0``).
    '''
    work = Stream()
    if stream is None or len(stream) == 0:
        return work

    for tr in stream:
        if tr.stats.npts < 2:
            continue
        tc = tr.copy()
        tc.stats.location = normalize_location(tc.stats.location)
        if not tc.stats.network:
            tc.stats.network = 'XX'
        if isinstance(tc.data, np.ma.MaskedArray):
            tc.data = np.ma.filled(tc.data, 0.0)
        tc.data = np.asarray(tc.data, dtype=np.float64)
        tc.data = np.where(tc.data == -(2**31), 0.0, tc.data)
        tc.data = np.nan_to_num(tc.data, nan=0.0, posinf=0.0, neginf=0.0)
        work.append(tc)

    if len(work) == 0:
        return work

    if apply_redpy_bandpass:
        work = work.detrend()
        work = work.merge(method=1, fill_value=0.0)
        zeros = [np.where(tr.data == 0.0)[0] for tr in work]
        nyquist = min(tr.stats.sampling_rate for tr in work) / 2.0
        eff_fmax = min(float(fmax), max(0.5, nyquist * 0.99))
        eff_fmin = min(float(fmin), eff_fmax * 0.5)
        if eff_fmin < eff_fmax:
            work = work.filter(
                'bandpass',
                freqmin=eff_fmin,
                freqmax=eff_fmax,
                corners=2,
                zerophase=True,
            )
        target_sr = 0.0 if samprate is None else float(samprate)
        for i, tr in enumerate(work):
            if len(zeros[i]) > 0:
                tr.data[zeros[i]] = 0.0
            if target_sr > 0.0 and not np.isclose(tr.stats.sampling_rate, target_sr, rtol=1e-5):
                tr.resample(target_sr)
    else:
        work = work.merge(method=1, fill_value=0.0)

    return work


def compute_redpy_cft(trace, trigalg='classicstalta', swin=0.7, lwin=8.0):
    ''' Compute the exact ObsPy STA/LTA characteristic function used by REDPy. '''
    return compute_obspy_cft(trace, trigalg=trigalg, swin=swin, lwin=lwin)


def _gap_check_triggers(triggers, stream, winlen_sec, nstac):
    ''' Exact port of ``redpy.waveform._gap_check()`` (lines 502-524),
    per-trace sampling-rate aware and using O(W) zero counting.
    '''
    if not triggers:
        return []

    trace_win_meta = []
    for waves in stream:
        tr_sr = float(waves.stats.sampling_rate)
        if not np.isfinite(tr_sr) or tr_sr <= 0.0:
            continue
        tr_winlen = winlen_sec_to_samples(winlen_sec, tr_sr)
        eff_sec = tr_winlen / tr_sr
        trace_win_meta.append((
            waves,
            tr_winlen,
            0.01 * eff_sec,
            0.99 * eff_sec,
            int(tr_winlen / 5),
        ))

    kept = []
    for trig in triggers:
        n_gaps = 0
        trace_ids = trig.get('trace_ids', [])
        for waves, tr_winlen, winstart, winend, gap_thresh in trace_win_meta:
            if waves.id in trace_ids:
                pretrig = waves.slice(trig['time'] - winstart, trig['time']).data
                window = waves.slice(
                    trig['time'] - winstart, trig['time'] + winend
                ).data
                if np.any(pretrig == 0) or (
                    (len(window) > tr_winlen / 5)
                    and (int(np.count_nonzero(window == 0)) > gap_thresh)
                ):
                    n_gaps += 1
        if n_gaps < nstac:
            kept.append(trig)
    return kept


def _remove_duplicate_triggers(triggers, mintrig):
    ''' Exact port of ``redpy.update._find_duplicates()`` for in-window triggers. '''
    if len(triggers) <= 1:
        return list(triggers)
    trigs = list(triggers)
    for _ in range(2):
        if len(trigs) <= 1:
            break
        times = np.array([float(t['time'].timestamp) for t in trigs])
        order = np.argsort(times)
        spacing = np.diff(times[order])
        rank = np.arange(len(trigs))[order]
        idx = np.where(spacing < mintrig)[0]
        if len(idx) == 0:
            break
        dups = set(np.unique(np.max(np.vstack((rank[idx], rank[idx + 1])), axis=0)).tolist())
        trigs = [t for i, t in enumerate(trigs) if i not in dups]
    return trigs


def _calculate_fi_redpy(window, winlen, samprate, filomin, filomax, fiupmin, fiupmax):
    ''' Exact port of ``redpy.correlation._calculate_fi()`` (lines 348-376).

    NOTE: REDPy deliberately uses ``np.abs(np.real(fftwin[...]))`` (real part
    of ``scipy.fft.rfft(window)``), NOT complex magnitude.
    '''
    fftlen = int(winlen // 2 + 1)
    fftwin = np.reshape(rfft(window), (fftlen,))
    if len(window[window == 0]) >= int(winlen / 5):
        return np.nan, fftwin

    lo_s = int(filomin * winlen / samprate)
    lo_e = int(filomax * winlen / samprate)
    up_s = int(fiupmin * winlen / samprate)
    up_e = int(fiupmax * winlen / samprate)

    if lo_e <= lo_s or up_e <= up_s:
        return np.nan, fftwin

    upper_window = np.mean(np.abs(np.real(fftwin[up_s:up_e])))
    lower_window = np.mean(np.abs(np.real(fftwin[lo_s:lo_e])))
    if lower_window != 0:
        return float(np.log10(upper_window / lower_window)), fftwin
    return np.nan, fftwin


def _evaluate_trigger_qc(trig_time, stream, params):
    ''' Exact port of ``redpy.update.clean_junk()`` (lines 21-87) for one trigger.

    Slices each trace individually using its own native ``sampling_rate`` (zero
    full-stream copy, exact support for mixed-rate displays and station outages).
    '''
    raw_w = params.get('winlen_sec')
    winlen_sec = DEFAULT_WINLEN_SEC if raw_w is None else float(raw_w)
    n_ch = len(stream)

    kurtwin = float(params.get('kurtwin', 5.0))
    kurtmax = float(params.get('kurtmax', 80.0))
    kurtfmax = float(params.get('kurtfmax', 150.0))
    oratiomax = float(params.get('oratiomax', 0.20))
    telefi = float(params.get('telefi', -1.5))
    teleok = int(params.get('teleok', 2))
    ncor = int(params.get('ncor', min(int(params.get('nstac', 3)), n_ch)))
    filomin = float(params.get('filomin', 1.0))
    filomax = float(params.get('filomax', 2.5))
    fiupmin = float(params.get('fiupmin', 5.0))
    fiupmax = float(params.get('fiupmax', 10.0))

    n_junk = 0
    n_tele = 0
    fi_vals = []
    k_data_vals = []
    k_freq_vals = []
    o_ratio_vals = []

    for tr in stream:
        tr_sr = float(tr.stats.sampling_rate)
        if not np.isfinite(tr_sr) or tr_sr <= 0.0:
            fi_vals.append(float('nan'))
            k_data_vals.append(float('nan'))
            k_freq_vals.append(float('nan'))
            o_ratio_vals.append(float('nan'))
            continue

        tr_winlen = winlen_sec_to_samples(winlen_sec, tr_sr)
        ptrig = 1.5 * tr_winlen / tr_sr
        atrig = 3.0 * tr_winlen / tr_sr
        wshape = int((ptrig + atrig) * tr_sr) + 1
        start_sample = int(1.5 * tr_winlen)
        t_lo = trig_time - ptrig
        t_hi = trig_time + atrig + 2.0 / tr_sr

        sub = tr.slice(t_lo, t_hi)
        if sub.stats.npts == 0:
            # Station outage / non-overlapping trace: skip FFT while preserving n_ch
            fi_vals.append(float('nan'))
            k_data_vals.append(float('nan'))
            k_freq_vals.append(float('nan'))
            o_ratio_vals.append(float('nan'))
            continue

        sub = sub.copy()
        sub.trim(t_lo, t_hi, pad=True, fill_value=0.0)
        data = sub.data[:wshape].copy()
        if len(data) < wshape:
            data = np.pad(data, (0, wshape - len(data)))
        nonzero = data != 0
        if np.any(nonzero):
            data[nonzero] -= np.mean(data[nonzero])

        # Correlation window for FI and spectral kurtosis
        win_start = int(start_sample - tr_winlen / 10)
        win_end = win_start + tr_winlen
        prepad = max(0, -win_start)
        s0 = max(0, win_start)
        s1 = min(len(data), win_end)
        postpad = max(0, win_end - len(data))
        cwin = data[s0:s1]
        if prepad:
            cwin = np.concatenate((np.zeros(prepad), cwin))
        if postpad:
            cwin = np.concatenate((cwin, np.zeros(postpad)))

        fi_val, fftwin = _calculate_fi_redpy(
            cwin, tr_winlen, tr_sr, filomin, filomax, fiupmin, fiupmax
        )
        fi_vals.append(fi_val)
        if np.isfinite(fi_val) and fi_val < telefi:
            n_tele += 1

        data_cut = sub.slice(
            trig_time - kurtwin / 2.0,
            trig_time + kurtwin / 2.0,
        ).data
        k_data = np.nan
        k_freq = np.nan
        o_ratio = np.nan
        if len(data_cut) > 0 and np.sum(np.abs(data_cut)) > 0:
            k_data = float(kurtosis(data_cut))
            k_freq = float(kurtosis(np.abs(fftwin)))
            mad = float(np.nanmedian(np.abs(data - np.nanmedian(data))))
            if mad != 0.0:
                z_ratio = (data - np.nanmedian(data)) / mad
                o_ratio = float(len(z_ratio[z_ratio > 4.45]) / float(len(z_ratio)))
            if (
                (np.isfinite(k_data) and k_data >= kurtmax)
                or (np.isfinite(o_ratio) and o_ratio >= oratiomax)
                or (np.isfinite(k_freq) and k_freq >= kurtfmax)
            ):
                n_junk += 1

        k_data_vals.append(k_data)
        k_freq_vals.append(k_freq)
        o_ratio_vals.append(o_ratio)

    is_junk = n_junk >= max(1, min(ncor, n_ch))
    is_tele = n_tele >= max(1, min(teleok, n_ch))
    if is_junk and is_tele:
        status = 'both'
    elif is_junk:
        status = 'junk'
    elif is_tele:
        status = 'tele'
    else:
        status = 'accept'

    with np.errstate(invalid='ignore'):
        mean_fi = float(np.nanmean(fi_vals)) if fi_vals else float('nan')
        max_k_data = float(np.nanmax(k_data_vals)) if any(np.isfinite(k_data_vals)) else float('nan')
        max_k_freq = float(np.nanmax(k_freq_vals)) if any(np.isfinite(k_freq_vals)) else float('nan')
        max_o_ratio = float(np.nanmax(o_ratio_vals)) if any(np.isfinite(o_ratio_vals)) else float('nan')

    return {
        'status': status,
        'n_junk': n_junk,
        'n_tele': n_tele,
        'mean_fi': mean_fi,
        'max_k_data': max_k_data,
        'max_k_freq': max_k_freq,
        'max_o_ratio': max_o_ratio,
    }


def _detect_duplicate_traces(stream):
    ''' Detect identical traces (e.g., from ArrayStackingNode in replicate mode)
    that would artificially inflate network coincidence counts.
    '''
    if len(stream) < 2:
        return []
    sigs = {}
    dups = []
    for tr in stream:
        if tr.stats.npts < 16:
            continue
        sample = np.asarray(tr.data[:min(256, tr.stats.npts)], dtype=np.float64)
        key = (tr.stats.npts, round(float(np.mean(sample)), 8), round(float(np.std(sample)), 8), round(float(sample[len(sample)//2]), 8))
        if key in sigs and np.allclose(tr.data, sigs[key].data, rtol=1e-6, atol=1e-12):
            dups.append((sigs[key].id, tr.id))
        else:
            sigs[key] = tr
    return dups


def compute_network_triggers_and_qc(stream, params):
    ''' Compute per-channel STA/LTA CFs, single-channel trigger intervals
    (accepted and duration-rejected), network coincidence triggers (``nstac``),
    gap checks, duplicate pruning, optional physical envelope-duration filtering,
    and optional REDPy QC classifications across all traces in ``stream``.
    '''
    result = {
        'per_channel_cft': {},
        'per_channel_onsets': {},
        'per_channel_rejected_short': {},
        'per_channel_rejected_long': {},
        'network_triggers': [],
        'warnings': [],
        'effective_samprate': float('nan'),
        'effective_winlen': 0,
        'effective_winlen_sec': float('nan'),
    }
    if stream is None or len(stream) == 0:
        return result

    raw_sr = params.get('samprate')
    req_sr = 0.0 if raw_sr is None else float(raw_sr)
    work = _unmask_and_prepare_stream(
        stream,
        apply_redpy_bandpass=bool(params.get('apply_redpy_bandpass', False)),
        fmin=float(params.get('fmin', 1.0)),
        fmax=float(params.get('fmax', 10.0)),
        samprate=req_sr,
    )
    if len(work) == 0:
        return result

    ref_sr = detect_stream_samprate(work, log=logger)
    if ref_sr is None:
        return result

    # Warn if identical stacked traces exist (ArrayStackingNode replicate mode)
    dup_pairs = _detect_duplicate_traces(work)
    if dup_pairs:
        msg = (
            f"Detected {len(dup_pairs)} identical duplicate trace(s) "
            f"(e.g. {dup_pairs[0][0]} == {dup_pairs[0][1]}). "
            "If ArrayStackingNode is in 'replicate' mode, display 1 channel per "
            "array or scale nstac accordingly."
        )
        result['warnings'].append(msg)
        logger.warning("RedpyTriggerView: %s", msg)

    trigalg = str(params.get('trigalg', 'classicstalta'))
    swin = float(params.get('swin', 0.7))
    lwin = float(params.get('lwin', 8.0))
    trigon = float(params.get('trigon', 3.0))
    trigoff = float(params.get('trigoff', 2.0))
    nstac = max(1, min(int(params.get('nstac', 3)), len(work)))
    raw_w = params.get('winlen_sec')
    winlen_sec = DEFAULT_WINLEN_SEC if raw_w is None else float(raw_w)
    ref_winlen = winlen_sec_to_samples(winlen_sec, ref_sr)
    eff_winlen_sec = float(ref_winlen) / ref_sr
    result['effective_samprate'] = ref_sr
    result['effective_winlen'] = ref_winlen
    result['effective_winlen_sec'] = eff_winlen_sec

    enforce_edge = bool(params.get('enforce_edge_margin', False))
    eval_qc = bool(params.get('show_qc_classification', True))
    dur_params = normalize_duration_params(params)
    eval_env = has_active_envelope_filter(dur_params)

    # Validate duration bounds and trigon >= trigoff
    result['warnings'].extend(
        validate_duration_bounds(
            dur_params, trigon=trigon, trigoff=trigoff, log=logger
        )
    )

    # 1. Single-pass per-channel CFs & Layer 1 STA/LTA trigger-length analysis
    masked_cft_stream = Stream()
    for tr in work:
        cft = compute_obspy_cft(tr, trigalg=trigalg, swin=swin, lwin=lwin)
        fs = float(tr.stats.sampling_rate)
        t0_ts = float(tr.stats.starttime.timestamp)
        times = t0_ts + np.arange(len(cft), dtype=np.float64) / fs
        acc, rej_s, rej_l, masked_cft = analyze_channel_trigger_onsets(
            cft,
            fs=fs,
            starttime_ts=t0_ts,
            trigon=trigon,
            trigoff=trigoff,
            min_trigger_length=dur_params['min_trigger_length'],
            max_trigger_length=dur_params['max_trigger_length'],
            delete_long_trigger=dur_params['delete_long_trigger'],
        )
        key = (
            tr.stats.network,
            tr.stats.station,
            normalize_location(tr.stats.location),
            tr.stats.channel,
        )
        result['per_channel_cft'][key] = (times, cft)
        result['per_channel_onsets'][key] = acc
        result['per_channel_rejected_short'][key] = rej_s
        result['per_channel_rejected_long'][key] = rej_l

        cft_tr = tr.copy()
        cft_tr.data = masked_cft
        masked_cft_stream.append(cft_tr)

    # 2. Network coincidence trigger (reusing single-pass masked CFs)
    try:
        triggers, _st_stats = run_coincidence_trigger_with_duration_filters(
            work,
            trigalg=trigalg,
            trigon=trigon,
            trigoff=trigoff,
            nstac=nstac,
            swin=swin,
            lwin=lwin,
            min_trigger_length=dur_params['min_trigger_length'],
            max_trigger_length=dur_params['max_trigger_length'],
            delete_long_trigger=dur_params['delete_long_trigger'],
            precomputed_cft_stream=masked_cft_stream,
        )
    except Exception as exc:
        logger.warning("RedpyTriggerView: coincidence_trigger failed: %s", exc)
        triggers = []

    triggers = _gap_check_triggers(triggers, work, winlen_sec, nstac)

    if enforce_edge and len(work) > 0:
        atrig = 3.0 * eff_winlen_sec
        t_start = min(tr.stats.starttime for tr in work)
        t_end = max(tr.stats.endtime for tr in work)
        triggers = [
            t for t in triggers
            if (t_start + atrig <= t['time'] < t_end - atrig)
        ]

    mintrig = 0.75 * eff_winlen_sec
    triggers = _remove_duplicate_triggers(triggers, mintrig)

    # 3. Layer 2 physical envelope-duration filter + optional REDPy Junk / Teleseism QC
    for trig in triggers:
        entry = {
            'time': trig['time'],
            'timestamp': float(trig['time'].timestamp),
            'coincidence_sum': int(trig.get('coincidence_sum', nstac)),
            'trace_ids': list(trig.get('trace_ids', [])),
            'status': 'accept',
            'env_duration_sec': float('nan'),
            'mean_fi': float('nan'),
            'max_k_data': float('nan'),
            'max_k_freq': float('nan'),
            'max_o_ratio': float('nan'),
            'win_start': float(trig['time'].timestamp) - 0.1 * eff_winlen_sec,
            'win_end': float(trig['time'].timestamp) + 0.9 * eff_winlen_sec,
        }
        # Layer 2 runs independently of show_qc_classification whenever bounds > 0
        if eval_env:
            env_info = evaluate_network_envelope_duration(
                trig_time=trig['time'],
                trace_ids=entry['trace_ids'],
                stream=work,
                params=dur_params,
                swin=swin,
            )
            entry['env_duration_sec'] = env_info['median_duration_sec']
            if env_info['status'] in ('short_env', 'long_env'):
                entry['status'] = env_info['status']

        if entry['status'] == 'accept' and eval_qc:
            qc_info = _evaluate_trigger_qc(trig['time'], work, params)
            entry.update(qc_info)
        result['network_triggers'].append(entry)

    return result


def decimate_minmax_for_plot(times, values, max_points=100000):
    ''' Peak-preserving min-max decimation for responsive WXAgg rendering on
    wide windows (e.g., 24h at 100-400 Hz). Trigger/QC math always runs on
    full-resolution arrays.
    '''
    n = len(values)
    if n <= max_points or max_points < 4:
        return times, values

    n_bins = max_points // 2
    edges = np.linspace(0, n, n_bins + 1, dtype=np.int64)
    out_t = np.empty(n_bins * 2, dtype=np.float64)
    out_v = np.empty(n_bins * 2, dtype=np.float64)

    for i in range(n_bins):
        s = edges[i]
        e = edges[i + 1]
        if e <= s:
            e = min(s + 1, n)
        seg = values[s:e]
        i_min = s + int(np.argmin(seg))
        i_max = s + int(np.argmax(seg))
        if i_min <= i_max:
            out_t[2 * i], out_v[2 * i] = times[i_min], values[i_min]
            out_t[2 * i + 1], out_v[2 * i + 1] = times[i_max], values[i_max]
        else:
            out_t[2 * i], out_v[2 * i] = times[i_max], values[i_max]
            out_t[2 * i + 1], out_v[2 * i + 1] = times[i_min], values[i_min]

    return out_t, out_v


def _cull_viewport_spans(spans, x_limits, max_spans=2000):
    ''' Filter interval spans to visible viewport and cap count for WXAgg speed. '''
    if not spans:
        return []
    if x_limits is not None and len(x_limits) == 2:
        xl, xr = float(x_limits[0]), float(x_limits[1])
        visible = [(a, b) for (a, b) in spans if b >= xl and a <= xr]
    else:
        visible = list(spans)
    if len(visible) > max_spans:
        return visible[:max_spans]
    return visible


# ---------------------------------------------------------------------------
# TraceDisplay ViewPlugin & ViewNode (wxPython GUI)
# ---------------------------------------------------------------------------

if psysmon.wx_available:

    class RedpyTriggerView(ViewPlugin):
        ''' Interactive TraceDisplay ViewPlugin for visual optimization of
        REDPy STA/LTA, network coincidence (nstac), and Junk/Teleseism QC
        parameters with direct JSON preset export to RedpyDetectorNode.
        '''
        nodeClass = 'TraceDisplay'

        def __init__(self):
            ViewPlugin.__init__(
                self,
                name='REDPy STA/LTA',
                category='view',
                tags=['redpy', 'sta/lta', 'trigger', 'qc'],
            )
            self.logger = psysmon.get_logger(self)
            # Safely resolve ribbon icon from iconsBlack16
            self.icons['active'] = (
                getattr(icons, 'hand_pro_icon_16', None)
                or getattr(icons, 'waveform_icon_16', None)
            )
            # Mirror DetectStaLta (CTRL+D / ALT+D) without conflict.
            # In wxPython, 'CTRL+R' / 'ALT+R' bind to lowercase 'r' (no Shift)
            # and display as Ctrl+R / Alt+R in TraceDisplay menus.
            self.accelerator_string = 'CTRL+R'
            self.pref_accelerator_string = 'ALT+R'
            self._last_preset_dir = ''
            self._last_preset_file = 'redpy_trigger_preset.json'

            self._create_preferences()

        def _create_preferences(self):
            pref_page = self.pref_manager.add_page('Preferences')

            # Group 1: Trigger
            trig_group = pref_page.add_group('REDPy Trigger')
            trig_group.add_item(preferences_manager.SingleChoicePrefItem(
                name='trigalg',
                label='algorithm',
                limit=('classicstalta', 'recstalta', 'delayedstalta'),
                value='classicstalta',
                tool_tip='ObsPy STA/LTA algorithm used by REDPy coincidence_trigger().',
            ))
            trig_group.add_item(preferences_manager.FloatSpinPrefItem(
                name='swin',
                label='STA window (swin) [s]',
                value=0.7,
                limit=(0.05, 600.0),
                increment=0.1,
                digits=2,
                tool_tip='Short-term average window length in seconds.',
            ))
            trig_group.add_item(preferences_manager.FloatSpinPrefItem(
                name='lwin',
                label='LTA window (lwin) [s]',
                value=8.0,
                limit=(0.5, 3600.0),
                increment=0.5,
                digits=2,
                tool_tip='Long-term average window length in seconds.',
            ))
            trig_group.add_item(preferences_manager.FloatSpinPrefItem(
                name='trigon',
                label='trigger ON (trigon)',
                value=3.0,
                limit=(0.1, 100.0),
                increment=0.2,
                digits=2,
                tool_tip='STA/LTA threshold to trigger ON.',
            ))
            trig_group.add_item(preferences_manager.FloatSpinPrefItem(
                name='trigoff',
                label='trigger OFF (trigoff)',
                value=2.0,
                limit=(0.1, 100.0),
                increment=0.2,
                digits=2,
                tool_tip='STA/LTA threshold to trigger OFF.',
            ))
            trig_group.add_item(preferences_manager.IntegerSpinPrefItem(
                name='nstac',
                label='coincidence stations (nstac)',
                value=3,
                limit=(1, 100),
                tool_tip='Minimum number of coinciding channels required for a network trigger.',
            ))
            trig_group.add_item(preferences_manager.FloatSpinPrefItem(
                name='winlen_sec',
                label='corr window [s]',
                value=DEFAULT_WINLEN_SEC,
                limit=(0.2, 600.0),
                increment=0.5,
                digits=2,
                tool_tip=(
                    'REDPy repeating-family cross-correlation window [trig - 0.1*W, trig + 0.9*W]\n'
                    'in seconds. Converted dynamically from actual data sampling rate to an even\n'
                    'fast-FFT sample count (also defines mintrig = 0.75*W and QC/FI window).'
                ),
            ))
            trig_group.add_item(preferences_manager.FloatSpinPrefItem(
                name='min_trigger_length',
                label='min trigger length [s] (0=off)',
                value=0.0,
                limit=(0.0, 600.0),
                increment=0.5,
                digits=2,
                tool_tip=(
                    'Drop single-station STA/LTA intervals shorter than this duration [s] before\n'
                    'network coincidence (0.0 = disabled / exact upstream REDPy behavior).'
                ),
            ))
            trig_group.add_item(preferences_manager.FloatSpinPrefItem(
                name='max_trigger_length',
                label='max trigger length [s] (0=off)',
                value=0.0,
                limit=(0.0, 3600.0),
                increment=1.0,
                digits=2,
                tool_tip=(
                    'Maximum single-station STA/LTA trigger duration [s] (0.0 = disabled / exact\n'
                    'upstream REDPy behavior). Shown as hatched red-orange spans when deleted.'
                ),
            ))
            trig_group.add_item(preferences_manager.CheckBoxPrefItem(
                name='delete_long_trigger',
                label='delete long triggers (vs. truncate)',
                value=True,
                tool_tip=(
                    'Active only when max_trigger_length > 0. Checked: delete entire long single-station\n'
                    'trigger before coincidence sum. Unchecked: ObsPy truncate/force-release at max length.'
                ),
            ))

            # Group 2: Optional REDPy Filter Preview
            filt_group = pref_page.add_group('Filter Preview')
            filt_group.add_item(preferences_manager.CheckBoxPrefItem(
                name='apply_redpy_bandpass',
                label='apply REDPy bandpass & resample',
                value=False,
                tool_tip=(
                    'Leave unchecked when already filtering in TraceDisplay Processing Stack.\n'
                    'Check to preview REDPy standalone 2-corner zero-phase [fmin, fmax] bandpass.'
                ),
            ))
            filt_group.add_item(preferences_manager.FloatSpinPrefItem(
                name='samprate',
                label='samprate [Hz] (0=native)',
                value=0.0,
                limit=(0.0, 2000.0),
                increment=10.0,
                digits=1,
                tool_tip=(
                    'Target REDPy sampling rate [Hz] when applying REDPy bandpass/resample.\n'
                    '0.0 = keep native data sampling rate (bandpass without resampling).'
                ),
            ))
            filt_group.add_item(preferences_manager.FloatSpinPrefItem(
                name='fmin',
                label='fmin [Hz]',
                value=1.0,
                limit=(0.01, 500.0),
                increment=0.5,
                digits=2,
                tool_tip='Lower corner frequency for REDPy bandpass filter (Hz).',
            ))
            filt_group.add_item(preferences_manager.FloatSpinPrefItem(
                name='fmax',
                label='fmax [Hz]',
                value=10.0,
                limit=(0.1, 1000.0),
                increment=0.5,
                digits=2,
                tool_tip='Upper corner frequency for REDPy bandpass filter (Hz).',
            ))

            # Group 3: Quality Control (Junk / Teleseism)
            qc_group = pref_page.add_group('Quality Control')
            qc_group.add_item(preferences_manager.CheckBoxPrefItem(
                name='show_qc_classification',
                label='classify Junk / Teleseisms',
                value=True,
                tool_tip='Color-code network triggers: green=accept, red=junk, purple=teleseism.',
            ))
            qc_group.add_item(preferences_manager.FloatSpinPrefItem(
                name='kurtwin',
                label='kurtosis window [s]',
                value=5.0,
                limit=(0.5, 120.0),
                increment=0.5,
                digits=1,
                tool_tip='Waveform kurtosis window centered on trigger (s).',
            ))
            qc_group.add_item(preferences_manager.FloatSpinPrefItem(
                name='kurtmax',
                label='kurtmax (time)',
                value=80.0,
                limit=(1.0, 10000.0),
                increment=5.0,
                digits=1,
                tool_tip='Time-domain kurtosis spike rejection threshold.',
            ))
            qc_group.add_item(preferences_manager.FloatSpinPrefItem(
                name='kurtfmax',
                label='kurtfmax (freq)',
                value=150.0,
                limit=(1.0, 10000.0),
                increment=10.0,
                digits=1,
                tool_tip='Spectral kurtosis harmonic-noise rejection threshold.',
            ))
            qc_group.add_item(preferences_manager.FloatSpinPrefItem(
                name='oratiomax',
                label='oratiomax',
                value=0.20,
                limit=(0.01, 1.0),
                increment=0.05,
                digits=2,
                tool_tip='Maximum MAD outlier ratio (1.0 disables kurtosis checks).',
            ))
            qc_group.add_item(preferences_manager.FloatSpinPrefItem(
                name='filomin',
                label='FI low min [Hz]',
                value=1.0,
                limit=(0.01, 500.0),
                increment=0.5,
                digits=2,
                tool_tip='Lower frequency limit of lower FI band (Hz).',
            ))
            qc_group.add_item(preferences_manager.FloatSpinPrefItem(
                name='filomax',
                label='FI low max [Hz]',
                value=2.5,
                limit=(0.05, 500.0),
                increment=0.5,
                digits=2,
                tool_tip='Upper frequency limit of lower FI band (Hz).',
            ))
            qc_group.add_item(preferences_manager.FloatSpinPrefItem(
                name='fiupmin',
                label='FI upper min [Hz]',
                value=5.0,
                limit=(0.05, 500.0),
                increment=0.5,
                digits=2,
                tool_tip='Lower frequency limit of upper FI band (Hz).',
            ))
            qc_group.add_item(preferences_manager.FloatSpinPrefItem(
                name='fiupmax',
                label='FI upper max [Hz]',
                value=10.0,
                limit=(0.1, 1000.0),
                increment=0.5,
                digits=2,
                tool_tip='Upper frequency limit of upper FI band (Hz).',
            ))
            qc_group.add_item(preferences_manager.FloatSpinPrefItem(
                name='telefi',
                label='teleseism FI (telefi)',
                value=-1.5,
                limit=(-10.0, 10.0),
                increment=0.1,
                digits=2,
                tool_tip='Frequency index below which a channel flags teleseismic energy.',
            ))
            qc_group.add_item(preferences_manager.IntegerSpinPrefItem(
                name='teleok',
                label='teleseism channels (teleok)',
                value=2,
                limit=(1, 100),
                tool_tip='Number of low-FI channels required to classify as teleseism.',
            ))
            qc_group.add_item(preferences_manager.CheckBoxPrefItem(
                name='enforce_edge_margin',
                label='enforce atrig edge cutoff',
                value=False,
                tool_tip='Discard triggers within atrig of window edges (off by default for tight zooms).',
            ))

            # Group 4: Envelope Duration Filter (collapsible FoldPanel section)
            env_group = pref_page.add_group('Envelope Duration')
            env_group.add_item(preferences_manager.FloatSpinPrefItem(
                name='env_min_duration',
                label='min envelope dur [s] (0=off)',
                value=0.0,
                limit=(0.0, 600.0),
                increment=0.5,
                digits=2,
                tool_tip=(
                    'Reject network triggers whose median physical waveform envelope duration\n'
                    'D_env < env_min_duration [s] (0.0 = disabled). Shown as cyan dash-dot line.'
                ),
            ))
            env_group.add_item(preferences_manager.FloatSpinPrefItem(
                name='env_max_duration',
                label='max envelope dur [s] (0=off)',
                value=0.0,
                limit=(0.0, 3600.0),
                increment=5.0,
                digits=2,
                tool_tip=(
                    'Reject network triggers whose median physical waveform envelope duration\n'
                    'D_env > env_max_duration [s] (0.0 = disabled). Shown as dark-orange dash-dot line.'
                ),
            ))
            env_group.add_item(preferences_manager.FloatSpinPrefItem(
                name='env_snr_factor',
                label='envelope SNR threshold',
                value=2.5,
                limit=(1.1, 50.0),
                increment=0.25,
                digits=2,
                tool_tip='Envelope amplitude multiplier above frozen pre-event noise median (E_thr = factor * E_noise).',
            ))
            env_group.add_item(preferences_manager.FloatSpinPrefItem(
                name='env_smooth_sec',
                label='envelope RMS smooth [s]',
                value=0.25,
                limit=(0.05, 10.0),
                increment=0.05,
                digits=2,
                tool_tip='Moving-RMS smoothing window W_smooth [s]. Keep below 0.5 * env_min_duration for sharp short rejection.',
            ))
            env_group.add_item(preferences_manager.FloatSpinPrefItem(
                name='env_gap_tolerance_sec',
                label='envelope dip tol [s]',
                value=2.0,
                limit=(0.1, 30.0),
                increment=0.5,
                digits=2,
                tool_tip='Maximum quiet dip below E_thr bridged inside an event (P-S gaps & coda troughs; never added to D_env).',
            ))
            env_group.add_item(preferences_manager.FloatSpinPrefItem(
                name='env_noise_pre_sec',
                label='pre-event noise [s]',
                value=10.0,
                limit=(1.0, 300.0),
                increment=2.0,
                digits=1,
                tool_tip='Length of isolated pre-event noise baseline window ending max(1.0, 0.5*W_smooth) before trigger.',
            ))

            # Group 5: Display & Actions
            disp_group = pref_page.add_group('Display & Actions')
            disp_group.add_item(preferences_manager.CheckBoxPrefItem(
                name='show_channel_triggers',
                label='shade channel trigger spans',
                value=True,
                tool_tip=(
                    'Highlight individual channel trigger-on/off intervals: yellow=accepted,\n'
                    'hatched slate-blue=too short, hatched red-orange=too long.'
                ),
            ))
            disp_group.add_item(preferences_manager.CheckBoxPrefItem(
                name='show_corr_window',
                label='shade corr window',
                value=True,
                tool_tip='Shade repeating-family correlation window [trig - 0.1*W, trig + 0.9*W] on accepted triggers.',
            ))
            disp_group.add_item(preferences_manager.CheckBoxPrefItem(
                name='show_qc_labels',
                label='show FI / kurtosis / D labels',
                value=False,
                tool_tip='Annotate network triggers with compact FI, kurtosis, and envelope duration (D=...s) values.',
            ))
            disp_group.add_item(preferences_manager.SingleChoicePrefItem(
                name='y_scale',
                label='y-axis scale',
                limit=('linear', 'log'),
                value='linear',
                tool_tip='Linear or logarithmic y-axis for the STA/LTA characteristic function.',
            ))
            disp_group.add_item(preferences_manager.ActionItem(
                name='recompute_redraw',
                label='Recompute & Redraw',
                mode='button',
                action=self.on_recompute_redraw,
                tool_tip='Recompute STA/LTA, network coincidence, and QC on the current stream.',
            ))
            disp_group.add_item(preferences_manager.ActionItem(
                name='load_preset',
                label='Load Trigger Preset (.json)',
                mode='button',
                action=self.on_load_preset,
                tool_tip=(
                    'Import REDPy trigger, winlen_sec, duration, QC, and optional Filter Preview\n'
                    'settings from a .json preset file and immediately update all fields.'
                ),
            ))
            disp_group.add_item(preferences_manager.ActionItem(
                name='save_preset',
                label='Save Trigger Preset (.json)',
                mode='button',
                action=self.on_save_preset,
                tool_tip=(
                    'Export optimized trigger, winlen_sec, duration, and QC settings to JSON\n'
                    'for RedpyDetectorNode (includes samprate/fmin/fmax only when Filter Preview is checked).'
                ),
            ))

        def _collect_params(self):
            keys = list(TRIGGER_PRESET_KEYS) + [
                'apply_redpy_bandpass',
                'show_qc_classification',
                'enforce_edge_margin',
                'show_channel_triggers',
                'show_corr_window',
                'show_qc_labels',
                'y_scale',
            ]
            return {k: self.pref_manager.get_value(k) for k in keys}

        def _prepare_preset_params(self):
            ''' Build preset dict for JSON export, omitting inactive Filter Preview keys. '''
            params = self._collect_params()
            if not params.get('apply_redpy_bandpass', False):
                for key in ('samprate', 'fmin', 'fmax'):
                    params.pop(key, None)
            return params

        def _get_preset_dialog_defaults(self):
            ''' Resolve valid default directory and filename for Load/Save preset dialogs. '''
            default_dir = self._last_preset_dir or ''
            if not default_dir and self.parent is not None and getattr(self.parent, 'project', None) is not None:
                default_dir = getattr(self.parent.project, 'projectDir', '') or ''
            if default_dir and not os.path.isdir(default_dir):
                default_dir = ''
            default_file = self._last_preset_file or 'redpy_trigger_preset.json'
            return default_dir, default_file

        def _flush_pending_gui_edits(self):
            ''' Commit any uncommitted typed edits in FloatSpin / SpinCtrl widgets. '''
            for page in self.pref_manager.pages:
                for group in page.groups:
                    for item in group.items:
                        if isinstance(item, preferences_manager.ActionItem):
                            continue
                        for field in list(getattr(item, 'gui_element', [])):
                            try:
                                if not field:
                                    continue
                                ctrl = getattr(field, 'controlElement', None)
                                if ctrl is None:
                                    continue
                                if hasattr(ctrl, 'SyncSpinToText'):
                                    txt = getattr(ctrl, '_textctrl', None)
                                    if txt is not None and hasattr(txt, 'IsModified') and txt.IsModified():
                                        try:
                                            ctrl.SyncSpinToText(False, force_valid=True)
                                        except TypeError:
                                            ctrl.SyncSpinToText(False)
                                        if hasattr(field, 'setPrefValue'):
                                            field.setPrefValue()
                                elif isinstance(ctrl, wx.SpinCtrl) and hasattr(field, 'setPrefValue'):
                                    field.setPrefValue()
                            except RuntimeError:
                                continue

        def _coerce_pref_value(self, item, raw_val):
            ''' Validate and coerce an imported JSON value to match a PreferenceItem. '''
            mode = getattr(item, 'mode', '')
            limit = getattr(item, 'limit', None)

            if mode == 'float_spin':
                if isinstance(raw_val, bool):
                    self.logger.warning(
                        "RedpyTriggerView: Ignoring boolean value %r for float parameter '%s'.",
                        raw_val, item.name,
                    )
                    return False, None
                try:
                    val = float(raw_val)
                except (TypeError, ValueError):
                    self.logger.warning(
                        "RedpyTriggerView: Ignoring non-numeric value %r for '%s'.",
                        raw_val, item.name,
                    )
                    return False, None
                if not np.isfinite(val):
                    self.logger.warning(
                        "RedpyTriggerView: Ignoring non-finite value %r for '%s'.",
                        raw_val, item.name,
                    )
                    return False, None
                if isinstance(limit, (tuple, list)) and len(limit) == 2:
                    lo, hi = limit
                    clamped = val
                    if lo is not None and clamped < float(lo):
                        clamped = float(lo)
                    if hi is not None and clamped > float(hi):
                        clamped = float(hi)
                    if clamped != val:
                        self.logger.warning(
                            "RedpyTriggerView: Clamped '%s' from %g to %g (limit=%s).",
                            item.name, val, clamped, limit,
                        )
                        val = clamped
                return True, val

            if mode == 'integer_spin':
                if isinstance(raw_val, bool):
                    self.logger.warning(
                        "RedpyTriggerView: Ignoring boolean value %r for integer parameter '%s'.",
                        raw_val, item.name,
                    )
                    return False, None
                try:
                    fval = float(raw_val)
                except (TypeError, ValueError):
                    self.logger.warning(
                        "RedpyTriggerView: Ignoring non-numeric value %r for '%s'.",
                        raw_val, item.name,
                    )
                    return False, None
                if not np.isfinite(fval):
                    return False, None
                val = int(round(fval))
                if isinstance(limit, (tuple, list)) and len(limit) == 2:
                    lo, hi = limit
                    clamped = val
                    if lo is not None and clamped < int(lo):
                        clamped = int(lo)
                    if hi is not None and clamped > int(hi):
                        clamped = int(hi)
                    if clamped != val:
                        self.logger.warning(
                            "RedpyTriggerView: Clamped '%s' from %d to %d (limit=%s).",
                            item.name, val, clamped, limit,
                        )
                        val = clamped
                return True, val

            if mode == 'checkbox':
                if isinstance(raw_val, bool):
                    return True, raw_val
                if isinstance(raw_val, (int, float)):
                    return True, bool(raw_val)
                if isinstance(raw_val, str):
                    low = raw_val.strip().lower()
                    if low in ('true', '1', 'yes', 'on'):
                        return True, True
                    if low in ('false', '0', 'no', 'off'):
                        return True, False
                self.logger.warning(
                    "RedpyTriggerView: Ignoring invalid boolean value %r for '%s'.",
                    raw_val, item.name,
                )
                return False, None

            if mode == 'single_choice':
                val = str(raw_val)
                if limit is not None and val not in limit:
                    self.logger.warning(
                        "RedpyTriggerView: Ignoring unsupported choice %r for '%s' (allowed=%s).",
                        val, item.name, limit,
                    )
                    return False, None
                return True, val

            return True, raw_val

        def _safe_set_pref_value(self, key, val):
            ''' Prune any stale wx widget references and update preference + live GUI. '''
            for cur_item in self.pref_manager.get_item(key):
                if getattr(cur_item, 'gui_element', None):
                    cur_item.gui_element = [e for e in cur_item.gui_element if e]
            self.pref_manager.set_value(key, val)

        def apply_preset_dict(self, preset_vals):
            ''' Apply a dictionary of REDPy trigger preset parameters to preferences & GUI.

            Updates only recognized ``TRIGGER_PRESET_KEYS`` present in ``preset_vals``
            (leaving omitted keys and display-only toggles untouched) and automatically
            syncs ``apply_redpy_bandpass`` based on whether ``fmin``/``fmax``/``samprate``
            are included in the preset.
            '''
            if not isinstance(preset_vals, dict):
                raise ValueError("Trigger preset must be a JSON object (dict).")

            applied = []
            for key in TRIGGER_PRESET_KEYS:
                if key not in preset_vals:
                    continue
                items = self.pref_manager.get_item(key)
                if not items:
                    continue
                ok, coerced = self._coerce_pref_value(items[0], preset_vals[key])
                if not ok:
                    continue
                self._safe_set_pref_value(key, coerced)
                applied.append(key)

            if applied:
                has_filter_keys = any(k in applied for k in ('fmin', 'fmax', 'samprate'))
                self._safe_set_pref_value('apply_redpy_bandpass', has_filter_keys)

            return applied

        def load_preset_file(self, filepath):
            ''' Load a REDPy trigger preset JSON file into preferences, update GUI, and redraw. '''
            loaded = load_trigger_preset(filepath)
            if not loaded:
                raise ValueError(
                    f"No recognized REDPy trigger preset keys found in {filepath}."
                )
            applied = self.apply_preset_dict(loaded)
            if not applied:
                raise ValueError(
                    f"No valid REDPy trigger preset values could be applied from {filepath}."
                )

            abs_path = os.path.abspath(filepath)
            self._last_preset_dir = os.path.dirname(abs_path)
            self._last_preset_file = os.path.basename(abs_path)
            filter_on = bool(self.pref_manager.get_value('apply_redpy_bandpass'))
            self.logger.info(
                "Loaded %d REDPy trigger preset parameters from %s (Filter Preview: %s)",
                len(applied),
                abs_path,
                'ON' if filter_on else 'OFF',
            )
            if self.active and self.parent is not None:
                self.on_recompute_redraw()
            return applied

        def _log_analysis_summary(self, analysis):
            eff_sr = analysis.get('effective_samprate', float('nan'))
            eff_w = analysis.get('effective_winlen', 0)
            eff_s = analysis.get('effective_winlen_sec', float('nan'))
            if eff_w > 0 and np.isfinite(eff_sr) and np.isfinite(eff_s):
                self.logger.info(
                    "RedpyTriggerView: %d triggers | fs=%.2f Hz, winlen=%d smp (%.2f s)",
                    len(analysis.get('network_triggers', [])),
                    eff_sr,
                    eff_w,
                    eff_s,
                )

        def on_recompute_redraw(self, event=None):
            ''' Recompute & redraw REDPy STA/LTA views without re-reading disk. '''
            self._flush_pending_gui_edits()
            if self.parent is not None:
                self.plot(self.parent.displayManager, self.parent.dataManager)

        def on_load_preset(self, event=None):
            ''' Import REDPy trigger/filter/QC preferences from a JSON preset file. '''
            default_dir, default_file = self._get_preset_dialog_defaults()
            dlg = wx.FileDialog(
                parent=self.parent,
                message='Load REDPy Trigger Preset (.json)',
                defaultDir=default_dir,
                defaultFile=default_file,
                wildcard='JSON preset files (*.json)|*.json|All files (*.*)|*.*',
                style=wx.FD_OPEN | wx.FD_FILE_MUST_EXIST,
            )
            path = None
            try:
                if dlg.ShowModal() == wx.ID_OK:
                    path = dlg.GetPath()
            finally:
                dlg.Destroy()

            if path:
                try:
                    self.load_preset_file(path)
                except Exception as exc:
                    self.logger.warning(
                        "Failed loading REDPy trigger preset from %s: %s", path, exc
                    )
                    wx.MessageBox(
                        f"Could not load REDPy trigger preset:\n{exc}",
                        caption='REDPy Trigger Preset Import',
                        style=wx.OK | wx.ICON_WARNING,
                        parent=self.parent,
                    )

        def on_save_preset(self, event=None):
            ''' Save current REDPy trigger/filter/QC preferences as a JSON preset. '''
            self._flush_pending_gui_edits()
            default_dir, default_file = self._get_preset_dialog_defaults()
            dlg = wx.FileDialog(
                parent=self.parent,
                message='Save REDPy Trigger Preset (.json)',
                defaultDir=default_dir,
                defaultFile=default_file,
                wildcard='JSON preset files (*.json)|*.json|All files (*.*)|*.*',
                style=wx.FD_SAVE | wx.FD_OVERWRITE_PROMPT,
            )
            path = None
            try:
                if dlg.ShowModal() == wx.ID_OK:
                    path = dlg.GetPath()
            finally:
                dlg.Destroy()

            if path:
                if not path.lower().endswith('.json'):
                    path += '.json'
                try:
                    save_trigger_preset(path, self._prepare_preset_params())
                    abs_path = os.path.abspath(path)
                    self._last_preset_dir = os.path.dirname(abs_path)
                    self._last_preset_file = os.path.basename(abs_path)
                    self.logger.info("Saved REDPy trigger preset to %s", abs_path)
                except Exception as exc:
                    self.logger.exception("Failed saving REDPy trigger preset: %s", exc)

        def plot(self, displayManager, dataManager):
            ''' Plot all visible stations with a single shared network trigger pass. '''
            self._plot_stations_internal(displayManager, dataManager, displayManager.showStations)

        def plotStation(self, displayManager, dataManager, station):
            ''' Handle station addition/update in TraceDisplay.

            Matches exact camelCase kwargs invoked by
            ``tracedisplay.py:showStationInContainer()`` (line 1617) and
            recomputes network coincidence across all shown stations so
            coincidence markers stay globally accurate.
            '''
            target_stations = displayManager.showStations if displayManager.showStations else station
            self._plot_stations_internal(displayManager, dataManager, target_stations)

        def plot_channel(self, displayManager, dataManager, channels):
            ''' Plot specific channels using shared network trigger computation. '''
            params = self._collect_params()
            analysis = compute_network_triggers_and_qc(dataManager.procStream, params)
            self._log_analysis_summary(analysis)
            self._render_channels(displayManager, channels, analysis, params)

        def _plot_stations_internal(self, displayManager, dataManager, stations):
            params = self._collect_params()
            analysis = compute_network_triggers_and_qc(dataManager.procStream, params)
            self._log_analysis_summary(analysis)
            all_channels = []
            for cur_station in stations:
                all_channels.extend(cur_station.channels)
            self._render_channels(displayManager, all_channels, analysis, params)

        def _render_channels(self, displayManager, channels, analysis, params):
            t_left = displayManager.startTime.timestamp
            t_right = displayManager.endTime.timestamp
            for cur_channel in channels:
                views = self.parent.viewport.get_node(
                    station=cur_channel.parent.name,
                    channel=cur_channel.name,
                    network=cur_channel.parent.network,
                    location=cur_channel.parent.location,
                    name=self.rid,
                )
                key = (
                    cur_channel.parent.network or 'XX',
                    cur_channel.parent.name,
                    normalize_location(cur_channel.parent.location),
                    cur_channel.name,
                )
                cft_pair = analysis['per_channel_cft'].get(key)
                onsets = analysis['per_channel_onsets'].get(key, [])
                rej_short = analysis.get('per_channel_rejected_short', {}).get(key, [])
                rej_long = analysis.get('per_channel_rejected_long', {}).get(key, [])

                for cur_view in views:
                    cur_view.plot(
                        cft_pair=cft_pair,
                        channel_onsets=onsets,
                        network_triggers=analysis['network_triggers'],
                        params=params,
                        rejected_short_onsets=rej_short,
                        rejected_long_onsets=rej_long,
                        x_limits=(t_left, t_right),
                    )
                    cur_view.setXLimits(left=t_left, right=t_right)
                    cur_view.draw()

        def getViewClass(self):
            return RedpyTriggerViewNode


    class RedpyTriggerViewNode(psy_viewnode.ViewNode):
        ''' Per-channel Matplotlib view for REDPy STA/LTA CF, thresholds,
        network coincidence triggers, duration-filter status, QC status,
        and correlation window spans.
        '''

        MAX_SPANS_PER_CATEGORY = 2000

        def __init__(self, parent=None, id=wx.ID_ANY, parent_viewport=None, name=None, **kwargs):
            psy_viewnode.ViewNode.__init__(
                self,
                parent=parent,
                id=id,
                parent_viewport=parent_viewport,
                name=name,
                **kwargs,
            )
            self.logger = psysmon.get_logger(self)
            self.cft_line = None
            self.trigon_line = None
            self.trigoff_line = None
            self._dynamic_artists = []

        def _clear_dynamic_artists(self):
            for artist in self._dynamic_artists:
                try:
                    artist.remove()
                except Exception:
                    pass
            self._dynamic_artists = []

        def plot(
            self,
            cft_pair,
            channel_onsets,
            network_triggers,
            params,
            rejected_short_onsets=None,
            rejected_long_onsets=None,
            x_limits=None,
        ):
            ''' Render CF curve, thresholds, per-channel triggers, and network markers. '''
            self._clear_dynamic_artists()

            trigon = float(params.get('trigon', 3.0))
            trigoff = float(params.get('trigoff', 2.0))
            y_scale = str(params.get('y_scale', 'linear'))
            show_chan_trigs = bool(params.get('show_channel_triggers', True))
            show_corr_win = bool(params.get('show_corr_window', True))
            show_labels = bool(params.get('show_qc_labels', False))

            max_y = max(trigon * 1.5, 4.0)
            if cft_pair is not None:
                times, cft = cft_pair
                plot_t, plot_cft = decimate_minmax_for_plot(times, cft, max_points=100000)
                if len(plot_cft) > 0:
                    max_y = max(max_y, float(np.nanmax(plot_cft)) * 1.1)
                if self.cft_line is None:
                    self.cft_line = self.axes.plot(
                        plot_t, plot_cft, color='#1f4e79', linewidth=0.9
                    )[0]
                else:
                    self.cft_line.set_xdata(plot_t)
                    self.cft_line.set_ydata(plot_cft)
            elif self.cft_line is not None:
                self.cft_line.set_xdata([])
                self.cft_line.set_ydata([])

            # Threshold horizontal lines
            if self.trigon_line is None:
                self.trigon_line = self.axes.axhline(
                    y=trigon, color='#d62728', linestyle='--', linewidth=0.9, alpha=0.85
                )
            else:
                self.trigon_line.set_ydata([trigon, trigon])

            if self.trigoff_line is None:
                self.trigoff_line = self.axes.axhline(
                    y=trigoff, color='#ff7f0e', linestyle=':', linewidth=0.9, alpha=0.85
                )
            else:
                self.trigoff_line.set_ydata([trigoff, trigoff])

            # Per-channel trigger spans (viewport-culled & capped for WXAgg speed)
            max_spans = RedpyTriggerViewNode.MAX_SPANS_PER_CATEGORY
            if show_chan_trigs:
                for t_on, t_off in _cull_viewport_spans(channel_onsets, x_limits, max_spans):
                    span = self.axes.axvspan(t_on, t_off, color='#ffd966', alpha=0.22)
                    self._dynamic_artists.append(span)
                for t_on, t_off in _cull_viewport_spans(rejected_short_onsets, x_limits, max_spans):
                    span = self.axes.axvspan(
                        t_on,
                        t_off,
                        facecolor='#7570b3',
                        edgecolor='#7570b3',
                        alpha=0.14,
                        hatch='\\\\\\',
                        linewidth=0.5,
                    )
                    self._dynamic_artists.append(span)
                for t_on, t_off in _cull_viewport_spans(rejected_long_onsets, x_limits, max_spans):
                    span = self.axes.axvspan(
                        t_on,
                        t_off,
                        facecolor='#d95f02',
                        edgecolor='#d95f02',
                        alpha=0.16,
                        hatch='///',
                        linewidth=0.5,
                    )
                    self._dynamic_artists.append(span)

            # Network coincidence triggers color-coded by duration & QC status
            status_style = {
                'accept': ('#2ca02c', '-', 1.3),
                'junk': ('#d62728', '--', 1.1),
                'tele': ('#9467bd', '--', 1.1),
                'both': ('#8c564b', ':', 1.1),
                'short_env': ('#17becf', '-.', 1.2),
                'long_env': ('#e6550d', '-.', 1.2),
            }
            for trig in network_triggers:
                ts = float(trig['timestamp'])
                if x_limits is not None and len(x_limits) == 2:
                    xl, xr = float(x_limits[0]), float(x_limits[1])
                    if trig.get('win_end', ts) < xl or trig.get('win_start', ts) > xr:
                        continue

                status = trig.get('status', 'accept')
                color, ls, lw = status_style.get(status, ('#2ca02c', '-', 1.2))
                vline = self.axes.axvline(
                    x=ts, color=color, linestyle=ls, linewidth=lw, alpha=0.9
                )
                self._dynamic_artists.append(vline)

                if show_corr_win and status == 'accept':
                    cspan = self.axes.axvspan(
                        trig['win_start'], trig['win_end'], color='#2ca02c', alpha=0.10
                    )
                    self._dynamic_artists.append(cspan)

                if show_labels:
                    fi_v = trig.get('mean_fi', float('nan'))
                    kd_v = trig.get('max_k_data', float('nan'))
                    dur_v = trig.get('env_duration_sec', float('nan'))
                    lbl = f"{status.upper()}"
                    if np.isfinite(fi_v):
                        lbl += f" FI={fi_v:.2f}"
                    if np.isfinite(kd_v):
                        lbl += f" K={kd_v:.0f}"
                    if np.isfinite(dur_v):
                        lbl += f" D={dur_v:.1f}s"
                    txt = self.axes.text(
                        ts,
                        max_y * 0.92,
                        lbl,
                        color=color,
                        fontsize=7,
                        verticalalignment='top',
                        clip_on=True,
                    )
                    self._dynamic_artists.append(txt)

            if y_scale == 'log':
                self.axes.set_yscale('log')
                self.axes.set_ylim(bottom=0.1, top=max(max_y, 1.0))
            else:
                self.axes.set_yscale('linear')
                self.axes.set_ylim(bottom=0.0, top=max_y)

        # Matplotlib-3.10-safe annotation methods for seamless interoperability
        # with TraceDisplay's `show events`, `pick`, and `measure` plugins.
        def plot_annotation_vline(self, x, parent_rid, key, **kwargs):
            existing = self.get_annotation_artist(mode='vline', parent_rid=parent_rid, key=key)
            if existing:
                ann = existing[0]
                if ann.line_artist and ann.line_artist[0] is not None:
                    ann.line_artist[0].set_xdata([x, x])
                if ann.text_artist and ann.text_artist[0] is not None:
                    ann.text_artist[0].set_position((x, 0))
            else:
                line_artist = self.axes.axvline(x=x, **kwargs)
                label_artist = (
                    self.axes.text(x=x, y=0, s=kwargs['label'])
                    if 'label' in kwargs
                    else None
                )
                ann = psy_plotpanel.AnnotationArtist(
                    mode='vline', parent_rid=parent_rid, key=key
                )
                artists = [line_artist]
                if label_artist is not None:
                    artists.append(label_artist)
                ann.add_artist(artists)
                self.annotation_artists.append(ann)

        def plot_annotation_vspan(self, x_start, x_end, parent_rid, key, **kwargs):
            existing = self.get_annotation_artist(mode='vspan', parent_rid=parent_rid, key=key)
            if existing:
                self.clear_annotation_artist(mode='vspan', parent_rid=parent_rid, key=key)
            patch_artist = self.axes.axvspan(x_start, x_end, **kwargs)
            ann = psy_plotpanel.AnnotationArtist(
                mode='vspan', parent_rid=parent_rid, key=key
            )
            ann.add_artist([patch_artist])
            self.annotation_artists.append(ann)

        def clear_annotation_artist(self, mode=None, parent_rid=None, key=None):
            ''' Matplotlib-3.10-safe override (uses artist.remove() directly
            instead of ArtistList.remove() which fails on Matplotlib >= 3.8).
            '''
            artists_to_remove = self.get_annotation_artist(
                mode=mode, parent_rid=parent_rid, key=key
            )
            for cur_artist in list(artists_to_remove):
                for group in (
                    cur_artist.line_artist,
                    cur_artist.patch_artist,
                    cur_artist.text_artist,
                ):
                    for artist in group:
                        if artist is not None:
                            try:
                                artist.remove()
                            except Exception:
                                pass
                if cur_artist in self.annotation_artists:
                    self.annotation_artists.remove(cur_artist)

        def setYLimits(self, bottom, top):
            self.axes.set_ylim(bottom=bottom, top=top)

        def setXLimits(self, left, right):
            self.axes.set_xlim(left=left, right=right)
