# LICENSE
#
# This file is part of psysmon_redpy.
#
'''
Shared STA/LTA trigger-length and physical envelope-duration filtering engine
for psysmon_redpy (v0.2.1).

Used identically by both:
  - ``plugins_redpy_trigger.py`` (interactive TraceDisplay preview & tuning)
  - ``redpy_adapter.py`` / ``redpy_detector.py`` (headless REDPy execution)

Implements two complementary, non-invasive duration rejection layers (all
disabled by default at 0.0 s so default behavior is bit-for-bit identical to
upstream REDPy v1.2.0):
  1. Single-station STA/LTA trigger length (pre-coincidence):
     - ``min_trigger_length`` [s]
     - ``max_trigger_length`` [s]
     - ``delete_long_trigger`` (bool; masks full long spans directly on the CF
       instead of passing ``max_len_delete=True`` to ObsPy ``trigger_onset``,
       avoiding ObsPy's ``of=1e99`` drop of valid unclosed right-edge triggers)
  2. Physical envelope duration (post-coincidence, median across triggering
     channels against a frozen pre-event noise baseline):
     - ``env_min_duration`` [s]
     - ``env_max_duration`` [s]
     - ``env_snr_factor`` (multiplier above pre-event noise median)
     - ``env_smooth_sec`` [s] (moving-RMS window)
     - ``env_gap_tolerance_sec`` [s] (bridges P-S dips & coda troughs)
     - ``env_noise_pre_sec`` [s] (isolated pre-event noise baseline length)

NOTE: Strictly pure ObsPy / NumPy — ZERO ``redpy``, ``wx``, or
``matplotlib.pyplot`` imports so TraceDisplay's WXAgg backend stays untouched.
'''

import logging

import numpy as np
from obspy.core.stream import Stream
from obspy.signal.trigger import (
    classic_sta_lta,
    coincidence_trigger,
    delayed_sta_lta,
    recursive_sta_lta,
    trigger_onset,
)

logger = logging.getLogger(__name__)

# Complete defaults for all 9 duration-filtering parameters (all bounds 0.0=off)
DURATION_FILTER_DEFAULTS = {
    'min_trigger_length': 0.0,
    'max_trigger_length': 0.0,
    'delete_long_trigger': True,
    'env_min_duration': 0.0,
    'env_max_duration': 0.0,
    'env_snr_factor': 2.5,
    'env_smooth_sec': 0.25,
    'env_gap_tolerance_sec': 2.0,
    'env_noise_pre_sec': 10.0,
}

DURATION_PRESET_KEYS = tuple(DURATION_FILTER_DEFAULTS.keys())


def _norm_loc(loc):
    if loc is None:
        return ''
    s = str(loc).strip()
    return '' if s == '--' else s


def _norm_nslc_from_id(trace_id):
    parts = str(trace_id or '').split('.')
    while len(parts) < 4:
        parts.append('')
    net = parts[0].strip() or 'XX'
    sta = parts[1].strip()
    loc = _norm_loc(parts[2])
    cha = parts[3].strip()
    return (net, sta, loc, cha)


def _norm_nslc_from_trace(trace):
    net = str(trace.stats.network or '').strip() or 'XX'
    sta = str(trace.stats.station or '').strip()
    loc = _norm_loc(trace.stats.location)
    cha = str(trace.stats.channel or '').strip()
    return (net, sta, loc, cha)


def normalize_duration_params(raw_params=None):
    ''' Normalize duration filter parameters with safe defaults and types. '''
    out = dict(DURATION_FILTER_DEFAULTS)
    if not raw_params:
        return out
    for key, default in DURATION_FILTER_DEFAULTS.items():
        if key not in raw_params or raw_params[key] is None:
            continue
        val = raw_params[key]
        if isinstance(default, bool):
            if isinstance(val, bool):
                out[key] = val
            else:
                out[key] = str(val).strip().lower() in ('true', '1', 'yes', 'on')
        else:
            try:
                out[key] = float(val)
            except (TypeError, ValueError):
                out[key] = float(default)
    # Clamp sensible lower bounds
    out['min_trigger_length'] = max(0.0, out['min_trigger_length'])
    out['max_trigger_length'] = max(0.0, out['max_trigger_length'])
    out['env_min_duration'] = max(0.0, out['env_min_duration'])
    out['env_max_duration'] = max(0.0, out['env_max_duration'])
    out['env_snr_factor'] = max(1.05, out['env_snr_factor'])
    out['env_smooth_sec'] = max(0.02, out['env_smooth_sec'])
    out['env_gap_tolerance_sec'] = max(0.05, out['env_gap_tolerance_sec'])
    out['env_noise_pre_sec'] = max(0.5, out['env_noise_pre_sec'])
    return out


def has_active_duration_filters(params):
    ''' Return True if any Layer 1 or Layer 2 duration bound is enabled (>0). '''
    p = normalize_duration_params(params)
    return (
        p['min_trigger_length'] > 0.0
        or p['max_trigger_length'] > 0.0
        or p['env_min_duration'] > 0.0
        or p['env_max_duration'] > 0.0
    )


def has_active_envelope_filter(params):
    ''' Return True if either envelope min or max duration is enabled (>0). '''
    p = normalize_duration_params(params)
    return p['env_min_duration'] > 0.0 or p['env_max_duration'] > 0.0


def effective_obspy_trigger_length_kwargs(max_trigger_length, delete_long_trigger):
    ''' Map GUI ``max_trigger_length`` (0.0=off) to safe ObsPy kwargs. '''
    max_len_s = float(max_trigger_length or 0.0)
    if max_len_s <= 0.0:
        return 1e6, False
    return max_len_s, bool(delete_long_trigger)


def validate_duration_bounds(params, trigon=None, trigoff=None, log=None):
    ''' Validate duration/threshold bounds and emit clear warnings on conflicts. '''
    p = normalize_duration_params(params)
    warnings_list = []
    _log = log or logger

    if trigon is not None and trigoff is not None and float(trigon) < float(trigoff):
        msg = (
            f"trigger ON ({float(trigon):.2f}) is lower than trigger OFF "
            f"({float(trigoff):.2f}); STA/LTA triggering skipped until trigon >= trigoff."
        )
        warnings_list.append(msg)
        _log.warning("psysmon_redpy: %s", msg)

    if 0.0 < p['max_trigger_length'] < p['min_trigger_length']:
        msg = (
            f"max_trigger_length ({p['max_trigger_length']:.2f} s) < "
            f"min_trigger_length ({p['min_trigger_length']:.2f} s); "
            "no STA/LTA triggers can satisfy both bounds."
        )
        warnings_list.append(msg)
        _log.warning("psysmon_redpy: %s", msg)

    if 0.0 < p['env_max_duration'] < p['env_min_duration']:
        msg = (
            f"env_max_duration ({p['env_max_duration']:.2f} s) < "
            f"env_min_duration ({p['env_min_duration']:.2f} s); "
            "no events can satisfy both envelope duration bounds."
        )
        warnings_list.append(msg)
        _log.warning("psysmon_redpy: %s", msg)

    if 0.0 < p['env_min_duration'] <= p['env_smooth_sec']:
        msg = (
            f"env_smooth_sec ({p['env_smooth_sec']:.2f} s) >= env_min_duration "
            f"({p['env_min_duration']:.2f} s); moving RMS smoothing broadens "
            "short impulses to ~env_smooth_sec. Reduce env_smooth_sec below "
            "0.5 * env_min_duration for sharper short-event rejection."
        )
        warnings_list.append(msg)
        _log.warning("psysmon_redpy: %s", msg)

    return warnings_list


# ---------------------------------------------------------------------------
# Layer 1: Single-Station STA/LTA CF & Min/Max Trigger-Length Filtering
# ---------------------------------------------------------------------------

def compute_obspy_cft(trace, trigalg='classicstalta', swin=0.7, lwin=8.0):
    ''' Compute the exact ObsPy STA/LTA CF matching ``Trace.trigger()``.

    Uses ObsPy's exact ``int(sta * fs)`` / ``int(lta * fs)`` truncation
    (``obspy/core/trace.py:1654``) with short-trace and NaN/Inf safety guards.
    '''
    data = trace.data
    if isinstance(data, np.ma.MaskedArray):
        data = np.ma.filled(data, 0.0)
    data = np.asarray(data, dtype=np.float64)
    df = float(trace.stats.sampling_rate)
    nsta = max(1, int(float(swin) * df))
    nlta = max(nsta + 1, int(float(lwin) * df))

    if len(data) <= nlta:
        return np.zeros(len(data), dtype=np.float64)

    alg = str(trigalg or 'classicstalta').strip().lower()
    if alg == 'recstalta':
        cft = recursive_sta_lta(data, nsta, nlta)
    elif alg == 'delayedstalta':
        cft = delayed_sta_lta(data, nsta, nlta)
    else:
        cft = classic_sta_lta(data, nsta, nlta)
    return np.nan_to_num(cft, nan=0.0, posinf=0.0, neginf=0.0)


def analyze_channel_trigger_onsets(
    cft,
    fs,
    starttime_ts,
    trigon,
    trigoff,
    min_trigger_length=0.0,
    max_trigger_length=0.0,
    delete_long_trigger=True,
):
    ''' Analyze single-channel STA/LTA intervals and produce a cleanly masked CF.

    Fixes ObsPy's ``trigger_onset(..., max_len_delete=True)`` leaked tail-trigger
    bug by masking the *entire* natural ``[s : e + 1]`` span exceeding
    ``max_trigger_length`` below ``trigoff`` before coincidence summation.
    Also protects right-censored unclosed triggers touching the trace end from
    false ``min_trigger_length`` rejection.

    Returns
    -------
    tuple
        ``(accepted_intervals, rejected_short_intervals, rejected_long_intervals,
        masked_cft)`` where each interval list contains ``(t_on_ts, t_off_ts)``.
    '''
    n = len(cft)
    masked_cft = np.asarray(cft, dtype=np.float64).copy()
    if n == 0 or float(trigon) < float(trigoff):
        return [], [], [], masked_cft

    fs = float(fs)
    min_len_s = max(0.0, float(min_trigger_length or 0.0))
    max_len_s = max(0.0, float(max_trigger_length or 0.0))
    del_long = bool(delete_long_trigger)
    mask_val = min(float(trigoff) * 0.5, 0.0)

    raw_on_off = trigger_onset(cft, float(trigon), float(trigoff))
    if len(raw_on_off) == 0:
        return [], [], [], masked_cft

    min_len_smp = int(min_len_s * fs + 0.5) if min_len_s > 0.0 else 0
    max_len_smp = int(max_len_s * fs + 0.5) if max_len_s > 0.0 else 0

    accepted = []
    rejected_short = []
    rejected_long = []
    need_truncate = False

    for s_idx, e_idx in raw_on_off:
        s = int(s_idx)
        e = int(e_idx)
        dur_smp = e - s
        t_on = starttime_ts + s / fs
        t_off = starttime_ts + e / fs

        # Unclosed trigger still >= trigoff at the very end of the trace
        is_right_censored = (e >= n - 1) and (cft[n - 1] >= float(trigoff))

        # 1. Check minimum trigger length (never falsely drop right-censored edge trigger)
        if min_len_smp > 0 and dur_smp < min_len_smp and not is_right_censored:
            rejected_short.append((t_on, t_off))
            masked_cft[s:min(e + 1, n)] = mask_val
            continue

        # 2. Check maximum trigger length
        if max_len_smp > 0 and dur_smp > max_len_smp:
            if del_long:
                # Mask the ENTIRE span [s : e + 1] so oscillating CFs cannot leak a
                # false tail trigger inside ObsPy's trigger_onset().
                rejected_long.append((t_on, t_off))
                masked_cft[s:min(e + 1, n)] = mask_val
                continue
            need_truncate = True

        accepted.append((t_on, t_off))

    # When delete_long_trigger=False (ObsPy truncate/force-release mode), compute
    # the exact truncated intervals on masked_cft so TraceDisplay matches ObsPy.
    if need_truncate and max_len_smp > 0 and not del_long:
        trunc_on_off = trigger_onset(
            masked_cft,
            float(trigon),
            float(trigoff),
            max_len=max_len_smp,
            max_len_delete=False,
        )
        accepted = [
            (starttime_ts + int(s) / fs, starttime_ts + int(e) / fs)
            for s, e in trunc_on_off
        ]

    return accepted, rejected_short, rejected_long, masked_cft


def run_coincidence_trigger_with_duration_filters(
    stream,
    trigalg,
    trigon,
    trigoff,
    nstac,
    swin,
    lwin,
    min_trigger_length=0.0,
    max_trigger_length=0.0,
    delete_long_trigger=True,
    precomputed_cft_stream=None,
):
    ''' Run ObsPy network ``coincidence_trigger()`` with Layer 1 length filters.

    Returns
    -------
    tuple
        ``(triggers_list, stats_dict)`` where ``stats_dict`` contains
        ``stalta_rejected_short`` and ``stalta_rejected_long`` channel-trigger counts.
    '''
    stats = {'stalta_rejected_short': 0, 'stalta_rejected_long': 0}
    if stream is None or len(stream) == 0 or float(trigon) < float(trigoff):
        return [], stats

    min_len_s = max(0.0, float(min_trigger_length or 0.0))
    max_len_s = max(0.0, float(max_trigger_length or 0.0))
    del_long = bool(delete_long_trigger)

    # Fast path: no precomputed CFs and no masking needed (exact upstream call)
    if (
        precomputed_cft_stream is None
        and min_len_s <= 0.0
        and (max_len_s <= 0.0 or not del_long)
    ):
        eff_max_len, eff_del_long = effective_obspy_trigger_length_kwargs(
            max_len_s, del_long
        )
        triggers = coincidence_trigger(
            trigalg,
            float(trigon),
            float(trigoff),
            stream.copy(),
            int(nstac),
            sta=float(swin),
            lta=float(lwin),
            max_trigger_length=eff_max_len,
            delete_long_trigger=eff_del_long,
            details=True,
        )
        return triggers, stats

    # Build or reuse precomputed masked CF stream
    if precomputed_cft_stream is not None:
        cft_stream = precomputed_cft_stream.copy()
    else:
        cft_stream = Stream()
        for tr in stream:
            cft_tr = tr.copy()
            cft = compute_obspy_cft(tr, trigalg=trigalg, swin=swin, lwin=lwin)
            _acc, rej_s, rej_l, masked_cft = analyze_channel_trigger_onsets(
                cft,
                fs=float(tr.stats.sampling_rate),
                starttime_ts=float(tr.stats.starttime.timestamp),
                trigon=float(trigon),
                trigoff=float(trigoff),
                min_trigger_length=min_len_s,
                max_trigger_length=max_len_s,
                delete_long_trigger=del_long,
            )
            stats['stalta_rejected_short'] += len(rej_s)
            stats['stalta_rejected_long'] += len(rej_l)
            cft_tr.data = masked_cft
            cft_stream.append(cft_tr)

    # When delete_long_trigger=True, long spans are already fully masked out in
    # cft_stream (preventing ObsPy's leaked tail-trigger bug). Pass max_trigger_length
    # only for truncate mode (delete_long_trigger=False).
    if max_len_s > 0.0 and not del_long:
        coin_max_len = max_len_s
    else:
        coin_max_len = 1e6

    triggers = coincidence_trigger(
        None,
        float(trigon),
        float(trigoff),
        cft_stream,
        int(nstac),
        max_trigger_length=coin_max_len,
        delete_long_trigger=False,
        details=True,
    )
    return triggers, stats


# ---------------------------------------------------------------------------
# Layer 2: Physical Envelope-Duration Filter (Frozen Pre-Event Noise Baseline)
# ---------------------------------------------------------------------------

def compute_moving_rms_envelope(data, smooth_samples):
    ''' O(N) centered float64 prefix-sum moving RMS envelope.

    Edge-padded to avoid artificial boundary drop-offs and clamped ``>= 0.0``
    before ``sqrt`` to prevent precision-induced NaNs.
    '''
    arr = np.asarray(data, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return np.empty(0, dtype=np.float64)
    w = max(1, int(smooth_samples))
    if w == 1:
        return np.abs(arr)
    if w >= n:
        val = float(np.sqrt(max(float(np.mean(arr * arr)), 0.0)))
        return np.full(n, val, dtype=np.float64)

    sq = arr * arr
    pad_left = w // 2
    pad_right = w - 1 - pad_left
    sq_pad = np.pad(sq, (pad_left, pad_right), mode='edge')
    cs = np.empty(len(sq_pad) + 1, dtype=np.float64)
    cs[0] = 0.0
    np.cumsum(sq_pad, out=cs[1:])
    mov_mean_sq = (cs[w:] - cs[:-w]) / float(w)
    return np.sqrt(np.maximum(mov_mean_sq, 0.0))


def measure_trace_envelope_duration(
    trace,
    trig_time,
    env_snr_factor=2.5,
    env_smooth_sec=0.25,
    env_gap_tolerance_sec=2.0,
    env_noise_pre_sec=10.0,
    search_max_sec=60.0,
    swin=0.7,
):
    ''' Measure physical waveform shaking duration on one trace relative to its
    frozen pre-event noise baseline.

    Safeguards:
      - Isolated pre-event slice ending ``max(1.0, 0.5 * env_smooth_sec)``
        before ``trig_time`` (zero backward onset bleed even for wide smoothing).
      - Excludes zero-filled gaps from baseline computation.
      - Subtracts pre-event non-zero median DC offset & normalizes by pre-event
        robust scale before squaring (raw-trace DC & 1e9-glitch safe).
      - Bridges dips <= ``env_gap_tolerance_sec`` while tracking exact
        ``last_above_idx`` (never adds ``env_gap_tolerance_sec`` to duration).
      - Reports ``hit_trace_end=True`` when right-censored at the trace edge.

    Returns
    -------
    tuple
        ``(duration_sec, hit_trace_end)`` where ``duration_sec`` is ``float('nan')``
        if the channel lacks sufficient non-zero pre-event baseline data.
    '''
    if trace is None or trace.stats.npts < 4:
        return float('nan'), False

    fs = float(trace.stats.sampling_rate)
    if fs <= 0.0:
        return float('nan'), False

    tr_start = trace.stats.starttime
    tr_end = trace.stats.endtime
    smooth_sec = max(0.02, float(env_smooth_sec))
    smooth_smp = max(1, int(round(smooth_sec * fs)))
    snr_fac = max(1.05, float(env_snr_factor))
    gap_tol_sec = max(0.05, float(env_gap_tolerance_sec))
    noise_pre_sec = max(0.5, float(env_noise_pre_sec))

    # 1. Isolated pre-event noise baseline (prevents backward RMS bleed)
    pre_guard = max(1.0, 0.5 * smooth_sec)
    t_pre_end = trig_time - pre_guard
    if t_pre_end <= tr_start:
        # Tight zoom fallback: allow shrinking guard down to 0.25 s if needed
        t_pre_end = trig_time - 0.25
        if t_pre_end <= tr_start:
            return float('nan'), False

    t_pre_start = max(tr_start, t_pre_end - noise_pre_sec)
    pre_slice = trace.slice(t_pre_start, t_pre_end)
    if pre_slice.stats.npts < 3:
        return float('nan'), False

    pre_raw = pre_slice.data
    if isinstance(pre_raw, np.ma.MaskedArray):
        pre_raw = np.ma.filled(pre_raw, 0.0)
    pre_raw = np.nan_to_num(np.asarray(pre_raw, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    pre_nz = pre_raw != 0.0
    min_pre_smp = max(3, int(round(max(0.5, min(smooth_sec, 1.0)) * fs)))
    if int(np.count_nonzero(pre_nz)) < min_pre_smp:
        return float('nan'), False

    pre_valid = pre_raw[pre_nz]
    dc_pre = float(np.median(pre_valid))
    pre_centered = pre_valid - dc_pre
    scale = float(np.median(np.abs(pre_centered)))
    if not np.isfinite(scale) or scale <= 1e-15:
        scale = float(np.std(pre_centered))
    if not np.isfinite(scale) or scale <= 1e-15:
        return float('nan'), False

    pre_env = compute_moving_rms_envelope(
        pre_centered / scale, min(smooth_smp, len(pre_centered))
    )
    e_noise = float(np.median(pre_env))
    if not np.isfinite(e_noise) or e_noise <= 1e-15:
        return float('nan'), False
    e_thr = snr_fac * e_noise

    # 2. Post-trigger envelope walk (isolated from pre-event baseline)
    onset_pre = 0.5
    onset_post = max(1.5, 2.0 * smooth_sec, float(swin or 0.7))
    eff_search = max(float(search_max_sec), onset_post + gap_tol_sec + 1.0)
    t_post_start = max(tr_start, trig_time - onset_pre)
    t_post_end = min(tr_end, trig_time + eff_search)
    if t_post_end <= t_post_start:
        return float('nan'), False

    post_slice = trace.slice(t_post_start, t_post_end)
    if post_slice.stats.npts < 2:
        return float('nan'), False

    post_raw = post_slice.data
    if isinstance(post_raw, np.ma.MaskedArray):
        post_raw = np.ma.filled(post_raw, 0.0)
    post_raw = np.nan_to_num(np.asarray(post_raw, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    post_nz = post_raw != 0.0
    if not np.any(post_nz):
        return float('nan'), False

    post_norm = np.where(post_nz, (post_raw - dc_pre) / scale, 0.0)
    post_env = compute_moving_rms_envelope(post_norm, smooth_smp)

    n_post = len(post_env)
    trig_idx = int(round((trig_time - post_slice.stats.starttime) * fs))
    s_win_start = max(0, trig_idx - int(round(onset_pre * fs)))
    s_win_end = min(n_post, trig_idx + int(round(onset_post * fs)) + 1)
    if s_win_end <= s_win_start:
        return float('nan'), False

    reached_tr_end = (t_post_end >= tr_end - 2.0 / fs)
    above_onset = np.where(post_env[s_win_start:s_win_end] >= e_thr)[0]
    if len(above_onset) == 0:
        # Never crossed threshold near trigger onset
        onset_truncated = reached_tr_end and (t_post_end < trig_time + onset_post - 2.0 / fs)
        return 0.0, bool(onset_truncated)

    first_above = s_win_start + int(above_onset[0])
    above = post_env[first_above:] >= e_thr
    gap_tol_smp = max(1, int(round(gap_tol_sec * fs)))

    # Vectorized run-length search for the first quiet run >= gap_tol_smp
    not_above = ~above
    padded = np.empty(len(not_above) + 2, dtype=np.int8)
    padded[0] = 0
    padded[1:-1] = not_above.astype(np.int8)
    padded[-1] = 0
    changes = np.diff(padded)
    run_starts = np.where(changes == 1)[0]
    run_ends = np.where(changes == -1)[0]
    run_lens = run_ends - run_starts
    long_gaps = np.where(run_lens >= gap_tol_smp)[0]

    if len(long_gaps) > 0:
        gap_start = int(run_starts[long_gaps[0]])
        # Track exact last_above_idx (never inflate duration by gap_tol_sec!)
        last_rel = max(0, gap_start - 1)
        hit_trace_end = False
    else:
        above_indices = np.where(above)[0]
        last_rel = int(above_indices[-1]) if len(above_indices) > 0 else 0
        trailing_quiet = (len(above) - 1) - last_rel
        hit_trace_end = bool(reached_tr_end and trailing_quiet < gap_tol_smp)

    duration_sec = float(last_rel + 1) / fs
    return duration_sec, hit_trace_end


def evaluate_network_envelope_duration(
    trig_time,
    trace_ids,
    stream,
    params,
    swin=0.7,
    search_max_sec=None,
):
    ''' Evaluate physical envelope duration across triggering channels.

    Matches ``trace_ids`` to ``stream`` using normalized ``(net, sta, loc, cha)``
    tuples, computes median duration across valid (non-gap) triggering channels,
    and protects right-censored traces from false ``short_env`` rejection.

    Returns
    -------
    dict
        Keys: ``status`` (``'ok'``, ``'short_env'``, or ``'long_env'``),
        ``median_duration_sec`` (float or NaN), ``per_channel_durations`` (dict),
        ``right_censored`` (bool).
    '''
    p = normalize_duration_params(params)
    env_min = p['env_min_duration']
    env_max = p['env_max_duration']
    if env_min <= 0.0 and env_max <= 0.0:
        return {
            'status': 'ok',
            'median_duration_sec': float('nan'),
            'per_channel_durations': {},
            'right_censored': False,
        }

    if search_max_sec is None:
        base_horizon = max(env_max, env_min, 15.0)
        search_max_sec = base_horizon + p['env_gap_tolerance_sec'] + 5.0

    # Index stream by normalized NSLC tuple
    tr_by_nslc = {}
    for tr in stream:
        tr_by_nslc[_norm_nslc_from_trace(tr)] = tr

    target_nslcs = (
        [_norm_nslc_from_id(tid) for tid in trace_ids]
        if trace_ids
        else list(tr_by_nslc.keys())
    )

    per_ch = {}
    valid_durs = []
    censored_flags = []
    for nslc in target_nslcs:
        tr = tr_by_nslc.get(nslc)
        if tr is None:
            continue
        dur, hit_end = measure_trace_envelope_duration(
            tr,
            trig_time=trig_time,
            env_snr_factor=p['env_snr_factor'],
            env_smooth_sec=p['env_smooth_sec'],
            env_gap_tolerance_sec=p['env_gap_tolerance_sec'],
            env_noise_pre_sec=p['env_noise_pre_sec'],
            search_max_sec=search_max_sec,
            swin=swin,
        )
        per_ch[tr.id] = dur
        if np.isfinite(dur):
            valid_durs.append(dur)
            censored_flags.append(hit_end)

    if not valid_durs:
        return {
            'status': 'ok',
            'median_duration_sec': float('nan'),
            'per_channel_durations': per_ch,
            'right_censored': False,
        }

    median_dur = float(np.median(valid_durs))
    # Right-censored if at least half of valid channels hit trace end while still active
    n_censored = sum(1 for f in censored_flags if f)
    right_censored = (n_censored * 2 >= len(censored_flags))

    status = 'ok'
    if env_max > 0.0 and median_dur > env_max:
        status = 'long_env'
    elif env_min > 0.0 and median_dur < env_min and not right_censored:
        status = 'short_env'

    return {
        'status': status,
        'median_duration_sec': median_dur,
        'per_channel_durations': per_ch,
        'right_censored': right_censored,
    }
