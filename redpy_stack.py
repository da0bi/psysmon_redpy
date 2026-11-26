# LICENSE
#
# This file is part of psysmon_redpy.
#
'''
Shared Family Waveform Alignment, Stacking, QC Metrics, ObsPy Stream Export,
and Headless Diagnostic Plotting Engine for psysmon_redpy.

Used by both:
  - Option 1: RedpyOutputNode (Tab 6: Family Stacks — reads aligned waveforms
    directly from REDPy's <groupname>.h5 rtable with zero disk archive reads)
  - Option 2: RedpyFamilyStackNode (EventLooper child — stacks raw, custom-
    filtered, or full 3-component E/N/Z waveforms from pSysmon WaveClients)

NOTE: Zero top-level `redpy` imports and zero `matplotlib.pyplot` usage
(uses Matplotlib's OO Figure + FigureCanvasAgg strictly), keeping pSysmon's
wxPython WXAgg backend 100% protected.
'''

import csv
import fnmatch
import logging
import os
import re

import numpy as np
from obspy import Stream, Trace, UTCDateTime
from scipy.fft import irfft, next_fast_len, rfft, rfftfreq
from scipy.signal import butter, hilbert, sosfiltfilt

import psysmon.core.result as psy_result

from psysmon_redpy.redpy_utils import normalize_location

logger = logging.getLogger(__name__)

# Common synthetic reference epoch for aligned_stream_time_mode == 'common_reference'
COMMON_REF_EPOCH = UTCDateTime('2000-01-01T00:00:00')

_FAM_TAG_RE = re.compile(r'^fam_(\d+)$', re.IGNORECASE)


# ---------------------------------------------------------------------------
# Filter & Tag Helpers
# ---------------------------------------------------------------------------

def parse_name_filter(spec):
    ''' Parse a comma/whitespace-separated list of station/channel patterns. '''
    if not spec or not str(spec).strip():
        return []
    tokens = [tok.strip() for tok in str(spec).replace(',', ' ').split() if tok.strip()]
    return tokens


def match_station_channel(sta, cha, station_filter='', channel_filter=''):
    ''' Return True if (sta, cha) matches optional glob/name filters. '''
    sta_patterns = parse_name_filter(station_filter)
    if sta_patterns:
        sta_u = str(sta).upper()
        if not any(fnmatch.fnmatch(sta_u, pat.upper()) for pat in sta_patterns):
            return False

    cha_patterns = parse_name_filter(channel_filter)
    if cha_patterns:
        cha_u = str(cha).upper()
        if not any(fnmatch.fnmatch(cha_u, pat.upper()) for pat in cha_patterns):
            return False

    return True


def extract_family_key_from_event(event):
    ''' Extract ``(fam_key, fam_num, is_core)`` from a pSysmon Event's tags.

    REDPy-exported SQL events carry tags such as ``['redpy', 'fam_00001', 'core']``.
    Events without a ``fam_<N>`` tag are grouped cleanly under ``('all_events', -1)``.
    '''
    tags = getattr(event, 'tags', None) or []
    if isinstance(tags, str):
        tags = [t.strip() for t in tags.split(',') if t.strip()]

    fam_key = 'all_events'
    fam_num = -1
    is_core = False

    for tag in tags:
        t_clean = str(tag).strip()
        if t_clean.lower() == 'core':
            is_core = True
            continue
        m = _FAM_TAG_RE.match(t_clean)
        if m:
            fam_num = int(m.group(1))
            fam_key = f'fam_{fam_num:05d}'

    return fam_key, fam_num, is_core


def format_family_prefix(fam_key, fam_num):
    ''' Return filename-safe prefix such as ``fam00001`` or ``all_events``. '''
    if fam_num is not None and int(fam_num) >= 0:
        return f'fam{int(fam_num):05d}'
    safe = re.sub(r'[^A-Za-z0-9_-]+', '_', str(fam_key or 'all_events')).strip('_')
    return safe or 'all_events'


def format_scnl_filename_part(scnl):
    ''' Format ``(net, sta, loc, cha)`` into a readable filename segment. '''
    net, sta, loc, cha = scnl
    loc_str = loc if loc else '--'
    return f'{net}.{sta}.{loc_str}.{cha}'


# ---------------------------------------------------------------------------
# Waveform Validity, Bandpass-For-Alignment & Sub-Sample Shifting
# ---------------------------------------------------------------------------

def is_trace_valid(arr, max_zero_frac=0.50):
    ''' Return True if ``arr`` is finite, non-constant, and not a dead/outage trace. '''
    if arr is None or len(arr) == 0:
        return False
    if not np.all(np.isfinite(arr)):
        return False
    peak = float(np.max(np.abs(arr)))
    if peak < 1e-15:
        return False
    zero_frac = float(np.mean(np.abs(arr) < 1e-15))
    if zero_frac > max_zero_frac:
        return False
    return True


def _bandpass_for_alignment(data, sr, fmin, fmax):
    ''' Apply a temporary 4-pole zero-phase Butterworth bandpass strictly for
    lag estimation (never mutates the caller's original waveform).
    '''
    if fmin is None or fmax is None:
        return data
    fmin = float(fmin)
    fmax = float(fmax)
    if fmin <= 0.0 or fmax <= fmin:
        return data
    nyq = 0.5 * float(sr)
    eff_fmax = min(fmax, nyq * 0.98)
    eff_fmin = min(fmin, eff_fmax * 0.5)
    if eff_fmin <= 0.0 or eff_fmin >= eff_fmax or len(data) < 20:
        return data
    work = np.asarray(data, dtype=np.float64) - float(np.mean(data))
    sos = butter(4, [eff_fmin / nyq, eff_fmax / nyq], btype='bandpass', output='sos')
    try:
        return sosfiltfilt(sos, work)
    except ValueError:
        return work


def _normalized_zero_lag_cc(a, b):
    ''' Compute mean-removed normalized cross-correlation at zero lag. '''
    a0 = a - np.mean(a)
    b0 = b - np.mean(b)
    denom = float(np.linalg.norm(a0) * np.linalg.norm(b0))
    if denom < 1e-15:
        return 0.0
    return float(np.clip(np.dot(a0, b0) / denom, -1.0, 1.0))


def estimate_subsample_lag(ref, sig, sr, max_shift_s=0.25):
    ''' Estimate sub-sample lag ``lag_sec`` of ``sig`` relative to ``ref``.

    Sign convention:
      If ``sig(t) = ref(t - delta)`` (``sig`` arrives ``delta`` seconds LATER),
      returns ``lag_sec = +delta``. To align ``sig`` onto ``ref``, shift ``sig``
      LEFT by ``+lag_sec`` (i.e. evaluate ``sig(t + lag_sec)``).

    Returns
    -------
    tuple[float, float]
        ``(lag_sec, max_cc)`` where ``max_cc`` is the normalized correlation at
        the peak lag.
    '''
    ref = np.asarray(ref, dtype=np.float64)
    sig = np.asarray(sig, dtype=np.float64)
    n = min(len(ref), len(sig))
    if n < 4:
        return 0.0, 0.0
    ref = ref[:n] - float(np.mean(ref[:n]))
    sig = sig[:n] - float(np.mean(sig[:n]))

    norm_r = float(np.linalg.norm(ref))
    norm_s = float(np.linalg.norm(sig))
    if norm_r < 1e-15 or norm_s < 1e-15:
        return 0.0, 0.0

    max_shift_smp = max(1, min(int(round(float(max_shift_s) * float(sr))), n - 2))
    # Linear (non-circular) cross-correlation via zero-padded FFT
    n_fft = next_fast_len(2 * n)
    cc_full = irfft(np.conj(rfft(ref, n=n_fft)) * rfft(sig, n=n_fft), n=n_fft)
    cc_full /= (norm_r * norm_s)

    # Assemble lag indices [-max_shift_smp .. +max_shift_smp]
    neg_part = cc_full[n_fft - max_shift_smp :]
    pos_part = cc_full[: max_shift_smp + 1]
    cc_win = np.concatenate([neg_part, pos_part])

    best_idx = int(np.argmax(cc_win))
    best_cc = float(np.clip(cc_win[best_idx], -1.0, 1.0))
    int_lag = best_idx - max_shift_smp

    # 3-point parabolic sub-sample interpolation around interior peak
    frac_lag = 0.0
    if 0 < best_idx < len(cc_win) - 1:
        y_m1 = float(cc_win[best_idx - 1])
        y_0 = float(cc_win[best_idx])
        y_p1 = float(cc_win[best_idx + 1])
        denom = y_m1 - 2.0 * y_0 + y_p1
        if denom < -1e-12:
            frac_lag = float(np.clip(0.5 * (y_m1 - y_p1) / denom, -0.5, 0.5))

    total_lag_smp = float(int_lag) + frac_lag
    return total_lag_smp / float(sr), best_cc


def shift_and_crop_buffered(buf, shift_samples, crop_start, n_out):
    ''' Shift a buffered waveform LEFT by ``shift_samples`` and crop ``n_out``
    samples starting at ``crop_start`` with ZERO circular wrap-around.

    Splits ``shift_samples = int_shift + frac_shift`` with ``|frac_shift| <= 0.5``:
      1. Applies ``int_shift`` cleanly via time-domain slicing from ``buf``
         (zero-padding only if the requested slice exceeds ``buf`` bounds).
      2. Applies only the tiny fractional shift ``frac_shift`` via zero-padded
         mean-subtracted Fourier phase ramp ``exp(+i 2pi f frac_shift)``,
         away from window edges.
    '''
    buf = np.asarray(buf, dtype=np.float64)
    n_buf = len(buf)
    int_shift = int(round(float(shift_samples)))
    frac_shift = float(shift_samples) - float(int_shift)

    # Extra margin around the cropped output so the tiny fractional FFT shift
    # never encounters an abrupt boundary discontinuity
    margin = 32
    req_start = int(crop_start) + int_shift - margin
    req_len = int(n_out) + 2 * margin
    req_end = req_start + req_len

    # Safe slice from buf with zero padding only if outside [0, n_buf)
    seg = np.zeros(req_len, dtype=np.float64)
    src_s = max(0, req_start)
    src_e = min(n_buf, req_end)
    if src_e > src_s:
        dst_s = src_s - req_start
        seg[dst_s : dst_s + (src_e - src_s)] = buf[src_s:src_e]

    if abs(frac_shift) < 1e-6:
        return seg[margin : margin + n_out].copy()

    # Mean-subtracted zero-padded Fourier linear-phase shift for |frac| <= 0.5
    mean_val = float(np.mean(seg))
    centered = seg - mean_val
    n_fft = next_fast_len(req_len + 64)
    spec = rfft(centered, n=n_fft)
    freqs = rfftfreq(n_fft, d=1.0)
    phase = np.exp(1j * 2.0 * np.pi * freqs * frac_shift)
    shifted = irfft(spec * phase, n=n_fft)[:req_len] + mean_val
    return shifted[margin : margin + n_out].copy()


# ---------------------------------------------------------------------------
# Multi-Channel / 3C Alignment Engine
# ---------------------------------------------------------------------------

def _pick_reference_event_index(waveforms_by_ch, valid_by_ch, core_idx=None):
    ''' Choose the reference event index (REDPy core if valid, else highest-SNR). '''
    channels = list(waveforms_by_ch.keys())
    if not channels:
        return 0
    n_events = len(next(iter(waveforms_by_ch.values())))
    if n_events == 0:
        return 0

    if core_idx is not None and 0 <= int(core_idx) < n_events:
        if any(valid_by_ch[ch][int(core_idx)] for ch in channels):
            return int(core_idx)

    # Fallback: event valid on the most channels with highest median peak energy
    best_idx = 0
    best_score = (-1, -1.0)
    for m in range(n_events):
        n_ok = sum(1 for ch in channels if valid_by_ch[ch][m])
        peaks = [
            float(np.max(np.abs(waveforms_by_ch[ch][m])))
            for ch in channels
            if valid_by_ch[ch][m]
        ]
        score = (n_ok, float(np.median(peaks)) if peaks else 0.0)
        if score > best_score:
            best_score = score
            best_idx = m
    return best_idx


def align_family_waveforms(
    buffered_by_ch,
    sr_by_ch,
    pre_sec,
    post_sec,
    pad_shift_sec,
    core_idx=None,
    align_mode='none',
    max_shift_sec=0.25,
    align_component='Z',
    align_win_pre_sec=None,
    align_win_post_sec=None,
    align_fmin=0.0,
    align_fmax=0.0,
    two_pass=False,
):
    ''' Align buffered family waveforms across channels and crop to ``[-pre_sec, +post_sec]``.

    Supports:
      - ``'none'``: No shifting (trusts stored/catalog times), still computes zero-lag CC.
      - ``'network_sync'``: One robust event lag (in seconds) applied synchronously to all channels.
      - ``'per_station_3c'``: Groups channels by ``(net, sta, loc)``, estimates lag on the
        component ending with ``align_component`` (default ``'Z'``), and shifts E/N/Z
        synchronously to preserve S-P times and 3C polarization.
      - ``'per_channel'``: Independent lag estimated and applied per channel.

    Handles heterogeneous sampling rates cleanly via ``sr_by_ch[ch_key]``.
    '''
    channels = list(buffered_by_ch.keys())
    if not channels:
        return {}, {}, {}, {}, 0

    n_events = len(buffered_by_ch[channels[0]])
    valid_by_ch = {
        ch: np.array([is_trace_valid(buffered_by_ch[ch][m]) for m in range(n_events)], dtype=bool)
        for ch in channels
    }
    ref_idx = _pick_reference_event_index(buffered_by_ch, valid_by_ch, core_idx=core_idx)

    # Precompute per-channel sample grid geometry
    geom = {}
    for ch in channels:
        sr = float(sr_by_ch[ch])
        pad_smp = int(round(float(pad_shift_sec) * sr))
        pre_smp = int(round(float(pre_sec) * sr))
        post_smp = int(round(float(post_sec) * sr))
        n_out = max(2, pre_smp + post_smp)
        a_pre = pre_sec if align_win_pre_sec is None else min(float(align_win_pre_sec), float(pre_sec))
        a_post = post_sec if align_win_post_sec is None else min(float(align_win_post_sec), float(post_sec))
        a_s = max(0, pre_smp - int(round(a_pre * sr)))
        a_e = min(n_out, pre_smp + int(round(a_post * sr)))
        if a_e - a_s < 8:
            a_s, a_e = 0, n_out
        geom[ch] = {
            'sr': sr,
            'pad_smp': pad_smp,
            'pre_smp': pre_smp,
            'n_out': n_out,
            'a_s': a_s,
            'a_e': a_e,
        }

    def _prep_for_lag(buf, ch):
        sr = geom[ch]['sr']
        return _bandpass_for_alignment(buf, sr, align_fmin, align_fmax)

    def _run_pass(ref_waveforms_cropped=None):
        lags_sec = {ch: np.zeros(n_events, dtype=np.float64) for ch in channels}
        ccs = {ch: np.zeros(n_events, dtype=np.float64) for ch in channels}

        # Precompute filtered alignment reference snippets for each channel
        ref_align_snips = {}
        filt_bufs = {}
        for ch in channels:
            g = geom[ch]
            filt_bufs[ch] = [
                _prep_for_lag(buffered_by_ch[ch][m], ch) if valid_by_ch[ch][m] else buffered_by_ch[ch][m]
                for m in range(n_events)
            ]
            if ref_waveforms_cropped is not None and ch in ref_waveforms_cropped:
                ref_raw = _prep_for_lag(ref_waveforms_cropped[ch], ch)
                ref_align_snips[ch] = ref_raw[g['a_s'] : g['a_e']]
            else:
                # Pick ref_idx if valid on this channel, else first valid event on this channel
                ch_ref_m = ref_idx
                if not valid_by_ch[ch][ch_ref_m]:
                    valids = np.where(valid_by_ch[ch])[0]
                    ch_ref_m = int(valids[0]) if len(valids) > 0 else 0
                ref_cropped = filt_bufs[ch][ch_ref_m][g['pad_smp'] : g['pad_smp'] + g['n_out']]
                ref_align_snips[ch] = ref_cropped[g['a_s'] : g['a_e']]

        mode = str(align_mode or 'none').strip().lower()

        if mode == 'none':
            for ch in channels:
                g = geom[ch]
                ref_snip = ref_align_snips[ch]
                for m in range(n_events):
                    if not valid_by_ch[ch][m]:
                        continue
                    sig_cropped = filt_bufs[ch][m][g['pad_smp'] : g['pad_smp'] + g['n_out']]
                    ccs[ch][m] = _normalized_zero_lag_cc(ref_snip, sig_cropped[g['a_s'] : g['a_e']])
        elif mode == 'per_channel':
            for ch in channels:
                g = geom[ch]
                ref_snip = ref_align_snips[ch]
                for m in range(n_events):
                    if not valid_by_ch[ch][m]:
                        continue
                    sig_cropped = filt_bufs[ch][m][g['pad_smp'] : g['pad_smp'] + g['n_out']]
                    lag_s, cc_v = estimate_subsample_lag(
                        ref_snip, sig_cropped[g['a_s'] : g['a_e']], g['sr'], max_shift_sec
                    )
                    lags_sec[ch][m] = lag_s
                    ccs[ch][m] = cc_v
        elif mode == 'per_station_3c':
            # Group by physical sensor triplet (net, sta, loc)
            groups = {}
            for ch in channels:
                net, sta, loc, _cha = ch
                groups.setdefault((net, sta, loc), []).append(ch)

            comp_suffix = str(align_component or 'Z').strip().upper()
            for _grp_key, grp_chs in groups.items():
                # Find preferred component (e.g. *Z), fallback to channel with most valid traces
                ref_ch = None
                for ch in grp_chs:
                    if str(ch[3]).upper().endswith(comp_suffix):
                        ref_ch = ch
                        break
                if ref_ch is None:
                    ref_ch = max(grp_chs, key=lambda c: int(np.sum(valid_by_ch[c])))

                g_ref = geom[ref_ch]
                ref_snip = ref_align_snips[ref_ch]
                for m in range(n_events):
                    lag_s = 0.0
                    if valid_by_ch[ref_ch][m]:
                        sig_cropped = filt_bufs[ref_ch][m][
                            g_ref['pad_smp'] : g_ref['pad_smp'] + g_ref['n_out']
                        ]
                        lag_s, _cc_ref = estimate_subsample_lag(
                            ref_snip,
                            sig_cropped[g_ref['a_s'] : g_ref['a_e']],
                            g_ref['sr'],
                            max_shift_sec,
                        )
                    else:
                        # Fallback to another valid component of this same sensor for event m
                        for alt_ch in grp_chs:
                            if valid_by_ch[alt_ch][m]:
                                g_alt = geom[alt_ch]
                                sig_cropped = filt_bufs[alt_ch][m][
                                    g_alt['pad_smp'] : g_alt['pad_smp'] + g_alt['n_out']
                                ]
                                lag_s, _ = estimate_subsample_lag(
                                    ref_align_snips[alt_ch],
                                    sig_cropped[g_alt['a_s'] : g_alt['a_e']],
                                    g_alt['sr'],
                                    max_shift_sec,
                                )
                                break
                    for ch in grp_chs:
                        lags_sec[ch][m] = lag_s
        elif mode == 'network_sync':
            # Prefer one reference component per sensor (e.g. *Z) to avoid 3C over-weighting
            groups = {}
            for ch in channels:
                net, sta, loc, _cha = ch
                groups.setdefault((net, sta, loc), []).append(ch)
            comp_suffix = str(align_component or 'Z').strip().upper()
            sync_chs = []
            for grp_chs in groups.values():
                chosen = next(
                    (c for c in grp_chs if str(c[3]).upper().endswith(comp_suffix)),
                    grp_chs[0],
                )
                sync_chs.append(chosen)

            for m in range(n_events):
                cand_lags = []
                cand_ccs = []
                for ch in sync_chs:
                    if not valid_by_ch[ch][m]:
                        continue
                    g = geom[ch]
                    sig_cropped = filt_bufs[ch][m][g['pad_smp'] : g['pad_smp'] + g['n_out']]
                    lag_s, cc_v = estimate_subsample_lag(
                        ref_align_snips[ch],
                        sig_cropped[g['a_s'] : g['a_e']],
                        g['sr'],
                        max_shift_sec,
                    )
                    cand_lags.append(lag_s)
                    cand_ccs.append(cc_v)

                if cand_lags:
                    good = [lg for lg, cv in zip(cand_lags, cand_ccs) if cv >= 0.30]
                    if good:
                        net_lag = float(np.median(good))
                    else:
                        net_lag = float(cand_lags[int(np.argmax(cand_ccs))])
                else:
                    net_lag = 0.0

                for ch in channels:
                    lags_sec[ch][m] = net_lag

        # Shift original unmodified buffered traces & compute exact post-shift CC
        aligned_by_ch = {}
        for ch in channels:
            g = geom[ch]
            mat = np.zeros((n_events, g['n_out']), dtype=np.float64)
            ref_snip = ref_align_snips[ch]
            for m in range(n_events):
                if not valid_by_ch[ch][m]:
                    continue
                shift_smp = lags_sec[ch][m] * g['sr']
                aligned_tr = shift_and_crop_buffered(
                    buffered_by_ch[ch][m],
                    shift_samples=shift_smp,
                    crop_start=g['pad_smp'],
                    n_out=g['n_out'],
                )
                mat[m, :] = aligned_tr
                # Exact post-shift normalized CC (on filtered copy if bandpass enabled)
                aligned_filt = _prep_for_lag(aligned_tr, ch)
                ccs[ch][m] = _normalized_zero_lag_cc(
                    ref_snip, aligned_filt[g['a_s'] : g['a_e']]
                )
            aligned_by_ch[ch] = mat

        return aligned_by_ch, lags_sec, ccs

    aligned_by_ch, lags_sec, ccs = _run_pass(ref_waveforms_cropped=None)

    if two_pass and str(align_mode or 'none').strip().lower() != 'none' and n_events >= 3:
        # Pass 2: build interim unit-normalized mean stack per channel and re-align
        interim_refs = {}
        for ch in channels:
            v_mask = valid_by_ch[ch]
            if int(np.sum(v_mask)) >= 2:
                mat = aligned_by_ch[ch][v_mask]
                peaks = np.max(np.abs(mat), axis=1, keepdims=True)
                peaks = np.where(peaks > 1e-15, peaks, 1.0)
                interim_refs[ch] = np.mean(mat / peaks, axis=0)
        if interim_refs:
            aligned_by_ch, lags_sec, ccs = _run_pass(ref_waveforms_cropped=interim_refs)

    return aligned_by_ch, lags_sec, ccs, valid_by_ch, ref_idx


# ---------------------------------------------------------------------------
# Normalization, Stacking & Automatic QC Metrics
# ---------------------------------------------------------------------------

def normalize_trace(w, mode='window_amp', win_amp=None, core_slice=None):
    ''' Normalize a single aligned trace according to ``mode``.

    Returns ``(normalized_trace, scale_factor)`` where ``normalized = w / scale``.
    '''
    w = np.asarray(w, dtype=np.float64)
    mode = str(mode or 'window_amp').strip().lower()
    if mode == 'none':
        return w.copy(), 1.0

    if mode == 'window_amp':
        if win_amp is not None and np.isfinite(win_amp) and float(win_amp) > 1e-15:
            scale = float(win_amp)
        elif core_slice is not None:
            seg = w[core_slice]
            scale = float(np.max(np.abs(seg))) if len(seg) > 0 else float(np.max(np.abs(w)))
        else:
            scale = float(np.max(np.abs(w)))
    elif mode == 'rms':
        scale = float(np.sqrt(np.mean(w * w)))
    elif mode == 'peak':
        scale = float(np.max(np.abs(w)))
    else:
        scale = 1.0

    if scale < 1e-15:
        scale = 1.0
    return w / scale, scale


def compute_channel_stack(
    matrix,
    valid_mask,
    operator='mean',
    pws_power=2.0,
    normalize_output=False,
):
    ''' Compute stacked waveform and per-sample spread across valid rows of ``matrix``.

    Operators:
      - ``'mean'``: arithmetic mean + sample-wise standard deviation
      - ``'median'``: sample-wise median + robust MAD sigma (``1.4826 * MAD``)
      - ``'pws'``: Schimmel & Paulssen (1997) Phase-Weighted Stack via Hilbert
        instantaneous phase coherence ``|mean(exp(i*phi))|**pws_power * linear_mean``
        + linear standard deviation.

    Returns ``(stack, spread, n_valid)``.
    '''
    n_out = matrix.shape[1]
    valid_rows = matrix[valid_mask]
    n_valid = int(valid_rows.shape[0])

    if n_valid == 0:
        return np.zeros(n_out, dtype=np.float64), np.zeros(n_out, dtype=np.float64), 0

    op = str(operator or 'mean').strip().lower()
    if n_valid == 1:
        stack = valid_rows[0].copy()
        spread = np.zeros(n_out, dtype=np.float64)
    elif op == 'median':
        stack = np.median(valid_rows, axis=0)
        mad = np.median(np.abs(valid_rows - stack[None, :]), axis=0)
        spread = 1.4826 * mad
    elif op == 'pws':
        lin_mean = np.mean(valid_rows, axis=0)
        spread = np.std(valid_rows, axis=0, ddof=1)
        analytic = hilbert(valid_rows, axis=1)
        amp = np.abs(analytic)
        unit_phasor = np.where(amp > 1e-15, analytic / np.where(amp > 1e-15, amp, 1.0), 0.0)
        coherence = np.abs(np.mean(unit_phasor, axis=0))
        stack = lin_mean * (coherence ** float(pws_power))
    else:
        stack = np.mean(valid_rows, axis=0)
        spread = np.std(valid_rows, axis=0, ddof=1)

    if normalize_output:
        peak = float(np.max(np.abs(stack)))
        if peak > 1e-15:
            stack = stack / peak
            spread = spread / peak

    return stack.astype(np.float64), spread.astype(np.float64), n_valid


def compute_stack_qc_metrics(matrix, stack, valid_mask, pre_smp):
    ''' Compute automatic stack quality metrics:
      - ``mean_cc_to_stack``: mean normalized correlation of valid members vs stack
      - ``snr_stack``: post-onset RMS / pre-onset RMS of final stack
      - ``median_snr_event``: median post/pre RMS SNR across individual valid members
      - ``snr_gain``: ``snr_stack / median_snr_event`` (ideal ~ sqrt(N) for white noise)
    '''
    valid_rows = matrix[valid_mask]
    n_valid = int(valid_rows.shape[0])
    if n_valid == 0:
        return {
            'mean_cc_to_stack': float('nan'),
            'snr_stack': float('nan'),
            'median_snr_event': float('nan'),
            'snr_gain': float('nan'),
        }

    ccs = [_normalized_zero_lag_cc(row, stack) for row in valid_rows]
    mean_cc = float(np.mean(ccs))

    n_out = len(stack)
    pre_smp = int(pre_smp)
    if pre_smp < 4 or (n_out - pre_smp) < 4:
        return {
            'mean_cc_to_stack': mean_cc,
            'snr_stack': float('nan'),
            'median_snr_event': float('nan'),
            'snr_gain': float('nan'),
        }

    def _trace_snr(arr):
        noise_rms = float(np.sqrt(np.mean(arr[:pre_smp] ** 2)))
        sig_rms = float(np.sqrt(np.mean(arr[pre_smp:] ** 2)))
        if noise_rms < 1e-15:
            return float('nan')
        return sig_rms / noise_rms

    snr_stack = _trace_snr(stack)
    ev_snrs = [_trace_snr(row) for row in valid_rows]
    finite_ev = [v for v in ev_snrs if np.isfinite(v) and v > 0.0]
    med_ev_snr = float(np.median(finite_ev)) if finite_ev else float('nan')
    if np.isfinite(snr_stack) and np.isfinite(med_ev_snr) and med_ev_snr > 1e-15:
        snr_gain = float(snr_stack / med_ev_snr)
    else:
        snr_gain = float('nan')

    return {
        'mean_cc_to_stack': mean_cc,
        'snr_stack': snr_stack,
        'median_snr_event': med_ev_snr,
        'snr_gain': snr_gain,
    }


# ---------------------------------------------------------------------------
# Option 1 Extractor: Directly from REDPy HDF5 rtable
# ---------------------------------------------------------------------------

def extract_family_waveforms_from_detector(
    detector,
    fnum,
    station_filter='',
    pre_sec=0.0,
    post_sec=0.0,
    pad_shift_sec=0.0,
):
    ''' Extract buffered member waveforms and metadata for family ``fnum`` directly
    from REDPy's HDF5 ``rtable`` (zero continuous-archive disk reads).

    When ``pre_sec <= 0`` or ``post_sec <= 0``, defaults to REDPy's standard
    window ``[0.5 * winlen / samprate, 1.5 * winlen / samprate]``.
    '''
    import matplotlib.dates as mdates

    members = detector.get_members(int(fnum))
    if len(members) == 0:
        return None

    sr = float(detector.get('samprate'))
    winlen = int(detector.get('winlen'))
    wshape = int(detector.get('wshape'))
    nsta = int(detector.get('nsta'))

    stations = list(detector.get('station'))
    channels_cfg = list(detector.get('channel'))
    networks = list(detector.get('network'))
    locations = [normalize_location(loc) for loc in detector.get('location')]

    eff_pre = float(pre_sec) if float(pre_sec) > 0.0 else (0.5 * winlen / sr)
    eff_post = float(post_sec) if float(post_sec) > 0.0 else (1.5 * winlen / sr)
    eff_pad = max(0.0, float(pad_shift_sec))

    # Select matching station indices
    sel_sta_indices = [
        idx for idx in range(nsta)
        if match_station_channel(stations[idx], channels_cfg[idx], station_filter=station_filter)
    ]
    if not sel_sta_indices:
        return None

    # Sort members chronologically for clean deterministic output
    rtable = detector.get('rtable')
    rtimes_mpl = rtable.get('startTimeMPL', members)
    win_starts = rtable.get('windowStart', members)
    aligned_mpl = rtimes_mpl + win_starts / (sr * 86400.0)
    order = np.argsort(aligned_mpl)
    members_sorted = members[order]

    core_rtable_idx = int(detector.get('ftable', 'core', int(fnum)))
    core_pos = None
    for pos, m_idx in enumerate(members_sorted):
        if int(m_idx) == core_rtable_idx:
            core_pos = pos
            break

    rows = detector.get('rtable', row=members_sorted)
    pre_smp = int(round(eff_pre * sr))
    post_smp = int(round(eff_post * sr))
    pad_smp = int(round(eff_pad * sr))
    buf_len = pre_smp + post_smp + 2 * pad_smp

    buffered_by_ch = {}
    sr_by_ch = {}
    win_amps_by_ch = {}
    for sta_idx in sel_sta_indices:
        ch_key = (networks[sta_idx], stations[sta_idx], locations[sta_idx], channels_cfg[sta_idx])
        buffered_by_ch[ch_key] = []
        sr_by_ch[ch_key] = sr
        win_amps_by_ch[ch_key] = []

    events_meta = []
    for pos, row in enumerate(rows):
        wstart = int(row['windowStart'])
        t_align_mpl = float(row['startTimeMPL']) + float(wstart) / (sr * 86400.0)
        t_align_utc = UTCDateTime(mdates.num2date(t_align_mpl))
        fi_row = row['FI']
        with np.errstate(invalid='ignore'):
            fi_mean = float(np.nanmean(fi_row))
        events_meta.append({
            'event_index': pos,
            'rtable_id': int(row['id']),
            'event_id': int(row['id']),
            'is_core': (pos == core_pos),
            'nominal_time_utc': t_align_utc,
            'fi': fi_mean,
            'description': f'REDPy fam {fnum} id={int(row["id"])}',
        })

        wf_all = row['waveform']
        amp_row = row['windowAmp']
        for sta_idx in sel_sta_indices:
            ch_key = (networks[sta_idx], stations[sta_idx], locations[sta_idx], channels_cfg[sta_idx])
            sta_wf = wf_all[sta_idx * wshape : (sta_idx + 1) * wshape]
            req_s = wstart - pre_smp - pad_smp
            req_e = req_s + buf_len
            seg = np.zeros(buf_len, dtype=np.float64)
            src_s = max(0, req_s)
            src_e = min(wshape, req_e)
            if src_e > src_s:
                dst_s = src_s - req_s
                seg[dst_s : dst_s + (src_e - src_s)] = sta_wf[src_s:src_e]
            buffered_by_ch[ch_key].append(seg)
            amp_val = float(amp_row[sta_idx]) if np.ndim(amp_row) >= 1 else float(amp_row)
            win_amps_by_ch[ch_key].append(amp_val)

    return {
        'fam_key': f'fam_{int(fnum):05d}',
        'fam_num': int(fnum),
        'buffered_by_ch': buffered_by_ch,
        'sr_by_ch': sr_by_ch,
        'win_amps_by_ch': win_amps_by_ch,
        'events_meta': events_meta,
        'core_idx': core_pos,
        'pre_sec': eff_pre,
        'post_sec': eff_post,
        'pad_shift_sec': eff_pad,
        'core_win_sec': float(winlen) / sr,
    }


# ---------------------------------------------------------------------------
# Full Family Stacking Pipeline (Shared by Option 1 & Option 2)
# ---------------------------------------------------------------------------

def compute_family_stack(
    family_bundle,
    align_mode='none',
    max_shift_sec=0.20,
    align_component='Z',
    align_win_pre_sec=None,
    align_win_post_sec=None,
    align_fmin=0.0,
    align_fmax=0.0,
    two_pass=False,
    min_cc_for_stack=0.0,
    stack_operator='mean',
    pws_power=2.0,
    normalize_mode='window_amp',
    normalize_stack_output=False,
):
    ''' Run alignment, per-event normalization, stacking, spread, and automatic QC
    metrics on a family bundle produced by either Option 1 (HDF5) or Option 2 (EventLooper).
    '''
    buffered_by_ch = family_bundle['buffered_by_ch']
    sr_by_ch = family_bundle['sr_by_ch']
    win_amps_by_ch = family_bundle.get('win_amps_by_ch') or {}
    events_meta = family_bundle['events_meta']
    pre_sec = float(family_bundle['pre_sec'])
    post_sec = float(family_bundle['post_sec'])
    pad_shift_sec = float(family_bundle['pad_shift_sec'])
    core_idx = family_bundle.get('core_idx')
    core_win_sec = float(family_bundle.get('core_win_sec') or post_sec)

    aligned_by_ch, lags_sec, ccs, valid_by_ch, ref_idx = align_family_waveforms(
        buffered_by_ch=buffered_by_ch,
        sr_by_ch=sr_by_ch,
        pre_sec=pre_sec,
        post_sec=post_sec,
        pad_shift_sec=pad_shift_sec,
        core_idx=core_idx,
        align_mode=align_mode,
        max_shift_sec=max_shift_sec,
        align_component=align_component,
        align_win_pre_sec=align_win_pre_sec,
        align_win_post_sec=align_win_post_sec,
        align_fmin=align_fmin,
        align_fmax=align_fmax,
        two_pass=two_pass,
    )

    channels = list(aligned_by_ch.keys())
    n_events = len(events_meta)

    stacks_by_ch = {}
    spreads_by_ch = {}
    norm_matrices_by_ch = {}
    scales_by_ch = {}
    included_by_ch = {}
    qc_by_ch = {}
    n_valid_by_ch = {}

    min_cc = float(min_cc_for_stack or 0.0)

    for ch in channels:
        sr = float(sr_by_ch[ch])
        mat = aligned_by_ch[ch]
        n_out = mat.shape[1]
        pre_smp = int(round(pre_sec * sr))
        core_end_smp = min(n_out, pre_smp + max(4, int(round(core_win_sec * sr))))
        core_slice = slice(max(0, pre_smp), core_end_smp)

        v_mask = valid_by_ch[ch].copy()
        if min_cc > 0.0:
            cc_mask = v_mask & (ccs[ch] >= min_cc)
            # Always keep at least the valid reference trace if min_cc filters everything
            if int(np.sum(cc_mask)) == 0 and int(np.sum(v_mask)) > 0:
                if v_mask[ref_idx]:
                    cc_mask[ref_idx] = True
                else:
                    cc_mask[int(np.where(v_mask)[0][0])] = True
            inc_mask = cc_mask
        else:
            inc_mask = v_mask

        ch_win_amps = win_amps_by_ch.get(ch)
        norm_mat = np.zeros_like(mat)
        scales = np.ones(n_events, dtype=np.float64)
        for m in range(n_events):
            if not v_mask[m]:
                continue
            w_amp = ch_win_amps[m] if (ch_win_amps is not None and m < len(ch_win_amps)) else None
            norm_tr, sc = normalize_trace(
                mat[m], mode=normalize_mode, win_amp=w_amp, core_slice=core_slice
            )
            norm_mat[m] = norm_tr
            scales[m] = sc

        stack, spread, n_valid = compute_channel_stack(
            norm_mat,
            inc_mask,
            operator=stack_operator,
            pws_power=pws_power,
            normalize_output=normalize_stack_output,
        )
        qc = compute_stack_qc_metrics(norm_mat, stack, inc_mask, pre_smp=pre_smp)

        stacks_by_ch[ch] = stack
        spreads_by_ch[ch] = spread
        norm_matrices_by_ch[ch] = norm_mat
        scales_by_ch[ch] = scales
        included_by_ch[ch] = inc_mask
        qc_by_ch[ch] = qc
        n_valid_by_ch[ch] = n_valid

    return {
        'fam_key': family_bundle['fam_key'],
        'fam_num': family_bundle['fam_num'],
        'channels': channels,
        'sr_by_ch': sr_by_ch,
        'pre_sec': pre_sec,
        'post_sec': post_sec,
        'ref_idx': ref_idx,
        'events_meta': events_meta,
        'aligned_raw_by_ch': aligned_by_ch,
        'aligned_norm_by_ch': norm_matrices_by_ch,
        'scales_by_ch': scales_by_ch,
        'lags_sec': lags_sec,
        'ccs': ccs,
        'valid_by_ch': valid_by_ch,
        'included_by_ch': included_by_ch,
        'stacks_by_ch': stacks_by_ch,
        'spreads_by_ch': spreads_by_ch,
        'n_valid_by_ch': n_valid_by_ch,
        'qc_by_ch': qc_by_ch,
        'stack_operator': str(stack_operator),
        'normalize_mode': str(normalize_mode),
        'normalize_stack_output': bool(normalize_stack_output),
        'align_mode': str(align_mode),
    }


# ---------------------------------------------------------------------------
# ObsPy Stream Builders (Stacked & Aligned Individual Event Gather)
# ---------------------------------------------------------------------------

def build_stacked_stream(stack_result):
    ''' Build an ``obspy.Stream`` containing 1 stacked float64 ``Trace`` per channel. '''
    st = Stream()
    events_meta = stack_result['events_meta']
    ref_idx = stack_result['ref_idx']
    pre_sec = float(stack_result['pre_sec'])
    ref_time_utc = (
        events_meta[ref_idx]['nominal_time_utc']
        if events_meta
        else COMMON_REF_EPOCH
    )

    for ch in stack_result['channels']:
        net, sta, loc, cha = ch
        sr = float(stack_result['sr_by_ch'][ch])
        data = np.ascontiguousarray(stack_result['stacks_by_ch'][ch], dtype=np.float64)
        tr = Trace(
            data=data,
            header={
                'network': str(net),
                'station': str(sta),
                'location': str(loc),
                'channel': str(cha),
                'starttime': UTCDateTime(ref_time_utc) - pre_sec,
                'sampling_rate': sr,
            },
        )
        tr.stats.redpy = {
            'product': 'family_stack',
            'fam_key': stack_result['fam_key'],
            'fam_num': int(stack_result['fam_num']),
            'n_events_total': len(events_meta),
            'n_valid': int(stack_result['n_valid_by_ch'][ch]),
            'pre_sec': pre_sec,
            'post_sec': float(stack_result['post_sec']),
            'ref_time_utc': UTCDateTime(ref_time_utc).isoformat(),
            'stack_operator': stack_result['stack_operator'],
            'normalize_mode': stack_result['normalize_mode'],
            'normalize_stack_output': stack_result['normalize_stack_output'],
            'align_mode': stack_result['align_mode'],
            'mean_cc_to_stack': float(stack_result['qc_by_ch'][ch]['mean_cc_to_stack']),
            'snr_gain': float(stack_result['qc_by_ch'][ch]['snr_gain']),
        }
        st.append(tr)
    return st


def build_aligned_events_stream(
    stack_result,
    time_mode='true_utc',
    apply_norm=False,
    channels_subset=None,
):
    ''' Build an ``obspy.Stream`` containing all individual aligned event waveforms
    (``M x N_ch`` float64 ``Trace`` objects) for the family.

    Parameters
    ----------
    time_mode : {'true_utc', 'common_reference'}
        - ``'true_utc'``: ``tr.stats.starttime = (nominal_time + lag_sec) - pre_sec``.
        - ``'common_reference'``: ``tr.stats.starttime = 2000-01-01T00:00:00 - pre_sec``.
    apply_norm : bool
        If False (default), exports true relative event amplitudes; if True,
        exports the pre-stack normalized traces.
    '''
    st = Stream()
    meta_rows = []
    events_meta = stack_result['events_meta']
    pre_sec = float(stack_result['pre_sec'])
    post_sec = float(stack_result['post_sec'])
    tmode = str(time_mode or 'true_utc').strip().lower()
    src_dict = (
        stack_result['aligned_norm_by_ch']
        if apply_norm
        else stack_result['aligned_raw_by_ch']
    )
    chs = list(channels_subset) if channels_subset is not None else list(stack_result['channels'])

    trace_idx = 0
    for ch in chs:
        net, sta, loc, cha = ch
        sr = float(stack_result['sr_by_ch'][ch])
        mat = src_dict[ch]
        valid_mask = stack_result['valid_by_ch'][ch]
        inc_mask = stack_result['included_by_ch'][ch]
        lags = stack_result['lags_sec'][ch]
        ccs = stack_result['ccs'][ch]
        scales = stack_result['scales_by_ch'][ch]

        for m, ev_m in enumerate(events_meta):
            if not valid_mask[m]:
                continue
            lag_s = float(lags[m])
            aligned_utc = UTCDateTime(ev_m['nominal_time_utc']) + lag_s
            if tmode == 'common_reference':
                tr_start = COMMON_REF_EPOCH - pre_sec
            else:
                tr_start = aligned_utc - pre_sec

            data = np.ascontiguousarray(mat[m], dtype=np.float64)
            tr = Trace(
                data=data,
                header={
                    'network': str(net),
                    'station': str(sta),
                    'location': str(loc),
                    'channel': str(cha),
                    'starttime': tr_start,
                    'sampling_rate': sr,
                },
            )
            tr.stats.redpy = {
                'product': 'aligned_event',
                'fam_key': stack_result['fam_key'],
                'fam_num': int(stack_result['fam_num']),
                'event_index': int(ev_m['event_index']),
                'event_id': int(ev_m.get('event_id', m)),
                'rtable_id': int(ev_m.get('rtable_id', -1)),
                'is_core': bool(ev_m.get('is_core', False)),
                'nominal_time_utc': UTCDateTime(ev_m['nominal_time_utc']).isoformat(),
                'aligned_time_utc': aligned_utc.isoformat(),
                'lag_s': lag_s,
                'cc_to_ref': float(ccs[m]),
                'scale_factor': float(scales[m]),
                'fi': float(ev_m.get('fi', float('nan'))),
                'pre_sec': pre_sec,
                'post_sec': post_sec,
                'normalized': bool(apply_norm),
                'included_in_stack': bool(inc_mask[m]),
            }
            st.append(tr)
            meta_rows.append({
                'trace_idx': trace_idx,
                'fam_key': stack_result['fam_key'],
                'fam_num': int(stack_result['fam_num']),
                'network': str(net),
                'station': str(sta),
                'location': str(loc),
                'channel': str(cha),
                'event_index': int(ev_m['event_index']),
                'event_id': int(ev_m.get('event_id', m)),
                'is_core': bool(ev_m.get('is_core', False)),
                'trace_starttime_utc': tr_start.isoformat(),
                'aligned_time_utc': aligned_utc.isoformat(),
                'lag_s': lag_s,
                'cc_to_ref': float(ccs[m]),
                'scale_factor': float(scales[m]),
                'fi': float(ev_m.get('fi', float('nan'))),
                'included_in_stack': bool(inc_mask[m]),
                'normalized': bool(apply_norm),
            })
            trace_idx += 1

    return st, meta_rows


# ---------------------------------------------------------------------------
# Headless OO Matplotlib Diagnostic Stack Figure (WXAgg-Safe, Zero Leaks)
# ---------------------------------------------------------------------------

def plot_family_stack_figure(stack_result, filepath):
    ''' Render a headless diagnostic stack figure using Matplotlib's OO Figure +
    FigureCanvasAgg API (zero ``pyplot`` calls, zero backend mutations, zero leaks).
    '''
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    channels = stack_result['channels']
    if not channels:
        return None

    n_ch = len(channels)
    fig_h = max(2.8, min(2.2 * n_ch + 1.1, 28.0))
    fig = Figure(figsize=(10.0, fig_h), dpi=150, facecolor='white')
    canvas = FigureCanvasAgg(fig)

    pre_sec = float(stack_result['pre_sec'])
    ref_idx = stack_result['ref_idx']
    op_label = stack_result['stack_operator'].upper()
    norm_label = stack_result['normalize_mode']
    align_label = stack_result['align_mode']

    axes = fig.subplots(n_ch, 1, sharex=True)
    if n_ch == 1:
        axes = [axes]

    for ax, ch in zip(axes, channels):
        net, sta, loc, cha = ch
        sr = float(stack_result['sr_by_ch'][ch])
        stack = stack_result['stacks_by_ch'][ch]
        spread = stack_result['spreads_by_ch'][ch]
        norm_mat = stack_result['aligned_norm_by_ch'][ch]
        inc_mask = stack_result['included_by_ch'][ch]
        n_valid = int(stack_result['n_valid_by_ch'][ch])
        qc = stack_result['qc_by_ch'][ch]

        t_rel = np.arange(len(stack), dtype=np.float64) / sr - pre_sec

        # Overlay up to 60 individual aligned traces lightly in grey
        valid_indices = np.where(inc_mask)[0]
        if len(valid_indices) > 60:
            step = max(1, len(valid_indices) // 60)
            plot_indices = valid_indices[::step][:60]
        else:
            plot_indices = valid_indices

        scale_disp = 1.0
        if stack_result['normalize_stack_output']:
            raw_stack_peak = float(np.max(np.abs(np.mean(norm_mat[inc_mask], axis=0)))) if n_valid > 0 else 1.0
            scale_disp = raw_stack_peak if raw_stack_peak > 1e-15 else 1.0

        for m in plot_indices:
            ax.plot(t_rel, norm_mat[m] / scale_disp, color='#999999', linewidth=0.35, alpha=0.25)

        if n_valid > 1:
            ax.fill_between(
                t_rel,
                stack - spread,
                stack + spread,
                color='#d62728',
                alpha=0.18,
                linewidth=0.0,
                label='±1σ / MAD',
            )

        if 0 <= ref_idx < norm_mat.shape[0] and stack_result['valid_by_ch'][ch][ref_idx]:
            ax.plot(
                t_rel,
                norm_mat[ref_idx] / scale_disp,
                color='#1f77b4',
                linewidth=0.75,
                alpha=0.75,
                label='Core / Ref',
            )

        ax.plot(t_rel, stack, color='#b2182b', linewidth=1.35, label=f'{op_label} Stack')
        ax.axvline(0.0, color='#333333', linestyle='--', linewidth=0.7, alpha=0.7)

        cc_v = qc['mean_cc_to_stack']
        snr_g = qc['snr_gain']
        cc_str = f'CC={cc_v:.2f}' if np.isfinite(cc_v) else 'CC=n/a'
        snr_str = f'SNR×{snr_g:.2f}' if np.isfinite(snr_g) else 'SNR=n/a'
        loc_disp = loc if loc else '--'
        ax.set_ylabel(f'{sta}.{loc_disp}.{cha}', fontsize=8, fontweight='bold')
        ax.set_title(f'{net}.{sta}.{loc_disp}.{cha}  |  N={n_valid}  |  {cc_str}  |  {snr_str}', loc='right', fontsize=7.5)
        ax.grid(True, linestyle=':', alpha=0.35)

    axes[0].legend(loc='upper left', fontsize=7, frameon=True, ncol=4)
    axes[-1].set_xlabel('Time relative to aligned event onset [s]', fontsize=8.5)
    fig.suptitle(
        f"{stack_result['fam_key']}  —  {op_label} Stack (norm={norm_label}, align={align_label}, "
        f"M={len(stack_result['events_meta'])})",
        fontsize=10,
        fontweight='bold',
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.96])

    os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
    canvas.print_figure(filepath, dpi=150)
    fig.clear()
    return filepath


# ---------------------------------------------------------------------------
# Disk Exporters & ResultBag Summary Publisher
# ---------------------------------------------------------------------------

def _write_mseed_float64(stream, filepath):
    ''' Write an ObsPy Stream to MiniSEED using lossless FLOAT64 encoding. '''
    if len(stream) == 0:
        return None
    os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
    out_st = Stream()
    for tr in stream:
        tc = tr.copy()
        tc.data = np.ascontiguousarray(tc.data, dtype=np.float64)
        out_st.append(tc)
    out_st.write(filepath, format='MSEED', encoding='FLOAT64', reclen=4096)
    return filepath


def _write_meta_csv(meta_rows, filepath):
    os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
    fieldnames = [
        'trace_idx', 'fam_key', 'fam_num', 'network', 'station', 'location',
        'channel', 'event_index', 'event_id', 'is_core', 'trace_starttime_utc',
        'aligned_time_utc', 'lag_s', 'cc_to_ref', 'scale_factor', 'fi',
        'included_in_stack', 'normalized',
    ]
    with open(filepath, 'w', newline='', encoding='utf-8') as fp:
        writer = csv.DictWriter(fp, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(meta_rows)
    return filepath


def export_family_stack_products(
    stack_result,
    output_dir,
    write_stack_mseed=True,
    write_stack_npz=True,
    write_stack_csv=False,
    plot_figure=True,
    plot_format='png',
    export_aligned_stream=False,
    aligned_stream_format='mseed',
    aligned_stream_time_mode='true_utc',
    aligned_stream_apply_norm=False,
    aligned_stream_per_station=False,
):
    ''' Write all requested stack & aligned-event products for one family into ``output_dir``.

    Returns a dictionary of created file paths and summary QC statistics.
    '''
    os.makedirs(output_dir, exist_ok=True)
    prefix = format_family_prefix(stack_result['fam_key'], stack_result['fam_num'])
    channels = stack_result['channels']
    written_files = {}

    # 1. Stacked MiniSEED (FLOAT64)
    if write_stack_mseed and channels:
        st_stack = build_stacked_stream(stack_result)
        mseed_path = os.path.join(output_dir, f'{prefix}_stack.mseed')
        if _write_mseed_float64(st_stack, mseed_path):
            written_files['stack_mseed'] = mseed_path

    # 2. Stacked NumPy archive (.npz) — handles heterogeneous sample rates cleanly
    if write_stack_npz and channels:
        npz_path = os.path.join(output_dir, f'{prefix}_stack.npz')
        events_meta = stack_result['events_meta']
        ref_idx = stack_result['ref_idx']
        ref_time_iso = (
            UTCDateTime(events_meta[ref_idx]['nominal_time_utc']).isoformat()
            if events_meta
            else COMMON_REF_EPOCH.isoformat()
        )
        payload = {
            'fam_key': np.array(stack_result['fam_key']),
            'fam_num': np.array(int(stack_result['fam_num'])),
            'n_events_total': np.array(len(events_meta)),
            'pre_sec': np.array(float(stack_result['pre_sec'])),
            'post_sec': np.array(float(stack_result['post_sec'])),
            'ref_time_utc': np.array(ref_time_iso),
            'stack_operator': np.array(stack_result['stack_operator']),
            'normalize_mode': np.array(stack_result['normalize_mode']),
            'normalize_stack_output': np.array(bool(stack_result['normalize_stack_output'])),
            'align_mode': np.array(stack_result['align_mode']),
            'channels': np.array([format_scnl_filename_part(c) for c in channels]),
            'samprates': np.array([float(stack_result['sr_by_ch'][c]) for c in channels]),
            'n_valid': np.array([int(stack_result['n_valid_by_ch'][c]) for c in channels]),
            'mean_cc_to_stack': np.array([
                float(stack_result['qc_by_ch'][c]['mean_cc_to_stack']) for c in channels
            ]),
            'snr_stack': np.array([
                float(stack_result['qc_by_ch'][c]['snr_stack']) for c in channels
            ]),
            'median_snr_event': np.array([
                float(stack_result['qc_by_ch'][c]['median_snr_event']) for c in channels
            ]),
            'snr_gain': np.array([
                float(stack_result['qc_by_ch'][c]['snr_gain']) for c in channels
            ]),
        }
        # If all channels share the same npts/sr, also provide convenient 2D matrices
        lengths = {len(stack_result['stacks_by_ch'][c]) for c in channels}
        srs = {float(stack_result['sr_by_ch'][c]) for c in channels}
        if len(lengths) == 1 and len(srs) == 1:
            sr0 = float(stack_result['sr_by_ch'][channels[0]])
            n0 = len(stack_result['stacks_by_ch'][channels[0]])
            payload['t_rel_s'] = np.arange(n0, dtype=np.float64) / sr0 - float(stack_result['pre_sec'])
            payload['stack'] = np.vstack([stack_result['stacks_by_ch'][c] for c in channels])
            payload['spread'] = np.vstack([stack_result['spreads_by_ch'][c] for c in channels])
        for idx, ch in enumerate(channels):
            sr = float(stack_result['sr_by_ch'][ch])
            stk = stack_result['stacks_by_ch'][ch]
            spr = stack_result['spreads_by_ch'][ch]
            payload[f'ch{idx}_t_rel_s'] = np.arange(len(stk), dtype=np.float64) / sr - float(stack_result['pre_sec'])
            payload[f'ch{idx}_stack'] = stk
            payload[f'ch{idx}_spread'] = spr

        np.savez_compressed(npz_path, **payload)
        written_files['stack_npz'] = npz_path

    # 3. Stacked CSV (per uniform sample-rate group or combined if single rate)
    if write_stack_csv and channels:
        lengths = {len(stack_result['stacks_by_ch'][c]) for c in channels}
        srs = {float(stack_result['sr_by_ch'][c]) for c in channels}
        if len(lengths) == 1 and len(srs) == 1:
            csv_path = os.path.join(output_dir, f'{prefix}_stack.csv')
            sr0 = float(stack_result['sr_by_ch'][channels[0]])
            n0 = len(stack_result['stacks_by_ch'][channels[0]])
            t_rel = np.arange(n0, dtype=np.float64) / sr0 - float(stack_result['pre_sec'])
            headers = ['t_rel_s']
            cols = [t_rel]
            for ch in channels:
                cname = format_scnl_filename_part(ch)
                headers.extend([f'{cname}_stack', f'{cname}_spread'])
                cols.extend([stack_result['stacks_by_ch'][ch], stack_result['spreads_by_ch'][ch]])
            data_mat = np.column_stack(cols)
            with open(csv_path, 'w', newline='', encoding='utf-8') as fp:
                writer = csv.writer(fp)
                writer.writerow(headers)
                writer.writerows(data_mat.tolist())
            written_files['stack_csv'] = csv_path
        else:
            csv_paths = []
            for ch in channels:
                cname = format_scnl_filename_part(ch)
                csv_path = os.path.join(output_dir, f'{prefix}_{cname}_stack.csv')
                sr = float(stack_result['sr_by_ch'][ch])
                stk = stack_result['stacks_by_ch'][ch]
                spr = stack_result['spreads_by_ch'][ch]
                t_rel = np.arange(len(stk), dtype=np.float64) / sr - float(stack_result['pre_sec'])
                with open(csv_path, 'w', newline='', encoding='utf-8') as fp:
                    writer = csv.writer(fp)
                    writer.writerow(['t_rel_s', 'stack', 'spread'])
                    writer.writerows(np.column_stack([t_rel, stk, spr]).tolist())
                csv_paths.append(csv_path)
            written_files['stack_csv'] = ';'.join(csv_paths)

    # 4. Aligned Individual-Event ObsPy Stream Gather
    if export_aligned_stream and channels:
        fmt = str(aligned_stream_format or 'mseed').strip().lower()
        want_mseed = fmt in ('mseed', 'both')
        want_pickle = fmt in ('pickle', 'both')

        # Always generate full provenance table for the family
        full_st, all_meta_rows = build_aligned_events_stream(
            stack_result,
            time_mode=aligned_stream_time_mode,
            apply_norm=aligned_stream_apply_norm,
        )
        meta_csv_path = os.path.join(output_dir, f'{prefix}_aligned_events_meta.csv')
        _write_meta_csv(all_meta_rows, meta_csv_path)
        written_files['aligned_meta_csv'] = meta_csv_path

        if aligned_stream_per_station:
            mseed_list = []
            pkl_list = []
            for ch in channels:
                ch_st, _ = build_aligned_events_stream(
                    stack_result,
                    time_mode=aligned_stream_time_mode,
                    apply_norm=aligned_stream_apply_norm,
                    channels_subset=[ch],
                )
                if len(ch_st) == 0:
                    continue
                cname = format_scnl_filename_part(ch)
                if want_mseed:
                    p = os.path.join(output_dir, f'{prefix}_{cname}_aligned.mseed')
                    _write_mseed_float64(ch_st, p)
                    mseed_list.append(p)
                if want_pickle:
                    p = os.path.join(output_dir, f'{prefix}_{cname}_aligned.pkl')
                    ch_st.write(p, format='PICKLE')
                    pkl_list.append(p)
            if mseed_list:
                written_files['aligned_mseed'] = ';'.join(mseed_list)
            if pkl_list:
                written_files['aligned_pickle'] = ';'.join(pkl_list)
        else:
            if len(full_st) > 0:
                if want_mseed:
                    p = os.path.join(output_dir, f'{prefix}_aligned_events.mseed')
                    _write_mseed_float64(full_st, p)
                    written_files['aligned_mseed'] = p
                if want_pickle:
                    p = os.path.join(output_dir, f'{prefix}_aligned_events.pkl')
                    full_st.write(p, format='PICKLE')
                    written_files['aligned_pickle'] = p

    # 5. Headless Diagnostic Plot
    if plot_figure and channels:
        ext = 'pdf' if str(plot_format or 'png').strip().lower() == 'pdf' else 'png'
        fig_path = os.path.join(output_dir, f'{prefix}_stack.{ext}')
        plot_family_stack_figure(stack_result, fig_path)
        written_files['stack_plot'] = fig_path

    # Aggregate QC summary across channels
    cc_vals = [
        stack_result['qc_by_ch'][c]['mean_cc_to_stack']
        for c in channels
        if np.isfinite(stack_result['qc_by_ch'][c]['mean_cc_to_stack'])
    ]
    snr_vals = [
        stack_result['qc_by_ch'][c]['snr_gain']
        for c in channels
        if np.isfinite(stack_result['qc_by_ch'][c]['snr_gain'])
    ]
    n_valid_list = [int(stack_result['n_valid_by_ch'][c]) for c in channels]
    times_utc = [UTCDateTime(m['nominal_time_utc']) for m in stack_result['events_meta']]

    return {
        'fam_key': stack_result['fam_key'],
        'fam_num': int(stack_result['fam_num']),
        'n_channels': len(channels),
        'n_events_total': len(stack_result['events_meta']),
        'n_valid_max': max(n_valid_list) if n_valid_list else 0,
        'n_valid_min': min(n_valid_list) if n_valid_list else 0,
        'mean_cc_to_stack': float(np.mean(cc_vals)) if cc_vals else float('nan'),
        'mean_snr_gain': float(np.mean(snr_vals)) if snr_vals else float('nan'),
        'start_time': min(times_utc) if times_utc else COMMON_REF_EPOCH,
        'end_time': max(times_utc) if times_utc else COMMON_REF_EPOCH + 1.0,
        'files': written_files,
    }


def publish_stack_summary_result(
    summaries,
    result_bag,
    origin_name='REDPy Family Stacker',
    origin_resource=None,
    sub_directory=('redpy', 'stacks'),
    save_dir=None,
):
    ''' Publish a ``redpy_family_stacks`` TableResult CSV into pSysmon's ResultBag. '''
    if not summaries:
        return None

    t_min = min(s['start_time'] for s in summaries)
    t_max = max(s['end_time'] for s in summaries)
    if t_max <= t_min:
        t_max = t_min + 1.0

    res = psy_result.TableResult(
        key_name='family_key',
        column_names=[
            'fam_num',
            'n_channels',
            'n_events_total',
            'n_valid_min',
            'n_valid_max',
            'mean_cc_to_stack',
            'mean_snr_gain',
            'stack_mseed',
            'aligned_mseed',
            'stack_plot',
        ],
        name='redpy_family_stacks',
        start_time=t_min,
        end_time=t_max,
        origin_name=origin_name,
        origin_resource=origin_resource,
        sub_directory=sub_directory,
    )

    for s in summaries:
        files = s.get('files') or {}
        res.add_row(
            key=s['fam_key'],
            fam_num=int(s['fam_num']),
            n_channels=int(s['n_channels']),
            n_events_total=int(s['n_events_total']),
            n_valid_min=int(s['n_valid_min']),
            n_valid_max=int(s['n_valid_max']),
            mean_cc_to_stack=float(s['mean_cc_to_stack']),
            mean_snr_gain=float(s['mean_snr_gain']),
            stack_mseed=files.get('stack_mseed', ''),
            aligned_mseed=files.get('aligned_mseed', ''),
            stack_plot=files.get('stack_plot', ''),
        )

    result_bag.add(res)
    if save_dir:
        res.base_output_dir = save_dir
        res.save()
    return res
