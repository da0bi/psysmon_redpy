# LICENSE
#
# This file is part of psysmon_redpy.
#
'''
Zero-disk in-memory Waveform adapter and runtime compatibility context for
connecting pSysmon streams to REDPy without modifying upstream REDPy code.

NOTE: All `redpy` imports are strictly lazy (inside functions) so loading this
module never triggers REDPy's `matplotlib.use('agg')` in pSysmon's GUI process.
'''

from contextlib import contextmanager
import logging
import os
import sys
import time

import numpy as np
from obspy.core.stream import Stream

from psysmon_redpy.redpy_utils import normalize_location

logger = logging.getLogger(__name__)


@contextmanager
def redpy_runtime_context(fft_workers=None):
    ''' Scoped runtime compatibility & performance wrapper for REDPy calls.

    Provides three non-invasive safeguards without modifying upstream REDPy:
      1. NumPy 2.4+ compatibility: aliases ``np.in1d = np.isin`` (identical for
         1D arrays) so ``redpy.Detector._remove_families()`` works cleanly on
         NumPy >= 2.4 where ``np.in1d`` was removed.
      2. SciPy ``irfft`` worker routing: replaces REDPy's hardcoded
         ``workers=10`` in ``redpy.correlation.get_ccc_lag()`` so tiny 1D
         vectors (``xcorr_1x1``) run with ``workers=1`` (zero thread-dispatch
         overhead) while 2D batched tables use ``fft_workers``.
      3. Headless Matplotlib figure cleanup (``plt.close('all')``) on exit.
    '''
    import redpy.correlation as redpy_corr
    from scipy.fft import irfft

    # 1. NumPy 2.4 np.in1d compatibility shim
    added_in1d = False
    if not hasattr(np, 'in1d'):
        np.in1d = np.isin
        added_in1d = True

    # 2. Scoped SciPy irfft worker router
    if fft_workers is None or int(fft_workers) <= 0:
        n_workers = min(4, os.cpu_count() or 1)
    else:
        n_workers = max(1, int(fft_workers))

    orig_get_ccc_lag = redpy_corr.get_ccc_lag

    def _optimized_get_ccc_lag(window_fft1_sta, window_fft2_sta):
        prod = np.conj(window_fft1_sta) * window_fft2_sta
        if window_fft2_sta.ndim == 1 or window_fft2_sta.shape[0] < 16:
            corr_func = irfft(prod, workers=1)
        else:
            corr_func = irfft(prod, workers=n_workers)
        if window_fft2_sta.ndim != 1:
            lags = np.argmax(corr_func, axis=1)
            return corr_func[np.arange(len(lags)), lags], lags
        return np.amax(corr_func), np.argmax(corr_func)

    redpy_corr.get_ccc_lag = _optimized_get_ccc_lag
    try:
        yield
    finally:
        redpy_corr.get_ccc_lag = orig_get_ccc_lag
        if added_in1d and hasattr(np, 'in1d'):
            try:
                delattr(np, 'in1d')
            except Exception:
                pass
        if 'matplotlib.pyplot' in sys.modules:
            try:
                sys.modules['matplotlib.pyplot'].close('all')
            except Exception:
                pass


def _resample_or_decimate_trace(trace, target_sr, assume_bandpassed=False):
    ''' Ensure ``trace`` has exact ``target_sr`` sampling rate.

    When ``assume_bandpassed=True`` (i.e. ``skip_redpy_filter=True`` after an
    upstream bandpass filter) and ``src_sr / target_sr`` is an exact integer,
    uses fast strided decimation (``no_filter=True``) instead of slow Fourier
    sinc resampling (~160x faster on 24h data with zero aliasing).
    '''
    src_sr = float(trace.stats.sampling_rate)
    target_sr = float(target_sr)
    if np.isclose(src_sr, target_sr, rtol=1e-5, atol=1e-6):
        trace.stats.sampling_rate = target_sr
        return trace

    if assume_bandpassed and src_sr > target_sr:
        ratio = src_sr / target_sr
        factor = int(round(ratio))
        if factor > 1 and abs(ratio - factor) < 1e-5:
            trace.decimate(factor, no_filter=True, strict_length=False)
            trace.stats.sampling_rate = target_sr
            return trace

    trace.resample(target_sr)
    trace.stats.sampling_rate = target_sr
    return trace


def create_psysmon_waveform_adapter(
    detector,
    stream=None,
    event_list=None,
    skip_redpy_filter=False,
):
    ''' Factory creating a ``PsysmonWaveformAdapter(redpy.waveform.Waveform)``.

    Uses lazy imports so importing ``redpy_adapter`` at package scan time never
    imports ``redpy``.
    '''
    import redpy.util
    from redpy.waveform import (
        Waveform,
        _append_empty,
        _filter_merge,
        _nscl_from_trace,
        _nscl_list_from_config,
    )

    class PsysmonWaveformAdapter(Waveform):
        ''' Zero-disk in-memory REDPy Waveform adapter fed by pSysmon streams.

        Inherits ``get_triggers()``, ``_gap_check()``, and ``_check_forced()``
        directly from ``redpy.waveform.Waveform`` while overriding ``get_data()``
        to extract windows directly from RAM.

        Holds NO references to ``project`` / DB / GUI objects and implements
        ``__deepcopy__`` with a shallow reference to ``self.stream`` so
        ``redpy.Detector.expand()`` (which calls ``deepcopy(self)``) never
        crashes or duplicates hundreds of MB of waveform data.
        '''

        def __init__(self, stream=None, event_list=None, skip_redpy_filter=False):
            if event_list is not None and len(event_list) > 0:
                self.event_list = redpy.util.to_datearray(event_list)
            else:
                self.event_list = []
            self.filekey = []
            self.preload = None
            self.times = {}
            self.stream = stream
            self.skip_redpy_filter = bool(skip_redpy_filter)

        def __deepcopy__(self, memo):
            cls = self.__class__
            dup = cls.__new__(cls)
            memo[id(self)] = dup
            dup.event_list = (
                self.event_list.copy()
                if hasattr(self.event_list, 'copy')
                else list(self.event_list)
            )
            dup.filekey = []
            dup.preload = None
            dup.times = dict(self.times)
            # Shallow reference avoids copying large 24h streams during expand()
            dup.stream = self.stream
            dup.skip_redpy_filter = self.skip_redpy_filter
            return dup

        def set_stream(self, stream, event_list=None):
            ''' Update the in-memory stream and optional forced event list. '''
            self.stream = stream
            if event_list is not None and len(event_list) > 0:
                self.event_list = redpy.util.to_datearray(event_list)
            else:
                self.event_list = []

        def update_span(self, detector, tstart, tend, event_list=None, bypass=False):
            ''' Update span metadata without touching disk or remote clients. '''
            if event_list is not None and len(event_list) > 0:
                self.event_list = redpy.util.to_datearray(event_list)
            else:
                self.event_list = []

        def _extract_in_memory(self, detector, start_time, end_time):
            ''' Slice matching NSCL traces from ``self.stream`` in memory. '''
            out = Stream()
            if self.stream is None or len(self.stream) == 0:
                return out

            expected_nscls = set(_nscl_list_from_config(detector))
            sliced = self.stream.slice(starttime=start_time, endtime=end_time)
            for tr in sliced:
                if tr.stats.npts < 2:
                    continue
                tr_copy = tr.copy()
                tr_copy.stats.location = normalize_location(tr_copy.stats.location)
                if not tr_copy.stats.network:
                    tr_copy.stats.network = 'XX'
                # Unmask MaskedArray gaps to 0.0 so numpy/scipy/obspy stay safe
                if isinstance(tr_copy.data, np.ma.MaskedArray):
                    tr_copy.data = np.ma.filled(tr_copy.data, 0.0)
                if tr_copy.data.dtype.kind in ('i', 'u'):
                    tr_copy.data = tr_copy.data.astype(np.float64)
                if _nscl_from_trace(tr_copy) in expected_nscls:
                    out.append(tr_copy)
            return out

        def _merge_and_order_without_filter(self, detector, stream):
            ''' Merge, enforce exact sampling rate, and order traces when
            filtering was already performed in pSysmon's ProcessingStack.
            '''
            target_sr = float(detector.get('samprate'))
            for tr in stream:
                tr.data = np.where(tr.data == -(2**31), 0.0, tr.data)
            if len(stream) > 0:
                stream = stream.merge(method=1, fill_value=0)
            for tr in stream:
                _resample_or_decimate_trace(tr, target_sr, assume_bandpassed=True)

            stream_nscls = np.array([_nscl_from_trace(tr) for tr in stream])
            ordered = Stream()
            for nscl in _nscl_list_from_config(detector):
                if len(stream_nscls) > 0:
                    idx = np.where(stream_nscls == nscl)[0]
                    if len(idx) > 0:
                        ordered.append(stream[int(idx[0])])
                    else:
                        ordered = _append_empty(detector, ordered, nscl)
                else:
                    ordered = _append_empty(detector, ordered, nscl)
            return ordered

        def get_data(self, detector, window_start, window_end, bypass=False):
            ''' Extract, optionally filter/merge, align offsets, and trim a
            waveform window directly from pSysmon's in-memory Stream.
            '''
            t_get = time.time()
            pad_start = window_start - detector.get('atrig')
            pad_end = window_end + detector.get('atrig')
            maxdt = float(detector.get('maxdt') or 0.0)

            stream = self._extract_in_memory(detector, pad_start, pad_end + maxdt)
            if self.skip_redpy_filter:
                stream = self._merge_and_order_without_filter(detector, stream)
            else:
                stream = _filter_merge(detector, stream)

            if maxdt:
                offsets = np.fromstring(detector.get('offset'), sep=',')
                for i, trace in enumerate(stream):
                    trace.stats.starttime = trace.stats.starttime - offsets[i]

            stream = stream.trim(
                starttime=pad_start,
                endtime=pad_end,
                pad=True,
                fill_value=0,
            )
            return stream, time.time() - t_get

    return PsysmonWaveformAdapter(
        stream=stream,
        event_list=event_list,
        skip_redpy_filter=skip_redpy_filter,
    )
