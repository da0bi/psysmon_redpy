# LICENSE
#
# This file is part of psysmon_redpy.
#
'''
Full-Bandwidth / 3-Component EventLooper Family Waveform Stacker & Aligned
ObsPy Stream Exporter for pSysmon.

Runs as a LooperCollectionChildNode under pSysmon's EventLooper (optionally
downstream of ProcessingStackLooperChild), automatically grouping events by
their REDPy SQL EventCatalog ``fam_NNNNN`` tags (or into ``all_events`` for
non-REDPy catalogs).

Supports:
  - Raw / broadband, custom-filtered, or full 3-component (E, N, Z) stacking
  - Synchronous 3C alignment (``per_station_3c``: estimates sub-sample lag on
    Z and shifts E, N, Z identically to preserve S-P timing and polarization)
  - Optional bandpass-only-for-alignment (``align_fmin`` / ``align_fmax``) so
    lags can be computed on a filtered copy while exported waveforms stay raw
  - Independent export of stacked waveforms (.mseed FLOAT64, .npz, .csv,
    headless plot) and/or aligned individual-event ObsPy Stream gathers
    (.mseed / .pkl + provenance _meta.csv)
  - Automatic stack QC metrics (``mean_cc_to_stack``, ``snr_gain``) and
    pSysmon ResultBag TableResult publishing

NOTE: Zero top-level `redpy` imports and zero `matplotlib.pyplot` calls.
'''

import os

import numpy as np
from obspy import Stream, UTCDateTime

import psysmon
import psysmon.core.packageNodes as package_nodes
from psysmon.core.preferences_manager import (
    CheckBoxPrefItem,
    DirBrowsePrefItem,
    FloatSpinPrefItem,
    IntegerSpinPrefItem,
    SingleChoicePrefItem,
    TextEditPrefItem,
)

from psysmon_redpy.redpy_output import parse_family_list
from psysmon_redpy.redpy_stack import (
    compute_family_stack,
    export_family_stack_products,
    extract_family_key_from_event,
    match_station_channel,
    publish_stack_summary_result,
)
from psysmon_redpy.redpy_utils import normalize_location, show_node_preferences

# Warning threshold for buffered in-memory event snippets (500 MB)
_RAM_WARN_BYTES = 500 * 1024 * 1024


class RedpyFamilyStackNode(package_nodes.LooperCollectionChildNode):
    ''' EventLooper Child Node for computing mean/median/PWS family event
    waveforms and exporting aligned individual-event ObsPy Streams directly
    from pSysmon WaveClients (including raw broadband and 3-component data).
    '''
    name = 'REDPy Family Stacker'
    mode = 'looper child'
    category = 'Repeating Earthquakes'
    tags = ['redpy', 'stack', 'mean waveform', 'obspy stream', '3c', 'event looper']

    def __init__(self, **kwargs):
        package_nodes.LooperCollectionChildNode.__init__(self, **kwargs)
        self._reset_runtime_state()
        self.create_preferences()

    def _reset_runtime_state(self):
        self._family_buffers = {}
        self._total_buffered_bytes = 0
        self._ram_warned = False
        self._wrong_looper_aborted = False
        self._last_output_dir = None

    def __getstate__(self):
        state = package_nodes.LooperCollectionChildNode.__getstate__(self)
        for attr in ('_family_buffers', 'project'):
            state.pop(attr, None)
        return state

    def __setstate__(self, d):
        package_nodes.LooperCollectionChildNode.__setstate__(self, d)
        if not hasattr(self, 'project'):
            self.project = None
        self._reset_runtime_state()

    # ------------------------------------------------------------------
    # Dynamic Pre / Post Stream Buffer Sizing for EventLooper
    # ------------------------------------------------------------------

    @property
    def pre_stream_length(self):
        ''' Pre-event buffer requested from EventLooper [s]. '''
        pre = float(self.pref_manager.get_value('pre_event_sec') or 5.0)
        max_s = float(self.pref_manager.get_value('max_shift_sec') or 0.5)
        edge = float(self.pref_manager.get_value('edge_buffer_sec') or 5.0)
        return float(max(0.0, pre) + max(0.0, max_s) + max(0.0, edge))

    @property
    def post_stream_length(self):
        ''' Post-event buffer requested from EventLooper [s]. '''
        post = float(self.pref_manager.get_value('post_event_sec') or 15.0)
        max_s = float(self.pref_manager.get_value('max_shift_sec') or 0.5)
        edge = float(self.pref_manager.get_value('edge_buffer_sec') or 5.0)
        return float(max(0.0, post) + max(0.0, max_s) + max(0.0, edge))

    # ------------------------------------------------------------------
    # Preferences (4 Streamlined Tabs, Pure JSON-Serializable PrefItems)
    # ------------------------------------------------------------------

    def create_preferences(self):
        # === TAB 1: Selection & Window ===
        sel_page = self.pref_manager.add_page('Selection & Window')

        filt_group = sel_page.add_group('Family, Station & Channel Selection')
        filt_group.add_item(TextEditPrefItem(
            name='family_filter',
            label='families (all or e.g. 0,2,5-8)',
            value='all',
            tool_tip=(
                'Filter REDPy fam_NNNNN events by family index, range, or "all".\n'
                'Ungrouped (non-REDPy) catalogs are stacked together as "all_events".'
            ),
        ))
        filt_group.add_item(TextEditPrefItem(
            name='station_filter',
            label='stations (blank=all, e.g. AP231,AP232)',
            value='',
            tool_tip='Optional comma/space-separated station codes or globs (e.g. AP23*).',
        ))
        filt_group.add_item(TextEditPrefItem(
            name='channel_filter',
            label='channels (blank=all, e.g. HHZ,HHN,HHE)',
            value='',
            tool_tip='Optional comma/space-separated channel codes or globs (e.g. *Z or DP*).',
        ))

        win_group = sel_page.add_group('Event Snippet Window & Guards')
        win_group.add_item(FloatSpinPrefItem(
            name='pre_event_sec',
            label='pre-event time [s]',
            value=5.0,
            limit=(0.0, 600.0),
            increment=1.0,
            digits=2,
            tool_tip='Seconds kept before event start_time (t = 0).',
        ))
        win_group.add_item(FloatSpinPrefItem(
            name='post_event_sec',
            label='post-event time [s]',
            value=15.0,
            limit=(0.5, 3600.0),
            increment=1.0,
            digits=2,
            tool_tip='Seconds kept after event start_time (t = 0).',
        ))
        win_group.add_item(FloatSpinPrefItem(
            name='edge_buffer_sec',
            label='upstream filter edge buffer [s]',
            value=5.0,
            limit=(0.0, 120.0),
            increment=1.0,
            digits=1,
            tool_tip='Extra margin requested from EventLooper to shield ProcessingStack filtering.',
        ))
        win_group.add_item(IntegerSpinPrefItem(
            name='max_events_per_family',
            label='max events per family (0=unlimited)',
            value=0,
            limit=(0, 100000),
            tool_tip='Optional RAM cap limiting buffered events per family (0 = keep all).',
        ))

        # === TAB 2: Alignment ===
        align_page = self.pref_manager.add_page('Alignment')

        al_group = align_page.add_group('Cross-Correlation Fine Alignment')
        al_group.add_item(SingleChoicePrefItem(
            name='align_mode',
            label='alignment mode',
            value='per_station_3c',
            limit=('per_station_3c', 'none', 'network_sync', 'per_channel'),
            tool_tip=(
                'per_station_3c: Estimate lag on align_component (Z) and shift E/N/Z synchronously.\n'
                'network_sync: Single robust event lag applied across all stations.\n'
                'per_channel: Independent sub-sample lag per channel.\n'
                'none: Trust SQL catalog event start_time without shifting.'
            ),
        ))
        al_group.add_item(TextEditPrefItem(
            name='align_component',
            label='reference component suffix (3C)',
            value='Z',
            tool_tip='Component suffix used to estimate lag in per_station_3c/network_sync (e.g. Z).',
        ))
        al_group.add_item(FloatSpinPrefItem(
            name='align_win_pre_sec',
            label='alignment window pre [s]',
            value=1.0,
            limit=(0.0, 600.0),
            increment=0.5,
            digits=2,
            tool_tip='Seconds before t = 0 included in cross-correlation lag estimation.',
        ))
        al_group.add_item(FloatSpinPrefItem(
            name='align_win_post_sec',
            label='alignment window post [s]',
            value=5.0,
            limit=(0.2, 600.0),
            increment=0.5,
            digits=2,
            tool_tip='Seconds after t = 0 included in cross-correlation lag estimation.',
        ))
        al_group.add_item(FloatSpinPrefItem(
            name='max_shift_sec',
            label='max allowed shift [s]',
            value=0.50,
            limit=(0.01, 30.0),
            increment=0.05,
            digits=2,
            tool_tip='Maximum ±lag search window in seconds for sub-sample alignment.',
        ))
        al_group.add_item(FloatSpinPrefItem(
            name='align_fmin',
            label='lag bandpass fmin [Hz] (0=off)',
            value=0.0,
            limit=(0.0, 500.0),
            increment=0.5,
            digits=2,
            tool_tip=(
                'Optional temporary bandpass lower corner used ONLY during lag estimation.\n'
                'Exported stacks and aligned streams remain untouched (ideal for raw 3C data).'
            ),
        ))
        al_group.add_item(FloatSpinPrefItem(
            name='align_fmax',
            label='lag bandpass fmax [Hz] (0=off)',
            value=0.0,
            limit=(0.0, 1000.0),
            increment=0.5,
            digits=2,
            tool_tip='Optional temporary bandpass upper corner used ONLY during lag estimation.',
        ))
        al_group.add_item(FloatSpinPrefItem(
            name='min_cc_for_stack',
            label='min CC to include in stack (0=all)',
            value=0.0,
            limit=(0.0, 1.0),
            increment=0.05,
            digits=2,
            tool_tip='Optional correlation cutoff excluding outlier traces from the stack.',
        ))
        al_group.add_item(CheckBoxPrefItem(
            name='use_core_as_reference',
            label='use REDPy core event as alignment reference',
            value=True,
            tool_tip='Uses the event tagged "core" as alignment reference (falls back to highest-SNR).',
        ))
        al_group.add_item(CheckBoxPrefItem(
            name='two_pass_alignment',
            label='two-pass alignment (re-align to interim stack)',
            value=False,
            tool_tip='Refines lags in a second pass against the higher-SNR interim family stack.',
        ))

        # === TAB 3: Stacking ===
        stk_page = self.pref_manager.add_page('Stacking')

        op_group = stk_page.add_group('Stacking Method & Normalization')
        op_group.add_item(SingleChoicePrefItem(
            name='stack_operator',
            label='stack operator',
            value='mean',
            limit=('mean', 'median', 'pws'),
            tool_tip='mean (+std), median (+MAD), or pws (Phase-Weighted Stack, Schimmel & Paulssen 1997).',
        ))
        op_group.add_item(FloatSpinPrefItem(
            name='pws_power',
            label='PWS coherence power (nu)',
            value=2.0,
            limit=(0.5, 6.0),
            increment=0.5,
            digits=1,
            tool_tip='Phase coherence exponent when stack_operator=pws.',
        ))
        op_group.add_item(SingleChoicePrefItem(
            name='normalize_mode',
            label='pre-stack event normalization',
            value='window_amp',
            limit=('window_amp', 'none', 'rms', 'peak'),
            tool_tip=(
                'window_amp: Equal-weight per event by peak amplitude in alignment window (recommended).\n'
                'none: True physical/count amplitude mean.\n'
                'rms / peak: Normalize each event by RMS or full-snippet peak.'
            ),
        ))
        op_group.add_item(CheckBoxPrefItem(
            name='normalize_stack_output',
            label='rescale final stacked trace to unit peak (1.0)',
            value=False,
            tool_tip='Optional post-stack rescaling so the exported stack peaks at 1.0.',
        ))

        out_group = stk_page.add_group('Stacked Waveform Exports & Plots')
        out_group.add_item(CheckBoxPrefItem(
            name='write_stack_mseed',
            label='export stacked MiniSEED (.mseed, FLOAT64)',
            value=True,
        ))
        out_group.add_item(CheckBoxPrefItem(
            name='write_stack_npz',
            label='export stacked NumPy archive (.npz with spread & QC)',
            value=True,
        ))
        out_group.add_item(CheckBoxPrefItem(
            name='write_stack_csv',
            label='export stacked CSV table (.csv)',
            value=False,
        ))
        out_group.add_item(CheckBoxPrefItem(
            name='plot_stacks',
            label='render headless stack diagnostic plot',
            value=True,
        ))
        out_group.add_item(SingleChoicePrefItem(
            name='plot_format',
            label='plot image format',
            value='png',
            limit=('png', 'pdf'),
        ))
        out_group.add_item(DirBrowsePrefItem(
            name='output_dir',
            label='custom output directory (blank=looper/redpy_stacks)',
            value='',
            tool_tip='Leave blank to save inside <event_looper_dir>/redpy_stacks/.',
        ))

        # === TAB 4: Aligned Event Stream ===
        alst_page = self.pref_manager.add_page('Aligned Event Stream')

        st_group = alst_page.add_group('Aligned Individual-Event ObsPy Stream')
        st_group.add_item(CheckBoxPrefItem(
            name='export_aligned_stream',
            label='export aligned individual-event ObsPy Stream',
            value=False,
            tool_tip='Writes an ObsPy Stream containing all M x N_ch aligned event traces + _meta.csv.',
        ))
        st_group.add_item(SingleChoicePrefItem(
            name='aligned_stream_format',
            label='aligned stream format',
            value='mseed',
            limit=('mseed', 'pickle', 'both'),
            tool_tip=(
                'mseed: Lossless FLOAT64 MiniSEED + _meta.csv (archival, obspy.read-ready).\n'
                'pickle: ObsPy PICKLE preserving tr.stats.redpy metadata directly on each trace.\n'
                'both: Write both .mseed and .pkl.'
            ),
        ))
        st_group.add_item(SingleChoicePrefItem(
            name='aligned_stream_time_mode',
            label='trace timestamp mode',
            value='true_utc',
            limit=('true_utc', 'common_reference'),
            tool_tip=(
                'true_utc: Real aligned earthquake UTC starttimes on identical sample grids.\n'
                'common_reference: All traces shifted to 2000-01-01T00:00:00 - pre_sec.'
            ),
        ))
        st_group.add_item(CheckBoxPrefItem(
            name='aligned_stream_apply_norm',
            label='apply pre-stack normalization to aligned stream',
            value=False,
            tool_tip='Unchecked (default) preserves true relative event amplitudes in the aligned stream.',
        ))
        st_group.add_item(CheckBoxPrefItem(
            name='aligned_stream_per_station',
            label='split aligned stream into one file per channel',
            value=False,
        ))
        st_group.add_item(CheckBoxPrefItem(
            name='export_result_bag',
            label='publish redpy_family_stacks TableResult CSV',
            value=True,
        ))

    def edit(self):
        show_node_preferences(self.pref_manager, title='REDPy Family Stacker Preferences')

    # ------------------------------------------------------------------
    # EventLooper Lifecycle
    # ------------------------------------------------------------------

    def initialize(self, **kwargs):
        package_nodes.LooperCollectionChildNode.initialize(self, **kwargs)
        self._reset_runtime_state()

    def _family_allowed(self, fam_num):
        spec = str(self.pref_manager.get_value('family_filter') or 'all').strip()
        if not spec or spec.lower() == 'all':
            return True
        if fam_num < 0:
            # Non-REDPy ungrouped catalog always accepted unless explicit numeric filter excludes
            return True
        allowed = parse_family_list(spec, max(fam_num + 1, 100000))
        return fam_num in allowed

    def execute(
        self,
        stream,
        process_limits=None,
        origin_resource=None,
        channels=None,
        event=None,
        output_dir=None,
        **kwargs,
    ):
        if self._wrong_looper_aborted:
            return

        if event is None:
            self.logger.error(
                "RedpyFamilyStackNode: Received event=None. This node must run inside "
                "EventLooper (not TimeWindowLooper)."
            )
            self._wrong_looper_aborted = True
            return

        if output_dir:
            self._last_output_dir = output_dir

        if stream is None or len(stream) == 0:
            return

        fam_key, fam_num, is_core = extract_family_key_from_event(event)
        if not self._family_allowed(fam_num):
            return

        max_events = int(self.pref_manager.get_value('max_events_per_family') or 0)
        fam_entry = self._family_buffers.get(fam_key)
        if fam_entry is not None and max_events > 0 and len(fam_entry['events_meta']) >= max_events:
            return

        sta_filter = str(self.pref_manager.get_value('station_filter') or '').strip()
        cha_filter = str(self.pref_manager.get_value('channel_filter') or '').strip()
        pre_sec = float(self.pref_manager.get_value('pre_event_sec') or 5.0)
        post_sec = float(self.pref_manager.get_value('post_event_sec') or 15.0)
        align_mode = str(self.pref_manager.get_value('align_mode') or 'per_station_3c').strip().lower()
        max_shift = float(self.pref_manager.get_value('max_shift_sec') or 0.5) if align_mode != 'none' else 0.0

        ev_t0 = UTCDateTime(event.start_time)
        t_req_start = ev_t0 - pre_sec - max_shift
        t_req_end = ev_t0 + post_sec + max_shift

        # Prepare clean unmasked & merged copy for matching channels
        work = Stream()
        for tr in stream:
            sta = str(tr.stats.station)
            cha = str(tr.stats.channel)
            if not match_station_channel(sta, cha, station_filter=sta_filter, channel_filter=cha_filter):
                continue
            tc = tr.copy()
            tc.stats.location = normalize_location(tc.stats.location)
            if not tc.stats.network:
                tc.stats.network = 'XX'
            if isinstance(tc.data, np.ma.MaskedArray):
                tc.data = np.ma.filled(tc.data, 0.0)
            tc.data = np.nan_to_num(
                np.asarray(tc.data, dtype=np.float64),
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            )
            work.append(tc)

        if len(work) == 0:
            return

        work.merge(method=1, fill_value=0.0)

        if fam_entry is None:
            fam_entry = {
                'fam_key': fam_key,
                'fam_num': fam_num,
                'buffered_by_ch': {},
                'sr_by_ch': {},
                'buf_len_by_ch': {},
                'events_meta': [],
                'core_idx': None,
                'pre_sec': pre_sec,
                'post_sec': post_sec,
                'pad_shift_sec': max_shift,
            }
            self._family_buffers[fam_key] = fam_entry

        ev_idx = len(fam_entry['events_meta'])
        if is_core and fam_entry['core_idx'] is None:
            fam_entry['core_idx'] = ev_idx

        fam_entry['events_meta'].append({
            'event_index': ev_idx,
            'event_id': int(getattr(event, 'db_id', None) or ev_idx),
            'rtable_id': -1,
            'is_core': bool(is_core),
            'nominal_time_utc': ev_t0,
            'fi': float('nan'),
            'description': str(getattr(event, 'description', '') or ''),
        })

        # Slice each trace present in this event to exact channel buffer length
        present_chs = set()
        for tr in work:
            ch_key = (
                str(tr.stats.network),
                str(tr.stats.station),
                normalize_location(tr.stats.location),
                str(tr.stats.channel),
            )
            present_chs.add(ch_key)

            if ch_key not in fam_entry['sr_by_ch']:
                ch_sr = float(tr.stats.sampling_rate)
                ch_pre = int(round(pre_sec * ch_sr))
                ch_post = int(round(post_sec * ch_sr))
                ch_pad = int(round(max_shift * ch_sr))
                ch_buf_len = max(2, ch_pre + ch_post + 2 * ch_pad)
                fam_entry['sr_by_ch'][ch_key] = ch_sr
                fam_entry['buf_len_by_ch'][ch_key] = ch_buf_len
                # Back-fill zeros for earlier events where this channel was absent
                fam_entry['buffered_by_ch'][ch_key] = [
                    np.zeros(ch_buf_len, dtype=np.float64) for _ in range(ev_idx)
                ]
            else:
                ch_sr = fam_entry['sr_by_ch'][ch_key]
                ch_buf_len = fam_entry['buf_len_by_ch'][ch_key]
                if not np.isclose(float(tr.stats.sampling_rate), ch_sr, rtol=1e-4):
                    self.logger.warning(
                        "RedpyFamilyStackNode: Resampling %s from %.2f Hz to %.2f Hz for event %d.",
                        ch_key, float(tr.stats.sampling_rate), ch_sr, ev_idx,
                    )
                    tr.resample(ch_sr)

            sliced = tr.copy()
            sliced.trim(
                t_req_start,
                t_req_end + 2.0 / ch_sr,
                pad=True,
                fill_value=0.0,
                nearest_sample=True,
            )
            arr = np.asarray(sliced.data, dtype=np.float64)
            if len(arr) >= ch_buf_len:
                arr = arr[:ch_buf_len].copy()
            else:
                arr = np.pad(arr, (0, ch_buf_len - len(arr)), mode='constant')

            fam_entry['buffered_by_ch'][ch_key].append(arr)
            self._total_buffered_bytes += arr.nbytes

        # Pad absent previously-seen channels with zeros so row index stays synchronized
        for ch_key, buf_list in fam_entry['buffered_by_ch'].items():
            if ch_key not in present_chs:
                z = np.zeros(fam_entry['buf_len_by_ch'][ch_key], dtype=np.float64)
                buf_list.append(z)
                self._total_buffered_bytes += z.nbytes

        if (not self._ram_warned) and self._total_buffered_bytes > _RAM_WARN_BYTES:
            self.logger.warning(
                "RedpyFamilyStackNode: Buffered event snippets exceed %.1f MB in RAM. "
                "Consider setting station_filter, channel_filter, or max_events_per_family.",
                self._total_buffered_bytes / (1024.0 * 1024.0),
            )
            self._ram_warned = True

    def cleanup(self, origin_resource=None):
        ''' Align, stack, export, and publish ResultBag summaries for all buffered families. '''
        if self._wrong_looper_aborted or not self._family_buffers:
            self._reset_runtime_state()
            return

        custom_out = str(self.pref_manager.get_value('output_dir') or '').strip()
        if custom_out:
            out_dir = os.path.abspath(custom_out)
        elif self._last_output_dir:
            out_dir = os.path.join(os.path.abspath(self._last_output_dir), 'redpy_stacks')
        else:
            proj_dir = getattr(self.project, 'dataDir', None) or os.path.abspath('./psysmon_data')
            out_dir = os.path.join(os.path.abspath(proj_dir), 'redpy_stacks')

        align_mode = str(self.pref_manager.get_value('align_mode') or 'per_station_3c').strip()
        align_comp = str(self.pref_manager.get_value('align_component') or 'Z').strip()
        align_win_pre = float(self.pref_manager.get_value('align_win_pre_sec') or 1.0)
        align_win_post = float(self.pref_manager.get_value('align_win_post_sec') or 5.0)
        max_shift = float(self.pref_manager.get_value('max_shift_sec') or 0.5)
        align_fmin = float(self.pref_manager.get_value('align_fmin') or 0.0)
        align_fmax = float(self.pref_manager.get_value('align_fmax') or 0.0)
        min_cc = float(self.pref_manager.get_value('min_cc_for_stack') or 0.0)
        use_core = bool(self.pref_manager.get_value('use_core_as_reference'))
        two_pass = bool(self.pref_manager.get_value('two_pass_alignment'))

        stack_op = str(self.pref_manager.get_value('stack_operator') or 'mean').strip()
        pws_power = float(self.pref_manager.get_value('pws_power') or 2.0)
        norm_mode = str(self.pref_manager.get_value('normalize_mode') or 'window_amp').strip()
        norm_out = bool(self.pref_manager.get_value('normalize_stack_output'))

        write_mseed = bool(self.pref_manager.get_value('write_stack_mseed'))
        write_npz = bool(self.pref_manager.get_value('write_stack_npz'))
        write_csv = bool(self.pref_manager.get_value('write_stack_csv'))
        plot_fig = bool(self.pref_manager.get_value('plot_stacks'))
        plot_fmt = str(self.pref_manager.get_value('plot_format') or 'png').strip()

        exp_aligned = bool(self.pref_manager.get_value('export_aligned_stream'))
        al_fmt = str(self.pref_manager.get_value('aligned_stream_format') or 'mseed').strip()
        al_tmode = str(self.pref_manager.get_value('aligned_stream_time_mode') or 'true_utc').strip()
        al_norm = bool(self.pref_manager.get_value('aligned_stream_apply_norm'))
        al_per_sta = bool(self.pref_manager.get_value('aligned_stream_per_station'))

        summaries = []
        try:
            for fam_key in sorted(self._family_buffers.keys()):
                entry = self._family_buffers[fam_key]
                if not entry['buffered_by_ch'] or not entry['events_meta']:
                    continue

                # Sort channels deterministically by (net, sta, loc, cha)
                sorted_chs = sorted(entry['buffered_by_ch'].keys())
                bundle = {
                    'fam_key': entry['fam_key'],
                    'fam_num': entry['fam_num'],
                    'buffered_by_ch': {c: entry['buffered_by_ch'][c] for c in sorted_chs},
                    'sr_by_ch': {c: entry['sr_by_ch'][c] for c in sorted_chs},
                    'win_amps_by_ch': {},
                    'events_meta': entry['events_meta'],
                    'core_idx': entry['core_idx'] if use_core else None,
                    'pre_sec': entry['pre_sec'],
                    'post_sec': entry['post_sec'],
                    'pad_shift_sec': entry['pad_shift_sec'],
                    'core_win_sec': align_win_post,
                }

                stack_res = compute_family_stack(
                    bundle,
                    align_mode=align_mode,
                    max_shift_sec=max_shift,
                    align_component=align_comp,
                    align_win_pre_sec=align_win_pre,
                    align_win_post_sec=align_win_post,
                    align_fmin=align_fmin,
                    align_fmax=align_fmax,
                    two_pass=two_pass,
                    min_cc_for_stack=min_cc,
                    stack_operator=stack_op,
                    pws_power=pws_power,
                    normalize_mode=norm_mode,
                    normalize_stack_output=norm_out,
                )

                summary = export_family_stack_products(
                    stack_res,
                    output_dir=out_dir,
                    write_stack_mseed=write_mseed,
                    write_stack_npz=write_npz,
                    write_stack_csv=write_csv,
                    plot_figure=plot_fig,
                    plot_format=plot_fmt,
                    export_aligned_stream=exp_aligned,
                    aligned_stream_format=al_fmt,
                    aligned_stream_time_mode=al_tmode,
                    aligned_stream_apply_norm=al_norm,
                    aligned_stream_per_station=al_per_sta,
                )
                summaries.append(summary)
                self.logger.info(
                    "[REDPy Stack] %s | M=%d events, %d channels | CC=%.2f | SNR_gain=%.2f -> %s",
                    fam_key,
                    summary['n_events_total'],
                    summary['n_channels'],
                    summary['mean_cc_to_stack'],
                    summary['mean_snr_gain'],
                    out_dir,
                )

            if summaries and bool(self.pref_manager.get_value('export_result_bag')):
                # EventLooper automatically saves child result_bag items after cleanup()
                publish_stack_summary_result(
                    summaries,
                    result_bag=self.result_bag,
                    origin_name=self.name,
                    origin_resource=origin_resource or self.rid,
                    sub_directory=('redpy', 'stacks'),
                    save_dir=None,
                )
        finally:
            self._reset_runtime_state()
