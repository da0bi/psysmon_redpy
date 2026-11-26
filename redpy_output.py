# LICENSE
#
# This file is part of psysmon_redpy.
#
'''
REDPy Outputs, Reports, PDFs, and Junk Inspection Collection Node for pSysmon.

NOTE: Zero top-level `redpy` imports (strictly lazy inside execute()).
'''

import os

import psysmon
import psysmon.core.packageNodes as package_nodes
import psysmon.core.result as psy_result
from psysmon.core.preferences_manager import (
    CheckBoxPrefItem,
    DirBrowsePrefItem,
    FileBrowsePrefItem,
    FloatSpinPrefItem,
    IntegerSpinPrefItem,
    SingleChoicePrefItem,
    TextEditPrefItem,
)

from psysmon_redpy.redpy_adapter import redpy_runtime_context
from psysmon_redpy.redpy_stack import (
    compute_family_stack,
    export_family_stack_products,
    extract_family_waveforms_from_detector,
    publish_stack_summary_result,
)
from psysmon_redpy.redpy_utils import (
    export_to_psysmon_event_catalog,
    publish_redpy_results,
    resolve_redpy_dir,
    show_node_preferences,
)


def parse_family_list(spec, n_families):
    ''' Parse a user family specification string into sorted valid family ints.

    Accepts ``'all'``, comma/space-separated integers, and inclusive ranges
    such as ``'0, 2, 5-8'``.
    '''
    if not spec or not str(spec).strip():
        return []
    text = str(spec).strip().lower()
    if text == 'all':
        return list(range(n_families))

    fnums = set()
    for token in text.replace(',', ' ').split():
        if '-' in token and not token.startswith('-'):
            parts = token.split('-', 1)
            try:
                s, e = int(parts[0]), int(parts[1])
                for i in range(min(s, e), max(s, e) + 1):
                    if 0 <= i < n_families:
                        fnums.add(i)
            except ValueError:
                continue
        else:
            try:
                val = int(token)
                if val < 0:
                    val = n_families + val
                if 0 <= val < n_families:
                    fnums.add(val)
            except ValueError:
                continue
    return sorted(fnums)


class RedpyOutputNode(package_nodes.CollectionNode):
    ''' Standalone CollectionNode for generating REDPy plots, interactive
    detailed family reports, publication PDFs, junk QC plots, meta overview
    pages, ResultBag CSVs, and SQL EventCatalog exports on an existing run.
    '''
    name = 'REDPy Outputs & Reports'
    mode = 'editable'
    category = 'Repeating Earthquakes'
    tags = ['redpy', 'plots', 'reports', 'pdf', 'bokeh', 'junk']

    def __init__(self, **kwargs):
        package_nodes.CollectionNode.__init__(self, **kwargs)
        self.logger = psysmon.get_logger(self)
        self.result_bag = psy_result.ResultBag()
        self.create_preferences()

    def __setstate__(self, d):
        package_nodes.CollectionNode.__setstate__(self, d)
        if not hasattr(self, 'logger'):
            self.logger = psysmon.get_logger(self)
        if not hasattr(self, 'result_bag'):
            self.result_bag = psy_result.ResultBag()

    def create_preferences(self):
        # === TAB 1: Data Source ===
        src_page = self.pref_manager.add_page('Data Source')
        src_group = src_page.add_group('REDPy Run Directory')
        src_group.add_item(DirBrowsePrefItem(
            name='redpy_dir',
            label='REDPy run / looper directory',
            value='',
            tool_tip=(
                'Select the TimeWindowLooper/EventLooper output folder, the redpy/ subfolder,\n'
                'or a folder containing redpy_settings.cfg.'
            ),
        ))
        src_group.add_item(CheckBoxPrefItem(
            name='verbose',
            label='verbose REDPy console logging',
            value=False,
        ))

        # === TAB 2: Standard Outputs ===
        std_page = self.pref_manager.add_page('Standard Outputs')
        fp_group = std_page.add_group('Force / Update Standard Outputs')
        fp_group.add_item(CheckBoxPrefItem(
            name='run_force_plot',
            label='regenerate standard outputs (force plot)',
            value=True,
            tool_tip='Runs detector.output("force", ...) for catalogs, timelines, PNGs, and family HTML.',
        ))
        fp_group.add_item(CheckBoxPrefItem(
            name='plotall',
            label='plot all families (reset printme)',
            value=False,
            tool_tip='Re-render all families regardless of whether they changed.',
        ))
        fp_group.add_item(CheckBoxPrefItem(
            name='resetlp',
            label='reset lastprint column',
            value=False,
            tool_tip='Reset lastprint column (useful to fix missing family image files).',
        ))
        fp_group.add_item(IntegerSpinPrefItem(
            name='startfam',
            label='start family index (0 = first)',
            value=0,
            limit=(-100000, 100000),
        ))
        fp_group.add_item(IntegerSpinPrefItem(
            name='endfam',
            label='end family index (0 = last)',
            value=0,
            limit=(-100000, 100000),
        ))
        fp_group.add_item(CheckBoxPrefItem(name='catalogs', label='write text catalogs', value=True))
        fp_group.add_item(CheckBoxPrefItem(name='timelines', label='generate Bokeh timelines', value=True))
        fp_group.add_item(CheckBoxPrefItem(name='images', label='render family PNGs', value=True))
        fp_group.add_item(CheckBoxPrefItem(name='html', label='write family HTML pages', value=True))

        ov_group = std_page.add_group('Optional Timeline Overrides')
        ov_group.add_item(CheckBoxPrefItem(
            name='override_timeline_settings',
            label='apply timeline overrides below',
            value=False,
            tool_tip='When checked, overrides the timeline aesthetics from redpy_settings.cfg for this run.',
        ))
        ov_group.add_item(TextEditPrefItem(
            name='plotformat',
            label='plotformat',
            value='eqrate,fi,occurrence+occurrencefi,longevity',
        ))
        ov_group.add_item(SingleChoicePrefItem(
            name='bokehendtime',
            label='bokehendtime',
            value='trigger',
            limit=('trigger', 'now'),
        ))
        ov_group.add_item(SingleChoicePrefItem(
            name='timeline_vs',
            label='timeline_vs',
            value='orphans',
            limit=('orphans', 'triggers'),
        ))
        ov_group.add_item(IntegerSpinPrefItem(name='minplot', label='minplot', value=5, limit=(2, 10000)))
        ov_group.add_item(FloatSpinPrefItem(name='recplot', label='recplot [days]', value=14.0, limit=(0.5, 3650.0), digits=1))
        ov_group.add_item(FloatSpinPrefItem(name='dybin', label='dybin [days]', value=1.0, limit=(0.01, 365.0), digits=2))
        ov_group.add_item(FloatSpinPrefItem(name='hrbin', label='hrbin [hours]', value=1.0, limit=(0.05, 168.0), digits=2))
        ov_group.add_item(FloatSpinPrefItem(name='occurbin', label='occurbin [hours]', value=1.0, limit=(0.05, 720.0), digits=2))
        ov_group.add_item(SingleChoicePrefItem(name='amplims', label='amplims', value='global', limit=('global', 'family')))
        ov_group.add_item(FileBrowsePrefItem(
            name='anotfile',
            label='annotation CSV file',
            value='',
            filemask='CSV files (*.csv)|*.csv|All files (*.*)|*.*',
            tool_tip='Optional REDPy annotation.csv file for vertical timeline markers.',
        ))

        # === TAB 3: Detailed Reports ===
        rep_page = self.pref_manager.add_page('Detailed Reports')
        rep_group = rep_page.add_group('Family Report Generator')
        rep_group.add_item(CheckBoxPrefItem(
            name='create_reports',
            label='create detailed family HTML reports',
            value=False,
            tool_tip='Generates interactive all-waveform & correlation-matrix report pages in reports/.',
        ))
        rep_group.add_item(TextEditPrefItem(
            name='report_families',
            label='family numbers (e.g. 0,1,3-5 or all)',
            value='',
            tool_tip='Comma-separated family IDs, ranges (0-5), or "all".',
        ))
        rep_group.add_item(CheckBoxPrefItem(
            name='report_ordered',
            label='order waveforms & matrix by OPTICS',
            value=False,
        ))
        rep_group.add_item(CheckBoxPrefItem(
            name='skip_recalculate_ccc',
            label='skip full correlation matrix recalculation',
            value=False,
            tool_tip='Recommended for very large families (1000+ members).',
        ))
        rep_group.add_item(CheckBoxPrefItem(
            name='matrixtofile',
            label='save correlation matrix (.npy)',
            value=False,
        ))

        # === TAB 4: PDF & Junk ===
        pdf_page = self.pref_manager.add_page('PDF & Junk')

        po_group = pdf_page.add_group('PDF Overview Timeline')
        po_group.add_item(CheckBoxPrefItem(
            name='create_pdf_overview',
            label='create PDF overview timeline',
            value=False,
        ))
        po_group.add_item(TextEditPrefItem(name='pdf_starttime', label='start time (ISO, blank=auto)', value=''))
        po_group.add_item(TextEditPrefItem(name='pdf_endtime', label='end time (ISO, blank=auto)', value=''))
        po_group.add_item(FloatSpinPrefItem(name='pdf_binsize', label='binsize (0=dybin)', value=0.0, limit=(0.0, 365.0), digits=2))
        po_group.add_item(CheckBoxPrefItem(name='pdf_usehrs', label='binsize in hours', value=False))
        po_group.add_item(IntegerSpinPrefItem(name='pdf_minmembers', label='minmembers (0=minplot)', value=0, limit=(0, 10000)))
        po_group.add_item(IntegerSpinPrefItem(name='pdf_occurheight', label='occurrence height ratio', value=3, limit=(1, 20)))
        po_group.add_item(TextEditPrefItem(name='pdf_plotformat', label='PDF plotformat', value='eqrate,fi,occurrence,longevity'))

        pf_group = pdf_page.add_group('PDF Family Plots & Junk Inspection')
        pf_group.add_item(CheckBoxPrefItem(name='create_pdf_family', label='create PDF family plots', value=False))
        pf_group.add_item(TextEditPrefItem(
            name='pdf_family_list',
            label='family numbers (e.g. 0,2-4 or all)',
            value='',
        ))
        pf_group.add_item(CheckBoxPrefItem(
            name='plot_junk',
            label='generate junk catalog & waveform images',
            value=False,
            tool_tip='Writes catalog_junk.txt and junk/*.png for tuning kurtmax / kurtfmax / telefi.',
        ))

        # === TAB 5: Meta & Exports ===
        ex_page = self.pref_manager.add_page('Meta & Exports')

        meta_group = ex_page.add_group('Multi-Run Meta Page')
        meta_group.add_item(CheckBoxPrefItem(name='make_meta', label='generate meta.html across runs', value=False))
        meta_group.add_item(TextEditPrefItem(name='meta_runs', label='run groupnames (comma-sep, blank=all)', value=''))
        meta_group.add_item(DirBrowsePrefItem(name='meta_path', label='runs parent path (blank=current)', value=''))

        psy_group = ex_page.add_group('pSysmon Native Exports')
        psy_group.add_item(CheckBoxPrefItem(name='export_result_bag', label='publish ResultBag TableResult CSVs', value=True))
        psy_group.add_item(CheckBoxPrefItem(name='export_psysmon_event_catalog', label='export repeaters to SQL EventCatalog', value=False))
        psy_group.add_item(TextEditPrefItem(name='psysmon_output_catalog_name', label='output EventCatalog name (blank=auto)', value=''))
        psy_group.add_item(SingleChoicePrefItem(
            name='psysmon_export_mode',
            label='EventCatalog export mode',
            value='replace_catalog',
            limit=('replace_catalog', 'append_new'),
        ))
        psy_group.add_item(CheckBoxPrefItem(name='include_orphans_in_catalog', label='also export current orphans', value=False))

        # === TAB 6: Family Stacks ===
        stk_page = self.pref_manager.add_page('Family Stacks')

        sel_group = stk_page.add_group('Selection & Alignment (from HDF5)')
        sel_group.add_item(CheckBoxPrefItem(
            name='export_family_stacks',
            label='compute family stacks / aligned streams from HDF5',
            value=False,
            tool_tip=(
                'Extracts stored aligned member waveforms directly from <groupname>.h5 (rtable)\n'
                'for both nsta == 1 and nsta > 1 without re-reading continuous archives.'
            ),
        ))
        sel_group.add_item(TextEditPrefItem(
            name='stack_families',
            label='family numbers (all or e.g. 0,2,5-8)',
            value='all',
            tool_tip='Comma-separated family IDs, ranges (0-5), or "all".',
        ))
        sel_group.add_item(TextEditPrefItem(
            name='stack_stations',
            label='stations filter (blank=all, e.g. AP231,AP232)',
            value='',
            tool_tip='Optional comma/space-separated station codes or globs.',
        ))
        sel_group.add_item(FloatSpinPrefItem(
            name='stack_pre_sec',
            label='pre-onset [s] (0=REDPy 0.5*winlen/fs)',
            value=0.0,
            limit=(0.0, 600.0),
            increment=0.5,
            digits=2,
        ))
        sel_group.add_item(FloatSpinPrefItem(
            name='stack_post_sec',
            label='post-onset [s] (0=REDPy 1.5*winlen/fs)',
            value=0.0,
            limit=(0.0, 600.0),
            increment=0.5,
            digits=2,
        ))
        sel_group.add_item(SingleChoicePrefItem(
            name='stack_align_mode',
            label='fine alignment refinement',
            value='none',
            limit=('none', 'network_sync', 'per_channel'),
            tool_tip=(
                'none: Use REDPy stored integer-sample windowStart alignment.\n'
                'network_sync: Sub-sample Fourier lag refinement synchronous across stations.\n'
                'per_channel: Independent sub-sample refinement per station.'
            ),
        ))
        sel_group.add_item(FloatSpinPrefItem(
            name='stack_max_shift_sec',
            label='max refinement shift [s]',
            value=0.20,
            limit=(0.01, 5.0),
            increment=0.05,
            digits=2,
        ))
        sel_group.add_item(FloatSpinPrefItem(
            name='stack_min_cc',
            label='min CC to include in stack (0=all)',
            value=0.0,
            limit=(0.0, 1.0),
            increment=0.05,
            digits=2,
        ))
        sel_group.add_item(CheckBoxPrefItem(
            name='stack_two_pass',
            label='two-pass alignment (re-align to interim stack)',
            value=False,
        ))

        out_group = stk_page.add_group('Stacked Waveform Output')
        out_group.add_item(SingleChoicePrefItem(
            name='stack_operator',
            label='stack operator',
            value='mean',
            limit=('mean', 'median', 'pws'),
            tool_tip='mean (+std), median (+MAD), or pws (Phase-Weighted Stack).',
        ))
        out_group.add_item(FloatSpinPrefItem(
            name='stack_pws_power',
            label='PWS coherence power (nu)',
            value=2.0,
            limit=(0.5, 6.0),
            increment=0.5,
            digits=1,
        ))
        out_group.add_item(SingleChoicePrefItem(
            name='stack_normalization',
            label='pre-stack event normalization',
            value='window_amp',
            limit=('window_amp', 'none', 'rms', 'peak'),
            tool_tip=(
                'window_amp: Equal-weight per event using REDPy windowAmp (recommended).\n'
                'none: True physical/count amplitude average.\n'
                'rms / peak: Normalize each event by RMS or full-snippet peak.'
            ),
        ))
        out_group.add_item(CheckBoxPrefItem(
            name='stack_normalize_output',
            label='rescale final stacked trace to unit peak (1.0)',
            value=False,
        ))
        out_group.add_item(CheckBoxPrefItem(
            name='stack_write_mseed',
            label='export stacked MiniSEED (.mseed, FLOAT64)',
            value=True,
        ))
        out_group.add_item(CheckBoxPrefItem(
            name='stack_write_npz',
            label='export stacked NumPy archive (.npz with spread & QC)',
            value=True,
        ))
        out_group.add_item(CheckBoxPrefItem(
            name='stack_write_csv',
            label='export stacked CSV table (.csv)',
            value=False,
        ))
        out_group.add_item(CheckBoxPrefItem(
            name='stack_plot_figure',
            label='render headless stack diagnostic plot',
            value=True,
        ))
        out_group.add_item(SingleChoicePrefItem(
            name='stack_plot_format',
            label='plot image format',
            value='png',
            limit=('png', 'pdf'),
        ))
        out_group.add_item(DirBrowsePrefItem(
            name='stack_output_dir',
            label='custom stacks directory (blank=<run>/stacks)',
            value='',
        ))

        al_group = stk_page.add_group('Aligned Event ObsPy Stream Export')
        al_group.add_item(CheckBoxPrefItem(
            name='export_aligned_stream',
            label='export aligned individual-event ObsPy Stream',
            value=False,
            tool_tip='Writes an ObsPy Stream containing all M x N_ch aligned event traces + _meta.csv.',
        ))
        al_group.add_item(SingleChoicePrefItem(
            name='aligned_stream_format',
            label='aligned stream format',
            value='mseed',
            limit=('mseed', 'pickle', 'both'),
            tool_tip=(
                'mseed: Lossless FLOAT64 MiniSEED + _meta.csv (archival, obspy.read-ready).\n'
                'pickle: ObsPy PICKLE preserving tr.stats.redpy directly on each trace.\n'
                'both: Write both .mseed and .pkl.'
            ),
        ))
        al_group.add_item(SingleChoicePrefItem(
            name='aligned_stream_time_mode',
            label='trace timestamp mode',
            value='true_utc',
            limit=('true_utc', 'common_reference'),
            tool_tip=(
                'true_utc: Real aligned earthquake UTC starttimes on identical sample grids.\n'
                'common_reference: All traces shifted to 2000-01-01T00:00:00 - pre_sec.'
            ),
        ))
        al_group.add_item(CheckBoxPrefItem(
            name='aligned_stream_apply_norm',
            label='apply pre-stack normalization to aligned stream',
            value=False,
            tool_tip='Unchecked (default) preserves true relative event amplitudes in the aligned stream.',
        ))
        al_group.add_item(CheckBoxPrefItem(
            name='aligned_stream_per_station',
            label='split aligned stream into one file per channel',
            value=False,
        ))

    def edit(self):
        show_node_preferences(self.pref_manager, title='REDPy Outputs & Reports Preferences')

    def execute(self, prevNodeOutput={}):
        redpy_dir_pref = str(self.pref_manager.get_value('redpy_dir') or '').strip()
        proc_dir, redpy_dir, cfg_path, h5_file = resolve_redpy_dir(redpy_dir_pref)
        if not cfg_path or not os.path.isfile(cfg_path) or not h5_file or not os.path.isfile(h5_file):
            self.logger.error(
                "RedpyOutputNode: Invalid REDPy directory '%s'. Could not locate "
                "redpy_settings.cfg and its .h5 database.",
                redpy_dir_pref,
            )
            return

        from redpy.detector import Detector
        import redpy.outputs.html

        verbose = bool(self.pref_manager.get_value('verbose'))
        detector = None
        try:
            with redpy_runtime_context():
                detector = Detector(configfile=cfg_path, verbose=verbose, opened=True)

                if bool(self.pref_manager.get_value('override_timeline_settings')):
                    for key in (
                        'plotformat', 'bokehendtime', 'timeline_vs', 'minplot',
                        'recplot', 'dybin', 'hrbin', 'occurbin', 'amplims', 'anotfile',
                    ):
                        val = self.pref_manager.get_value(key)
                        if val is not None:
                            detector.set(key, val)

                # 1. Force / standard outputs
                if bool(self.pref_manager.get_value('run_force_plot')):
                    plotall = bool(self.pref_manager.get_value('plotall'))
                    resetlp = bool(self.pref_manager.get_value('resetlp'))
                    startfam = int(self.pref_manager.get_value('startfam') or 0)
                    endfam = int(self.pref_manager.get_value('endfam') or 0)
                    self.logger.info("RedpyOutputNode: Running detector.output('force')...")
                    detector.output(
                        'force',
                        plotall=plotall,
                        resetlp=resetlp,
                        startfam=startfam,
                        endfam=endfam,
                        catalogs=bool(self.pref_manager.get_value('catalogs')),
                        timelines=bool(self.pref_manager.get_value('timelines')),
                        images=bool(self.pref_manager.get_value('images')),
                        html=bool(self.pref_manager.get_value('html')),
                    )

                # 2. Detailed family reports
                if bool(self.pref_manager.get_value('create_reports')):
                    fnums = parse_family_list(
                        self.pref_manager.get_value('report_families'),
                        len(detector),
                    )
                    if fnums:
                        self.logger.info(
                            "RedpyOutputNode: Generating detailed reports for families %s...", fnums
                        )
                        detector.output(
                            'report',
                            fnum=fnums,
                            ordered=bool(self.pref_manager.get_value('report_ordered')),
                            skip_recalculate_ccc=bool(self.pref_manager.get_value('skip_recalculate_ccc')),
                            matrixtofile=bool(self.pref_manager.get_value('matrixtofile')),
                        )
                    else:
                        self.logger.warning("RedpyOutputNode: No valid family indices for reports.")

                # 3. PDF overview timeline
                if bool(self.pref_manager.get_value('create_pdf_overview')):
                    self.logger.info("RedpyOutputNode: Generating PDF overview timeline...")
                    detector.output(
                        'pdf_timeline',
                        starttime=str(self.pref_manager.get_value('pdf_starttime') or '').strip(),
                        endtime=str(self.pref_manager.get_value('pdf_endtime') or '').strip(),
                        binsize=float(self.pref_manager.get_value('pdf_binsize') or 0.0),
                        usehrs=bool(self.pref_manager.get_value('pdf_usehrs')),
                        minmembers=int(self.pref_manager.get_value('pdf_minmembers') or 0),
                        occurheight=int(self.pref_manager.get_value('pdf_occurheight') or 3),
                        plotformat=str(self.pref_manager.get_value('pdf_plotformat') or '').strip(),
                    )

                # 4. PDF family plots
                if bool(self.pref_manager.get_value('create_pdf_family')):
                    fnums = parse_family_list(
                        self.pref_manager.get_value('pdf_family_list'),
                        len(detector),
                    )
                    if fnums:
                        self.logger.info(
                            "RedpyOutputNode: Generating PDF family plots for %s...", fnums
                        )
                        detector.output(
                            'pdf_family',
                            fnum=fnums,
                            starttime=str(self.pref_manager.get_value('pdf_starttime') or '').strip(),
                            endtime=str(self.pref_manager.get_value('pdf_endtime') or '').strip(),
                        )
                    else:
                        self.logger.warning("RedpyOutputNode: No valid family indices for PDF family plots.")

                # 5. Junk catalog & plots
                if bool(self.pref_manager.get_value('plot_junk')):
                    if len(detector.get('jtable')) > 0:
                        self.logger.info("RedpyOutputNode: Generating junk catalog & waveform images...")
                        detector.output('junk')
                    else:
                        self.logger.info("RedpyOutputNode: Junk table is empty; skipping plot_junk.")

                # 6. Multi-run meta.html
                if bool(self.pref_manager.get_value('make_meta')):
                    meta_path = str(self.pref_manager.get_value('meta_path') or '').strip()
                    if not meta_path:
                        meta_path = os.path.dirname(os.path.normpath(detector.get('output_folder')))
                    meta_runs = str(self.pref_manager.get_value('meta_runs') or '').strip()
                    self.logger.info("RedpyOutputNode: Creating meta.html in %s...", meta_path)
                    redpy.outputs.html.make_meta(runs=meta_runs, path=meta_path, verbose=verbose)

                # 7. ResultBag TableResult export
                if bool(self.pref_manager.get_value('export_result_bag')):
                    self.result_bag.clear()
                    publish_redpy_results(
                        detector,
                        self.result_bag,
                        origin_name=self.name,
                        origin_resource=self.rid,
                        save_dir=proc_dir,
                    )

                # 8. SQL EventCatalog export
                if bool(self.pref_manager.get_value('export_psysmon_event_catalog')):
                    export_to_psysmon_event_catalog(
                        detector=detector,
                        project=self.project,
                        catalog_name=self.pref_manager.get_value('psysmon_output_catalog_name'),
                        export_mode=self.pref_manager.get_value('psysmon_export_mode') or 'replace_catalog',
                        include_orphans=bool(self.pref_manager.get_value('include_orphans_in_catalog')),
                        log=self.logger,
                    )

                # 9. HDF5 Family Waveform Stacks & Aligned Individual-Event ObsPy Streams
                if bool(self.pref_manager.get_value('export_family_stacks')):
                    fnums = parse_family_list(
                        self.pref_manager.get_value('stack_families'),
                        len(detector),
                    )
                    if fnums:
                        custom_dir = str(self.pref_manager.get_value('stack_output_dir') or '').strip()
                        stacks_dir = (
                            os.path.abspath(custom_dir)
                            if custom_dir
                            else os.path.join(detector.get('output_folder'), 'stacks')
                        )
                        sta_filter = str(self.pref_manager.get_value('stack_stations') or '').strip()
                        pre_s = float(self.pref_manager.get_value('stack_pre_sec') or 0.0)
                        post_s = float(self.pref_manager.get_value('stack_post_sec') or 0.0)
                        align_mode = str(self.pref_manager.get_value('stack_align_mode') or 'none').strip()
                        max_shift = float(self.pref_manager.get_value('stack_max_shift_sec') or 0.20)
                        min_cc = float(self.pref_manager.get_value('stack_min_cc') or 0.0)
                        two_pass = bool(self.pref_manager.get_value('stack_two_pass'))

                        stack_op = str(self.pref_manager.get_value('stack_operator') or 'mean').strip()
                        pws_pow = float(self.pref_manager.get_value('stack_pws_power') or 2.0)
                        norm_mode = str(self.pref_manager.get_value('stack_normalization') or 'window_amp').strip()
                        norm_out = bool(self.pref_manager.get_value('stack_normalize_output'))
                        w_mseed = bool(self.pref_manager.get_value('stack_write_mseed'))
                        w_npz = bool(self.pref_manager.get_value('stack_write_npz'))
                        w_csv = bool(self.pref_manager.get_value('stack_write_csv'))
                        p_fig = bool(self.pref_manager.get_value('stack_plot_figure'))
                        p_fmt = str(self.pref_manager.get_value('stack_plot_format') or 'png').strip()

                        exp_aligned = bool(self.pref_manager.get_value('export_aligned_stream'))
                        al_fmt = str(self.pref_manager.get_value('aligned_stream_format') or 'mseed').strip()
                        al_tmode = str(self.pref_manager.get_value('aligned_stream_time_mode') or 'true_utc').strip()
                        al_norm = bool(self.pref_manager.get_value('aligned_stream_apply_norm'))
                        al_per_sta = bool(self.pref_manager.get_value('aligned_stream_per_station'))

                        pad_s = max_shift if align_mode != 'none' else 0.0
                        summaries = []
                        for fnum in fnums:
                            bundle = extract_family_waveforms_from_detector(
                                detector=detector,
                                fnum=fnum,
                                station_filter=sta_filter,
                                pre_sec=pre_s,
                                post_sec=post_s,
                                pad_shift_sec=pad_s,
                            )
                            if bundle is None:
                                self.logger.warning(
                                    "RedpyOutputNode: Skipping family %d (no matching stations/members).",
                                    fnum,
                                )
                                continue

                            stack_res = compute_family_stack(
                                bundle,
                                align_mode=align_mode,
                                max_shift_sec=max_shift,
                                two_pass=two_pass,
                                min_cc_for_stack=min_cc,
                                stack_operator=stack_op,
                                pws_power=pws_pow,
                                normalize_mode=norm_mode,
                                normalize_stack_output=norm_out,
                            )
                            summary = export_family_stack_products(
                                stack_res,
                                output_dir=stacks_dir,
                                write_stack_mseed=w_mseed,
                                write_stack_npz=w_npz,
                                write_stack_csv=w_csv,
                                plot_figure=p_fig,
                                plot_format=p_fmt,
                                export_aligned_stream=exp_aligned,
                                aligned_stream_format=al_fmt,
                                aligned_stream_time_mode=al_tmode,
                                aligned_stream_apply_norm=al_norm,
                                aligned_stream_per_station=al_per_sta,
                            )
                            summaries.append(summary)
                            self.logger.info(
                                "[REDPy HDF5 Stack] %s | M=%d events, %d channels | "
                                "CC=%.2f | SNR_gain=%.2f -> %s",
                                summary['fam_key'],
                                summary['n_events_total'],
                                summary['n_channels'],
                                summary['mean_cc_to_stack'],
                                summary['mean_snr_gain'],
                                stacks_dir,
                            )

                        if summaries and bool(self.pref_manager.get_value('export_result_bag')):
                            publish_stack_summary_result(
                                summaries,
                                result_bag=self.result_bag,
                                origin_name=self.name,
                                origin_resource=self.rid,
                                sub_directory=('redpy', str(detector.get('groupname'))),
                                save_dir=proc_dir,
                            )
                    else:
                        self.logger.warning(
                            "RedpyOutputNode: No valid family indices for Family Stacks."
                        )
        finally:
            if detector is not None:
                try:
                    detector.close()
                except Exception:
                    pass
