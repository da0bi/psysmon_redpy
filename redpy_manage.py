# LICENSE
#
# This file is part of psysmon_redpy.
#
'''
REDPy Catalog Management, Pruning, Table Extension, and Catalog Comparison
Collection Node for pSysmon.

NOTE: Zero top-level `redpy` imports (strictly lazy inside execute()).
'''

import os

import pandas as pd
from obspy.core.utcdatetime import UTCDateTime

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
from psysmon_redpy.redpy_output import parse_family_list
from psysmon_redpy.redpy_utils import (
    export_to_psysmon_event_catalog,
    load_psysmon_event_times,
    publish_redpy_results,
    resolve_redpy_dir,
    show_node_preferences,
)


class RedpyCatalogManageNode(package_nodes.CollectionNode):
    ''' Standalone CollectionNode for curating, maintaining, and comparing
    an existing REDPy catalog:
      - Remove specific families (with optional skip_dtable)
      - Prune small/stale families (defaults to safe listonly=True dry-run)
      - Clear junk table
      - Extend HDF5 table to a target configuration with additional stations
      - Compare against an external CSV or pSysmon SQL EventCatalog
      - Identify distant/regional/teleseismic families and write median locations
    '''
    name = 'REDPy Catalog Manager'
    mode = 'editable'
    category = 'Repeating Earthquakes'
    tags = ['redpy', 'curation', 'catalog', 'locate', 'cleanup']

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

        # === TAB 2: Pruning & Maintenance ===
        prune_page = self.pref_manager.add_page('Pruning & Maintenance')

        rem_group = prune_page.add_group('Explicit Family Removal')
        rem_group.add_item(TextEditPrefItem(
            name='remove_families',
            label='family IDs to remove (e.g. 0,3,5-7)',
            value='',
            tool_tip='Comma-separated family numbers or inclusive ranges to remove. Leave blank to skip.',
        ))
        rem_group.add_item(CheckBoxPrefItem(
            name='skip_dtable',
            label='skip writing cores to Deleted table',
            value=False,
            tool_tip='If unchecked, removed family cores are stored in dtable so future repeats are ignored.',
        ))

        small_group = prune_page.add_group('Small / Old Family Pruning')
        small_group.add_item(CheckBoxPrefItem(
            name='remove_small_families',
            label='prune small/old families',
            value=False,
            tool_tip='Find and optionally remove families with < minmembers and age > maxage days.',
        ))
        small_group.add_item(IntegerSpinPrefItem(
            name='minmembers',
            label='minimum members to keep',
            value=5,
            limit=(2, 10000),
        ))
        small_group.add_item(FloatSpinPrefItem(
            name='maxage',
            label='maximum age [days]',
            value=0.0,
            limit=(0.0, 36500.0),
            increment=1.0,
            digits=1,
            tool_tip='0.0 removes every small family ending before seedtime.',
        ))
        small_group.add_item(TextEditPrefItem(
            name='seedtime',
            label='seedtime (ISO, blank=last trigger)',
            value='',
        ))
        small_group.add_item(CheckBoxPrefItem(
            name='listonly',
            label='dry-run only (list candidates without deleting)',
            value=True,
            tool_tip='Safe default: logs candidate small families without modifying HDF5. Uncheck to delete.',
        ))

        maint_group = prune_page.add_group('Table Maintenance')
        maint_group.add_item(CheckBoxPrefItem(
            name='clear_junk',
            label='empty Junk table (jtable)',
            value=False,
            tool_tip='Clears all triggers from the Junk table.',
        ))
        maint_group.add_item(FileBrowsePrefItem(
            name='extend_table_target_cfg',
            label='extend table to target .cfg',
            value='',
            filemask='REDPy config (*.cfg)|*.cfg|All files (*.*)|*.*',
            tool_tip='Optional destination .cfg file (with appended stations) for detector.expand().',
        ))

        # === TAB 3: Catalog & Locate ===
        cat_page = self.pref_manager.add_page('Catalog & Locate')

        cmp_group = cat_page.add_group('Compare Against External / pSysmon Catalog')
        cmp_group.add_item(SingleChoicePrefItem(
            name='compare_source',
            label='comparison catalog source',
            value='none',
            limit=('none', 'csv_file', 'psysmon_event_catalog'),
        ))
        cmp_group.add_item(FileBrowsePrefItem(
            name='compare_csv_file',
            label='external catalog CSV file',
            value='',
            filemask='CSV files (*.csv)|*.csv|All files (*.*)|*.*',
        ))
        cmp_group.add_item(TextEditPrefItem(
            name='compare_event_catalog',
            label='pSysmon EventCatalog name',
            value='',
        ))
        cmp_group.add_item(TextEditPrefItem(name='compare_delimiter', label='CSV delimiter', value=','))
        cmp_group.add_item(TextEditPrefItem(name='compare_time_col', label='CSV time column name', value='Time'))
        cmp_group.add_item(CheckBoxPrefItem(name='compare_arrival', label='estimate P-arrival time', value=False))
        cmp_group.add_item(CheckBoxPrefItem(name='compare_include_missing', label='include unmatched REDPy detections', value=False))
        cmp_group.add_item(CheckBoxPrefItem(name='compare_junk', label='include junk triggers', value=False))
        cmp_group.add_item(FloatSpinPrefItem(
            name='compare_maxdtoffset',
            label='max time offset [s] (-1=default)',
            value=-1.0,
            limit=(-1.0, 600.0),
            increment=1.0,
            digits=2,
        ))

        loc_group = cat_page.add_group('Distant Families & Median Locations')
        loc_group.add_item(CheckBoxPrefItem(
            name='find_distant_families',
            label='identify distant / regional / teleseismic families',
            value=False,
            tool_tip='Requires family HTML pages generated with checkcomcat=True.',
        ))
        loc_group.add_item(FloatSpinPrefItem(
            name='distant_percent',
            label='min distant match percent',
            value=90.0,
            limit=(0.0, 100.0),
            increment=5.0,
            digits=1,
        ))
        loc_group.add_item(TextEditPrefItem(
            name='distant_findphrase',
            label='location search phrase (optional)',
            value='',
        ))
        loc_group.add_item(CheckBoxPrefItem(
            name='write_family_locations',
            label='write median family locations CSV',
            value=False,
            tool_tip='Parses local/regional/distant matches from family HTML pages into family_locations.csv.',
        ))
        loc_group.add_item(CheckBoxPrefItem(name='locations_regional', label='include regional matches', value=False))
        loc_group.add_item(CheckBoxPrefItem(name='locations_distant', label='include all distant matches', value=False))

        # === TAB 4: Post-Action ===
        post_page = self.pref_manager.add_page('Post-Action')
        post_group = post_page.add_group('Sync Outputs After Curation')
        post_group.add_item(CheckBoxPrefItem(
            name='regenerate_outputs',
            label='regenerate REDPy outputs if tables modified',
            value=True,
        ))
        post_group.add_item(CheckBoxPrefItem(
            name='export_result_bag',
            label='refresh ResultBag TableResult CSVs',
            value=True,
        ))
        post_group.add_item(CheckBoxPrefItem(
            name='export_psysmon_event_catalog',
            label='refresh pSysmon SQL EventCatalog',
            value=False,
        ))
        post_group.add_item(TextEditPrefItem(
            name='psysmon_output_catalog_name',
            label='output EventCatalog name (blank=auto)',
            value='',
        ))
        post_group.add_item(SingleChoicePrefItem(
            name='psysmon_export_mode',
            label='EventCatalog export mode',
            value='replace_catalog',
            limit=('replace_catalog', 'append_new'),
        ))

    def edit(self):
        show_node_preferences(self.pref_manager, title='REDPy Catalog Manager Preferences')

    def _publish_matches_table(self, df, proc_dir, groupname):
        if df is None or len(df) == 0:
            return
        now = UTCDateTime()
        cols = [str(c) for c in df.columns]
        res = psy_result.TableResult(
            key_name='row_idx',
            column_names=cols,
            name='redpy_catalog_matches',
            start_time=now,
            end_time=now + 1.0,
            origin_name=self.name,
            origin_resource=self.rid,
            sub_directory=('redpy', groupname),
        )
        for idx, row in df.iterrows():
            row_dict = {str(c): row[c] for c in df.columns}
            res.add_row(key=str(idx), **row_dict)
        res.base_output_dir = proc_dir
        res.save()
        self.result_bag.add(res)

    def execute(self, prevNodeOutput={}):
        redpy_dir_pref = str(self.pref_manager.get_value('redpy_dir') or '').strip()
        proc_dir, redpy_dir, cfg_path, h5_file = resolve_redpy_dir(redpy_dir_pref)
        if not cfg_path or not os.path.isfile(cfg_path) or not h5_file or not os.path.isfile(h5_file):
            self.logger.error(
                "RedpyCatalogManageNode: Invalid REDPy directory '%s'. Could not locate "
                "redpy_settings.cfg and its .h5 database.",
                redpy_dir_pref,
            )
            return

        from redpy.config import Config
        from redpy.detector import Detector

        verbose = bool(self.pref_manager.get_value('verbose'))
        detector = None
        modified = False

        try:
            with redpy_runtime_context():
                detector = Detector(configfile=cfg_path, verbose=verbose, opened=True)

                # 1. Explicit family removal (uses NumPy 2.4 np.in1d compat shim!)
                rem_spec = str(self.pref_manager.get_value('remove_families') or '').strip()
                if rem_spec:
                    fnums = parse_family_list(rem_spec, len(detector))
                    if fnums:
                        skip_dt = bool(self.pref_manager.get_value('skip_dtable'))
                        self.logger.info(
                            "RedpyCatalogManageNode: Removing families %s (skip_dtable=%s)...",
                            fnums, skip_dt,
                        )
                        detector.remove('families', fnums, skip_dtable=skip_dt)
                        modified = True
                    else:
                        self.logger.warning(
                            "RedpyCatalogManageNode: No valid family indices in '%s'.", rem_spec
                        )

                # 2. Small / old family pruning
                if bool(self.pref_manager.get_value('remove_small_families')):
                    minmembers = int(self.pref_manager.get_value('minmembers') or 5)
                    maxage = float(self.pref_manager.get_value('maxage') or 0.0)
                    seedtime = str(self.pref_manager.get_value('seedtime') or '').strip()
                    listonly = bool(self.pref_manager.get_value('listonly'))

                    if len(detector) > 0 and len(detector.get('ttable')) > 0:
                        small_fams = detector.get_small_families(minmembers, maxage, seedtime)
                        self.logger.info(
                            "RedpyCatalogManageNode: Found %d small families (< %d members, age > %.1f d): %s",
                            len(small_fams), minmembers, maxage, list(small_fams),
                        )
                        if len(small_fams) > 0 and not listonly:
                            detector.remove('family', small_fams, skip_dtable=True)
                            modified = True
                        elif listonly:
                            self.logger.info(
                                "RedpyCatalogManageNode: Dry-run (listonly=True); no families removed."
                            )

                # 3. Clear junk table
                if bool(self.pref_manager.get_value('clear_junk')):
                    n_junk = len(detector.get('jtable'))
                    detector.remove('junk')
                    self.logger.info("RedpyCatalogManageNode: Cleared %d junk triggers.", n_junk)
                    modified = True

                # 4. Extend HDF5 table to target config
                target_cfg = str(self.pref_manager.get_value('extend_table_target_cfg') or '').strip()
                if target_cfg:
                    if os.path.isfile(target_cfg):
                        self.logger.info(
                            "RedpyCatalogManageNode: Extending HDF5 table to config %s...", target_cfg
                        )
                        detector.expand(Config(target_cfg, verbose), update_outputs=False)
                        modified = True
                    else:
                        self.logger.error(
                            "RedpyCatalogManageNode: extend_table_target_cfg not found: %s", target_cfg
                        )

                # 5. External or pSysmon EventCatalog comparison
                cmp_src = str(self.pref_manager.get_value('compare_source') or 'none').strip()
                if cmp_src != 'none':
                    cat_path = None
                    delimiter = str(self.pref_manager.get_value('compare_delimiter') or ',')
                    time_col = str(self.pref_manager.get_value('compare_time_col') or 'Time')

                    if cmp_src == 'csv_file':
                        cat_path = str(self.pref_manager.get_value('compare_csv_file') or '').strip()
                    elif cmp_src == 'psysmon_event_catalog':
                        cat_name = str(self.pref_manager.get_value('compare_event_catalog') or '').strip()
                        ev_times = load_psysmon_event_times(self.project, cat_name, log=self.logger)
                        if ev_times:
                            os.makedirs(os.path.join(redpy_dir, 'log'), exist_ok=True)
                            cat_path = os.path.join(redpy_dir, 'log', f'_psysmon_compare_{cat_name}.csv')
                            pd.DataFrame({'Time': [t.isoformat() for t in ev_times]}).to_csv(
                                cat_path, index=False
                            )
                            delimiter = ','
                            time_col = 'Time'

                    if cat_path and os.path.isfile(cat_path):
                        outfile = os.path.join(redpy_dir, 'matches.csv')
                        self.logger.info(
                            "RedpyCatalogManageNode: Comparing catalog %s -> %s", cat_path, outfile
                        )
                        matches_df = detector.locate(
                            'compare',
                            cat_path,
                            arrival=bool(self.pref_manager.get_value('compare_arrival')),
                            delimiter=delimiter,
                            include_missing=bool(self.pref_manager.get_value('compare_include_missing')),
                            junk=bool(self.pref_manager.get_value('compare_junk')),
                            maxdtoffset=float(self.pref_manager.get_value('compare_maxdtoffset') or -1.0),
                            name=time_col,
                            outfile=outfile,
                        )
                        if bool(self.pref_manager.get_value('export_result_bag')):
                            self._publish_matches_table(
                                matches_df, proc_dir, str(detector.get('groupname'))
                            )
                    else:
                        self.logger.warning(
                            "RedpyCatalogManageNode: Comparison catalog not found / empty (source=%s).",
                            cmp_src,
                        )

                # 6. Identify distant families
                if bool(self.pref_manager.get_value('find_distant_families')):
                    distant_dict = detector.locate(
                        'distant',
                        percent=float(self.pref_manager.get_value('distant_percent') or 90.0),
                        findphrase=str(self.pref_manager.get_value('distant_findphrase') or '').strip(),
                    )
                    self.logger.info(
                        "RedpyCatalogManageNode: Distant family analysis: %s", distant_dict
                    )

                # 7. Write median family locations
                if bool(self.pref_manager.get_value('write_family_locations')):
                    loc_out = os.path.join(redpy_dir, 'family_locations.csv')
                    self.logger.info(
                        "RedpyCatalogManageNode: Writing median family locations to %s...", loc_out
                    )
                    detector.locate(
                        'median',
                        regional=bool(self.pref_manager.get_value('locations_regional')),
                        distant=bool(self.pref_manager.get_value('locations_distant')),
                        outfile=loc_out,
                    )

                # 8. Post-curation output & export sync
                if modified and bool(self.pref_manager.get_value('regenerate_outputs')):
                    if len(detector.get('ttable')) > 0:
                        self.logger.info("RedpyCatalogManageNode: Updating REDPy outputs after curation...")
                        detector.output()

                if bool(self.pref_manager.get_value('export_result_bag')):
                    self.result_bag.clear()
                    publish_redpy_results(
                        detector,
                        self.result_bag,
                        origin_name=self.name,
                        origin_resource=self.rid,
                        save_dir=proc_dir,
                    )

                if bool(self.pref_manager.get_value('export_psysmon_event_catalog')):
                    export_to_psysmon_event_catalog(
                        detector=detector,
                        project=self.project,
                        catalog_name=self.pref_manager.get_value('psysmon_output_catalog_name'),
                        export_mode=self.pref_manager.get_value('psysmon_export_mode') or 'replace_catalog',
                        include_orphans=False,
                        log=self.logger,
                    )
        finally:
            if detector is not None:
                try:
                    detector.close()
                except Exception:
                    pass
