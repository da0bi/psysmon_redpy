# LICENSE
#
# This file is part of psysmon_redpy.
#
'''
Comprehensive 25-test automated verification suite for psysmon_redpy.

Run via:
    PYTHONPATH=/home/db/Software/psysmon:/home/db/Software/REDPy \
        /home/db/Software/psysmon/.venv/bin/python -m unittest -v \
        psysmon_redpy.tests.test_integration
'''

import copy
import inspect
import json
import logging
import os
import pickle
import sys
import tempfile
import types
import unittest
from types import SimpleNamespace

import numpy as np
from obspy import Stream, Trace, UTCDateTime


# ---------------------------------------------------------------------------
# Synthetic Waveform & Mock pSysmon Helpers
# ---------------------------------------------------------------------------

def _make_local_wavelet(sr=100.0, duration=2.4, freqs=(2.1, 3.7, 5.4, 7.1, 8.3),
                        phases=(0.0, 0.7, 1.5, 2.3, 0.4), tau=0.45, amp=500.0):
    ''' Build a broadband synthetic local-earthquake wavelet (low kurtosis,
    low spectral kurtosis, moderate FI ~ 0.0-0.2, high STA/LTA SNR).
    '''
    n = int(round(duration * sr))
    t = np.arange(n, dtype=np.float64) / sr
    env = (t / tau) * np.exp(1.0 - t / tau)
    sig = np.zeros(n, dtype=np.float64)
    for f, ph in zip(freqs, phases):
        sig += np.sin(2.0 * np.pi * f * t + ph)
    sig *= env
    peak = np.max(np.abs(sig))
    if peak > 0:
        sig = sig / peak * amp
    return sig


def _make_teleseism_wavelet(sr=100.0, duration=4.0, amp=400.0):
    ''' Build a purely low-frequency (1.3-1.8 Hz) wavelet with FI << -1.5. '''
    n = int(round(duration * sr))
    t = np.arange(n, dtype=np.float64) / sr
    env = np.sin(np.pi * t / duration) ** 2
    sig = (
        np.sin(2.0 * np.pi * 1.35 * t)
        + 0.7 * np.sin(2.0 * np.pi * 1.75 * t + 0.5)
    ) * env
    sig = sig / np.max(np.abs(sig)) * amp
    return sig


def _build_synthetic_stream(
    t0,
    duration=600.0,
    sr=100.0,
    stations=('STA1', 'STA2', 'STA3'),
    network='XX',
    location='00',
    channel='EHZ',
    family1_offsets=(),
    family2_offsets=(),
    spike_offsets=(),
    tele_offsets=(),
    noise_std=1.5,
    seed=42,
):
    ''' Create a deterministic multi-station ObsPy Stream with repeating
    earthquake families, optional spikes (junk), and optional teleseisms.
    '''
    rng = np.random.default_rng(seed)
    npts = int(round(duration * sr))
    w1 = _make_local_wavelet(
        sr=sr,
        duration=2.4,
        freqs=(2.1, 3.7, 5.4, 7.1, 8.3),
        phases=(0.0, 0.7, 1.5, 2.3, 0.4),
        tau=0.45,
        amp=500.0,
    )
    w2 = _make_local_wavelet(
        sr=sr,
        duration=2.4,
        freqs=(1.7, 2.9, 6.2, 7.8, 9.1),
        phases=(1.9, 0.2, 2.8, 0.9, 2.1),
        tau=0.30,
        amp=-520.0,
    )
    wt = _make_teleseism_wavelet(sr=sr, duration=4.0, amp=420.0)

    st = Stream()
    for s_idx, sta in enumerate(stations):
        data = rng.normal(0.0, noise_std, size=npts).astype(np.float64)
        # Small station moveout (0.0, 0.05, 0.10 s)
        moveout = int(round(0.05 * s_idx * sr))

        for off in family1_offsets:
            idx = int(round(off * sr)) + moveout
            if 0 <= idx and idx + len(w1) < npts:
                scale = 1.0 + 0.05 * s_idx
                data[idx:idx + len(w1)] += w1 * scale

        for off in family2_offsets:
            idx = int(round(off * sr)) + moveout
            if 0 <= idx and idx + len(w2) < npts:
                scale = 1.0 - 0.05 * s_idx
                data[idx:idx + len(w2)] += w2 * scale

        for off in spike_offsets:
            idx = int(round(off * sr)) + moveout
            if 0 <= idx and idx + 2 < npts:
                data[idx] += 8000.0
                data[idx + 1] -= 6000.0

        for off in tele_offsets:
            idx = int(round(off * sr)) + moveout
            if 0 <= idx and idx + len(wt) < npts:
                data[idx:idx + len(wt)] += wt

        tr = Trace(
            data=data,
            header={
                'network': network,
                'station': sta,
                'location': location,
                'channel': channel,
                'starttime': UTCDateTime(t0),
                'sampling_rate': sr,
            },
        )
        st.append(tr)
    return st


def _make_mock_project(stations_coords, data_dir=None):
    ''' Create a lightweight mock pSysmon project exposing geometry_inventory. '''
    stations = []
    for name, loc, lat, lon in stations_coords:
        stations.append(SimpleNamespace(
            name=name,
            location=loc,
            x=lon,
            y=lat,
            z=1000.0,
        ))
    net = SimpleNamespace(name='XX', stations=stations)
    inv = SimpleNamespace(networks=[net])
    return SimpleNamespace(
        geometry_inventory=inv,
        dataDir=data_dir,
        activeUser=SimpleNamespace(agency_uri='test.agency', author_uri='tester'),
    )


def _make_mock_channels(stations, network='XX', location='00', channel='EHZ'):
    return [
        SimpleNamespace(
            scnl=(sta, channel, network, location),
            station=sta,
            channel=channel,
            network=network,
            location=location,
        )
        for sta in stations
    ]


class _ListLogHandler(logging.Handler):
    ''' Captures log records for assertion in unit tests. '''
    def __init__(self):
        super().__init__()
        self.records = []

    def emit(self, record):
        self.records.append(record)

    @property
    def messages(self):
        return [self.format(r) for r in self.records]


def _configure_fast_detector_node(node, groupname='testgrp', **overrides):
    ''' Apply compact, deterministic parameters for fast test execution. '''
    defaults = {
        'title': 'Test REDPy Catalog',
        'groupname': groupname,
        'run_mode': 'initialize_new',
        'samprate': 100.0,
        'fmin': 1.0,
        'fmax': 10.0,
        'filomin': 1.0,
        'filomax': 2.5,
        'fiupmin': 5.0,
        'fiupmax': 10.0,
        'trigalg': 'classicstalta',
        'nstac': 2,
        'swin': 0.5,
        'lwin': 5.0,
        'trigon': 2.5,
        'trigoff': 1.5,
        'kurtwin': 4.0,
        'kurtmax': 80.0,
        'kurtfmax': 150.0,
        'oratiomax': 0.25,
        'telefi': -1.5,
        'teleok': 2,
        'winlen_sec': 2.56,
        'cmin': 0.70,
        'ncor': 2,
        'corr_permit': 0.05,
        'nsec': 600,
        'minorph': 0.05,
        'maxorph': 7.0,
        'minplot': 2,
        'fft_workers': 2,
        'verbose': False,
        'generate_outputs': True,
        'output_catalogs': True,
        'output_timelines': True,
        'output_images': True,
        'output_html': True,
        'export_result_bag': True,
        'export_psysmon_event_catalog': False,
    }
    defaults.update(overrides)
    for k, v in defaults.items():
        node.pref_manager.set_value(k, v)


# ---------------------------------------------------------------------------
# 15-Test Automated Verification Suite
# ---------------------------------------------------------------------------

class TestPsysmonRedpyIntegration(unittest.TestCase):
    ''' End-to-end verification of psysmon_redpy against pSysmon & REDPy v1.2.0. '''

    # ------------------------------------------------------------------
    # Test 01: Package Discovery, Lazy Import & cecSubProcess sys.path
    # ------------------------------------------------------------------
    def test_01_package_discovery_lazy_import_and_syspath_isolation(self):
        ''' Runs FIRST (before any test imports redpy) to prove zero top-level
        `redpy` imports, Matplotlib backend safety, and collision-free
        coexistence with psysmon_seismic under cecSubProcess sys.path layout.
        '''
        import matplotlib
        backend_before = matplotlib.get_backend()

        # Simulate cecSubProcess.py:70-74 appending external package folders directly to sys.path
        ext_root = '/home/db/Software/psysmon'
        seismic_dir = os.path.join(ext_root, 'psysmon_seismic')
        redpy_pkg_dir = os.path.join(ext_root, 'psysmon_redpy')
        added_paths = []
        for p in (seismic_dir, redpy_pkg_dir):
            if os.path.isdir(p) and p not in sys.path:
                sys.path.append(p)
                added_paths.append(p)

        try:
            import psysmon.core.packageSystem as pkg_sys

            pkg_mgr = pkg_sys.PackageManager(parent=None, packageDirectories=[ext_root])
            pkg_mgr.scan4Package()

            # Both psysmon_redpy and psysmon_seismic must be discovered side-by-side
            self.assertIn('REDPy Repeating Earthquakes', pkg_mgr.packages)
            if os.path.isdir(seismic_dir):
                self.assertIn('SeisMIC Interferometry', pkg_mgr.packages)

            redpy_pkg = pkg_mgr.packages['REDPy Repeating Earthquakes']
            self.assertEqual(redpy_pkg.version, '0.2.1')

            node_names = {cls.__name__ for cls in redpy_pkg.collectionNodeTemplates.values()}
            self.assertEqual(
                node_names,
                {
                    'RedpyDetectorNode',
                    'RedpyOutputNode',
                    'RedpyCatalogManageNode',
                    'RedpyFamilyStackNode',
                },
            )

            import psysmon
            if psysmon.wx_available:
                td_plugins = pkg_mgr.plugins.get('TraceDisplay', [])
                plugin_names = {cls.__name__ for cls in td_plugins}
                self.assertIn('RedpyTriggerView', plugin_names)

            # Verify zero module collision with psysmon_seismic/utils.py
            import psysmon_redpy.redpy_utils as ru
            self.assertTrue(hasattr(ru, 'write_redpy_config'))
            if os.path.isdir(seismic_dir):
                import psysmon_seismic.utils as su
                self.assertIsNot(ru, su)

            # Critical: redpy MUST NOT be imported at discovery / GUI startup!
            self.assertNotIn('redpy', sys.modules)
            self.assertNotIn('redpy.outputs.image', sys.modules)
            self.assertEqual(matplotlib.get_backend(), backend_before)
        finally:
            for p in added_paths:
                if p in sys.path:
                    sys.path.remove(p)

    # ------------------------------------------------------------------
    # Test 02: Geometry Extraction & Virtual Array Centroids
    # ------------------------------------------------------------------
    def test_02_geometry_and_virtual_array_centroids(self):
        from psysmon_redpy.redpy_utils import extract_channel_metadata, normalize_location

        self.assertEqual(normalize_location(None), '')
        self.assertEqual(normalize_location('--'), '')
        self.assertEqual(normalize_location(' 00 '), '00')

        # Physical mini-array stations AP231 (locations A, B, C) + AP232A/B/C + standalone STA9
        project = _make_mock_project([
            ('AP231', 'A', 47.10, 11.10),
            ('AP231', 'B', 47.20, 11.20),
            ('AP231', 'C', 47.30, 11.30),
            ('AP232A', '00', 47.40, 11.40),
            ('AP232B', '00', 47.60, 11.60),
            ('STA9', '--', 47.80, 11.80),
        ])

        # Virtual stacked traces from ArrayStackingNode (AP231 with '', AP232 with '', STA9 with '--')
        t0 = UTCDateTime('2025-01-01T00:00:00')
        st = Stream([
            Trace(np.zeros(100), {'network': 'XX', 'station': 'STA9', 'location': '--', 'channel': 'DPZ', 'starttime': t0}),
            Trace(np.zeros(100), {'network': 'XX', 'station': 'AP232', 'location': '', 'channel': 'DPZ', 'starttime': t0}),
            Trace(np.zeros(100), {'network': 'XX', 'station': 'AP231', 'location': '', 'channel': 'DPZ', 'starttime': t0}),
        ])

        meta = extract_channel_metadata(project=project, channels=None, stream=st)
        self.assertEqual(meta['nsta'], 3)
        # Alphabetical order: AP231, AP232, STA9
        self.assertEqual(meta['station'], ['AP231', 'AP232', 'STA9'])
        self.assertEqual(meta['location'], ['', '', ''])
        # Centroids computed cleanly!
        self.assertAlmostEqual(meta['stalats'][0], 47.20, places=5)
        self.assertAlmostEqual(meta['stalons'][0], 11.20, places=5)
        self.assertAlmostEqual(meta['stalats'][1], 47.50, places=5)
        self.assertAlmostEqual(meta['stalons'][1], 11.50, places=5)
        self.assertAlmostEqual(meta['stalats'][2], 47.80, places=5)
        self.assertAlmostEqual(meta['stalons'][2], 11.80, places=5)

        # Verify station_order override
        meta_ord = extract_channel_metadata(
            project=project, channels=None, stream=st, station_order='STA9, AP231, AP232'
        )
        self.assertEqual(meta_ord['station'], ['STA9', 'AP231', 'AP232'])

    # ------------------------------------------------------------------
    # Test 03: Config Generation Precedence, Template & Trailing Slash
    # ------------------------------------------------------------------
    def test_03_config_generation_precedence_and_trailing_slash(self):
        from psysmon_redpy.redpy_utils import save_trigger_preset, write_redpy_config
        from redpy.config import Config

        with tempfile.TemporaryDirectory() as tmpdir:
            base_cfg = os.path.join(tmpdir, 'base_template.cfg')
            with open(base_cfg, 'w', encoding='utf-8') as fp:
                fp.write(
                    "[Settings]\n"
                    "# Advanced niche keys not exposed in GUI\n"
                    "fispanlow = -1.25  # inline comment test\n"
                    "fispanhigh = 1.25\n"
                    "fixedheight = True\n"
                    "anotfile = /tmp/my_annotations.csv\n"
                    "bokehendtime = now\n"
                    "always_verbose = True\n"
                    "# Keys that MUST be overridden by GUI / preset / pSysmon\n"
                    "cmin = 0.55\n"
                    "trigon = 9.9\n"
                    "outputpath = /should/be/overridden\n"
                    "nsta = 99\n"
                )

            preset_path = os.path.join(tmpdir, 'preset.json')
            save_trigger_preset(preset_path, {
                'trigon': 4.2,
                'trigoff': 2.1,
                'kurtmax': 65.0,
                'samprate': 100.0,
                'fmin': 1.5,
                'fmax': 12.0,
            })

            gui_prefs = {
                'title': 'Precedence Test',
                'groupname': 'prec',
                'cmin': 0.78,            # overrides base_cfg (0.55)
                'trigon': 3.3,           # overridden by preset (4.2)
                'nstac': 10,             # exceeds nsta=2 -> must clamp to 2!
                'ncor': 5,               # exceeds nsta=2 -> must clamp to 2!
                'teleok': 4,             # exceeds nsta=2 -> must clamp to 2!
                'printsta': 7,           # exceeds nsta-1=1 -> must clamp to 1!
                'filomin': 0.5,          # below fmin=1.5 -> must clamp to 1.5!
                'fiupmax': 25.0,         # above fmax=12.0 -> must clamp to 12.0!
                'station_offsets': '0,0.2,0.5',  # 3 != nsta=2 -> resets to '0'
                'verbose': True,         # must NOT clobber always_verbose=True from base_cfg
            }

            chan_meta = {
                'nsta': 2,
                'station': ['S1', 'S2'],
                'channel': ['EHZ', 'EHZ'],
                'network': ['XX', 'XX'],
                'location': ['', ''],
                'stalats': [47.1, 47.2],
                'stalons': [11.1, 11.2],
            }

            runs_dir = os.path.join(tmpdir, 'runs')  # intentionally NO trailing slash
            h5_path = os.path.join(tmpdir, 'h5', 'prec.h5')
            cfg_path = os.path.join(tmpdir, 'redpy_settings.cfg')

            out_cfg, written = write_redpy_config(
                pref_source=gui_prefs,
                cfg_path=cfg_path,
                h5_path=h5_path,
                runs_dir=runs_dir,
                groupname='prec',
                channel_meta=chan_meta,
                base_config_file=base_cfg,
                trigger_preset_file=preset_path,
            )

            # Level 2 niche keys preserved
            self.assertAlmostEqual(written['fispanlow'], -1.25)
            self.assertAlmostEqual(written['fispanhigh'], 1.25)
            self.assertTrue(written['fixedheight'])
            self.assertEqual(written['anotfile'], '/tmp/my_annotations.csv')
            self.assertEqual(written['bokehendtime'], 'now')
            self.assertTrue(written['always_verbose'])

            # Level 3 GUI overrides Level 2
            self.assertAlmostEqual(written['cmin'], 0.78)

            # Level 4 Preset overrides Level 3
            self.assertAlmostEqual(written['trigon'], 4.2)
            self.assertAlmostEqual(written['trigoff'], 2.1)
            self.assertAlmostEqual(written['kurtmax'], 65.0)

            # Level 5 pSysmon authoritative paths & trailing os.sep
            self.assertTrue(written['outputpath'].endswith(os.sep))
            self.assertEqual(written['nsta'], 2)
            self.assertEqual(written['station'], 'S1,S2')

            # Invariant clamping
            self.assertEqual(written['nstac'], 2)
            self.assertEqual(written['ncor'], 2)
            self.assertEqual(written['teleok'], 2)
            self.assertEqual(written['printsta'], 1)
            self.assertAlmostEqual(written['filomin'], 1.5)
            self.assertAlmostEqual(written['fiupmax'], 12.0)
            self.assertEqual(written['offset'], '0')

            # Verify upstream redpy.Config parses the generated file cleanly!
            rcfg = Config(out_cfg)
            self.assertEqual(rcfg.get('nsta'), 2)
            self.assertEqual(rcfg.get('output_folder'), os.path.join(os.path.abspath(runs_dir), 'prec'))
            self.assertAlmostEqual(rcfg.get('fispanlow'), -1.25)

    # ------------------------------------------------------------------
    # Test 04: Trigger Plugin Exact Parity, MaskedArrays & Preset I/O
    # ------------------------------------------------------------------
    def test_04_trigger_plugin_exact_parity_and_masked_arrays(self):
        import psysmon
        import psysmon_redpy.plugins_redpy_trigger as trig_mod
        from psysmon_redpy.redpy_utils import load_trigger_preset, save_trigger_preset
        from redpy.correlation import _calculate_fi as redpy_calc_fi

        t0 = UTCDateTime('2025-01-01T00:00:00')
        st = _build_synthetic_stream(
            t0=t0,
            duration=180.0,
            sr=100.0,
            stations=('STA1', 'STA2', 'STA3'),
            family1_offsets=(40.0,),
            spike_offsets=(90.0,),
            tele_offsets=(135.0,),
            noise_std=1.2,
            seed=101,
        )

        # 1. Exact numerical parity of Frequency Index (np.abs(np.real(rfft)))
        from scipy.fft import rfft as sp_rfft
        winlen = 256
        samprate = 100.0
        sample_win = st[0].data[4000:4000 + winlen].copy()
        plugin_fi, plugin_fft = trig_mod._calculate_fi_redpy(
            sample_win, winlen, samprate, 1.0, 2.5, 5.0, 10.0
        )
        cfg_map = {
            'winlen': winlen, 'samprate': samprate,
            'filomin': 1.0, 'filomax': 2.5, 'fiupmin': 5.0, 'fiupmax': 10.0,
        }
        fake_det = SimpleNamespace(get=lambda k: cfg_map[k])
        redpy_fi = redpy_calc_fi(fake_det, sp_rfft(sample_win))
        self.assertAlmostEqual(plugin_fi, float(redpy_fi), places=12)

        # 2. Network triggers & QC classification (accept, junk, tele)
        params = {
            'apply_redpy_bandpass': True,
            'samprate': 100.0,
            'fmin': 1.0,
            'fmax': 10.0,
            'trigalg': 'classicstalta',
            'swin': 0.5,
            'lwin': 5.0,
            'trigon': 2.5,
            'trigoff': 1.5,
            'nstac': 2,
            'winlen_sec': 2.56,
            'show_qc_classification': True,
            'kurtwin': 4.0,
            'kurtmax': 40.0,
            'kurtfmax': 150.0,
            'oratiomax': 0.25,
            'filomin': 1.0,
            'filomax': 2.5,
            'fiupmin': 5.0,
            'fiupmax': 10.0,
            'telefi': -1.0,
            'teleok': 2,
            'enforce_edge_margin': True,
        }
        res = trig_mod.compute_network_triggers_and_qc(st, params)
        statuses = {tr['status'] for tr in res['network_triggers']}
        self.assertIn('accept', statuses, f"Expected accepted local event, got {res['network_triggers']}")
        self.assertTrue(
            ('junk' in statuses) or ('both' in statuses),
            f"Expected junk spike classification, got {res['network_triggers']}",
        )
        self.assertTrue(
            ('tele' in statuses) or ('both' in statuses),
            f"Expected teleseism classification, got {res['network_triggers']}",
        )

        # 3. MaskedArray gap resilience
        st_masked = st.copy()
        arr = np.ma.array(st_masked[0].data.copy(), mask=False)
        arr.mask[1000:1200] = True
        st_masked[0].data = arr
        res_masked = trig_mod.compute_network_triggers_and_qc(st_masked, params)
        self.assertGreaterEqual(len(res_masked['network_triggers']), 1)

        # 4. Min-max plot decimation preserves extrema & bounds output size
        big_t = np.linspace(0.0, 1000.0, 250000)
        big_v = np.sin(big_t)
        big_v[123456] = 99.5
        big_v[200001] = -42.5
        dec_t, dec_v = trig_mod.decimate_minmax_for_plot(big_t, big_v, max_points=10000)
        self.assertLessEqual(len(dec_t), 10000)
        self.assertAlmostEqual(float(np.max(dec_v)), 99.5)
        self.assertAlmostEqual(float(np.min(dec_v)), -42.5)

        # 5. Identical replicated-trace warning detector
        dup_st = Stream([st[0].copy(), st[0].copy()])
        dup_st[1].stats.station = 'STA_DUP'
        dups = trig_mod._detect_duplicate_traces(dup_st)
        self.assertEqual(len(dups), 1)

        # 6. Exact camelCase plotStation signature & TraceDisplay shortcuts (Ctrl+R / Alt+R)
        if psysmon.wx_available:
            import wx
            import psysmon.core.packageSystem as pkg_sys

            sig = inspect.signature(trig_mod.RedpyTriggerView.plotStation)
            self.assertEqual(
                list(sig.parameters.keys()),
                ['self', 'displayManager', 'dataManager', 'station'],
            )

            plugin = trig_mod.RedpyTriggerView()
            self.assertEqual(plugin.accelerator_string, 'CTRL+R')
            self.assertEqual(plugin.pref_accelerator_string, 'ALT+R')

            # Verify wx.AcceleratorEntry parses CTRL+R / ALT+R without Shift (lowercase 'r')
            view_entry = wx.AcceleratorEntry()
            self.assertTrue(view_entry.FromString(plugin.accelerator_string))
            self.assertEqual(view_entry.GetFlags(), wx.ACCEL_CTRL)
            self.assertEqual(view_entry.GetFlags() & wx.ACCEL_SHIFT, 0)
            self.assertEqual(view_entry.GetKeyCode(), ord('R'))

            pref_entry = wx.AcceleratorEntry()
            self.assertTrue(pref_entry.FromString(plugin.pref_accelerator_string))
            self.assertEqual(pref_entry.GetFlags(), wx.ACCEL_ALT)
            self.assertEqual(pref_entry.GetFlags() & wx.ACCEL_SHIFT, 0)
            self.assertEqual(pref_entry.GetKeyCode(), ord('R'))

            # Cross-package conflict audit across core pSysmon + external packages
            pkg_dirs = [
                os.path.join(os.path.dirname(psysmon.__file__), 'packages'),
                '/home/db/Software/psysmon',
            ]
            pkg_mgr = pkg_sys.PackageManager(parent=None, packageDirectories=pkg_dirs)
            pkg_mgr.scan4Package()
            claimed = {'CTRL+R', 'ALT+R'}
            for cls in pkg_mgr.plugins.get('TraceDisplay', []):
                if cls.__name__ == 'RedpyTriggerView':
                    continue
                inst = cls()
                for attr in ('accelerator_string', 'pref_accelerator_string'):
                    val = getattr(inst, attr, None)
                    if val:
                        self.assertNotIn(
                            val.strip().upper(),
                            claimed,
                            f"Shortcut conflict with {cls.__name__}.{attr}={val!r}",
                        )
                for sc_name, sc in (getattr(inst, 'shortcuts', None) or {}).items():
                    val = sc.get('accelerator_string') if isinstance(sc, dict) else None
                    if val:
                        self.assertNotIn(
                            val.strip().upper(),
                            claimed,
                            f"Shortcut conflict with {cls.__name__}.shortcuts[{sc_name!r}]={val!r}",
                        )

        # 7. JSON preset save / load round-trip
        with tempfile.TemporaryDirectory() as tmpdir:
            pfile = os.path.join(tmpdir, 'test_preset.json')
            save_trigger_preset(pfile, params)
            loaded = load_trigger_preset(pfile)
            self.assertEqual(loaded['trigalg'], 'classicstalta')
            self.assertAlmostEqual(loaded['swin'], 0.5)
            self.assertAlmostEqual(loaded['winlen_sec'], 2.56)
            self.assertNotIn('apply_redpy_bandpass', loaded)

    # ------------------------------------------------------------------
    # Test 05: Backfill TimeWindowLooper, Checkpoints & ResultBag CSVs
    # ------------------------------------------------------------------
    def test_05_backfill_time_window_looper_and_checkpoints(self):
        from psysmon_redpy.redpy_detector import RedpyDetectorNode

        with tempfile.TemporaryDirectory() as tmpdir:
            stations = ('STA1', 'STA2', 'STA3')
            project = _make_mock_project(
                [('STA1', '00', 47.1, 11.1), ('STA2', '00', 47.2, 11.2), ('STA3', '00', 47.3, 11.3)],
                data_dir=tmpdir,
            )
            channels = _make_mock_channels(stations)

            node = RedpyDetectorNode(project=project)
            _configure_fast_detector_node(
                node,
                groupname='bf_test',
                checkpoint_outputs_every_n_windows=1,
            )

            log_handler = _ListLogHandler()
            prev_level = node.logger.level
            node.logger.setLevel(logging.INFO)
            node.logger.addHandler(log_handler)
            try:
                node.initialize()

                # Window 1 (3 repeating events) & Window 2 (3 repeating events)
                t0 = UTCDateTime('2025-02-01T00:00:00')
                t1 = t0 + 600.0
                t2 = t1 + 600.0

                st1 = _build_synthetic_stream(
                    t0 - 30.0, duration=660.0, stations=stations,
                    family1_offsets=(120.0, 280.0, 460.0), seed=11,
                )
                st2 = _build_synthetic_stream(
                    t1 - 30.0, duration=660.0, stations=stations,
                    family1_offsets=(120.0, 280.0, 460.0), seed=12,
                )

                node.execute(stream=st1, process_limits=(t0, t1), channels=channels, output_dir=tmpdir)
                # Checkpoint after window 1 should have created catalog / overview!
                run_dir = os.path.join(tmpdir, 'redpy', 'runs', 'bf_test')
                self.assertTrue(os.path.isfile(os.path.join(run_dir, 'overview.html')))

                node.execute(stream=st2, process_limits=(t1, t2), channels=channels, output_dir=tmpdir)
                node.cleanup()

                # Verify HDF5, HTML, catalog.txt, PNGs, and ResultBag TableResults
                h5_file = os.path.join(tmpdir, 'redpy', 'h5', 'bf_test.h5')
                self.assertTrue(os.path.isfile(h5_file))
                self.assertTrue(os.path.isfile(os.path.join(run_dir, 'catalog.txt')))
                self.assertTrue(os.path.isfile(os.path.join(run_dir, 'overview.html')))

                # Verify structured per-window progress logs
                joined_logs = '\n'.join(log_handler.messages)
                self.assertIn('[REDPy]', joined_logs)
                self.assertIn('window 1', joined_logs)
                self.assertIn('window 2', joined_logs)

                # Verify ResultBag populated and saves clean CSVs
                res_names = [r.name for r in node.result_bag.results]
                self.assertIn('redpy_repeaters', res_names)
                self.assertIn('redpy_families', res_names)
                for res in node.result_bag.results:
                    res.base_output_dir = tmpdir
                    res.save()
                    saved_path = os.path.join(res.output_dir, res.filename)
                    self.assertTrue(os.path.isfile(saved_path))
                    self.assertGreater(os.path.getsize(saved_path), 0)
            finally:
                node.logger.removeHandler(log_handler)
                node.logger.setLevel(prev_level)

    # ------------------------------------------------------------------
    # Test 06: skip_redpy_filter, 400 Hz -> 100 Hz Decimation & Missing Station
    # ------------------------------------------------------------------
    def test_06_skip_redpy_filter_decimation_and_missing_station(self):
        from psysmon_redpy.redpy_detector import RedpyDetectorNode
        from redpy.detector import Detector

        with tempfile.TemporaryDirectory() as tmpdir:
            stations = ('STA1', 'STA2', 'STA3')
            project = _make_mock_project(
                [('STA1', '00', 47.1, 11.1), ('STA2', '00', 47.2, 11.2), ('STA3', '00', 47.3, 11.3)],
                data_dir=tmpdir,
            )
            channels = _make_mock_channels(stations)

            node = RedpyDetectorNode(project=project)
            _configure_fast_detector_node(
                node,
                groupname='decim_test',
                skip_redpy_filter=True,
                samprate=100.0,
                nstac=2,
                ncor=2,
                generate_outputs=False,
            )

            t0 = UTCDateTime('2025-03-01T00:00:00')
            t1 = t0 + 600.0
            # Build 400 Hz pre-filtered stream with STA3 completely absent (outage!)
            st_400 = _build_synthetic_stream(
                t0 - 30.0,
                duration=660.0,
                sr=400.0,
                stations=('STA1', 'STA2'),
                family1_offsets=(120.0, 260.0, 420.0),
                seed=21,
            )
            st_400.filter('bandpass', freqmin=1.0, freqmax=10.0, corners=4, zerophase=False)

            node.initialize()
            node.execute(stream=st_400, process_limits=(t0, t1), channels=channels, output_dir=tmpdir)
            node.cleanup()

            cfg_path = os.path.join(tmpdir, 'redpy', 'redpy_settings.cfg')
            det = Detector(configfile=cfg_path, verbose=False, opened=True)
            try:
                self.assertEqual(det.get('nsta'), 3)
                self.assertGreaterEqual(len(det), 1, "Expected >=1 repeating family after 400->100 Hz decimation + missing STA3")
                self.assertGreaterEqual(len(det.get('rtable')), 2)
            finally:
                det.close()

    # ------------------------------------------------------------------
    # Test 07: Adapter deepcopy During Detector.expand()
    # ------------------------------------------------------------------
    def test_07_adapter_deepcopy_during_detector_expand(self):
        from psysmon_redpy.redpy_adapter import create_psysmon_waveform_adapter, redpy_runtime_context
        from psysmon_redpy.redpy_utils import write_redpy_config
        from redpy.detector import Detector

        with tempfile.TemporaryDirectory() as tmpdir:
            chan_meta = {
                'nsta': 2,
                'station': ['S1', 'S2'],
                'channel': ['EHZ', 'EHZ'],
                'network': ['XX', 'XX'],
                'location': ['00', '00'],
                'stalats': [47.1, 47.2],
                'stalons': [11.1, 11.2],
            }
            cfg1, _ = write_redpy_config(
                pref_source={'groupname': 'exp1', 'winlen_sec': 2.56, 'samprate': 100.0, 'max_famlen': 2000},
                cfg_path=os.path.join(tmpdir, 'c1.cfg'),
                h5_path=os.path.join(tmpdir, 'h5', 'exp1.h5'),
                runs_dir=os.path.join(tmpdir, 'runs'),
                groupname='exp1',
                channel_meta=chan_meta,
            )

            chan_meta_3 = {
                'nsta': 3,
                'station': ['S1', 'S2', 'S3'],
                'channel': ['EHZ', 'EHZ', 'EHZ'],
                'network': ['XX', 'XX', 'XX'],
                'location': ['00', '00', '00'],
                'stalats': [47.1, 47.2, 47.3],
                'stalons': [11.1, 11.2, 11.3],
            }
            cfg2, _ = write_redpy_config(
                pref_source={'groupname': 'exp2', 'winlen_sec': 2.56, 'samprate': 100.0, 'max_famlen': 4000},
                cfg_path=os.path.join(tmpdir, 'c2.cfg'),
                h5_path=os.path.join(tmpdir, 'h5', 'exp2.h5'),
                runs_dir=os.path.join(tmpdir, 'runs'),
                groupname='exp2',
                channel_meta=chan_meta_3,
            )

            t0 = UTCDateTime('2025-04-01T00:00:00')
            st = _build_synthetic_stream(t0, duration=300.0, stations=('S1', 'S2'), seed=31)

            with redpy_runtime_context():
                det = Detector(configfile=cfg1, verbose=False, opened=False)
                det.initialize(overwrite=True)
                try:
                    adapter = create_psysmon_waveform_adapter(det, stream=st)
                    det.waveforms = adapter

                    # Verify custom __deepcopy__ keeps shallow stream reference and does not crash
                    adapter_copy = copy.deepcopy(adapter)
                    self.assertIs(adapter_copy.stream, adapter.stream)

                    # Exercise upstream Detector.expand(Config(cfg2)) which invokes deepcopy(self)!
                    from redpy.config import Config
                    det.expand(Config(cfg2), update_outputs=False)
                    self.assertTrue(os.path.isfile(os.path.join(tmpdir, 'h5', 'exp2.h5')))
                finally:
                    det.close()

    # ------------------------------------------------------------------
    # Test 08: Chunked-Mode Guard, Dual-Looper Buffers & 0-Event Cleanup
    # ------------------------------------------------------------------
    def test_08_chunked_mode_guard_and_dual_looper_buffers(self):
        from psysmon_redpy.redpy_detector import RedpyDetectorNode

        node = RedpyDetectorNode()
        node.pref_manager.set_value('winlen_sec', 10.24)
        node.pref_manager.set_value('samprate', 100.0)
        node.pref_manager.set_value('lwin', 8.0)
        node.pref_manager.set_value('station_offsets', '0,1.5,3.0')

        # Under TimeWindowLooper parent
        node.parent = SimpleNamespace(
            name='TimeWindowLooper',
            name_slug='time_window_looper',
            pref_manager=SimpleNamespace(get_value=lambda k: True if k == 'chunked' else 0.0),
        )
        tw_pre = node.pre_stream_length
        tw_post = node.post_stream_length
        self.assertAlmostEqual(tw_pre, 30.72 + 15.36 + 5.0, places=2)
        self.assertAlmostEqual(tw_post, 30.72 + 3.0 + 5.0, places=2)

        # Under EventLooper parent (catfill needs wider 4*atrig / 5*atrig + maxdt buffers)
        node.parent = SimpleNamespace(name='EventLooper', name_slug='event_looper')
        ev_pre = node.pre_stream_length
        ev_post = node.post_stream_length
        self.assertGreater(ev_pre, tw_pre)
        self.assertGreater(ev_post, tw_post)
        self.assertAlmostEqual(ev_pre, 4.0 * 30.72 + 5.0, places=2)
        self.assertAlmostEqual(ev_post, 5.0 * 30.72 + 3.0 + 5.0, places=2)

        # Verify chunked-mode rejection
        with tempfile.TemporaryDirectory() as tmpdir:
            node.parent = SimpleNamespace(
                name='TimeWindowLooper',
                name_slug='time_window_looper',
                pref_manager=SimpleNamespace(get_value=lambda k: True if k == 'chunked' else 10.0),
            )
            handler = _ListLogHandler()
            node.logger.addHandler(handler)
            try:
                node.initialize()
                t0 = UTCDateTime('2025-05-01T00:00:00')
                st = _build_synthetic_stream(t0, duration=120.0, stations=('STA1',), seed=41)
                node.execute(stream=st, process_limits=(t0, t0 + 120.0), output_dir=tmpdir)
                self.assertTrue(node._chunked_aborted)
                self.assertIsNone(node._detector)
                self.assertIn('chunked', '\n'.join(handler.messages).lower())
                # 0-event / aborted cleanup must no-op cleanly without error
                node.cleanup()
            finally:
                node.logger.removeHandler(handler)

    # ------------------------------------------------------------------
    # Test 09: EventLooper catfill Mode (force_trigger=True & False)
    # ------------------------------------------------------------------
    def test_09_event_looper_catfill_mode(self):
        from psysmon_redpy.redpy_detector import RedpyDetectorNode
        from redpy.detector import Detector

        stations = ('STA1', 'STA2', 'STA3')
        channels = _make_mock_channels(stations)
        t0 = UTCDateTime('2025-06-01T00:00:00')
        ev_offsets = (100.0, 260.0, 420.0)
        full_st = _build_synthetic_stream(
            t0, duration=600.0, stations=stations, family1_offsets=ev_offsets, seed=51
        )

        for force_flag in (True, False):
            with tempfile.TemporaryDirectory() as tmpdir:
                project = _make_mock_project(
                    [('STA1', '00', 47.1, 11.1), ('STA2', '00', 47.2, 11.2), ('STA3', '00', 47.3, 11.3)],
                    data_dir=tmpdir,
                )
                node = RedpyDetectorNode(project=project)
                node.parent = SimpleNamespace(name='EventLooper', name_slug='event_looper')
                _configure_fast_detector_node(
                    node,
                    groupname=f'cat_{force_flag}',
                    force_trigger=force_flag,
                    generate_outputs=False,
                )

                node.initialize()
                for ev_off in ev_offsets:
                    ev_t = t0 + ev_off
                    ev_obj = SimpleNamespace(start_time=ev_t, end_time=ev_t + 3.0)
                    ev_st = full_st.slice(ev_t - 45.0, ev_t + 55.0).copy()
                    node.execute(
                        stream=ev_st,
                        process_limits=(ev_t, ev_t + 3.0),
                        event=ev_obj,
                        channels=channels,
                        output_dir=tmpdir,
                    )
                node.cleanup()

                cfg_path = os.path.join(tmpdir, 'redpy', 'redpy_settings.cfg')
                det = Detector(configfile=cfg_path, verbose=False, opened=True)
                try:
                    self.assertGreaterEqual(
                        len(det), 1,
                        f"EventLooper catfill (force_trigger={force_flag}) failed to form family",
                    )
                    self.assertGreaterEqual(len(det.get('rtable')), 2)
                finally:
                    det.close()

    # ------------------------------------------------------------------
    # Test 10: resume_existing HDF5 & Out-of-Order ptime Warning
    # ------------------------------------------------------------------
    def test_10_resume_existing_h5_and_out_of_order_warning(self):
        from psysmon_redpy.redpy_detector import RedpyDetectorNode
        from redpy.detector import Detector

        with tempfile.TemporaryDirectory() as tmpdir:
            stations = ('STA1', 'STA2', 'STA3')
            project = _make_mock_project(
                [('STA1', '00', 47.1, 11.1), ('STA2', '00', 47.2, 11.2), ('STA3', '00', 47.3, 11.3)],
                data_dir=tmpdir,
            )
            channels = _make_mock_channels(stations)

            t0 = UTCDateTime('2025-07-01T01:00:00')
            t1 = t0 + 600.0
            t2 = t1 + 600.0

            # Run 1: initialize_new on [t0, t1]
            node1 = RedpyDetectorNode(project=project)
            _configure_fast_detector_node(node1, groupname='res_test', generate_outputs=False)
            node1.initialize()
            st1 = _build_synthetic_stream(
                t0 - 30.0, duration=660.0, stations=stations,
                family1_offsets=(120.0, 280.0, 440.0), seed=61,
            )
            node1.execute(stream=st1, process_limits=(t0, t1), channels=channels, output_dir=tmpdir)
            node1.cleanup()

            cfg_path = os.path.join(tmpdir, 'redpy', 'redpy_settings.cfg')
            det = Detector(configfile=cfg_path, verbose=False, opened=True)
            n_rep_after_1 = len(det.get('rtable'))
            det.close()
            self.assertGreaterEqual(n_rep_after_1, 2)

            # Run 2a: Check out-of-order ptime warning when feeding an earlier window
            node_warn = RedpyDetectorNode(project=project)
            _configure_fast_detector_node(
                node_warn,
                groupname='res_test',
                run_mode='resume_existing',
                existing_redpy_dir=tmpdir,
                generate_outputs=False,
                expire_orphans='false',
            )
            handler = _ListLogHandler()
            node_warn.logger.addHandler(handler)
            try:
                node_warn.initialize()
                t_early = t0 - 600.0
                st_early = _build_synthetic_stream(t_early - 30.0, duration=660.0, stations=stations, seed=62)
                node_warn.execute(stream=st_early, process_limits=(t_early, t0), channels=channels, output_dir=tmpdir)
                node_warn.cleanup()
                self.assertIn('ptime', '\n'.join(handler.messages).lower())
            finally:
                node_warn.logger.removeHandler(handler)

            # Run 2b: Chronological resume on [t1, t2] appends new repeaters without overwriting
            node2 = RedpyDetectorNode(project=project)
            _configure_fast_detector_node(
                node2,
                groupname='res_test',
                run_mode='resume_existing',
                existing_redpy_dir=tmpdir,
                generate_outputs=False,
            )
            node2.initialize()
            st2 = _build_synthetic_stream(
                t1 - 30.0, duration=660.0, stations=stations,
                family1_offsets=(120.0, 280.0, 440.0), seed=63,
            )
            node2.execute(stream=st2, process_limits=(t1, t2), channels=channels, output_dir=tmpdir)
            node2.cleanup()

            det2 = Detector(configfile=cfg_path, verbose=False, opened=True)
            try:
                self.assertGreater(len(det2.get('rtable')), n_rep_after_1)
            finally:
                det2.close()

    # ------------------------------------------------------------------
    # Test 11: RedpyOutputNode Reports (.npy), PDFs, Junk Plots & Zero Leaks
    # ------------------------------------------------------------------
    def test_11_output_node_reports_pdfs_and_junk(self):
        import matplotlib.pyplot as plt
        from psysmon_redpy.redpy_detector import RedpyDetectorNode
        from psysmon_redpy.redpy_output import RedpyOutputNode, parse_family_list

        self.assertEqual(parse_family_list('0, 2, 4-6', 10), [0, 2, 4, 5, 6])
        self.assertEqual(parse_family_list('all', 3), [0, 1, 2])

        with tempfile.TemporaryDirectory() as tmpdir:
            stations = ('STA1', 'STA2', 'STA3')
            project = _make_mock_project(
                [('STA1', '00', 47.1, 11.1), ('STA2', '00', 47.2, 11.2), ('STA3', '00', 47.3, 11.3)],
                data_dir=tmpdir,
            )
            channels = _make_mock_channels(stations)

            # Populate HDF5 with 1 family AND 1 junk spike
            det_node = RedpyDetectorNode(project=project)
            _configure_fast_detector_node(
                det_node, groupname='out_test', kurtmax=40.0, generate_outputs=False
            )
            t0 = UTCDateTime('2025-08-01T00:00:00')
            t1 = t0 + 600.0
            st = _build_synthetic_stream(
                t0 - 30.0, duration=660.0, stations=stations,
                family1_offsets=(100.0, 220.0, 340.0),
                spike_offsets=(480.0,),
                seed=71,
            )
            det_node.initialize()
            det_node.execute(stream=st, process_limits=(t0, t1), channels=channels, output_dir=tmpdir)
            det_node.cleanup()

            plt.close('all')
            out_node = RedpyOutputNode(project=project)
            out_node.pref_manager.set_value('redpy_dir', tmpdir)
            out_node.pref_manager.set_value('run_force_plot', True)
            out_node.pref_manager.set_value('plotall', True)
            out_node.pref_manager.set_value('create_reports', True)
            out_node.pref_manager.set_value('report_families', 'all')
            out_node.pref_manager.set_value('report_ordered', True)
            out_node.pref_manager.set_value('matrixtofile', True)
            out_node.pref_manager.set_value('create_pdf_overview', True)
            out_node.pref_manager.set_value('pdf_minmembers', 2)
            out_node.pref_manager.set_value('create_pdf_family', True)
            out_node.pref_manager.set_value('pdf_family_list', '0')
            out_node.pref_manager.set_value('plot_junk', True)
            out_node.pref_manager.set_value('export_result_bag', True)

            out_node.execute()

            run_dir = os.path.join(tmpdir, 'redpy', 'runs', 'out_test')
            self.assertTrue(os.path.isfile(os.path.join(run_dir, 'overview.html')))
            self.assertTrue(os.path.isfile(os.path.join(run_dir, 'overview.pdf')))
            self.assertTrue(os.path.isfile(os.path.join(run_dir, 'families', 'fam0.pdf')))
            self.assertTrue(os.path.isfile(os.path.join(run_dir, 'reports', '0-report.html')))
            # Verify .npy correlation matrix exported in reports/
            npy_files = [
                f for f in os.listdir(os.path.join(run_dir, 'reports')) if f.endswith('.npy')
            ]
            self.assertGreaterEqual(len(npy_files), 1)
            # Verify junk catalog & images
            self.assertTrue(os.path.isfile(os.path.join(run_dir, 'catalog_junk.txt')))
            # Verify zero leaked Matplotlib figures
            self.assertEqual(len(plt.get_fignums()), 0)

    # ------------------------------------------------------------------
    # Test 12: RedpyCatalogManageNode (NumPy 2.4 np.in1d, Dry-Run, Compare)
    # ------------------------------------------------------------------
    def test_12_catalog_manage_node_numpy24_and_compare(self):
        from psysmon_redpy.redpy_detector import RedpyDetectorNode
        from psysmon_redpy.redpy_manage import RedpyCatalogManageNode
        from redpy.detector import Detector

        with tempfile.TemporaryDirectory() as tmpdir:
            stations = ('STA1', 'STA2', 'STA3')
            project = _make_mock_project(
                [('STA1', '00', 47.1, 11.1), ('STA2', '00', 47.2, 11.2), ('STA3', '00', 47.3, 11.3)],
                data_dir=tmpdir,
            )
            channels = _make_mock_channels(stations)

            # Create 2 distinct families (fam A: 4 members, fam B: 2 members) + 1 junk spike
            det_node = RedpyDetectorNode(project=project)
            _configure_fast_detector_node(
                det_node, groupname='mgt_test', kurtmax=40.0, generate_outputs=False
            )
            t0 = UTCDateTime('2025-09-01T00:00:00')
            t1 = t0 + 600.0
            st = _build_synthetic_stream(
                t0 - 30.0,
                duration=660.0,
                stations=stations,
                family2_offsets=(80.0, 160.0),
                family1_offsets=(240.0, 320.0, 400.0, 480.0),
                spike_offsets=(545.0,),
                seed=81,
            )
            det_node.initialize()
            det_node.execute(stream=st, process_limits=(t0, t1), channels=channels, output_dir=tmpdir)
            det_node.cleanup()

            cfg_path = os.path.join(tmpdir, 'redpy', 'redpy_settings.cfg')
            det = Detector(configfile=cfg_path, verbose=False, opened=True)
            try:
                n_fams_init = len(det)
                n_junk_init = len(det.get('jtable'))
            finally:
                det.close()
            self.assertEqual(n_fams_init, 2, f"Expected 2 distinct families, got {n_fams_init}")
            self.assertGreaterEqual(n_junk_init, 1)

            # 1. Safe default: listonly=True dry-run must NOT mutate HDF5!
            mgt_dry = RedpyCatalogManageNode(project=project)
            self.assertTrue(mgt_dry.pref_manager.get_value('listonly'))
            mgt_dry.pref_manager.set_value('redpy_dir', tmpdir)
            mgt_dry.pref_manager.set_value('remove_small_families', True)
            mgt_dry.pref_manager.set_value('minmembers', 3)
            mgt_dry.pref_manager.set_value('regenerate_outputs', False)
            mgt_dry.execute()

            det = Detector(configfile=cfg_path, verbose=False, opened=True)
            try:
                self.assertEqual(len(det), 2, "listonly=True dry-run unexpectedly deleted families!")
            finally:
                det.close()

            # 2. CSV catalog comparison -> writes <looper_dir>/redpy/matches.csv
            cmp_csv = os.path.join(tmpdir, 'external_cat.csv')
            with open(cmp_csv, 'w', encoding='utf-8') as fp:
                fp.write('Time\n')
                fp.write(f'{(t0 + 80.0).isoformat()}\n')
                fp.write(f'{(t0 + 240.0).isoformat()}\n')

            mgt_cmp = RedpyCatalogManageNode(project=project)
            mgt_cmp.pref_manager.set_value('redpy_dir', tmpdir)
            mgt_cmp.pref_manager.set_value('compare_source', 'csv_file')
            mgt_cmp.pref_manager.set_value('compare_csv_file', cmp_csv)
            mgt_cmp.pref_manager.set_value('regenerate_outputs', False)
            mgt_cmp.execute()
            self.assertTrue(os.path.isfile(os.path.join(tmpdir, 'redpy', 'matches.csv')))

            # 3. Actual pruning (listonly=False) + clear_junk=True (exercises NumPy 2.4 np.in1d shim!)
            mgt_prune = RedpyCatalogManageNode(project=project)
            mgt_prune.pref_manager.set_value('redpy_dir', tmpdir)
            mgt_prune.pref_manager.set_value('remove_small_families', True)
            mgt_prune.pref_manager.set_value('minmembers', 3)
            mgt_prune.pref_manager.set_value('listonly', False)
            mgt_prune.pref_manager.set_value('clear_junk', True)
            mgt_prune.pref_manager.set_value('regenerate_outputs', False)
            mgt_prune.execute()

            det = Detector(configfile=cfg_path, verbose=False, opened=True)
            try:
                self.assertEqual(len(det), 1, "Small 2-member family should have been pruned")
                self.assertEqual(len(det.get('jtable')), 0, "Junk table should be empty")
            finally:
                det.close()

            # 4. Explicit removal of remaining family 0 (directly hits redpy/detector.py:1026 np.in1d!)
            mgt_rem = RedpyCatalogManageNode(project=project)
            mgt_rem.pref_manager.set_value('redpy_dir', tmpdir)
            mgt_rem.pref_manager.set_value('remove_families', '0')
            mgt_rem.pref_manager.set_value('regenerate_outputs', False)
            mgt_rem.execute()

            det = Detector(configfile=cfg_path, verbose=False, opened=True)
            try:
                self.assertEqual(len(det), 0)
                self.assertGreaterEqual(len(det.get('dtable')), 1)
            finally:
                det.close()

    # ------------------------------------------------------------------
    # Test 13: SQL EventCatalog Bulk Export, Zero-Padded Tags & Guard
    # ------------------------------------------------------------------
    def test_13_sql_event_catalog_bulk_export_tags_and_guard(self):
        from sqlalchemy import Column, Integer, create_engine
        from sqlalchemy.orm import declarative_base, sessionmaker

        import psysmon.packages.event as event_pkg
        import psysmon.packages.event.core as event_core
        from psysmon_redpy.redpy_utils import export_to_psysmon_event_catalog, load_psysmon_event_times

        # Build an in-memory SQLite replica of pSysmon's REAL event tables
        Base = declarative_base()

        class GeomRecStreamStub(Base):
            __tablename__ = 'geom_rec_stream'
            id = Column(Integer, primary_key=True, autoincrement=True)

        tables = event_pkg.databaseFactory(Base)
        engine = create_engine('sqlite:///:memory:')
        Base.metadata.create_all(engine)
        Session = sessionmaker(bind=engine)

        db_tables = {t.__tablename__: t for t in tables}
        sql_project = SimpleNamespace(
            dbTables=db_tables,
            getDbSession=lambda: Session(),
            activeUser=SimpleNamespace(agency_uri='test.agency', author_uri='tester'),
        )

        # Build a lightweight mock Detector with 12 families (so fam_00001 AND fam_00010 exist!)
        # and short window (winlen=64, samprate=100 -> 0.64s < 1.0s to prove >=1.01s floor!)
        import matplotlib.dates as mdates

        base_t = UTCDateTime('2025-10-01T00:00:00')
        n_fams = 12
        n_rep = n_fams * 2  # 2 repeaters per family = 24 repeaters
        rtimes_mpl = np.array([mdates.date2num((base_t + i * 30.0).datetime) for i in range(n_rep)])
        win_starts = np.zeros(n_rep, dtype=np.float64)
        r_ids = np.arange(1, n_rep + 1, dtype=np.int64)
        fi_arr = np.full((n_rep, 2), 0.35, dtype=np.float64)
        amp_arr = np.full((n_rep, 2), 120.0, dtype=np.float64)

        class _FakeTable:
            def __init__(self, n):
                self._n = n
            def __len__(self):
                return self._n

        class _FakeDetector:
            def __len__(self):
                return n_fams
            def get(self, key, col=None, row=None):
                if key == 'groupname':
                    return 'sqlgrp'
                if key == 'title':
                    return 'SQL Test'
                if key == 'samprate':
                    return 100.0
                if key == 'winlen':
                    return 64  # 0.64 s -> exporter MUST clamp duration to >= 1.01 s!
                if key == 'printsta':
                    return 0
                if key == 'ptrig':
                    return 0.96
                if key == 'rtable':
                    if col is None:
                        return _FakeTable(n_rep)
                    return {
                        'startTimeMPL': rtimes_mpl,
                        'windowStart': win_starts,
                        'id': r_ids,
                        'FI': fi_arr,
                        'windowAmp': amp_arr,
                    }[col]
                if key == 'ftable' and col == 'core':
                    return int(row * 2)
                if key == 'otable':
                    return _FakeTable(0)
                raise KeyError((key, col))
            def get_members(self, fnum):
                return np.array([fnum * 2, fnum * 2 + 1], dtype=np.int64)

        fake_det = _FakeDetector()

        # 1. Initial bulk export into dedicated catalog 'redpy_sqlgrp'
        n_written = export_to_psysmon_event_catalog(
            fake_det, sql_project, catalog_name='', export_mode='replace_catalog'
        )
        self.assertEqual(n_written, 24)

        # 2. Reload via pSysmon Library with EventLooper's min_event_length=1 AND tag='fam_00001'
        lib = event_core.Library('test_lib')
        lib.load_catalog_from_db(sql_project, name='redpy_sqlgrp')
        cat = lib.catalogs['redpy_sqlgrp']
        cat.load_events(project=sql_project, min_event_length=1, event_tags=['fam_00001'])

        # Must return ONLY fam_00001 (2 events) and NOT fam_00010 / fam_00011!
        self.assertEqual(len(cat.events), 2)
        for ev in cat.events:
            self.assertGreaterEqual(ev.end_time - ev.start_time, 1.01 - 1e-6)
            self.assertIn('REDPy fam 1', ev.description)
            self.assertIn('fam_00001', ev.tags)
            self.assertEqual(ev.author_uri, 'redpy')

        # 3. Verify load_psysmon_event_times helper works end-to-end
        all_times = load_psysmon_event_times(sql_project, 'redpy_sqlgrp')
        self.assertEqual(len(all_times), 24)

        # 4. Verify append_new deduplicates existing public_ids
        n_appended = export_to_psysmon_event_catalog(
            fake_det, sql_project, catalog_name='redpy_sqlgrp', export_mode='append_new'
        )
        self.assertEqual(n_appended, 0)

        # 5. Verify replace_catalog refreshes cleanly on REDPy-managed catalog
        n_replaced = export_to_psysmon_event_catalog(
            fake_det, sql_project, catalog_name='redpy_sqlgrp', export_mode='replace_catalog'
        )
        self.assertEqual(n_replaced, 24)
        self.assertEqual(len(load_psysmon_event_times(sql_project, 'redpy_sqlgrp')), 24)

        # 6. Verify OVERWRITE GUARD refuses to replace a non-REDPy manual catalog!
        manual_cat = event_core.Catalog(
            name='manual_picks',
            description='Human analyst picks',
            agency_uri='test.agency',
            author_uri='human_analyst',
        )
        manual_cat.add_events([
            event_core.Event(
                start_time=base_t,
                end_time=base_t + 5.0,
                description='Manual quake',
                author_uri='human_analyst',
            )
        ])
        manual_cat.write_to_database(sql_project, bulk_insert=True)

        n_refused = export_to_psysmon_event_catalog(
            fake_det, sql_project, catalog_name='manual_picks', export_mode='replace_catalog'
        )
        self.assertEqual(n_refused, 0)
        # Confirm original manual event is completely intact!
        self.assertEqual(len(load_psysmon_event_times(sql_project, 'manual_picks')), 1)

    # ------------------------------------------------------------------
    # Test 14: Node Pickling & ProjectFileEncoder / Decoder JSON Round-Trip
    # ------------------------------------------------------------------
    def test_14_node_pickling_and_json_roundtrip(self):
        import psysmon.core.json_util as json_util
        from psysmon_redpy.redpy_detector import RedpyDetectorNode
        from psysmon_redpy.redpy_family_stack import RedpyFamilyStackNode
        from psysmon_redpy.redpy_manage import RedpyCatalogManageNode
        from psysmon_redpy.redpy_output import RedpyOutputNode

        det_node = RedpyDetectorNode()
        det_node.pref_manager.set_value('groupname', 'roundtrip_grp')
        det_node.pref_manager.set_value('cmin', 0.82)
        det_node.pref_manager.set_value('base_config_file', '/tmp/custom.cfg')
        det_node.pref_manager.set_value('checkpoint_outputs_every_n_windows', 7)

        out_node = RedpyOutputNode()
        out_node.pref_manager.set_value('report_families', '0,2-5')
        out_node.pref_manager.set_value('create_pdf_overview', True)
        out_node.pref_manager.set_value('export_family_stacks', True)
        out_node.pref_manager.set_value('export_aligned_stream', True)
        out_node.pref_manager.set_value('aligned_stream_format', 'both')

        mgt_node = RedpyCatalogManageNode()
        mgt_node.pref_manager.set_value('minmembers', 12)
        mgt_node.pref_manager.set_value('listonly', True)

        stk_node = RedpyFamilyStackNode()
        stk_node.pref_manager.set_value('family_filter', '0,2-4')
        stk_node.pref_manager.set_value('align_mode', 'per_station_3c')
        stk_node.pref_manager.set_value('align_fmin', 1.5)
        stk_node.pref_manager.set_value('align_fmax', 9.5)
        stk_node.pref_manager.set_value('export_aligned_stream', True)

        for node, checks in (
            (det_node, [('groupname', 'roundtrip_grp'), ('cmin', 0.82), ('base_config_file', '/tmp/custom.cfg'), ('checkpoint_outputs_every_n_windows', 7)]),
            (out_node, [('report_families', '0,2-5'), ('create_pdf_overview', True), ('export_family_stacks', True), ('export_aligned_stream', True), ('aligned_stream_format', 'both')]),
            (mgt_node, [('minmembers', 12), ('listonly', True)]),
            (stk_node, [('family_filter', '0,2-4'), ('align_mode', 'per_station_3c'), ('align_fmin', 1.5), ('align_fmax', 9.5), ('export_aligned_stream', True)]),
        ):
            # 1. Pickle round-trip (used by cecSubProcess.py)
            unpickled = pickle.loads(pickle.dumps(node))
            self.assertEqual(unpickled.__class__, node.__class__)
            for key, expected in checks:
                self.assertEqual(unpickled.pref_manager.get_value(key), expected)

            # 2. pSysmon CollectionFileEncoder -> CollectionFileDecoder round-trip (collection JSON save/load)
            encoded = json.dumps(node, cls=json_util.CollectionFileEncoder)
            self.assertNotIn('MISSING CONVERTER', encoded)
            decoder_cls = json_util.get_collection_decoder('1.0.0')
            decoded = json.loads(encoded, cls=decoder_cls)
            self.assertIsInstance(decoded, node.__class__)
            for key, expected in checks:
                self.assertEqual(decoded.pref_manager.get_value(key), expected)

    # ------------------------------------------------------------------
    # Test 15: RedpyTriggerViewNode Matplotlib 3.10 Annotation Safety
    # ------------------------------------------------------------------
    def test_15_viewnode_matplotlib310_annotations(self):
        import matplotlib.figure as mpl_fig
        import psysmon

        if not psysmon.wx_available:
            self.skipTest('wxPython not available')

        from psysmon_redpy.plugins_redpy_trigger import RedpyTriggerViewNode
        import psysmon.gui.view.viewnode as psy_viewnode

        # Exercise RedpyTriggerViewNode plotting and Matplotlib-3.10-safe
        # annotation methods headlessly on a genuine Matplotlib Figure/Axes
        # without requiring an X11 server or wx.Panel C++ parent!
        fig = mpl_fig.Figure()
        ax = fig.add_subplot(111)

        class _HeadlessViewNodeProxy:
            _clear_dynamic_artists = RedpyTriggerViewNode._clear_dynamic_artists
            plot = RedpyTriggerViewNode.plot
            plot_annotation_vline = RedpyTriggerViewNode.plot_annotation_vline
            plot_annotation_vspan = RedpyTriggerViewNode.plot_annotation_vspan
            clear_annotation_artist = RedpyTriggerViewNode.clear_annotation_artist
            get_annotation_artist = psy_viewnode.ViewNode.get_annotation_artist
            setYLimits = RedpyTriggerViewNode.setYLimits
            setXLimits = RedpyTriggerViewNode.setXLimits

            def __init__(self, axes):
                self.axes = axes
                self.annotation_artists = []
                self.cft_line = None
                self.trigon_line = None
                self.trigoff_line = None
                self._dynamic_artists = []

        node = _HeadlessViewNodeProxy(ax)

        # 1. Exercise plot() with CF curve, channel spans, network triggers & labels
        times = np.linspace(1000.0, 1100.0, 500)
        cft = 1.0 + 3.0 * np.exp(-((times - 1050.0) / 2.0) ** 2)
        node.plot(
            cft_pair=(times, cft),
            channel_onsets=[(1048.0, 1052.0)],
            network_triggers=[{
                'timestamp': 1050.0,
                'status': 'accept',
                'win_start': 1049.0,
                'win_end': 1059.0,
                'mean_fi': 0.25,
                'max_k_data': 12.0,
            }],
            params={
                'trigon': 3.0,
                'trigoff': 2.0,
                'y_scale': 'linear',
                'show_channel_triggers': True,
                'show_corr_window': True,
                'show_qc_labels': True,
            },
        )
        self.assertIsNotNone(node.cft_line)

        # 2. Exercise plot_annotation_vline (both WITH and WITHOUT label) and update
        node.plot_annotation_vline(x=1020.0, parent_rid='pick', key='p1', color='blue')
        node.plot_annotation_vline(x=1025.0, parent_rid='pick', key='p1', color='blue')
        node.plot_annotation_vline(x=1030.0, parent_rid='pick', key='p2', color='green', label='P')

        # 3. Exercise plot_annotation_vspan (used by `show events`)
        node.plot_annotation_vspan(x_start=1040.0, x_end=1060.0, parent_rid='events', key='ev1', color='red', alpha=0.2)
        node.plot_annotation_vspan(x_start=1045.0, x_end=1065.0, parent_rid='events', key='ev1', color='red', alpha=0.2)
        self.assertEqual(len(node.annotation_artists), 3)

        # 4. Clear all annotations under Matplotlib 3.10 (must NOT raise NotImplementedError / AttributeError!)
        node.clear_annotation_artist()
        self.assertEqual(len(node.annotation_artists), 0)

        # Re-plot to confirm _clear_dynamic_artists() also works cleanly under Matplotlib 3.10
        node.plot(
            cft_pair=(times, cft),
            channel_onsets=[],
            network_triggers=[],
            params={'trigon': 3.0, 'trigoff': 2.0, 'y_scale': 'log'},
        )
        self.assertEqual(len(node._dynamic_artists), 0)

    # ------------------------------------------------------------------
    # Test 16: Stacking Math, Sub-Sample Alignment, QC Metrics & Dead Traces
    # ------------------------------------------------------------------
    def test_16_stack_math_subsample_alignment_and_dead_traces(self):
        from psysmon_redpy.redpy_stack import (
            compute_channel_stack,
            compute_stack_qc_metrics,
            estimate_subsample_lag,
            is_trace_valid,
            shift_and_crop_buffered,
        )

        sr = 100.0
        n_buf = 1200  # 12 s
        t = np.arange(n_buf, dtype=np.float64) / sr

        def _analytic_pulse(t_arr, t_center):
            dt = t_arr - t_center
            return np.exp(-0.5 * (dt / 0.12) ** 2) * np.cos(2.0 * np.pi * 4.5 * dt)

        # True shift = +12.35 samples (+0.1235 s): sig arrives later than ref
        true_shift_s = 0.1235
        ref_buf = _analytic_pulse(t, 5.0)
        sig_buf = _analytic_pulse(t, 5.0 + true_shift_s)

        crop_start = 100  # 1.0 s buffer
        n_out = 1000      # 10.0 s output
        lag_est, cc_est = estimate_subsample_lag(
            ref_buf[crop_start : crop_start + n_out],
            sig_buf[crop_start : crop_start + n_out],
            sr=sr,
            max_shift_s=0.5,
        )
        # Sub-sample accuracy well within 0.05 samples (0.0005 s)
        self.assertAlmostEqual(lag_est, true_shift_s, delta=0.0005)
        self.assertGreater(cc_est, 0.99)

        # Shift back with zero wrap-around and confirm near-exact sub-sample recovery
        aligned = shift_and_crop_buffered(
            sig_buf, shift_samples=lag_est * sr, crop_start=crop_start, n_out=n_out
        )
        ref_crop = ref_buf[crop_start : crop_start + n_out]
        post_cc = float(np.dot(aligned, ref_crop) / (np.linalg.norm(aligned) * np.linalg.norm(ref_crop)))
        self.assertGreater(post_cc, 0.9999)
        rms_err = float(np.sqrt(np.mean((aligned - ref_crop) ** 2)))
        self.assertLess(rms_err, 5e-3)

        # Verify mean, median, PWS, normalize_stack_output, QC metrics & dead-trace exclusion
        rng = np.random.default_rng(1616)
        n_clean = 16
        mat_clean = np.zeros((n_clean, n_out), dtype=np.float64)
        for i in range(n_clean):
            mat_clean[i] = ref_crop * 10.0 + rng.normal(0.0, 1.5, size=n_out)

        # Append 4 all-zero dead traces
        mat_with_dead = np.vstack([mat_clean, np.zeros((4, n_out), dtype=np.float64)])
        valid_mask = np.array([is_trace_valid(row) for row in mat_with_dead], dtype=bool)
        self.assertEqual(int(np.sum(valid_mask)), n_clean)

        mean_clean, std_clean, nv_clean = compute_channel_stack(
            mat_clean, np.ones(n_clean, dtype=bool), operator='mean'
        )
        mean_dead, std_dead, nv_dead = compute_channel_stack(
            mat_with_dead, valid_mask, operator='mean'
        )
        self.assertEqual(nv_clean, n_clean)
        self.assertEqual(nv_dead, n_clean)
        np.testing.assert_allclose(mean_clean, mean_dead, atol=1e-12)
        np.testing.assert_allclose(std_clean, std_dead, atol=1e-12)

        # Median & PWS operators + normalize_stack_output
        med_stk, med_mad, _ = compute_channel_stack(
            mat_clean, np.ones(n_clean, dtype=bool), operator='median'
        )
        pws_stk, _, _ = compute_channel_stack(
            mat_clean, np.ones(n_clean, dtype=bool), operator='pws', pws_power=2.0
        )
        unit_stk, _, _ = compute_channel_stack(
            mat_clean, np.ones(n_clean, dtype=bool), operator='mean', normalize_output=True
        )
        self.assertAlmostEqual(float(np.max(np.abs(unit_stk))), 1.0, places=6)
        # PWS suppresses pre-event incoherent noise strongly compared to linear mean
        self.assertLess(float(np.std(pws_stk[:250])), float(np.std(mean_clean[:250])))
        self.assertGreater(float(np.mean(med_mad)), 0.0)

        # Automatic QC metrics: exact analytical CC ~ 0.59 for 0.12s pulse in 10s noise,
        # and snr_gain > 2.0 (ideal ~ sqrt(16)=4)
        qc = compute_stack_qc_metrics(
            mat_clean, mean_clean, np.ones(n_clean, dtype=bool), pre_smp=300
        )
        self.assertGreater(qc['mean_cc_to_stack'], 0.50)
        self.assertGreater(qc['snr_gain'], 2.0)

    # ------------------------------------------------------------------
    # Test 17: Option 1 — RedpyOutputNode HDF5 Family Stacks & Aligned Stream
    # ------------------------------------------------------------------
    def test_17_output_node_hdf5_family_stack_and_aligned_stream(self):
        import csv
        import matplotlib.pyplot as plt
        from obspy import read as obspy_read
        from psysmon_redpy.redpy_detector import RedpyDetectorNode
        from psysmon_redpy.redpy_output import RedpyOutputNode
        from psysmon_redpy.redpy_stack import COMMON_REF_EPOCH

        with tempfile.TemporaryDirectory() as tmpdir:
            stations = ('STA1', 'STA2', 'STA3')
            project = _make_mock_project(
                [('STA1', '00', 47.1, 11.1), ('STA2', '00', 47.2, 11.2), ('STA3', '00', 47.3, 11.3)],
                data_dir=tmpdir,
            )
            channels = _make_mock_channels(stations)

            # Build 4 repeating events with distinct amplitudes (1x, 2.5x, 0.6x, 1.8x)
            t0 = UTCDateTime('2025-11-01T00:00:00')
            t1 = t0 + 600.0
            st = _build_synthetic_stream(
                t0 - 30.0, duration=660.0, stations=stations, noise_std=1.2, seed=171
            )
            w1 = _make_local_wavelet(sr=100.0, amp=400.0)
            for off, scale in ((100.0, 1.0), (220.0, 2.5), (340.0, 0.6), (460.0, 1.8)):
                for s_idx, tr in enumerate(st):
                    idx = int(round((off + 0.05 * s_idx) * 100.0))
                    tr.data[idx : idx + len(w1)] += w1 * scale

            det_node = RedpyDetectorNode(project=project)
            _configure_fast_detector_node(
                det_node, groupname='stk_h5', generate_outputs=False, export_result_bag=False
            )
            det_node.initialize()
            det_node.execute(stream=st, process_limits=(t0, t1), channels=channels, output_dir=tmpdir)
            det_node.cleanup()

            plt.close('all')

            # Pass 1: Combined Stack + Aligned Stream (both .mseed & .pkl), station filter STA1,STA2
            out_node = RedpyOutputNode(project=project)
            out_node.pref_manager.set_value('redpy_dir', tmpdir)
            out_node.pref_manager.set_value('run_force_plot', False)
            out_node.pref_manager.set_value('export_family_stacks', True)
            out_node.pref_manager.set_value('stack_families', 'all')
            out_node.pref_manager.set_value('stack_stations', 'STA1, STA2')
            out_node.pref_manager.set_value('stack_align_mode', 'network_sync')
            out_node.pref_manager.set_value('stack_operator', 'mean')
            out_node.pref_manager.set_value('stack_normalization', 'window_amp')
            out_node.pref_manager.set_value('stack_write_mseed', True)
            out_node.pref_manager.set_value('stack_write_npz', True)
            out_node.pref_manager.set_value('stack_write_csv', True)
            out_node.pref_manager.set_value('stack_plot_figure', True)
            out_node.pref_manager.set_value('export_aligned_stream', True)
            out_node.pref_manager.set_value('aligned_stream_format', 'both')
            out_node.pref_manager.set_value('aligned_stream_time_mode', 'true_utc')
            out_node.pref_manager.set_value('aligned_stream_apply_norm', False)
            out_node.pref_manager.set_value('aligned_stream_per_station', False)
            out_node.pref_manager.set_value('export_result_bag', True)
            out_node.execute()

            stacks_dir = os.path.join(tmpdir, 'redpy', 'runs', 'stk_h5', 'stacks')
            mseed_stack = os.path.join(stacks_dir, 'fam00000_stack.mseed')
            npz_stack = os.path.join(stacks_dir, 'fam00000_stack.npz')
            csv_stack = os.path.join(stacks_dir, 'fam00000_stack.csv')
            png_stack = os.path.join(stacks_dir, 'fam00000_stack.png')
            al_mseed = os.path.join(stacks_dir, 'fam00000_aligned_events.mseed')
            al_pkl = os.path.join(stacks_dir, 'fam00000_aligned_events.pkl')
            al_meta = os.path.join(stacks_dir, 'fam00000_aligned_events_meta.csv')

            for fpath in (mseed_stack, npz_stack, csv_stack, png_stack, al_mseed, al_pkl, al_meta):
                self.assertTrue(os.path.isfile(fpath), f"Missing expected stack output: {fpath}")

            # Verify stacked MiniSEED (2 filtered stations, FLOAT64)
            st_stk = obspy_read(mseed_stack)
            self.assertEqual(len(st_stk), 2)
            self.assertEqual({tr.stats.station for tr in st_stk}, {'STA1', 'STA2'})
            self.assertEqual(st_stk[0].data.dtype, np.float64)

            # Verify NPZ QC metrics & arrays
            npz = np.load(npz_stack, allow_pickle=False)
            self.assertEqual(npz['stack'].shape[0], 2)
            self.assertEqual(npz['spread'].shape, npz['stack'].shape)
            self.assertTrue(np.all(npz['mean_cc_to_stack'] > 0.85))
            self.assertIn('snr_gain', npz.files)

            # Verify aligned event ObsPy Stream (.mseed & .pkl) preserves true relative amplitudes
            st_al_ms = obspy_read(al_mseed)
            st_al_pk = obspy_read(al_pkl)
            self.assertEqual(len(st_al_ms), len(st_al_pk))
            self.assertGreaterEqual(len(st_al_ms), 6)  # >= 3 events x 2 stations
            sta1_traces = st_al_ms.select(station='STA1')
            peaks = [float(np.max(np.abs(tr.data))) for tr in sta1_traces]
            self.assertGreater(max(peaks) / min(peaks), 2.5)  # true relative amps preserved!
            self.assertEqual(len({tr.stats.npts for tr in st_al_ms}), 1)
            self.assertIn('fam_key', st_al_pk[0].stats.redpy)
            self.assertIn('lag_s', st_al_pk[0].stats.redpy)
            self.assertIn('cc_to_ref', st_al_pk[0].stats.redpy)

            # Verify companion meta CSV row count matches trace count
            with open(al_meta, 'r', encoding='utf-8') as fp:
                rows = list(csv.DictReader(fp))
            self.assertEqual(len(rows), len(st_al_ms))

            # Verify zero leaked pyplot figures (FigureCanvasAgg used strictly)
            self.assertEqual(len(plt.get_fignums()), 0)

            # Pass 2: Aligned-stream-only mode + common_reference + per_station_files + apply_norm
            out_dir2 = os.path.join(tmpdir, 'aligned_only')
            out_node2 = RedpyOutputNode(project=project)
            out_node2.pref_manager.set_value('redpy_dir', tmpdir)
            out_node2.pref_manager.set_value('run_force_plot', False)
            out_node2.pref_manager.set_value('export_result_bag', False)
            out_node2.pref_manager.set_value('export_family_stacks', True)
            out_node2.pref_manager.set_value('stack_families', '0')
            out_node2.pref_manager.set_value('stack_stations', 'STA1')
            out_node2.pref_manager.set_value('stack_write_mseed', False)
            out_node2.pref_manager.set_value('stack_write_npz', False)
            out_node2.pref_manager.set_value('stack_write_csv', False)
            out_node2.pref_manager.set_value('stack_plot_figure', False)
            out_node2.pref_manager.set_value('stack_output_dir', out_dir2)
            out_node2.pref_manager.set_value('export_aligned_stream', True)
            out_node2.pref_manager.set_value('aligned_stream_format', 'mseed')
            out_node2.pref_manager.set_value('aligned_stream_time_mode', 'common_reference')
            out_node2.pref_manager.set_value('aligned_stream_apply_norm', True)
            out_node2.pref_manager.set_value('aligned_stream_per_station', True)
            out_node2.execute()

            self.assertFalse(os.path.isfile(os.path.join(out_dir2, 'fam00000_stack.mseed')))
            per_sta_file = os.path.join(out_dir2, 'fam00000_XX.STA1.00.EHZ_aligned.mseed')
            self.assertTrue(os.path.isfile(per_sta_file))
            st_common = obspy_read(per_sta_file)
            self.assertGreaterEqual(len(st_common), 3)
            # All traces share identical common_reference starttime
            self.assertEqual(len({tr.stats.starttime.isoformat() for tr in st_common}), 1)
            self.assertAlmostEqual(
                abs(st_common[0].stats.starttime - (COMMON_REF_EPOCH - 1.28)), 0.0, delta=0.01
            )

    # ------------------------------------------------------------------
    # Test 18: Option 2 — 3C EventLooper Stacking, Bandpass-Only Alignment & Multi-Rate
    # ------------------------------------------------------------------
    def test_18_event_looper_3c_family_stack_and_bandpass_align(self):
        from obspy import read as obspy_read
        from scipy.signal import butter, sosfiltfilt
        from psysmon_redpy.redpy_family_stack import RedpyFamilyStackNode

        rng = np.random.default_rng(1818)

        def _make_3c_event_stream(ev_t0, jitter_s, fam_polarity=1.0):
            ''' Build raw broadband 3C stream (STA1 @ 100 Hz HHZ/HHN/HHE + STA2 @ 200 Hz HHZ)
            with strong 0.25 Hz microseismic drift (amp=4000), P at t=jitter_s on Z,
            and S at exact t=jitter_s + 1.20 s on N/E.
            '''
            st_ev = Stream()
            dur = 26.0
            t_start = ev_t0 - 8.0

            # STA1 3C @ 100 Hz
            sr1 = 100.0
            n1 = int(round(dur * sr1))
            t1 = np.arange(n1, dtype=np.float64) / sr1 - 8.0  # relative to ev_t0
            drift_phase = float(rng.uniform(0.0, 2.0 * np.pi))
            microseism = 4000.0 * np.sin(2.0 * np.pi * 0.25 * t1 + drift_phase)

            p_t = t1 - jitter_s
            p_wave = fam_polarity * 600.0 * np.exp(-0.5 * (p_t / 0.10) ** 2) * np.cos(2.0 * np.pi * 5.0 * p_t)
            s_t = t1 - (jitter_s + 1.20)
            s_wave = fam_polarity * 750.0 * np.exp(-0.5 * (s_t / 0.14) ** 2) * np.cos(2.0 * np.pi * 3.5 * s_t)

            for cha, sig in (
                ('HHZ', microseism + p_wave + rng.normal(0.0, 15.0, n1)),
                ('HHN', microseism + s_wave + rng.normal(0.0, 15.0, n1)),
                ('HHE', microseism - 0.8 * s_wave + rng.normal(0.0, 15.0, n1)),
            ):
                st_ev.append(Trace(
                    data=sig.astype(np.float64),
                    header={
                        'network': 'XX', 'station': 'STA1', 'location': '00',
                        'channel': cha, 'starttime': t_start, 'sampling_rate': sr1,
                    },
                ))

            # STA2 @ 200 Hz (heterogeneous sampling rate!)
            sr2 = 200.0
            n2 = int(round(dur * sr2))
            t2 = np.arange(n2, dtype=np.float64) / sr2 - 8.0
            p2 = t2 - (jitter_s + 0.10)
            sig2 = (
                3000.0 * np.sin(2.0 * np.pi * 0.25 * t2 + drift_phase + 0.4)
                + fam_polarity * 550.0 * np.exp(-0.5 * (p2 / 0.10) ** 2) * np.cos(2.0 * np.pi * 5.0 * p2)
                + rng.normal(0.0, 15.0, n2)
            )
            st_ev.append(Trace(
                data=sig2.astype(np.float64),
                header={
                    'network': 'XX', 'station': 'STA2', 'location': '00',
                    'channel': 'HHZ', 'starttime': t_start, 'sampling_rate': sr2,
                },
            ))
            return st_ev

        with tempfile.TemporaryDirectory() as tmpdir:
            node = RedpyFamilyStackNode()
            node.pref_manager.set_value('family_filter', 'all')
            node.pref_manager.set_value('pre_event_sec', 3.0)
            node.pref_manager.set_value('post_event_sec', 6.0)
            node.pref_manager.set_value('edge_buffer_sec', 2.0)
            node.pref_manager.set_value('align_mode', 'per_station_3c')
            node.pref_manager.set_value('align_component', 'Z')
            node.pref_manager.set_value('align_win_pre_sec', 1.0)
            node.pref_manager.set_value('align_win_post_sec', 2.5)
            node.pref_manager.set_value('max_shift_sec', 0.50)
            # Critical: bandpass ONLY for lag estimation so 0.25 Hz microseism is rejected!
            node.pref_manager.set_value('align_fmin', 1.5)
            node.pref_manager.set_value('align_fmax', 9.0)
            node.pref_manager.set_value('stack_operator', 'mean')
            node.pref_manager.set_value('normalize_mode', 'none')
            node.pref_manager.set_value('write_stack_mseed', True)
            node.pref_manager.set_value('write_stack_npz', True)
            node.pref_manager.set_value('write_stack_csv', True)
            node.pref_manager.set_value('plot_stacks', True)
            node.pref_manager.set_value('export_aligned_stream', True)
            node.pref_manager.set_value('aligned_stream_format', 'both')
            node.pref_manager.set_value('export_result_bag', True)

            # Verify dynamic pre/post buffer sizing
            self.assertAlmostEqual(node.pre_stream_length, 3.0 + 0.50 + 2.0, places=2)
            self.assertAlmostEqual(node.post_stream_length, 6.0 + 0.50 + 2.0, places=2)

            node.initialize()
            base_t = UTCDateTime('2025-12-01T00:00:00')

            # Feed 6 events of fam_00000 (event 0 is core with 0 jitter; others have ±0.18 s jitter)
            jitters_0 = (0.0, 0.145, -0.162, 0.083, -0.114, 0.175)
            for idx, jit in enumerate(jitters_0):
                ev_t = base_t + idx * 120.0
                ev_obj = SimpleNamespace(
                    db_id=100 + idx,
                    start_time=ev_t,
                    end_time=ev_t + 2.0,
                    tags=['redpy', 'fam_00000', 'core' if idx == 0 else 'repeater'],
                    description=f'REDPy fam 0 ev {idx}',
                )
                node.execute(
                    stream=_make_3c_event_stream(ev_t, jit, fam_polarity=1.0),
                    event=ev_obj,
                    output_dir=tmpdir,
                )

            # Feed 4 events of fam_00001
            for idx, jit in enumerate((0.0, -0.09, 0.12, -0.05)):
                ev_t = base_t + 1000.0 + idx * 120.0
                ev_obj = SimpleNamespace(
                    db_id=200 + idx,
                    start_time=ev_t,
                    end_time=ev_t + 2.0,
                    tags=['redpy', 'fam_00001', 'core' if idx == 0 else 'repeater'],
                    description=f'REDPy fam 1 ev {idx}',
                )
                node.execute(
                    stream=_make_3c_event_stream(ev_t, jit, fam_polarity=-1.0),
                    event=ev_obj,
                    output_dir=tmpdir,
                )

            node.cleanup(origin_resource='/event_looper')

            out_dir = os.path.join(tmpdir, 'redpy_stacks')
            for prefix in ('fam00000', 'fam00001'):
                self.assertTrue(os.path.isfile(os.path.join(out_dir, f'{prefix}_stack.mseed')))
                self.assertTrue(os.path.isfile(os.path.join(out_dir, f'{prefix}_stack.npz')))
                self.assertTrue(os.path.isfile(os.path.join(out_dir, f'{prefix}_stack.png')))
                self.assertTrue(os.path.isfile(os.path.join(out_dir, f'{prefix}_aligned_events.mseed')))
                self.assertTrue(os.path.isfile(os.path.join(out_dir, f'{prefix}_aligned_events.pkl')))
                self.assertTrue(os.path.isfile(os.path.join(out_dir, f'{prefix}_aligned_events_meta.csv')))

            # Verify heterogeneous sample rates + 3C synchronous S-P preservation on fam00000
            st_stk = obspy_read(os.path.join(out_dir, 'fam00000_stack.mseed'))
            self.assertEqual(len(st_stk), 4)  # STA1 (E, N, Z) + STA2 (Z)
            tr_z = st_stk.select(station='STA1', channel='HHZ')[0]
            tr_n = st_stk.select(station='STA1', channel='HHN')[0]
            tr_2 = st_stk.select(station='STA2', channel='HHZ')[0]
            self.assertAlmostEqual(tr_z.stats.sampling_rate, 100.0)
            self.assertAlmostEqual(tr_2.stats.sampling_rate, 200.0)

            # Confirm exported aligned stream STILL has raw 0.25 Hz microseism (unfiltered!)
            st_al = obspy_read(os.path.join(out_dir, 'fam00000_aligned_events.pkl'))
            raw_peak = float(np.max(np.abs(st_al.select(station='STA1', channel='HHZ')[0].data)))
            self.assertGreater(raw_peak, 2500.0, "Exported broadband trace appears unexpectedly filtered!")

            # High-pass the stacked Z & N strictly to measure recovered P and S peaks:
            # S peak on HHN MUST remain at exact +1.20 s after P peak on HHZ!
            sos = butter(4, [1.5 / 50.0, 9.0 / 50.0], btype='bandpass', output='sos')
            z_hp = sosfiltfilt(sos, tr_z.data)
            n_hp = sosfiltfilt(sos, tr_n.data)
            t_p = float(np.argmax(np.abs(z_hp))) / 100.0 - 3.0
            t_s = float(np.argmax(np.abs(n_hp))) / 100.0 - 3.0
            self.assertAlmostEqual(t_p, 0.0, delta=0.03)
            self.assertAlmostEqual(t_s - t_p, 1.20, delta=0.03)

            # Confirm ResultBag TableResult saves cleanly
            self.assertEqual(len(node.result_bag.results), 1)
            res = node.result_bag.results[0]
            res.base_output_dir = tmpdir
            res.save()
            self.assertTrue(os.path.isfile(os.path.join(res.output_dir, res.filename)))

    # ------------------------------------------------------------------
    # Test 19: EventLooper Stack Guards, Max Cap & Ungrouped Catalog
    # ------------------------------------------------------------------
    def test_19_event_looper_stack_guards_and_ungrouped_catalog(self):
        from obspy import read as obspy_read
        from psysmon_redpy.redpy_family_stack import RedpyFamilyStackNode

        with tempfile.TemporaryDirectory() as tmpdir:
            # 1. Placement under TimeWindowLooper (event=None) must abort cleanly
            node_guard = RedpyFamilyStackNode()
            handler = _ListLogHandler()
            node_guard.logger.addHandler(handler)
            try:
                node_guard.initialize()
                t0 = UTCDateTime('2025-12-05T00:00:00')
                st = _build_synthetic_stream(t0, duration=60.0, stations=('STA1',), seed=191)
                node_guard.execute(stream=st, event=None, output_dir=tmpdir)
                self.assertTrue(node_guard._wrong_looper_aborted)
                node_guard.cleanup()
                self.assertIn('eventlooper', '\n'.join(handler.messages).lower())
            finally:
                node_guard.logger.removeHandler(handler)

            # 2. 0-event cleanup no-ops safely
            node_empty = RedpyFamilyStackNode()
            node_empty.initialize()
            node_empty.cleanup()

            # 3. Ungrouped non-REDPy catalog + max_events_per_family=2 cap
            node_ung = RedpyFamilyStackNode()
            node_ung.pref_manager.set_value('pre_event_sec', 2.0)
            node_ung.pref_manager.set_value('post_event_sec', 4.0)
            node_ung.pref_manager.set_value('align_mode', 'none')
            node_ung.pref_manager.set_value('max_events_per_family', 2)
            node_ung.pref_manager.set_value('plot_stacks', False)
            node_ung.pref_manager.set_value('export_aligned_stream', True)
            node_ung.initialize()

            t0 = UTCDateTime('2025-12-06T00:00:00')
            for idx in range(5):
                ev_t = t0 + idx * 60.0
                st_ev = _build_synthetic_stream(
                    ev_t - 5.0, duration=15.0, stations=('STA1',), family1_offsets=(5.0,), seed=192 + idx
                )
                ev_obj = SimpleNamespace(
                    db_id=idx + 1,
                    start_time=ev_t,
                    end_time=ev_t + 2.0,
                    tags=['manual_pick'],  # no fam_NNNNN tag!
                    description='Manual event',
                )
                node_ung.execute(stream=st_ev, event=ev_obj, output_dir=tmpdir)
            node_ung.cleanup()

            out_dir = os.path.join(tmpdir, 'redpy_stacks')
            self.assertTrue(os.path.isfile(os.path.join(out_dir, 'all_events_stack.mseed')))
            st_al = obspy_read(os.path.join(out_dir, 'all_events_aligned_events.mseed'))
            # Capped at max_events_per_family=2
            self.assertEqual(len(st_al), 2)

    # ------------------------------------------------------------------
    # Test 20: Single-Station (nsta == 1) HDF5 Family Stack
    # ------------------------------------------------------------------
    def test_20_single_station_hdf5_stack(self):
        from obspy import read as obspy_read
        from psysmon_redpy.redpy_detector import RedpyDetectorNode
        from psysmon_redpy.redpy_output import RedpyOutputNode

        with tempfile.TemporaryDirectory() as tmpdir:
            stations = ('STA1',)
            project = _make_mock_project([('STA1', '00', 47.1, 11.1)], data_dir=tmpdir)
            channels = _make_mock_channels(stations)

            det_node = RedpyDetectorNode(project=project)
            _configure_fast_detector_node(
                det_node,
                groupname='single_sta',
                nstac=1,
                ncor=1,
                teleok=1,
                generate_outputs=False,
                export_result_bag=False,
            )
            t0 = UTCDateTime('2025-12-10T00:00:00')
            t1 = t0 + 600.0
            st = _build_synthetic_stream(
                t0 - 30.0,
                duration=660.0,
                stations=stations,
                family1_offsets=(120.0, 260.0, 420.0),
                seed=201,
            )
            det_node.initialize()
            det_node.execute(stream=st, process_limits=(t0, t1), channels=channels, output_dir=tmpdir)
            det_node.cleanup()

            out_node = RedpyOutputNode(project=project)
            out_node.pref_manager.set_value('redpy_dir', tmpdir)
            out_node.pref_manager.set_value('run_force_plot', False)
            out_node.pref_manager.set_value('export_family_stacks', True)
            out_node.pref_manager.set_value('stack_families', 'all')
            out_node.pref_manager.set_value('export_aligned_stream', True)
            out_node.pref_manager.set_value('stack_plot_figure', True)
            out_node.execute()

            stacks_dir = os.path.join(tmpdir, 'redpy', 'runs', 'single_sta', 'stacks')
            st_stk = obspy_read(os.path.join(stacks_dir, 'fam00000_stack.mseed'))
            st_al = obspy_read(os.path.join(stacks_dir, 'fam00000_aligned_events.mseed'))
            self.assertEqual(len(st_stk), 1)
            self.assertGreaterEqual(len(st_al), 2)
            self.assertTrue(os.path.isfile(os.path.join(stacks_dir, 'fam00000_stack.png')))

    # ------------------------------------------------------------------
    # Test 21: Upstream /home/db/Software/REDPy Remains 100% Untouched
    # ------------------------------------------------------------------
    def test_21_upstream_redpy_untouched(self):
        import subprocess

        res = subprocess.run(
            ['git', '-C', '/home/db/Software/REDPy', 'status', '--short'],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(res.stdout.strip(), '', f"Upstream REDPy modified: {res.stdout}")

    # ------------------------------------------------------------------
    # Test 22: Layer 1 STA/LTA Min/Max Trigger Length & Tail-Leak Fix
    # ------------------------------------------------------------------
    def test_22_stalta_min_max_trigger_length(self):
        from obspy.signal.trigger import coincidence_trigger, trigger_onset
        from redpy.detector import Detector

        import psysmon_redpy.plugins_redpy_trigger as trig_mod
        from psysmon_redpy.redpy_detector import RedpyDetectorNode
        from psysmon_redpy.redpy_duration import (
            analyze_channel_trigger_onsets,
            run_coincidence_trigger_with_duration_filters,
            validate_duration_bounds,
        )

        # 1. Oscillating 12 s sustained CF [5.0 s, 17.0 s] + normal 1.5 s trigger [22.0 s, 23.5 s]
        #    + valid unclosed right-edge trigger [29.0 s, 30.0 s] (1.0 s < max_trigger_length=5.0 s).
        #    Verify analyze_channel_trigger_onsets cleanly masks the ENTIRE 12 s oscillating
        #    span (zero leaked tail triggers), records the full span in rejected_long, and
        #    preserves both valid triggers identically to ObsPy!
        fs = 100.0
        n_osc = int(30.0 * fs)
        cft_osc = np.full(n_osc, 0.5, dtype=np.float64)
        t_idx = np.arange(n_osc) / fs
        in_long = (t_idx >= 5.0) & (t_idx <= 17.0)
        cft_osc[in_long] = 2.95 + 0.85 * np.sin(2.0 * np.pi * 0.5 * (t_idx[in_long] - 5.0))
        cft_osc[int(22.0 * fs):int(23.5 * fs)] = 3.6
        cft_osc[int(29.0 * fs):] = 3.6  # valid 1.0 s unclosed right-edge trigger

        acc, rej_s, rej_l, masked_cft = analyze_channel_trigger_onsets(
            cft_osc, fs=fs, starttime_ts=1000.0, trigon=3.0, trigoff=2.0,
            min_trigger_length=0.0, max_trigger_length=5.0, delete_long_trigger=True,
        )
        self.assertEqual(len(acc), 2, "Must preserve both normal t=22s and valid right-edge t=29s triggers")
        self.assertAlmostEqual(acc[0][0], 1022.0, delta=0.05)
        self.assertAlmostEqual(acc[1][0], 1029.0, delta=0.05)
        self.assertEqual(len(rej_s), 0)
        self.assertEqual(len(rej_l), 1)
        self.assertGreater(rej_l[0][1] - rej_l[0][0], 11.5)
        self.assertEqual(len(trigger_onset(masked_cft, 3.0, 2.0)), 2)

        # Verify truncate mode (delete_long_trigger=False) truncates long span to <= 5.0 s
        acc_trunc, rej_s_t, rej_l_t, _ = analyze_channel_trigger_onsets(
            cft_osc, fs=fs, starttime_ts=1000.0, trigon=3.0, trigoff=2.0,
            min_trigger_length=0.0, max_trigger_length=5.0, delete_long_trigger=False,
        )
        self.assertGreaterEqual(len(acc_trunc), 3)
        self.assertEqual(len(rej_l_t), 0)
        self.assertLessEqual(acc_trunc[0][1] - acc_trunc[0][0], 5.02)

        # 2. Short marginal poke + normal trigger + right-censored unclosed edge trigger
        cft_edge = np.full(int(50.0 * fs), 0.5, dtype=np.float64)
        cft_edge[int(10.0 * fs):int(10.35 * fs)] = 3.5   # 0.35 s short poke -> reject_short
        cft_edge[int(25.0 * fs):int(27.0 * fs)] = 3.5    # 2.0 s normal -> accept
        cft_edge[int(49.7 * fs):] = 3.5                  # 0.3 s unclosed at right edge -> preserve!
        acc_e, rej_se, rej_le, masked_e = analyze_channel_trigger_onsets(
            cft_edge, fs=fs, starttime_ts=2000.0, trigon=3.0, trigoff=2.0,
            min_trigger_length=0.8, max_trigger_length=0.0, delete_long_trigger=True,
        )
        self.assertEqual(len(rej_se), 1)
        self.assertEqual(len(rej_le), 0)
        self.assertEqual(len(acc_e), 2, "Normal trigger + right-censored edge trigger must both be preserved")
        self.assertAlmostEqual(acc_e[0][0], 2025.0, delta=0.05)
        self.assertAlmostEqual(acc_e[1][0], 2049.7, delta=0.05)

        # 3. Defensive bounds validation guards (trigon < trigoff, inverted bounds, smooth >= min)
        warns = validate_duration_bounds(
            {
                'min_trigger_length': 5.0,
                'max_trigger_length': 2.0,
                'env_min_duration': 0.5,
                'env_max_duration': 0.2,
                'env_smooth_sec': 0.6,
            },
            trigon=1.5,
            trigoff=2.5,
        )
        self.assertGreaterEqual(len(warns), 4)
        acc_inv, _, _, _ = analyze_channel_trigger_onsets(
            cft_edge, fs=fs, starttime_ts=2000.0, trigon=1.5, trigoff=2.5,
        )
        self.assertEqual(acc_inv, [])

        # 4. Multi-station synthetic stream: brief poke + 3 repeating quakes + long ramping burst
        #    Test TraceDisplay parity (0.0=off vs active) AND live RedpyDetectorNode multi-nsec run
        stations = ('STA1', 'STA2', 'STA3')
        t0 = UTCDateTime('2025-12-01T00:00:00')
        t1 = t0 + 540.0
        rng = np.random.default_rng(2201)
        st = _build_synthetic_stream(
            t0 - 30.0,
            duration=600.0,
            sr=100.0,
            stations=stations,
            family1_offsets=(90.0, 270.0, 450.0),  # 3 repeating normal quakes across 3 nsec chunks
            noise_std=1.2,
            seed=2202,
        )
        # Inject brief marginal poke at t0 + 145 s (offset 175 s from stream start):
        # just strong enough to cross trigon=2.5 briefly (< 0.4 s)
        t_poke_rel = 175.0
        tp = np.arange(int(0.25 * 100)) / 100.0
        poke_sig = 9.0 * np.sin(2.0 * np.pi * 6.0 * tp) * np.hanning(len(tp))
        for tr in st:
            i0 = int(round(t_poke_rel * 100))
            tr.data[i0:i0 + len(poke_sig)] += poke_sig

        # Inject long exponentially ramping sustained-CF signal at t0 + 325 s (offset 355 s):
        # exponential growth keeps classic STA/LTA > trigoff continuously for > 8 s!
        t_long_rel = 355.0
        tl = np.arange(int(12.0 * 100)) / 100.0
        long_sig = (8.0 * np.exp(0.32 * tl)) * np.sin(2.0 * np.pi * 5.0 * tl)
        for tr in st:
            i0 = int(round(t_long_rel * 100))
            tr.data[i0:i0 + len(long_sig)] += long_sig + rng.normal(0.0, 0.2, len(long_sig))

        # 4a. Disabled (0.0) exact parity with ObsPy coincidence_trigger
        base_params = {
            'apply_redpy_bandpass': False,
            'trigalg': 'classicstalta',
            'swin': 0.5,
            'lwin': 6.0,
            'trigon': 2.5,
            'trigoff': 1.5,
            'nstac': 2,
            'winlen_sec': 2.56,
            'show_qc_classification': False,
            'min_trigger_length': 0.0,
            'max_trigger_length': 0.0,
            'delete_long_trigger': True,
        }
        res_off = trig_mod.compute_network_triggers_and_qc(st, base_params)
        raw_coin = coincidence_trigger(
            'classicstalta', 2.5, 1.5, st.copy(), 2, sta=0.5, lta=6.0, details=True
        )
        self.assertGreaterEqual(len(res_off['network_triggers']), 4)
        self.assertEqual(
            sum(len(v) for v in res_off['per_channel_rejected_short'].values()), 0
        )
        self.assertEqual(
            sum(len(v) for v in res_off['per_channel_rejected_long'].values()), 0
        )
        # Verify disabled helper fast-path matches raw ObsPy triggers identically
        fast_trigs, fast_stats = run_coincidence_trigger_with_duration_filters(
            st, 'classicstalta', 2.5, 1.5, 2, 0.5, 6.0,
            min_trigger_length=0.0, max_trigger_length=0.0, delete_long_trigger=True,
        )
        self.assertEqual(len(fast_trigs), len(raw_coin))
        self.assertEqual(fast_stats['stalta_rejected_short'], 0)
        self.assertEqual(fast_stats['stalta_rejected_long'], 0)

        # 4b. Active Layer 1 filters reject BOTH the brief poke and the long ramping burst
        l1_params = dict(base_params)
        l1_params['min_trigger_length'] = 0.6
        l1_params['max_trigger_length'] = 4.5
        l1_params['delete_long_trigger'] = True
        res_l1 = trig_mod.compute_network_triggers_and_qc(st, l1_params)
        self.assertGreater(
            sum(len(v) for v in res_l1['per_channel_rejected_short'].values()), 0,
            "Expected brief poke to be recorded in per_channel_rejected_short",
        )
        self.assertGreater(
            sum(len(v) for v in res_l1['per_channel_rejected_long'].values()), 0,
            "Expected long ramping burst to be recorded in per_channel_rejected_long",
        )
        # Only the 3 repeating earthquakes should remain in network_triggers
        self.assertEqual(len(res_l1['network_triggers']), 3)
        for trig in res_l1['network_triggers']:
            self.assertGreater(abs(trig['time'] - (t0 + 145.0)), 10.0)
            self.assertGreater(abs(trig['time'] - (t0 + 325.0)), 15.0)

        # 4c. Live RedpyDetectorNode backfill with nsec=180 (3 sub-windows) verifying
        #     accumulated window_duration_stats across sub-windows!
        with tempfile.TemporaryDirectory() as tmpdir:
            project = _make_mock_project(
                [('STA1', '00', 47.1, 11.1), ('STA2', '00', 47.2, 11.2), ('STA3', '00', 47.3, 11.3)],
                data_dir=tmpdir,
            )
            channels = _make_mock_channels(stations)
            det_node = RedpyDetectorNode(project=project)
            _configure_fast_detector_node(
                det_node,
                groupname='l1_dur',
                swin=0.5,
                lwin=6.0,
                trigon=2.5,
                trigoff=1.5,
                nstac=2,
                ncor=2,
                nsec=180,  # 540 s / 180 s = 3 sub-windows -> exercises stats accumulation!
                skip_redpy_filter=True,
                generate_outputs=False,
                export_result_bag=False,
            )
            det_node.pref_manager.set_value('min_trigger_length', 0.6)
            det_node.pref_manager.set_value('max_trigger_length', 4.5)
            det_node.pref_manager.set_value('delete_long_trigger', True)

            det_node.initialize()
            det_node.execute(stream=st, process_limits=(t0, t1), channels=channels, output_dir=tmpdir)
            acc_stats = dict(det_node._adapter.window_duration_stats)
            cfg_path = det_node._cfg_path
            det_node.cleanup()

            # Both sub-window-separated rejections (poke in sub-window 1, long in sub-window 2)
            # must be accumulated in window_duration_stats!
            self.assertGreater(acc_stats['stalta_rejected_short'], 0)
            self.assertGreater(acc_stats['stalta_rejected_long'], 0)

            det = Detector(configfile=cfg_path, verbose=False, opened=True)
            try:
                self.assertEqual(len(det), 1, "Only the 3 repeating quakes should form 1 family")
                self.assertEqual(len(det.get('ttable')), 3, "Short poke and long burst must not enter ttable")
            finally:
                det.close()

    # ------------------------------------------------------------------
    # Test 23: Layer 2 Envelope Duration Filter, Edge Cases, Preset & UI
    # ------------------------------------------------------------------
    def test_23_envelope_duration_filter_and_preset_roundtrip(self):
        import configparser
        import copy
        import json
        import pickle
        import subprocess
        import matplotlib.figure as mpl_fig
        from redpy.config import Config
        from redpy.detector import Detector

        import psysmon
        import psysmon.core.json_util as json_util
        import psysmon_redpy.plugins_redpy_trigger as trig_mod
        from psysmon_redpy.redpy_detector import RedpyDetectorNode
        from psysmon_redpy.redpy_duration import (
            DURATION_PRESET_KEYS,
            evaluate_network_envelope_duration,
            measure_trace_envelope_duration,
        )
        from psysmon_redpy.redpy_utils import load_trigger_preset, save_trigger_preset

        sr = 100.0
        t_base = UTCDateTime('2025-12-05T00:00:00')

        def _make_burst_trace(dur_total=120.0, bursts=(), noise_std=1.0, dc_offset=0.0,
                              zero_gaps=(), glitch=None, loc='', seed=2300):
            rng = np.random.default_rng(seed)
            n = int(round(dur_total * sr))
            data = rng.normal(0.0, noise_std, n)
            for b_start, b_len, amp, freq in bursts:
                i0 = int(round(b_start * sr))
                i1 = min(n, int(round((b_start + b_len) * sr)))
                if i1 > i0:
                    tt = np.arange(i1 - i0) / sr
                    data[i0:i1] += amp * np.sin(2.0 * np.pi * freq * tt)
            data += dc_offset
            for g_start, g_len in zero_gaps:
                data[int(round(g_start * sr)):int(round((g_start + g_len) * sr))] = 0.0
            if glitch is not None:
                g_t, g_val = glitch
                data[int(round(g_t * sr))] = g_val
            return Trace(
                data=data.astype(np.float64),
                header={
                    'network': 'XX', 'station': 'STA1', 'location': loc,
                    'channel': 'EHZ', 'starttime': t_base, 'sampling_rate': sr,
                },
            )

        # 1. Exact last_above_idx duration (4.0 s event with 0.6 s P-S dip; gap_tol=2.0 s)
        #    Must measure ~4.0 s — NEVER inflated by +2.0 s!
        tr_ps = _make_burst_trace(
            bursts=[(30.0, 1.2, 25.0, 6.0), (31.8, 2.2, 25.0, 5.0)], seed=2301
        )
        d_ps, hit_ps = measure_trace_envelope_duration(
            tr_ps, t_base + 30.0, env_snr_factor=2.5, env_smooth_sec=0.25,
            env_gap_tolerance_sec=2.0, env_noise_pre_sec=10.0, search_max_sec=30.0,
        )
        self.assertFalse(hit_ps)
        self.assertGreater(d_ps, 3.5)
        self.assertLess(d_ps, 4.7, f"Duration inflated by gap_tol? Got {d_ps:.2f} s")

        # 2. Raw +5000 DC offset produces identical envelope duration
        tr_dc = _make_burst_trace(
            bursts=[(30.0, 1.2, 25.0, 6.0), (31.8, 2.2, 25.0, 5.0)], dc_offset=5000.0, seed=2301
        )
        d_dc, _ = measure_trace_envelope_duration(
            tr_dc, t_base + 30.0, env_snr_factor=2.5, env_smooth_sec=0.25,
            env_gap_tolerance_sec=2.0, env_noise_pre_sec=10.0, search_max_sec=30.0,
        )
        self.assertAlmostEqual(d_dc, d_ps, delta=0.15)

        # 3. Huge 1e9 pre-event telemetry glitch produces zero NaN/Inf and accurate duration
        tr_gl = _make_burst_trace(
            bursts=[(30.0, 4.0, 25.0, 6.0)], glitch=(24.0, 1e9), seed=2302
        )
        d_gl, _ = measure_trace_envelope_duration(
            tr_gl, t_base + 30.0, env_snr_factor=2.5, env_smooth_sec=0.25,
            env_gap_tolerance_sec=2.0, env_noise_pre_sec=10.0, search_max_sec=30.0,
        )
        self.assertTrue(np.isfinite(d_gl))
        self.assertGreater(d_gl, 3.5)
        self.assertLess(d_gl, 4.7)

        # 4. Zero-filled pre-event gap exclusion & all-zero baseline graceful NaN
        tr_gap = _make_burst_trace(
            bursts=[(30.0, 4.0, 25.0, 6.0)], zero_gaps=[(22.0, 4.0)], seed=2303
        )
        d_gap, _ = measure_trace_envelope_duration(
            tr_gap, t_base + 30.0, env_snr_factor=2.5, env_smooth_sec=0.25,
            env_gap_tolerance_sec=2.0, env_noise_pre_sec=10.0, search_max_sec=30.0,
        )
        self.assertTrue(np.isfinite(d_gap))
        self.assertGreater(d_gap, 3.5)

        tr_zero_pre = _make_burst_trace(
            bursts=[(30.0, 4.0, 25.0, 6.0)], zero_gaps=[(0.0, 29.5)], seed=2304
        )
        d_zp, _ = measure_trace_envelope_duration(
            tr_zero_pre, t_base + 30.0, env_snr_factor=2.5, env_smooth_sec=0.25,
            env_gap_tolerance_sec=2.0, env_noise_pre_sec=10.0, search_max_sec=30.0,
        )
        self.assertTrue(np.isnan(d_zp))

        # 5. Wide env_smooth_sec=4.0 s isolated pre-event baseline prevents backward bleed
        tr_wide = _make_burst_trace(
            bursts=[(30.0, 6.0, 2000.0, 6.0)], seed=2305
        )
        d_wide, _ = measure_trace_envelope_duration(
            tr_wide, t_base + 30.0, env_snr_factor=2.5, env_smooth_sec=4.0,
            env_gap_tolerance_sec=2.0, env_noise_pre_sec=10.0, search_max_sec=30.0,
        )
        self.assertTrue(np.isfinite(d_wide))
        self.assertGreater(d_wide, 5.5)

        # 6. Right-censored trace-end protection + normalized NSLC ('--' vs '')
        tr_rc_short = _make_burst_trace(dur_total=31.0, bursts=[(30.0, 1.0, 25.0, 6.0)], loc='', seed=2306)
        res_rc = evaluate_network_envelope_duration(
            trig_time=t_base + 30.0,
            trace_ids=['XX.STA1.--.EHZ'],  # tests '--' <-> '' NSLC normalization!
            stream=Stream([tr_rc_short]),
            params={'env_min_duration': 3.0, 'env_max_duration': 12.0},
        )
        self.assertTrue(res_rc['right_censored'])
        self.assertEqual(res_rc['status'], 'ok', "Right-censored event must NOT be rejected as short_env")

        tr_rc_long = _make_burst_trace(dur_total=45.0, bursts=[(30.0, 15.0, 25.0, 6.0)], loc='', seed=2307)
        res_rc_l = evaluate_network_envelope_duration(
            trig_time=t_base + 30.0,
            trace_ids=['XX.STA1.--.EHZ'],
            stream=Stream([tr_rc_long]),
            params={'env_min_duration': 1.0, 'env_max_duration': 10.0},
        )
        self.assertEqual(res_rc_l['status'], 'long_env', "Right-censored event > env_max must still reject as long_env")

        # 7. Multi-station synthetic stream: ultra-short 0.15 s click, 3 repeating 4.0 s quakes
        #    (with 0.6 s P-S dip), and 25 s steady tremor (where LTA adapts early!) starting near
        #    an nsec sub-window boundary to exercise boundary tail extraction!
        stations = ('STA1', 'STA2', 'STA3')
        t0 = UTCDateTime('2025-12-06T00:00:00')
        t1 = t0 + 360.0  # 2 sub-windows of nsec=180 s ([0, 180], [180, 360])
        rng_m = np.random.default_rng(2310)
        st = _build_synthetic_stream(
            t0 - 40.0, duration=450.0, sr=100.0, stations=stations, noise_std=1.0, seed=2311
        )

        # Build identical 4.0 s repeating quake template (0.8 s P + 0.6 s dip + 2.6 s S)
        # with realistic sharp S onset + exponential coda so STA peaks at +1.45 s < mintrig=1.92 s!
        t_p = np.arange(int(0.8 * sr)) / sr
        t_s = np.arange(int(2.6 * sr)) / sr
        s_env = (1.0 - np.exp(-t_s / 0.08)) * np.exp(-t_s / 1.1)
        q_tmpl = np.zeros(int(4.0 * sr), dtype=np.float64)
        q_tmpl[:len(t_p)] = 180.0 * np.sin(2.0 * np.pi * 6.0 * t_p) * np.hanning(len(t_p))
        q_tmpl[int(1.4 * sr):int(1.4 * sr) + len(t_s)] = (
            190.0 * np.sin(2.0 * np.pi * 4.5 * t_s) * s_env
        )
        # Place 3 repeating quakes at t0 + (45, 110, 260) s (stream starts at t0 - 40 s)
        for q_off in (45.0, 110.0, 260.0):
            for s_idx, tr in enumerate(st):
                i0 = int(round((q_off + 40.0 + 0.03 * s_idx) * sr))
                tr.data[i0:i0 + len(q_tmpl)] += q_tmpl

        # Ultra-short 0.15 s click at t0 + 80 s (high enough to trigger STA/LTA, D_env < 0.7 s)
        t_ck = np.arange(int(0.15 * sr)) / sr
        click_sig = 220.0 * np.sin(2.0 * np.pi * 8.0 * t_ck) * np.hanning(len(t_ck))
        for tr in st:
            i0 = int(round((80.0 + 40.0) * sr))
            tr.data[i0:i0 + len(click_sig)] += click_sig

        # 25 s steady constant-amplitude tremor starting at t0 + 174 s (just 6 s before
        # sub-window boundary t0 + 180 s! With winlen=256, atrig=7.68 s so sub-window 1
        # stream ends at t0 + 187.68 s -> only 13.7 s after onset, forcing boundary tail extraction!)
        t_tr = np.arange(int(25.0 * sr)) / sr
        tremor_sig = 45.0 * np.sin(2.0 * np.pi * 5.0 * t_tr) + 20.0 * np.sin(2.0 * np.pi * 7.3 * t_tr)
        for tr in st:
            i0 = int(round((174.0 + 40.0) * sr))
            tr.data[i0:i0 + len(tremor_sig)] += tremor_sig + rng_m.normal(0.0, 2.0, len(tremor_sig))

        # 7a. TraceDisplay compute_network_triggers_and_qc() with show_qc_classification=False
        #     proves Layer 2 envelope filter runs independently of show_qc_classification!
        td_params = {
            'apply_redpy_bandpass': False,
            'trigalg': 'classicstalta',
            'swin': 0.5,
            'lwin': 6.0,
            'trigon': 3.0,
            'trigoff': 1.8,
            'nstac': 2,
            'winlen_sec': 2.56,
            'show_qc_classification': False,
            'env_min_duration': 1.2,
            'env_max_duration': 12.0,
            'env_snr_factor': 2.5,
            'env_smooth_sec': 0.25,
            'env_gap_tolerance_sec': 2.0,
            'env_noise_pre_sec': 10.0,
        }
        td_res = trig_mod.compute_network_triggers_and_qc(st, td_params)
        statuses = [t['status'] for t in td_res['network_triggers']]
        self.assertIn('short_env', statuses, f"Expected short_env in {statuses}")
        self.assertIn('long_env', statuses, f"Expected long_env in {statuses}")
        self.assertEqual(statuses.count('accept'), 3, f"Expected 3 accepted quakes, got {statuses}")
        for t in td_res['network_triggers']:
            self.assertTrue(np.isfinite(t['env_duration_sec']))
            if t['status'] == 'accept':
                self.assertGreater(t['env_duration_sec'], 3.2)
                self.assertLess(t['env_duration_sec'], 5.0)
            elif t['status'] == 'short_env':
                self.assertLess(t['env_duration_sec'], 1.2)
            elif t['status'] == 'long_env':
                self.assertGreater(t['env_duration_sec'], 20.0)

        # 7b. Headless RedpyTriggerViewNode rendering with viewport culling + 2000-patch cap
        if psysmon.wx_available:
            fig = mpl_fig.Figure()
            ax = fig.add_subplot(111)

            class _ProxyNode:
                _clear_dynamic_artists = trig_mod.RedpyTriggerViewNode._clear_dynamic_artists
                plot = trig_mod.RedpyTriggerViewNode.plot

                def __init__(self, axes):
                    self.axes = axes
                    self.cft_line = None
                    self.trigon_line = None
                    self.trigoff_line = None
                    self._dynamic_artists = []

            vnode = _ProxyNode(ax)
            # 2500 in-viewport rejected short spans + 100 off-viewport spans -> must cap at 2000!
            many_short = [(1000.0 + i * 0.01, 1000.0 + i * 0.01 + 0.005) for i in range(2500)]
            many_short += [(500.0 + i, 500.5 + i) for i in range(100)]
            vnode.plot(
                cft_pair=(np.linspace(1000.0, 1060.0, 200), np.ones(200) * 1.5),
                channel_onsets=[(1010.0, 1012.0)],
                network_triggers=[
                    {'timestamp': 1010.0, 'status': 'accept', 'win_start': 1009.0, 'win_end': 1015.0,
                     'mean_fi': 0.2, 'max_k_data': 10.0, 'env_duration_sec': 4.1},
                    {'timestamp': 1020.0, 'status': 'short_env', 'win_start': 1019.0, 'win_end': 1025.0,
                     'mean_fi': float('nan'), 'max_k_data': float('nan'), 'env_duration_sec': 0.3},
                    {'timestamp': 1030.0, 'status': 'long_env', 'win_start': 1029.0, 'win_end': 1035.0,
                     'mean_fi': float('nan'), 'max_k_data': float('nan'), 'env_duration_sec': 25.0},
                ],
                params={'trigon': 3.0, 'trigoff': 1.8, 'show_channel_triggers': True, 'show_qc_labels': True},
                rejected_short_onsets=many_short,
                rejected_long_onsets=[(1030.0, 1045.0)],
                x_limits=(1000.0, 1060.0),
            )
            # 1 accepted + 2000 capped short + 1 long + 3 vlines + 1 corr span + 3 text labels = 2009
            self.assertLessEqual(len(vnode._dynamic_artists), 2015)
            label_texts = [t.get_text() for t in ax.texts]
            self.assertTrue(any('D=4.1s' in txt for txt in label_texts))
            self.assertTrue(any('SHORT_ENV' in txt and 'D=0.3s' in txt for txt in label_texts))
            self.assertTrue(any('LONG_ENV' in txt and 'D=25.0s' in txt for txt in label_texts))

        # 8. JSON Preset Round-Trip (all 9 duration keys) + Live RedpyDetectorNode Backfill +
        #    Pure redpy_settings.cfg + Dynamic Buffers + deepcopy + Pickle/JSON Serialization
        with tempfile.TemporaryDirectory() as tmpdir:
            preset_path = os.path.join(tmpdir, 'duration_preset.json')
            preset_in = {
                'trigalg': 'classicstalta',
                'swin': 0.5,
                'lwin': 6.0,
                'trigon': 3.0,
                'trigoff': 1.8,
                'nstac': 2,
                'winlen_sec': 2.56,
                'samprate': 100.0,
                'fmin': 1.0,
                'fmax': 15.0,
                'min_trigger_length': 0.0,
                'max_trigger_length': 0.0,
                'delete_long_trigger': True,
                'env_min_duration': 1.2,
                'env_max_duration': 12.0,
                'env_snr_factor': 2.5,
                'env_smooth_sec': 0.25,
                'env_gap_tolerance_sec': 2.0,
                'env_noise_pre_sec': 10.0,
            }
            save_trigger_preset(preset_path, preset_in)
            preset_out = load_trigger_preset(preset_path)
            for k in DURATION_PRESET_KEYS:
                self.assertIn(k, preset_out, f"Missing duration key '{k}' after preset round-trip")
                self.assertEqual(preset_out[k], preset_in[k])

            project = _make_mock_project(
                [('STA1', '00', 47.1, 11.1), ('STA2', '00', 47.2, 11.2), ('STA3', '00', 47.3, 11.3)],
                data_dir=tmpdir,
            )
            channels = _make_mock_channels(stations)
            det_node = RedpyDetectorNode(project=project)
            _configure_fast_detector_node(
                det_node,
                groupname='l2_env',
                winlen_sec=2.56,
                samprate=100.0,
                nsec=180,  # forces sub-window boundary right inside the 25 s tremor!
                skip_redpy_filter=True,
                generate_outputs=False,
                export_result_bag=False,
            )
            # Dynamic buffer test: disabled vs preset-enabled (and large env_max_duration)
            post_off = det_node.post_stream_length
            det_node.pref_manager.set_value('trigger_preset_file', preset_path)
            post_on = det_node.post_stream_length
            self.assertGreater(post_on, post_off, "post_stream_length must expand for active envelope preset")

            # Verify Pickle & pSysmon CollectionFileEncoder round-trip with new v0.2.1 PrefItems
            det_node.pref_manager.set_value('env_min_duration', 1.2)
            det_node.pref_manager.set_value('env_max_duration', 12.0)
            det_node.pref_manager.set_value('env_noise_pre_sec', 10.0)
            unpickled = pickle.loads(pickle.dumps(det_node))
            self.assertAlmostEqual(unpickled.pref_manager.get_value('env_min_duration'), 1.2)
            self.assertAlmostEqual(unpickled.pref_manager.get_value('env_noise_pre_sec'), 10.0)
            encoded = json.dumps(det_node, cls=json_util.CollectionFileEncoder)
            self.assertNotIn('MISSING CONVERTER', encoded)
            decoded = json.loads(encoded, cls=json_util.get_collection_decoder('1.0.0'))
            self.assertAlmostEqual(decoded.pref_manager.get_value('env_max_duration'), 12.0)
            self.assertAlmostEqual(decoded.pref_manager.get_value('env_smooth_sec'), 0.25)

            # Execute live backfill!
            det_node.initialize()
            det_node.execute(stream=st, process_limits=(t0, t1), channels=channels, output_dir=tmpdir)
            env_stats = dict(det_node._adapter.window_duration_stats)
            cfg_path = det_node._cfg_path

            # Verify PsysmonWaveformAdapter.__deepcopy__ preserves duration_params
            dup_adapter = copy.deepcopy(det_node._adapter)
            self.assertEqual(dup_adapter.duration_params['env_max_duration'], 12.0)
            self.assertEqual(dup_adapter.window_duration_stats['env_rejected_long'], 0)

            det_node.cleanup()

            # Verify redpy_settings.cfg has ZERO adapter-only duration keys & parses cleanly in REDPy!
            parser = configparser.ConfigParser()
            parser.read(cfg_path, encoding='utf-8-sig')
            cfg_keys = set(parser.options('Settings'))
            for k in DURATION_PRESET_KEYS:
                self.assertNotIn(k, cfg_keys, f"Adapter-only key '{k}' leaked into redpy_settings.cfg!")
            rcfg = Config(cfg_path)
            self.assertEqual(rcfg.get('nsta'), 3)

            # Verify both the 0.15 s click AND the boundary-crossing 25 s tremor were rejected!
            self.assertGreaterEqual(env_stats['env_rejected_short'], 1)
            self.assertGreaterEqual(env_stats['env_rejected_long'], 1)

            det = Detector(configfile=cfg_path, verbose=False, opened=True)
            try:
                self.assertEqual(len(det), 1, "Only the 3 repeating 4.0 s quakes should form 1 family")
                self.assertEqual(len(det.get('ttable')), 3, "Short click and boundary 25 s tremor must be rejected")
            finally:
                det.close()

        # Final hygiene check: upstream /home/db/Software/REDPy remains 100% clean
        res = subprocess.run(
            ['git', '-C', '/home/db/Software/REDPy', 'status', '--short'],
            capture_output=True, text=True, check=True,
        )
        self.assertEqual(res.stdout.strip(), '', f"Upstream REDPy modified: {res.stdout}")

    # ------------------------------------------------------------------
    # Test 24: winlen_sec, PocketFFT Snapping & Auto Native samprate=0.0
    # ------------------------------------------------------------------
    def test_24_winlen_sec_fast_fft_and_auto_samprate(self):
        import configparser
        import unittest.mock as mock
        from redpy.config import Config
        from redpy.detector import Detector

        import psysmon
        import psysmon.core.json_util as json_util
        import psysmon_redpy.plugins_redpy_trigger as trig_mod
        import psysmon_redpy.redpy_adapter as adapter_mod
        from psysmon_redpy.redpy_detector import RedpyDetectorNode
        from psysmon_redpy.redpy_utils import (
            DEFAULT_WINLEN_SEC,
            TRIGGER_PRESET_KEYS,
            detect_stream_samprate,
            load_trigger_preset,
            save_trigger_preset,
            winlen_sec_to_samples,
            write_redpy_config,
        )

        # 1. winlen_sec_to_samples() across standard seismic rates, prime guard & clamps
        self.assertIn('winlen_sec', TRIGGER_PRESET_KEYS)
        self.assertNotIn('winlen', TRIGGER_PRESET_KEYS)
        self.assertAlmostEqual(DEFAULT_WINLEN_SEC, 10.0)

        for sr, expected in (
            (50.0, 500),
            (100.0, 1000),
            (125.0, 1250),
            (200.0, 2000),
            (250.0, 2500),
            (400.0, 4000),
            (500.0, 5000),
        ):
            w = winlen_sec_to_samples(10.0, sr)
            self.assertEqual(w, expected, f"Expected exact {expected} at {sr} Hz, got {w}")
            self.assertEqual(w % 2, 0)

        # Odd raw (2.5 s * 250 Hz = 625) -> even PocketFFT fast length 640
        self.assertEqual(winlen_sec_to_samples(2.5, 250.0), 640)
        # Prime guard: 7.34 s * 100 Hz = 734 (2 * 367) -> 750
        self.assertEqual(winlen_sec_to_samples(7.34, 100.0), 750)
        # Minimum clamp: 0.2 s * 100 Hz = 20 -> 64
        self.assertEqual(winlen_sec_to_samples(0.2, 100.0), 64)
        # Validation errors
        with self.assertRaises(ValueError):
            winlen_sec_to_samples(10.0, 0.0)
        with self.assertRaises(ValueError):
            winlen_sec_to_samples(0.0, 100.0)

        # 2. detect_stream_samprate(): jitter snap, expected_scnls, '' <-> 'XX', heterogeneous min
        t_det = UTCDateTime('2025-12-20T00:00:00')
        st_200 = _build_synthetic_stream(t_det, duration=10.0, sr=200.0, stations=('STA1', 'STA2'), seed=2401)
        self.assertAlmostEqual(detect_stream_samprate(st_200), 200.0)

        # Sub-1e-5 MiniSEED float jitter must snap cleanly without heterogeneous warning
        st_jit = st_200.copy()
        st_jit[1].stats.sampling_rate = 199.99999998
        log_det = logging.getLogger('test_24_detect')
        h_det = _ListLogHandler()
        log_det.setLevel(logging.INFO)
        log_det.addHandler(h_det)
        try:
            sr_jit = detect_stream_samprate(st_jit, log=log_det)
            self.assertAlmostEqual(sr_jit, 200.0, places=6)
            self.assertEqual(len(h_det.messages), 0, f"Unexpected warning on jitter: {h_det.messages}")

            # Unselected 10 Hz SOH trace must be ignored when expected_scnls is provided
            tr_soh = Trace(
                data=np.ones(100, dtype=np.float64),
                header={
                    'network': 'XX', 'station': 'STA1', 'location': '00',
                    'channel': 'SOH', 'starttime': t_det, 'sampling_rate': 10.0,
                },
            )
            tr_deg = Trace(
                data=np.ones(1, dtype=np.float64),  # npts < 2 must be ignored
                header={
                    'network': 'XX', 'station': 'STA1', 'location': '00',
                    'channel': 'EHZ', 'starttime': t_det, 'sampling_rate': 10.0,
                },
            )
            st_with_soh = st_200.copy() + Stream([tr_soh, tr_deg])
            expected = [('STA1', 'EHZ', 'XX', '00'), ('STA2', 'EHZ', 'XX', '00')]
            self.assertAlmostEqual(
                detect_stream_samprate(st_with_soh, expected_scnls=expected, log=log_det),
                200.0,
            )

            # Empty network '' <-> 'XX' normalization
            st_empty_net = st_200.copy()
            for tr in st_empty_net:
                tr.stats.network = ''
            self.assertAlmostEqual(
                detect_stream_samprate(st_empty_net, expected_scnls=expected, log=log_det),
                200.0,
            )

            # Heterogeneous matching streams -> returns min(rates) with WARNING
            st_het = Stream([
                _build_synthetic_stream(t_det, duration=10.0, sr=100.0, stations=('STA1',), seed=2402)[0],
                _build_synthetic_stream(t_det, duration=10.0, sr=200.0, stations=('STA2',), seed=2403)[0],
            ])
            sr_het = detect_stream_samprate(st_het, expected_scnls=expected, log=log_det)
            self.assertAlmostEqual(sr_het, 100.0)
            self.assertTrue(
                any('heterogeneous' in m.lower() for m in h_det.messages),
                f"Expected heterogeneous rate warning, got {h_det.messages}",
            )
        finally:
            log_det.removeHandler(h_det)
        self.assertIsNone(detect_stream_samprate(Stream()))

        # 3. TraceDisplay compute_network_triggers_and_qc() on 200/250/400 Hz, mixed-rate,
        #    outage station (zero-copy QC), and O(W) _gap_check_triggers()
        for sr_td, exp_w in ((200.0, 500), (250.0, 640), (400.0, 1000)):
            st_td = _build_synthetic_stream(
                t_det, duration=120.0, sr=sr_td, stations=('STA1', 'STA2', 'STA3'),
                family1_offsets=(45.0, 80.0), seed=2410 + int(sr_td),
            )
            td_params = {
                'apply_redpy_bandpass': False,
                'samprate': 0.0,
                'trigalg': 'classicstalta',
                'swin': 0.5,
                'lwin': 5.0,
                'trigon': 2.5,
                'trigoff': 1.5,
                'nstac': 2,
                'winlen_sec': 2.5,
                'show_qc_classification': True,
                'kurtwin': 4.0,
                'kurtmax': 80.0,
                'kurtfmax': 150.0,
                'oratiomax': 0.25,
                'filomin': 1.0,
                'filomax': 2.5,
                'fiupmin': 5.0,
                'fiupmax': 10.0,
                'telefi': -1.5,
                'teleok': 2,
                'enforce_edge_margin': False,
            }
            res_td = trig_mod.compute_network_triggers_and_qc(st_td, td_params)
            self.assertAlmostEqual(res_td['effective_samprate'], sr_td)
            self.assertEqual(res_td['effective_winlen'], exp_w)
            self.assertAlmostEqual(res_td['effective_winlen_sec'], exp_w / sr_td, places=6)
            self.assertGreaterEqual(len(res_td['network_triggers']), 2)
            for nt in res_td['network_triggers']:
                self.assertAlmostEqual(nt['win_end'] - nt['win_start'], exp_w / sr_td, places=5)
                self.assertTrue(np.isfinite(nt['mean_fi']))

        # Mixed-rate (100 Hz + 200 Hz + 200 Hz) + Outage station (STA3 absent around trigger)
        st_mix = Stream([
            _build_synthetic_stream(
                t_det, duration=120.0, sr=100.0, stations=('STA1',),
                family1_offsets=(50.0,), seed=2420,
            )[0],
            _build_synthetic_stream(
                t_det, duration=120.0, sr=200.0, stations=('STA2',),
                family1_offsets=(50.0,), seed=2421,
            )[0],
            # STA3 only covers [0, 20 s] -> completely absent at t=50 s!
            _build_synthetic_stream(
                t_det, duration=20.0, sr=200.0, stations=('STA3',), seed=2422,
            )[0],
        ])
        res_mix = trig_mod.compute_network_triggers_and_qc(st_mix, td_params)
        self.assertAlmostEqual(res_mix['effective_samprate'], 100.0)
        self.assertGreaterEqual(len(res_mix['network_triggers']), 1)
        self.assertTrue(np.isfinite(res_mix['network_triggers'][0]['mean_fi']))

        # O(W) _gap_check_triggers() rejects pre-trigger zero and >20% window zeros
        st_gap = _build_synthetic_stream(t_det, duration=60.0, sr=100.0, stations=('STA1', 'STA2'), seed=2425)
        for tr in st_gap:
            tr.data[np.abs(tr.data) < 1e-9] = 1.0  # ensure clean non-zero background
        # Inject pre-trigger zero inside [trig - 0.01*W, trig] before t=15 s,
        # and >20% zero gap inside t=35 s window on both stations
        for tr in st_gap:
            tr.data[int(14.99 * 100)] = 0.0
            tr.data[int(35.0 * 100):int(36.0 * 100)] = 0.0
        gap_ids = [tr.id for tr in st_gap]
        kept_trigs = trig_mod._gap_check_triggers(
            [
                {'time': t_det + 15.0, 'trace_ids': gap_ids},
                {'time': t_det + 25.0, 'trace_ids': gap_ids},
                {'time': t_det + 35.0, 'trace_ids': gap_ids},
            ],
            st_gap,
            winlen_sec=2.56,
            nstac=2,
        )
        self.assertEqual([t['time'] for t in kept_trigs], [t_det + 25.0])

        # 4. RedpyTriggerView defaults, _prepare_preset_params & _log_analysis_summary
        if psysmon.wx_available:
            plugin = trig_mod.RedpyTriggerView()
            self.assertAlmostEqual(plugin.pref_manager.get_value('winlen_sec'), 10.0)
            self.assertAlmostEqual(plugin.pref_manager.get_value('samprate'), 0.0)
            plugin.pref_manager.set_value('winlen_sec', 6.5)

            # Filter Preview unchecked -> omit samprate/fmin/fmax, keep winlen_sec
            plugin.pref_manager.set_value('apply_redpy_bandpass', False)
            p_off = plugin._prepare_preset_params()
            self.assertAlmostEqual(p_off['winlen_sec'], 6.5)
            for k in ('samprate', 'fmin', 'fmax'):
                self.assertNotIn(k, p_off)

            # Filter Preview checked -> include samprate/fmin/fmax & winlen_sec
            plugin.pref_manager.set_value('apply_redpy_bandpass', True)
            plugin.pref_manager.set_value('samprate', 200.0)
            p_on = plugin._prepare_preset_params()
            self.assertAlmostEqual(p_on['samprate'], 200.0)
            self.assertIn('fmin', p_on)
            self.assertIn('fmax', p_on)

            # _log_analysis_summary emits concise INFO line
            h_plg = _ListLogHandler()
            prev_plg_lvl = plugin.logger.level
            plugin.logger.setLevel(logging.INFO)
            plugin.logger.addHandler(h_plg)
            try:
                plugin._log_analysis_summary({
                    'network_triggers': [{'time': t_det}],
                    'effective_samprate': 250.0,
                    'effective_winlen': 2500,
                    'effective_winlen_sec': 10.0,
                })
                joined_plg = '\n'.join(h_plg.messages)
                self.assertIn('1 triggers', joined_plg)
                self.assertIn('fs=250.00 Hz', joined_plg)
                self.assertIn('winlen=2500 smp', joined_plg)
            finally:
                plugin.logger.removeHandler(h_plg)
                plugin.logger.setLevel(prev_plg_lvl)

        # 5. write_redpy_config(): auto samprate validation, strict Nyquist clamp,
        #    Option A skip_redpy_filter FI expansion, FI bin resolution warning, pure .cfg
        with tempfile.TemporaryDirectory() as tmpdir:
            chan_meta = {
                'nsta': 2,
                'station': ['S1', 'S2'],
                'channel': ['EHZ', 'EHZ'],
                'network': ['XX', 'XX'],
                'location': ['00', '00'],
                'stalats': [47.1, 47.2],
                'stalons': [11.1, 11.2],
            }
            # samprate=0.0 without detected_samprate raises ValueError
            with self.assertRaises(ValueError):
                write_redpy_config(
                    pref_source={'samprate': 0.0, 'winlen_sec': 10.0},
                    cfg_path=os.path.join(tmpdir, 'err.cfg'),
                    h5_path=os.path.join(tmpdir, 'err.h5'),
                    runs_dir=os.path.join(tmpdir, 'runs'),
                    groupname='err',
                    channel_meta=chan_meta,
                )

            # 250 Hz auto + winlen_sec=10.0 -> winlen=2500, zero 'winlen_sec' in .cfg
            cfg_250, written_250 = write_redpy_config(
                pref_source={'samprate': 0.0, 'winlen_sec': 10.0},
                cfg_path=os.path.join(tmpdir, 'sr250.cfg'),
                h5_path=os.path.join(tmpdir, 'sr250.h5'),
                runs_dir=os.path.join(tmpdir, 'runs'),
                groupname='sr250',
                channel_meta=chan_meta,
                detected_samprate=250.0,
            )
            self.assertAlmostEqual(written_250['samprate'], 250.0)
            self.assertEqual(written_250['winlen'], 2500)
            parser = configparser.ConfigParser()
            parser.read(cfg_250, encoding='utf-8-sig')
            self.assertNotIn('winlen_sec', set(parser.options('Settings')))
            self.assertEqual(Config(cfg_250).get('winlen'), 2500)

            # 20 Hz strict-Nyquist guard: fmax=10.0 >= Nyquist(10.0) -> 9.5 Hz
            _, written_20 = write_redpy_config(
                pref_source={'samprate': 0.0, 'winlen_sec': 10.0, 'fmin': 1.0, 'fmax': 10.0, 'fiupmax': 10.0},
                cfg_path=os.path.join(tmpdir, 'sr20.cfg'),
                h5_path=os.path.join(tmpdir, 'sr20.h5'),
                runs_dir=os.path.join(tmpdir, 'runs'),
                groupname='sr20',
                channel_meta=chan_meta,
                detected_samprate=20.0,
            )
            self.assertAlmostEqual(written_20['fmax'], 9.5, places=4)
            self.assertLessEqual(written_20['fiupmax'], 9.5 + 1e-6)

            # Option A: skip_redpy_filter=True expands unused fmin/fmax for high-rate FI bands
            log_cfg = logging.getLogger('test_24_cfg')
            h_cfg = _ListLogHandler()
            log_cfg.setLevel(logging.INFO)
            log_cfg.addHandler(h_cfg)
            try:
                _, written_opt_a = write_redpy_config(
                    pref_source={
                        'samprate': 0.0, 'winlen_sec': 5.0,
                        'fmin': 1.0, 'fmax': 10.0,
                        'filomin': 0.5, 'filomax': 3.0, 'fiupmin': 8.0, 'fiupmax': 30.0,
                    },
                    cfg_path=os.path.join(tmpdir, 'opt_a.cfg'),
                    h5_path=os.path.join(tmpdir, 'opt_a.h5'),
                    runs_dir=os.path.join(tmpdir, 'runs'),
                    groupname='opt_a',
                    channel_meta=chan_meta,
                    detected_samprate=400.0,
                    skip_redpy_filter=True,
                    log=log_cfg,
                )
                self.assertAlmostEqual(written_opt_a['fmin'], 0.5)
                self.assertAlmostEqual(written_opt_a['fmax'], 30.0)
                self.assertAlmostEqual(written_opt_a['filomin'], 0.5)
                self.assertAlmostEqual(written_opt_a['fiupmax'], 30.0)
                self.assertTrue(any('skip_redpy_filter=true' in m.lower() for m in h_cfg.messages))

                # Compare skip_redpy_filter=False -> still clamps fiupmax to active fmax=10.0
                _, written_no_skip = write_redpy_config(
                    pref_source={
                        'samprate': 0.0, 'winlen_sec': 5.0,
                        'fmin': 1.0, 'fmax': 10.0,
                        'filomin': 0.5, 'filomax': 3.0, 'fiupmin': 8.0, 'fiupmax': 30.0,
                    },
                    cfg_path=os.path.join(tmpdir, 'no_skip.cfg'),
                    h5_path=os.path.join(tmpdir, 'no_skip.h5'),
                    runs_dir=os.path.join(tmpdir, 'runs'),
                    groupname='no_skip',
                    channel_meta=chan_meta,
                    detected_samprate=400.0,
                    skip_redpy_filter=False,
                    log=log_cfg,
                )
                self.assertAlmostEqual(written_no_skip['fmax'], 10.0)
                self.assertAlmostEqual(written_no_skip['fiupmax'], 10.0)

                # FI FFT-bin resolution warning for very short winlen_sec
                # (winlen=64 @ 100 Hz -> 0.64 s, int(1.6*0.64)==int(2.5*0.64)==1 -> 0 bins!)
                h_cfg.records.clear()
                write_redpy_config(
                    pref_source={
                        'samprate': 0.0, 'winlen_sec': 0.5,
                        'fmin': 1.0, 'fmax': 10.0,
                        'filomin': 1.6, 'filomax': 2.5, 'fiupmin': 5.0, 'fiupmax': 10.0,
                    },
                    cfg_path=os.path.join(tmpdir, 'fi_warn.cfg'),
                    h5_path=os.path.join(tmpdir, 'fi_warn.h5'),
                    runs_dir=os.path.join(tmpdir, 'runs'),
                    groupname='fi_warn',
                    channel_meta=chan_meta,
                    detected_samprate=100.0,
                    log=log_cfg,
                )
                self.assertTrue(
                    any('fft bin' in m.lower() for m in h_cfg.messages),
                    f"Expected FI FFT bin resolution warning, got {h_cfg.messages}",
                )
            finally:
                log_cfg.removeHandler(h_cfg)

        # 6. Live RedpyDetectorNode end-to-end backfills with default samprate=0.0 (auto)
        stations = ('STA1', 'STA2', 'STA3')
        channels = _make_mock_channels(stations)

        # Default preferences check + Pickle & CollectionFileEncoder round-trip
        fresh_node = RedpyDetectorNode()
        self.assertAlmostEqual(fresh_node.pref_manager.get_value('samprate'), 0.0)
        self.assertAlmostEqual(fresh_node.pref_manager.get_value('winlen_sec'), 10.0)
        fresh_node.pref_manager.set_value('winlen_sec', 7.5)
        unpickled = pickle.loads(pickle.dumps(fresh_node))
        self.assertAlmostEqual(unpickled.pref_manager.get_value('samprate'), 0.0)
        self.assertAlmostEqual(unpickled.pref_manager.get_value('winlen_sec'), 7.5)
        encoded = json.dumps(fresh_node, cls=json_util.CollectionFileEncoder)
        self.assertNotIn('MISSING CONVERTER', encoded)
        decoded = json.loads(encoded, cls=json_util.get_collection_decoder('1.0.0'))
        self.assertAlmostEqual(decoded.pref_manager.get_value('samprate'), 0.0)
        self.assertAlmostEqual(decoded.pref_manager.get_value('winlen_sec'), 7.5)

        # 6a. 200 Hz auto backfill + MiniSEED jitter trace (199.99999998 Hz):
        #     verifies HDF5 samprate=200.0, winlen=500, family formed, and NO Trace.resample call!
        with tempfile.TemporaryDirectory() as tmpdir:
            project = _make_mock_project(
                [('STA1', '00', 47.1, 11.1), ('STA2', '00', 47.2, 11.2), ('STA3', '00', 47.3, 11.3)],
                data_dir=tmpdir,
            )
            t0 = UTCDateTime('2025-12-21T00:00:00')
            t1 = t0 + 600.0
            st_200_run = _build_synthetic_stream(
                t0 - 30.0, duration=660.0, sr=200.0, stations=stations,
                family1_offsets=(120.0, 260.0, 420.0), seed=2430,
            )
            st_200_run[1].stats.sampling_rate = 199.99999998

            node_200 = RedpyDetectorNode(project=project)
            _configure_fast_detector_node(
                node_200,
                groupname='auto200',
                samprate=0.0,
                winlen_sec=2.5,
                skip_redpy_filter=False,
                generate_outputs=False,
                export_result_bag=False,
            )
            with mock.patch.object(Trace, 'resample', wraps=Trace.resample) as spy_resample:
                node_200.initialize()
                node_200.execute(stream=st_200_run, process_limits=(t0, t1), channels=channels, output_dir=tmpdir)
                cfg_200 = node_200._cfg_path
                node_200.cleanup()
                self.assertEqual(
                    spy_resample.call_count, 0,
                    "MiniSEED clock jitter must snap without triggering Fourier Trace.resample()",
                )

            det_200 = Detector(configfile=cfg_200, verbose=False, opened=True)
            try:
                self.assertAlmostEqual(det_200.get('samprate'), 200.0)
                self.assertEqual(det_200.get('winlen'), 500)
                self.assertGreaterEqual(len(det_200), 1)
            finally:
                det_200.close()

        # 6b. 250 Hz auto backfill (winlen_sec=2.5 -> 625 -> 640), _cached_timing_params,
        #     pre-Window-1 upper-bound buffer, and resume_existing pre-Window-1 .cfg read!
        with tempfile.TemporaryDirectory() as tmpdir:
            project = _make_mock_project(
                [('STA1', '00', 47.1, 11.1), ('STA2', '00', 47.2, 11.2), ('STA3', '00', 47.3, 11.3)],
                data_dir=tmpdir,
            )
            t0 = UTCDateTime('2025-12-22T00:00:00')
            t1 = t0 + 600.0
            st_250_run = _build_synthetic_stream(
                t0 - 30.0, duration=660.0, sr=250.0, stations=stations,
                family1_offsets=(120.0, 260.0, 420.0), seed=2440,
            )

            node_250 = RedpyDetectorNode(project=project)
            _configure_fast_detector_node(
                node_250,
                groupname='auto250',
                samprate=0.0,
                winlen_sec=2.5,
                lwin=5.0,
                generate_outputs=False,
                export_result_bag=False,
            )
            # Before Window 1: auto mode uses upper-bound >= 3.0 * max(2.5*1.12, 3.2) + 5.0
            pre_before = node_250.post_stream_length
            self.assertGreaterEqual(pre_before, 3.0 * 3.2 + 5.0 - 1e-6)

            node_250.initialize()
            try:
                node_250.execute(stream=st_250_run, process_limits=(t0, t1), channels=channels, output_dir=tmpdir)
                cached_tp = node_250._cached_timing_params
                cfg_250 = node_250._cfg_path
            finally:
                node_250.cleanup()

            self.assertIsNotNone(cached_tp)
            for got_v, exp_v in zip(cached_tp, (7.68, 3.84, 5.0, 0.0, 0.0, 0.0)):
                self.assertAlmostEqual(got_v, exp_v, places=6)

            det_250 = Detector(configfile=cfg_250, verbose=False, opened=True)
            try:
                self.assertAlmostEqual(det_250.get('samprate'), 250.0)
                self.assertEqual(det_250.get('winlen'), 640)
                self.assertGreaterEqual(len(det_250), 1)
            finally:
                det_250.close()

            # Verify resume_existing reads winlen=640, samprate=250.0 from .cfg BEFORE Window 1
            node_res = RedpyDetectorNode(project=project)
            _configure_fast_detector_node(
                node_res,
                groupname='auto250',
                run_mode='resume_existing',
                existing_redpy_dir=tmpdir,
                samprate=0.0,
                winlen_sec=10.0,  # deliberately different from saved .cfg
                lwin=8.0,
                generate_outputs=False,
                export_result_bag=False,
            )
            res_tp = node_res._effective_timing_params()
            for got_v, exp_v in zip(res_tp, (7.68, 3.84, 5.0, 0.0, 0.0, 0.0)):
                self.assertAlmostEqual(got_v, exp_v, places=6)

        # 6c. Late lower-rate (50 Hz) station appearing in Window 2 when fmax=30.0 Hz
        #     and skip_redpy_filter=False must resample cleanly with WARNING (no butter crash!)
        with tempfile.TemporaryDirectory() as tmpdir:
            project = _make_mock_project(
                [('STA1', '00', 47.1, 11.1), ('STA2', '00', 47.2, 11.2), ('STA3', '00', 47.3, 11.3)],
                data_dir=tmpdir,
            )
            t0 = UTCDateTime('2025-12-23T00:00:00')
            t1 = t0 + 300.0
            t2 = t1 + 300.0
            st_w1 = _build_synthetic_stream(
                t0 - 30.0, duration=360.0, sr=200.0, stations=('STA1', 'STA2'),
                family1_offsets=(100.0, 200.0), seed=2450,
            )
            st_w2_hi = _build_synthetic_stream(
                t1 - 30.0, duration=360.0, sr=200.0, stations=('STA1', 'STA2'),
                family1_offsets=(100.0, 200.0), seed=2451,
            )
            st_w2_lo = _build_synthetic_stream(
                t1 - 30.0, duration=360.0, sr=50.0, stations=('STA3',),
                family1_offsets=(100.0, 200.0), seed=2452,
            )
            st_w2 = st_w2_hi + st_w2_lo

            node_late = RedpyDetectorNode(project=project)
            _configure_fast_detector_node(
                node_late,
                groupname='late_sr',
                samprate=0.0,
                winlen_sec=2.5,
                fmin=1.0,
                fmax=30.0,
                fiupmax=30.0,
                skip_redpy_filter=False,
                generate_outputs=False,
                export_result_bag=False,
            )
            h_adp = _ListLogHandler()
            adapter_mod.logger.addHandler(h_adp)
            try:
                node_late.initialize()
                node_late.execute(stream=st_w1, process_limits=(t0, t1), channels=channels, output_dir=tmpdir)
                node_late.execute(stream=st_w2, process_limits=(t1, t2), channels=channels, output_dir=tmpdir)
                node_late.cleanup()
                self.assertTrue(
                    any('nyquist <= fmax' in m.lower() for m in h_adp.messages),
                    f"Expected late lower-rate station resample warning, got {h_adp.messages}",
                )
            finally:
                adapter_mod.logger.removeHandler(h_adp)

    # ------------------------------------------------------------------
    # Test 25: TraceDisplay JSON Trigger Preset Import & Flush Polish
    # ------------------------------------------------------------------
    def test_25_tracedisplay_preset_import(self):
        import psysmon
        import psysmon_redpy.plugins_redpy_trigger as trig_mod
        from psysmon_redpy.redpy_utils import load_trigger_preset, save_trigger_preset

        with tempfile.TemporaryDirectory() as tmpdir:
            # 1. save_trigger_preset rounds FloatSpin IEEE-754 stepping noise cleanly
            p_round = os.path.join(tmpdir, 'rounded.json')
            save_trigger_preset(p_round, {
                'swin': 0.49999999999999994,
                'trigon': 2.4000000000000004,
                'delete_long_trigger': True,
                'nstac': 3,
            })
            with open(p_round, 'r', encoding='utf-8') as fp:
                raw_saved = json.load(fp)
            self.assertEqual(raw_saved['swin'], 0.5)
            self.assertEqual(raw_saved['trigon'], 2.4)
            self.assertIs(raw_saved['delete_long_trigger'], True)
            self.assertEqual(raw_saved['nstac'], 3)

            if not psysmon.wx_available:
                return

            plugin = trig_mod.RedpyTriggerView()
            # Verify Load Trigger Preset ActionItem is registered in Display & Actions
            action_names = [
                item.name
                for page in plugin.pref_manager.pages
                for grp in page.groups
                for item in grp.items
            ]
            self.assertIn('load_preset', action_names)
            self.assertIn('save_preset', action_names)

            # Customize display-only toggles so we prove preset import preserves them
            plugin.pref_manager.set_value('show_qc_labels', True)
            plugin.pref_manager.set_value('y_scale', 'log')
            plugin.pref_manager.set_value('show_corr_window', False)
            self.assertFalse(plugin.pref_manager.get_value('apply_redpy_bandpass'))

            # Track active-view redraw calls
            redraw_calls = []
            plugin.active = True
            plugin.parent = SimpleNamespace(
                project=SimpleNamespace(projectDir=tmpdir),
                displayManager=object(),
                dataManager=object(),
            )
            plugin.plot = lambda dm, data: redraw_calls.append((dm, data))

            # 2. Full filter preset (with fmin/fmax/samprate) -> flips apply_redpy_bandpass=True & redraws
            full_preset_path = os.path.join(tmpdir, 'stickslip_400hz.json')
            save_trigger_preset(full_preset_path, {
                'trigalg': 'recstalta',
                'swin': 0.5,
                'lwin': 6.0,
                'trigon': 2.4,
                'trigoff': 1.4,
                'nstac': 3,
                'winlen_sec': 2.0,
                'samprate': 0.0,
                'fmin': 1.0,
                'fmax': 50.0,
                'filomin': 2.0,
                'filomax': 6.0,
                'fiupmin': 10.0,
                'fiupmax': 30.0,
                'kurtwin': 3.0,
                'kurtmax': 150.0,
                'kurtfmax': 300.0,
                'oratiomax': 0.45,
                'telefi': -1.5,
                'teleok': 3,
                'min_trigger_length': 0.2,
                'max_trigger_length': 10.0,
                'delete_long_trigger': False,
                'env_min_duration': 0.5,
                'env_max_duration': 15.0,
                'env_snr_factor': 2.2,
                'env_smooth_sec': 0.2,
                'env_gap_tolerance_sec': 1.5,
                'env_noise_pre_sec': 8.0,
            })
            applied_full = plugin.load_preset_file(full_preset_path)
            self.assertEqual(len(applied_full), 29)
            self.assertTrue(plugin.pref_manager.get_value('apply_redpy_bandpass'))
            self.assertEqual(plugin.pref_manager.get_value('trigalg'), 'recstalta')
            self.assertAlmostEqual(plugin.pref_manager.get_value('winlen_sec'), 2.0)
            self.assertAlmostEqual(plugin.pref_manager.get_value('fmax'), 50.0)
            self.assertAlmostEqual(plugin.pref_manager.get_value('samprate'), 0.0)
            self.assertAlmostEqual(plugin.pref_manager.get_value('oratiomax'), 0.45)
            self.assertFalse(plugin.pref_manager.get_value('delete_long_trigger'))
            self.assertAlmostEqual(plugin.pref_manager.get_value('env_max_duration'), 15.0)
            # Display toggles untouched
            self.assertTrue(plugin.pref_manager.get_value('show_qc_labels'))
            self.assertEqual(plugin.pref_manager.get_value('y_scale'), 'log')
            self.assertFalse(plugin.pref_manager.get_value('show_corr_window'))
            # Session dialog memory & active redraw
            self.assertEqual(plugin._get_preset_dialog_defaults(), (tmpdir, 'stickslip_400hz.json'))
            self.assertEqual(len(redraw_calls), 1)

            # 3. Partial ProcessingStack preset (no fmin/fmax/samprate, omits env_max_duration):
            #    flips apply_redpy_bandpass=False, updates present keys, preserves omitted keys!
            plugin.active = False  # inactive view must NOT trigger redraw
            pstack_path = os.path.join(tmpdir, 'pstack_partial.json')
            with open(pstack_path, 'w', encoding='utf-8') as fp:
                json.dump({'trigon': 2.8, 'trigoff': 1.6, 'winlen_sec': 3.5}, fp)
            applied_partial = plugin.load_preset_file(pstack_path)
            self.assertEqual(set(applied_partial), {'trigon', 'trigoff', 'winlen_sec'})
            self.assertFalse(plugin.pref_manager.get_value('apply_redpy_bandpass'))
            self.assertAlmostEqual(plugin.pref_manager.get_value('trigon'), 2.8)
            self.assertAlmostEqual(plugin.pref_manager.get_value('winlen_sec'), 3.5)
            # Omitted keys remain untouched per approved spec
            self.assertAlmostEqual(plugin.pref_manager.get_value('env_max_duration'), 15.0)
            self.assertEqual(plugin.pref_manager.get_value('trigalg'), 'recstalta')
            # Inactive view did not call plot again
            self.assertEqual(len(redraw_calls), 1)

            # 4. Type coercion, clamping, bool rejection & unrelated JSON rejection
            applied_edge = plugin.apply_preset_dict({
                'nstac': 4.0,                 # float -> int(4)
                'swin': 0.001,                # below limit 0.05 -> clamps to 0.05
                'trigon': True,               # bool rejected for float_spin!
                'trigalg': 'not_an_alg',      # invalid choice rejected!
                'delete_long_trigger': True,
            })
            self.assertEqual(plugin.pref_manager.get_value('nstac'), 4)
            self.assertIsInstance(plugin.pref_manager.get_value('nstac'), int)
            self.assertAlmostEqual(plugin.pref_manager.get_value('swin'), 0.05)
            self.assertAlmostEqual(plugin.pref_manager.get_value('trigon'), 2.8)  # unchanged
            self.assertEqual(plugin.pref_manager.get_value('trigalg'), 'recstalta')  # unchanged
            self.assertTrue(plugin.pref_manager.get_value('delete_long_trigger'))
            self.assertIn('nstac', applied_edge)
            self.assertNotIn('trigon', applied_edge)
            self.assertNotIn('trigalg', applied_edge)

            # Unrelated JSON (0 recognized REDPy keys, e.g., collection file) raises ValueError cleanly
            bad_path = os.path.join(tmpdir, 'unrelated_collection.json')
            with open(bad_path, 'w', encoding='utf-8') as fp:
                json.dump({'collection': {'name': 'test'}, 'file_version': '1.0.0'}, fp)
            with self.assertRaises(ValueError):
                plugin.load_preset_file(bad_path)
            # Existing values unaffected by rejected import
            self.assertAlmostEqual(plugin.pref_manager.get_value('winlen_sec'), 3.5)

            # 5. _flush_pending_gui_edits() commits modified FloatSpin mock before export
            swin_item = plugin.pref_manager.get_item('swin')[0]

            class _MockTextCtrl:
                def __init__(self):
                    self.modified = True
                def IsModified(self):
                    return self.modified

            class _MockFloatSpin:
                def __init__(self):
                    self._textctrl = _MockTextCtrl()
                    self.val = 0.05
                def SyncSpinToText(self, send_event=True, force_valid=True):
                    self.val = 0.35
                    self._textctrl.modified = False
                def GetValue(self):
                    return self.val

            class _MockField:
                def __init__(self, item):
                    self.pref_item = item
                    self.controlElement = _MockFloatSpin()
                def setPrefValue(self):
                    self.pref_item.value = self.controlElement.GetValue()

            mock_field = _MockField(swin_item)
            swin_item.gui_element.append(mock_field)
            try:
                plugin._flush_pending_gui_edits()
                self.assertAlmostEqual(plugin.pref_manager.get_value('swin'), 0.35)
                self.assertFalse(mock_field.controlElement._textctrl.IsModified())
            finally:
                swin_item.gui_element.remove(mock_field)

    # ------------------------------------------------------------------
    # Test 26: Option B SQL EventCatalog Intra-Family & Orphan Ordering
    # ------------------------------------------------------------------
    def test_26_sql_event_catalog_intra_family_chronological_order(self):
        import matplotlib.dates as mdates
        from sqlalchemy import Column, Integer, create_engine
        from sqlalchemy.orm import declarative_base, sessionmaker

        import psysmon.core.result as psy_result
        import psysmon.packages.event as event_pkg
        import psysmon.packages.event.core as event_core
        from psysmon_redpy.redpy_utils import (
            export_to_psysmon_event_catalog,
            publish_redpy_results,
        )

        # Build an in-memory SQLite replica of pSysmon's REAL event tables
        Base = declarative_base()

        class GeomRecStreamStub(Base):
            __tablename__ = 'geom_rec_stream'
            id = Column(Integer, primary_key=True, autoincrement=True)

        tables = event_pkg.databaseFactory(Base)
        engine = create_engine('sqlite:///:memory:')
        Base.metadata.create_all(engine)
        Session = sessionmaker(bind=engine)

        db_tables = {t.__tablename__: t for t in tables}
        sql_project = SimpleNamespace(
            dbTables=db_tables,
            getDbSession=lambda: Session(),
            activeUser=SimpleNamespace(agency_uri='test.agency', author_uri='tester'),
        )

        base_t = UTCDateTime('2025-11-01T00:00:00')
        sr = 100.0
        # 10 repeaters across 3 overlapping families with deliberately unsorted
        # get_members() order, non-zero windowStart shifts, and an exact timestamp tie!
        # rtable idx -> (raw_offset_s, window_start_smp, rtable_id)
        # Aligned offset = raw_offset_s + window_start_smp / 100.0
        r_specs = [
            # Fam 0 (5 members): unsorted raw members [0, 1, 2, 3, 4]
            (300.0, 0.0, 105),   # idx 0 -> aligned 300.0s
            (60.0, 0.0, 109),    # idx 1 -> aligned 60.0s (ties with idx 4; rid 109 > 102)
            (180.0, 0.0, 103),   # idx 2 -> aligned 180.0s
            (29.0, 100.0, 101),  # idx 3 -> aligned 30.0s (earliest via windowStart)
            (58.0, 200.0, 102),  # idx 4 -> aligned 60.0s (ties with idx 1; rid 102 < 109)
            # Fam 1 (3 members, overlapping Fam 0 time span): unsorted [5, 6, 7]
            (150.0, 0.0, 203),   # idx 5 -> aligned 150.0s
            (15.0, 0.0, 201),    # idx 6 -> aligned 15.0s (earlier than any Fam 0 event!)
            (210.0, 0.0, 202),   # idx 7 -> aligned 210.0s
            # Fam 2 (2 members, overlapping Fam 0 & Fam 1): unsorted [8, 9]
            (240.0, 0.0, 302),   # idx 8 -> aligned 240.0s
            (45.0, 0.0, 301),    # idx 9 -> aligned 45.0s
        ]
        n_rep = len(r_specs)
        rtimes_mpl = np.array([
            mdates.date2num((base_t + off).datetime) for off, _, _ in r_specs
        ])
        win_starts = np.array([ws for _, ws, _ in r_specs], dtype=np.float64)
        r_ids = np.array([rid for _, _, rid in r_specs], dtype=np.int64)
        fi_arr = np.full((n_rep, 2), 0.42, dtype=np.float64)
        amp_arr = np.full((n_rep, 2), 95.0, dtype=np.float64)

        fam_members = [
            np.array([0, 1, 2, 3, 4], dtype=np.int64),
            np.array([5, 6, 7], dtype=np.int64),
            np.array([8, 9], dtype=np.int64),
        ]
        fam_cores = [2, 6, 9]
        fam_starts = [
            mdates.date2num((base_t + 30.0).datetime),
            mdates.date2num((base_t + 15.0).datetime),
            mdates.date2num((base_t + 45.0).datetime),
        ]

        # 4 orphans in deliberately unsorted otable order with an exact timestamp tie
        o_specs = [
            (400.0, 504),  # idx 0 -> 400.0s
            (120.0, 509),  # idx 1 -> 120.0s (ties with idx 3; oid 509 > 502)
            (10.0, 501),   # idx 2 -> 10.0s (earlier than all families, must still trail!)
            (120.0, 502),  # idx 3 -> 120.0s (ties with idx 1; oid 502 < 509)
        ]
        o_times_mpl = np.array([
            mdates.date2num((base_t + off).datetime) for off, _ in o_specs
        ])
        o_ids = np.array([oid for _, oid in o_specs], dtype=np.int64)
        o_fi_arr = np.full((len(o_specs), 2), -0.15, dtype=np.float64)

        class _FakeTable:
            def __init__(self, n):
                self._n = n
            def __len__(self):
                return self._n

        class _FakeDetector:
            def __len__(self):
                return len(fam_members)
            def get(self, key, col=None, row=None):
                if key == 'groupname':
                    return 'ordgrp'
                if key == 'title':
                    return 'Order Test'
                if key == 'samprate':
                    return sr
                if key == 'winlen':
                    return 200
                if key == 'printsta':
                    return 0
                if key == 'ptrig':
                    return 3.0
                if key == 'rtable':
                    if col is None:
                        return _FakeTable(n_rep)
                    return {
                        'startTimeMPL': rtimes_mpl,
                        'windowStart': win_starts,
                        'id': r_ids,
                        'FI': fi_arr,
                        'windowAmp': amp_arr,
                    }[col]
                if key == 'ftable':
                    if col == 'core':
                        return fam_cores[int(row)]
                    if col == 'startTime':
                        return fam_starts[int(row)]
                    if col == 'longevity':
                        return 0.01
                if key == 'otable':
                    if col is None:
                        return _FakeTable(len(o_specs))
                    return {
                        'startTimeMPL': o_times_mpl,
                        'id': o_ids,
                        'FI': o_fi_arr,
                    }[col]
                raise KeyError((key, col, row))
            def get_members(self, fnum):
                return fam_members[int(fnum)]

        fake_det = _FakeDetector()

        # 1. Bulk export repeaters + orphans with Option B ordering
        n_written = export_to_psysmon_event_catalog(
            fake_det,
            sql_project,
            catalog_name='',
            export_mode='replace_catalog',
            include_orphans=True,
        )
        self.assertEqual(n_written, n_rep + len(o_specs))

        # 2. Reload unfiltered via pSysmon Catalog.load_events
        lib = event_core.Library('order_lib')
        lib.load_catalog_from_db(sql_project, name='redpy_ordgrp')
        cat = lib.catalogs['redpy_ordgrp']
        cat.load_events(project=sql_project)
        self.assertEqual(len(cat.events), 14)

        # db_ids must be strictly ascending in returned order
        db_ids = [ev.db_id for ev in cat.events]
        self.assertEqual(db_ids, sorted(db_ids))
        self.assertEqual(len(set(db_ids)), 14)

        # Exact Option B block sequence:
        #   fam 0 chronological (id 101 @ 30s, id 102 @ 60s, id 109 @ 60s, id 103 @ 180s, id 105 @ 300s)
        #   fam 1 chronological (id 201 @ 15s, id 203 @ 150s, id 202 @ 210s)
        #   fam 2 chronological (id 301 @ 45s, id 302 @ 240s)
        #   orphans chronological (id 501 @ 10s, id 502 @ 120s, id 509 @ 120s, id 504 @ 400s)
        expected_pub_ids = [
            'redpy:ordgrp:fam0:id101',
            'redpy:ordgrp:fam0:id102',
            'redpy:ordgrp:fam0:id109',
            'redpy:ordgrp:fam0:id103',
            'redpy:ordgrp:fam0:id105',
            'redpy:ordgrp:fam1:id201',
            'redpy:ordgrp:fam1:id203',
            'redpy:ordgrp:fam1:id202',
            'redpy:ordgrp:fam2:id301',
            'redpy:ordgrp:fam2:id302',
            'redpy:ordgrp:orphan:id501',
            'redpy:ordgrp:orphan:id502',
            'redpy:ordgrp:orphan:id509',
            'redpy:ordgrp:orphan:id504',
        ]
        self.assertEqual([ev.public_id for ev in cat.events], expected_pub_ids)

        # Check contiguous blocks & non-decreasing timestamps within every block
        for sl, tag in (
            (slice(0, 5), 'fam_00000'),
            (slice(5, 8), 'fam_00001'),
            (slice(8, 10), 'fam_00002'),
            (slice(10, 14), 'orphan'),
        ):
            block = cat.events[sl]
            for ev in block:
                self.assertIn(tag, ev.tags)
            ts_block = [ev.start_time.timestamp for ev in block]
            self.assertEqual(ts_block, sorted(ts_block))

        # 3. Tag-filtered reload for fam_00000 preserves chronological order & contiguous db_ids
        cat.clear_events()
        cat.load_events(project=sql_project, event_tags=['fam_00000'])
        self.assertEqual(
            [ev.public_id for ev in cat.events],
            expected_pub_ids[:5],
        )
        fam0_db_ids = [ev.db_id for ev in cat.events]
        self.assertEqual(fam0_db_ids, list(range(fam0_db_ids[0], fam0_db_ids[0] + 5)))

        # 4. Exact parity with ResultBag TableResult CSV export (publish_redpy_results)
        bag = psy_result.ResultBag()
        created = publish_redpy_results(fake_det, bag, origin_name='OrderTest')
        rep_res = [r for r in created if r.name == 'redpy_repeaters'][0]
        expected_csv_keys = [
            'fam0_id101', 'fam0_id102', 'fam0_id109', 'fam0_id103', 'fam0_id105',
            'fam1_id201', 'fam1_id203', 'fam1_id202',
            'fam2_id301', 'fam2_id302',
        ]
        self.assertEqual([r.key for r in rep_res.rows], expected_csv_keys)
        engine.dispose()


if __name__ == '__main__':
    unittest.main(verbosity=2)



