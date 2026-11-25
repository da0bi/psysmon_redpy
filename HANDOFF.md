# REDPy & psysmon_redpy Project Handoff Document

> **Document Purpose**: This file serves as the definitive architecture summary, operational guide, and context checkpoint for the integration between **REDPy** (Repeating Earthquake Detector in Python) and **pSysmon** (Modular Geophysical Processing Framework). It enables any AI assistant or developer to instantly resume work with zero context loss.

---

## 1. Executive Summary & Session Provenance

- **Source Conversation ID**: [`6414a5bc-9b51-42e9-bf8e-dd57ffffba31`](file:///home/db/.gemini/antigravity/brain/6414a5bc-9b51-42e9-bf8e-dd57ffffba31/.system_generated/logs/transcript_full.jsonl)
- **Primary Objective**: Design and implement a clean, high-performance, non-invasive external pSysmon package (`psysmon_redpy`) integrating REDPy v1.2.0 repeating-earthquake detection, interactive STA/LTA + QC tuning, post-processing reports/PDFs, and catalog curation seamlessly into pSysmon's workflow engine and SQL `EventCatalog`.
- **Architectural Policy**: **Core REDPy code (`/home/db/Software/REDPy`) is kept 100% untouched.** All adaptation, runtime compatibility shims, GUI dialogs, `TraceDisplay` plugin math, and SQL/ResultBag bridges live exclusively inside `psysmon_redpy`.

### Key Working Directories & Environment
- **REDPy Core Library (Untouched)**: [`/home/db/Software/REDPy`](file:///home/db/Software/REDPy) (v1.2.0, installed editable via `--no-deps -e` into pSysmon's `uv` venv)
- **Integration Package**: [`/home/db/Software/psysmon/psysmon_redpy`](file:///home/db/Software/psysmon/psysmon_redpy) (Local Git repo, branch `main`, `v0.1.0`)
- **pSysmon Framework & `uv` Venv**: [`/home/db/Software/psysmon`](file:///home/db/Software/psysmon) (Python `3.13.5`, `numpy 2.4.1`, `scipy 1.17.0`, `pandas 2.3.3`, `obspy 1.5.1`, `matplotlib 3.10.8`, `wxPython 4.2.4`, `tables 3.11.1`, `bokeh 3.10.2`, `cartopy 0.26.0`, `scikit-learn 1.9.1`)
- **Sibling External Package**: [`/home/db/Software/psysmon/psysmon_seismic`](file:///home/db/Software/psysmon/psysmon_seismic) (coexists side-by-side via `ext_pkg_dir = "/home/db/Software/psysmon"` in `~/.config/psysmon/psysmon.cfg`)

---

## 2. `psysmon_redpy` Architecture & Module Inventory

```mermaid
flowchart TD
    subgraph pSysmon ["pSysmon Core & Data Management"]
        Raw["WaveClients & GeometryInventory"] --> TD["TraceDisplay (Interactive Tuning & Browsing)"]
        Raw --> Looper{"TimeWindowLooper (backfill / bothfill)<br/>OR<br/>EventLooper (catfill)"}
        Looper --> PStack["ProcessingStackLooperChild (Optional)<br/>(Detrend, ArrayStacking, PAZ, Bandpass, Decimate)"]
    end

    subgraph psysmon_redpy ["psysmon_redpy (7 Collision-Proof Modules)"]
        TD --> Plug["plugins_redpy_trigger.py<br/>RedpyTriggerView (ViewPlugin)<br/>• Pure ObsPy/NumPy/SciPy (Zero redpy import)<br/>• Live STA/LTA + nstac + QC + winlen<br/>• Export Trigger Preset (.json)"]
        Plug -.->|"JSON preset"| Det

        PStack --> Det["redpy_detector.py<br/>RedpyDetectorNode (LooperCollectionChildNode)<br/>• redpy_adapter.py: PsysmonWaveformAdapter + Compat<br/>• redpy_utils.py: Geometry, 5-Level Config & SQL Export<br/>• Per-Window Logs & Optional Mid-Run Checkpoints"]

        Det --> H5["<looper_dir>/redpy/<br/>• redpy_settings.cfg<br/>• h5/<groupname>.h5<br/>• runs/<groupname>/ (HTML, PNG, Catalogs)"]

        H5 --> Out["redpy_output.py<br/>RedpyOutputNode (CollectionNode)<br/>• Force Re-plot & Timeline Overrides<br/>• Detailed HTML Reports + .npy Matrix<br/>• Vector PDFs, Junk QC Plots & meta.html"]

        H5 --> Mgt["redpy_manage.py<br/>RedpyCatalogManageNode (CollectionNode)<br/>• Remove Families / Prune Small (listonly=True)<br/>• Clear Junk & Extend Table<br/>• Catalog Compare & Family Locations"]
    end

    subgraph NativeOutputs ["pSysmon Native Outputs"]
        RB["ResultBag (TableResult CSVs)"]
        EC["Existing SQL event_catalog / event<br/>(Dedicated 'redpy_<groupname>' catalog)"]
    end

    Det -.-> RB
    Det -.-> EC
    Out -.-> RB
    Out -.-> EC
    Mgt -.-> RB
    Mgt -.-> EC
    EC -.->|"show events / EventLooper<br/>(tag: fam_00001 or core)"| TD
```

### 2.1 Implemented Modules
| Module | Primary Class / Functions | Role & Capabilities |
| :--- | :--- | :--- |
| [`__init__.py`](file:///home/db/Software/psysmon/psysmon_redpy/__init__.py) | Package metadata & exports | Registers `collection_node_modules = ['redpy_detector', 'redpy_output', 'redpy_manage']`, `plugin_modules = ['plugins_redpy_trigger']`, `docEntryPoint = "REDPy_psysmon_guide.md"`, locale safeguard, zero `redpy` imports. |
| [`redpy_utils.py`](file:///home/db/Software/psysmon/psysmon_redpy/redpy_utils.py) | `write_redpy_config`, `extract_channel_metadata`, `export_to_psysmon_event_catalog`, `publish_redpy_results` | 5-level `redpy_settings.cfg` materialization (supporting `base_config_file` & JSON preset), geometry/virtual-array centroid lookup, `ResultBag` `TableResult` CSVs, bulk SQL `EventCatalog` export with `author_uri='redpy'` overwrite guard. |
| [`redpy_adapter.py`](file:///home/db/Software/psysmon/psysmon_redpy/redpy_adapter.py) | `redpy_runtime_context`, `create_psysmon_waveform_adapter` | Zero-disk `PsysmonWaveformAdapter(Waveform)`, fast strided decimation when `skip_redpy_filter=True`, safe `__deepcopy__`, NumPy 2.4 `np.in1d` shim, SciPy `irfft` 1D/2D `workers` router, `plt.close('all')` cleanup. |
| [`plugins_redpy_trigger.py`](file:///home/db/Software/psysmon/psysmon_redpy/plugins_redpy_trigger.py) | `RedpyTriggerView`, `RedpyTriggerViewNode`, `compute_network_triggers_and_qc` | Interactive `TraceDisplay` `ViewPlugin` (zero `redpy` import), live STA/LTA + `nstac` coincidence + Junk/Teleseism QC + `winlen` overlay + min-max plot decimation + JSON preset export. |
| [`redpy_detector.py`](file:///home/db/Software/psysmon/psysmon_redpy/redpy_detector.py) | `RedpyDetectorNode` | 5-tab `LooperCollectionChildNode` supporting `TimeWindowLooper` (`backfill`/`bothfill`) and `EventLooper` (`catfill`), parent-aware buffers, checkpoints, concise per-window logs, and cleanup exports. |
| [`redpy_output.py`](file:///home/db/Software/psysmon/psysmon_redpy/redpy_output.py) | `RedpyOutputNode`, `parse_family_list` | 5-tab standalone `CollectionNode` for force re-plotting, timeline overrides, detailed HTML reports (`.npy` matrix), PDF overview/family plots, junk plots, `meta.html`, and exports. |
| [`redpy_manage.py`](file:///home/db/Software/psysmon/psysmon_redpy/redpy_manage.py) | `RedpyCatalogManageNode` | 4-tab standalone `CollectionNode` for explicit removal, small-family pruning (`listonly=True` safe dry-run default), junk clearing, HDF5 table expansion, catalog comparison, and median family locations. |
| [`REDPy_psysmon_guide.md`](file:///home/db/Software/psysmon/psysmon_redpy/REDPy_psysmon_guide.md) | User & Architecture Guide | Complete technical reference covering external package architecture, every plugin/node parameter, `base_config_file` template precedence/examples, 4 workflows, and troubleshooting. |

---

## 3. Key Technical Challenges & Implemented Solutions

1. **Matplotlib Backend Protection (`WXAgg` vs `Agg`)**: Upstream `redpy/outputs/image.py` and `mapping.py` call `matplotlib.use('agg')` at import time. All 7 modules avoid top-level `redpy` imports (strictly lazy inside `execute()`/`cleanup()`), and `plugins_redpy_trigger.py` never imports `redpy` at all — reproducing REDPy v1.2.0 STA/LTA, gap check, kurtosis, MAD outlier ratio, and `np.abs(np.real(rfft))` Frequency Index natively via ObsPy/NumPy/SciPy.
2. **Python 3.13 / NumPy 2.4 & SciPy Threading**: `redpy/detector.py:1026` calls `np.in1d` (removed in NumPy 2.0+) and `redpy/correlation.py:93-96` hardcodes `irfft(..., workers=10)` even for 1D 513-sample alignments. `redpy_runtime_context(fft_workers=...)` scopes both fixes cleanly and restores globals on exit.
3. **`cecSubProcess.py` `sys.path` Isolation**: All modules are prefixed (`redpy_*` / `plugins_redpy_*`) and imported via qualified `psysmon_redpy.*` paths so `psysmon_seismic` and `psysmon_redpy` never collide on `sys.path`.
4. **`Detector.expand()` `deepcopy(self)`**: `PsysmonWaveformAdapter` holds zero `project`/DB/GUI refs and implements `__deepcopy__` with a shallow `stream` reference.
5. **Dual-Looper Buffer Sizing & Guards**: `pre_stream_length` / `post_stream_length` adapt dynamically to `TimeWindowLooper` vs `EventLooper` (`catfill` needs `4*atrig` pre / `5*atrig + maxdt` post), chunked single-channel mode is rejected cleanly, `window_overlap > 0` and out-of-order `resume_existing` vs `rtable.attrs.ptime` emit actionable warnings, and 0-event `cleanup()` no-ops safely.
6. **Non-Invasive Dedicated SQL `EventCatalog`**: Reuses pSysmon's existing `event_catalog` and `event` SQL tables (zero `.ppr` schema mutation) with `bulk_insert=True`, `author_uri='redpy'` overwrite guard, `duration >= 1.01 s` (`EventLooper` compatibility), zero-padded `fam_00001` tags (`LIKE '%tag%'` collision-proof), and `description` summary for `TraceDisplay`'s `show events`.
7. **`TraceDisplay` API & Matplotlib 3.10 Safety**: `RedpyTriggerView.plotStation(self, displayManager, dataManager, station)` matches `tracedisplay.py:1617`'s camelCase call signature, and `RedpyTriggerViewNode` overrides `clear_annotation_artist` / `plot_annotation_vline` / `plot_annotation_vspan` to avoid Matplotlib 3.10's `ArtistList.remove()` failure.
8. **5-Level `base_config_file` Merge Precedence & Path Invariants**: Merges REDPy defaults &rarr; optional `base_config_file` &rarr; GUI prefs &rarr; optional `trigger_preset_file` &rarr; authoritative pSysmon paths/geometry, always enforcing absolute paths and trailing `os.sep` on `outputpath`.

---

## 4. Verification & Test Suite

All 7 modules and all 21 audited pSysmon/REDPy integration seams are verified by an automated 15-test headless suite in [`psysmon_redpy/tests/test_integration.py`](file:///home/db/Software/psysmon/psysmon_redpy/tests/test_integration.py).

### How to Run Tests
```bash
PYTHONPATH=/home/db/Software/psysmon:/home/db/Software/REDPy /home/db/Software/psysmon/bin/python -m unittest -v psysmon_redpy.tests.test_integration
```

### Test Coverage Overview (15 Tests)
- `test_01_package_discovery_lazy_import_and_syspath_isolation`: `PackageManager` co-discovery with `psysmon_seismic`, `cecSubProcess` `sys.path` isolation, zero `redpy` import, Matplotlib backend safety.
- `test_02_geometry_and_virtual_array_centroids`: SCNL ordering, `''`/`'--'` normalization, virtual array centroids.
- `test_03_config_generation_precedence_and_trailing_slash`: 5-level merge precedence, `base_config_file` niche keys, trailing `os.sep`, invariant clamping.
- `test_04_trigger_plugin_exact_parity_and_masked_arrays`: Exact parity vs REDPy STA/LTA, gap check, kurtosis, MAD outlier ratio, `np.abs(np.real(rfft))` FI, `MaskedArray`, min-max decimation, duplicate-trace warning, camelCase `plotStation`, JSON preset round-trip.
- `test_05_backfill_time_window_looper_and_checkpoints`: Synthetic repeating wavelets across 2 windows with `checkpoint_outputs_every_n_windows=1`, HDF5/HTML/PNG/catalogs, `ResultBag` CSVs.
- `test_06_skip_redpy_filter_decimation_and_missing_station`: `skip_redpy_filter=True` 400 Hz &rarr; 100 Hz strided decimation + missing-station padding.
- `test_07_adapter_deepcopy_during_detector_expand`: `Detector.expand()` (`deepcopy(self)`) with active `PsysmonWaveformAdapter`.
- `test_08_chunked_mode_guard_and_dual_looper_buffers`: Chunked-mode rejection, dual-looper buffer sizing, 0-event `cleanup()`.
- `test_09_event_looper_catfill_mode`: `EventLooper` `catfill` with `force_trigger=True` and `False`.
- `test_10_resume_existing_h5_and_out_of_order_warning`: Incremental `resume_existing` append + `ptime` out-of-order warning.
- `test_11_output_node_reports_pdfs_and_junk`: Detailed HTML reports (`.npy` matrix), PDF overview/family plots, junk QC plots, zero leaked MPL figures.
- `test_12_catalog_manage_node_numpy24_and_compare`: Family removal under NumPy 2.4 (`np.in1d` shim), small-family `listonly=True` dry-run vs commit, junk clear, CSV comparison (`matches.csv`).
- `test_13_sql_event_catalog_bulk_export_tags_and_guard`: In-memory SQLite replica of `event_catalog`/`event` verifying bulk insert, `duration >= 1.01`, `description`, `LIKE '%fam_00001%'` tag isolation, `replace_catalog` sync, and non-REDPy overwrite refusal.
- `test_14_node_pickling_and_json_roundtrip`: `pickle` + `ProjectFileEncoder`/`ProjectFileDecoder` round-trip on all 3 nodes.
- `test_15_viewnode_matplotlib310_annotations`: `RedpyTriggerViewNode` annotation helpers under Matplotlib 3.10.

---

## 5. How to Resume Work in a New Conversation

When starting a fresh conversation, provide this prompt to resume immediately without redundant discovery:

```markdown
Please read the project handoff document at:
/home/db/Software/psysmon/psysmon_redpy/HANDOFF.md

The REDPy and psysmon_redpy integration (v0.1.0) is complete, stable, and verified with 15 passing tests.
Please pick up from here and help me with: [DESCRIBE YOUR TASK HERE]
```
