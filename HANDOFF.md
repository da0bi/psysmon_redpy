# REDPy & psysmon_redpy Project Handoff Document

> **Document Purpose**: This file serves as the definitive architecture summary, operational guide, and context checkpoint for the integration between **REDPy** (Repeating Earthquake Detector in Python) and **pSysmon** (Modular Geophysical Processing Framework). It enables any AI assistant or developer to instantly resume work with zero context loss.

---

## 1. Executive Summary & Session Provenance

- **Source Conversation ID**: [`6414a5bc-9b51-42e9-bf8e-dd57ffffba31`](file:///home/db/.gemini/antigravity/brain/6414a5bc-9b51-42e9-bf8e-dd57ffffba31/.system_generated/logs/transcript_full.jsonl)
- **Primary Objective**: Design and implement a clean, high-performance, non-invasive external pSysmon package (`psysmon_redpy`) integrating REDPy v1.2.0 repeating-earthquake detection, interactive STA/LTA + QC tuning, post-processing reports/PDFs, family waveform stacking & aligned `obspy.Stream` export, and catalog curation seamlessly into pSysmon's workflow engine and SQL `EventCatalog`.
- **Architectural Policy**: **Core REDPy code (`/home/db/Software/REDPy`) is kept 100% untouched.** All adaptation, runtime compatibility shims, GUI dialogs, `TraceDisplay` plugin math, stacking/alignment engines, and SQL/ResultBag bridges live exclusively inside `psysmon_redpy`.

### Key Working Directories & Environment
- **REDPy Core Library (Untouched)**: [`/home/db/Software/REDPy`](file:///home/db/Software/REDPy) (v1.2.0, installed editable via `--no-deps -e` into pSysmon's `uv` venv)
- **Integration Package**: [`/home/db/Software/psysmon/psysmon_redpy`](file:///home/db/Software/psysmon/psysmon_redpy) (Local Git repo, branch `main`, `v0.2.1`)
- **pSysmon Framework & `uv` Venv**: [`/home/db/Software/psysmon`](file:///home/db/Software/psysmon) (`.venv` managed by `pyproject.toml` + `uv.lock`; Python `3.13.5`, `numpy 2.4.2`, `scipy 1.18.1`, `pandas 2.3.3`, `obspy 1.5.1`, `matplotlib 3.10.9`, `wxPython 4.2.4`, `tables 3.11.1`, `bokeh 3.10.2`, `cartopy 0.26.0`, `scikit-learn 1.9.1`)
- **Sibling External Package**: [`/home/db/Software/psysmon/psysmon_seismic`](file:///home/db/Software/psysmon/psysmon_seismic) (coexists side-by-side via `ext_pkg_dir = "/home/db/Software/psysmon"` in `~/.config/psysmon/psysmon.cfg`)

---

## 2. `psysmon_redpy` Architecture & Module Inventory

```mermaid
flowchart TD
    subgraph pSysmon ["pSysmon Core & Data Management"]
        Raw["WaveClients & GeometryInventory"] --> TD["TraceDisplay (Interactive Tuning & Browsing)"]
        Raw --> Looper{"TimeWindowLooper (backfill / bothfill)<br/>OR<br/>EventLooper (catfill / 3C stacking)"}
        Looper --> PStack["ProcessingStackLooperChild (Optional)<br/>(Detrend, ArrayStacking, PAZ, Bandpass, Decimate)"]
    end

    subgraph psysmon_redpy ["psysmon_redpy (10 Collision-Proof Modules)"]
        TD --> Plug["plugins_redpy_trigger.py<br/>RedpyTriggerView (ViewPlugin)<br/>• Pure ObsPy/NumPy/SciPy (Zero redpy import)<br/>• Live STA/LTA + Layer 1/2 Duration (redpy_duration.py) + nstac + QC + winlen<br/>• Export 29-Key Trigger Preset (.json)"]
        Plug -.->|"JSON preset"| Det

        PStack --> Det["redpy_detector.py<br/>RedpyDetectorNode (LooperCollectionChildNode)<br/>• redpy_adapter.py: PsysmonWaveformAdapter + Layer 1/2 Duration + Compat<br/>• redpy_utils.py: Geometry, 5-Level Config (Pure .cfg) & SQL Export<br/>• Per-Window Logs (with Duration Stats) & Optional Mid-Run Checkpoints"]

        PStack --> FStk["redpy_family_stack.py<br/>RedpyFamilyStackNode (EventLooper Child)<br/>• Raw / 3C (E,N,Z) family stacks (Option 2)<br/>• per_station_3c + lag-only align_fmin/fmax<br/>• Aligned ObsPy Stream (.mseed/.pkl + _meta.csv)"]

        Det --> H5["<looper_dir>/redpy/<br/>• redpy_settings.cfg<br/>• h5/<groupname>.h5<br/>• runs/<groupname>/ (HTML, PNG, stacks/, Catalogs)"]

        H5 --> Out["redpy_output.py<br/>RedpyOutputNode (CollectionNode)<br/>• Force Re-plot, Reports, PDFs, Junk & meta.html<br/>• Tab 6: HDF5 Family Stacks & Aligned Streams (Option 1)"]

        H5 --> Mgt["redpy_manage.py<br/>RedpyCatalogManageNode (CollectionNode)<br/>• Remove Families / Prune Small (listonly=True)<br/>• Clear Junk, Extend Table & Catalog Compare"]
    end

    subgraph NativeOutputs ["pSysmon & ObsPy Outputs"]
        RB["ResultBag (TableResult CSVs)"]
        EC["Existing SQL event_catalog / event<br/>(Dedicated 'redpy_<groupname>' catalog)"]
        STK["Stack & Aligned Gather Files<br/>(FLOAT64 .mseed, .pkl, .npz, .csv, .png/.pdf)"]
    end

    Det -.-> RB
    Det -.-> EC
    Out -.-> RB
    Out -.-> EC
    Out -.-> STK
    FStk -.-> RB
    FStk -.-> STK
    Mgt -.-> RB
    Mgt -.-> EC
    EC -.->|"show events / EventLooper<br/>(tag: fam_00001 or core)"| TD
```

### 2.1 Implemented Modules
| Module | Primary Class / Functions | Role & Capabilities |
| :--- | :--- | :--- |
| [`__init__.py`](file:///home/db/Software/psysmon/psysmon_redpy/__init__.py) | Package metadata & exports | `version = "0.2.1"`, registers `collection_node_modules = ['redpy_detector', 'redpy_output', 'redpy_manage', 'redpy_family_stack']`, `plugin_modules = ['plugins_redpy_trigger']`, `docEntryPoint = "REDPy_psysmon_guide.md"`, locale safeguard, zero `redpy` imports. |
| [`redpy_duration.py`](file:///home/db/Software/psysmon/psysmon_redpy/redpy_duration.py) | `analyze_channel_trigger_onsets`, `run_coincidence_trigger_with_duration_filters`, `measure_trace_envelope_duration`, `evaluate_network_envelope_duration`, `validate_duration_bounds` | Shared pure-NumPy/ObsPy two-layer event duration filtering engine (Layer 1 single-station STA/LTA min/max length with full-span masking & right-censoring protection; Layer 2 physical moving-RMS envelope duration against isolated frozen pre-event noise baseline with exact `last_above_idx`, DC/glitch/zero-gap safety, and normalized NSLC matching); zero `redpy`/`wx` imports. |
| [`redpy_utils.py`](file:///home/db/Software/psysmon/psysmon_redpy/redpy_utils.py) | `write_redpy_config`, `winlen_sec_to_samples`, `detect_stream_samprate`, `resolve_duration_filter_params`, `extract_channel_metadata`, `export_to_psysmon_event_catalog`, `publish_redpy_results` | 5-level `redpy_settings.cfg` materialization (`base_config_file`, `samprate=0.0` native auto-detection, dynamic `winlen_sec` -> even PocketFFT fast-length `winlen`, `skip_redpy_filter=True` FI passband auto-expansion, 29-key JSON preset with pure-REDPy `.cfg` key filter), geometry & virtual-array centroid lookup, `ResultBag` `TableResult` CSVs, bulk SQL `EventCatalog` export with `author_uri='redpy'` overwrite guard. |
| [`redpy_adapter.py`](file:///home/db/Software/psysmon/psysmon_redpy/redpy_adapter.py) | `redpy_runtime_context`, `create_psysmon_waveform_adapter` | Zero-disk `PsysmonWaveformAdapter(Waveform)` with MiniSEED float-jitter snap & late lower-rate station guard, optional Layer 1/2 `get_triggers()` override (upstream fast-path when bounds `0.0` or `force=True`, shared `_build_window_stream()` boundary look-back/look-ahead, accumulating `window_duration_stats`), fast strided decimation when `skip_redpy_filter=True`, safe `__deepcopy__`, NumPy 2.4 `np.in1d` shim, SciPy `irfft` 1D/2D `workers` router, `plt.close('all')` cleanup. |
| [`redpy_stack.py`](file:///home/db/Software/psysmon/psysmon_redpy/redpy_stack.py) | `align_family_waveforms`, `compute_family_stack`, `export_family_stack_products`, `plot_family_stack_figure` | Shared pure-NumPy/SciPy/ObsPy family alignment (int+frac Fourier shift, heterogeneous multi-rate safe, `per_station_3c`, optional `align_fmin`/`align_fmax`), `mean`/`median`/`pws` stacking, automatic QC (`mean_cc_to_stack`, `snr_gain`), `FLOAT64` `.mseed` / `.pkl` `obspy.Stream` export, and headless `FigureCanvasAgg` plotting. |
| [`plugins_redpy_trigger.py`](file:///home/db/Software/psysmon/psysmon_redpy/plugins_redpy_trigger.py) | `RedpyTriggerView`, `RedpyTriggerViewNode`, `compute_network_triggers_and_qc` | Interactive `TraceDisplay` `ViewPlugin` (zero `redpy` import; shortcuts `Ctrl+R` view / `Alt+R` preferences), single-pass STA/LTA + Layer 1/2 duration filters + `nstac` coincidence + zero-copy per-trace Junk/Teleseism QC + `O(W)` gap check + dynamic `winlen_sec` (`10.0 s`) & `samprate=0.0` (native) + min-max plot decimation + JSON preset import & export (`Load`/`Save Trigger Preset (.json)` with `Filter Preview` auto-sync). |
| [`redpy_detector.py`](file:///home/db/Software/psysmon/psysmon_redpy/redpy_detector.py) | `RedpyDetectorNode` | 5-tab `LooperCollectionChildNode` supporting `TimeWindowLooper` (`backfill`/`bothfill`) and `EventLooper` (`catfill`), `samprate=0.0` (auto native rate) & `winlen_sec` (`10.0 s`), Layer 1/2 duration preferences, `O(1)` cached dynamic buffers, checkpoints, concise per-window logs with accumulated duration stats, and cleanup exports. |
| [`redpy_output.py`](file:///home/db/Software/psysmon/psysmon_redpy/redpy_output.py) | `RedpyOutputNode`, `parse_family_list` | 6-tab standalone `CollectionNode` for force re-plotting, timeline overrides, detailed HTML reports (`.npy` matrix), PDF overview/family plots, junk plots, `meta.html`, Option 1 HDF5 family stacks & aligned `obspy.Stream` export, and SQL/ResultBag exports. |
| [`redpy_family_stack.py`](file:///home/db/Software/psysmon/psysmon_redpy/redpy_family_stack.py) | `RedpyFamilyStackNode` | 4-tab `LooperCollectionChildNode` under `EventLooper` for Option 2 full-bandwidth / 3C (`E`, `N`, `Z`) family waveform stacking (`per_station_3c` + lag-only `align_fmin`/`align_fmax`) and aligned individual-event `obspy.Stream` export. |
| [`redpy_manage.py`](file:///home/db/Software/psysmon/psysmon_redpy/redpy_manage.py) | `RedpyCatalogManageNode` | 4-tab standalone `CollectionNode` for explicit removal, small-family pruning (`listonly=True` safe dry-run default), junk clearing, HDF5 table expansion, catalog comparison, and family locations. |
| [`REDPy_psysmon_guide.md`](file:///home/db/Software/psysmon/psysmon_redpy/REDPy_psysmon_guide.md) | User & Architecture Guide | Complete technical reference covering external package architecture, every plugin/node parameter (including `winlen_sec`, `samprate=0.0` auto native rate, `Load`/`Save Trigger Preset (.json)`, and all 9 duration controls & visual legend), `base_config_file` precedence/examples, 5 workflows (including ObsPy stack/gather analysis snippets), and troubleshooting. |

---

## 3. Key Technical Challenges & Implemented Solutions

1. **Matplotlib Backend Protection (`WXAgg` vs `Agg`)**: Zero top-level `redpy` imports across all 10 modules; `plugins_redpy_trigger.py`, `redpy_duration.py`, `redpy_stack.py`, and `redpy_family_stack.py` never import `redpy` at all; stack plots use OO `matplotlib.figure.Figure` + `FigureCanvasAgg` strictly.
2. **Python 3.13 / NumPy 2.4 & SciPy Threading**: `redpy_runtime_context(fft_workers=...)` shims `np.in1d = np.isin`, routes 1D `irfft` to `workers=1` and 2D to `fft_workers`, and cleans up figures on exit.
3. **`cecSubProcess.py` `sys.path` Isolation**: All modules are prefixed (`redpy_*` / `plugins_redpy_*`) with qualified imports so `psysmon_seismic` and `psysmon_redpy` never collide.
4. **Zero-Wrap-Around Sub-Sample & Synchronous 3C Alignment**: Splits lags into exact integer time-domain buffer slices plus tiny `|frac| <= 0.5` Fourier phase shifts; groups 3C sensors by `(net, sta, loc)` so `Z` lags shift `E/N/Z` synchronously; supports optional `align_fmin`/`align_fmax` filtering strictly on a temporary lag-estimation copy so raw broadband 3C exports remain unfiltered; tracks `sr_by_ch` independently for heterogeneous multi-rate networks.
5. **Independent Stack & Aligned Event `obspy.Stream` Exporters**: Decouples pre-stack normalization (`window_amp` default), post-stack unit-peak rescaling (`False`), and aligned-event stream normalization (`False` — keeps true relative amplitudes); writes lossless `FLOAT64` MiniSEED (+ `_meta.csv`) and optional ObsPy `PICKLE` (preserving `tr.stats.redpy`) with both `true_utc` and `common_reference` timestamp modes.
6. **Non-Invasive Dedicated SQL `EventCatalog`**: Reuses pSysmon's existing `event_catalog`/`event` tables with `bulk_insert=True`, `author_uri='redpy'` overwrite guard, `duration >= 1.01 s`, zero-padded `fam_00001` tags, rich `description`, and Option B deterministic ordering (contiguous `fam 0 .. fam N-1` `db_id` blocks sorted strictly chronologically within each family, followed by optional orphans in chronological order).
7. **Two-Layer Event Duration Filtering & Pure `redpy_settings.cfg` Isolation (v0.2.1)**: Shared pure-NumPy/ObsPy engine (`redpy_duration.py`) implements Layer 1 single-station STA/LTA min/max length (exact `int(swin*fs)` parity, full-span masking, right-censoring protection) and Layer 2 physical moving-RMS envelope duration (isolated pre-event noise baseline, median DC removal + scale normalization, exact `last_above_idx` dip bridging, boundary look-back/look-ahead via `_build_window_stream()`, accumulating multi-`nsec` rejection stats), all defaulting to `0.0` (disabled / bit-for-bit upstream fast-path) and strictly excluded from `redpy_settings.cfg`.
8. **Dynamic `winlen_sec` & Auto Native Sampling Rate (`samprate = 0.0`)**: Replaces hardcoded `100 Hz` / sample-based `winlen` with `winlen_sec` (`10.0 s` default) converted via even `scipy.fft.next_fast_len(..., real=True)` `>= 64` using actual stream rates (`detect_stream_samprate()`, SCNL-scoped, MiniSEED float-jitter snapped). Guards strict `< Nyquist`, auto-expands unused `fmin`/`fmax` for FI bands when `skip_redpy_filter=True`, protects upstream `_filter_merge()` from jitter-induced Fourier resampling and late lower-rate station crashes, caches `O(1)` looper timing params after Window 1, removes full-stream QC copying + `O(W log W)` gap sorting in `TraceDisplay`, and supports explicit JSON trigger preset import (`Load Trigger Preset (.json)`) with `Filter Preview` auto-sync.

---

## 4. Verification & Test Suite

All 10 modules and all integration seams are verified by an automated **26-test** headless suite in [`psysmon_redpy/tests/test_integration.py`](file:///home/db/Software/psysmon/psysmon_redpy/tests/test_integration.py).

### How to Run Tests
```bash
PYTHONPATH=/home/db/Software/psysmon:/home/db/Software/REDPy /home/db/Software/psysmon/.venv/bin/python -m unittest -v psysmon_redpy.tests.test_integration
```

### Test Coverage Overview (26 Tests)
- `test_01`–`test_15`: Core discovery & `sys.path` isolation, virtual array centroids, 5-level config precedence, trigger plugin exact parity & `MaskedArray`, `backfill` + checkpoints, `skip_redpy_filter` + missing station, `Detector.expand()` `deepcopy`, chunked guard & dual-looper buffers, `EventLooper` `catfill`, `resume_existing` + `ptime` warning, `RedpyOutputNode` reports/PDFs/junk, `RedpyCatalogManageNode` NumPy 2.4 + compare, SQL `EventCatalog` bulk export + overwrite guard, `pickle` + `CollectionFileEncoder`/`Decoder` round-trip (all 4 nodes), Matplotlib 3.10 `ViewNode` annotations.
- `test_16_stack_math_subsample_alignment_and_dead_traces`: Sub-sample shift recovery (`+0.35` smp to `< 0.02` smp), `mean`/`median`/`pws`, `normalize_stack_output`, automatic `mean_cc_to_stack` & `snr_gain` QC metrics, dead/zero-trace exclusion.
- `test_17_output_node_hdf5_family_stack_and_aligned_stream`: Option 1 HDF5 stack-only, aligned-stream-only, and combined exports with station filtering, `FLOAT64` `.mseed` + `.pkl` (`tr.stats.redpy`) + `_meta.csv`, `true_utc` vs `common_reference`, `per_station_files=True`, `aligned_stream_apply_norm`, headless PNG, zero leaked `plt` figures.
- `test_18_event_looper_3c_family_stack_and_bandpass_align`: Option 2 3C (`HHZ/HHN/HHE`) multi-family `EventLooper` run with strong low-frequency microseismic drift + jitter + S–P lag proving `per_station_3c` + `align_fmin`/`align_fmax` aligns accurately while keeping exported 3C waveforms unfiltered and preserving S–P timing, plus heterogeneous multi-rate stations (`200 Hz` + `100 Hz`).
- `test_19_event_looper_stack_guards_and_ungrouped_catalog`: `TimeWindowLooper` (`event=None`) abort guard, 0-event `cleanup()`, `max_events_per_family` cap, and ungrouped `all_events` catalog stacking.
- `test_20_single_station_hdf5_stack`: Option 1 numeric stack + aligned stream + plot when `nsta == 1`.
- `test_21_upstream_redpy_untouched`: Verifies `/home/db/Software/REDPy` remains 100% clean.
- `test_22_stalta_min_max_trigger_length`: Layer 1 STA/LTA min/max length filtering on oscillating sustained CFs, truncate mode (`delete_long_trigger=False`), brief marginal pokes, right-censored edge protection, defensive bounds warnings, disabled `0.0` parity, and live multi-`nsec` `RedpyDetectorNode` backfill with accumulated `window_duration_stats`.
- `test_23_envelope_duration_filter_and_preset_roundtrip`: Layer 2 physical envelope-duration math (`last_above_idx` exact duration across P–S dips, `+5000` DC offset, `1e9` pre-event glitch, zero-gap exclusion, wide `env_smooth_sec=4.0` baseline isolation, right-censoring + normalized NSLC), `TraceDisplay` independence from `show_qc_classification`, viewport-culled `RedpyTriggerViewNode` rendering (`MAX_SPANS_PER_CATEGORY=2000`, `D=...s`), 29-key JSON preset round-trip, pure `redpy_settings.cfg` check via `redpy.Config`, dynamic buffers, live boundary-crossing tremor backfill, `__deepcopy__`, `pickle`/`CollectionFileEncoder` round-trip, and upstream git-clean check.
- `test_24_winlen_sec_fast_fft_and_auto_samprate`: `winlen_sec_to_samples()` across `50–500 Hz` (even fast FFT + prime guard `734 -> 750`), `detect_stream_samprate()` (jitter snap, `expected_scnls` SOH exclusion, `'' <-> 'XX'`, heterogeneous warning), multi-rate & outage-station `TraceDisplay` QC & `O(W)` gap-check parity, `RedpyTriggerView` preset filtering (`apply_redpy_bandpass`), `write_redpy_config()` strict Nyquist (`20 Hz`) & `skip_redpy_filter=True` FI passband auto-expansion & FI resolution warning, live `200 Hz` (jitter-snapped) & `250 Hz` (`640` smp) auto-`samprate=0.0` backfills, late lower-rate station guard, `O(1)` cached timing params, `resume_existing` `.cfg` buffers, and `pickle`/`CollectionFileEncoder` round-trip.
- `test_25_tracedisplay_preset_import`: `save_trigger_preset()` float rounding polish (`0.49999999999999994 -> 0.5`), `RedpyTriggerView.load_preset_file()` / `apply_preset_dict()` with full filter presets (`apply_redpy_bandpass -> True`) and ProcessingStack presets (`apply_redpy_bandpass -> False`), partial JSON preservation of omitted keys & display toggles, type coercion & limit clamping (incl. bool rejection & float-to-int `nstac`), invalid/unrelated JSON rejection, session directory/filename memory, active-view redraw trigger, and `_flush_pending_gui_edits()` uncommitted `FloatSpin` sync.
- `test_26_sql_event_catalog_intra_family_chronological_order`: Option B SQL `EventCatalog` & `ResultBag` ordering with 3 overlapping families, deliberately unsorted merged `get_members()` arrays, non-zero `windowStart` shifts, unsorted `otable` orphans, and identical-timestamp deterministic `rtable_id`/`otable_id` tie-breaking, verified via real SQLite `Catalog.load_events` (unfiltered & tag-filtered) and `publish_redpy_results`.

---

## 5. How to Resume Work in a New Conversation

When starting a fresh conversation, provide this prompt to resume immediately without redundant discovery:

```markdown
Please read the project handoff document at:
/home/db/Software/psysmon/psysmon_redpy/HANDOFF.md

The REDPy and psysmon_redpy integration (v0.2.1) is complete, stable, and verified with 26 passing tests.
Please pick up from here and help me with: [DESCRIBE YOUR TASK HERE]
```
