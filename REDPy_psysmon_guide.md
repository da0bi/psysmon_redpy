# REDPy in pSysmon: Architecture, Node Reference & Best Practice Guide

The **`psysmon_redpy`** package integrates **REDPy** (*Repeating Earthquake Detector in Python*, v1.2.0, [USGS / Alicia Hotovec-Ellis](https://code.usgs.gov/vsc/REDPy)) into the **pSysmon** seismological processing and monitoring framework.

This guide provides a complete technical overview of how `psysmon_redpy` is implemented as a non-invasive external pSysmon package, a full parameter reference for the `TraceDisplay` plugin and all four collection/looper nodes (including the optional `base_config_file` REDPy `settings.cfg` template mechanism and both HDF5 & `EventLooper` family waveform stacking / aligned `obspy.Stream` exporters), end-to-end best-practice workflows, and an operational troubleshooting checklist.

---

# 1. Package Architecture & External Implementation

pSysmon manages multi-source waveform archives (`WaveClients`), station metadata (`GeometryInventory`), interactive waveform inspection (`TraceDisplay`), continuous and event-driven processing pipelines (`TimeWindowLooper`, `EventLooper`, `ProcessingStackLooperChild`), structured CSV results (`ResultBag`), and SQL event catalogs (`event_catalog` / `event`). REDPy provides STA/LTA network coincidence triggering, automated spike/harmonic/teleseism quality control, FFT-based cross-correlation, OPTICS family clustering, PyTables HDF5 persistence, and interactive Bokeh/HTML visualization.

To unite both frameworks cleanly while keeping upstream **REDPy** (`/home/db/Software/REDPy`) **100% untouched**, `psysmon_redpy` is implemented as a standalone **External pSysmon Package** located at:

- **External Package Root**: [`/home/db/Software/psysmon/psysmon_redpy/`](file:///home/db/Software/psysmon/psysmon_redpy/)
- **Upstream REDPy Repository (Unmodified)**: [`/home/db/Software/REDPy/`](file:///home/db/Software/REDPy/)
- **Auto-Discovery**: Configured via `ext_pkg_dir = "/home/db/Software/psysmon"` in [`~/.config/psysmon/psysmon.cfg`](file:///home/db/.config/psysmon/psysmon.cfg), alongside `psysmon_seismic`.

```
┌──────────────────────────────────────────────────────────────────────────────┐
│                                 pSysmon Core                                 │
│  ┌──────────────────────┐  ┌──────────────────────┐  ┌────────────────────┐  │
│  │     WaveClients      │  │  GeometryInventory   │  │ Preferences & SQL  │  │
│  │ (PsysmonDb, SDS, SL) │  │ (Stations, Channels) │  │  (EventCatalog)    │  │
│  └──────────┬───────────┘  └──────────┬───────────┘  └─────────┬──────────┘  │
└─────────────┼─────────────────────────┼────────────────────────┼─────────────┘
              │ obspy.Stream            │ (lat, lon, SCNL)       │ Preferences /
              ▼                         ▼                        │ SQL Catalogs
┌──────────────────────────────────────────────────────────────────────────────┐
│                     psysmon_redpy (10 Collision-Proof Modules)               │
│                                                                              │
│  [RedpyTriggerView] (TraceDisplay ViewPlugin — plugins_redpy_trigger.py)     │
│  • Zero `redpy` imports (protects wxPython WXAgg backend)                    │
│  • Live STA/LTA CF, Layer 1/2 duration filters (redpy_duration.py),          │
│    network coincidence (nstac), Junk/Teleseism QC & winlen overlay           │
│  • Exports all 29 tuned parameters to JSON trigger preset (.json)            │
│                                    │                                         │
│                                    ▼ (optional JSON preset + base .cfg)      │
│  [RedpyDetectorNode] (LooperCollectionChildNode — redpy_detector.py)         │
│  • Runs under TimeWindowLooper (backfill / bothfill) OR EventLooper (catfill)│
│  • Zero-disk in-memory waveform & duration filtering (PsysmonWaveformAdapter)│
│  • Scoped runtime compat context (NumPy 2.4 np.in1d, SciPy irfft workers)    │
│  • Writes <looper_dir>/redpy/{redpy_settings.cfg, h5/*.h5, runs/<group>/}    │
│                                    │                                         │
│            ┌───────────────────────┼───────────────────────┐                 │
│            ▼                       ▼                       ▼                 │
│  [RedpyOutputNode]        [RedpyCatalogManageNode]  [RedpyFamilyStackNode]   │
│  (redpy_output.py)        (redpy_manage.py)         (redpy_family_stack.py)  │
│  • Force re-plot & PDFs   • Remove / prune fams     • Runs under EventLooper │
│  • Reports & junk plots   • Clear junk & expand     • Raw / 3C (E,N,Z) stacks│
│  • Tab 6: HDF5 Family     • Catalog compare &       • per_station_3c + lag   │
│    Stacks & Aligned         median locations          bandpass (align_fmin/x)│
│    ObsPy Streams (via redpy_stack.py)               • Aligned ObsPy Streams  │
└────────────┬───────────────────────┬───────────────────────┬─────────────────┘
             │                       │                       │
             ▼                       ▼                       ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│                        Native REDPy & pSysmon Outputs                        │
│  • REDPy HDF5 + Bokeh HTML + PNG + PDF + catalog.txt / swarm.csv             │
│  • Family Stacks: famNNNNN_stack.{mseed,npz,csv,png} + aligned ObsPy Streams │
│  • pSysmon ResultBag CSVs (redpy_repeaters, redpy_families, family_stacks)   │
│  • Opt-in SQL EventCatalog (`redpy_<groupname>`) -> TraceDisplay/EventLooper │
└──────────────────────────────────────────────────────────────────────────────┘
```

### 1.1 Environment Setup (`uv`) & Non-Invasive Dependency Strategy

pSysmon runs inside its dedicated `uv`-managed Python virtual environment at `/home/db/Software/psysmon/.venv` (managed by `/home/db/Software/psysmon/pyproject.toml` and `uv.lock`; Python 3.13.5, `numpy 2.4.2`, `scipy 1.18.1`, `pandas 2.3.3`, `obspy 1.5.1`, `matplotlib 3.10.9`, `wxPython 4.2.4`).

REDPy's additional runtime dependencies (`tables`, `bokeh>=3.0`, `cartopy`, `scikit-learn`) and REDPy itself are declared in `/home/db/Software/psysmon/pyproject.toml` and synced into `.venv` via `uv sync` (or equivalently installed without altering pSysmon's existing scientific stack):

```bash
uv pip install --python /home/db/Software/psysmon/.venv/bin/python tables "bokeh>=3.0" cartopy scikit-learn
uv pip install --python /home/db/Software/psysmon/.venv/bin/python --no-deps -e /home/db/Software/REDPy
```

### 1.2 External Package Isolation & Lazy-Import Architecture

Several subtle runtime interactions between pSysmon and REDPy are explicitly engineered away inside `psysmon_redpy`:

1. **Collision-Proof Module Prefixes (`cecSubProcess.py`)**:
   When pSysmon executes a collection in a worker subprocess (`cecSubProcess.py`), it appends every external package directory directly onto `sys.path`. All modules inside `psysmon_redpy` are strictly prefixed (`redpy_*` or `plugins_redpy_*`) and imported with fully qualified package paths (`from psysmon_redpy.redpy_utils import ...`), preventing collisions with `psysmon_seismic` (`utils.py`, `gui.py`, `client.py`) and avoiding shadowing the upstream `redpy` package.

2. **Zero Top-Level `redpy` Imports (Protecting `WXAgg`)**:
   Upstream REDPy calls `matplotlib.use('agg')` at import time inside `redpy/outputs/image.py` and `redpy/outputs/mapping.py`. Importing `redpy` inside pSysmon's interactive wxPython GUI process can disrupt `TraceDisplay`'s `WXAgg` canvas. Therefore:

   - **No module in `psysmon_redpy` imports `redpy` at module import time.**
   - All collection nodes lazy-import `redpy` strictly inside `execute()` / `cleanup()` (which execute inside pSysmon's headless worker subprocess `cecSubProcess.py`).
   - `plugins_redpy_trigger.py`, `redpy_duration.py`, `redpy_stack.py`, and `redpy_family_stack.py` **never import `redpy` at all**. Diagnostic stack figures in `redpy_stack.py` use Matplotlib's OO `Figure` + `FigureCanvasAgg` directly (zero `pyplot` state machine and zero leaked figures).

3. **Scoped Runtime Compatibility & Performance Context (`redpy_runtime_context`)**:
   All REDPy calls execute inside [`redpy_runtime_context(fft_workers=...)`](file:///home/db/Software/psysmon/psysmon_redpy/redpy_adapter.py):

   - **NumPy 2.4 Compatibility**: Upstream `redpy/detector.py` calls `np.in1d()`, which was removed in NumPy 2.0+. `redpy_runtime_context` temporarily aliases `np.in1d = np.isin` (identical for 1D arrays) and restores the original state on exit.
   - **SciPy `irfft` Thread Routing**: Upstream `redpy/correlation.py` hardcodes `irfft(..., workers=10)` even for tiny 1D 513-sample calls inside tight lag-alignment loops. The context manager routes 1D calls to `workers=1` (avoiding thread-pool overhead) and batched 2D calls to the configurable `fft_workers` preference (default `4`), restoring the original function on exit.
   - **Matplotlib Leak Guard**: Guarantees `plt.close('all')` on context exit so long multi-month runs and batch PDF/report generation never accumulate open Matplotlib figures.

### 1.3 Zero-Disk In-Memory Waveform Streaming & Dual-Looper Integration

Instead of exporting waveforms to temporary miniSEED files on disk, [`PsysmonWaveformAdapter`](file:///home/db/Software/psysmon/psysmon_redpy/redpy_adapter.py) subclasses `redpy.waveform.Waveform`, overrides `get_data()` to slice directly from pSysmon's in-memory `obspy.Stream`, and conditionally overrides `get_triggers()` when any `psysmon_redpy` duration filter is active (delegating bit-for-bit to upstream `Waveform.get_triggers()` when all duration bounds are `0.0` or `force=True`):

- **Dual-Looper Support**: `RedpyDetectorNode` automatically detects whether its parent is a `TimeWindowLooper` (`backfill` or `bothfill`) or an `EventLooper` (`catfill`) and dynamically adjusts `pre_stream_length` and `post_stream_length`:

  - **`TimeWindowLooper`**: `pre = max(atrig + max(lwin, ptrig), env_pre) + 5 s`, `post = max(atrig, env_post) + maxdt + 5 s` (~45 s / ~36 s for default `winlen=1024, samprate=100` when envelope filtering is off; expands automatically up to `600 s` when large `env_noise_pre_sec` or `env_max_duration` bounds are enabled via GUI or `trigger_preset_file`).
  - **`EventLooper`**: `pre = max(4 * atrig, env_pre) + 5 s`, `post = max(5 * atrig, env_post) + maxdt + 5 s` (~128 s / ~159 s) to satisfy REDPy's `catfill` window slicing (`[-3*atrig, +4*atrig]`) plus `get_data` padding (`+/- atrig`).

- **Fast Pre-Filtered Pipeline (`skip_redpy_filter`)**: When an upstream `ProcessingStackLooperChild` already detrended and bandpassed the stream (for example using `psysmon_seismic`'s accelerated stack with `ArrayStackingNode`), setting `skip_redpy_filter = True` bypasses REDPy's redundant 2-corner bandpass while still checking each trace's sampling rate against `samprate`. If `source_sr / samprate` is an exact integer (e.g., 400 Hz &rarr; 100 Hz), it uses fast strided decimation (`decimate(factor, no_filter=True)`); otherwise it falls back to Fourier resampling.
- **Deterministic Geometry & Virtual Array Centroids**: Station coordinates `(stalats, stalons)` and deterministic SCNL ordering are extracted directly from pSysmon's `geometry_inventory` via [`extract_channel_metadata()`](file:///home/db/Software/psysmon/psysmon_redpy/redpy_utils.py). When virtual beam stations from `ArrayStackingNode` (e.g. `AP231` stacked from `AP231A/B/C`) are present, centroid coordinates are computed automatically from the constituent physical stations. Missing stations during outages are cleanly padded with zero traces so REDPy's fixed HDF5 channel schema (`nsta`) is never violated.
- **Safe `deepcopy` During `Detector.expand()`**: `PsysmonWaveformAdapter` stores **no** references to `project`, SQL sessions, or GUI objects and implements a custom `__deepcopy__` that shallow-references the active `stream` while preserving `duration_params`, ensuring `Detector.expand()` (triggered automatically when family strings exceed `max_famlen` or when >500 rows are removed) never crashes or duplicates waveform buffers in RAM.

### 1.4 Output Directory Layout, `ResultBag`, and Dedicated SQL `EventCatalog`

#### Directory Layout

When executed inside a `TimeWindowLooper` or `EventLooper`, `RedpyDetectorNode` writes all native REDPy files into a self-contained `redpy/` subdirectory inside the looper's process folder:

```
<looper_output_dir>/
├── redpy/
│   ├── redpy_settings.cfg              # Materialized REDPy config (absolute paths, pure v1.2.0 keys)
│   ├── h5/
│   │   └── <groupname>.h5              # Native REDPy PyTables HDF5 database
│   ├── runs/
│   │   └── <groupname>/                # Bokeh HTML timelines, families/, reports/, junk/, stacks/
│   │       ├── overview.html
│   │       ├── overview_recent.html
│   │       ├── catalog.txt
│   │       ├── catalog_families.txt
│   │       ├── swarm.csv
│   │       ├── families/
│   │       └── stacks/                 # Option 1 HDF5 stacks & aligned ObsPy Streams
│   └── log/
├── redpy_repeaters/                    # pSysmon ResultBag TableResult CSV
├── redpy_families/                     # pSysmon ResultBag TableResult CSV
└── redpy_family_stacks/                # pSysmon ResultBag TableResult CSV (stack QC summary)
```

Option 2 ([`RedpyFamilyStackNode`](file:///home/db/Software/psysmon/psysmon_redpy/redpy_family_stack.py)) writes its 3C / full-bandwidth stacks and aligned event gathers into `<event_looper_dir>/redpy_stacks/` (or any custom `output_dir`) and publishes `redpy_family_stacks` into the `EventLooper` output directory.

Because `redpy_settings.cfg` uses absolute paths (with guaranteed trailing `os.sep` on `outputpath`) and strictly excludes `psysmon_redpy`'s adapter-only duration parameters, the resulting database is 100% compatible with both `RedpyOutputNode` / `RedpyCatalogManageNode` and upstream REDPy CLI tools such as `redpy-remove-family-gui -c <looper_dir>/redpy/redpy_settings.cfg`.

#### Dedicated SQL `EventCatalog` Integration (Opt-In)

Rather than altering pSysmon's project SQL schema (`.ppr`) with custom tables, `psysmon_redpy` uses pSysmon's **existing** `event_catalog` and `event` SQL tables via an opt-in bulk exporter (`export_psysmon_event_catalog = True`):

- **Catalog Isolation & Overwrite Guard**: Events are written into a dedicated catalog named `redpy_<groupname>` (or any custom name) stamped with `author_uri = 'redpy'` and `[psysmon_redpy]` in its catalog description. In `replace_catalog` mode, `psysmon_redpy` refuses to overwrite any catalog not owned by REDPy, guaranteeing manual or STA/LTA pSysmon catalogs can never be accidentally modified.
- **High-Throughput Bulk Insert**: Uses `catalog.write_to_database(project, bulk_insert=True)` to insert thousands of repeating events in a single transaction instead of 1-by-1 commits.
- **Zero-Padded Tags & Rich Descriptions**: Every exported event carries:

  - **`tags`**: `['redpy', 'fam_00001', 'core']` (or `'repeater'`, or `'orphan'`). Five-digit zero-padding (`fam_00001`) eliminates SQL `LIKE '%tag%'` substring collisions in `EventLooper` (so filtering for `fam_00001` never matches `fam_00010`).
  - **`end_time`**: `start_time + max(1.01, winlen / samprate)` seconds so every event passes `EventLooper`'s hardcoded 1-second minimum event length filter.
  - **`description`**: Compact summary such as `REDPy fam 1 (n=18, core, FI=0.42)` rendered directly by `TraceDisplay`'s `show events` plugin.
  - **`public_id`**: Stable deterministic identifier `redpy:<groupname>:fam<N>:id<rid>`.

### 1.5 Codebase Module Inventory

| Module | Primary Symbols | Role |
| :--- | :--- | :--- |
| [`__init__.py`](file:///home/db/Software/psysmon/psysmon_redpy/__init__.py) | `collection_node_modules`, `plugin_modules` | Package metadata (`version = "0.2.1"`, `docEntryPoint = "REDPy_psysmon_guide.md"`), locale safeguard, zero `redpy` imports. |
| [`redpy_duration.py`](file:///home/db/Software/psysmon/psysmon_redpy/redpy_duration.py) | `analyze_channel_trigger_onsets`, `run_coincidence_trigger_with_duration_filters`, `measure_trace_envelope_duration`, `evaluate_network_envelope_duration` | Shared pure-NumPy/ObsPy two-layer event duration filtering engine (Layer 1 single-station STA/LTA min/max length + Layer 2 physical moving-RMS envelope duration against frozen pre-event noise baseline); zero `redpy`/`wx` imports. |
| [`redpy_utils.py`](file:///home/db/Software/psysmon/psysmon_redpy/redpy_utils.py) | `write_redpy_config`, `resolve_duration_filter_params`, `extract_channel_metadata`, `export_to_psysmon_event_catalog`, `publish_redpy_results` | 5-level config materialization (pure REDPy `.cfg` guard), geometry & virtual array centroids, 29-key JSON preset I/O, `ResultBag` publishing, bulk SQL `EventCatalog` export/load. |
| [`redpy_adapter.py`](file:///home/db/Software/psysmon/psysmon_redpy/redpy_adapter.py) | `redpy_runtime_context`, `create_psysmon_waveform_adapter` | Zero-disk `PsysmonWaveformAdapter(Waveform)`, optional Layer 1/2 `get_triggers()` override with boundary tail extraction & accumulating stats, fast strided decimation, safe `__deepcopy__`, NumPy 2.4 & SciPy `irfft` worker context manager. |
| [`redpy_stack.py`](file:///home/db/Software/psysmon/psysmon_redpy/redpy_stack.py) | `align_family_waveforms`, `compute_family_stack`, `export_family_stack_products`, `plot_family_stack_figure` | Shared pure-NumPy/SciPy/ObsPy family alignment, mean/median/PWS stacking, automatic QC metrics (`mean_cc_to_stack`, `snr_gain`), `FLOAT64` MiniSEED / Pickle `obspy.Stream` export, and headless `FigureCanvasAgg` plotting. |
| [`plugins_redpy_trigger.py`](file:///home/db/Software/psysmon/psysmon_redpy/plugins_redpy_trigger.py) | `RedpyTriggerView`, `RedpyTriggerViewNode`, `compute_network_triggers_and_qc` | Interactive `TraceDisplay` `ViewPlugin` (zero `redpy` import), live single-pass STA/LTA + Layer 1/2 duration filtering + coincidence + Junk/Teleseism QC + `winlen` overlay + 29-key JSON preset export. |
| [`redpy_detector.py`](file:///home/db/Software/psysmon/psysmon_redpy/redpy_detector.py) | `RedpyDetectorNode` | `LooperCollectionChildNode` supporting `TimeWindowLooper` (`backfill`/`bothfill`) and `EventLooper` (`catfill`), duration filtering controls, dynamic buffers, checkpoints, concise logging, cleanup exports. |
| [`redpy_output.py`](file:///home/db/Software/psysmon/psysmon_redpy/redpy_output.py) | `RedpyOutputNode`, `parse_family_list` | Standalone `CollectionNode` for force re-plotting, custom timelines, detailed HTML reports, vector PDFs, junk QC plots, `meta.html`, Option 1 HDF5 family stacks & aligned `obspy.Stream` export, and SQL/ResultBag exports. |
| [`redpy_family_stack.py`](file:///home/db/Software/psysmon/psysmon_redpy/redpy_family_stack.py) | `RedpyFamilyStackNode` | `LooperCollectionChildNode` under `EventLooper` for Option 2 full-bandwidth / 3C (`E`, `N`, `Z`) family waveform stacking (`per_station_3c` + optional `align_fmin`/`align_fmax`) and aligned individual-event `obspy.Stream` export. |
| [`redpy_manage.py`](file:///home/db/Software/psysmon/psysmon_redpy/redpy_manage.py) | `RedpyCatalogManageNode` | Standalone `CollectionNode` for explicit removal, small-family pruning (`listonly=True` safe dry-run default), junk clearing, HDF5 table expansion, catalog comparison, and family locations. |

---

# 2. Complete Node & Plugin Parameter Reference

## 2.1 `RedpyTriggerView` (`TraceDisplay` `ViewPlugin`)

*Activated from the `TraceDisplay` ribbon bar or menu under **`View` &rarr; `REDPy STA/LTA`** (shortcut: **`Ctrl+R`**), with its preferences dock toggled via **`View` &rarr; `Preferences` &rarr; `REDPy STA/LTA`** (shortcut: **`Alt+R`**). Opens a dedicated characteristic-function pane beneath each displayed channel and evaluates network coincidence + QC across all currently visible stations.*

| Group | Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- | :--- |
| **REDPy Trigger** | `trigalg` | SingleChoice | `classicstalta` | ObsPy STA/LTA algorithm: `classicstalta`, `recstalta`, or `delayedstalta`. |
| | `swin` | FloatSpin | `0.7` s | Short-term average (STA) window length (0.05–600 s). |
| | `lwin` | FloatSpin | `8.0` s | Long-term average (LTA) window length (0.5–3600 s). |
| | `trigon` | FloatSpin | `3.0` | STA/LTA trigger-ON threshold. Drawn as a dashed red horizontal line. |
| | `trigoff` | FloatSpin | `2.0` | STA/LTA trigger-OFF threshold. Drawn as a dotted orange horizontal line. |
| | `nstac` | IntegerSpin | `3` | Minimum number of simultaneously triggered channels required for a network coincidence trigger. |
| | `winlen_sec` | FloatSpin | `10.0` s | REDPy repeating-family cross-correlation window `[trig - 0.1*W, trig + 0.9*W]` in seconds. Converted dynamically from each trace's actual sampling rate to an even PocketFFT fast length `>= 64` (defines `mintrig = 0.75*W`, FI/spectral-kurtosis window, and green span preview). |
| | `min_trigger_length` | FloatSpin | `0.0` s | *(Layer 1, `0.0` = off)* Drops single-station STA/LTA trigger intervals `(t_off - t_on) < min_trigger_length` before network coincidence (right-censored trace-edge triggers are preserved). |
| | `max_trigger_length` | FloatSpin | `0.0` s | *(Layer 1, `0.0` = off)* Maximum single-station STA/LTA trigger duration (0–3600 s). Set `0.0` for exact upstream REDPy behavior. |
| | `delete_long_trigger` | CheckBox | `True` | *(Active only when `max_trigger_length > 0`)* Checked: masks and deletes the entire long single-station interval before coincidence sum. Unchecked: ObsPy truncate/force-release at `max_trigger_length`. |
| **Filter Preview** | `apply_redpy_bandpass` | CheckBox | `False` | Leave unchecked when filtering in `TraceDisplay`'s Processing Stack. Check to preview REDPy's standalone 2-corner zero-phase `[fmin, fmax]` bandpass (+ optional resample). |
| | `samprate` | FloatSpin | `0.0` Hz | Target REDPy sampling rate when `apply_redpy_bandpass` is checked (`0.0` = keep native data sampling rate without resampling; exported into JSON preset only when `apply_redpy_bandpass` is checked). |
| | `fmin` | FloatSpin | `1.0` Hz | Lower bandpass corner frequency (Hz; exported only when `apply_redpy_bandpass` is checked). |
| | `fmax` | FloatSpin | `10.0` Hz | Upper bandpass corner frequency (Hz; exported only when `apply_redpy_bandpass` is checked). |
| **Quality Control** | `show_qc_classification` | CheckBox | `True` | Evaluate REDPy's exact `clean_junk()` criteria on every surviving network trigger and color-code markers (`green` = accept, `red` = junk, `purple` = teleseism, `brown` = both). |
| | `kurtwin` | FloatSpin | `5.0` s | Time window centered on each trigger for time-domain kurtosis calculation. |
| | `kurtmax` | FloatSpin | `80.0` | Time-domain kurtosis threshold above which a channel is flagged as a spike. |
| | `kurtfmax` | FloatSpin | `150.0` | Amplitude-spectrum kurtosis threshold for harmonic noise / calibration pulses. |
| | `oratiomax` | FloatSpin | `0.20` | Maximum MAD outlier ratio (`z > 4.45`). Set to `1.0` to disable kurtosis/outlier checks. |
| | `filomin` | FloatSpin | `1.0` Hz | Lower bound of lower Frequency Index (FI) band. |
| | `filomax` | FloatSpin | `2.5` Hz | Upper bound of lower Frequency Index (FI) band. |
| | `fiupmin` | FloatSpin | `5.0` Hz | Lower bound of upper Frequency Index (FI) band. |
| | `fiupmax` | FloatSpin | `10.0` Hz | Upper bound of upper Frequency Index (FI) band. |
| | `telefi` | FloatSpin | `-1.5` | Frequency Index threshold below which a channel flags teleseismic energy. |
| | `teleok` | IntegerSpin | `2` | Number of channels with `FI < telefi` required to reject a trigger as a teleseism. |
| | `enforce_edge_margin` | CheckBox | `False` | When checked, discards triggers within `atrig = 3 * W` of display window edges (matches continuous `backfill` edge handling; off by default for tight interactive zooms). |
| **Envelope Duration** *(Collapsible)* | `env_min_duration` | FloatSpin | `0.0` s | *(Layer 2, `0.0` = off)* Rejects network triggers whose median physical waveform envelope duration $D_{\text{env}} < \text{env\_min\_duration}$ (catches sub-`swin` clicks, glitches, footsteps; runs independently of `show_qc_classification`). |
| | `env_max_duration` | FloatSpin | `0.0` s | *(Layer 2, `0.0` = off)* Rejects network triggers whose median physical waveform envelope duration $D_{\text{env}} > \text{env\_max\_duration}$ (catches steady tremor, rockfalls, helicopters even when LTA adapts early). |
| | `env_snr_factor` | FloatSpin | `2.5` | Envelope amplitude threshold multiplier above the frozen pre-event noise median ($E_{\text{thr}} = \text{env\_snr\_factor} \cdot E_{\text{noise}}$). |
| | `env_smooth_sec` | FloatSpin | `0.25` s | Moving-RMS smoothing window $W_{\text{smooth}}$ (0.05–10 s). Keep below `0.5 * env_min_duration` for crisp short-event rejection. |
| | `env_gap_tolerance_sec` | FloatSpin | `2.0` s | Maximum quiet dip below $E_{\text{thr}}$ bridged inside an event (bridges P–S gaps and coda troughs without adding `env_gap_tolerance_sec` to reported $D_{\text{env}}$). |
| | `env_noise_pre_sec` | FloatSpin | `10.0` s | Length of the isolated pre-event noise baseline window ending `max(1.0, 0.5 * env_smooth_sec)` before trigger onset (1–300 s). |
| **Display & Actions** | `show_channel_triggers` | CheckBox | `True` | Shade individual single-channel trigger intervals (viewport-culled, capped at 2,000 patches per category): yellow = accepted, hatched slate-blue (`\\\`) = rejected too short, hatched red-orange (`///`) = rejected too long. |
| | `show_corr_window` | CheckBox | `True` | Shade the repeating-family correlation window `[trig - 0.1*W, trig + 0.9*W]` on accepted triggers. |
| | `show_qc_labels` | CheckBox | `False` | Annotate each network trigger with compact `FI`, max kurtosis (`K`), and measured envelope duration (`D=...s` when Layer 2 is active). |
| | `y_scale` | SingleChoice | `linear` | Characteristic-function y-axis scaling (`linear` or `log`). |
| | **Recompute & Redraw** | ActionItem | Button | Flushes any pending spinbox edits and recomputes STA/LTA, duration filters, network coincidence, and QC on the current in-memory stream without re-reading disk, logging trigger count plus resolved `fs` and `winlen`. |
| | **Load Trigger Preset (.json)** | ActionItem | Button | Imports a previously saved REDPy trigger preset `.json` file into all matching preference controls (updating only keys present in the file while preserving display toggles), auto-syncs `apply_redpy_bandpass` (`True` if `fmin`/`fmax`/`samprate` are present, `False` otherwise), validates/clamps limits, and immediately redraws when the view is active. |
| | **Save Trigger Preset (.json)** | ActionItem | Button | Flushes pending spinbox edits and exports tuned trigger, `winlen_sec`, FI, QC, and duration-filter keys (`TRIGGER_PRESET_KEYS`) to a `.json` file loadable by `RedpyDetectorNode` or re-importable into `TraceDisplay` (includes `samprate`/`fmin`/`fmax` only when `apply_redpy_bandpass` is checked so inactive defaults never overwrite `RedpyDetectorNode`). |

#### `TraceDisplay` Visual Legend & Layer 1 vs. Layer 2 Duration Filtering Guide

| Visual Element | Meaning |
| :--- | :--- |
| **Yellow shaded channel span** | Accepted single-channel STA/LTA trigger interval (`t_on` &rarr; `t_off`) |
| **Hatched slate-blue channel span (`\\\`)** | Single-channel STA/LTA interval rejected by `min_trigger_length` (pre-coincidence) |
| **Hatched red-orange channel span (`///`)** | Single-channel STA/LTA interval rejected by `max_trigger_length` (`delete_long_trigger = True`) |
| **Green solid vertical line** (+ green span) | Accepted network trigger (`accept`) + REDPy correlation window (`[-0.1*W, +0.9*W]`) |
| **Cyan dash-dot vertical line** | Network trigger rejected by Layer 2 `env_min_duration` (`short_env`; label shows `D=...s`) |
| **Dark-orange dash-dot vertical line** | Network trigger rejected by Layer 2 `env_max_duration` (`long_env`; label shows `D=...s`) |
| **Red dashed / Purple dashed / Brown dotted line** | Rejected by REDPy QC: `junk` (spike/harmonic), `tele` (teleseism), or `both` |

> [!TIP]
> **Choosing Layer 1 vs. Layer 2 Duration Filtering (All Disabled at `0.0` by Default)**:
> - **Why two layers exist**: STA/LTA ratios self-adapt — on a steady 30-second rockfall or volcanic tremor, the LTA catches up to the STA within `~lwin` seconds and drops below `trigoff`, making STA/LTA trigger length look short (~2–4 s) even though physical shaking lasts 30 s. Conversely, a 0.1 s click smears across `swin` (0.7 s) in the STA/LTA CF.
> - **Use Layer 1 (`min_trigger_length` / `max_trigger_length`)** to drop brief marginal CF pokes (`< 0.5 s`) and long ramping/emergent STA/LTA triggers before coincidence summation (`delete_long_trigger = True` deletes the entire long interval cleanly).
> - **Use Layer 2 (`env_min_duration` / `env_max_duration`)** to measure true physical shaking duration $D_{\text{env}}$ against a **frozen pre-event moving-RMS noise baseline** (immune to LTA adaptation, raw DC offsets, zero-filled gaps, and pre-event glitches; bridges P–S dips `<= env_gap_tolerance_sec` while tracking exact `last_above_idx`).
> - **Swarm & smoothing tips**: In dense earthquake swarms where foreshocks occur every 5–10 s, shorten `env_noise_pre_sec` (e.g. `5–8 s`) or lengthen it (`20–30 s`) so background noise occupies `> 50%` of the pre-event median window. Keep `env_smooth_sec < 0.5 * env_min_duration` (default `0.25 s`) because boxcar RMS smoothing broadens impulses to width $\approx W_{\text{smooth}}$.
> - **Performance & Replicated Traces**: `RedpyTriggerView` computes per-channel CFs in a single shared pass (~2&times; faster), slices QC snippets per-trace without copying the full display stream, uses $O(W)$ gap checks, applies min-max envelope decimation when plotting >100,000 samples, and culls channel spans to the visible viewport. If `ArrayStackingNode` is active in `output_mode = 'replicate'`, switch it to `output_mode = 'replace'` so identical traces do not inflate `nstac`.

---

## 2.2 `RedpyDetectorNode` (`LooperCollectionChildNode`)

*Node name: **`REDPy Detector`** (`category = 'Repeating Earthquakes'`). Runs as a child node under `TimeWindowLooper` (`backfill` / `bothfill`) or `EventLooper` (`catfill`), optionally downstream of `ProcessingStackLooperChild`.*

### Tab 1: `Run`

| Group | Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- | :--- |
| **Identity & Mode** | `title` | TextEdit | `REDPy Catalog` | Title shown on REDPy HTML timelines, family pages, and HDF5 attributes. |
| | `groupname` | TextEdit | `default` | Run identifier (no spaces); names `<groupname>.h5`, `runs/<groupname>/`, and default SQL catalog `redpy_<groupname>`. |
| | `run_mode` | SingleChoice | `initialize_new` | • `initialize_new`: Creates a fresh HDF5 catalog inside `<looper_dir>/redpy/`.<br>• `resume_existing`: Opens and appends to an existing REDPy run pointed to by `existing_redpy_dir`. |
| | `existing_redpy_dir` | DirBrowse | `''` | Existing looper folder, `redpy/` subfolder, or directory containing `redpy_settings.cfg` (used when `run_mode = resume_existing`). |
| | `base_config_file` | FileBrowse | `''` | Optional REDPy `settings.cfg` template file supplying advanced/niche keys not exposed in the GUI. See **Section 2.2.1** for full precedence rules and examples. |
| | `trigger_preset_file` | FileBrowse | `''` | Optional `.json` trigger preset exported from `TraceDisplay`'s `RedpyTriggerView`. Overrides matching trigger, `winlen_sec`, filter, QC, and duration-filter parameters at runtime. |
| **Stations & Catalog (Bothfill / Catfill)** | `station_order` | TextEdit | `''` | Optional comma-separated station order (e.g. `AP231,AP232,AP233`). Blank uses deterministic alphabetical SCNL sorting. |
| | `station_offsets` | TextEdit | `0` | Optional comma-separated left time-shift per channel in seconds (e.g. `0,0.4,0.8`), or `0` to disable. Must match `nsta` if non-zero. |
| | `printsta` | IntegerSpin | `0` | 0-based channel index used for family preview thumbnails and amplitude timelines (auto-clamped to `0..nsta-1`). |
| | `catalog_source` | SingleChoice | `none` | Optional catalog for `TimeWindowLooper` **`bothfill`** mode (forces catalog events in addition to continuous STA/LTA): `none`, `psysmon_event_catalog`, or `csv_file`. Ignored under `EventLooper`. |
| | `event_catalog_name` | TextEdit | `''` | Name of an existing pSysmon SQL `EventCatalog` when `catalog_source = psysmon_event_catalog`. |
| | `catalog_csv_file` | FileBrowse | `''` | Path to a CSV catalog (containing a `Time` column) when `catalog_source = csv_file`. |
| | `force_trigger` | CheckBox | `False` | Under `EventLooper` (`catfill`), forces a trigger at every event's `start_time` and bypasses STA/LTA, duration filters, and junk QC. |
| | `use_arrival_time` | CheckBox | `False` | Estimate P-wave arrival time to network center for CSV catalogs containing `Latitude`, `Longitude`, and `Depth`. |
| **Runtime & Scaling** | `nsec` | IntegerSpin | `3600` s | Internal REDPy sub-chunk duration (60–86400 s). Large looper windows (e.g. 24 h) are automatically subdivided into `nsec` steps. |
| | `minorph` | FloatSpin | `0.05` d | Minimum retention age (days) for low-SNR orphans before expiration. |
| | `maxorph` | FloatSpin | `7.0` d | Maximum retention age (days) for high-SNR orphans before expiration. |
| | `expire_orphans` | SingleChoice | `auto` | Controls orphan expiration: `auto` (`True` for `TimeWindowLooper`, `False` for `EventLooper`), `true`, or `false`. |
| | `max_famlen` | IntegerSpin | `30000` B | Initial byte allocation for HDF5 family member strings (auto-expands cleanly via `Detector.expand()` if exceeded). |
| | `merge_ratio` | FloatSpin | `0.0` | Force OPTICS core re-selection during family merges if the largest family holds less than `merge_ratio` of combined members (0.0–1.0; recommended `0.6` for large catalogs). |
| | `fft_workers` | IntegerSpin | `4` | Worker threads for batched 2D `scipy.fft.irfft` cross-correlation (1–32). 1D single-pair alignments automatically use `1` worker to avoid thread-pool overhead. |
| | `checkpoint_outputs_every_n_windows` | IntegerSpin | `0` | Mid-run incremental output refresh cadence. `0` writes outputs only on `cleanup()`. Set e.g. `7` on daily windows to update `overview.html` and catalogs every 7 windows while long runs execute. |
| | `verbose` | CheckBox | `False` | Enable REDPy's internal stdout logging in addition to pSysmon's structured per-window summary logs. |

### Tab 2: `Trigger & Filter`

| Group | Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- | :--- |
| **Filtering & Resampling** | `skip_redpy_filter` | CheckBox | `False` | Enable when an upstream `ProcessingStackLooperChild` already detrended and bandpassed the stream. Still enforces `samprate` (using fast strided integer decimation when `src_sr / samprate` is an exact integer) and automatically expands unused config `fmin`/`fmax` (`< Nyquist`) to encompass `[filomin, fiupmax]` so FI bands are not clipped. |
| | `samprate` | FloatSpin | `0.0` Hz | Uniform sampling rate stored inside REDPy HDF5 waveform tables (`0.0–2000 Hz`). **`0.0` = auto-detect native sampling rate** from the incoming stream (uses `min(rates)` with warning on heterogeneous streams). Set an explicit value (e.g. `100.0 Hz`) to intentionally downsample high-rate (`400–500 Hz`) data for smaller HDF5 files and faster long-term runs. |
| | `fmin` | FloatSpin | `1.0` Hz | Lower corner frequency for REDPy's 2-corner zero-phase Butterworth bandpass (Hz). |
| | `fmax` | FloatSpin | `10.0` Hz | Upper corner frequency (Hz; automatically clamped strictly `< samprate / 2`). |
| **Frequency Index (FI) Bands** | `filomin` | FloatSpin | `1.0` Hz | Lower bound of lower FI band (clamped within `[fmin, fmax]`). |
| | `filomax` | FloatSpin | `2.5` Hz | Upper bound of lower FI band. |
| | `fiupmin` | FloatSpin | `5.0` Hz | Lower bound of upper FI band. |
| | `fiupmax` | FloatSpin | `10.0` Hz | Upper bound of upper FI band. |
| **STA/LTA Coincidence Trigger** | `trigalg` | SingleChoice | `classicstalta` | Trigger algorithm: `classicstalta`, `recstalta`, or `delayedstalta`. |
| | `nstac` | IntegerSpin | `3` | Minimum coinciding channels required to trigger (auto-clamped to `nsta`). |
| | `swin` | FloatSpin | `0.7` s | Short-term average (STA) window length (s). |
| | `lwin` | FloatSpin | `8.0` s | Long-term average (LTA) window length (s). |
| | `trigon` | FloatSpin | `3.0` | STA/LTA trigger-ON threshold. |
| | `trigoff` | FloatSpin | `2.0` | STA/LTA trigger-OFF threshold. |
| | `min_trigger_length` | FloatSpin | `0.0` s | *(Adapter-only, `0.0` = off)* Minimum single-station STA/LTA interval length before coincidence (0–600 s). Omitted from `redpy_settings.cfg`. |
| | `max_trigger_length` | FloatSpin | `0.0` s | *(Adapter-only, `0.0` = off)* Maximum single-station STA/LTA interval length (0–3600 s). Omitted from `redpy_settings.cfg`. |
| | `delete_long_trigger` | CheckBox | `True` | *(Active when `max_trigger_length > 0`)* Checked deletes the entire long trigger before coincidence; unchecked truncates/force-releases at `max_trigger_length`. |

### Tab 3: `Quality Control`

| Group | Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- | :--- |
| **Spike & Harmonic Rejection** | `kurtwin` | FloatSpin | `5.0` s | Window centered on trigger for waveform kurtosis computation (s). |
| | `kurtmax` | FloatSpin | `80.0` | Time-domain kurtosis threshold above which a channel is flagged as a spike. |
| | `kurtfmax` | FloatSpin | `150.0` | Spectral kurtosis threshold above which a channel is flagged as harmonic noise / calibration pulse. |
| | `oratiomax` | FloatSpin | `0.20` | Maximum MAD outlier ratio (`z > 4.45`). Set to `1.0` to disable kurtosis/outlier rejection. |
| **Teleseism Rejection** | `telefi` | FloatSpin | `-1.5` | Frequency Index below which a channel flags teleseismic energy. |
| | `teleok` | IntegerSpin | `2` | Number of channels with `FI < telefi` required to classify a trigger as a teleseism (auto-clamped to `nsta`). |
| **Envelope Duration Filter** | `env_min_duration` | FloatSpin | `0.0` s | *(Adapter-only, `0.0` = off)* Minimum median physical envelope duration $D_{\text{env}}$ across triggering channels (0–600 s). |
| | `env_max_duration` | FloatSpin | `0.0` s | *(Adapter-only, `0.0` = off)* Maximum median physical envelope duration $D_{\text{env}}$ (0–3600 s; automatically expands `post_stream_length` up to 600 s). |
| | `env_snr_factor` | FloatSpin | `2.5` | Envelope amplitude threshold multiplier above the frozen pre-event noise median (1.1–50). |
| | `env_smooth_sec` | FloatSpin | `0.25` s | Moving-RMS envelope smoothing window $W_{\text{smooth}}$ (0.05–10 s). |
| | `env_gap_tolerance_sec` | FloatSpin | `2.0` s | Maximum quiet dip below threshold bridged inside an event (0.1–30 s; never added to $D_{\text{env}}$). |
| | `env_noise_pre_sec` | FloatSpin | `10.0` s | Isolated pre-event noise baseline window length ending `max(1.0, 0.5*W_smooth)` before onset (1–300 s; automatically expands `pre_stream_length`). |

### Tab 4: `Correlation`

| Group | Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- | :--- |
| **Cross-Correlation Matching** | `winlen_sec` | FloatSpin | `10.0` s | Repeating-family cross-correlation window `[trig - 0.1*W, trig + 0.9*W]` in seconds (`0.2–600.0 s`). Converted dynamically from the effective sampling rate to an even PocketFFT fast length `>= 64` (e.g. `1000` @ 100 Hz, `2000` @ 200 Hz, `2500` @ 250 Hz, `4000` @ 400 Hz) and written strictly as integer `winlen` into `redpy_settings.cfg`. |
| | `cmin` | FloatSpin | `0.70` | Minimum normalized cross-correlation coefficient required to match an orphan or join a family. |
| | `ncor` | IntegerSpin | `3` | Minimum number of channels exceeding `cmin` (auto-clamped to `nsta`). |
| | `use_nthcor` | CheckBox | `False` | When checked, stores and compares the `ncor`-th highest channel correlation instead of the maximum across stations. |
| | `corr_permit` | FloatSpin | `0.05` | Margin below `cmin` allowed to proceed to deeper lag-alignment checks (typically `0.05`–`0.20`). |
| **Large-Family Scaling Limits** | `corr_nrecent` | IntegerSpin | `0` | Correlate against the `N` most recently added members of a large family (`0` = all; recommended `500` for >1,000-member families). |
| | `corr_nyoungest` | IntegerSpin | `0` | Correlate against the `N` chronologically youngest members (`0` = all; recommended `500`). |
| | `corr_nlargest` | IntegerSpin | `0` | Correlate against the `N` highest-amplitude members (`0` = all; recommended `1000`). |

### Tab 5: `Outputs`

| Group | Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- | :--- |
| **REDPy Native Outputs (on Cleanup)** | `generate_outputs` | CheckBox | `True` | Generate REDPy HTML/PNG/catalog outputs when the looper finishes (`cleanup()`). |
| | `output_catalogs` | CheckBox | `True` | Write text catalogs (`catalog.txt`, `catalog_families.txt`, `swarm.csv`). |
| | `output_timelines` | CheckBox | `True` | Generate interactive Bokeh timelines (`overview.html`, `overview_recent.html`). |
| | `output_images` | CheckBox | `True` | Render family waveform and stack PNG plots inside `families/`. |
| | `output_html` | CheckBox | `True` | Generate per-family HTML pages inside `families/`. |
| | `plotformat` | TextEdit | `eqrate,fi,occurrence+occurrencefi,longevity` | Comma-separated Bokeh timeline rows (`+` groups subplots into tabs). |
| | `minplot` | IntegerSpin | `5` | Minimum family size to display on `overview.html`. |
| | `recplot` | FloatSpin | `14.0` d | Duration in days displayed on `overview_recent.html`. |
| | `dybin` | FloatSpin | `1.0` d | Rate histogram bin width for `overview.html` (days). |
| | `hrbin` | FloatSpin | `1.0` h | Rate histogram bin width for `overview_recent.html` (hours). |
| | `occurbin` | FloatSpin | `1.0` h | Occurrence bar bin width (hours). |
| | `amplims` | SingleChoice | `global` | Amplitude y-axis scaling on family plots: `global` or `family`. |
| | `verbosecatalog` | CheckBox | `False` | Write expanded verbose text catalog columns. |
| **pSysmon Native Exports** | `export_result_bag` | CheckBox | `True` | Publish `redpy_repeaters` and `redpy_families` as pSysmon `TableResult` CSVs in the looper output directory. |
| | `export_psysmon_event_catalog` | CheckBox | `False` | Opt-in bulk export of detected repeaters into a dedicated pSysmon SQL `EventCatalog` for interactive browsing in `TraceDisplay` (`show events`) and downstream `EventLooper` filtering. |
| | `psysmon_output_catalog_name` | TextEdit | `''` | SQL `EventCatalog` name. Leave blank to auto-name `redpy_<groupname>`. |
| | `psysmon_export_mode` | SingleChoice | `replace_catalog` | • `replace_catalog`: Refreshes the REDPy-managed catalog so family renumbering stays in sync (refuses to touch non-REDPy catalogs).<br>• `append_new`: Inserts only events whose `public_id` is not yet stored. |
| | `include_orphans_in_catalog` | CheckBox | `False` | When checked, also exports current ungrouped orphans (tagged `['redpy', 'orphan']`) into the SQL `EventCatalog`. |

---

### 2.2.1 `base_config_file` (Optional REDPy `settings.cfg` Template)

To keep `RedpyDetectorNode`'s GUI uncluttered while still offering 100% access to every upstream REDPy v1.2.0 configuration option, the **Run &rarr; Identity & Mode** tab provides an optional **`base settings.cfg template`** (`base_config_file`) file selector.

#### When to Use `base_config_file`

Leave `base_config_file` blank for standard runs. Provide a minimal `.cfg` file whenever you need any of the **~25 advanced / niche REDPy `[Settings]` keys** that are not individually exposed in `RedpyDetectorNode`'s GUI:

| Category | Unexposed REDPy `settings.cfg` Keys Unlocked via `base_config_file` |
| :--- | :--- |
| **Timeline Layout & Aesthetics** | `anotfile` (vertical timeline annotation CSV), `bokehendtime` (`trigger` / `now`), `timeline_vs` (`orphans` / `triggers`), `fispanlow` (default `-0.5`), `fispanhigh` (default `0.5`), `fixedheight` (`True`/`False`), `recbin` (hours) |
| **Meta-Overview Page Settings** | `mminplot` (0 = use `minplot`), `mrecplot` (default `30.0` d), `mhrbin` (default `1.0` h), `mrecbin` (default `1.0` h) |
| **External Catalog / ComCat Matching** | `checkcomcat` (`True`/`False`, requires internet), `datacenter` (default `USGS`), `serr` (default `5.0` s), `locdeg` (default `0.5`&deg;), `regdeg` (default `2.0`&deg;), `regmag` (default `2.5`), `telemag` (default `4.5`), `matchmax` (default `0`) |
| **Diagnostics** | `always_verbose` (`True`/`False`) |

#### Exact 5-Level Merge Precedence

When `RedpyDetectorNode` initializes a new run (`write_redpy_config()`), it merges configuration values in **strict ascending priority** (higher levels always win):

1. **Level 1 (Lowest) — REDPy v1.2.0 Built-In Defaults** (`REDPY_DEFAULTS`).
2. **Level 2 — Optional `base_config_file` (`.cfg` template)**: Any recognized key under `[Settings]` is loaded (inline `#` / `;` comments are supported and stripped cleanly; unrecognized keys log a warning and are ignored).
3. **Level 3 — `RedpyDetectorNode` GUI Preferences**: All exposed GUI parameters override matching keys from `base_config_file`.
4. **Level 4 — Optional `trigger_preset_file` (`.json` from `TraceDisplay`)**: Overrides matching REDPy `.cfg` trigger, filter, FI, and QC keys (`TRIGGER_PRESET_KEYS`). The 9 `psysmon_redpy` duration-filter keys (`min_trigger_length`, `max_trigger_length`, `delete_long_trigger`, `env_*`) are automatically routed to `PsysmonWaveformAdapter` via `resolve_duration_filter_params()` and **omitted from `redpy_settings.cfg`** so `redpy.Config` stays 100% pure upstream REDPy v1.2.0.
5. **Level 5 (Highest) — Authoritative pSysmon-Managed Fields**: Paths (`outputpath` with guaranteed trailing `os.sep`, `filename`, `searchdir`, `server = file`, `preload = 0.0`) and station geometry (`nsta`, `station`, `channel`, `network`, `location`, `stalats`, `stalons`) are always enforced from the active pSysmon project and looper directory so paths and station schemas can never become inconsistent.

Finally, REDPy invariants (`nstac <= nsta`, `ncor <= nsta`, `teleok <= nsta`, `0 <= printsta < nsta`, `fmin < fmax <= samprate/2`, FI bounds within `[fmin, fmax]`) are validated and clamped if needed. The merged result is written to `<looper_dir>/redpy/redpy_settings.cfg`, and the node explicitly logs every preserved advanced key from `base_config_file` (for example: `Preserved advanced REDPy keys from base_config_file: anotfile, fispanhigh, fispanlow, fixedheight`).

#### Minimal Copy-Pasteable `base_config_file` Examples

**Example A — Custom Timeline Annotations & FI Colorbar Scale (Offline-Safe):**

```ini
[Settings]
anotfile = /home/db/projects/apo23/annotations.csv
fispanlow = -1.0
fispanhigh = 1.0
fixedheight = True
bokehendtime = trigger
timeline_vs = triggers
```

**Example B — Enable Online USGS ComCat Cross-Checking on Family Pages:**

```ini
[Settings]
checkcomcat = True
datacenter = USGS
locdeg = 0.5
regdeg = 2.5
regmag = 2.5
telemag = 4.5
serr = 5.0
```

> [!NOTE]
> When `run_mode = resume_existing`, `RedpyDetectorNode` opens the existing `<existing_redpy_dir>/redpy_settings.cfg` directly so the existing HDF5 schema and channel ordering remain strictly preserved.

---

## 2.3 `RedpyOutputNode` (`CollectionNode`)

*Node name: **`REDPy Outputs & Reports`** (`category = 'Repeating Earthquakes'`). Standalone post-processing node operating on any existing REDPy run.*

| Tab / Group | Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- | :--- |
| **Data Source** | `redpy_dir` | DirBrowse | `''` | Target looper folder, `redpy/` subfolder, or directory containing `redpy_settings.cfg`. |
| | `verbose` | CheckBox | `False` | Enable REDPy console logging. |
| **Standard Outputs** *(Force / Update)* | `run_force_plot` | CheckBox | `True` | Execute `detector.output('force', ...)` to regenerate selected standard outputs. |
| | `plotall` | CheckBox | `False` | Re-render all families regardless of whether their membership changed (`reset printme`). |
| | `resetlp` | CheckBox | `False` | Reset `lastprint` column (repairs missing family image files). |
| | `startfam` | IntegerSpin | `0` | Starting family index (`0` = first; negative counts from end). |
| | `endfam` | IntegerSpin | `0` | Ending family index (`0` = last). |
| | `catalogs` | CheckBox | `True` | Write text catalogs (`catalog.txt`, `catalog_families.txt`, `swarm.csv`). |
| | `timelines` | CheckBox | `True` | Regenerate Bokeh HTML timelines (`overview.html`, `overview_recent.html`). |
| | `images` | CheckBox | `True` | Render family PNG plots. |
| | `html` | CheckBox | `True` | Write family HTML pages. |
| **Standard Outputs** *(Optional Timeline Overrides)* | `override_timeline_settings` | CheckBox | `False` | When checked, overrides the timeline keys below in memory for this output pass without modifying the saved `.cfg`. |
| | `plotformat` | TextEdit | `eqrate,fi,occurrence+occurrencefi,longevity` | Bokeh timeline subplot layout. |
| | `bokehendtime` | SingleChoice | `trigger` | Right edge of timeline: `trigger` or `now`. |
| | `timeline_vs` | SingleChoice | `orphans` | Background event rate curve: `orphans` or `triggers`. |
| | `minplot` | IntegerSpin | `5` | Minimum family size plotted on overview timeline. |
| | `recplot` | FloatSpin | `14.0` d | Recent timeline duration (days). |
| | `dybin` | FloatSpin | `1.0` d | Overview rate bin width (days). |
| | `hrbin` | FloatSpin | `1.0` h | Recent rate bin width (hours). |
| | `occurbin` | FloatSpin | `1.0` h | Occurrence bar bin width (hours). |
| | `amplims` | SingleChoice | `global` | Amplitude y-axis scaling (`global` or `family`). |
| | `anotfile` | FileBrowse | `''` | Optional REDPy annotation CSV file for vertical timeline markers. |
| **Detailed Reports** | `create_reports` | CheckBox | `False` | Generate interactive detailed family HTML reports (`reports/famN-report.html`). |
| | `report_families` | TextEdit | `''` | Family specification: `all`, comma-separated IDs, or inclusive ranges (e.g. `0, 2, 5-8`). |
| | `report_ordered` | CheckBox | `False` | Order waveforms and correlation matrix by OPTICS clustering order. |
| | `skip_recalculate_ccc` | CheckBox | `False` | Skip full pairwise correlation-matrix recalculation (recommended for families >1,000 members). |
| | `matrixtofile` | CheckBox | `False` | Export correlation matrix as a NumPy `.npy` file alongside the report. |
| **PDF & Junk** *(PDF Overview)* | `create_pdf_overview` | CheckBox | `False` | Generate publication-quality vector `overview.pdf`. |
| | `pdf_starttime` | TextEdit | `''` | Start time ISO string (blank = full catalog start). |
| | `pdf_endtime` | TextEdit | `''` | End time ISO string (blank = full catalog end). |
| | `pdf_binsize` | FloatSpin | `0.0` | Rate histogram bin size (`0.0` = inherit `dybin`). |
| | `pdf_usehrs` | CheckBox | `False` | Interpret `pdf_binsize` in hours instead of days. |
| | `pdf_minmembers` | IntegerSpin | `0` | Minimum family size (`0` = inherit `minplot`). |
| | `pdf_occurheight` | IntegerSpin | `3` | Relative vertical height ratio of the occurrence panel (1–20). |
| | `pdf_plotformat` | TextEdit | `eqrate,fi,occurrence,longevity` | PDF overview subplot format string. |
| **PDF & Junk** *(PDF Family & Junk)* | `create_pdf_family` | CheckBox | `False` | Generate vector PDF plots (`famN.pdf`) for selected families. |
| | `pdf_family_list` | TextEdit | `''` | Family IDs, ranges, or `all` (e.g. `0,2-4`). |
| | `plot_junk` | CheckBox | `False` | Generate `catalog_junk.txt` and `junk/*.png` waveform plots for tuning `kurtmax`, `kurtfmax`, `oratiomax`, and `telefi`. |
| **Meta & Exports** | `make_meta` | CheckBox | `False` | Build multi-run `meta.html` overview across multiple groups. |
| | `meta_runs` | TextEdit | `''` | Comma-separated groupnames for `meta.html` (blank = all groups under `meta_path`). |
| | `meta_path` | DirBrowse | `''` | Parent runs directory for `meta.html` (blank = current run's `outputpath`). |
| | `export_result_bag` | CheckBox | `True` | Refresh pSysmon `TableResult` CSVs (`redpy_repeaters`, `redpy_families`). |
| | `export_psysmon_event_catalog` | CheckBox | `False` | Export/sync repeaters into a dedicated pSysmon SQL `EventCatalog`. |
| | `psysmon_output_catalog_name` | TextEdit | `''` | SQL `EventCatalog` name (blank = `redpy_<groupname>`). |
| | `psysmon_export_mode` | SingleChoice | `replace_catalog` | `replace_catalog` or `append_new`. |
| | `include_orphans_in_catalog` | CheckBox | `False` | Include current orphans in the SQL `EventCatalog` export. |
| **Family Stacks** *(Selection & Alignment)* | `export_family_stacks` | CheckBox | `False` | Master toggle to compute Option 1 HDF5 family stacks and/or aligned event `obspy.Stream` gathers directly from `<groupname>.h5` (`rtable`, works for `nsta == 1` and `nsta > 1`). |
| | `stack_families` | TextEdit | `all` | Family indices, inclusive ranges, or `all` (e.g. `0, 2, 5-8`). |
| | `stack_stations` | TextEdit | `''` | Optional comma/space-separated station codes or globs (`''` = all stations). |
| | `stack_pre_sec` | FloatSpin | `0.0` s | Pre-onset duration (`0.0` = REDPy standard `0.5 * winlen / samprate`). |
| | `stack_post_sec` | FloatSpin | `0.0` s | Post-onset duration (`0.0` = REDPy standard `1.5 * winlen / samprate`). |
| | `stack_align_mode` | SingleChoice | `none` | Fine sub-sample lag refinement: `none` (use REDPy stored `windowStart`), `network_sync`, or `per_channel`. |
| | `stack_max_shift_sec` | FloatSpin | `0.20` s | Maximum $\pm$lag refinement search window (s). |
| | `stack_min_cc` | FloatSpin | `0.0` | Optional correlation cutoff (`0.0` = keep all valid non-zero traces). |
| | `stack_two_pass` | CheckBox | `False` | Run a second alignment pass against the interim family stack. |
| **Family Stacks** *(Stacked Output)* | `stack_operator` | SingleChoice | `mean` | Stacking operator: `mean` (+ std), `median` (+ `1.4826 * MAD`), or `pws` (Schimmel & Paulssen 1997 Phase-Weighted Stack). |
| | `stack_pws_power` | FloatSpin | `2.0` | Phase coherence exponent $\nu$ when `stack_operator = pws`. |
| | `stack_normalization` | SingleChoice | `window_amp` | Pre-stack per-event normalization: `window_amp` (equal-weight per event using REDPy `windowAmp`), `none` (true amplitude mean), `rms`, or `peak`. |
| | `stack_normalize_output` | CheckBox | `False` | Optional post-stack rescaling so the exported stack peaks at `1.0`. |
| | `stack_write_mseed` | CheckBox | `True` | Export 1-trace-per-channel stacked waveform as lossless `FLOAT64` MiniSEED (`famNNNNN_stack.mseed`). |
| | `stack_write_npz` | CheckBox | `True` | Export NumPy archive (`famNNNNN_stack.npz`) with `stack`, `spread`, `t_rel_s`, `n_valid`, `mean_cc_to_stack`, and `snr_gain`. |
| | `stack_write_csv` | CheckBox | `False` | Export tabular CSV (`famNNNNN_stack.csv`) with `t_rel_s` and per-channel stack & spread columns. |
| | `stack_plot_figure` | CheckBox | `True` | Render headless `FigureCanvasAgg` diagnostic figure showing aligned members, $\pm 1\sigma$/MAD envelope, core trace, stack, `mean_cc`, and `SNR gain`. |
| | `stack_plot_format` | SingleChoice | `png` | Stack figure format: `png` or `pdf`. |
| | `stack_output_dir` | DirBrowse | `''` | Custom output directory (blank = `<run_dir>/stacks/`). |
| **Family Stacks** *(Aligned Event Stream)* | `export_aligned_stream` | CheckBox | `False` | Independently export an `obspy.Stream` containing all $M \times N_{\text{ch}}$ aligned individual event waveforms + companion `famNNNNN_aligned_events_meta.csv`. |
| | `aligned_stream_format` | SingleChoice | `mseed` | `mseed` (`FLOAT64` MiniSEED + `_meta.csv`), `pickle` (ObsPy `PICKLE` preserving `tr.stats.redpy`), or `both`. |
| | `aligned_stream_time_mode` | SingleChoice | `true_utc` | `true_utc` (real aligned earthquake UTC starttimes on identical sample grids) or `common_reference` (`2000-01-01T00:00:00 - pre_sec`). |
| | `aligned_stream_apply_norm` | CheckBox | `False` | Leave unchecked to preserve true relative event amplitudes inside the aligned stream; check to export pre-normalized traces. |
| | `aligned_stream_per_station` | CheckBox | `False` | When checked, splits the aligned stream into one file per channel (`famNNNNN_<net>.<sta>.<loc>.<cha>_aligned.<ext>`). |

---

## 2.4 `RedpyCatalogManageNode` (`CollectionNode`)

*Node name: **`REDPy Catalog Manager`** (`category = 'Repeating Earthquakes'`). Standalone curation, pruning, schema-extension, and catalog-comparison node.*

| Tab / Group | Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- | :--- |
| **Data Source** | `redpy_dir` | DirBrowse | `''` | Target looper folder, `redpy/` subfolder, or directory containing `redpy_settings.cfg`. |
| | `verbose` | CheckBox | `False` | Enable REDPy console logging. |
| **Pruning & Maintenance** *(Explicit Removal)* | `remove_families` | TextEdit | `''` | Family IDs or ranges to remove (e.g. `0, 3, 5-7`). Blank skips explicit removal. |
| | `skip_dtable` | CheckBox | `False` | When unchecked, removed family cores are recorded in `dtable` so future repeats are automatically ignored. |
| **Pruning & Maintenance** *(Small / Old Pruning)* | `remove_small_families` | CheckBox | `False` | Evaluate and optionally remove families with `< minmembers` and age `> maxage` days. |
| | `minmembers` | IntegerSpin | `5` | Minimum member count required to keep a family (2–10000). |
| | `maxage` | FloatSpin | `0.0` d | Minimum age in days before a small family becomes eligible (`0.0` matches all small families ending before `seedtime`). |
| | `seedtime` | TextEdit | `''` | Reference ISO timestamp (blank = last trigger time in catalog). |
| | `listonly` | CheckBox | **`True`** | **Safe dry-run default**: logs candidate families without mutating the HDF5 file. Uncheck only after reviewing the log output to commit deletion. |
| **Pruning & Maintenance** *(Table Maintenance)* | `clear_junk` | CheckBox | `False` | Empty all rows from the Junk table (`jtable`). |
| | `extend_table_target_cfg` | FileBrowse | `''` | Optional target `.cfg` file (with appended stations) passed to `detector.expand()` to grow an existing HDF5 database cleanly. |
| **Catalog & Locate** *(Compare)* | `compare_source` | SingleChoice | `none` | External catalog comparison mode: `none`, `csv_file`, or `psysmon_event_catalog`. Writes `<looper_dir>/redpy/matches.csv`. |
| | `compare_csv_file` | FileBrowse | `''` | Path to external CSV catalog when `compare_source = csv_file`. |
| | `compare_event_catalog` | TextEdit | `''` | Name of pSysmon SQL `EventCatalog` when `compare_source = psysmon_event_catalog`. |
| | `compare_delimiter` | TextEdit | `,` | CSV column delimiter. |
| | `compare_time_col` | TextEdit | `Time` | Timestamp column header in CSV catalog. |
| | `compare_arrival` | CheckBox | `False` | Estimate P-wave arrival time to network center for CSV catalogs with hypocenters. |
| | `compare_include_missing` | CheckBox | `False` | Include REDPy detections without an external catalog match in `matches.csv`. |
| | `compare_junk` | CheckBox | `False` | Also check junk triggers against the comparison catalog. |
| | `compare_maxdtoffset` | FloatSpin | `-1.0` s | Maximum time match offset in seconds (`-1.0` = REDPy default `0.75 * winlen / samprate`). |
| **Catalog & Locate** *(Distant & Locations)* | `find_distant_families` | CheckBox | `False` | Identify regional/teleseismic families from `checkcomcat=True` HTML pages. |
| | `distant_percent` | FloatSpin | `90.0` % | Minimum percentage of matched distant events to flag a family. |
| | `distant_findphrase` | TextEdit | `''` | Optional location substring filter (e.g. `km E of`). |
| | `write_family_locations` | CheckBox | `False` | Parse matched event coordinates from family HTML pages into `family_locations.csv`. |
| | `locations_regional` | CheckBox | `False` | Include regional matches in `family_locations.csv`. |
| | `locations_distant` | CheckBox | `False` | Include all distant matches in `family_locations.csv`. |
| **Post-Action** | `regenerate_outputs` | CheckBox | `True` | Automatically run `detector.output('force')` if any curation action modified the HDF5 tables. |
| | `export_result_bag` | CheckBox | `True` | Refresh `ResultBag` `TableResult` CSVs (`redpy_repeaters`, `redpy_families`). |
| | `export_psysmon_event_catalog` | CheckBox | `False` | Refresh the dedicated pSysmon SQL `EventCatalog` after curation. |
| | `psysmon_output_catalog_name` | TextEdit | `''` | Output SQL `EventCatalog` name (blank = `redpy_<groupname>`). |
| | `psysmon_export_mode` | SingleChoice | `replace_catalog` | `replace_catalog` (recommended after family removal/pruning) or `append_new`. |

---

## 2.5 `RedpyFamilyStackNode` (`LooperCollectionChildNode` — Option 2)

*Node name: **`REDPy Family Stacker`** (`category = 'Repeating Earthquakes'`). Runs as a child node under pSysmon's **`EventLooper`** (optionally downstream of `ProcessingStackLooperChild`) to stack raw broadband, custom-filtered, or full 3-component (`E`, `N`, `Z`) waveforms directly from pSysmon `WaveClients` and/or export aligned individual-event `obspy.Stream` gathers.*

| Tab / Group | Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- | :--- |
| **Selection & Window** *(Selection)* | `family_filter` | TextEdit | `all` | Filter REDPy `fam_NNNNN` events by family index, range, or `all` (e.g. `0, 2, 5-8`). Non-REDPy catalogs without `fam_*` tags are grouped cleanly under `all_events`. |
| | `station_filter` | TextEdit | `''` | Optional comma/space-separated station codes or globs (`''` = all stations loaded by `EventLooper`). |
| | `channel_filter` | TextEdit | `''` | Optional comma/space-separated channel codes or globs (e.g. `HHZ,HHN,HHE` or `*Z`; blank = all channels). |
| **Selection & Window** *(Snippet & Guards)* | `pre_event_sec` | FloatSpin | `5.0` s | Seconds kept before `event.start_time` ($t = 0$). |
| | `post_event_sec` | FloatSpin | `15.0` s | Seconds kept after `event.start_time` ($t = 0$). |
| | `edge_buffer_sec` | FloatSpin | `5.0` s | Extra margin requested from `EventLooper` to protect upstream `ProcessingStackLooperChild` filtering (tapers/PAZ/bandpass). |
| | `max_events_per_family` | IntegerSpin | `0` | Optional RAM cap on buffered events per family (`0` = unlimited; emits a warning if total buffered memory exceeds 500 MB). |
| **Alignment** | `align_mode` | SingleChoice | `per_station_3c` | • `per_station_3c`: Groups sensors by `(net, sta, loc)`, computes sub-sample lag on `align_component` (`Z`), and shifts `E`, `N`, `Z` synchronously so S–P timing & polarization stay intact.<br>• `network_sync`: Single robust event lag (in seconds) applied across all stations (heterogeneous sample-rate safe).<br>• `per_channel`: Independent sub-sample lag per channel.<br>• `none`: Trust SQL catalog `event.start_time` without shifting (still records zero-lag CC). |
| | `align_component` | TextEdit | `Z` | Case-insensitive channel suffix used as the lag-estimation reference in `per_station_3c` / `network_sync` (falls back to highest-SNR component if absent). |
| | `align_win_pre_sec` | FloatSpin | `1.0` s | Seconds before $t = 0$ used during cross-correlation lag estimation. |
| | `align_win_post_sec` | FloatSpin | `5.0` s | Seconds after $t = 0$ used during cross-correlation lag estimation. |
| | `max_shift_sec` | FloatSpin | `0.50` s | Maximum $\pm$lag search range in seconds. |
| | `align_fmin` | FloatSpin | `0.0` Hz | Optional temporary lower corner frequency (4-pole zero-phase SOS bandpass) applied **strictly to a copy during lag estimation** (`0.0` = disabled). Keeps exported raw/broadband 3C waveforms 100% unfiltered. |
| | `align_fmax` | FloatSpin | `0.0` Hz | Optional temporary upper corner frequency for lag estimation (`0.0` = disabled; auto-clamped below Nyquist). |
| | `min_cc_for_stack` | FloatSpin | `0.0` | Optional correlation cutoff excluding low-similarity outlier traces from the stack (`0.0` = include all valid traces). |
| | `use_core_as_reference` | CheckBox | `True` | Automatically uses the event tagged `core` as the alignment reference (falls back to highest-SNR valid event if absent). |
| | `two_pass_alignment` | CheckBox | `False` | Re-aligns all members in a second pass against the higher-SNR interim stack. |
| **Stacking** *(Method)* | `stack_operator` | SingleChoice | `mean` | `mean` (+ std), `median` (+ `1.4826 * MAD`), or `pws` (Phase-Weighted Stack). |
| | `pws_power` | FloatSpin | `2.0` | Phase coherence exponent $\nu$ when `stack_operator = pws`. |
| | `normalize_mode` | SingleChoice | `window_amp` | Pre-stack per-event normalization: `window_amp` (peak inside alignment window), `none` (true amplitude), `rms`, or `peak`. |
| | `normalize_stack_output` | CheckBox | `False` | Optional post-stack rescaling so the exported stack peaks at `1.0`. |
| **Stacking** *(Exports & Plots)* | `write_stack_mseed` | CheckBox | `True` | Export stacked waveform as lossless `FLOAT64` MiniSEED (`famNNNNN_stack.mseed`). |
| | `write_stack_npz` | CheckBox | `True` | Export NumPy archive (`famNNNNN_stack.npz`) with `stack`, `spread`, `t_rel_s`, `n_valid`, `mean_cc_to_stack`, and `snr_gain`. |
| | `write_stack_csv` | CheckBox | `False` | Export tabular CSV (`famNNNNN_stack.csv`). |
| | `plot_stacks` | CheckBox | `True` | Render headless `FigureCanvasAgg` diagnostic figure (`famNNNNN_stack.png` / `.pdf`). |
| | `plot_format` | SingleChoice | `png` | Stack figure format: `png` or `pdf`. |
| | `output_dir` | DirBrowse | `''` | Custom output directory (blank = `<event_looper_dir>/redpy_stacks/`). |
| **Aligned Event Stream** | `export_aligned_stream` | CheckBox | `False` | Independently export an `obspy.Stream` containing all $M \times N_{\text{ch}}$ aligned individual event waveforms + companion `_meta.csv`. |
| | `aligned_stream_format` | SingleChoice | `mseed` | `mseed` (`FLOAT64` MiniSEED + `_meta.csv`), `pickle` (ObsPy `PICKLE` preserving `tr.stats.redpy`), or `both`. |
| | `aligned_stream_time_mode` | SingleChoice | `true_utc` | `true_utc` (real aligned earthquake UTC starttimes on identical sample grids) or `common_reference` (`2000-01-01T00:00:00 - pre_sec`). |
| | `aligned_stream_apply_norm` | CheckBox | `False` | Unchecked (default) preserves true relative event amplitudes inside the aligned stream. |
| | `aligned_stream_per_station` | CheckBox | `False` | Split aligned stream into one file per channel (`famNNNNN_<net>.<sta>.<loc>.<cha>_aligned.<ext>`). |
| | `export_result_bag` | CheckBox | `True` | Publish `redpy_family_stacks` summary `TableResult` CSV into the `EventLooper` output directory. |

---

# 3. End-to-End Best-Practice Workflows

## Workflow 1: Visual Trigger Tuning in `TraceDisplay` &rarr; Continuous `TimeWindowLooper` (`backfill`)

1. **Inspect & Tune in `TraceDisplay`**:

   - Open a representative 1–24 hour window containing known local events, spikes, and noise in `TraceDisplay`.
   - Activate **`View` &rarr; `REDPy STA/LTA`** from the ribbon bar or press **`Ctrl+R`** (and press **`Alt+R`** to open/hide the REDPy STA/LTA preferences dock).
   - If you plan to filter inside `ProcessingStackLooperChild`, configure that exact filter in `TraceDisplay`'s Processing Stack and leave `apply_redpy_bandpass = False`. Otherwise, check `apply_redpy_bandpass = True` and tune `fmin`, `fmax`, and `samprate` (`0.0` = keep native rate without resampling).
   - Adjust `swin`, `lwin`, `trigon`, `trigoff`, `nstac`, **`winlen_sec`** (default `10.0 s`, dynamically converted from the data sampling rate), optional duration bounds (`min_trigger_length`, `max_trigger_length`, and collapsible **`Envelope Duration`** `env_min_duration` / `env_max_duration`), and QC thresholds (`kurtmax`, `kurtfmax`, `oratiomax`, `telefi`, `teleok`). Enable **`show FI / kurtosis / D labels`** to inspect measured envelope durations (`D=...s`) and click **Recompute & Redraw** until real local events turn **green** (`accept`), too-short/too-long signals turn **cyan** (`short_env`) / **dark-orange** (`long_env`) (or hatched channel spans), spikes turn **red** (`junk`), and teleseisms turn **purple** (`tele`).
   - Click **Save Trigger Preset (.json)** and save e.g. `redpy_trigger_preset.json` inside your project folder (saves trigger, `winlen_sec`, FI, QC, and duration-filter keys — plus `samprate`/`fmin`/`fmax` only when `apply_redpy_bandpass` is checked).

2. **Build the Continuous Detection Collection**:

   - Add a **`TimeWindowLooper`** (`window_length = 86400` s for daily windows, `window_overlap = 0`, `chunked = False`).
   - *(Optional)* Add **`ProcessingStackLooperChild`** as child #1 (e.g. `detrend(constant)` &rarr; `array stacking(output_mode='replace')` &rarr; `bandpass filter` &rarr; optional `integer decimation`).
   - Add **`REDPy Detector`** as child #2:

     - Point `trigger_preset_file` to your saved `.json` preset.
     - Leave `samprate = 0.0` to automatically match the native sampling rate of the incoming data stream (or enter an explicit target such as `100.0 Hz` to downsample high-rate `400–500 Hz` data for smaller HDF5 files).
     - If `ProcessingStackLooperChild` already detrended and bandpassed the stream, check **`skip_redpy_filter = True`** (avoiding double-filtering while keeping fast integer decimation and automatic FI passband expansion enabled).
     - For multi-week/multi-month runs, set `checkpoint_outputs_every_n_windows = 7` so `overview.html` refreshes weekly during execution.
     - Check **`export_psysmon_event_catalog = True`** to create `redpy_<groupname>` in pSysmon's SQL database.

3. **Execute & Review**:

   - Execute the collection. Monitor concise per-window progress in the pSysmon log (`[REDPy] ... | +42 triggers (+6 junk, -14 dur [short_stalta=5, long_env=9]) | totals: orphans=12, repeaters=24, families=4`).
   - Open `<looper_dir>/redpy/runs/<groupname>/overview.html` in a web browser.

---

## Workflow 2: Event-Driven `EventLooper` (`catfill`) & Hybrid `bothfill`

- **Event-Driven Clustering (`EventLooper` &rarr; `catfill`)**:

  - Place **`REDPy Detector`** inside an **`EventLooper`** configured with any existing pSysmon `EventCatalog` (e.g. manual picks or STA/LTA detections).
  - Leave `force_trigger = False` to refine each catalog event with REDPy's STA/LTA + junk QC, or check `force_trigger = True` to cluster every catalog event at its exact `start_time`.
  - `RedpyDetectorNode` automatically widens `pre_stream_length` (`4*atrig + 5 s`) and `post_stream_length` (`5*atrig + maxdt + 5 s`) and defaults `expire_orphans` to `False`.

- **Hybrid Continuous + Catalog (`TimeWindowLooper` &rarr; `bothfill`)**:

  - Under `TimeWindowLooper`, set `catalog_source = psysmon_event_catalog` (and enter `event_catalog_name`) or `catalog_source = csv_file`.
  - REDPy will force-trigger catalog events inside each window *and* continuously detect new repeating events via STA/LTA.

---

## Workflow 3: Interactive Family Browsing in `TraceDisplay` & Downstream `EventLooper`

When `export_psysmon_event_catalog = True` is enabled on `RedpyDetectorNode`, `RedpyOutputNode`, or `RedpyCatalogManageNode`:

1. Open **`TraceDisplay`** and enable pSysmon's built-in **`show events`** plugin.
2. Select the dedicated catalog **`redpy_<groupname>`** — every detected repeater and family core appears directly over your waveforms with its family ID, member count, role, and FI in the event description, while keeping your original manual/STA-LTA catalogs completely untouched. Exported events are grouped by family (`fam 0`, `fam 1`, ...) in contiguous `db_id` blocks and sorted **strictly chronologically within each family** (followed optionally by orphans in chronological order); use `replace_catalog` on refresh so `db_id`s stay synchronized after family merges or pruning.
3. For targeted downstream processing (e.g., picking, relocation, or waveform stacking on a single repeating family), configure an **`EventLooper`** using catalog `redpy_<groupname>` and filter by **`event_tag = fam_00001`** (exact 5-digit family match) or **`event_tag = core`** (only family core templates).

---

## Workflow 4: Post-Processing Reports, Curation, Resuming & Scaling

- **Detailed Reports, PDFs & Junk Tuning**: Add **`REDPy Outputs & Reports`**, point `redpy_dir` to your looper output directory, and enable `create_reports` (e.g. `report_families = 0,1,3-5`, `matrixtofile = True`), `create_pdf_overview`, `create_pdf_family`, or `plot_junk = True` to visually inspect rejected spikes/teleseisms in `junk/`.
- **Safe Curation & Pruning**: Add **`REDPy Catalog Manager`**, enable `remove_small_families` with **`listonly = True`** (default) first, inspect the logged candidate families, then uncheck `listonly` and re-run with `regenerate_outputs = True` and `export_psysmon_event_catalog = True` (`replace_catalog`) to keep HTML pages and SQL `EventCatalog` synchronized.
- **Native Interactive GUI Removal**: You can also run upstream REDPy's Tk GUI directly against any pSysmon-generated run:

  ```bash
  /home/db/Software/psysmon/.venv/bin/redpy-remove-family-gui -c <looper_dir>/redpy/redpy_settings.cfg
  ```

- **Resuming Multi-Month Runs**: Set `run_mode = resume_existing`, point `existing_redpy_dir` to the previous looper folder, and set `TimeWindowLooper`'s start time chronologically *after* the previous run's end time.
- **Large-Catalog Scaling (>1,000 Members per Family)**: Set `corr_nrecent = 500`, `corr_nyoungest = 500`, `corr_nlargest = 1000`, and `merge_ratio = 0.6` to prevent $O(N^2)$ correlation slowdowns on massive swarms.

---

## Workflow 5: Computing Mean Family Waveforms & Exporting Aligned Event `obspy.Stream` Gathers

`psysmon_redpy` v0.2.0 provides two complementary ways to compute high-SNR stacked family waveforms and/or export aligned individual-event `obspy.Stream` gathers.

### Choosing Option 1 vs. Option 2

| Use Case | Recommended Option |
| :--- | :--- |
| Instant mean/median/PWS stack of the exact channels & passband already inside `<groupname>.h5` (including `nsta == 1` runs) | **Option 1**: [`RedpyOutputNode`](file:///home/db/Software/psysmon/psysmon_redpy/redpy_output.py) &rarr; **Tab 6 (`Family Stacks`)** |
| Raw / broadband, custom-filtered, PAZ-deconvolved, or **3-component (`E`, `N`, `Z`)** stacks & aligned event gathers with arbitrary window length | **Option 2**: `EventLooper` (on `redpy_<groupname>`) &rarr; optional `ProcessingStackLooperChild` &rarr; [`RedpyFamilyStackNode`](file:///home/db/Software/psysmon/psysmon_redpy/redpy_family_stack.py) |

### Option 1 — Fast HDF5 Family Stacking (`RedpyOutputNode` Tab 6)

1. Add **`REDPy Outputs & Reports`** to a collection and select your looper folder in **Data Source &rarr; `redpy_dir`**.
2. *(Optional for speed)* In **Standard Outputs**, uncheck `run_force_plot` if you only want to compute stacks without regenerating Bokeh timelines.
3. Open **Tab 6 (`Family Stacks`)**:

   - Check **`export_family_stacks = True`**, set `stack_families` (e.g. `0, 2, 5-8` or `all`), and optionally restrict `stack_stations` (e.g. `AP231, AP232`).
   - Leave `stack_align_mode = none` to use REDPy's stored alignment, or choose `network_sync` / `per_channel` for sub-sample Fourier lag refinement.
   - Choose `stack_operator` (`mean`, `median`, or `pws`) and `stack_normalization` (`window_amp` for equal-weight events, `none` for true amplitude). Optionally check `stack_normalize_output` if you want a unit-peak (`1.0`) template.
   - To export all individual aligned event waveforms as an `obspy.Stream`, check **`export_aligned_stream = True`** (default `aligned_stream_format = mseed` writes lossless `FLOAT64` MiniSEED + `_meta.csv`; choose `pickle` or `both` to keep `tr.stats.redpy` attached directly on every trace).

4. Outputs are written to `<looper_dir>/redpy/runs/<groupname>/stacks/` alongside a `redpy_family_stacks` summary CSV in `ResultBag`.

### Option 2 — Full-Bandwidth & 3-Component Stacking (`RedpyFamilyStackNode` under `EventLooper`)

1. Ensure your REDPy run has been exported to a pSysmon SQL `EventCatalog` (`redpy_<groupname>`).
2. Add an **`EventLooper`**, select catalog `redpy_<groupname>`, select **all 3 components (`E`, `N`, `Z`)** of your desired stations, and optionally filter by `event_tag = fam_00001` (or leave `event_tag` blank to stack multiple/all families automatically in one run).
3. *(Optional)* Add **`ProcessingStackLooperChild`** as child #1 (e.g. `detrend` &rarr; `remove response (paz)` &rarr; custom bandpass, or omit filtering completely for raw broadband stacks).
4. Add **`REDPy Family Stacker`** as child #2:

   - Set `pre_event_sec` (e.g. `5.0` s) and `post_event_sec` (e.g. `15.0` s), plus optional `family_filter`, `station_filter`, and `channel_filter`.
   - Keep **`align_mode = per_station_3c`** and `align_component = Z` so fine sub-sample lags are estimated on the vertical channel and applied **synchronously** to `E`, `N`, and `Z` (preserving S–P phase timing and particle motion).
   - **Tip for raw broadband data**: Set **`align_fmin = 1.0`** and **`align_fmax = 10.0`** Hz in the **Alignment** tab. Cross-correlation lags are then estimated cleanly on a temporary filtered copy (immune to <1 Hz microseisms) while your exported 3C stacks and aligned event `obspy.Stream` remain **100% raw / unfiltered**.
   - Check **`export_aligned_stream = True`** if you also want the full aligned individual-event `obspy.Stream` gather (`aligned_stream_apply_norm = False` preserves true relative event amplitudes).

5. Outputs are written to `<event_looper_dir>/redpy_stacks/` with automatic `mean_cc_to_stack` and `snr_gain` QC metrics.

### Reading Exported Products in Python / ObsPy

```python
import numpy as np
import pandas as pd
from obspy import read

# 1. Read the stacked mean/median/PWS waveform (1 trace per channel, lossless FLOAT64)
st_stack = read('stacks/fam00001_stack.mseed')
print(st_stack)

# 2. Load exact stack + spread (±1σ or MAD) + automatic QC metrics from .npz
npz = np.load('stacks/fam00001_stack.npz', allow_pickle=False)
t_rel = npz['t_rel_s']             # relative time axis [s], t=0 at aligned event onset
mean_wf = npz['stack']             # shape (n_channels, npts)
spread_wf = npz['spread']          # ±1σ (mean/pws) or 1.4826*MAD (median)
print('Channels:', npz['channels'])
print('Mean CC to stack:', npz['mean_cc_to_stack'])
print('Stack SNR gain:', npz['snr_gain'])

# 3. Read all aligned individual event waveforms as an ObsPy Stream
st_events = read('stacks/fam00001_aligned_events.mseed')
meta = pd.read_csv('stacks/fam00001_aligned_events_meta.csv')

# Extract aligned 2D event matrix (M x npts) for one station/channel immediately:
sta_traces = st_events.select(station='AP231', channel='*Z')
event_matrix = np.vstack([tr.data for tr in sta_traces])

# If aligned_stream_format was 'pickle' or 'both', per-event metadata lives right on tr.stats:
# st_pkl = read('stacks/fam00001_aligned_events.pkl')
# print(st_pkl[0].stats.redpy)  # {'fam_key': 'fam_00001', 'lag_s': ..., 'cc_to_ref': ..., ...}
```

---

# 4. Troubleshooting & Operational Checklist

| Symptom / Requirement | Cause & Solution |
| :--- | :--- |
| **`RedpyDetectorNode` aborts with chunked-mode error** | `TimeWindowLooper` was configured with `process_chunked` (single channel per call). REDPy requires multi-station streams for coincidence (`nstac`) and multi-channel correlation (`ncor`). Disable chunked mode in `TimeWindowLooper`. |
| **`RedpyFamilyStackNode` aborts with `event=None`** | `RedpyFamilyStackNode` was placed under `TimeWindowLooper`. Move it inside an **`EventLooper`** configured with `redpy_<groupname>` (or any pSysmon SQL `EventCatalog`). |
| **Warning about `window_overlap > 0`** | `RedpyDetectorNode` already requests its own `pre_stream_length` and `post_stream_length` buffers from the looper. Set `window_overlap = 0` in `TimeWindowLooper` to avoid redundant overlapping sub-windows. |
| **Noisy/drifting lags when stacking raw broadband 3C data** | Low-frequency microseismic drift (<1 Hz) can bias raw cross-correlation. Set `align_fmin` / `align_fmax` (e.g. `1.0`–`10.0` Hz) in `RedpyFamilyStackNode`'s **Alignment** tab to filter only during lag estimation while keeping exported waveforms unfiltered. |
| **Inflated trigger counts with `ArrayStackingNode`** | Using `ArrayStackingNode` in `output_mode = 'replicate'` feeds identical copies of each stacked beam into REDPy, inflating `nstac` and `ncor`. Always use **`output_mode = 'replace'`** upstream of `RedpyDetectorNode` and `RedpyTriggerView`. |
| **Warning when resuming earlier than `rtable.attrs.ptime`** | Resuming an existing HDF5 database with timestamps earlier than the last processed time (`ptime`) while `expire_orphans = True` can prematurely expire newly inserted orphans. Process chronologically or set `expire_orphans = false` when backfilling historical gaps. |
| **Refusal to overwrite SQL `EventCatalog`** | In `replace_catalog` mode, `psysmon_redpy` refuses to overwrite catalogs that lack `author_uri == 'redpy'` and `[psysmon_redpy]` to protect manual catalogs. Use a dedicated `redpy_<groupname>` catalog name. |
| **Long steady tremor / rockfalls not caught by `max_trigger_length`** | During constant-amplitude shaking, STA/LTA's LTA adapts within `~lwin` seconds and drops below `trigoff`, keeping STA/LTA trigger length short (~2–4 s). Enable Layer 2 **`env_max_duration`** (under `Envelope Duration Filter`), which measures physical shaking duration against a frozen pre-event noise baseline. |
| **Short glitches not caught by `env_min_duration`** | Moving-RMS smoothing broadens even a 1-sample impulse to width $\approx \text{env\_smooth\_sec}$. Keep `env_smooth_sec` below `0.5 * env_min_duration` (default `0.25 s`) and verify measured `D=...s` values with `show FI / kurtosis / D labels` in `TraceDisplay`. |
| **`checkcomcat = True` errors on offline machines** | ComCat queries and Cartopy basemap tiles require internet access (`checkcomcat` defaults to `False`). Keep `checkcomcat = False` in offline environments. |
