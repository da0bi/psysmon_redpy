# Changelog

All notable changes to **`psysmon_redpy`** (REDPy Repeating Earthquake Detector Package for pSysmon) will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [0.2.0] - 2026-11-26

### Added
- **Shared Family Stacking, Sub-Sample Alignment & ObsPy Stream Engine (`redpy_stack.py`)**:
  - Pure NumPy / SciPy / ObsPy module (zero top-level `redpy` imports, zero `matplotlib.pyplot` calls) powering both HDF5 and `EventLooper` family stacking workflows.
  - Zero-wrap-around sub-sample alignment splitting shifts into an exact integer time-domain slice from the buffered margin plus a `|frac| <= 0.5` zero-padded Fourier linear-phase shift (`< 0.01`-sample accuracy), supporting heterogeneous multi-rate networks (`sr_by_ch` with lags in seconds), `none`, `network_sync`, `per_station_3c` (grouped by `(net, sta, loc)`), `per_channel`, and optional two-pass stack refinement.
  - Stacking operators (`mean` + `std`, `median` + `1.4826 * MAD`, and Schimmel & Paulssen 1997 `pws` Phase-Weighted Stack), decoupled normalization (`normalize_mode` pre-stack weighting, `normalize_stack_output` post-stack unit-peak rescaling, and `aligned_stream_apply_norm` keeping aligned event gathers true-amplitude by default), automatic dead/zero-padded trace exclusion, and automatic QC metrics (`mean_cc_to_stack`, `snr_gain`).
  - Independent lossless exporters for stacked waveforms (`famNNNNN_stack.mseed` [`FLOAT64`], `.npz`, `.csv`), aligned individual-event `obspy.Stream` gathers (`famNNNNN_aligned_events.mseed` [`FLOAT64`] / `.pkl` with `tr.stats.redpy`, `true_utc` or `common_reference` timestamps, optional per-station file splitting, and companion `_meta.csv`), headless `FigureCanvasAgg` diagnostic stack plots, and `ResultBag` `redpy_family_stacks` CSV summaries.
- **Option 1 — HDF5 Family Stacks Tab in `RedpyOutputNode` (`redpy_output.py`)**:
  - Added Tab 6 (`Family Stacks`) computing mean/median/PWS stacks and aligned individual-event `obspy.Stream` gathers directly from REDPy's `<groupname>.h5` (`rtable`) with zero continuous-archive disk reads, supporting both `nsta == 1` and `nsta > 1` runs, family selection (`all` / ranges), and optional station filtering.
- **Option 2 — Full-Bandwidth / 3C `RedpyFamilyStackNode` (`redpy_family_stack.py`)**:
  - New `LooperCollectionChildNode` (`REDPy Family Stacker`) running under pSysmon's `EventLooper` (optionally downstream of `ProcessingStackLooperChild`) to stack raw, custom-filtered, or full 3-component (`E`, `N`, `Z`) waveforms directly from pSysmon `WaveClients`.
  - Automatically groups SQL `EventCatalog` events by `fam_NNNNN` tags (or `all_events` for non-REDPy catalogs), defaults to synchronous `per_station_3c` alignment, and includes optional bandpass-only-for-alignment (`align_fmin`, `align_fmax`) so fine lags can be estimated on a temporary filtered copy while exported broadband 3C waveforms remain untouched.
- **TraceDisplay Keyboard Shortcuts for `RedpyTriggerView` (`plugins_redpy_trigger.py`)**:
  - Bound **`Ctrl+R`** (`accelerator_string = 'CTRL+R'`) to toggle the `REDPy STA/LTA` trigger view and **`Alt+R`** (`pref_accelerator_string = 'ALT+R'`) to toggle the `REDPy STA/LTA` preferences dock (matching native `DetectStaLta` `CTRL+D` / `ALT+D` without conflict).
- **Documentation & Expanded Verification**:
  - Updated `REDPy_psysmon_guide.md` with Tab 6 of `RedpyOutputNode`, Section 2.5 (`RedpyFamilyStackNode`), Workflow 5 (including Python/ObsPy analysis snippets), and `TraceDisplay` shortcuts (`Ctrl+R` / `Alt+R`).
  - Expanded automated integration test suite in `tests/test_integration.py` from 15 to 21 tests covering sub-sample shift accuracy, dead-trace exclusion, HDF5 & 3C `EventLooper` stacking, bandpass-only-for-alignment, aligned `obspy.Stream` `.mseed`/`.pkl` export, single-station stacking, looper guards, and `RedpyTriggerView` shortcut parsing & cross-package conflict checks.

---

## [0.1.0] - 2026-11-25

### Added
- **Initial Release of `psysmon_redpy` External Package for pSysmon**:
  - Non-invasive external pSysmon package at `/home/db/Software/psysmon/psysmon_redpy/`, auto-discovered alongside `psysmon_seismic` via `ext_pkg_dir` while keeping upstream `/home/db/Software/REDPy` (v1.2.0) 100% untouched.
  - Collision-proof `redpy_*` / `plugins_redpy_*` module naming for `cecSubProcess.py` `sys.path` safety and strict lazy-import discipline protecting wxPython's `WXAgg` backend from REDPy's `matplotlib.use('agg')`.
- **Zero-Disk In-Memory Waveform Adapter & Compatibility Layer (`redpy_adapter.py`)**:
  - `PsysmonWaveformAdapter(Waveform)` serves waveform slices directly from pSysmon's in-memory `obspy.Stream` with zero temporary miniSEED disk staging, missing-station empty-trace padding, `''`/`'--'` location normalization, safe `__deepcopy__` for `Detector.expand()`, and `skip_redpy_filter` with fast strided integer decimation when `src_sr / samprate` is an exact integer.
  - Scoped `redpy_runtime_context(fft_workers=...)` context manager providing NumPy 2.4 compatibility (`np.in1d = np.isin`), SciPy `irfft` 1D/2D `workers` routing, and automatic `plt.close('all')` cleanup.
- **Interactive `TraceDisplay` Visual Optimization Plugin (`plugins_redpy_trigger.py`)**:
  - `RedpyTriggerView(ViewPlugin)` and `RedpyTriggerViewNode(ViewNode)` with zero `redpy` imports and exact mathematical parity to REDPy v1.2.0 (STA/LTA, `coincidence_trigger`, gap check, waveform/spectral kurtosis, MAD outlier ratio, and `np.abs(np.real(rfft))` Frequency Index).
  - Live per-channel characteristic function plotting (min-max decimated for >100k samples), `trigon`/`trigoff` lines, color-coded network coincidence & Junk/Teleseism QC markers, optional `winlen` correlation-window shading, camelCase `plotStation` support, Matplotlib 3.10-safe annotation clearing, and JSON preset export (`Save Trigger Preset (.json)`).
- **Repeating Earthquake Detection Looper Child Node (`redpy_detector.py`)**:
  - `RedpyDetectorNode(LooperCollectionChildNode)` with 5 preference tabs (`Run`, `Trigger & Filter`, `Quality Control`, `Correlation`, `Outputs`).
  - Dual-looper support for `TimeWindowLooper` (`backfill` and `bothfill` via SQL `EventCatalog` or CSV) and `EventLooper` (`catfill` with optional `force_trigger`), with parent-aware `pre_stream_length`/`post_stream_length` buffers, chunked-mode guard, and `window_overlap` / out-of-order `resume_existing` warnings.
  - Optional `base_config_file` REDPy `settings.cfg` template support with strict 5-level merge precedence, concise per-window progress logging, optional `checkpoint_outputs_every_n_windows` mid-run refreshes, `ResultBag` `TableResult` CSV publishing, and opt-in bulk SQL `EventCatalog` export.
- **Post-Processing Outputs & Reports Node (`redpy_output.py`)**:
  - `RedpyOutputNode(CollectionNode)` with 5 tabs (`Data Source`, `Standard Outputs`, `Detailed Reports`, `PDF & Junk`, `Meta & Exports`) for force re-plotting, timeline overrides, OPTICS-ordered family reports with `.npy` correlation matrices, vector PDF overview/family plots, junk waveform inspection, `meta.html`, `ResultBag` CSVs, and SQL `EventCatalog` export.
- **Catalog Curation & Comparison Node (`redpy_manage.py`)**:
  - `RedpyCatalogManageNode(CollectionNode)` with 4 tabs (`Data Source`, `Pruning & Maintenance`, `Catalog & Locate`, `Post-Action`) supporting explicit family removal (with `dtable` option), small/old family pruning (`listonly=True` safe dry-run default), junk clearing, HDF5 `Detector.expand()` table extension, external CSV / pSysmon SQL `EventCatalog` comparison (`matches.csv`), distant family detection, and median family location export.
- **Shared Utilities & Dedicated SQL `EventCatalog` Isolation (`redpy_utils.py`)**:
  - Deterministic SCNL & `(lat, lon)` extraction with virtual array centroid calculation for upstream `ArrayStackingNode` beams.
  - Opt-in bulk SQL `EventCatalog` export (`bulk_insert=True`) into dedicated `redpy_<groupname>` catalogs inside pSysmon's existing `event_catalog`/`event` tables with `author_uri='redpy'` overwrite guard, `duration >= 1.01 s`, rich `description`, and zero-padded `fam_00001` tags.
- **Documentation & Automated Verification**:
  - Comprehensive user and architecture guide in `REDPy_psysmon_guide.md` (`docEntryPoint`), project handoff checkpoint in `HANDOFF.md`, and 15-test automated verification suite in `tests/test_integration.py`.
