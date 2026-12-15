# Changelog

All notable changes to **`psysmon_redpy`** (REDPy Repeating Earthquake Detector Package for pSysmon) will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [0.2.1] - 2026-12-03

### Added
- **Shared Two-Layer Event Duration Filtering Engine (`redpy_duration.py`)**:
  - Pure NumPy / ObsPy module (zero top-level `redpy`, `wx`, or `matplotlib.pyplot` imports) shared identically between `RedpyTriggerView` (`TraceDisplay`) and `PsysmonWaveformAdapter` / `RedpyDetectorNode`.
  - **Layer 1 — Single-Station STA/LTA Trigger Length (Pre-Coincidence)**:
    - `min_trigger_length` (`0.0` s = off): drops brief marginal STA/LTA intervals `(t_off - t_on) < min_trigger_length` before network coincidence sum, with right-censoring protection so valid unclosed triggers at the trace end are never falsely rejected.
    - `max_trigger_length` (`0.0` s = off) & `delete_long_trigger` (`True`): masks entire sustained long single-station intervals exceeding `max_trigger_length` directly on the CF before coincidence summation (eliminating ObsPy `trigger_onset(..., max_len_delete=True)`'s `of=1e99` drop of valid unclosed right-edge triggers), or uses ObsPy truncate/force-release mode when `delete_long_trigger=False`.
    - Exact ObsPy `int(swin * fs)` / `int(lwin * fs)` sample-count parity, `np.nan_to_num` safety, and defensive `trigon < trigoff` / inverted-bounds validation (`validate_duration_bounds`).
  - **Layer 2 — Physical Envelope-Duration Filter (Post-Coincidence, Frozen Pre-Event Baseline)**:
    - `env_min_duration` (`0.0` s = off), `env_max_duration` (`0.0` s = off), `env_snr_factor` (`2.5`), `env_smooth_sec` (`0.25` s), `env_gap_tolerance_sec` (`2.0` s), and `env_noise_pre_sec` (`10.0` s).
    - Computes an isolated pre-event moving-RMS noise baseline ending `max(1.0, 0.5 * env_smooth_sec)` before trigger onset (zero backward onset bleed even for wide smoothing), excludes zero-filled gaps, removes pre-event median DC offset & normalizes by robust pre-event scale before squaring (`float64` prefix-sum clamped `>= 0.0`, safe against raw DC offsets and `1e9` glitches), bridges internal P–S / coda dips `<= env_gap_tolerance_sec` while tracking exact `last_above_idx` (never inflating reported duration by `+env_gap_tolerance_sec`), evaluates median duration across valid triggering channels via normalized `(net, sta, loc, cha)` matching, and protects right-censored edge events from false `short_env` rejection.
- **Non-Invasive `PsysmonWaveformAdapter` Duration Integration (`redpy_adapter.py`)**:
  - Delegates bit-for-bit to upstream `Waveform.get_triggers()` when all 4 duration bounds are `0.0` or `force=True` (`catfill` / `bothfill` forced triggers).
  - Factored shared `_build_window_stream()` for symmetric boundary look-back/look-ahead tail extraction with identical bandpass/decimation and `station_offsets` when a trigger lies near an `nsec` sub-window edge.
  - Added `reset_window_stats()` and accumulating `window_duration_stats` counters across multi-`nsec` sub-windows (`stalta_rejected_short`, `stalta_rejected_long`, `env_rejected_short`, `env_rejected_long`), preserved cleanly in `__deepcopy__()`.
- **`RedpyDetectorNode` UI, Dynamic Buffers & Config Hygiene (`redpy_detector.py`, `redpy_utils.py`)**:
  - Exposed the 3 Layer 1 controls in Tab 2 (`STA/LTA Coincidence Trigger`) and 6 Layer 2 controls in Tab 3 (`Envelope Duration Filter`), dynamically expanding `pre_stream_length` / `post_stream_length` (capped at `600 s`, honoring `trigger_preset_file`) when envelope filtering is active.
  - Extended `TRIGGER_PRESET_KEYS` with all 9 duration keys and added `resolve_duration_filter_params()`, while strictly filtering `write_redpy_config()` Level 4 (`if key in settings:`) so adapter-only duration keys are **never** written into `redpy_settings.cfg` (100% upstream REDPy v1.2.0 compatibility).
  - Logs compact accumulated duration-rejection counts in per-window `[REDPy]` summaries when non-zero.
- **Interactive `TraceDisplay` Duration Visualization & Single-Pass Speedup (`plugins_redpy_trigger.py`)**:
  - Added the 3 Layer 1 controls in Group 1 (`REDPy Trigger`) and a dedicated collapsible FoldPanel group **`Envelope Duration`** (6 controls) between `Quality Control` and `Display & Actions`.
  - Refactored `compute_network_triggers_and_qc()` to compute per-channel STA/LTA CFs once and reuse them in `coincidence_trigger(None, ...)` (~2× faster), running Layer 2 independently of `show_qc_classification`.
  - Added viewport-culled (`MAX_SPANS_PER_CATEGORY = 2000`) hatched single-channel spans (`\\\` slate-blue for short, `///` red-orange for long), cyan (`short_env`) / dark-orange (`long_env`) dash-dot network markers, and `D=<sec>s` duration readouts when `show FI / kurtosis / D labels` is enabled.
- **Correlation Window in Seconds (`winlen_sec`) & Dynamic Auto Sampling Rate (`samprate = 0.0`)**:
  - Switched user-facing correlation window length from samples (`winlen`) to seconds (**`winlen_sec`, default `10.0 s`**) in both `RedpyTriggerView` (`TraceDisplay`) and `RedpyDetectorNode` (Tab 4 `Correlation`).
  - Added shared `winlen_sec_to_samples()` (even PocketFFT fast length via `scipy.fft.next_fast_len(..., real=True)` `>= 64`, `0.0%` duration distortion across standard seismic rates `50–500 Hz` while preventing large-prime Bluestein slowdowns) and `detect_stream_samprate()` (SCNL-scoped rate detection, sub-`1e-5` MiniSEED jitter snapping, `min(rates)` warning on heterogeneous streams) in `redpy_utils.py`.
  - Defaulted `samprate` to **`0.0` (auto = native data sampling rate)** in both `RedpyDetectorNode` Tab 2 and `RedpyTriggerView` `Filter Preview` (while preserving explicit `> 0` Hz downsampling); `RedpyTriggerView` omits inactive `Filter Preview` (`samprate`/`fmin`/`fmax`) keys when exporting JSON presets with `apply_redpy_bandpass=False` and logs a concise `INFO` summary of resolved `fs` and `winlen` on redraw.
  - Hardened config and runtime execution: strict `fmax < Nyquist` clamping, `skip_redpy_filter=True` automatic `fmin`/`fmax` expansion to encompass FI bands (`< Nyquist`), FI FFT-bin resolution warning, `PsysmonWaveformAdapter` MiniSEED jitter snap & late lower-rate station recovery guard, `O(1)` cached `_cached_timing_params` in `RedpyDetectorNode` (zero per-window/event preset disk I/O), zero-copy per-trace QC slicing & `O(W)` `_gap_check_triggers()` in `plugins_redpy_trigger.py`.
- **`TraceDisplay` Trigger Preset Import (`plugins_redpy_trigger.py`, `redpy_utils.py`)**:
  - Added **`Load Trigger Preset (.json)`** button (`apply_preset_dict()` / `load_preset_file()` / `on_load_preset()`) in `RedpyTriggerView` (`Display & Actions`) to import REDPy `.json` presets directly into all live GUI controls while keeping core pSysmon's clean fresh-defaults startup.
  - Updates only `TRIGGER_PRESET_KEYS` present in the file (preserving omitted keys and display-only toggles), validates & clamps types/limits safely, rejects unrelated JSON files cleanly, auto-syncs `apply_redpy_bandpass` (`True` if `fmin`/`fmax`/`samprate` are present, `False` otherwise), remembers last preset directory/filename during the session, flushes pending `FloatSpin` edits before recompute/save, rounds float stepping noise (`round(val, 6)`) on preset export, and immediately redraws when active.
- **Chronological Intra-Family & Orphan SQL `EventCatalog` Ordering (`redpy_utils.py`)**:
  - Sorted `export_to_psysmon_event_catalog()` events strictly chronologically within each family block (`fam 0 .. fam N-1`, tie-broken deterministically by `rtable_id`) and within the optional trailing orphan block (tie-broken by `otable_id`), matching `publish_redpy_results()` and ensuring contiguous, chronological `db_id` blocks in `TraceDisplay`'s `show events` list.
- **Documentation & Expanded Verification**:
  - Updated `REDPy_psysmon_guide.md` and `HANDOFF.md` with all 9 duration parameters, `winlen_sec` (`10.0 s`), `samprate = 0.0` (native auto-detection), `Load Trigger Preset (.json)`, `TraceDisplay` visual legend, Option B SQL catalog ordering, and Layer 1 vs. Layer 2 tuning guidance.
  - Expanded automated integration test suite in `tests/test_integration.py` to 26 tests (`test_22_stalta_min_max_trigger_length`, `test_23_envelope_duration_filter_and_preset_roundtrip`, `test_24_winlen_sec_fast_fft_and_auto_samprate`, `test_25_tracedisplay_preset_import`, `test_26_sql_event_catalog_intra_family_chronological_order`).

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
