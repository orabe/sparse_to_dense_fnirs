k0_example.py — documentation

Overview
--------
This document explains `k0_example.py` (located at the project root). The script performs a channel-level preprocessing and image-reconstruction pipeline for continuous-wave fNIRS data, then computes parcel-level time series (parcel × chromophore × time).

It covers:
- The theoretical background (fNIRS forward/inverse, optical density, chromophore conversion, sensitivity maps)
- A detailed step-by-step walkthrough mapped to the code
- Inputs, outputs, and file/format expectations
- Parameters and where to tune them
- Edge cases, common failures and troubleshooting
- How to run and verify results

Theory (high-level)
-------------------
1. Basic fNIRS signals
- fNIRS measures light attenuation at multiple wavelengths. Raw measurements are usually recorded as amplitude (light intensity) and are converted to optical density (OD) which is logarithm of the ratio between baseline and measured intensity.

2. Optical density to concentration
- Using the modified Beer–Lambert law and a known differential pathlength factor (DPF) per wavelength, OD changes can be converted to concentration changes of oxy-hemoglobin (HbO) and deoxy-hemoglobin (HbR). This requires knowledge of source-detector geometry and extinction spectra. The script uses Cedalion utility functions to do these transformations.

3. Forward model (sensitivity / Adot)
- The forward model (Monte Carlo photon transport) computes the sensitivity of each measurement (source–detector–wavelength) to every location (vertex) in the brain/scalp mesh. The resulting sensitivity matrices (often called Adot or Jacobian) are used to reconstruct cortical concentration changes from channel OD changes.

4. Inverse solution (regularized pseudo-inverse)
- The problem is ill-conditioned. The script computes a spatially-regularized pseudo-inverse (Tikhonov-like regularization) on a stacked sensitivity matrix to get a reconstruction matrix `B` that maps measurement-space OD to voxel/vertex concentration changes.

5. Parcels and parcellation
- The vertex/voxel sensitivity (and reconstructed concentration changes) are grouped by cortical parcels (regions). The parcel time series are calculated by averaging over vertices assigned to each parcel (optionally weighting by sensitivity or inverse variance).

Processing pipeline summary
---------------------------
High-level pipeline the script follows:
1. Load SNIRF file (raw amplitude measurements and geometry)
2. Preprocess amplitude: repair, convert to OD, motion-correct (TDDR + wavelet), high-pass filter
3. Clean amplitude and compute bad-channel mask
4. Convert OD -> concentration and remove global physiological component
5. Build forward model (TwoSurfaceHeadModel) using templates (ICBM152), align probe geometry
6. Compute fluence and sensitivity (MCX, GPU) and save Adot
7. Compute stacked sensitivity and pseudo-inverse (B)
8. Project OD into brain parcels using `apply_inv_sensitivity` and average into parcel timeseries
9. Bandpass and physiological removal at parcel level
10. Save timeseries and parcel metadata

Step-by-step walkthrough (code mapping)
--------------------------------------
Below every key block in the script is explained in order. Line numbers are not used; instead we reference functions and sections as they appear.

1) Imports and utilities
- The script imports standard scientific Python packages plus many helpers from the `cedalion` package (geometry, nirs, imagereco, sigproc). `pv.set_jupyter_backend("html")` configures PyVista for inline plotting.

2) Helper functions
- `od2parcel(od, B)`:
  - Inputs: `od` (optical density DataArray with dims like time × channel/wavelength) and `B` (reconstruction matrix mapping measurement → vertex/parcel domain).
  - Calls `apply_inv_sensitivity(od, B)` which returns brain and scalp concentration changes (dC_brain, dC_scalp).
  - Converts concentrations to microM (uM) and groups by `parcel` to produce a parcel × chromo × time DataArray.
  - Removes medial wall parcels (common parcellation background masks).
  - Returns the parcel-level raw signal.

- `plot_sens_parcels(removed_parcels, head, subject)`:
  - Visualizes parcels that were dropped (low sensitivity or not covered) by painting them white on a brain surface and saving an SVG image.

- `get_cmeas(od_data, list_bad_ch, ...)`:
  - Creates a measurement covariance matrix used as Cmeas in the inverse solver.
  - It stacks channels into a flat channel index and computes covariance across time of the stacked OD data. Optionally keeps diagonal only and inflates diagonal entries for bad channels.

- `get_bad_ch_mask(int_data, ch_preproc)`:
  - Uses quality metrics (SCI, PSP, mean amplitude) to flag bad channels.
  - SCI: signal correlation index (detects noisy measurements)
  - PSP: probably peak/shape metric (library-defined)
  - Uses amplitude thresholds to detect saturated or dark channels.
  - Returns a sorted list of flagged channels.

3) Input data discovery
- `dir = "/home/orabe/.../sub-*/nirs/*.snirf"` — the script expects SNIRF files organized in a subject subdirectory pattern.
- `files = glob.glob(dir)` picks available files and the script uses `files[0]` as the active recording.

4) Loading a recording
- `rec = cedalion.io.read_snirf(filename)[0]` loads the first recording.
- `rec` is a container-like dict with keys such as `amp` (amplitude), `geo3d` (probe geometry), and measurement lists.

5) Preprocessing configuration
- `ch_preproc` dictionary contains thresholds and processing window sizes:
  - `window_len`: window used for SCI/PSP computations
  - `hp_filt`: high-pass filter cut (0.008 Hz)
  - `dark_sat_thresh`: amplitude limits
  - `perc_time_clean`: percent of time that must be clean for a channel to be considered good

6) Amplitude repair and OD conversion
- `rec['rep_amp'] = quality.repair_amp(rec['amp'], median_len=3, method='linear')` repairs amplitude spikes or dropouts using a short median filter interpolation.
- `rec['od_amp'], baseline = nirs.int2od(rec['rep_amp'], return_baseline=True)` converts repaired amplitude to optical density and returns the baseline intensity used.

7) Motion correction
- `motion_correct.tddr` (Temporal Derivative Distribution Repair) corrects large abrupt artifacts.
- `motion_correct.wavelet` performs a wavelet-based denoising to remove motion artifacts without blunting the hemodynamic shape.

8) High-pass filtering
- `rec['od_hpfilt'] = rec['od_tddr_wavel'].cd.freq_filter(fmin=0.008, fmax=0, butter_order=4)` removes slow drifts below 0.008 Hz.

9) Clean amplitude for quality measures
- `rec['amp_clean'] = cedalion.nirs.od2int(rec['od_hpfilt'], baseline)` converts filtered OD back to an amplitude-like signal to run amplitude-based quality checks.

10) Identify bad channels
- `list_bad_ch = get_bad_ch_mask(rec['amp_clean'], ch_preproc)` marks channels with low SNR, saturation, or other quality failures. This list is used both to inflate measurement covariance and to exclude channels from parcel sensitivity.

11) Measurement variance
- `od_var_vec = quality.measurement_variance(rec['od_hpfilt'], list_bad_channels=list_bad_ch, bad_rel_var=1e6, calc_covariance=False)` calculates channel variance; used to weight later steps.

12) Convert to concentration and remove global physiological component
- `dpf` holds differential pathlength factors for each wavelength (here [6, 6] — change if you have measured or literature values).
- `rec['conc'] = cedalion.nirs.od2conc(rec['od_hpfilt'], rec.geo3d, dpf, spectrum="prahl")` converts OD to chromophore concentrations (HbO/HbR).
- `chromo_var = quality.measurement_variance(rec['conc'], ...)` estimates variance for each chromophore-channel.
- `rec['conc_pcr'], gb_comp_rem = physio.global_component_subtract(...)` subtracts a global component (physiological noise) across channels using PCR-like approach.
- `rec['od_pcr1'] = cedalion.nirs.conc2od(rec['conc_pcr'], rec.geo3d, dpf, spectrum="prahl")` converts the cleaned concentration back to OD for image reconstruction.

13) Measurement covariance (Cmeas)
- `ch_preproc['cmeas'] = get_cmeas(rec['od_hpfilt'], list_bad_ch, get_diag=True, bad_rel_var=1e6, dw_bad_ch=True)` constructs measurement covariance matrix for inversion and inflates bad-channel entries.

14) Image reconstruction setup
- The script obtains a standard template segmentation (ICBM152) and parcel definitions via `get_icbm152_segmentation()` and `cedalion.datasets.get_icbm152_parcel_file()`.
- `TwoSurfaceHeadModel.from_surfaces(...)` builds a head model with brain and scalp surfaces for the forward model. This model is later used for Monte Carlo fluence computations.

15) Align probe geometry to head model
- `meas_list = rec._measurement_lists['amp']` — the measurement list used to build the forward model.
- A custom transform `T` is applied to `rec.geo3d.points` to align BU dataset coordinates to the template head. `head_icbm152.align_and_snap_to_scalp(ninja_aligned)` snaps probe points to the scalp surface.

16) Forward model & sensitivity
- `fwm = ForwardModel(head_icbm152, geo3d_snapped_ijk, meas_list)` constructs forward model object.
- `fwm.compute_fluence_mcx(fluence_fname)` runs GPU Monte Carlo simulations (MCX) to compute fluence for each source.
- `fwm.compute_sensitivity(fluence_fname, sensitivity_fname)` computes sensitivity (Adot) and saves to file.

17) Load and stack Adot, compute pseudo-inverse
- `Adot = load_Adot(sensitivity_fname)` loads sensitivity (Adot) file.
- `Adot_stacked = fwm.compute_stacked_sensitivity(Adot)` builds a channel-stacked sensitivity matrix usable for pseudo-inverse.
- `B = pseudo_inverse_stacked(Adot_stacked, alpha=0.01, alpha_spatial=0.001, Cmeas=ch_preproc['cmeas'])` computes a Tikhonov-regularized pseudo-inverse mapping measurement-space to vertex/voxel concentration changes. `alpha` and `alpha_spatial` control regularization.

18) Parcel sensitivity and selection
- `parcel_dOD, parcel_mask = fwm.parcel_sensitivity(Adot, ch_preproc['list_bad_ch'], ...)` computes which parcels have sufficient sensitivity given the instrument geometry and thresholds `dOD_thresh` and `minCh`.
- `parcel_mask` is a boolean mask per parcel; `sensitive_parcels` and `dropped_parcels` lists are created for later reporting and plotting.
- `plot_sens_parcels(...)` creates a visual summary of dropped parcels.

19) Map to parcel time series
- `signal_raw = od2parcel(rec['od_pcr1'], B)` applies the inverse sensitivity to the cleaned OD to get parcel-level concentration time series (HbO/HbR).
- The variable is quantized to seconds and transposed to the desired arrangement (parcel × chromo × time).

20) Post-parcel filtering and global-physio removal
- `signal = cedalion.sigproc.frequency.freq_filter(signal_raw, 0.008 * units.Hz, 0.2 * units.Hz, 4)` bandpass filters the parcel timeseries between 0.008 and 0.2 Hz (typical hemodynamic range).
- `timeseries, _ = cedalion.sigproc.physio.global_component_subtract(ts=signal, k=0, spatial_dim='parcel', spectral_dim='chromo')` performs additional physiological global component removal across parcels.

21) Output assembly
- Final output is a `data` dict containing:
  - `'xt'`: the cleaned parcel-level time series (parcel × chromo × time)
  - `'dropped_parcels'`: parcels removed due to low sensitivity
  - `'sensitive_parcels'`: parcels retained

Inputs and expected files
-------------------------
- Input SNIRF files: script expects files matching `datasets/Cocktail_party_data_25/sub-*/nirs/*.snirf`.
- Template data: ICBM152 segmentation and parcel files are retrieved by the Cedalion dataset accessor (must be installed and available locally or fetched by cedalion).
- GPU/MCX: The script runs Monte Carlo X (MCX) GPU simulations — this requires a working MCX installation and a CUDA-capable GPU when calling `fwm.compute_fluence_mcx`.

Outputs
-------
- Sensitivity HDF5 files: `fluence_fname` and `sensitivity_fname` are used for storing intermediate results.
- Parcel time series: `data` dict (not saved in the script, but could be pickled). The `SAVE` directory is used to save sensitivity visualizations.

Parameters and where to tune
----------------------------
- `hp_filt` (0.008 Hz): high-pass cut; lower values keep slower trends.
- `dpf` = [6, 6]: differential pathlength factors per wavelength. Change for different wavelengths or populations.
- `alpha` and `alpha_spatial` in pseudo-inverse: regularization strengths; larger values produce smoother, lower-amplitude reconstructions.
- `dOD_thresh`, `minCh` in `parcel_sensitivity`: thresholds which control whether a parcel is considered covered. Raising `dOD_thresh` makes parcel selection more conservative.
- `bad_rel_var` (1e6): how much to inflate measurement variance for bad channels; large values effectively remove their influence.

Edge cases and pitfalls
----------------------
- Missing GPU or MCX: `compute_fluence_mcx` will fail without a CUDA-capable GPU and MCX installed. You can skip this step if precomputed `Adot` files are available.
- Mismatched geometry: If the probe geometry is not aligned to the template head, sensitivity mapping may be wrong; check the `align_and_snap_to_scalp` transform and the plotting of labeled points.
- Large SNIRF files: Monte Carlo and stacking steps are computationally heavy; run them once and re-use saved `fluence`/`sensitivity` files.
- Network / NFS filesystems: Adot runtime uses overlay and temporary mounts — ensure `APPTAINER_TMPDIR`/TMP on local filesystem.

Troubleshooting checklist
-------------------------
- "FileNotFound" reading snirf: check `dir` glob pattern and that files exist.
- Very few sensitive parcels: check probe alignment transform `T`, ensure correct units and coordinates.
- MCX errors: ensure `mcx` and CUDA drivers are installed; run a small MCX test first.
- Bad channels unexpectedly many: inspect amplitude distributions and thresholds in `ch_preproc` and adjust `perc_time_clean`, `dark_sat_thresh`.
- Out-of-memory when building Adot: reduce brain face counts (`brain_face_count`) when constructing `TwoSurfaceHeadModel`.

How to run (recommended minimal steps)
-------------------------------------
1. Make sure dependencies are installed (cedalion, mcx, numpy, xarray, pyvista, pint, etc.) and GPU drivers present if you plan to compute fluence.
2. Edit the `dir` variable to your SNIRF location or run with the dataset layout in the script.
3. In a Python environment (Jupyter or plain python script):
   - Run the script or execute the cells in order.
   - If running non-interactively, consider commenting out heavy compute lines and reusing saved `sensitivity_fname`.

Suggested improvements / next steps
---------------------------------
- Save the final `data` dict (pickle or HDF) with metadata: timestamps, subject ID, channel list, and parameters used.
- Add CLI or function wrapper to process a subject or folder, enabling batch runs across multiple files.
- Add unit tests for `get_bad_ch_mask` and `get_cmeas` using a small synthetic dataset.
- Allow the script to accept precomputed `Adot` files via command-line arguments to avoid recomputing on each run.

Contact / references
--------------------
- Cedalion API documentation (internal project) contains details for `nirs`, `imagereco`, and `sigproc` functions used here.
- Appling the modified Beer–Lambert law for OD → concentration: see Scholkmann et al., 2014 (Review) for details and assumptions.



---
Generated: 2025-10-14
