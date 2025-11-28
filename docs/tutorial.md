Tutorial — Cedalion k0 pipeline (Markdown)

This document is a standalone, step-by-step tutorial for running the `k0_example.py` pipeline in this repository. It is written as a plain Markdown file so you can open it in any editor.

Contents
--------
- Prerequisites and environment
- Optional: Apptainer / container notes
- Preparing your data
- Running the pipeline (interactive and headless)
- Inspecting and saving outputs
- Quick examples and troubleshooting
- Tips, parameters to tune, and next steps

Prerequisites and environment
-----------------------------
Minimum software you should have available:

- Python 3.10+ (3.11 recommended), a virtual environment using conda/venv
- Basic Python packages: numpy, scipy, pandas, xarray, pint, matplotlib, pyvista
- Cedalion Python package (project-specific; install via pip or editable install)
- Optional but recommended if you will compute sensitivities: a CUDA-capable GPU and MCX (Monte Carlo eXtreme)

Create a reproducible environment (example using conda):

```bash
conda create -n cedalion python=3.11 -y
conda activate cedalion
pip install numpy scipy pandas xarray pint matplotlib pyvista
# Install cedalion (either from your project or pip if published)
# pip install -e /path/to/cedalion
```

Optional: install Apptainer (container runtime)
----------------------------------------------
The repo includes `run_cedalion.sh` to start Jupyter in a container. You can either install Apptainer system-wide (requires sudo) or use the unprivileged installer included in the repo.

System install (requires sudo):

```bash
sudo bash install_apptainer.sh
```

Unprivileged (no sudo):

```bash
bash install_apptainer_unprivileged.sh $HOME/.local/apptainer
export PATH="$HOME/.local/apptainer/bin:$PATH"
```

If the unprivileged installer errors because helper tools (e.g. `rpm2cpio`) are missing, you can extract the `rpm2cpio` binary from a Debian package into `~/bin` (no sudo). Ask me and I'll give the exact commands tailored to your system.

Prepare input data
------------------
The script expects SNIRF files in this pattern by default:

```
datasets/Cocktail_party_data_25/sub-*/nirs/*.snirf
```

Either place your files following the same structure, or open `k0_example.py` and modify the `dir` variable near the top of the file to point to your data.

Run the pipeline — interactive (recommended for first run)
--------------------------------------------------------
1. Start Jupyter in the project folder. If you use containers and Apptainer:

```bash
./run_cedalion.sh
# or from your conda env
jupyter notebook  # or jupyter lab
```

2. Open `k0_example.py` in the notebook and run cells in order. The script is organized so that preprocessing, image reconstruction, and parcel mapping run sequentially.

Notes:
- The Monte Carlo fluence calculation (`fwm.compute_fluence_mcx`) is GPU-heavy. For debugging you may comment this step and use precomputed `Adot` (`sensitivity_fname`) if available.
- Visualize probe alignment and labeled points after alignment to confirm geometry registration.

Run the pipeline — headless / batch (non-interactive)
---------------------------------------------------
To run the entire pipeline from the command line:

```bash
python k0_example.py
```

If you have multiple subjects, write a small wrapper script that loops over subject directories and calls `python k0_example.py` (or better: refactor `k0_example.py` into functions + CLI to pass subject path).

Saving and reusing computed sensitivity (recommended)
---------------------------------------------------
Monte Carlo and sensitivity computation is expensive. The script writes `fluence_fname` and `sensitivity_fname` HDF5 files — keep these and reuse them for repeated runs. To skip recomputing:

- Comment out `fwm.compute_fluence_mcx(...)` and `fwm.compute_sensitivity(...)` and set `fluence_fname`/`sensitivity_fname` to the previously generated files.

Inspect outputs
---------------
After a successful run, the script builds a `data` dictionary containing:

- `xt`: parcel × chromo × time xarray with the final cleaned timeseries
- `dropped_parcels`: list of parcel names removed due to low sensitivity
- `sensitive_parcels`: list of parcels retained

Save it for later (example):

```python
import pickle
with open('parcel_timeseries.pkl','wb') as f:
    pickle.dump(data, f)
```

Quick plot example (once the pickle exists):

```python
import pickle, matplotlib.pyplot as plt
with open('parcel_timeseries.pkl','rb') as f:
    data = pickle.load(f)
xt = data['xt']
hbo = xt.sel(chromo='HbO')
plt.plot(hbo.isel(parcel=0).T)
plt.title('Parcel 0 HbO')
plt.show()
```

Common problems & troubleshooting
---------------------------------
- "No SNIRF files found": check the `dir` glob in `k0_example.py` and ensure files exist.
- "Too many bad channels": inspect `ch_preproc['dark_sat_thresh']` and `perc_time_clean`. Visualize amplitude histograms to pick sensible thresholds.
- "Few sensitive parcels": verify probe-to-head alignment (the custom transform `T` in the script) by plotting labeled points on the scalp (`cedalion.plots.plot_labeled_points`).
- MCX / GPU failures: verify `nvidia-smi` and MCX test runs. If GPU not available, use precomputed sensitivity files.
- Permissions / tmpdir on clusters: make sure `APPTAINER_TMPDIR` / `TMPDIR` point to local (node-local) storage, not NFS, for overlay and mounting operations.

Parameters you may want to tune
-------------------------------
- `hp_filt` (high-pass) — default 0.008 Hz. Raise to remove slower drifts.
- `dpf` — differential pathlength factors (default `[6,6]` in this script). Use literature or measured values for your wavelengths/population.
- `alpha` and `alpha_spatial` — inversion regularization (bigger → smoother maps).
- `dOD_thresh` and `minCh` in `parcel_sensitivity` — determine parcel coverage strictness.

Make the script more robust (suggestions)
--------------------------------------
- Convert `k0_example.py` into a module with a small CLI (argparse) to process a single subject or folder.
- Add an option to skip heavy MCX steps and require `sensitivity_fname` as input.
- Save metadata (channel list, timestamp, parameter values) with the output parcel timeseries for reproducibility.

Where to go next
----------------
- Batch-run multiple subjects (wrap as CLI or Makefile)
- Export outputs in a BIDS-derivatives format for downstream tools
- Add unit tests for key helpers (`get_bad_ch_mask`, `get_cmeas`)

Files added by this tutorial
---------------------------
- `docs/tutorial.md` (this file)
- `docs/tutorial.ipynb` (notebook companion created earlier)

If you'd like, I can now:

- Convert this tutorial to a README in the project root and link it from the repo; or
- Produce a short CLI wrapper to run `k0_example.py` over a folder of subjects; or
- Create a condensed quick-start cheat-sheet.

---
Generated: 2025-10-14
