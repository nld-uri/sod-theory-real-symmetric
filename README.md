# Why damping biases smooth orthogonal decomposition: code and stored results

Code, stored outputs, figures and reproduction map for the article *Why damping biases smooth orthogonal decomposition: circulation, forcing mismatch, finite windows, and noise* by David Chelidze and Jason Smith (Nonlinear Dynamics Laboratory, University of Rhode Island), prepared for the *Journal of Sound and Vibration*.

Archive: Zenodo, https://doi.org/10.5281/zenodo.24575462 (DOI reserved; the record is published from this repository's contents at submission).
License: MIT (`LICENSE`; the vendored SOD Toolbox in `SOD-toolbox/` carries its own MIT license). Citation: `CITATION.cff`.

Every number, table and figure of the article is produced by the scripts in `python/` (with coupled-pendulum and hardware scripts in `python/pend2/`). Section 7.2 validates the single-pendulum model parameters ($\omega_0 = 9.894\,\mathrm{rad/s}$, $\mu_{\mathrm c} = 0.009347\,\mathrm{rad}$, $\kappa_{\mathrm q} = 0.004519\,\mathrm{rad}^{-1}$) and sliding windowed SOD directly on Jason Smith's measured single-pendulum free-decay records via `python/pend2/fit_single_pendulum.py`; $\varepsilon_{\mathrm c} = 0.02\,\mathrm{rad/s}$ is a chosen smoothing width.

## Pendulum record

The measured record `4_5_Pendulum_Free_Decay.mat` (MATLAB v7.3, 72 MB; 40 free decays of the single pendulum, encoder angle sampled at 2048 Hz) is excluded from git via `.gitignore` (`*.mat`) because of its size and is supplied in the Zenodo record above. `python/pend2/fit_single_pendulum.py` reads it (from `$PEND_DATA`, `$PEND_RECORD`, `python/pend2/data/4_5_Pendulum_Free_Decay.mat`, or `~/data/Pendulum Data 20261013/`) and writes `python/pend2/single_pendulum_hw.npz` and `python/pend2/out_single_pendulum.txt`, which are stored in this repository so `python/pend2/mkfig_pend_hw.py` runs directly without the `.mat` file.

## Environment

The verified run used Python 3.12 with NumPy 2.5, SciPy 1.18, Matplotlib 3.10.9 and numba 0.68 (`requirements.txt`); `python/pend2/fit_single_pendulum.py` also needs `h5py` (`3.16.*`). `t2.py` needs NumPy 2.0 or later (`np.trapezoid`).

External tools:

- TeX with `latex` and `dvipng` on `PATH`, because figures use real LaTeX text (`text.usetex`). Without TeX, `plotprefs.py` falls back to mathtext and the figures look different.
- Ghostscript (`gs`), which `mkfig_noise.py` uses to subset the fonts of `fig_noise.pdf`. `run_all.sh` adds `/usr/local/bin` and `/opt/homebrew/bin` to `PATH` if `gs` is not found.

Matplotlib 3.10.9 is required to reproduce the figure PDFs exactly.

## Running

All simulation and figure scripts, in dependency order:

```
python3 -m venv venv && ./venv/bin/pip install -r requirements.txt
PYTHON=$PWD/venv/bin/python bash run_all.sh
```

`run_all.sh` runs each script inside its own folder (`python/` or `python/pend2/`) with that folder on `PYTHONPATH`. If `4_5_Pendulum_Free_Decay.mat` is staged or `PEND_DATA`/`PEND_RECORD` is set, it re-runs `pend2/fit_single_pendulum.py`; otherwise it builds `fig_pend_hardware.pdf` from the stored `pend2/single_pendulum_hw.npz`. A single script can be run the same way:

```
cd python
PYTHONPATH=. python t4_criterion.py      # compare with out_t4.txt
PYTHONPATH=. python mkfig_gsvd.py        # writes ../figures/fig_gsvd.pdf
```

To re-run the measured single-pendulum fit from the `.mat` file:

```
PEND_DATA=/path/to/4_5_Pendulum_Free_Decay.mat python python/pend2/fit_single_pendulum.py   # compare with python/pend2/out_single_pendulum.txt
```

Each `out_*.txt` file is the stored standard output of the script of the same stem. Exceptions: `t34_era_baseline.py`, `t35_ssicov_data.py`, `t36_sg_tuned.py`, `pend2/fit_single_pendulum.py`, and `pend2/p1`–`p4` write their `out_*.txt` files themselves. Scripts that use random numbers state their NumPy seed in the code.

Values at round-off level (about 1e-15 to 1e-13) depend on the machine and the LAPACK build, not on the code. All other printed values reproduce at the printed precision.

## Results and the scripts that produce them

Section, figure and table numbers refer to the revised manuscript (Table A.1). Scripts are in `python/` unless stated; stored outputs are next to their scripts.

| result in the article | script(s) | stored output |
|---|---|---|
| SOD as a GSVD, 2-DOF oscillator, Fig. 1 (Sect. 2) | `mkfig_gsvd.py` | `figures/fig_gsvd.pdf` |
| exactness criterion, Table 1 (Sect. 3) | `t4_criterion.py` | `out_t4.txt` |
| bias formulas against exact SOD errors, Fig. 2 (Sects. 3, 4.2) | `figdata_A.py`, `mkfig_bias.py` | `out_figdata_A.txt`, `figdata_A.npz`, `figures/fig_bias.pdf` |
| 3-DOF chain frequencies; exact identity for stationary response (Sect. 4.1) | `t0_damped_identity.py` | `out_t0.txt` |
| closed-form white-noise bias, 300 random cases (Sect. 4.2) | `t7_bias_theory.py` | `out_t7.txt` |
| W = C at round-off; light-damping formulas (Sect. 4.2) | `t21_light_damping.py` | `out_t21.txt` |
| measurable proxy, Fig. 2(c) (Sect. 4.2) | `t22_proxy_fit.py` (reads `figdata_A.npz`) | `out_t22.txt` |
| independent 400-case proxy check (Sect. 4.2) | `t1j.py` | `out_t1j.txt` |
| Farooq–Feeny damping trend, Fig. 3 (Sect. 4.2) | `t6_farooq_feeny.py`, `figdata_A.py`, `mkfig_ff.py` | `out_t6.txt`, `figdata_A.npz`, `figures/fig_ff.pdf` |
| range of S and the modal plane (Sect. 4.4) | `t2.py` | `out_t2.txt` |
| geometry of circulation, Fig. 4 (Sect. 4.4) | `mkfig_circulation.py` | `figures/fig_circulation.pdf` |
| state-space SOD, exact tests (Sect. 4.5) | `t30_state_sod_exact.py` | `out_t30.txt` |
| state-space SOD, pooled free decays (Sect. 4.5) | `t29_state_sod.py` (damping scales 1 and 5) | `out_t29.txt` |
| boundary term, Fig. 5 (Sect. 5) | `mkfig_boundary.py` | `figures/fig_boundary.pdf` |
| symmetric boundary correction, Table 2 (Sect. 5) | `t3_symcorr.py` | `out_t3.txt` |
| finite-window bias sweep, Fig. 6 (Sect. 5) | `figdata_A.py`, `t33_window_numbers.py`, `mkfig_window.py` | `figdata_A.npz`, `out_t33.txt`, `figures/fig_window.pdf` |
| noise and sampling, Table 3 and Fig. 7 (Sect. 6.2) | `figdata_noise.py`, `t9_noise_sampling.py`, `t36_sg_tuned.py`, `mkfig_noise.py` | `out_figdata_noise.txt`, `figdata_noise.npz`, `out_t36.txt`, `figdata_noise_sgt.npz`, `figures/fig_noise.pdf` |
| sampling rate and lagged-pencil definiteness (Sect. 6.2) | `t9_noise_sampling.py` | `out_t9.txt` |
| ERA column of Table 3 (Sect. 6.3) | `t34_era_baseline.py` | `out_t34.txt`, `t34.npz` |
| finite random-response records, Table 4 (Sect. 6.3); SSI-COV rows of Table 5 (Sect. 7.3) | `t35_ssicov_data.py` | `out_t35.txt`, `t35.npz` |
| single-pendulum fit, ODE overlay, hardware SOD, Fig. 8 (Sect. 7.2) | `pend2/fit_single_pendulum.py`, `pend2/mkfig_pend_hw.py` | `pend2/out_single_pendulum.txt`, `pend2/single_pendulum_hw.npz`, `figures/fig_pend_hardware.pdf` |
| linear and nonlinear normal modes of the coupled pendulum (Sect. 7.1) | `pend2/nnm.py`, `pend2/p3_decay.py` | `pend2/out_nnm.txt`, `pend2/out_p3.txt` |
| random base excitation, Table 5, Fig. 9 (Sect. 7.3) | `pend2/p1_random.py`, `pend2/mkfig_pend.py` | `pend2/out_p1.txt`, `pend2/p1.npz`, `figures/fig_pend_random.pdf` |
| linear free decay and state-space SOD (Sect. 7.4) | `pend2/p2_state.py` | `pend2/out_p2.txt`, `pend2/p2.npz` |
| nonlinear free decay and zero-crossing baseline, Fig. 10 (Sect. 7.5) | `pend2/p3_decay.py`, `pend2/mkfig_pend.py` | `pend2/out_p3.txt`, `pend2/p3.npz`, `figures/fig_pend_decay.pdf` |
| forced steady-state sweeps remark (Sect. 7.5) | `pend2/p4_sweeps.py` | `pend2/out_p4.txt`, `pend2/p4.npz` |

Shared modules: `common.py` (3-DOF chain, covariances, SOD helpers that call the SOD Toolbox), `nl.py` (nonlinear 2-DOF model and NNM backbone), `t9_noise_sampling.py`, `plotprefs.py`, `nld_figstyle.py`, and `nld_figlayout.py` (vendored NLD house figure styling), `pend2/model.py` (coupled-pendulum equations, losses and constants), `pend2/fast.py` (numba integrators). `SOD-toolbox/python/sodtoolbox` is version 0.1.0 of the SOD Toolbox (https://github.com/nld-uri/sod-toolbox), vendored so that no path outside this repository is used.

## Layout

```
python/            scripts, vendored figure helpers, stored outputs out_*.txt and *.npz
python/pend2/      measured 1-DOF fit/SOD, coupled-pendulum model and studies, out_*.txt, *.npz
figures/           the ten vector figure PDFs of the article
SOD-toolbox/       vendored sodtoolbox package (imported by common.py and pend2/p2_state.py)
run_all.sh         reproduction script; logs/ is created when it runs
```
