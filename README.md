# Smooth orthogonal decomposition as a real symmetric decomposition: code and stored results

Code, stored outputs, figures and reproduction map for the article *Smooth orthogonal decomposition as a real symmetric decomposition: damping, circulation, finite windows and noise* by David Chelidze and Jason Smith (Nonlinear Dynamics Laboratory, University of Rhode Island), prepared for the *Journal of Sound and Vibration*.

Archive: Zenodo, https://doi.org/10.5281/zenodo.24575462 (DOI reserved; the record is published from this repository's contents at submission).
License: MIT (`LICENSE`; the vendored SOD Toolbox in `SOD-toolbox/` carries its own MIT license). Citation: `CITATION.cff`.

Every number, table and figure of the article is produced by the scripts in `python/` from models. The one exception is the coupled-pendulum model of Sect. 7, which uses three constants fitted to a measured single-pendulum free decay: omega_0 = 9.894 rad/s, mu_c = 0.009347 rad and kappa_q = 0.004519. `pendulum/fit_single_pendulum.py` reproduces them from that record. The smoothing constant eps_c = 0.02 rad/s is chosen, not fitted.

## Pendulum record

The measured record `4_5_Pendulum_Free_Decay.mat` (MATLAB v7.3, 72 MB; 40 free decays of the single pendulum, encoder angle sampled at 2048 Hz) is not in this git repository because of its size. It is a file of the Zenodo record above. Only `pendulum/fit_single_pendulum.py` reads it.

## Environment

The verified run used Python 3.12 with NumPy 2.5, SciPy 1.18, Matplotlib 3.10.9 and numba 0.68 (`requirements.txt`); the pendulum fit also needs h5py 3.16. The stored outputs in `python/` were made with Python 3.11, NumPy 2.4, SciPy 1.17 and numba 0.68 on Linux. `t2.py` needs NumPy 2.0 or later (`np.trapezoid`).

External tools:

- TeX with `latex` and `dvipng` on `PATH`, because figures use real LaTeX text (`text.usetex`). Without TeX, `plotprefs.py` falls back to mathtext and the figures look different.
- Ghostscript (`gs`), which `mkfig_noise.py` uses to subset the fonts of `fig_noise.pdf`. `run_all.sh` adds `/usr/local/bin` and `/opt/homebrew/bin` to `PATH` if `gs` is not found.

Matplotlib 3.10.9 is required to reproduce the figure PDFs exactly.

## Running

Everything except the pendulum fit, in dependency order (about 11 minutes on an Apple M-series laptop):

```
python3 -m venv venv && ./venv/bin/pip install -r requirements.txt
PYTHON=$PWD/venv/bin/python bash run_all.sh
```

`run_all.sh` runs each script inside its own folder (`python/` or `python/pend2/`) with that folder on `PYTHONPATH`. It prints the time of each step, writes stderr to `logs/` and stops at the first error. A single script can be run the same way:

```
cd python
PYTHONPATH=. python t4_criterion.py      # compare with out_t4.txt
PYTHONPATH=. python mkfig_gsvd.py        # writes ../figures/fig_gsvd.pdf
```

The pendulum constants:

```
PEND_RECORD=/path/to/4_5_Pendulum_Free_Decay.mat python pendulum/fit_single_pendulum.py   # compare with pendulum/out_fit_single_pendulum.txt
```

Each `out_*.txt` file is the stored standard output of the script of the same stem. Exceptions: `t34_era_baseline.py`, `t35_ssicov_data.py`, `t36_sg_tuned.py` and `pend2/p1`-`p4` write their `out_*.txt` files themselves. Scripts that use random numbers state their NumPy seed in the code. The slowest steps are `t35_ssicov_data.py` (about 4.5 min), `t34_era_baseline.py` (about 3 min) and `pend2/p4_sweeps.py` (about 1 min).

Values at round-off level (about 1e-15 to 1e-13) depend on the machine and the LAPACK build, not on the code. A rerun on another machine gives different digits there, for example the identity residual of `t0_damped_identity.py`, the noise-free ERA and SSI-COV errors of `t34`/`t35`, and the exact-covariance errors of `pend2/p1_random.py` and `p2_state.py`. All other printed values reproduce at the printed precision. The layout and 3-D view of panel (c) of `fig_circulation.pdf` also depend on the platform.

## Results and the scripts that produce them

Section, figure and table numbers refer to the submitted manuscript. Scripts are in `python/` unless stated; stored outputs are next to their scripts.

| result in the article | script(s) | stored output |
|---|---|---|
| SOD as a GSVD, 2-DOF oscillator, Fig. 1 (Sect. 2) | `mkfig_gsvd.py` | `figures/fig_gsvd.pdf` |
| exactness criterion, table of SOD error, residual and eps^2 (Sect. 3) | `t4_criterion.py` | `out_t4.txt` |
| bias formulas against exact SOD errors, Fig. 2 (Sects. 3, 4.2) | `figdata_A.py`, `mkfig_bias.py` | `out_figdata_A.txt`, `figdata_A.npz`, `figures/fig_bias.pdf` |
| 3-DOF chain frequencies; exact identity for stationary response (Sect. 4.1) | `t0_damped_identity.py` | `out_t0.txt` |
| closed-form white-noise bias, 300 random cases (Sect. 4.2) | `t7_bias_theory.py` | `out_t7.txt` |
| W = C at round-off; light-damping formulas (Sect. 4.2) | `t21_light_damping.py` | `out_t21.txt` |
| measurable proxy, Fig. 2(c) (Sect. 4.2) | `t22_proxy_fit.py` (reads `figdata_A.npz`) | `out_t22.txt` |
| independent 400-case proxy check (Sect. 4.2) | `t1j.py` | `out_t1j.txt` |
| Farooq-Feeny damping trend, Fig. 3 (Sect. 4.2) | `t6_farooq_feeny.py`, `figdata_A.py`, `mkfig_ff.py` | `out_t6.txt`, `figdata_A.npz`, `figures/fig_ff.pdf` |
| range of S and the modal plane (Sect. 4.4); CVD pencil consistency check (Sect. 8) | `t2.py` | `out_t2.txt` |
| geometry of circulation, Fig. 4 (Sect. 4.4) | `mkfig_circulation.py` | `figures/fig_circulation.pdf` |
| state-space SOD, exact tests (Sect. 4.5) | `t30_state_sod_exact.py` | `out_t30.txt` |
| state-space SOD, pooled free decays (Sect. 4.5) | `t29_state_sod.py` (damping scales 1 and 5) | `out_t29.txt` |
| boundary term, Fig. 5 (Sect. 5.1) | `mkfig_boundary.py` | `figures/fig_boundary.pdf` |
| symmetric boundary correction, Table 1 (Sect. 5.2) | `t3_symcorr.py` | `out_t3.txt` |
| finite-window bias sweep, Fig. 6 (Sect. 5.2) | `figdata_A.py`, `t33_window_numbers.py`, `mkfig_window.py` | `figdata_A.npz`, `out_t33.txt`, `figures/fig_window.pdf` |
| noise and sampling, Table 2 and Fig. 7 (Sect. 6) | `figdata_noise.py` (estimators in `t9_noise_sampling.py`, model in `nl.py`), `t36_sg_tuned.py`, `mkfig_noise.py` | `out_figdata_noise.txt`, `figdata_noise.npz`, `out_t36.txt`, `figdata_noise_sgt.npz`, `figures/fig_noise.pdf` |
| sampling rate and lagged-pencil definiteness (Sect. 6) | `t9_noise_sampling.py` | `out_t9.txt` |
| ERA column of Table 2 (Sect. 6) | `t34_era_baseline.py` | `out_t34.txt`, `t34.npz` |
| finite random-response records, Table 3 (Sect. 6); SSI-COV on the pendulum (Sect. 7.2) | `t35_ssicov_data.py` | `out_t35.txt`, `t35.npz` |
| pendulum constants omega_0, mu_c, kappa_q (Sect. 7.1) | `pendulum/fit_single_pendulum.py` (reads the Zenodo record) | `pendulum/out_fit_single_pendulum.txt` |
| linear and nonlinear normal modes of the coupled pendulum (Sect. 7.1) | `pend2/nnm.py`; NNM values quoted in the text from `pend2/p3_decay.py` | `pend2/out_nnm.txt`, `pend2/out_p3.txt` |
| random base excitation, Fig. 8 (Sect. 7.2) | `pend2/p1_random.py`, `pend2/mkfig_pend.py` | `pend2/out_p1.txt`, `pend2/p1.npz`, `figures/fig_pend_random.pdf` |
| linear free decay and state-space SOD (Sect. 7.3) | `pend2/p2_state.py` | `pend2/out_p2.txt`, `pend2/p2.npz` |
| nonlinear free decay, Fig. 9 (Sect. 7.4) | `pend2/p3_decay.py`, `pend2/mkfig_pend.py` | `pend2/out_p3.txt`, `pend2/p3.npz`, `figures/fig_pend_decay.pdf` |
| stepped-sine sweeps, Fig. 10 (Sect. 7.5) | `pend2/p4_sweeps.py`, `pend2/mkfig_pend.py` | `pend2/out_p4.txt`, `pend2/p4.npz`, `figures/fig_pend_sweep.pdf` |

Shared modules: `common.py` (3-DOF chain, covariances, SOD helpers that call the SOD Toolbox), `nl.py` (nonlinear 2-DOF model and NNM backbone, imported by `figdata_noise.py`), `t9_noise_sampling.py` (also imported for its estimators), `plotprefs.py` (LaTeX text rendering), `pend2/model.py` (coupled-pendulum equations, losses and constants), `pend2/fast.py` (numba integrators). `SOD-toolbox/python/sodtoolbox` is version 0.1.0 of the SOD Toolbox (https://github.com/nld-uri/sod-toolbox), vendored so that no path outside this repository is used.

## Layout

```
python/            scripts, stored outputs out_*.txt and *.npz
python/pend2/      coupled-pendulum model and studies, out_*.txt, p*.npz
pendulum/          fit of the single-pendulum constants and its stored output
figures/           the ten figure PDFs of the article
SOD-toolbox/       vendored sodtoolbox package (imported by common.py and pend2/p2_state.py)
run_all.sh         reproduction script; logs/ is created when it runs
```
