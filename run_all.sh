#!/bin/bash
# Regenerate every number, table and figure of SOD-theory (including the hardware & coupled-pendulum section).
# Usage:  bash run_all.sh        (from any directory; uses the python3 on PATH, or PYTHON=/path/to/python)
# Outputs: python/out_*.txt, python/*.npz, python/pend2/out_*.txt, python/pend2/*.npz, figures/*.pdf.
# Stderr and the console output of self-logging scripts go to logs/. Stops at the first error.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
PY="${PYTHON:-python3}"
mkdir -p "$HERE/logs" "$HERE/figures"
export MPLBACKEND=Agg
# each step runs inside its own folder; "." puts that folder on sys.path even when PYTHONSAFEPATH is set
export PYTHONPATH=".${PYTHONPATH:+:$PYTHONPATH}"
# mkfig_noise.py calls Ghostscript; common install locations are added if gs is not on PATH
command -v gs >/dev/null 2>&1 || export PATH="$PATH:/usr/local/bin:/opt/homebrew/bin"
command -v gs >/dev/null 2>&1 || { echo "Ghostscript (gs) not found; it is needed by mkfig_noise.py"; exit 1; }
T0=$(date +%s)

step () {  # step <dir> <label> <command...>; times one command, aborts the run on failure
  local dir=$1 label=$2; shift 2
  local t=$(date +%s)
  printf '%-28s ' "$label"
  if ! (cd "$HERE/$dir" && eval "$@"); then
    echo "FAILED (see logs/$label.err)"; exit 1
  fi
  echo "$(( $(date +%s) - t )) s"
}

echo "=== stage 1: independent scripts (python/)"
step python t0_damped_identity  "$PY t0_damped_identity.py  > out_t0.txt   2> ../logs/t0_damped_identity.err"
step python t21_light_damping   "$PY t21_light_damping.py   > out_t21.txt  2> ../logs/t21_light_damping.err"
step python t30_state_sod_exact "$PY t30_state_sod_exact.py > out_t30.txt  2> ../logs/t30_state_sod_exact.err"
step python t6_farooq_feeny     "$PY t6_farooq_feeny.py     > out_t6.txt   2> ../logs/t6_farooq_feeny.err"
step python t7_bias_theory      "$PY t7_bias_theory.py      > out_t7.txt   2> ../logs/t7_bias_theory.err"
step python t2                  "$PY t2.py                  > out_t2.txt   2> ../logs/t2.err"
step python t1j                 "$PY t1j.py                 > out_t1j.txt  2> ../logs/t1j.err"
step python t3_symcorr          "$PY t3_symcorr.py          > out_t3.txt   2> ../logs/t3_symcorr.err"
step python t4_criterion        "$PY t4_criterion.py        > out_t4.txt   2> ../logs/t4_criterion.err"
step python t29_state_sod       "for s in 1 5; do echo \"damping scale \$s\"; $PY t29_state_sod.py \$s; done > out_t29.txt 2> ../logs/t29_state_sod.err"
# t9 output keeps stderr (NumPy all-NaN warnings) in the file, as in the original
step python t9_noise_sampling   "$PY t9_noise_sampling.py   > out_t9.txt 2>&1"

echo "=== stage 2: figdata_A.npz and its consumers"
step python figdata_A           "$PY figdata_A.py           > out_figdata_A.txt 2> ../logs/figdata_A.err"
step python t22_proxy_fit       "$PY t22_proxy_fit.py       > out_t22.txt  2> ../logs/t22_proxy_fit.err"
step python t33_window_numbers  "$PY t33_window_numbers.py  > out_t33.txt  2> ../logs/t33_window_numbers.err"
step python mkfig_bias          "$PY mkfig_bias.py          > ../logs/mkfig_bias.log   2> ../logs/mkfig_bias.err"
step python mkfig_ff            "$PY mkfig_ff.py            > ../logs/mkfig_ff.log     2> ../logs/mkfig_ff.err"
step python mkfig_window        "$PY mkfig_window.py        > ../logs/mkfig_window.log 2> ../logs/mkfig_window.err"

echo "=== stage 3: noise study (figdata_noise.npz -> t36 -> figdata_noise_sgt.npz -> fig_noise)"
step python figdata_noise       "$PY figdata_noise.py       > out_figdata_noise.txt 2> ../logs/figdata_noise.err"
step python t36_sg_tuned        "$PY t36_sg_tuned.py        > ../logs/t36_sg_tuned.log 2> ../logs/t36_sg_tuned.err"
step python mkfig_noise         "$PY mkfig_noise.py         > ../logs/mkfig_noise.log  2> ../logs/mkfig_noise.err"

echo "=== stage 4: identification baselines (write out_t34.txt, out_t35.txt themselves)"
step python t34_era_baseline    "$PY t34_era_baseline.py    > ../logs/t34_era_baseline.log 2> ../logs/t34_era_baseline.err"
step python t35_ssicov_data     "$PY t35_ssicov_data.py     > ../logs/t35_ssicov_data.log  2> ../logs/t35_ssicov_data.err"

echo "=== stage 5: analytic figures"
step python mkfig_gsvd          "$PY mkfig_gsvd.py          > ../logs/mkfig_gsvd.log        2> ../logs/mkfig_gsvd.err"
step python mkfig_boundary      "$PY mkfig_boundary.py      > ../logs/mkfig_boundary.log    2> ../logs/mkfig_boundary.err"
step python mkfig_circulation   "$PY mkfig_circulation.py   > ../logs/mkfig_circulation.log 2> ../logs/mkfig_circulation.err"

echo "=== stage 6: hardware & coupled pendulum (python/pend2)"
if [[ -f "$HERE/python/pend2/data/4_5_Pendulum_Free_Decay.mat" || -n "${PEND_DATA:-}" || -n "${PEND_RECORD:-}" ]]; then
  step python/pend2 fit_single_pendulum "$PY fit_single_pendulum.py > ../../logs/fit_single_pendulum.log 2> ../../logs/fit_single_pendulum.err"
else
  echo "fit_single_pendulum          skipped (4_5_Pendulum_Free_Decay.mat not staged; using stored single_pendulum_hw.npz)"
fi
step python/pend2 mkfig_pend_hw "$PY mkfig_pend_hw.py       > ../../logs/mkfig_pend_hw.log 2> ../../logs/mkfig_pend_hw.err"
step python/pend2 nnm           "$PY nnm.py                 > out_nnm.txt  2> ../../logs/nnm.err"
step python/pend2 p1_random     "$PY p1_random.py           > ../../logs/p1_random.log  2> ../../logs/p1_random.err"
step python/pend2 p2_state      "$PY p2_state.py            > ../../logs/p2_state.log   2> ../../logs/p2_state.err"
step python/pend2 p3_decay      "$PY p3_decay.py            > ../../logs/p3_decay.log   2> ../../logs/p3_decay.err"
step python/pend2 p4_sweeps     "$PY p4_sweeps.py           > ../../logs/p4_sweeps.log  2> ../../logs/p4_sweeps.err"
step python/pend2 mkfig_pend    "$PY mkfig_pend.py          > ../../logs/mkfig_pend.log 2> ../../logs/mkfig_pend.err"

echo "=== done in $(( $(date +%s) - T0 )) s"
