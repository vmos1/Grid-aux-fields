#!/bin/bash
# 16^3 gates for the driver built from this repository (FORK_BIN), inside an EXISTING
# 1-node allocation. Never allocates. Phases:
#   a1     fork binary, all production switches on, the frozen 16^3 recipe of
#          smoke16_puregrid.sh; must be bit-identical to the reference log REF_A1 (a
#          smoke16_puregrid.sh run of a reference binary with the same recipe).
#   mg     MG on rungs 0,1 + MG heatbaths 0,1 (16^3 needs --mpi 1.1.2.2 and
#          GRID_MG_BLOCK2=2.2.1.3): fork binary and the reference binary REF_BIN back to back,
#          same environment; expected bit-identical, accepted at forces 1e-6, dH 1e-5 rel.
#          Both arms run the multigrid setup cadence without the refresh modes
#          (GRID_MG_SOFT_ACTION=rebuild GRID_MG_TRAJ_RESET=0), which a binary that predates the
#          refresh modes runs anyway: the two names are passed only to a binary that knows them
#          (it contains the GRID_MG_TRAJ_RESET string); an older one would reject them as unknown.
#   tests  the four standalone helper tests (TEST RESULT: PASS each).
#   all    a1, mg, tests
# Usage:  SLURM_JOB_ID=<id> REF_A1=<reference log> REF_BIN=<reference binary> bash gate16_fork.sh {a1|mg|tests|all}
#         (one line; a1 needs REF_A1, mg needs REF_BIN, all needs both, tests neither)
# Binaries from INSTALL_BIN (workflow/paths.sh). The workspace WS (paths.sh; default: the folder
# that holds this repository, set WS when running from a worktree elsewhere) holds data/ (the
# 16^3 configuration), runs/ (the run dirs) and logs/ (a summary appended to gate16_<date>.txt).
# The comparator is this repository's production/hasen/tools/compare_smoke_logs.py.
set -u
HERE=$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)
source "$HERE/paths.sh"
: "${SLURM_JOB_ID:?set SLURM_JOB_ID to an existing allocation}"
PHASE=${1:-all}

HB=$TREE/production/hasen
FORK_BIN=${FORK_BIN:-$INSTALL_BIN/gen_qcd_hasenbusch_tune_compact_schur_fork}
REF_BIN=${REF_BIN:-}
REF_A1=${REF_A1:-}
COMPARE=$HB/tools/compare_smoke_logs.py
# CFG_16 overrides the 16^3 configuration (for a workspace without data/); the smoke reads it too.
CFG=${CFG_16:-$WS/data/cl3_16_48_b6p1_m0p2450_a_cfg_11100.lime}
export CFG_16=$CFG
SMOKE=$HB/perlmutter/smoke16_puregrid.sh
MGRUN=$HB/perlmutter/run_test_grid_mg.sh
export ENV_SCRIPT=$MACHINE_ENV
export BASE=$WS
export RUNS_DIR=$WS/runs
mkdir -p "$RUNS_DIR" "$WS/logs"
DATE_TAG=$(date +%Y_%-m_%-d)
SUMMARY=$WS/logs/gate16_${DATE_TAG}.txt
say() { printf '%s\n' "$*" | tee -a "$SUMMARY"; }
die() { say "ERROR: $*"; exit 1; }
[ -x "$FORK_BIN" ] || die "fork binary missing: $FORK_BIN"
case $PHASE in
  a1|all) [ -n "$REF_A1" ] || die "REF_A1 is not set: give the reference log of phase a1 (a smoke16_puregrid.sh hmc.log)"
          [ -f "$REF_A1" ] || die "reference log missing: $REF_A1" ;;
esac
case $PHASE in
  mg|all) [ -n "$REF_BIN" ] || die "REF_BIN is not set: give the reference driver binary of phase mg"
          [ -x "$REF_BIN" ] || die "reference binary missing or not executable: $REF_BIN" ;;
esac
[ -f "$CFG" ] || die "16^3 configuration missing: $CFG (set WS to the workspace, or CFG_16)"

# Bit-identity on the physics lines, then the tolerance comparator.
KEYRE='Total H before trajectory|Total H after trajectory|Plaquette: \[|Force average|Metropolis_test'
compare_logs() { # <label> <ref log> <new log> [comparator tolerances...]
  local label=$1 ref=$2 new=$3; shift 3
  [ -f "$new" ] || die "$label: log missing: $new"
  # Strip Grid's per-line timestamps ("Grid : Integrator : 35.639035 s : ") before diffing.
  if diff <(grep -a -E "$KEYRE" "$ref" | sed 's/^Grid : [A-Za-z]* : *[0-9.]* s : //') <(grep -a -E "$KEYRE" "$new" | sed 's/^Grid : [A-Za-z]* : *[0-9.]* s : //') > "$new.keydiff"; then
    say "$label: BIT-IDENTICAL on $(grep -a -c -E "$KEYRE" "$new") physics lines (H, dH, plaquettes, forces, Metropolis)"
  else
    say "$label: physics lines DIFFER, see $new.keydiff ($(wc -l < "$new.keydiff") diff lines)"
  fi
  python3 -I "$COMPARE" "$ref" "$new" "$@" 2>&1 | tee -a "$SUMMARY"
  say "$label: comparator exit=${PIPESTATUS[0]}"
}

run_smoke() { # <bin> <run name> [VAR=value ...]
  local bin=$1 run=$2; shift 2
  say "--- smoke $run ($(basename "$bin")) $(date '+%H:%M:%S') $*"
  env "$@" SLURM_JOB_ID="$SLURM_JOB_ID" BIN="$bin" RUN="$run" bash "$SMOKE" > "$RUNS_DIR/${DATE_TAG}_${run}.out" 2>&1
  say "    exit=$? log=$RUNS_DIR/${DATE_TAG}_${run}/hmc.log"
}

# The multigrid setup cadence of a binary without the refresh modes, for a binary that has them.
cadence_a() { # <bin>
  if [ "$(grep -c -a -F GRID_MG_TRAJ_RESET "$1" || true)" -gt 0 ]; then
    printf '%s' "GRID_MG_SOFT_ACTION=rebuild GRID_MG_TRAJ_RESET=0"
  fi
}

phase_a1() {
  run_smoke "$FORK_BIN" gate16_a1_new
  compare_logs a1 "$REF_A1" "$RUNS_DIR/${DATE_TAG}_gate16_a1_new/hmc.log" --tol-force 1e-9 --tol-dh 1e-6 --tol-plaq 1e-8
}

phase_mg() {
  local mgenv="HASEN_GRID_MG_RUNGS=0,1 HASEN_GRID_MG_HEATBATH_RUNGS=0,1 GRID_MG_BLOCK2=2.2.1.3 MPI_GEOM=1.1.2.2"
  run_smoke "$FORK_BIN" gate16_mg_new $mgenv $(cadence_a "$FORK_BIN")
  run_smoke "$REF_BIN" gate16_mg_ref $mgenv $(cadence_a "$REF_BIN")
  compare_logs mg "$RUNS_DIR/${DATE_TAG}_gate16_mg_ref/hmc.log" "$RUNS_DIR/${DATE_TAG}_gate16_mg_new/hmc.log" --tol-force 1e-6 --tol-dh 1e-5 --tol-plaq 1e-8
}

phase_tests() {
  local t args
  for t in test_grid_mg_odd test_fused_clover_force test_fast_import test_cmunu_stencil; do
    case $t in
      test_grid_mg_odd) args="--cfg $CFG --cb both" ;;
      test_cmunu_stencil) args="" ;;
      *) args="--cfg $CFG" ;;
    esac
    say "--- test $t $(date '+%H:%M:%S')"
    SLURM_JOB_ID="$SLURM_JOB_ID" BIN="$INSTALL_BIN/$t" RUN="gate16_$t" bash "$MGRUN" $args > "$RUNS_DIR/${DATE_TAG}_gate16_$t.out" 2>&1
    say "    exit=$?  $(grep -a -m1 'TEST RESULT' "$RUNS_DIR/${DATE_TAG}_gate16_$t/test.log" || echo 'no TEST RESULT line')"
  done
}

say "==== gate16_fork $PHASE  job=$SLURM_JOB_ID  tree $TREE HEAD=$(git -C "$TREE" rev-parse --short HEAD)  bin=$FORK_BIN  ref_bin=${REF_BIN:-none}  ref_a1=${REF_A1:-none}  $(date '+%Y-%m-%d %H:%M:%S %Z')"
case $PHASE in
  a1) phase_a1 ;;
  mg) phase_mg ;;
  tests) phase_tests ;;
  all) phase_a1; phase_mg; phase_tests ;;
  *) die "usage: SLURM_JOB_ID=<id> REF_A1=<reference log> REF_BIN=<reference binary> bash $0 {a1|mg|tests|all}" ;;
esac
say "==== done $(date '+%H:%M:%S'); summary: $SUMMARY"
