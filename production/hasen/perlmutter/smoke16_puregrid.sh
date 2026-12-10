#!/bin/bash
# =============================================================================
# smoke16_puregrid.sh -- ONE 16^3x48 HMC trajectory (more with SMOKE_N_TRAJ) of the
# compact-Schur driver (production/hasen/gen_qcd_hasenbusch_tune_compact_schur.cc), run
# inside an EXISTING allocation. This script never allocates and never submits.
#
# Purpose: run two driver binaries (e.g. built on two Grid versions) with
# IDENTICAL settings, then compare per-monomial forces, dH and the
# plaquette. Every physics, tolerance and seed value below is fixed in this script.
# Inputs: BIN and RUN (required); optional BASE, CFG_16, ENV_SCRIPT, RUNS_DIR, MPI_GEOM,
# GRID_EXTRA_ARGS, SRUN_EXTRA, the MPICH_* overrides of section 7, the HASEN_GRID_* and
# GRID_MG_* solver switches, STRANGE_EVEN, and the layout and checkpoint inputs below.
# The ENV line records them.
#
# Usage (one line each):
#   SLURM_JOB_ID=<id> BIN=<binary> RUN=<name> bash smoke16_puregrid.sh
# e.g. two builds of the driver:
#   SLURM_JOB_ID=<id> BIN=<build A>/gen_qcd_hasenbusch_tune_compact_schur_fork RUN=smoke16_a bash smoke16_puregrid.sh
#   SLURM_JOB_ID=<id> BIN=<build B>/gen_qcd_hasenbusch_tune_compact_schur_fork RUN=smoke16_b bash smoke16_puregrid.sh
#
# Output: runs/<YYYY_M_D>_<RUN>/hmc.log (unpadded date). Line 1 is the ENV
# provenance line: that line, not this script, is the ground truth for what ran.
#
# Starting configuration. The driver has NO hot or tepid start. Without
# IMPORT_CFG (and without CKPT_RESUME_TRAJ) it prints "No IMPORT_CFG -- cold
# start." and calls SU<Nc>::ColdConfiguration (unit links; driver source, gauge
# field block). A cold start with the default STOUT_NSMEAR=1 gives NaN smeared
# links and -nan solves. So this smoke imports the thermalized 16^3 ensemble
# config, as every 16^3 run of this driver does; the import also exercises the
# ILDG reader (its found_ildgLFN check).
#
# Seed. HMC_SEED_OFFSET=k shifts the fixed seeds {11..15} (serial RNG) and
# {16..20} (parallel RNG) by k (driver source, RNG block). With Grid's RNG_SITMO
# (Config.h), which enables RNG_FAST_DISCARD, each site's generator is the master
# engine skipped by its GLOBAL index (Grid/lattice/Lattice_rng.h, SeedFixedIntegers).
# The same seed therefore gives bit-identical momenta, pseudofermion noise and
# Metropolis random number in two binaries built with the same RNG, and would even
# across decompositions. Two Grid versions can still differ in the arithmetic after
# the draws (e.g. the GPU sum reduction), so agreement between them is to roundoff,
# not bitwise.
#
# Layout overrides (for integrator-level tests; unset = the frozen recipe below). Read in
# section 1, BEFORE the section-3 scrub, applied in section 5; same names and rules as the
# custom profile of traj48_puregrid.sh (its header):
#   legacy family: CUSTOM_STRANGE_LEVEL=middle, CUSTOM_STRANGE_INNER_MULT,
#                  CUSTOM_TAIL_LEVEL (outer|inner|middle), CUSTOM_STRANGE_RUNGS,
#                  DIAG_GAUGE_INNER_MULT (1..4)
#   level family:  CUSTOM_LEVEL_LIGHT/STRANGE/TAIL/GAUGE (0..3, all four required),
#                  CUSTOM_LEVEL_MULT_1/2/3 (>= 1, default 1), CUSTOM_STRANGE_RUNGS;
#                  the legacy driver knobs are then NOT exported (the driver refuses
#                  both families) and $BIN must contain the HASEN_LEVEL_* names.
# Exactly one family per run. The ENV line records the resolved knobs (STRANGE_LEVEL,
# STRANGE_INNER_MULT, STRANGE_RUNGS, LEVEL_* fields appended at its end).
#
# Checkpoint inputs (for a checkpoint write and read-back test, e.g. of a new Grid base;
# unset = the frozen recipe: one trajectory, no checkpoint). Read in
# section 1, BEFORE the section-3 scrub clears CKPT_*, applied in section 5:
#   SMOKE_N_TRAJ=<n>            trajectories (default 1)
#   SMOKE_CKPT_DIR=<dir>        an existing folder: the driver's checkpointer saves
#                               ckpoint_lat.<n> and ckpoint_rng.<n> there after every
#                               trajectory (CKPT_DIR, CKPT_INTERVAL=1)
#   SMOKE_CKPT_RESUME_TRAJ=<n>  resume from <dir>/ckpoint_lat.<n> and ckpoint_rng.<n>
#                               (CKPT_RESUME_TRAJ): the gauge field and both RNG states come
#                               from the files, IMPORT_CFG and the seed are not used. Needs
#                               SMOKE_CKPT_DIR. The run saves into the same folder, so give a
#                               resumed run its own folder holding links to the two files.
# The ENV line records them (N_TRAJ, and CKPT_DIR, CKPT_RESUME_TRAJ appended at its end).
#
# Estimated wall time, with the multigrid on rungs 0 and 1 (HASEN_GRID_MG_RUNGS=0,1,
# HASEN_GRID_MG_HEATBATH_RUNGS=0,1, MPI_GEOM=1.1.2.2): about 39 s per trajectory on
# 4 GPUs, plus startup. The default routes (CG on every rung) are not timed here.
# Timeout is 60 min.
# =============================================================================
set -o pipefail

# BASE: the workspace holding data/ (and runs/ unless RUNS_DIR is set). Default: the folder that
# holds this repository; set BASE when the repository is a worktree outside the workspace.
HERE=$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)
REPO=$(cd "$HERE/../../.." && pwd)
BASE=${BASE:-$(cd "$REPO/.." && pwd)}

die() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }
USAGE="usage: SLURM_JOB_ID=<id> BIN=<binary> RUN=<name> bash $0"

# ---- 1. Inputs ---------------------------------------------------------------
[ -n "${SLURM_JOB_ID:-}" ] || die "SLURM_JOB_ID is not set (the id of an existing allocation). $USAGE"
[[ "$SLURM_JOB_ID" =~ ^[0-9]+$ ]] || die "SLURM_JOB_ID must be a numeric job id, got '$SLURM_JOB_ID'"
[ -n "${BIN:-}" ] || die "BIN is not set (path to the driver binary). $USAGE"
[ -n "${RUN:-}" ] || die "RUN is not set (run name, becomes runs/<date>_<RUN>). $USAGE"
[[ "$RUN" =~ ^[A-Za-z0-9._-]+$ ]] || die "RUN may contain only letters, digits, '.', '_' and '-', got '$RUN'"
{ [ -f "$BIN" ] && [ -x "$BIN" ]; } || die "BIN is not an executable file: $BIN"
BIN=$(readlink -f "$BIN")
# Layout overrides (header): read here, before the section-3 scrub, applied in section 5.
L_STRANGE_LEVEL=${CUSTOM_STRANGE_LEVEL:-} L_STRANGE_MULT=${CUSTOM_STRANGE_INNER_MULT:-} L_TAIL_LEVEL=${CUSTOM_TAIL_LEVEL:-}
L_STRANGE_RUNGS=${CUSTOM_STRANGE_RUNGS:-} L_GAUGE_MULT=${DIAG_GAUGE_INNER_MULT:-}
L_LIGHT=${CUSTOM_LEVEL_LIGHT:-} L_STRANGE=${CUSTOM_LEVEL_STRANGE:-} L_TAIL=${CUSTOM_LEVEL_TAIL:-} L_GAUGE=${CUSTOM_LEVEL_GAUGE:-}
L_MULT1=${CUSTOM_LEVEL_MULT_1:-} L_MULT2=${CUSTOM_LEVEL_MULT_2:-} L_MULT3=${CUSTOM_LEVEL_MULT_3:-}
LEVEL_FAMILY=no
[ -z "$L_LIGHT$L_STRANGE$L_TAIL$L_GAUGE$L_MULT1$L_MULT2$L_MULT3" ] || LEVEL_FAMILY=yes
LEGACY_FAMILY=no
[ -z "$L_STRANGE_LEVEL$L_STRANGE_MULT$L_TAIL_LEVEL$L_GAUGE_MULT" ] || LEGACY_FAMILY=yes
[ "$LEVEL_FAMILY" = no ] || [ "$LEGACY_FAMILY" = no ] || die "CUSTOM_LEVEL_* and CUSTOM_STRANGE_LEVEL / CUSTOM_STRANGE_INNER_MULT / CUSTOM_TAIL_LEVEL / DIAG_GAUGE_INNER_MULT are two layout families; give exactly one"
# Checkpoint inputs (header): read here, before the section-3 scrub, applied in section 5.
S_N_TRAJ=${SMOKE_N_TRAJ:-1} S_CKPT_DIR=${SMOKE_CKPT_DIR:-} S_CKPT_RESUME=${SMOKE_CKPT_RESUME_TRAJ:-}
[[ "$S_N_TRAJ" =~ ^[1-9][0-9]*$ ]] || die "SMOKE_N_TRAJ must be a positive integer, got '$S_N_TRAJ'"
if [ -n "$S_CKPT_DIR" ]; then
  [ -d "$S_CKPT_DIR" ] || die "SMOKE_CKPT_DIR is not an existing folder: $S_CKPT_DIR"
  S_CKPT_DIR=$(readlink -f "$S_CKPT_DIR")
fi
if [ -n "$S_CKPT_RESUME" ]; then
  [[ "$S_CKPT_RESUME" =~ ^[0-9]+$ ]] || die "SMOKE_CKPT_RESUME_TRAJ must be a trajectory number, got '$S_CKPT_RESUME'"
  [ -n "$S_CKPT_DIR" ] || die "SMOKE_CKPT_RESUME_TRAJ needs SMOKE_CKPT_DIR"
  for f in ckpoint_lat ckpoint_rng; do
    [ -e "$S_CKPT_DIR/$f.$S_CKPT_RESUME" ] || die "resume file missing: $S_CKPT_DIR/$f.$S_CKPT_RESUME"
  done
fi

# The allocation must already exist; this script only attaches srun steps to it.
# (squeue is read-only.)
JOB_STATE=$(squeue -h -j "$SLURM_JOB_ID" -o %T 2>/dev/null | head -1)
[ "$JOB_STATE" = RUNNING ] || die "allocation $SLURM_JOB_ID is not RUNNING (state: '${JOB_STATE:-not found}'). This script never allocates."

# ---- 2. Environment + loader check -------------------------------------------
# machines/perlmutter.sh pins cray-mpich 9.0.1 + cudatoolkit 12.9 and sets
# LD_LIBRARY_PATH from CRAY_LD_LIBRARY_PATH plus the MPFR lib. Without it the
# binary dies with libcudart.so.13 / libmpfr.so.4, exit 127.
# shellcheck source=/dev/null
ENV_SCRIPT=${ENV_SCRIPT:-$REPO/machines/perlmutter.sh}
source "$ENV_SCRIPT" || die "sourcing $ENV_SCRIPT failed"
set -u

LDD_OUT=$(ldd "$BIN" 2>&1) || die "ldd failed on $BIN: $LDD_OUT"
N_NOTFOUND=$(printf '%s\n' "$LDD_OUT" | grep -c 'not found' || true)
if [ "$N_NOTFOUND" -ne 0 ]; then
  printf '%s\n' "$LDD_OUT" | grep 'not found' >&2
  die "ldd reports $N_NOTFOUND unresolved librar(y/ies) for $BIN (see the loader notes in machines/perlmutter.sh)"
fi

# ---- 3. Clear every knob this smoke does not set -----------------------------
# A stray variable from the caller's shell would silently change the run.
# Families cleared:
#   HASEN_*                                driver knobs (ladder, levels, rung routes)
#   FORCES_*                               FORCES_ONLY mode (NOT used here)
#   CKPT_*                                 checkpointer (off unless SMOKE_CKPT_DIR, header)
#   WCF_*                                  log-det action switches, so their defaults apply
#                                          (WCF_LOGDET_GPU and WCF_LOGDET_DERIV_GPU ON under
#                                          CUDA, WCF_BUFFERS_TRANSIENT off)
#   INTEGRATOR_VERBOSE_MEM                 MemoryManager::Print gate (Integrator.h)
#   NO_METROP, IMPORT_CFG                  reset, then set below as needed
#   STRANGE_EVEN is KEPT: a driver option (even-parity strange pseudofermion, paired
#   automatically with the odd-block log-det that det S_ee needs); the caller sets it.
while read -r v; do
  unset "$v"
done < <(compgen -e | grep -E '^(HASEN_|FORCES_|CKPT_|WCF_|INTEGRATOR_VERBOSE_MEM$|NO_METROP$|IMPORT_CFG$)' | grep -v -E '^(HASEN_GRID_|GRID_MG_)')
# Kept on purpose (not scrubbed): every HASEN_GRID_* switch of the rung solvers and
# GRID_MG_*, the multigrid tunables. HASEN_GRID_MG_RUNGS, HASEN_GRID_MG_HEATBATH_RUNGS,
# HASEN_GRID_MIXED_CG_RUNGS and HASEN_GRID_MIXED_CG_HEATBATH_RUNGS select the routes; the
# driver parses each strictly and exits on a bad or conflicting list. Unset = the plain-CG
# default binary behaviour; the ENV line below records them.
# ---- production defaults: every validated speed-up ON unless the caller says
# otherwise; override with VAR=0 (a bit-identity check against a run made without these
# switches sets all seven to 0). A binary that predates a switch runs without it, with a
# warning.
for v in HASEN_GRID_FUSED_CLOVER_FORCE HASEN_GRID_DEVICE_CB HASEN_GRID_BATCH_SMEAR HASEN_GRID_IMPORT_SKIP HASEN_GRID_SHARE_FIELDSTRENGTH HASEN_GRID_GPU_CLOVER_INV HASEN_GRID_CLOVER_STENCIL; do
  if [ -z "${!v:-}" ]; then
    if [ "$(grep -c -a -F "$v" "$BIN" || true)" -gt 0 ]; then
      export "$v=1"
    else
      echo "WARNING: $BIN predates $v: running without it" >&2
    fi
  fi
done

# ---- 4. Physics (16^3x48 cl3 ensemble) ---------------------------------------
# Every value is exported even where it equals a compiled default, so neither
# binary's params.h nor a future source default can differ between the two runs.
export LATT=16.16.16.48                                   # params.h lattice_size()
export IMPORT_CFG=${CFG_16:-$BASE/data/cl3_16_48_b6p1_m0p2450_a_cfg_11100.lime}   # 16^3 recipes; ILDG, 113 MB
[ -f "$IMPORT_CFG" ] || die "starting configuration not found: $IMPORT_CFG"
export BETA=6.1                                           # params.h
export CSW=1.24930970916466                               # params.h
# U0, the mean-field u0 of the Luscher-Weisz rectangle coefficient -beta/(20 u0^2): the
# driver's own default is 1.0 (tree level), so the ensemble's value is always set.
# cl3 16^3 b6.1 value:
export U0=0.832605301399891
export MASS_LIGHT=-0.245                                  # params.h; must equal ladder[0]
# MASS_STRANGE: -0.2050, not params.h's -0.2450; the same strange mass as
# forces16_puregrid.sh, so the 16^3 runs stay comparable.
export MASS_STRANGE=-0.2050
export STOUT_RHO=0.125 STOUT_NSMEAR=1                     # params.h; ensemble metadata
# Strange RHMC bounds: the driver defaults, as used by every 16^3 run
# (the 48^3 launchers set their own).
export RAT_LO=1e-4 RAT_HI=100 RAT_DEGREE=20

# ---- 5. Hasenbusch ladder + integrator ----------------------------------------
# HASEN_LADDER format (driver source): comma-separated, no spaces needed,
# STRICTLY increasing light->heavy, >= 2 masses, first = MASS_LIGHT, last = the
# bare-det tail mass (no Pauli-Villars). Unset = single-level baseline (one Schur
# monomial + LogDet, no ratio rungs). This 3-mass ladder gives 2 ratio rungs
# (PF0, PF1) + a tail at -0.10, so the ratio action (TwoFlavourSchurCloverRatioAction)
# is exercised too.
export HASEN_LADDER=-0.245,-0.20,-0.10
export INTEGRATOR=ForceGradient                           # as in production
# Level layout. With no override (the recipe): HASEN_TAIL_LEVEL=outer (the driver default,
# exported to pin it), 2-level integrator (fermions / gauge) with HASEN_STRANGE_LEVEL
# unset (cleared above), GAUGE_INNER_MULT=2 (driver default, the production value). The
# header's overrides change only what they name; with the level family nothing legacy is
# exported, because the driver refuses a run that carries both families.
LEVEL_MULT_TAG=none
if [ "$LEVEL_FAMILY" = yes ]; then
  unset GAUGE_INNER_MULT                                  # not scrubbed in section 3; a caller's value would trip the driver's both-families check
  [ "$(grep -c -a -F HASEN_LEVEL_LIGHT "$BIN" || true)" -gt 0 ] || die "$BIN does not contain HASEN_LEVEL_LIGHT: a binary without the level assignment would silently ignore CUSTOM_LEVEL_*"
  for g in LIGHT STRANGE TAIL GAUGE; do
    v=L_$g
    [[ "${!v}" =~ ^[0-3]$ ]] || die "CUSTOM_LEVEL_$g must be 0..3 (all four of CUSTOM_LEVEL_LIGHT/STRANGE/TAIL/GAUGE are required), got '${!v}'"
    export "HASEN_LEVEL_$g=${!v}"
  done
  for l in 1 2 3; do
    v=L_MULT$l
    [ -z "${!v}" ] || [[ "${!v}" =~ ^[1-9][0-9]*$ ]] || die "CUSTOM_LEVEL_MULT_$l must be a positive integer, got '${!v}'"
    [ -z "${!v}" ] || export "HASEN_LEVEL_MULT_$l=${!v}"
  done
  LEVEL_MULT_TAG=${L_MULT1:-1},${L_MULT2:-1},${L_MULT3:-1}
else
  export HASEN_TAIL_LEVEL=${L_TAIL_LEVEL:-outer}
  [[ "$HASEN_TAIL_LEVEL" =~ ^(outer|inner|middle)$ ]] || die "CUSTOM_TAIL_LEVEL must be outer|inner|middle, got '$HASEN_TAIL_LEVEL'"
  if [ -n "$L_STRANGE_LEVEL" ]; then
    [ "$L_STRANGE_LEVEL" = middle ] || die "CUSTOM_STRANGE_LEVEL must be 'middle' or unset, got '$L_STRANGE_LEVEL'"
    export HASEN_STRANGE_LEVEL=middle
    export HASEN_STRANGE_INNER_MULT=${L_STRANGE_MULT:-1}
    [[ "$HASEN_STRANGE_INNER_MULT" =~ ^[1-9][0-9]*$ ]] || die "CUSTOM_STRANGE_INNER_MULT must be a positive integer, got '$HASEN_STRANGE_INNER_MULT'"
  else
    [ -z "$L_STRANGE_MULT" ] || die "CUSTOM_STRANGE_INNER_MULT needs CUSTOM_STRANGE_LEVEL=middle"
    [ -z "$L_STRANGE_RUNGS" ] || die "CUSTOM_STRANGE_RUNGS needs CUSTOM_STRANGE_LEVEL=middle or the CUSTOM_LEVEL_* family"
  fi
  export GAUGE_INNER_MULT=${L_GAUGE_MULT:-2}
  [[ "$GAUGE_INNER_MULT" =~ ^[1-4]$ ]] || die "DIAG_GAUGE_INNER_MULT must be 1..4, got '$GAUGE_INNER_MULT'"
fi
[ -z "$L_STRANGE_RUNGS" ] || export HASEN_STRANGE_RUNGS=$L_STRANGE_RUNGS
# TRAJL is MANDATORY: the driver exits "FATAL: TRAJL is not set" before the
# config load. The 16^3 recipe uses sqrt(2)/4:
export TRAJL=0.35355339059327379
# MDSTEPS=4 outer steps per trajectory, the 16^3 recipe (forces16_puregrid.sh too).
export MDSTEPS=4
export N_TRAJ=$S_N_TRAJ                                   # 1 unless SMOKE_N_TRAJ (header)
# Checkpointer (header, "Checkpoint inputs"): off unless SMOKE_CKPT_DIR is given.
if [ -n "$S_CKPT_DIR" ]; then
  export CKPT_DIR=$S_CKPT_DIR CKPT_INTERVAL=1
  [ -z "$S_CKPT_RESUME" ] || export CKPT_RESUME_TRAJ=$S_CKPT_RESUME
fi
# Metropolis ON: NO_METROP stays unset -> NoMetropolisUntil=0 (driver HMC block).
# NOTE: on a REJECT the "Plaquette: [ 1 ]" line is the START config, not the
# post-MD one; dH ("Total H after trajectory ... dH =") is printed either way.

# ---- 6. Seed + tolerances -----------------------------------------------------
# Seed offset 200, also forces16_puregrid.sh's default, so a FORCES_STIFFNESS pass there
# draws the same momenta and heatbath noise as this trajectory.
export HMC_SEED_OFFSET=200
# Production tolerances: 1e-11 force / 1e-12 action / 1e-9 strange multishift.
# Driver defaults are 1e-6 deriv / 1e-8 action / 1e-8 strange, so all three are set.
export TUNE_CG_TOL_DERIV=1e-11
export TUNE_CG_TOL_ACTION=1e-12
export TUNE_CG_TOL_STRANGE=1e-9

# ---- 7. MPI / comms / threads -------------------------------------------------
# Comms flags: --comms-overlap with --shm-mpi 0, never --comms-sequential
# --shm-mpi 1 (those inflate Grid's clover solve 5.16x). MPICH GPU IPC + GPU-direct
# RDMA ON by default: 9-35% faster per force piece, forces identical. Hangs with them
# on come from per-task CUDA_VISIBLE_DEVICES without --gpu-bind=none; the select_gpu
# wrapper (section 9) sets the device per rank under --gpu-bind=none instead.
# Caller-overridable (=0). On one
# node with --shm-mpi 0 the halo goes through Grid's own nvlink shm, so these mostly
# affect Cshift and the MG coarse halos here.
export SLURM_CPU_BIND=cores
export MPICH_GPU_SUPPORT_ENABLED=1
export MPICH_GPU_IPC_ENABLED=${MPICH_GPU_IPC_ENABLED:-1} MPICH_RDMA_ENABLED_CUDA=${MPICH_RDMA_ENABLED_CUDA:-1}
export MPICH_GPU_EAGER_REGISTER_HOST_MEM=${MPICH_GPU_EAGER_REGISTER_HOST_MEM:-0} MPICH_GPU_NO_ASYNC_MEMCPY=${MPICH_GPU_NO_ASYNC_MEMCPY:-0}
export MPICH_OFI_NIC_POLICY=GPU                           # NIC nearest each rank's GPU (default BLOCK cut halo bandwidth); inert on 1 node
export OMP_NUM_THREADS=8
# Decomposition: 4 ranks split T (--mpi 1.1.1.4) by default; local volume 16.16.16.12.
# MPI_GEOM is overridable (4 ranks in every case): the Grid-MG runs need 1.1.2.2, because
# 1.1.1.4 leaves a level-1 coarse T extent of 3 that the fp32 SIMD layout cannot split
# (test_grid_mg_odd.cc header). Runs to be compared must share the same MPI_GEOM.
MPI_GEOM=${MPI_GEOM:-1.1.1.4}
NTASKS=4
# No --device-mem: the cap leaves device room for the MG's PaddedCell raw allocations,
# which matters at 48^3, not here; Grid's default cache is used, and the cache size
# does not change arithmetic.
GRID_ARGS=(--grid "$LATT" --mpi "$MPI_GEOM" --accelerator-threads 8 --shm 2048 --shm-mpi 0 --comms-overlap)
# GRID_EXTRA_ARGS (optional, unset = none, the recipe above unchanged): Grid flags appended as
# given, word-split, e.g. "--log Error,Warning,Message,Performance" to see GridLogPerformance
# lines. Logging flags change what is printed, not the arithmetic. Recorded in the ENV line.
read -r -a GRID_EXTRA_WORDS <<< "${GRID_EXTRA_ARGS:-}"
GRID_ARGS+=("${GRID_EXTRA_WORDS[@]}")

# ---- 8. Run directory (refuse to overwrite) -----------------------------------
DATE_TAG=$(date +%Y_%-m_%-d)                              # unpadded month and day
RUNS_DIR=${RUNS_DIR:-$BASE/runs}
RUN_DIR=$RUNS_DIR/${DATE_TAG}_${RUN}
[ -e "$RUN_DIR" ] && die "run directory already exists, refusing to overwrite: $RUN_DIR"
mkdir "$RUN_DIR" || die "cannot create $RUN_DIR"
LOG=$RUN_DIR/hmc.log

# ---- 9. select_gpu wrapper + srun step shape ----------------------------------
# 1:1 local rank -> GPU + NUMA domain. It needs --gpu-bind=none: --gpu-bind=closest
# breaks CUDA IPC and hangs. --cpus-per-task=32 with
# --cpu-bind=cores puts local rank i on NUMA domain i (4 tasks own the node).
SELECT_GPU=$RUN_DIR/select_gpu
printf '%s\n' \
  '#!/bin/bash' \
  '# 1:1 local rank -> GPU + NUMA binding' \
  'export GPU=$SLURM_LOCALID' \
  'export NUMA=$SLURM_LOCALID' \
  'export CUDA_VISIBLE_DEVICES=$GPU' \
  'exec numactl -m $NUMA -N $NUMA "$@"' > "$SELECT_GPU"
chmod +x "$SELECT_GPU"

# --export=ALL passes this whole environment to every rank (an --export without
# ALL strips it: the ~10 s exit-1 "shell variable" failure).
# SRUN_EXTRA (optional, space-separated) is appended verbatim, e.g. SRUN_EXTRA=--overlap
# when another step (a library build) already holds the node's cores and GPUs.
SRUN=(srun --jobid="$SLURM_JOB_ID" -N 1 -n "$NTASKS" --ntasks-per-node=4
      --gpus-per-task=1 --cpus-per-task=32 --cpu-bind=cores --gpu-bind=none
      --export=ALL --chdir="$RUN_DIR" ${SRUN_EXTRA:+$SRUN_EXTRA})

# ---- 10. Gated NUMA binding ---------------------------------------------------
# HARD GATE, not a print: a mis-bound rank makes select_gpu abort, so a check
# that only printed the binding would let such a run start and die. This
# runs exactly what select_gpu will run on every rank (numactl -m i -N i), the
# 4-rank form of `numactl -m 0 -N 0 true || exit 1`.
if ! "${SRUN[@]}" "$SELECT_GPU" true; then
  die "NUMA gate failed: a local rank cannot bind its own NUMA domain; select_gpu would fail. Nothing was run (rundir $RUN_DIR)."
fi
"${SRUN[@]}" --label "$SELECT_GPU" numactl --show 2>&1 | grep -E 'nodebind' > "$RUN_DIR/numa_binding.txt"

# ---- 11. Provenance: ENV line = line 1 of the log -----------------------------
BIN_SHA256=$(sha256sum "$BIN" | cut -d' ' -f1)
# Grid embeds its configure-time GITHASH ("<sha>: (<refs>) [uncommited changes]")
# via Grid/util/version.cc; Grid_init prints it too ("Current Grid git commit hash=").
GRID_HASH_LINE=$(strings -a "$BIN" | grep -m1 -E '^[0-9a-f]{40}: ' || true)
GRID_SHA=${GRID_HASH_LINE:0:40}
GRID_SHA=${GRID_SHA:-unknown}
case "$GRID_HASH_LINE" in *uncommit*) GRID_DIRTY=yes ;; *) GRID_DIRTY=no ;; esac

printf 'ENV SMOKE16_PUREGRID RUN=%s JOBID=%s BIN=%s BIN_SHA256=%s GRID_SHA=%s GRID_DIRTY=%s LATT=%s MPI=%s NTASKS=%s IMPORT_CFG=%s SEED=%s N_TRAJ=%s MDSTEPS=%s TRAJL=%s INTEGRATOR=%s GAUGE_INNER_MULT=%s LADDER=%s TAIL_LEVEL=%s MASS_LIGHT=%s MASS_STRANGE=%s CSW=%s BETA=%s U0=%s STOUT_RHO=%s STOUT_NSMEAR=%s RAT=%s/%s/%s TOL_DRV=%s TOL_ACT=%s TOL_STRANGE=%s METROP=on MPICH_IPC=%s MPICH_RDMA=%s GRID_MG_RUNGS=%s GRID_MG_HB=%s GRID_MIXED=%s GRID_MIXED_HB=%s GRID_MG_ENV="%s" GRID_FLAGS="%s" STRANGE_LEVEL=%s STRANGE_INNER_MULT=%s STRANGE_RUNGS=%s LEVEL_LIGHT=%s LEVEL_STRANGE=%s LEVEL_TAIL=%s LEVEL_GAUGE=%s LEVEL_MULT=%s CKPT_DIR=%s CKPT_RESUME_TRAJ=%s\n' \
  "$RUN" "$SLURM_JOB_ID" "$(basename "$BIN")" "$BIN_SHA256" "$GRID_SHA" "$GRID_DIRTY" \
  "$LATT" "$MPI_GEOM" "$NTASKS" "$(basename "$IMPORT_CFG")" "$HMC_SEED_OFFSET" "$N_TRAJ" \
  "$MDSTEPS" "$TRAJL" "$INTEGRATOR" "${GAUGE_INNER_MULT:-none}" "$HASEN_LADDER" "${HASEN_TAIL_LEVEL:-none}" \
  "$MASS_LIGHT" "$MASS_STRANGE" "$CSW" "$BETA" "$U0" "$STOUT_RHO" "$STOUT_NSMEAR" \
  "$RAT_LO" "$RAT_HI" "$RAT_DEGREE" "$TUNE_CG_TOL_DERIV" "$TUNE_CG_TOL_ACTION" \
  "$TUNE_CG_TOL_STRANGE" "$MPICH_GPU_IPC_ENABLED" "$MPICH_RDMA_ENABLED_CUDA" \
  "${HASEN_GRID_MG_RUNGS:-none}" "${HASEN_GRID_MG_HEATBATH_RUNGS:-none}" \
  "${HASEN_GRID_MIXED_CG_RUNGS:-none}" "${HASEN_GRID_MIXED_CG_HEATBATH_RUNGS:-none}" \
  "$(compgen -e | grep -E '^(GRID_MG_|HASEN_GRID_|STRANGE_EVEN$)' | while read -r v; do printf '%s=%s ' "$v" "${!v}"; done)" \
  "${GRID_ARGS[*]}" "${HASEN_STRANGE_LEVEL:-default}" "${HASEN_STRANGE_INNER_MULT:-default}" "${HASEN_STRANGE_RUNGS:-none}" \
  "${HASEN_LEVEL_LIGHT:-none}" "${HASEN_LEVEL_STRANGE:-none}" "${HASEN_LEVEL_TAIL:-none}" "${HASEN_LEVEL_GAUGE:-none}" "$LEVEL_MULT_TAG" \
  "${CKPT_DIR:-none}" "${CKPT_RESUME_TRAJ:-none}" > "$LOG"
{
  printf 'GRID_HASH %s\n' "${GRID_HASH_LINE:-unknown}"
  printf 'BIN_PATH %s\n' "$BIN"
  sed 's/^/NUMA /' "$RUN_DIR/numa_binding.txt"
  printf 'CMD '
  printf '%q ' timeout -k 60s 60m "${SRUN[@]}" "$SELECT_GPU" "$BIN" "${GRID_ARGS[@]}"
  printf '\n'
} >> "$LOG"

# ---- 12. Launch (one trajectory) ----------------------------------------------
# timeout wrapper: every run keeps one; an aborted step can also leave srun hung.
echo "running $(basename "$BIN") -> $LOG"
timeout -k 60s 60m "${SRUN[@]}" "$SELECT_GPU" "$BIN" "${GRID_ARGS[@]}" >> "$LOG" 2>&1
rc=$?
printf 'exit=%s\n' "$rc" >> "$LOG"

# ---- 13. Summary ----------------------------------------------------------------
# First "Plaquette: [ 1 ]" line = thin links, second = smeared links.
# The first [0][k] "Force average" lines are the first force call per level-0
# monomial: same config + same noise, the cleanest cross-binary force point.
# FORCES traj=1 is the per-monomial average over the whole trajectory.
echo "==== $RUN: exit=$rc  log: $LOG"
grep -a -E '^ENV ' "$LOG"
grep -a -E 'Current Grid git commit hash|Initial plaquette|CG tol:|Hasenbusch chain|\[Ladder\]|\[Levels\]|Integrator: ' "$LOG"
grep -a -E '\[0\]\[[0-9]+\] Force average' "$LOG" | head -6
grep -a -E 'Total H before trajectory|Total H after trajectory|exp\(-dH\)|Metropolis_test|Total time for trajectory|Plaquette: \[|FORCES traj=' "$LOG"
echo "log: $LOG"
exit "$rc"
