#!/usr/bin/env bash
# Perlmutter (NERSC) -- A100 GPU stack: PrgEnv-gnu, cray-mpich 9.0.1, CUDA 12.9.
#
# Sourced by the build scripts in workflow/ (MACHINE_ENV in workflow/paths.sh) and by the
# run launchers (ENV_SCRIPT), at build time and on compute nodes.
#
# GMP: complete in /usr (auto-detected by Grid configure, no flag needed).
# MPFR: Grid's RHMC Remez requires it. No dev header in /usr on Perlmutter;
#       complete copy (header + libmpfr.so.4) lives in the Cray PE gcc tree.

export CRAY_ACCEL_TARGET=nvidia80

module load PrgEnv-gnu
# Pin cray-mpich. The PE default (PrgEnv-gnu 8.7.0, cpe 26.03) loads cray-mpich 9.1.0;
# the binaries built here link the 9.0.1 soname (libmpi_gnu_123.so.12), so 9.0.1 is held.
module swap cray-mpich cray-mpich/9.0.1
module load cudatoolkit/12.9
module load craype-accel-nvidia80

# ---------------------------------------------------------------------------
# CRITICAL: make the RUNTIME loader honour the modules above.
#
# Cray modules only populate CRAY_LD_LIBRARY_PATH.  The dynamic loader reads
# LD_LIBRARY_PATH, so without this line the module choice above has NO effect
# at run time and the system symlink farm /opt/cray/pe/lib64 (which IS on the
# default linker path) wins instead.
#
# The farm follows the PE default per library and can mix releases, e.g.
#   /opt/cray/pe/lib64/libmpi_gnu_123.so.12 -> cray-mpich 9.0.1   (CUDA 12)
#   /opt/cray/pe/lib64/libmpi_gtl_cuda.so.0 -> cray-mpich 9.1.0   (CUDA 13)
# The GTL name carries no version, so it follows the newest default.
# Result: the binary loads the 9.0.1 MPI lib but the 9.1.0 GPU transport, whose
# NEEDED libcudart.so.13 cannot resolve under cudatoolkit/12.9 ->
#   "error while loading shared libraries: libcudart.so.13" on EVERY rank,
#   exit 127, ~10 s after launch.
# Note the binary does NOT need libcudart.so.13 directly -- it needs
# libcudart.so.12; the .13 demand is transitive through that symlink.
#
# Verify after any PE change with:
#   ldd <binary> | grep -E 'gtl|cudart|not found'         # want 0 "not found"
#
# `module swap` ALONE is not enough: it changes CRAY_LD_LIBRARY_PATH only, which
# the loader never reads, so the symlink farm still supplies the GTL library.
# ---------------------------------------------------------------------------
export LD_LIBRARY_PATH="${CRAY_LD_LIBRARY_PATH:-}:${LD_LIBRARY_PATH:-}"

export GRID_MPFR_PREFIX=/opt/cray/pe/gcc/mpfr/3.1.4
export LD_LIBRARY_PATH="${GRID_MPFR_PREFIX}/lib:${LD_LIBRARY_PATH:-}"

# Cluster-specific dependency paths. The default LIME install is readable by m4599
# members only; anyone else sets CLIME_ROOT to their own c-lime install first.
export CLIME_ROOT=${CLIME_ROOT:-/global/cfs/cdirs/m4599/Users/vayyar/grid_qcd/lime-install}
export CUDA_ARCH=sm_80

# Python: the repo's own uv environment (pyproject.toml + uv.lock at the repo root), not the
# system python3 (3.6). Run scripts as `uv run python <script>` from the repo root. All uv state
# lives on $PSCRATCH: Python + environment are ~8k files and the m4599 CFS inode quota is full. After a
# scratch purge, `uv sync` in the repo root rebuilds it from uv.lock. machines/perlmutter.md.
export PATH="$HOME/.local/bin:$PATH"
export UV_CACHE_DIR="$PSCRATCH/uv/cache"
export UV_PYTHON_INSTALL_DIR="$PSCRATCH/uv/python"
export UV_PROJECT_ENVIRONMENT="$PSCRATCH/uv/venvs/grid-lqcd-workflow"

# HDF5: workflow/build_grid_fork.sh configures libGrid with Grid's Hdf5IO when this prefix
# exists (it needs the C++ API, present in the serial cray-hdf5 module); programs linked
# with grid-config --libs then load libhdf5 at run time.
module load cray-hdf5/1.14.3.9
export HDF5_PREFIX=/opt/cray/pe/hdf5/1.14.3.9/gnu/12.3
export LD_LIBRARY_PATH="${HDF5_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
