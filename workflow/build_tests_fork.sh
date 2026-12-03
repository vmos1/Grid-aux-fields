#!/bin/bash
# Build the four standalone helper tests of production/hasen against this fork's
# Grid build (BUILD, pure Grid, no QUDA), out of source: binaries in
# BUILD/production/hasen/, then copied to INSTALL_BIN. Same flags and checks as
# build_driver_fork.sh; one niced nvcc compile per test (login-node safe).
#   test_grid_mg_odd         production/hasen/src/grid_mg/test_grid_mg_odd.cc
#   test_fused_clover_force  production/hasen/tests/test_fused_clover_force.cc
#   test_cmunu_stencil       production/hasen/tests/test_cmunu_stencil.cc
#   test_fast_import         production/hasen/tests/test_fast_import.cc
# Built only when named in TESTS:
#   test_mg_upstream_ab      production/hasen/src/grid_mg/test_mg_upstream_ab.cc
# Env overrides: TREE, BUILD, INSTALL_BIN, TESTS (space-separated subset), NICE, OUTDIR.

HERE=$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)
source "$HERE/paths.sh"
source "$MACHINE_ENV"
set -e

GRID_CONFIG=$BUILD/grid-config
HB=$TREE/production/hasen
OUTDIR=${OUTDIR:-$BUILD/production/hasen}
NICE=${NICE:-10}
TESTS=${TESTS:-"test_grid_mg_odd test_fused_clover_force test_cmunu_stencil test_fast_import"}

[ -x "$GRID_CONFIG" ] || { echo "ERROR: $GRID_CONFIG missing." >&2; exit 1; }
[ -f "$BUILD/Grid/libGrid.a" ] || { echo "ERROR: libGrid.a missing." >&2; exit 1; }

CXX=$("$GRID_CONFIG" --cxx)
CXXFLAGS="-I$HB -I$HB/src -I$TREE -I$BUILD/Grid $("$GRID_CONFIG" --cxxflags)"
LDFLAGS="$("$GRID_CONFIG" --ldflags) -L$BUILD/Grid"
# -lcusolver: the multigrid headers (src/grid_mg/grid_mg_hierarchy.h, which every multigrid test
# includes) reach the dense coarsest level, which inverts its big leaves with cuSOLVER's blocked
# LU (Grid/algorithms/blas/BatchedInverse.h, inverseLU). grid-config --libs has no cuSOLVER.
LIBS="$("$GRID_CONFIG" --libs) -lcusolver"
mkdir -p "$OUTDIR" "$INSTALL_BIN"

src_of() {
  case "$1" in
    test_grid_mg_odd|test_mg_upstream_ab) echo "$HB/src/grid_mg/$1.cc" ;;
    test_fused_clover_force|test_cmunu_stencil|test_fast_import) echo "$HB/tests/$1.cc" ;;
    *) echo "ERROR: unknown test $1" >&2; exit 2 ;;
  esac
}

# A timing test is linked as the HMC driver is (build_driver_fork.sh): without the HDF5
# libraries, whose libquadmath makes every printf of the process 1.7x slower.
LIBS_NOHDF5=$(printf '%s\n' $LIBS | grep -v -x -e '-lhdf5_cpp' -e '-lhdf5' | tr '\n' ' ')
timing_test() { [ "$1" = test_mg_upstream_ab ]; }

for t in $TESTS; do
  SRC=$(src_of "$t")
  BIN=$OUTDIR/$t
  echo "=== $t  ($(date '+%H:%M:%S'))"
  if timing_test "$t"; then TLIBS=$LIBS_NOHDF5; else TLIBS=$LIBS; fi
  nice -n "$NICE" $CXX $CXXFLAGS -MD -MF "$BIN.d" -o "$BIN" "$SRC" $LDFLAGS $TLIBS
  LDD_OUT=$(ldd "$BIN" 2>&1)
  if echo "$LDD_OUT" | grep -qi quda; then echo "ERROR: QUDA linked in $t" >&2; exit 1; fi
  if echo "$LDD_OUT" | grep -q 'not found'; then echo "ERROR: unresolved libraries in $t" >&2; echo "$LDD_OUT" | grep 'not found' >&2; exit 1; fi
  if timing_test "$t" && echo "$LDD_OUT" | grep -q -E 'libquadmath|libhdf5'; then
    echo "ERROR: timing test $t loads HDF5 or libquadmath" >&2; exit 1
  fi
  cp -p "$BIN" "$INSTALL_BIN/"
  echo "OK: $BIN (no QUDA, 0 not found), installed to $INSTALL_BIN"
done
