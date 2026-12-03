#!/bin/bash
# Build the four standalone helper tests of production/hasen against this fork's
# Grid build (BUILD, pure Grid, no QUDA), out of source: binaries in
# BUILD/production/hasen/, then copied to INSTALL_BIN. Same flags and checks as
# build_driver_fork.sh; one niced nvcc compile per test (login-node safe).
#   test_grid_mg_odd         production/hasen/src/grid_mg/test_grid_mg_odd.cc
#   test_fused_clover_force  production/hasen/tests/test_fused_clover_force.cc
#   test_cmunu_stencil       production/hasen/tests/test_cmunu_stencil.cc
#   test_fast_import         production/hasen/tests/test_fast_import.cc
# Retired (branch mg-cleanup, 2026-12-03): test_mg_upstream_ab, the side-by-side solve test of
# the deprecated-class and the upstream-class multigrid. The deprecated one was removed, and the
# source with it (src/grid_mg/test_mg_upstream_ab.cc, in git history up to 203d60df); its last
# binary is runs/2026_12_2_mg_upstream_hmc/bin/test_mg_upstream_ab.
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
    test_grid_mg_odd) echo "$HB/src/grid_mg/$1.cc" ;;
    test_fused_clover_force|test_cmunu_stencil|test_fast_import) echo "$HB/tests/$1.cc" ;;
    *) echo "ERROR: unknown test $1" >&2; exit 2 ;;
  esac
}

for t in $TESTS; do
  SRC=$(src_of "$t")
  BIN=$OUTDIR/$t
  echo "=== $t  ($(date '+%H:%M:%S'))"
  nice -n "$NICE" $CXX $CXXFLAGS -MD -MF "$BIN.d" -o "$BIN" "$SRC" $LDFLAGS $LIBS
  LDD_OUT=$(ldd "$BIN" 2>&1)
  if echo "$LDD_OUT" | grep -qi quda; then echo "ERROR: QUDA linked in $t" >&2; exit 1; fi
  if echo "$LDD_OUT" | grep -q 'not found'; then echo "ERROR: unresolved libraries in $t" >&2; echo "$LDD_OUT" | grep 'not found' >&2; exit 1; fi
  cp -p "$BIN" "$INSTALL_BIN/"
  echo "OK: $BIN (no QUDA, 0 not found), installed to $INSTALL_BIN"
done
