/*************************************************************************************

    Grid physics library, www.github.com/paboyle/Grid

    Source file: ./lib/qcd/action/pseudofermion/hasen/import_guard.h

    Copyright (C) 2026

    This program is free software; you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation; either version 2 of the License, or
    (at your option) any later version.

    This program is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU General Public License for more details.

    You should have received a copy of the GNU General Public License along
    with this program; if not, write to the Free Software Foundation, Inc.,
    51 Franklin Street, Fifth Floor, Boston, MA 02110-1301 USA.

    See the full license in the file "LICENSE" in the top level distribution directory
*************************************************************************************/
/*  END LEGAL */
#pragma once
// Exact-skip guard for FermOp.ImportGauge(U).
//
// GuardedImportGauge(op, U): when HASEN_GRID_IMPORT_SKIP=1 (read once, default OFF), skip
// op.ImportGauge(U) iff norm2(U - Ulast[op]) == 0.0 exactly, where Ulast[op] is a shadow copy
// of the last field imported through THIS guard into THAT operator object (keyed by &op).
// Bitwise-equal field => identical import => results are bit-identical to the switch-OFF run.
// Switch OFF: plain op.ImportGauge(U), no shadow, no counters.
//
// Why a shadow copy: WilsonFermion::Umu (public) is the DOUBLED -0.5*U store with boundary
// phases, not comparable to U without redoing the doubling (the cost the skip avoids).
//
// Hazards (by design): (1) an ImportGauge into the same operator object that does NOT go
// through this guard leaves the shadow stale; (2) an operator destroyed and a new one allocated
// at the same address inherits the old shadow. A caller avoids both by routing every import
// into an operator through this guard and keeping its operators alive for the whole run.
//
// Shared operator fields (HASEN_GRID_SHARE_OP_FIELDS=1, Grid/qcd/action/fermion/
// SharedOperatorFields.h): an operator whose shared links or clover off-diagonal another operator
// has written since its own import is imported again even if its shadow matches U (the other
// operator may have written a different field, e.g. at the force-gradient shifted point).
//
// HASEN_GRID_IMPORT_SKIP_VERBOSE=1: one line per guarded call on the boss rank with cumulative
// skipped/performed counts for that operator.
//
// Every PERFORMED import (skip on or off) goes through ImportGaugeDispatch (fast_import.h):
// with HASEN_GRID_SHARE_FIELDSTRENGTH=1 and/or HASEN_GRID_GPU_CLOVER_INV=1 it runs
// FastImportGauge(op, U), otherwise the operator's own op.ImportGauge(U), untouched.
#include <Grid/Grid.h>
#include <cstdlib>
#include <map>
#include <memory>

#include <Grid/qcd/action/pseudofermion/hasen/fast_import.h>

NAMESPACE_BEGIN(Grid);

inline bool ImportSkipEnv(const char *name) {
  const char *e = std::getenv(name);
  return e && e[0] == '1';
}
inline bool ImportSkipEnabled() {
  static const bool on = ImportSkipEnv("HASEN_GRID_IMPORT_SKIP");
  return on;
}
inline bool ImportSkipVerbose() {
  static const bool on = ImportSkipEnv("HASEN_GRID_IMPORT_SKIP_VERBOSE");
  return on;
}

template <class GF>
struct ImportGuardState {
  struct Entry {
    std::unique_ptr<GF> last;
    long skipped = 0;
    long performed = 0;
  };
  std::map<const void *, Entry> reg;
};

template <class GF>
inline ImportGuardState<GF> &ImportGuardRegistry() {
  static ImportGuardState<GF> s;
  return s;
}

template <class Op, class GF>
void GuardedImportGauge(Op &op, const GF &U) {
  if (!ImportSkipEnabled()) {
    ImportGaugeDispatch(op, U);
    return;
  }
  auto &e = ImportGuardRegistry<GF>().reg[static_cast<const void *>(&op)];
  bool same = false;
  // Shared operator fields (HASEN_GRID_SHARE_OP_FIELDS=1): if another operator has written them
  // since this one's import, this one must import again whatever its shadow says.
  const bool current = SharedFieldsCurrentFor(op);
  if (current && e.last && e.last->Grid() == U.Grid()) {
    // Exact device-side test, one link direction at a time (temp = 1/4 of a GaugeField).
    same = true;
    if (FastLinksEnabled()) {
      // HASEN_GRID_FAST_LINKS on (the default): the same test with the coalesced peek
      // (fast_import.h): exact copies, the same differences and norm2, the same decision.
      typedef Lattice<typename std::remove_reference<decltype(peekIndex<LorentzIndex>(typename GF::vector_object(), 0))>::type> Link;
      Link d(U.Grid()), s(U.Grid());
      for (int mu = 0; mu < Nd && same; ++mu) {
        HasenPeekLorentz(d, U, mu);
        HasenPeekLorentz(s, *e.last, mu);
        d = d - s;
        if (norm2(d) != 0.0) same = false;
      }
    } else {
      for (int mu = 0; mu < Nd && same; ++mu) {
        auto d = PeekIndex<LorentzIndex>(U, mu);
        d = d - PeekIndex<LorentzIndex>(*e.last, mu);
        if (norm2(d) != 0.0) same = false;
      }
    }
  }
  if (same) {
    ++e.skipped;
  } else {
    ImportGaugeDispatch(op, U);
    if (!e.last || e.last->Grid() != U.Grid()) e.last.reset(new GF(U.Grid()));
    *e.last = U;
    ++e.performed;
  }
  if (ImportSkipVerbose() && U.Grid()->IsBoss()) {
    std::cout << GridLogMessage << "ImportGuard op=" << static_cast<const void *>(&op)
              << (same ? " SKIP" : (current ? " IMPORT" : " IMPORT shared-stale")) << " cum_skipped=" << e.skipped
              << " cum_performed=" << e.performed << std::endl;
  }
}

NAMESPACE_END(Grid);
