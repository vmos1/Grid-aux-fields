/*************************************************************************************

    Grid physics library, www.github.com/paboyle/Grid

    Source file: ./lib/qcd/action/pseudofermion/hasen/padded_helpers.h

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
// padded_helpers.h
//
// Small pieces shared by padded_stout.h (smearing + pullback, HASEN_GRID_PADDED_SMEAR) and
// fast_import.h (field strength and doubled links of the gauge import, HASEN_GRID_FS_STENCIL,
// HASEN_GRID_FAST_LINKS). Nothing here runs when those switches are 0 (they are on by default,
// default_on_switch.h).
//
//   HasenPeekLorentz / HasenPokeLorentz: PeekIndex<LorentzIndex> / PokeIndex<LorentzIndex>
//     (Lattice_peekpoke.h) as coalesced kernels. Grid's versions run one GPU thread per SIMD
//     site that copies the whole vector object (accelerator_for with nsimd 1); these give each
//     thread its lane, as Grid's expression templates do. Pure copies: bit-identical.
//   HasenOpaque: an optimisation barrier on every real word of a tensor, the device-side
//     stand-in for "the chain wrote this to a field and read it back" (clover_cmunu.h's
//     Opaque, generalised to iScalar/iVector/iMatrix nests and to fp32). With it a fused
//     kernel performs the chain's IEEE operations in the chain's order and pairing: nvcc
//     cannot fold an adj() negation into the next product or fuse a multiply-add across a
//     former kernel boundary. The barrier is PTX inline asm under __CUDA_ARCH__; on the host
//     pass and on HIP or SYCL builds it compiles to nothing, so the bit-identity claims that
//     rest on it (here, padded_stout.h, fast_import.h, clover_cmunu.h) hold for CUDA builds.
//   HasenPaddedStencil: a depth-1 PaddedCell plus a GeneralLocalStencil for a list of shifts on
//     the padded grid, made once per (grid, shift list) and never freed (exit order: a
//     PaddedCell must not outlive its grid, and a caller may call Grid_finalize before its
//     locals die; clover_cmunu.h does the same). The kernels run on the padded grid and their
//     results are cut back with PaddedCell::Extract, the pattern of Grid's WilsonLoops.h
//     StaplePaddedAll and HISQSmearing.h.
#include <Grid/GridCore.h>
#include <Grid/qcd/action/pseudofermion/hasen/default_on_switch.h>
#include <cstdlib>
#include <string>
#include <vector>

NAMESPACE_BEGIN(Grid);

// ---- coalesced peek / poke of one Lorentz direction (exact copies) ----
// out = PeekIndex<LorentzIndex>(in, mu); works for the gauge field (Nd directions) and the
// doubled-link field (2 Nd directions).
template <class vLink, class vLorentz>
inline void HasenPeekLorentz(Lattice<vLink> &out, const Lattice<vLorentz> &in, int mu)
{
  conformable(out.Grid(), in.Grid());
  out.Checkerboard() = in.Checkerboard();
  autoView(o_v, out, AcceleratorWriteDiscard);
  autoView(i_v, in, AcceleratorRead);
  accelerator_for(ss, out.Grid()->oSites(), vLink::Nsimd(), {
    coalescedWrite(o_v[ss](), coalescedRead(i_v[ss](mu)));
  });
}
// PokeIndex<LorentzIndex>(out, in, mu): direction mu of out replaced, the others kept.
template <class vLorentz, class vLink>
inline void HasenPokeLorentz(Lattice<vLorentz> &out, const Lattice<vLink> &in, int mu)
{
  conformable(out.Grid(), in.Grid());
  autoView(o_v, out, AcceleratorWrite);
  autoView(i_v, in, AcceleratorRead);
  accelerator_for(ss, out.Grid()->oSites(), vLink::Nsimd(), {
    coalescedWrite(o_v[ss](mu), coalescedRead(i_v[ss]()));
  });
}

// ---- optimisation barrier ----
#ifdef __CUDA_ARCH__
accelerator_inline void HasenOpaqueWord(double &x) { asm volatile("" : "+d"(x)); }
accelerator_inline void HasenOpaqueWord(float &x) { asm volatile("" : "+f"(x)); }
template <class T>
accelerator_inline void HasenOpaqueLeaf(complex<T> &z)
{
  T re = z.real(), im = z.imag();
  HasenOpaqueWord(re);
  HasenOpaqueWord(im);
  z = complex<T>(re, im);
}
template <class T>
accelerator_inline void HasenOpaqueLeaf(iScalar<T> &s) { HasenOpaqueLeaf(s._internal); }
template <class T, int N>
accelerator_inline void HasenOpaqueLeaf(iVector<T, N> &v)
{
  for (int i = 0; i < N; i++) HasenOpaqueLeaf(v._internal[i]);
}
template <class T, int N>
accelerator_inline void HasenOpaqueLeaf(iMatrix<T, N> &m)
{
  for (int i = 0; i < N; i++)
    for (int j = 0; j < N; j++) HasenOpaqueLeaf(m._internal[i][j]);
}
#endif
template <class M>
accelerator_inline M HasenOpaque(const M &in)
{
  M m = in;
#ifdef __CUDA_ARCH__
  HasenOpaqueLeaf(m);
#endif
  return m;
}

// ---- depth-1 padded cell + general local stencil for a shift list ----
class HasenPaddedStencil {
 public:
  GridBase *grid = nullptr;            // the unpadded grid
  PaddedCell *ghost = nullptr;         // never freed (see header)
  GeneralLocalStencil *stencil = nullptr;
  std::vector<Coordinate> shifts;

  HasenPaddedStencil(GridBase *g, const std::vector<Coordinate> &s, const std::string &tag) : grid(g), shifts(s)
  {
    const double t0 = usecond();
    GridCartesian *cgrid = dynamic_cast<GridCartesian *>(g);
    GRID_ASSERT(cgrid != nullptr);  // full (non-checkerboarded) grid
    ghost = new PaddedCell(1, cgrid);
    stencil = new GeneralLocalStencil(PaddedGrid(), shifts);
    if (g->IsBoss()) {
      const double mb = double(PaddedGrid()->oSites()) * shifts.size() * sizeof(GeneralStencilEntry) / 1048576.0;
      std::cout << GridLogMessage << "[" << tag << "] padded local " << PaddedGrid()->LocalDimensions() << ", "
                << shifts.size() << "-point depth-1 stencil (" << mb << " MB) built in " << (usecond() - t0) * 1e-3
                << " ms" << std::endl;
    }
  }
  GridBase *PaddedGrid() const { return (GridBase *)ghost->grids.back(); }
  int Find(const Coordinate &c) const
  {
    for (int i = 0; i < (int)shifts.size(); i++) {
      bool eq = true;
      for (int d = 0; d < (int)c.size(); d++) eq = eq && (shifts[i][d] == c[d]);
      if (eq) return i;
    }
    GRID_ASSERT(0);
    return -1;
  }
  // in padded: the interior written by `in`, the faces by the neighbours (plain periodic, as Cshift)
  template <class vobj>
  Lattice<vobj> Pad(const Lattice<vobj> &in) const { return ghost->ExchangePeriodic(in); }
  template <class vobj>
  Lattice<vobj> Extract(const Lattice<vobj> &in) const { return ghost->Extract(in); }
  // The interior of a padded field set from `in`, the faces left as they are (no communication):
  // for an in-place kernel whose results at face sites are discarded by Extract.
  template <class vobj>
  void InsertInterior(const Lattice<vobj> &in, Lattice<vobj> &padded) const
  {
    conformable(in.Grid(), grid);
    GRID_ASSERT(padded.Grid() == PaddedGrid());
    Coordinate local = grid->LocalDimensions();
    Coordinate procs = grid->ProcessorGrid();
    Coordinate fll(Nd, 0), tll(Nd, 0);
    for (int d = 0; d < Nd; d++) tll[d] = (procs[d] > 1) ? ghost->depth : 0;
    localCopyRegion(in, padded, fll, tll, local);
  }

  // Unit shift helpers.
  static Coordinate Shift(int a, int sa, int b = -1, int sb = 0)
  {
    Coordinate c(Nd, 0);
    if (a >= 0) c[a] += sa;
    if (b >= 0) c[b] += sb;
    return c;
  }
};

// Report cadence of the summary lines (powers of two, then every 256th), as clover_cmunu.h.
inline bool HasenReportNow(long n) { return (((n & (n - 1)) == 0) || (n % 256 == 0)); }

NAMESPACE_END(Grid);
