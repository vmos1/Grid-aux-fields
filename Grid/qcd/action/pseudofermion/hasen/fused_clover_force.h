/*************************************************************************************

    Grid physics library, www.github.com/paboyle/Grid

    Source file: ./lib/qcd/action/pseudofermion/hasen/fused_clover_force.h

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
// fused_clover_force.h
//
// Fused clover-force assembly: ONE accumulated outer-product field and ONE clover-derivative
// pass per force call, replacing the per-call MooDeriv/MeeDeriv of the Schur clover actions.
// Opt-in: HASEN_GRID_FUSED_CLOVER_FORCE=1, parsed once by the caller into
// FusedCloverForceEnabled(); default off, and then nothing here is constructed or run.
//
// What one MooDeriv/MeeDeriv body of CompactWilsonCloverFermion (or WilsonCloverFermion)
// computes (both call WilsonCloverHelpers::CloverDerivCb and differ only in the parity they
// assert). For half-grid spinors U, V of one parity p (the `dag` argument is ignored):
//   Uf, Vf = zero-filled full-grid copies of U, V                       (p-sites only)
//   Ulinks[mu] = forward links of this->Umu (the doubled field: -0.5 * U with the boundary
//            phases, WilsonFermion::ImportGauge; see Finish below)
//   Lambda = outerProduct(Uf, Vf), i.e. Lambda(x) = Uf(x) Vf(x)^dag     (spin x colour)
//   mat = 0; for mu, for nu != mu, in row-major (mu,nu) order, count = 0..11:
//     factor = 2 csw_r: the temporal-plane test `nu == 4 || mu == 4` (as in MDeriv) is never
//              true for mu, nu in 0..3, so csw_r is applied on every plane, including the XT,
//              YT, ZT planes that the clover term builds with csw_t. The bodies, and this
//              fused pass, are therefore correct only for csw_r == csw_t (Finish asserts it).
//     lambda = TraceSpin( sigma[count] Lambda ),  sigma[count] = sigma_{mu nu}
//              (sigma table: SigmaXY.. for mu<nu, MinusSigma(nu,mu) for mu>nu)
//     force_mu -= factor * Cmunu(Ulinks, lambda, mu, nu)
//   mat_mu = Ulinks[mu] * force_mu   (pokeLorentz)
// csw_r is the operator member, already 0.5 * the constructor's csw_r (see the constructor).
//
// Why one pass is exact. Every step after the outer product is real-linear in Lambda:
// Gamma.Lambda, the spin trace and Cmunu (which uses lambda and adj(lambda),
// WilsonCloverHelpers::Cmunu) and the final link product. So for REAL coefficients c_k and
// the same links and csw,  sum_k c_k Body[U_k, V_k] = Body'[ sum_k c_k U_k (x) V_k^dag ],
// exact up to summation order. Moo inputs live on odd sites, Mee inputs on even sites, and a
// body's Lambda is exactly zero on the other parity (zero-filled copies), so one Lambda holding
// the odd-site sum on odd sites and the even-site sum on even sites serves both kinds at once.
// The callers must pass spinors and coefficients exactly as the per-call code adds the
// individual results (see the Schur clover action headers), and all accumulated calls must
// come from operators with the same Umu and csw (in the actions every operator imports the
// same U in the same deriv; the caller must build them with the same csw and phases).
//
// Arithmetic kept as close to the body as Grid allows:
//   * The outer product, Gamma.Lambda and the spin trace run on the half (red-black) grid, site
//     by site the same arithmetic as the body's full-grid kernels (all three are site-local and
//     lane-wise); setCheckerboard then assembles each full-grid lambda. This is the pattern of
//     QCDLogDetCompactCloverEOAction::deriv_gpu.
//   * 6 sigma traces instead of 12: sigma[count] for mu>nu is MinusSigma(nu,mu), whose Gamma
//     kernel is the exact negation of Sigma(nu,mu)'s (Gamma.h multMinusSigmaXY vs multSigmaXY:
//     timesI <-> timesMinusI; the other pairs permute with +-1, +-i), and the trace is a sum, so
//     the body's lambda_{mu nu} for mu>nu is bit-for-bit -lambda_{nu mu}. As in the log-det
//     action, the sign is folded into the factor: (-f)*Cmunu(l) == f*Cmunu(-l) exactly, because
//     Cmunu is a sum of products each linear in l and IEEE negation is exact.
//   * The Cmunu calls, their (mu,nu) order, the factor, `force_mu -=` and the link product
//     are the body's statements. A single pair with coefficient 1 therefore reproduces one
//     body call exactly.
//
// Memory per instance: two half-grid PropagatorFields (= one full-grid one, the size of one
// body's Lambda); Finish adds six full-grid colour-matrix lambdas and a half-grid Gamma.Lambda
// temporary, which is less than one body's Lambda + Slambda peak.
//
// Options (clover_cmunu.h, both default off, both bit-identical): HASEN_GRID_CLOVER_STAPLE_CACHE=1
// runs the Cmunu loop with the lambda-independent link products cached per gauge field (372 ->
// 204 Cshifts per pass on a cache hit); HASEN_GRID_CLOVER_STENCIL=1 replaces the whole loop by
// one PaddedCell exchange per field and site-local kernels (takes precedence over the cache);
// HASEN_GRID_DEVICE_CB=1 (the device checkerboard switch) also moves the 12 lambda
// setCheckerboard copies of FinishLinks to the device.

#include <Grid/Grid.h>

#include <Grid/qcd/action/pseudofermion/hasen/clover_cmunu.h>

#include <set>
#include <string>
#include <type_traits>
#include <vector>

NAMESPACE_BEGIN(Grid);

// Process-wide switch, set once by the caller from HASEN_GRID_FUSED_CLOVER_FORCE (default off).
// A function-local static in an inline function: one instance across translation units.
inline bool &FusedCloverForceEnabled()
{
  static bool on = false;
  return on;
}

template <class Impl>
class FusedCloverForce {
 public:
  INHERIT_IMPL_TYPES(Impl);

  // rbgrid: the operator's FermionRedBlackGrid (for 4D Wilson the same object as its
  // GaugeRedBlackGrid), i.e. the grid of the half-grid spinors passed to Accumulate*.
  explicit FusedCloverForce(GridBase *rbgrid) : LambdaOdd(rbgrid), LambdaEven(rbgrid) { Reset(); }

  void Reset()
  {
    LambdaOdd = Zero();
    LambdaOdd.Checkerboard() = Odd;
    LambdaEven = Zero();
    LambdaEven.Checkerboard() = Even;
    n_odd_ = 0;
    n_even_ = 0;
  }

  // Lambda += coeff * X (x) Y^dag on the odd sites: stands for `coeff * MooDeriv(X, Y)`.
  void AccumulateMoo(RealD coeff, const FermionField &X, const FermionField &Y)
  {
    GRID_ASSERT(X.Checkerboard() == Odd);  // as MooDeriv asserts
    GRID_ASSERT(Y.Checkerboard() == Odd);
    Accumulate(LambdaOdd, coeff, X, Y);
    n_odd_++;
  }

  // Lambda += coeff * X (x) Y^dag on the even sites: stands for `coeff * MeeDeriv(X, Y)`.
  void AccumulateMee(RealD coeff, const FermionField &X, const FermionField &Y)
  {
    GRID_ASSERT(X.Checkerboard() == Even);  // as MeeDeriv asserts
    GRID_ASSERT(Y.Checkerboard() == Even);
    Accumulate(LambdaEven, coeff, X, Y);
    n_even_++;
  }

  // The clover pass on the accumulated Lambda with the operator's own links and csw, exactly
  // as a body reads them (this->Umu, csw_r). Used by the actions. Lambda is left untouched.
  // `tag` names the caller in a one-time log line (first Finish per tag per process).
  //
  // The operator's Umu is the ONLY supported link source. It is not the imported gauge
  // field: WilsonFermion::ImportGauge stores Umu = DoubleStore(-0.5 * U) with the boundary
  // phases (WilsonFermion::ImportGauge), and the body's force is in that normalisation.
  // Every force term has four links, so links taken from a plain U would give 16 times the
  // body's force. Do not add a plain-link variant without reproducing ImportGauge.
  template <class FermOp>
  void Finish(FermOp &op, GaugeField &force_out, const std::string &tag = "")
  {
    // Cmunu below is WilsonCloverHelpers<Impl>::Cmunu, which is what both standard clover
    // helpers forward to (CloverHelpers::Cmunu, CompactCloverHelpers::Cmunu). Exp-clover
    // helpers have their own Cmunu and are refused here.
    static_assert(std::is_same<FermOp, CompactWilsonCloverFermion<Impl, CompactCloverHelpers<Impl>>>::value ||
                      std::is_same<FermOp, WilsonCloverFermion<Impl, CloverHelpers<Impl>>>::value,
                  "FusedCloverForce: only the standard (compact) Wilson-clover operators");
    // MooDeriv/MeeDeriv take 2*csw_r on every plane (their temporal-plane test is never true);
    // the fused pass reproduces that, which is correct only for csw_r == csw_t.
    GRID_ASSERT(op.csw_r == op.csw_t);
    conformable(force_out.Grid(), op.GaugeGrid());
    std::vector<GaugeLinkField> Ulinks(Nd, force_out.Grid());
    for (int mu = 0; mu < Nd; mu++)  // WilsonImpl::extractLinkField body
      Ulinks[mu] = PeekIndex<LorentzIndex>(op.Umu, mu);
    Announce(tag);
    FinishLinks(Ulinks, op.csw_r, force_out);
  }

  int NumMoo() const { return n_odd_; }
  int NumMee() const { return n_even_; }

 private:
  PropagatorField LambdaOdd;   // sum_k c_k X_k (x) Y_k^dag over the Moo pairs, odd half grid
  PropagatorField LambdaEven;  // the same over the Mee pairs, even half grid
  int n_odd_ = 0;
  int n_even_ = 0;

 public:  // nvcc refuses a __host__ __device__ lambda (accelerator_for) in a private member function
  static void Accumulate(PropagatorField &L, RealD coeff, const FermionField &X, const FermionField &Y)
  {
    conformable(X.Grid(), L.Grid());
    conformable(Y.Grid(), L.Grid());
    // HASEN_GRID_FUSED_OUTER=1 (default off; the switch of WilsonImpl::InsertForce4D): one
    // kernel, one 3x3 colour block (s1,s2) at a time, L(s1,s2) = L(s1,s2) + coeff * X(s1) (x)
    // Y(s2)^dag, lane by lane with the tensor operators the two-kernel path below uses (the
    // lattice axpy already runs lane by lane). No XY field, and Grid's lattice outerProduct
    // (one thread per site doing every SIMD lane) is not launched.
    static const bool fused = [](){ const char *e = getenv("HASEN_GRID_FUSED_OUTER"); return e && e[0]=='1'; }();
    if (fused) {
      const int Nsimd = PropagatorField::vector_object::Nsimd();
      autoView(L_v, L, AcceleratorWrite);
      autoView(X_v, X, AcceleratorRead);
      autoView(Y_v, Y, AcceleratorRead);
      accelerator_for(ss, L.Grid()->oSites(), Nsimd, {
        for (int s1 = 0; s1 < Ns; s1++) {
          auto x = coalescedRead(X_v[ss]()(s1));
          for (int s2 = 0; s2 < Ns; s2++) {
            auto y = coalescedRead(Y_v[ss]()(s2));
            auto l = coalescedRead(L_v[ss]()(s1, s2));
            coalescedWrite(L_v[ss]()(s1, s2), l + coeff * outerProduct(x, y));
          }
        }
      });
      return;
    }
    // The body's `Impl::outerProductImpl(Lambda, Uf, Vf)`, whose body is
    // `mat = outerProduct(B, A)` (WilsonImpl), on the half grid. Grid's lattice
    // outerProduct returns a field with the default checkerboard; set it before the axpy.
    PropagatorField XY(L.Grid());
    XY = outerProduct(X, Y);
    XY.Checkerboard() = L.Checkerboard();
    L = L + coeff * XY;
  }

 private:
  void Announce(const std::string &tag) const
  {
    if (tag.empty()) return;
    static std::set<std::string> seen;
    if (!seen.insert(tag).second) return;
    std::cout << GridLogMessage << "[FusedCloverForce] " << tag << ": " << n_odd_ << " Moo + "
              << n_even_ << " Mee outer products -> one clover pass (HASEN_GRID_FUSED_CLOVER_FORCE=1)"
              << std::endl;
  }

  // The bodies' (mu,nu) loop on the accumulated Lambda, with 6 sigma traces (see file header).
  void FinishLinks(std::vector<GaugeLinkField> &Ulinks, RealD csw_r, GaugeField &force_out) const
  {
    GridBase *fgrid = force_out.Grid();
    GridBase *rbgrid = LambdaOdd.Grid();
    conformable(Ulinks[0].Grid(), fgrid);

    // sigma_{mu nu} for mu < nu: the body's sigma[count] at the six mu<nu positions.
    const Gamma::Algebra positive_sigma[6] = {
        Gamma::Algebra::SigmaXY,   // (0,1)
        Gamma::Algebra::SigmaXZ,   // (0,2)
        Gamma::Algebra::SigmaXT,   // (0,3)
        Gamma::Algebra::SigmaYZ,   // (1,2)
        Gamma::Algebra::SigmaYT,   // (1,3)
        Gamma::Algebra::SigmaZT};  // (2,3)
    const int sigma_idx[4][4] = {{-1, 0, 1, 2},
                                 { 0,-1, 3, 4},
                                 { 1, 3,-1, 5},
                                 { 2, 4, 5,-1}};

    // lambda_k = TraceSpin(sigma_k Lambda) on both parities.
    std::vector<GaugeLinkField> lambda(6, fgrid);
    {
      PropagatorField Slambda(rbgrid);
      GaugeLinkField lambda_h(rbgrid);
      const PropagatorField *halves[2] = {&LambdaEven, &LambdaOdd};
      for (int k = 0; k < 6; k++) {
        for (const PropagatorField *L : halves) {
          Slambda = Gamma(positive_sigma[k]) * (*L);
          lambda_h = TraceIndex<SpinIndex>(Slambda);  // WilsonImpl::TraceSpinImpl (WilsonImpl.h:183-185)
          lambda_h.Checkerboard() = L->Checkerboard();  // TraceIndex returns the default cb
          // Host setCheckerboard, or the device-side copy under HASEN_GRID_DEVICE_CB=1
          // (clover_cmunu.h). Copy only: bit-identical.
          CloverSetCheckerboard(lambda[k], lambda_h);
        }
      }
    }

    // HASEN_GRID_CLOVER_STENCIL=1: the whole loop below as one PaddedCell exchange per field
    // and site-local kernels (clover_cmunu.h), then the same link product.
    if (CloverStencilEnabled()) {
      const RealD factor = 2.0 * csw_r;  // csw_r on every plane, as the bodies; signed as below
      RealD sf[4][4];
      for (int mu = 0; mu < 4; mu++)
        for (int nu = 0; nu < 4; nu++) sf[mu][nu] = (mu == nu) ? 0.0 : ((mu < nu) ? factor : -factor);
      const GaugeLinkField *lam[6] = {&lambda[0], &lambda[1], &lambda[2], &lambda[3], &lambda[4], &lambda[5]};
      std::vector<GaugeLinkField> force_mu(Nd, fgrid);
      CloverCmunuStencil<Impl>::Instance().ForceMu(Ulinks, lam, sigma_idx, sf, force_mu);
      force_out = Zero();
      for (int mu = 0; mu < 4; mu++) pokeLorentz(force_out, Ulinks[mu] * force_mu[mu], mu);
      return;
    }

    // HASEN_GRID_CLOVER_STAPLE_CACHE=1: the same Cmunu with its lambda-independent link
    // products cached per gauge field (clover_cmunu.h; bit-identical). Off: WilsonCloverHelpers::Cmunu.
    CloverStapleCache<Impl> *cache = nullptr;
    double t_loop0 = 0;
    if (CloverStapleCacheEnabled()) {
      cache = &CloverStapleCache<Impl>::Instance();
      cache->Prepare(Ulinks);
      t_loop0 = usecond();
    }

    // The bodies' loop: same statements, same (mu,nu) order.
    GaugeLinkField force_mu(fgrid);
    force_out = Zero();
    for (int mu = 0; mu < 4; mu++) {
      force_mu = Zero();
      for (int nu = 0; nu < 4; nu++) {
        if (mu == nu) continue;
        const RealD factor = 2.0 * csw_r;  // as the bodies, whose csw_t branch is unreachable
        // sigma_{mu nu} = -sigma_{nu mu}: the sign goes into the factor (file header).
        const RealD signed_factor = (mu < nu) ? factor : -factor;
        if (cache)
          force_mu -= signed_factor * cache->Cmunu(Ulinks, lambda[sigma_idx[mu][nu]], mu, nu);
        else
          force_mu -= signed_factor * WilsonCloverHelpers<Impl>::Cmunu(Ulinks, lambda[sigma_idx[mu][nu]], mu, nu);
      }
      pokeLorentz(force_out, Ulinks[mu] * force_mu, mu);
    }
    if (cache) cache->EndPass(usecond() - t_loop0);
  }
};

NAMESPACE_END(Grid);
