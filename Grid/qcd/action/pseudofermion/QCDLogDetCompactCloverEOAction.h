/*************************************************************************************

    Grid physics library, www.github.com/paboyle/Grid

    Source file: ./lib/qcd/action/pseudofermion/QCDLogDetCompactCloverEOAction.h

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
// Log-determinant action for the even-site diagonal block of the even-odd preconditioned
// compact Wilson-clover operator, CompactWilsonCloverFermion.
//
// The compact operator stores the clover term in a lean "diagonal + triangle" layout
// instead of the ~6 full-volume CloverField members of WilsonCloverFermion, so it does
// NOT expose CloverTermEven / CloverTermInvEven.  The full even-parity clover block (and
// its inverse) is therefore reconstructed ON DEMAND into a transient scratch
// CloverField via CompactWilsonCloverHelpers::ConvertLayout, and the log-det
// and Cmunu force are computed from that scratch.
//
// The scratch lives only for the duration of S() / deriv(), so the operator's
// steady-state memory stays that of the compact layout.
//
// det(M) = det(Mee) * det(Mpc)
// For Nf=2: S_logdet = -ln det(Mee^dag Mee) = -2 Sum_{x in even} ln|det(Mee(x))|
//
// Parity (constructor argument, default Even = the block described above): the block
// whose log-det this monomial carries must be the one the partner pseudofermion's Schur complement
// divides out.  Odd-checkerboard pseudofermion (Grid's SchurDiagMooee on Odd):
// det S_oo = det M / det Mee -> Even.  Even-checkerboard pseudofermion (Schur on Even,
// OneFlavourSchurCloverRationalActionEven): det S_ee = det M / det Moo -> Odd.  With clover,
// det Mee != det Moo (site-local blocks (4+m) + csw/2 sigma.F on different sites), so the
// pairing is physics, not convention.  Odd: S() and both deriv paths run the same code on the
// odd block (DiagonalOdd/TriangleOdd, DiagonalInvOdd/TriangleInvOdd); Lambda lives on odd
// sites, Even = 0.
// Check: S_odd(U) == S_even(U shifted by one site in x), and likewise the force, to roundoff.
//
// Switches (strict 0/1, HasenSwitch in hasen/default_on_switch.h: unset or empty = the default,
// any value other than 0 or 1 stops the run): WCF_LOGDET_GPU (S on the device, default 1 under
// CUDA), WCF_LOGDET_DERIV_GPU (the half-lattice force, default 1), WCF_BUFFERS_TRANSIENT (free
// the device buffers of S after every call, default 0).

#include <Grid/qcd/action/fermion/CompactWilsonCloverFermion.h>
#include <Grid/algorithms/blas/BatchedBlas.h>
#include <Grid/qcd/action/pseudofermion/hasen/default_on_switch.h>
#include <Grid/qcd/action/pseudofermion/hasen/import_guard.h>
#include <Grid/qcd/action/pseudofermion/hasen/clover_cmunu.h>  // staple cache + CloverSetCheckerboard (default off)
#ifdef GRID_CUDA
#include <cublas_v2.h>
#endif

NAMESPACE_BEGIN(Grid);

// The default CloverHelpers is CompactCloverHelpers: libGrid instantiates the compact
// operator only with CompactCloverHelpers and CompactExpCloverHelpers, and
// CompactCloverHelpers provides the Cmunu gauge staple that deriv() uses.
template <class Impl, class CloverHelpers = Grid::CompactCloverHelpers<Impl>>
class QCDLogDetCompactCloverEOAction : public Action<typename Impl::GaugeField> {
public:
  INHERIT_IMPL_TYPES(Impl);
  INHERIT_CLOVER_TYPES(Impl);
  INHERIT_COMPACT_CLOVER_TYPES(Impl);

  typedef CompactWilsonCloverFermion<Impl, CloverHelpers> FermionOperator;

  QCDLogDetCompactCloverEOAction(FermionOperator &Op, int nf = 2, int parity = Even)
      : FermOp(Op), Nf(nf), Parity(parity) {
    GRID_ASSERT(parity == Even || parity == Odd);
  }

  ~QCDLogDetCompactCloverEOAction() {
    if (n_deriv_ > 0) {
      auto fmt = [](uint64_t us) { return double(us) * 1e-6; };
      std::cout << GridLogMessage
                << "[QCDLogDetCompact timers/destructor] n_deriv=" << n_deriv_
                << "  total=" << fmt(t_total_us_) << " s"
                << "  importU=" << fmt(t_import_us_) << " s"
                << "  setCb=" << fmt(t_setcb_us_) << " s"
                << "  links=" << fmt(t_links_us_) << " s"
                << "  cmunu=" << fmt(t_cmunu_us_) << " s"
                << "  per-deriv=" << fmt(t_total_us_) / n_deriv_ * 1e3 << " ms"
                << std::endl;
    }
  }

  // Even keeps the name without suffix; Odd says which block it carries.
  std::string action_name() override {
    return Parity == Odd ? "QCDLogDetCompactCloverEOAction_Moo" : "QCDLogDetCompactCloverEOAction";
  }

  std::string LogParameters() override {
    std::stringstream os;
    os << GridLogMessage << "[" << action_name() << "] mass=" << FermOp.diag_mass - 4.0
       << " csw_r=" << 2.0 * FermOp.csw_r << " csw_t=" << 2.0 * FermOp.csw_t << std::endl;
    return os.str();
  }

  void refresh(const GaugeField &U, GridSerialRNG &sRNG,
               GridParallelRNG &pRNG) override {
  }

  // Reconstruct the full clover block this monomial carries from the compact
  // Diagonal/Triangle storage into a transient scratch CloverField on the RB grid:
  // Mee (Parity == Even) or Moo (Parity == Odd; same RB grid object, checkerboard Odd).
  // The callers' scratch is constructed on the default (Even) checkerboard and
  // ConvertLayout's conformable() checks it against the source's, so the Odd branches
  // set it first.
  void ReconstructBlock(CloverField &out) {
    if (Parity == Odd) {
      out.Checkerboard() = Odd;
      CompactWilsonCloverHelpers<Impl>::ConvertLayout(
          FermOp.DiagonalOdd, FermOp.TriangleOdd, out);
      return;
    }
    CompactWilsonCloverHelpers<Impl>::ConvertLayout(
        FermOp.DiagonalEven, FermOp.TriangleEven, out);
  }
  // Same for Mee^{-1} (Moo^{-1} with Parity == Odd) from the inverse Diagonal/Triangle storage.
  void ReconstructInvBlock(CloverField &out) {
    if (Parity == Odd) {
      out.Checkerboard() = Odd;
      CompactWilsonCloverHelpers<Impl>::ConvertLayout(
          FermOp.DiagonalInvOdd, FermOp.TriangleInvOdd, out);
      return;
    }
    CompactWilsonCloverHelpers<Impl>::ConvertLayout(
        FermOp.DiagonalInvEven, FermOp.TriangleInvEven, out);
  }

  // GPU log|det| using cuBLAS getrfBatched: after LU factorisation, the
  // diagonal of U gives log|det| as Sum_k log|U_kk|.  Same machine-precision
  // result as Eigen.determinant() but avoids the per-site CPU dispatch.
  // Acts on the block passed in (Mee, or Moo with Parity == Odd), as the CPU path.
#if defined(GRID_CUDA)
  RealD compute_logdet_gpu(CloverField &CT) {
    constexpr int N  = Ns * Impl::Dimension;     // 12 for Wilson SU(3)
    constexpr int N2 = N * N;                    // 144
    int lvol = CT.Grid()->lSites();

    typedef typename SiteClover::scalar_object SCsObj;
    std::vector<SCsObj> ct_lex(lvol);
    unvectorizeToLexOrdArray(ct_lex, CT);

    std::vector<ComplexD> M_host(lvol * N2);
    thread_for(site, lvol, {
      const SCsObj &Qx = ct_lex[site];
      for (int j = 0; j < Ns; ++j)
        for (int k = 0; k < Ns; ++k)
          for (int a = 0; a < Impl::Dimension; ++a)
            for (int b = 0; b < Impl::Dimension; ++b) {
              int row = a + j * Impl::Dimension;
              int col = b + k * Impl::Dimension;
              M_host[site * N2 + row + col * N] =
                  ComplexD(Qx()(j, k)(a, b));
            }
    });

    // Function-static device buffers, kept across calls and grown only when the local
    // volume needs more; the pointer array is rebuilt when the local volume changes.
    static deviceVector<ComplexD>  M_dev;
    static deviceVector<int>       pivot, info;
    static deviceVector<ComplexD*> Aptrs;
    static deviceVector<RealD>     logdet_per_site;
    static int cached_lvol = -1;
    if ((int)M_dev.size()           < lvol * N2) M_dev.resize(lvol * N2);
    if ((int)pivot.size()           < lvol * N)  pivot.resize(lvol * N);
    if ((int)info.size()            < lvol)      info.resize(lvol);
    if ((int)Aptrs.size()           < lvol)      Aptrs.resize(lvol);
    if ((int)logdet_per_site.size() < lvol)      logdet_per_site.resize(lvol);
    bool rebuild_ptrs = (cached_lvol != lvol);
    cached_lvol = lvol;

    acceleratorCopyToDevice(M_host.data(), &M_dev[0],
                            lvol * N2 * sizeof(ComplexD));
    if (rebuild_ptrs) {
      ComplexD *MA = &M_dev[0];
      ComplexD **Ap = &Aptrs[0];
      accelerator_for(i, lvol, 1, { Ap[i] = &MA[i * N2]; });
    }

    GridBLAS::Init();
    cublasHandle_t handle = GridBLAS::gridblasHandle;
    cublasStatus_t st = cublasZgetrfBatched(
        handle, N,
        reinterpret_cast<cuDoubleComplex **>(&Aptrs[0]),
        N, &pivot[0], &info[0], lvol);
    if (st != CUBLAS_STATUS_SUCCESS) {
      std::cout << GridLogError
                << "[QCDLogDetCompact::compute_logdet_gpu] cublasZgetrfBatched status=" << st
                << std::endl;
    }
    GRID_ASSERT(st == CUBLAS_STATUS_SUCCESS);

    // log|det(A)| = Sum_k log|U_kk|.  The sign of det does not matter for log|.|.
    ComplexD *MA = &M_dev[0];
    RealD    *LD = &logdet_per_site[0];
    accelerator_for(i, lvol, 1, {
      RealD s = 0.0;
      for (int k = 0; k < N; ++k) {
        ComplexD u_kk = MA[i * N2 + k + k * N];
        // |z|^2 = re^2 + im^2, then 0.5*log, because std::abs() is not available on the device
        RealD mod2 = u_kk.real() * u_kk.real() + u_kk.imag() * u_kk.imag();
        s += 0.5 * ::log(mod2);
      }
      LD[i] = s;
    });

    std::vector<RealD> ld_host(lvol);
    acceleratorCopyFromDevice(&logdet_per_site[0], ld_host.data(),
                              lvol * sizeof(RealD));
    RealD logdet = 0.0;
    for (int i = 0; i < lvol; ++i) logdet += ld_host[i];

    // WCF_BUFFERS_TRANSIENT=1 frees the buffers after every call, so they hold no device
    // memory between calls.  S() runs only twice per trajectory (initial and final H), so
    // re-allocating them costs little.
    static const bool transient =
        HasenSwitch("WCF_BUFFERS_TRANSIENT", false, "0 or 1 (unset or empty = 0, the default).");
    if (transient) {
      M_dev.resize(0);  pivot.resize(0);  info.resize(0);
      Aptrs.resize(0);  logdet_per_site.resize(0);
      cached_lvol = -1;
    }
    return logdet;
  }
#endif

  RealD S(const GaugeField &U) override {
    GuardedImportGauge(FermOp, U);

    // Reconstruct the full clover block (Mee, or Moo with Parity == Odd) on demand
    // from the compact Diagonal/Triangle storage.  Transient: lives only for this call.
    CloverField CTe(FermOp.DiagonalEven.Grid());
    ReconstructBlock(CTe);

#if defined(GRID_CUDA)
    static const bool use_gpu =
        HasenSwitch("WCF_LOGDET_GPU", true, "0 or 1 (unset or empty = 1, the default).");
    if (use_gpu) {
      RealD logdet = compute_logdet_gpu(CTe);
      FermOp.GaugeGrid()->GlobalSum(logdet);
      RealD action = -RealD(Nf) * logdet;
      std::cout << GridLogMessage << "[" << action_name()
                << "] S = " << action << " (GPU)" << std::endl;
      return action;
    }
#endif

    int DimRep = Impl::Dimension;
    int lvol = CTe.Grid()->lSites();

    std::vector<typename SiteClover::scalar_object> ct_lex(lvol);
    unvectorizeToLexOrdArray(ct_lex, CTe);

    // OMP-parallel over sites.  Each thread keeps its own EigenM scratch and
    // partial logdet sum.  Equivalent at machine precision since logdet is a
    // sum of independent per-site terms.
    RealD logdet = 0.0;
    std::vector<RealD> partial(thread_max(0), 0.0);
    thread_for(site, lvol, {
      Eigen::MatrixXcd EigenM = Eigen::MatrixXcd::Zero(Ns * DimRep, Ns * DimRep);
      for (int j = 0; j < Ns; j++)
        for (int k = 0; k < Ns; k++)
          for (int a = 0; a < DimRep; a++)
            for (int b = 0; b < DimRep; b++)
              EigenM(a + j * DimRep, b + k * DimRep) =
                  std::complex<double>(ct_lex[site]()(j, k)(a, b));
      partial[thread_num(0)] += std::log(std::abs(EigenM.determinant()));
    });
    for (auto &p : partial) logdet += p;

    FermOp.GaugeGrid()->GlobalSum(logdet);
    RealD action = -RealD(Nf) * logdet;
    std::cout << GridLogMessage << "[" << action_name() << "] S = " << action << std::endl;
    return action;
  }

  void deriv(const GaugeField &U, GaugeField &dSdU) override {
    // Default 1; the same result as deriv_cpu.
    static const bool use_gpu =
        HasenSwitch("WCF_LOGDET_DERIV_GPU", true, "0 or 1 (unset or empty = 1, the default).");
    if (use_gpu) { deriv_gpu(U, dSdU); return; }
    deriv_cpu(U, dSdU);
  }

  void deriv_cpu(const GaugeField &U, GaugeField &dSdU) {
    auto t_total0 = usecond();
    auto t_imp0 = usecond();
    GuardedImportGauge(FermOp, U);
    t_import_us_ += usecond() - t_imp0;

    GridBase *fgrid = FermOp.GaugeGrid();

    // Reconstruct Mee^{-1} on even sites (Moo^{-1} on odd sites with Parity == Odd)
    // from compact storage (transient).
    CloverField CTInvEven(FermOp.DiagonalInvEven.Grid());
    ReconstructInvBlock(CTInvEven);

    // The block inverse on its sites, zero on the others -- acts as the "propagator" Lambda.
    auto t_cb0 = usecond();
    CloverField Lambda(fgrid);
    Lambda = Zero();
    CloverSetCheckerboard(Lambda, CTInvEven);  // device-side under HASEN_GRID_DEVICE_CB=1 (clover_cmunu.h)
    t_setcb_us_ += usecond() - t_cb0;

    auto t_lnk0 = usecond();
    std::vector<GaugeLinkField> Ulinks(Nd, fgrid);
    for (int mu = 0; mu < Nd; ++mu)
      Ulinks[mu] = PeekIndex<LorentzIndex>(FermOp.Umu, mu);
    t_links_us_ += usecond() - t_lnk0;

    // Sigma loop: same structure as WilsonCloverHelpers::CloverDeriv (the clover part of
    // MDeriv).  Uses 12-element sigma array (including MinusSigma for nu<mu pairs).
    // csw_t on the planes that contain the temporal direction 3 (XT, YT, ZT), csw_r on
    // the spatial planes, as in the clover term and in CloverDeriv (which tests Tdir, 3 in
    // QCD.h: the literal 3 below and in deriv_gpu is that direction).
    Gamma::Algebra sigma[] = {
        Gamma::Algebra::SigmaXY,
        Gamma::Algebra::SigmaXZ,
        Gamma::Algebra::SigmaXT,
        Gamma::Algebra::MinusSigmaXY,
        Gamma::Algebra::SigmaYZ,
        Gamma::Algebra::SigmaYT,
        Gamma::Algebra::MinusSigmaXZ,
        Gamma::Algebra::MinusSigmaYZ,
        Gamma::Algebra::SigmaZT,
        Gamma::Algebra::MinusSigmaXT,
        Gamma::Algebra::MinusSigmaYT,
        Gamma::Algebra::MinusSigmaZT};

    auto t_cmn0 = usecond();
    // HASEN_GRID_CLOVER_STAPLE_CACHE=1: Cmunu with cached link products (clover_cmunu.h,
    // bit-identical; CloverHelpers::Cmunu is WilsonCloverHelpers<Impl>::Cmunu). Off:
    // CloverHelpers::Cmunu.
    CloverStapleCache<Impl> *cache = nullptr;
    double t_loop0 = 0;
    if (CloverStapleCacheEnabled()) {
      // Only helpers whose Cmunu is WilsonCloverHelpers::Cmunu (not the exponential clover's).
      GRID_ASSERT((std::is_same<CloverHelpers, CompactCloverHelpers<Impl>>::value));
      cache = &CloverStapleCache<Impl>::Instance();
      cache->Prepare(Ulinks);
      t_loop0 = usecond();
    }
    GaugeLinkField force_mu(fgrid), lambda(fgrid);
    GaugeField clover_force(fgrid);
    int count = 0;
    clover_force = Zero();
    for (int mu = 0; mu < 4; mu++) {
      force_mu = Zero();
      for (int nu = 0; nu < 4; nu++) {
        if (mu == nu) continue;

        RealD factor = (nu == 3 || mu == 3) ? 2.0 * FermOp.csw_t
                                             : 2.0 * FermOp.csw_r;
        CloverField Slambda = Gamma(sigma[count]) * Lambda;
        lambda = TraceIndex<SpinIndex>(Slambda);
        if (cache)
          force_mu -= factor * cache->Cmunu(Ulinks, lambda, mu, nu);
        else
          force_mu -= factor * CloverHelpers::Cmunu(Ulinks, lambda, mu, nu);
        count++;
      }
      pokeLorentz(clover_force, Ulinks[mu] * force_mu, mu);
    }
    if (cache) cache->EndPass(usecond() - t_loop0);

    // S = -Nf * ln|det Mee| (Moo with Parity == Odd, throughout).
    // clover_force = Tr(Mee^{-1} dMee/dU) in UdSdU convention.
    // Grid pseudofermion convention: UdSdU = -dS/dU (force opposes gradient).
    // dS/dU = -Nf * clover_force, so UdSdU = +Nf * clover_force.
    dSdU = RealD(Nf) * clover_force;
    t_cmunu_us_ += usecond() - t_cmn0;
    t_total_us_ += usecond() - t_total0;
    n_deriv_++;
  }

  // Half-lattice path, the default (WCF_LOGDET_DERIV_GPU unset or 1). It has no device-specific
  // code, whatever its name: Grid expressions, as deriv_cpu. Two optimisations:
  //   (a) Run Gamma*X and TraceIndex on the reconstructed block inverse on its red-black grid
  //       (Mee^{-1}, or Moo^{-1} with Parity == Odd) directly -- half the lattice traffic vs
  //       deriv_cpu's full-grid path.
  //   (b) Exploit sigma_{nu mu} = -sigma_{mu nu}: only 6 unique sigmas instead of 12.  The
  //       Cmunu loop applies the sign at consumption (nu<mu -> negate).
  // Bit-identical to deriv_cpu (Grid expression templates fuse Gamma+Trace,
  // and the per-site math is the same arithmetic in the same order).
  void deriv_gpu(const GaugeField &U, GaugeField &dSdU) {
    auto t_total0 = usecond();
    auto t_imp0 = usecond();
    GuardedImportGauge(FermOp, U);
    t_import_us_ += usecond() - t_imp0;

    GridBase *fgrid  = FermOp.GaugeGrid();
    GridBase *rbgrid = FermOp.DiagonalInvEven.Grid();

    // Reconstruct Mee^{-1} (Moo^{-1} with Parity == Odd) on the RB grid from compact storage
    // (transient).
    CloverField CTInvEven(rbgrid);
    ReconstructInvBlock(CTInvEven);

    auto t_lnk0 = usecond();
    std::vector<GaugeLinkField> Ulinks(Nd, fgrid);
    for (int mu = 0; mu < Nd; ++mu)
      Ulinks[mu] = PeekIndex<LorentzIndex>(FermOp.Umu, mu);
    t_links_us_ += usecond() - t_lnk0;

    // 6 unique +sigma_{mu nu} for mu<nu.  Index k = sigma_idx[mu][nu] gives the
    // entry; sign is +1 if mu<nu, -1 if mu>nu (since sigma_{nu mu} = -sigma_{mu nu}).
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

    // Build 6 sigma-trace ColourMatrices on the block's RB checkerboard via Grid Lattice
    // expressions.
    // Each is one fused kernel: Gamma(sigma_k) * CTInvEven -> TraceIndex<SpinIndex>.
    auto t_cb0 = usecond();
    std::array<GaugeLinkField, 6> lambda_e{
        GaugeLinkField(rbgrid), GaugeLinkField(rbgrid), GaugeLinkField(rbgrid),
        GaugeLinkField(rbgrid), GaugeLinkField(rbgrid), GaugeLinkField(rbgrid)};
    for (int k = 0; k < 6; ++k) {
      CloverField Slambda_e =
          Gamma(positive_sigma[k]) * CTInvEven;
      lambda_e[k] = TraceIndex<SpinIndex>(Slambda_e);
      // TraceIndex returns a fresh Lattice on the default (Even) checkerboard; carry the block's
      // so setCheckerboard below fills the right sites.  No-op for Even; required for Odd.
      lambda_e[k].Checkerboard() = CTInvEven.Checkerboard();
    }

    // Push to full-grid Lattice<ColourMatrix> (only the block's parity populated,
    // the other = 0) for Cmunu input, as the CPU path.
    std::array<GaugeLinkField, 6> lambda_full{
        GaugeLinkField(fgrid), GaugeLinkField(fgrid), GaugeLinkField(fgrid),
        GaugeLinkField(fgrid), GaugeLinkField(fgrid), GaugeLinkField(fgrid)};
    for (int k = 0; k < 6; ++k) {
      lambda_full[k] = Zero();
      CloverSetCheckerboard(lambda_full[k], lambda_e[k]);  // device-side under HASEN_GRID_DEVICE_CB=1
    }
    t_setcb_us_ += usecond() - t_cb0;

    auto t_cmn0 = usecond();
    // HASEN_GRID_CLOVER_STENCIL=1: the loop below as one PaddedCell exchange per field and
    // site-local kernels (clover_cmunu.h, stage 2), same factors and link product.
    if (CloverStencilEnabled()) {
      GRID_ASSERT((std::is_same<CloverHelpers, CompactCloverHelpers<Impl>>::value));
      RealD sf[4][4];
      for (int mu = 0; mu < 4; mu++)
        for (int nu = 0; nu < 4; nu++) {
          RealD factor = (nu == 3 || mu == 3) ? 2.0 * FermOp.csw_t : 2.0 * FermOp.csw_r;
          sf[mu][nu] = (mu == nu) ? 0.0 : ((mu < nu) ? factor : -factor);
        }
      const GaugeLinkField *lam[6] = {&lambda_full[0], &lambda_full[1], &lambda_full[2],
                                      &lambda_full[3], &lambda_full[4], &lambda_full[5]};
      std::vector<GaugeLinkField> fmu(Nd, fgrid);
      CloverCmunuStencil<Impl>::Instance().ForceMu(Ulinks, lam, sigma_idx, sf, fmu);
      GaugeField clover_force(fgrid);
      clover_force = Zero();
      for (int mu = 0; mu < 4; mu++) pokeLorentz(clover_force, Ulinks[mu] * fmu[mu], mu);
      dSdU = RealD(Nf) * clover_force;
      t_cmunu_us_ += usecond() - t_cmn0;
      t_total_us_ += usecond() - t_total0;
      n_deriv_++;
      return;
    }
    // HASEN_GRID_CLOVER_STAPLE_CACHE=1: Cmunu with cached link products (clover_cmunu.h,
    // bit-identical). Off: CloverHelpers::Cmunu.
    CloverStapleCache<Impl> *cache = nullptr;
    double t_loop0 = 0;
    if (CloverStapleCacheEnabled()) {
      // Only helpers whose Cmunu is WilsonCloverHelpers::Cmunu (not the exponential clover's).
      GRID_ASSERT((std::is_same<CloverHelpers, CompactCloverHelpers<Impl>>::value));
      cache = &CloverStapleCache<Impl>::Instance();
      cache->Prepare(Ulinks);
      t_loop0 = usecond();
    }
    GaugeLinkField force_mu(fgrid);
    GaugeField clover_force(fgrid);
    clover_force = Zero();
    for (int mu = 0; mu < 4; mu++) {
      force_mu = Zero();
      for (int nu = 0; nu < 4; nu++) {
        if (mu == nu) continue;

        RealD factor = (nu == 3 || mu == 3) ? 2.0 * FermOp.csw_t
                                             : 2.0 * FermOp.csw_r;
        // sigma_{nu mu} = -sigma_{mu nu} -> fold the sign into `factor` so we don't need a
        // second (signed) lambda copy.
        RealD signed_factor = (mu < nu) ? factor : -factor;
        int k = sigma_idx[mu][nu];
        if (cache)
          force_mu -= signed_factor * cache->Cmunu(Ulinks, lambda_full[k], mu, nu);
        else
          force_mu -= signed_factor *
                      CloverHelpers::Cmunu(Ulinks, lambda_full[k], mu, nu);
      }
      pokeLorentz(clover_force, Ulinks[mu] * force_mu, mu);
    }
    if (cache) cache->EndPass(usecond() - t_loop0);
    dSdU = RealD(Nf) * clover_force;
    t_cmunu_us_ += usecond() - t_cmn0;
    t_total_us_ += usecond() - t_total0;
    n_deriv_++;
  }

private:
  FermionOperator &FermOp;
  int Nf;
  int Parity;  // Even (default): -Nf ln|det Mee|; Odd: -Nf ln|det Moo|

  // Per-component timers (accumulate across deriv calls; printed on destruct).
  uint64_t n_deriv_ = 0;
  uint64_t t_total_us_  = 0;
  uint64_t t_import_us_ = 0;
  uint64_t t_setcb_us_  = 0;
  uint64_t t_links_us_  = 0;
  uint64_t t_cmunu_us_  = 0;
};

NAMESPACE_END(Grid);
