/*************************************************************************************

    Grid physics library, www.github.com/paboyle/Grid

    Source file: ./lib/qcd/action/pseudofermion/hasen/fast_import.h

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
// Fast ImportGauge for the compact clover operator, header-only. libGrid's compiled
// CompactWilsonCloverFermion::ImportGauge stays the stock computation (it only ends with
// MarkTriangleWritten(-1), for SharedOperatorFields.h); callers reach this path through
// GuardedImportGauge (see Dispatch below).
//
// FastImportGauge(op, U) reproduces CompactWilsonCloverFermion<Impl, CompactCloverHelpers<Impl>>
// ::ImportGauge (CompactWilsonCloverFermionImplementation.h) phase by
// phase, with the stock helper calls in the stock order, and changes two phases behind runtime
// switches (read once from the environment, on iff the value starts with '1', default OFF):
//
//   HASEN_GRID_SHARE_FIELDSTRENGTH=1 (exact). The six field-strength fields depend only on U
//     (WilsonLoops<Impl>::FieldStrength with periodic link shifts; mass, csw and the fermion
//     boundary phases do not enter), so every operator imported at the same U can use the same
//     six fields. One cache per Impl, i.e. per precision: the fp32 operator gets an fp32 field
//     strength computed from its own fp32 U, exactly as stock; an fp64 field strength is never fed
//     to an fp32 operator. Keyed like the import skip (import_guard.h): a shadow copy of the U the six
//     fields were computed from, reuse only if norm2(U_mu - shadow_mu) == 0.0 for every mu.
//     Bitwise-equal U => bitwise-equal field strength => bit-identical import.
//   HASEN_GRID_GPU_CLOVER_INV=1 (roundoff). The stock inversion of the clover term
//     (CompactWilsonCloverHelpers::Invert: a host thread_for with one Eigen 12x12 PartialPivLU
//     inverse per site, plus the device->host->device round trip of the four compact fields that
//     its CpuRead/CpuWrite views force) is replaced by one accelerator_for over sites that
//     rebuilds each site's two 6x6 blocks with Invert's exact index map, inverts each in fp64
//     complex arithmetic (Gauss-Jordan, partial pivoting; for an fp32 operator the fp32 entries are
//     widened to fp64 and the inverse rounded back, as Invert does) and writes the inverse's
//     diagonal and upper triangle back. Same matrix, different algorithm and operation order than
//     Eigen's: roundoff-level differences.
//     The eight checkerboard picks then also run on the device (acceleratorPickCheckerboard, an
//     exact copy) so that the import never moves the clover fields through the host.
//
// Three more switches, each read once, DEFAULT ON (default_on_switch.h: unset, empty or 1 = the
// fast path; 0 = the stock helper calls described above; any other value stops the run with an
// error message and a GRID_ASSERT):
//   HASEN_GRID_FS_STENCIL           the six field-strength fields through a padded stencil
//                                   (FieldStrengthStencil below), bit-identical.
//   HASEN_GRID_FAST_LINKS           the doubled-link store with cached lattice coordinates and
//                                   coalesced peeks (FastWilsonImportGauge), the MP actions' fp32
//                                   gauge copy with a persistent workspace (HasenGaugeToSingle),
//                                   import_guard.h's skip test with coalesced peeks: exact.
//   HASEN_GRID_FUSED_CLOVER_BUILD   the compact clover term in one kernel, no 12x12 CloverField
//                                   (FusedCompactCloverBuild), bit-identical.
//
// With HASEN_GRID_SHARE_OP_FIELDS=1 as well (Grid/qcd/action/fermion/SharedOperatorFields.h),
// operators of one precision share the doubled links and the clover off-diagonal halves. The
// field-strength cache's epoch names U; an import whose shared links / halves already carry that
// epoch skips rewriting them (the field strength is then looked up first). Exact: the skipped
// fields hold the same numbers. Without the field-strength cache every import rewrites them.
//
// Dispatch: GuardedImportGauge (import_guard.h) calls ImportGaugeDispatch, which takes this path
// when either gate is on (composing with HASEN_GRID_IMPORT_SKIP, which decides first whether an
// import happens at all) and otherwise calls the stock op.ImportGauge(U), untouched.
//
// HASEN_GRID_IMPORT_TIMERS=1: one "ImportTimer" line per performed import on the boss rank, with
// phase seconds (accelerator_barrier between phases) and cumulative count/time per precision.
// With both gates off it times the stock call as a whole (stock prints its own phase breakdown
// only at GridLogDebug). The barriers change timing only, never numerics.
//
// Supported operators: exactly two, CompactWilsonCloverFermion<WilsonImplD|WilsonImplF,
// CompactCloverHelpers<...>>; any other type aborts with a message if a gate is on. Open
// boundaries (fixedBoundaries, i.e. a zero time boundary phase) are asserted absent: stock would
// call ModifyBoundaries there, which this path does not reproduce.
//
// Memory (per precision, only with SHARE on): shadow GaugeField + six GaugeLinkFields = ten link
// fields, persistent. The GPU inversion allocates nothing.
//
// Hazards (as the import skip): a field changed in place keeps its Grid pointer, so the shadow
// comparison is the only key; it costs four PeekIndex + subtract + norm2 per import.
#include <Grid/Grid.h>
#include <Grid/qcd/action/pseudofermion/hasen/padded_helpers.h>
#include <cstdlib>
#include <iomanip>
#include <map>
#include <memory>
#include <sstream>
#include <type_traits>

NAMESPACE_BEGIN(Grid);

inline bool FastImportEnv(const char *name) {
  const char *e = std::getenv(name);
  return e && e[0] == '1';
}
inline bool ShareFieldStrengthEnabled() {
  static const bool on = FastImportEnv("HASEN_GRID_SHARE_FIELDSTRENGTH");
  return on;
}
inline bool GpuCloverInvEnabled() {
  static const bool on = FastImportEnv("HASEN_GRID_GPU_CLOVER_INV");
  return on;
}
inline bool ImportTimersEnabled() {
  static const bool on = FastImportEnv("HASEN_GRID_IMPORT_TIMERS");
  return on;
}
inline bool FastImportEnabled() { return ShareFieldStrengthEnabled() || GpuCloverInvEnabled(); }

// True unless the operator shares fields (SharedOperatorFields.h) that another operator has
// written since this one's import. Operators without SharedFieldsCurrent() are always current.
template <class Op>
inline auto SharedFieldsCurrentImpl(const Op &op, int) -> decltype(op.SharedFieldsCurrent()) {
  return op.SharedFieldsCurrent();
}
template <class Op>
inline bool SharedFieldsCurrentImpl(const Op &, long) { return true; }
template <class Op>
inline bool SharedFieldsCurrentFor(const Op &op) { return SharedFieldsCurrentImpl(op, 0); }

// ---- the operator types the fast path supports: compact clover, fp64 and fp32 ----
template <class Op> struct FastImportSupported : std::false_type {};
template <>
struct FastImportSupported<CompactWilsonCloverFermion<WilsonImplD, CompactCloverHelpers<WilsonImplD>>>
    : std::true_type {};
template <>
struct FastImportSupported<CompactWilsonCloverFermion<WilsonImplF, CompactCloverHelpers<WilsonImplF>>>
    : std::true_type {};

// ---- HASEN_GRID_FS_STENCIL, default on: the six field-strength fields
// as one PaddedCell exchange of U and one site-local kernel per field, through a 27-point
// depth-1 GeneralLocalStencil (0, +-d, +a-b for a != b, -a-b for a > b), instead of six
// WilsonLoops::FieldStrength calls (each 9 PeekIndex, ~11 Cshifts and their MPI barriers).
// Each kernel evaluates FieldStrength's statements on the chain's values in the chain's
// association, with HasenOpaque at every former kernel boundary (each Cshift input, each
// materialised adj(), each Lattice assignment):
//   Vup = U_nu(x+mu) (adj(U_mu(x+nu)) adj(U_nu(x)))          StapleUpper
//   Vdn = adj(U_nu(x+mu-nu)) (adj(U_mu(x-nu)) U_nu(x-nu))    StapleLower
//   v = Vup - Vdn;  vu = v u;  FS = u v + vu(x-mu);  FS = 0.125 (FS - adj(FS))
// with v and vu at x-mu recomputed from the links around x-mu. Bit-identical to the chain on
// CUDA builds (HasenOpaque, padded_helpers.h); production/hasen/tests/test_fast_import.cc
// compares the six fields by max |diff| (its FSSTENCIL lines). Also with the switch: the
// field-strength cache's key test reads the links with the coalesced peek (exact copy).
// Memory per call: the padded GaugeField and one padded colour matrix transient; persistent the
// stencil table (27 x 16 B per padded outer site) and Face_exchange's static face buffers for
// the GaugeField type.
inline bool FsStencilEnabled() {
  static const bool on = HasenDefaultOnSwitch("HASEN_GRID_FS_STENCIL");  // default on
  return on;
}

template <class Impl>
class FieldStrengthStencil {
 public:
  typedef typename Impl::GaugeField GaugeField;
  typedef typename Impl::GaugeLinkField GaugeLinkField;

  static FieldStrengthStencil &Instance(GridBase *grid) {
    static FieldStrengthStencil *s = nullptr;  // a previous one (other grid) is leaked on purpose
    if (!s || s->S->grid != grid) s = new FieldStrengthStencil(grid);
    return *s;
  }

  HasenPaddedStencil *S;
  int pt[Nd][Nd][8];  // per (mu,nu), mu > nu: 0, +mu, +nu, -nu, +mu-nu, -mu, -mu+nu, -mu-nu
  double t_pad = 0, t_kernel = 0, t_extract = 0;
  long calls = 0;

  explicit FieldStrengthStencil(GridBase *grid) {
    std::vector<Coordinate> shifts;
    shifts.push_back(HasenPaddedStencil::Shift(-1, 0));
    for (int d = 0; d < Nd; d++) shifts.push_back(HasenPaddedStencil::Shift(d, +1));
    for (int d = 0; d < Nd; d++) shifts.push_back(HasenPaddedStencil::Shift(d, -1));
    for (int a = 0; a < Nd; a++)
      for (int b = 0; b < Nd; b++)
        if (a != b) shifts.push_back(HasenPaddedStencil::Shift(a, +1, b, -1));
    for (int a = 0; a < Nd; a++)
      for (int b = 0; b < a; b++) shifts.push_back(HasenPaddedStencil::Shift(a, -1, b, -1));
    const bool dp = sizeof(typename GaugeField::scalar_type) == sizeof(ComplexD);
    S = new HasenPaddedStencil(grid, shifts, dp ? "FieldStrengthStencil D HASEN_GRID_FS_STENCIL on"
                                                : "FieldStrengthStencil F HASEN_GRID_FS_STENCIL on");
    for (int mu = 0; mu < Nd; mu++)
      for (int nu = 0; nu < mu; nu++) {
        pt[mu][nu][0] = S->Find(HasenPaddedStencil::Shift(-1, 0));
        pt[mu][nu][1] = S->Find(HasenPaddedStencil::Shift(mu, +1));
        pt[mu][nu][2] = S->Find(HasenPaddedStencil::Shift(nu, +1));
        pt[mu][nu][3] = S->Find(HasenPaddedStencil::Shift(nu, -1));
        pt[mu][nu][4] = S->Find(HasenPaddedStencil::Shift(mu, +1, nu, -1));
        pt[mu][nu][5] = S->Find(HasenPaddedStencil::Shift(mu, -1));
        pt[mu][nu][6] = S->Find(HasenPaddedStencil::Shift(nu, +1, mu, -1));
        pt[mu][nu][7] = S->Find(HasenPaddedStencil::Shift(mu, -1, nu, -1));
      }
  }

  struct Args {
    int mu, nu;
    int pt[8];
  };

  // F[i] = WilsonLoops<Impl>::FieldStrength(U, mu_i, nu_i) for the six (mu,nu) of the import.
  void Compute(GaugeLinkField *F[6], const GaugeField &U) {
    static const int pairs[6][2] = {{Zdir, Ydir}, {Zdir, Xdir}, {Ydir, Xdir}, {Tdir, Xdir}, {Tdir, Ydir}, {Tdir, Zdir}};
    double t0 = usecond();
    GaugeField Upad = S->Pad(U);
    double t1 = usecond();
    GridBase *pgrid = S->PaddedGrid();
    GaugeLinkField Fp(pgrid);
    double tk = 0, te = 0;
    for (int i = 0; i < 6; i++) {
      Args A;
      A.mu = pairs[i][0];
      A.nu = pairs[i][1];
      GRID_ASSERT(A.mu > A.nu);
      for (int q = 0; q < 8; q++) A.pt[q] = pt[A.mu][A.nu][q];
      const double ta = usecond();
      {
        autoView(U_v, Upad, AcceleratorRead);
        autoView(F_v, Fp, AcceleratorWrite);
        auto st_v = S->stencil->View(AcceleratorRead);
#define FSS_RD(dir, q) coalescedReadGeneralPermute(U_v[st_v.GetEntry(A.pt[q], ss)->_offset](dir), st_v.GetEntry(A.pt[q], ss)->_permute, Nd)
        accelerator_for(ss, pgrid->oSites(), (size_t)pgrid->Nsimd(), {
          typedef decltype(coalescedRead(U_v[0](0))) M;
          const int mu = A.mu;
          const int nu = A.nu;
          M Unu0 = FSS_RD(nu, 0);      // U_nu(x)
          M UnuM = FSS_RD(nu, 1);      // U_nu(x+mu)
          M UmuN = FSS_RD(mu, 2);      // U_mu(x+nu)
          M UmuN_ = FSS_RD(mu, 3);     // U_mu(x-nu)
          M UnuN_ = FSS_RD(nu, 3);     // U_nu(x-nu)
          M UnuMN_ = FSS_RD(nu, 4);    // U_nu(x+mu-nu)
          M Unu_M = FSS_RD(nu, 5);     // U_nu(x-mu)
          M Umu_M = FSS_RD(mu, 5);     // U_mu(x-mu)
          M UmuNM_ = FSS_RD(mu, 6);    // U_mu(x-mu+nu)
          M UmuM_N_ = FSS_RD(mu, 7);   // U_mu(x-mu-nu)
          M UnuM_N_ = FSS_RD(nu, 7);   // U_nu(x-mu-nu)
          M Umu0 = FSS_RD(mu, 0);      // U_mu(x)
          // v at x
          M a = HasenOpaque(adj(Unu0));
          M b = HasenOpaque(HasenOpaque(adj(UmuN)) * a);
          M vup = HasenOpaque(UnuM * b);
          M e = HasenOpaque(HasenOpaque(adj(UmuN_)) * UnuN_);
          M vdn = HasenOpaque(HasenOpaque(adj(UnuMN_)) * e);
          M v0 = HasenOpaque(vup - vdn);
          // v and vu at x-mu
          M a1 = HasenOpaque(adj(Unu_M));
          M b1 = HasenOpaque(HasenOpaque(adj(UmuNM_)) * a1);
          M vup1 = HasenOpaque(Unu0 * b1);
          M e1 = HasenOpaque(HasenOpaque(adj(UmuM_N_)) * UnuM_N_);
          M vdn1 = HasenOpaque(HasenOpaque(adj(UnuN_)) * e1);
          M v1 = HasenOpaque(vup1 - vdn1);
          M vu1 = HasenOpaque(v1 * Umu_M);
          // FS = (u*v + CshiftLink(vu, mu, -1));  FS = 0.125*(FS - adj(FS));
          M fs = HasenOpaque(Umu0 * v0 + vu1);
          fs = 0.125 * (fs - HasenOpaque(adj(fs)));
          coalescedWrite(F_v[ss](), fs);
        });
#undef FSS_RD
      }
      const double tb = usecond();
      *F[i] = S->Extract(Fp);
      tk += tb - ta;
      te += usecond() - tb;
    }
    t_pad += (t1 - t0) * 1e-6;
    t_kernel += tk * 1e-6;
    t_extract += te * 1e-6;
    calls++;
    if (U.Grid()->IsBoss() && HasenReportNow(calls)) {
      const bool dp = sizeof(typename GaugeField::scalar_type) == sizeof(ComplexD);
      std::cout << GridLogMessage << "[FieldStrengthStencil " << (dp ? "D" : "F") << "] calls=" << calls
                << " pad_s=" << t_pad << " kernel_s=" << t_kernel << " extract_s=" << t_extract
                << " (HASEN_GRID_FS_STENCIL on)" << std::endl;
    }
  }
};

// ---- field strength: the six fields of stock ImportGauge, same (mu, nu) and order ----
template <class Impl>
inline void FastImportFieldStrength(typename Impl::GaugeLinkField *F[6], const typename Impl::GaugeField &U) {
  if (FsStencilEnabled()) {
    FieldStrengthStencil<Impl>::Instance(U.Grid()).Compute(F, U);
    return;
  }
  WilsonLoops<Impl>::FieldStrength(*F[0], U, Zdir, Ydir);  // Bx
  WilsonLoops<Impl>::FieldStrength(*F[1], U, Zdir, Xdir);  // By
  WilsonLoops<Impl>::FieldStrength(*F[2], U, Ydir, Xdir);  // Bz
  WilsonLoops<Impl>::FieldStrength(*F[3], U, Tdir, Xdir);  // Ex
  WilsonLoops<Impl>::FieldStrength(*F[4], U, Tdir, Ydir);  // Ey
  WilsonLoops<Impl>::FieldStrength(*F[5], U, Tdir, Zdir);  // Ez
}

template <class Impl>
struct FieldStrengthCache {
  typedef typename Impl::GaugeField GaugeField;
  typedef typename Impl::GaugeLinkField GaugeLinkField;
  std::unique_ptr<GaugeField> shadow;      // the U the six fields were computed from
  std::unique_ptr<GaugeLinkField> F[6];    // Bx By Bz Ex Ey Ez
  long hits = 0;
  long misses = 0;
  // Names the field in the shadow: new on every miss. Shared operator fields
  // (SharedOperatorFields.h) record it, so a second operator imported at the same U can skip them.
  int64_t epoch = 0;
};
template <class Impl>
inline FieldStrengthCache<Impl> &FieldStrengthCacheFor() {
  static FieldStrengthCache<Impl> c;  // one per Impl = one per precision
  return c;
}

// Fill F[] with the field strength of U from the cache (computing it on a miss). hit = reused.
// epoch (if given) = the cache's epoch after the call, naming U.
template <class Impl>
inline void SharedFieldStrength(const typename Impl::GaugeField &U, const typename Impl::GaugeLinkField *F[6],
                                bool &hit, int64_t *epoch = nullptr) {
  typedef typename Impl::GaugeField GaugeField;
  typedef typename Impl::GaugeLinkField GaugeLinkField;
  auto &c = FieldStrengthCacheFor<Impl>();
  hit = false;
  if (c.shadow && c.shadow->Grid() == U.Grid()) {
    // Exact device-side test, one link direction at a time (as import_guard.h).
    hit = true;
    if (FsStencilEnabled()) {
      // the same test with the coalesced peek (exact copies, same differences, same norm2)
      GaugeLinkField d(U.Grid()), s(U.Grid());
      for (int mu = 0; mu < Nd && hit; ++mu) {
        HasenPeekLorentz(d, U, mu);
        HasenPeekLorentz(s, *c.shadow, mu);
        d = d - s;
        if (norm2(d) != 0.0) hit = false;
      }
    } else {
      for (int mu = 0; mu < Nd && hit; ++mu) {
        auto d = PeekIndex<LorentzIndex>(U, mu);
        d = d - PeekIndex<LorentzIndex>(*c.shadow, mu);
        if (norm2(d) != 0.0) hit = false;
      }
    }
  }
  if (hit) {
    ++c.hits;
  } else {
    if (!c.shadow || c.shadow->Grid() != U.Grid()) {
      c.shadow.reset(new GaugeField(U.Grid()));
      for (int i = 0; i < 6; ++i) c.F[i].reset(new GaugeLinkField(U.Grid()));
    }
    GaugeLinkField *Fw[6];
    for (int i = 0; i < 6; ++i) Fw[i] = c.F[i].get();
    FastImportFieldStrength<Impl>(Fw, U);
    *c.shadow = U;
    ++c.misses;
    ++c.epoch;
  }
  for (int i = 0; i < 6; ++i) F[i] = c.F[i].get();
  if (epoch) *epoch = c.epoch;
}

// ---- GPU inversion of the compact clover term ----
// One SIMD lane of one site (scalar objects): rebuild each 6x6 block exactly as
// CompactWilsonCloverHelpers::Invert does (diagonal entry from `diagonal`, i<j from `triangle`,
// i>j its conjugate; Invert's 12x12 is block diagonal with block b = rows/cols 6b..6b+5), widen to
// fp64, invert in place by Gauss-Jordan with partial pivoting (pivot = largest |a_ik|^2 in the
// column), and store the inverse's diagonal and upper triangle (Invert stores the same entries).
template <class Impl, class sobjD, class sobjT>
accelerator_inline void FastImportInvertLane(const sobjD &d, const sobjT &t, sobjD &di, sobjT &ti) {
  typedef CompactWilsonCloverHelpers<Impl> CH;
  typedef typename sobjD::scalar_type S;  // ComplexD or ComplexF
  typedef typename S::value_type SR;
  constexpr int N = CompactWilsonCloverTypes<Impl>::Nred;  // 6
  for (int b = 0; b < CompactWilsonCloverTypes<Impl>::Nblock; ++b) {
    double ar[N][N], ai[N][N];
    int piv[N];
    for (int i = 0; i < N; ++i) {
      for (int j = 0; j < N; ++j) {
        if (i == j) {
          ar[i][j] = (double)d()(b)(i).real();
          ai[i][j] = (double)d()(b)(i).imag();
        } else if (i < j) {
          ar[i][j] = (double)t()(b)(CH::triangle_index(i, j)).real();
          ai[i][j] = (double)t()(b)(CH::triangle_index(i, j)).imag();
        } else {
          ar[i][j] = (double)t()(b)(CH::triangle_index(i, j)).real();
          ai[i][j] = -(double)t()(b)(CH::triangle_index(i, j)).imag();
        }
      }
    }
    for (int k = 0; k < N; ++k) {
      int p = k;
      double best = ar[k][k] * ar[k][k] + ai[k][k] * ai[k][k];
      for (int i = k + 1; i < N; ++i) {
        const double v = ar[i][k] * ar[i][k] + ai[i][k] * ai[i][k];
        if (v > best) { best = v; p = i; }
      }
      piv[k] = p;
      if (p != k) {
        for (int j = 0; j < N; ++j) {
          double tr = ar[k][j], tq = ai[k][j];
          ar[k][j] = ar[p][j]; ai[k][j] = ai[p][j];
          ar[p][j] = tr;       ai[p][j] = tq;
        }
      }
      // 1/pivot; the pivot slot becomes 1 and is then scaled with the row (in-place inverse)
      const double pr = ar[k][k], pq = ai[k][k];
      const double den = pr * pr + pq * pq;
      const double rr = pr / den, rq = -pq / den;
      ar[k][k] = 1.0; ai[k][k] = 0.0;
      for (int j = 0; j < N; ++j) {
        const double xr = ar[k][j], xq = ai[k][j];
        ar[k][j] = xr * rr - xq * rq;
        ai[k][j] = xr * rq + xq * rr;
      }
      for (int i = 0; i < N; ++i) {
        if (i == k) continue;
        const double fr = ar[i][k], fq = ai[i][k];
        ar[i][k] = 0.0; ai[i][k] = 0.0;
        for (int j = 0; j < N; ++j) {
          ar[i][j] -= fr * ar[k][j] - fq * ai[k][j];
          ai[i][j] -= fr * ai[k][j] + fq * ar[k][j];
        }
      }
    }
    // undo the row interchanges as column interchanges, last first
    for (int k = N - 1; k >= 0; --k) {
      const int p = piv[k];
      if (p == k) continue;
      for (int i = 0; i < N; ++i) {
        double tr = ar[i][k], tq = ai[i][k];
        ar[i][k] = ar[i][p]; ai[i][k] = ai[i][p];
        ar[i][p] = tr;       ai[i][p] = tq;
      }
    }
    for (int i = 0; i < N; ++i) {
      di()(b)(i) = S((SR)ar[i][i], (SR)ai[i][i]);
      for (int j = i + 1; j < N; ++j) ti()(b)(CH::triangle_index(i, j)) = S((SR)ar[i][j], (SR)ai[i][j]);
    }
  }
}

// Site dispatch: under SIMT (device pass) coalescedRead hands each thread its lane's scalar
// object; on the host pass (and on CPU builds) the full SIMD object, inverted lane by lane.
template <class Impl, class objD, class objT>
accelerator_inline void FastImportInvertSite(const objD &d, const objT &t, objD &di, objT &ti) {
#ifdef GRID_SIMT
  FastImportInvertLane<Impl>(d, t, di, ti);
#else
  for (int l = 0; l < objD::Nsimd(); ++l) {
    typename objD::scalar_object ds = extractLane(l, d), dis;
    typename objT::scalar_object ts = extractLane(l, t), tis;
    FastImportInvertLane<Impl>(ds, ts, dis, tis);
    insertLane(l, di, dis);
    insertLane(l, ti, tis);
  }
#endif
}

// Device replacement for CompactWilsonCloverHelpers<Impl>::Invert (same arguments, same outputs).
template <class Impl>
void FastImportInvertCloverDevice(const typename CompactWilsonCloverTypes<Impl>::CloverDiagonalField &diagonal,
                                  const typename CompactWilsonCloverTypes<Impl>::CloverTriangleField &triangle,
                                  typename CompactWilsonCloverTypes<Impl>::CloverDiagonalField &diagonalInv,
                                  typename CompactWilsonCloverTypes<Impl>::CloverTriangleField &triangleInv) {
  conformable(diagonal, diagonalInv);
  conformable(triangle, triangleInv);
  conformable(diagonal, triangle);
  diagonalInv.Checkerboard() = diagonal.Checkerboard();
  triangleInv.Checkerboard() = triangle.Checkerboard();
  autoView(d_v, diagonal, AcceleratorRead);
  autoView(t_v, triangle, AcceleratorRead);
  autoView(di_v, diagonalInv, AcceleratorWrite);
  autoView(ti_v, triangleInv, AcceleratorWrite);
  typedef typename Impl::Simd Simd;
  accelerator_for(ss, diagonal.Grid()->oSites(), Simd::Nsimd(), {
    auto dd = coalescedRead(d_v[ss]);
    auto tt = coalescedRead(t_v[ss]);
    decltype(dd) ddi;
    decltype(tt) tti;
    FastImportInvertSite<Impl>(dd, tt, ddi, tti);
    coalescedWrite(di_v[ss], ddi);
    coalescedWrite(ti_v[ss], tti);
  });
}

// ---- HASEN_GRID_FAST_LINKS, default on: the doubled-link store ----
// FastWilsonImportGauge(op, U) = op.WilsonFermion<Impl>::ImportGauge(U) (libGrid,
// WilsonFermionImplementation.h, isotropic case; with WilsonImpl::DoubleStore inlined),
// statement by statement on the same Lattices, except that
//   * the four LatticeCoordinate fields DoubleStore builds on EVERY import (a host thread_for
//     that calls RankIndexToGlobalCoor -> MPI_Cart_coords per site, then a host-to-device copy)
//     are made once per grid and kept (4 integer fields per grid, persistent);
//   * PeekIndex / PokeIndex are the coalesced copies (padded_helpers.h).
// Every value written is the stock value: bit-identical. Also under the switch:
// HasenGaugeToSingle, the fp32 copy of the gauge field that the MP actions make before their
// fp32 import, as ONE precisionChange of the whole GaugeField with a persistent
// precisionChangeWorkspace (stock: per direction, PeekIndex, precisionChange building its
// workspace on the host every call, PokeIndex); the same double -> float roundings, exact.
// And import_guard.h's skip test reads the links with the coalesced peek.
inline bool FastLinksEnabled() {
  static const bool on = HasenDefaultOnSwitch("HASEN_GRID_FAST_LINKS");  // default on
  return on;
}

// LatticeCoordinate(coor, mu) for mu = 0..Nd-1, kept per grid (coordinates never change).
inline std::vector<Lattice<iScalar<vInteger>>> &CachedLatticeCoordinates(GridBase *grid) {
  static std::map<GridBase *, std::vector<Lattice<iScalar<vInteger>>>> cache;
  auto it = cache.find(grid);
  if (it == cache.end()) {
    std::vector<Lattice<iScalar<vInteger>>> c;
    c.reserve(Nd);
    for (int mu = 0; mu < Nd; mu++) {
      c.emplace_back(grid);
      LatticeCoordinate(c.back(), mu);
    }
    it = cache.emplace(grid, std::move(c)).first;
  }
  return it->second;
}

template <class Impl>
void FastWilsonImportGauge(WilsonFermion<Impl> &op, const typename Impl::GaugeField &_Umu) {
  typedef typename Impl::GaugeField GaugeField;
  typedef typename Impl::GaugeLinkField GaugeLinkField;
  typedef typename Impl::Simd::scalar_type scalar_type;
  GRID_ASSERT(!op.anisotropyCoeff.isAnisotropic);  // the stock anisotropic branch is not reproduced

  GaugeField HUmu(_Umu.Grid());
  HUmu = _Umu * (-0.5);

  // Impl::DoubleStore(GaugeGrid(), Umu, HUmu)
  GridBase *GaugeGrid = op.GaugeGrid();
  conformable(op.Umu.Grid(), GaugeGrid);
  conformable(HUmu.Grid(), GaugeGrid);
  GaugeLinkField U(GaugeGrid);
  GaugeLinkField tmp(GaugeGrid);
  std::vector<Lattice<iScalar<vInteger>>> &coors = CachedLatticeCoordinates(GaugeGrid);
  for (int mu = 0; mu < Nd; mu++) {
    auto pha = op.Params.boundary_phases[mu];
    scalar_type phase(real(pha), imag(pha));
    int L = GaugeGrid->GlobalDimensions()[mu];
    int Lmu = L - 1;
    Lattice<iScalar<vInteger>> &coor = coors[mu];
    HasenPeekLorentz(U, HUmu, mu);
    RealD theta = op.Params.twist_n_2pi_L[mu] * 2 * M_PI / L;
    if (theta != 0.0) {
      scalar_type twphase(::cos(theta), ::sin(theta));
      U = twphase * U;
      std::cout << GridLogMessage << " Twist [" << mu << "] " << op.Params.twist_n_2pi_L[mu] << " phase" << phase
                << std::endl;
    }
    tmp = where(coor == Lmu, phase * U, U);
    HasenPokeLorentz(op.Umu, tmp, mu);
    U = adj(Cshift(U, mu, -1));
    U = where(coor == 0, conjugate(phase) * U, U);
    HasenPokeLorentz(op.Umu, U, mu + 4);
  }
  // checkerboard split, as WilsonFermion::ImportGauge (HASEN_GRID_DEVICE_CB read the same way)
  static const bool device_cb = [](){ const char *e = getenv("HASEN_GRID_DEVICE_CB"); return e && e[0]=='1'; }();
  if (device_cb) {
    acceleratorPickCheckerboard(Even, op.UmuEven, op.Umu, op.UmuEven.Grid()->_checker_dim);
    acceleratorPickCheckerboard(Odd, op.UmuOdd, op.Umu, op.UmuOdd.Grid()->_checker_dim);
  } else {
    pickCheckerboard(Even, op.UmuEven, op.Umu);
    pickCheckerboard(Odd, op.UmuOdd, op.Umu);
  }
  op.MarkLinksWritten(-1);  // shared links: other operators must re-import (SharedOperatorFields.h)
}

// Uf = U in single precision, for the fp32 operator's import (the MP actions' per-direction loop).
template <class GFF, class GFD>
inline void HasenGaugeToSingle(GFF &Uf, const GFD &Ud) {
  if (FastLinksEnabled()) {
    static std::map<std::pair<GridBase *, GridBase *>, precisionChangeWorkspace *> ws;  // never freed
    auto key = std::make_pair(Uf.Grid(), Ud.Grid());
    auto it = ws.find(key);
    if (it == ws.end()) it = ws.emplace(key, new precisionChangeWorkspace(Uf.Grid(), Ud.Grid())).first;
    precisionChange(Uf, Ud, *it->second);
    return;
  }
  typedef Lattice<typename std::remove_reference<decltype(peekIndex<LorentzIndex>(typename GFD::vector_object(), 0))>::type> LinkD;
  typedef Lattice<typename std::remove_reference<decltype(peekIndex<LorentzIndex>(typename GFF::vector_object(), 0))>::type> LinkF;
  LinkD U_d(Ud.Grid());
  LinkF U_f(Uf.Grid());
  for (int mu = 0; mu < Nd; ++mu) {
    U_d = PeekIndex<LorentzIndex>(Ud, mu);
    precisionChange(U_f, U_d);
    PokeIndex<LorentzIndex>(Uf, U_f, mu);
  }
}

// ---- HASEN_GRID_FUSED_CLOVER_BUILD, default on ----
// The compact clover term (op.Diagonal, op.Triangle) straight from the six field-strength
// fields, in one site-local kernel, instead of the stock sequence
//   TmpOriginal  = fillCloverYZ(Bx)*csw_r;  += fillCloverXZ(By)*csw_r;  += fillCloverXY(Bz)*csw_r;
//   TmpOriginal += fillCloverXT(Ex)*csw_t;  += fillCloverYT(Ey)*csw_t;  += fillCloverZT(Ez)*csw_t;
//   InstantiateClover (TmpOriginal += diag_mass);  ConvertLayout(TmpOriginal, Diagonal, Triangle)
// which builds the full 12x12 spin-colour CloverField plus one more CloverField per fill term,
// each written and read several times; under a device-memory cap those transient allocations
// evict other fields to the host. Here
// each of the six spin blocks the compact layout keeps ((0,0),(0,1),(1,1),(2,2),(2,3),(3,3))
// is accumulated as a colour matrix: the fill kernels' values (0, +-F, +-iF), each term
// multiplied by its csw and added in the stock order, + diag_mass on the spin-diagonal blocks,
// with HasenOpaque at the stock's kernel boundaries; then ConvertLayout's index map. Same
// values, same operations: bit-identical on CUDA builds (HasenOpaque); test_fast_import.cc
// compares Diagonal and Triangle with the stock import's. No
// CloverField is allocated (with HASEN_GRID_GPU_CLOVER_INV=1; the host inversion still takes
// one, never opened on the device).
inline bool FusedCloverBuildEnabled() {
  static const bool on = HasenDefaultOnSwitch("HASEN_GRID_FUSED_CLOVER_BUILD");  // default on
  return on;
}

template <class Impl>
void FusedCompactCloverBuild(const typename Impl::GaugeLinkField *const F[6], RealD csw_r, RealD csw_t,
                             RealD diag_mass,
                             typename CompactWilsonCloverTypes<Impl>::CloverDiagonalField &diagonal,
                             typename CompactWilsonCloverTypes<Impl>::CloverTriangleField &triangle) {
  typedef CompactWilsonCloverHelpers<Impl> CH;
  typedef typename Impl::Simd Simd;
  GridBase *grid = F[0]->Grid();
  for (int k = 0; k < 6; k++) conformable(F[k]->Grid(), grid);
  conformable(diagonal.Grid(), grid);
  conformable(triangle.Grid(), grid);
  diagonal.Checkerboard() = 0;  // ConvertLayout copies TmpOriginal's, 0 on the full grid
  triangle.Checkerboard() = 0;
  const typename Impl::GaugeLinkField &F0 = *F[0], &F1 = *F[1], &F2 = *F[2];
  const typename Impl::GaugeLinkField &F3 = *F[3], &F4 = *F[4], &F5 = *F[5];
  autoView(F0_v, F0, AcceleratorRead);
  autoView(F1_v, F1, AcceleratorRead);
  autoView(F2_v, F2, AcceleratorRead);
  autoView(F3_v, F3, AcceleratorRead);
  autoView(F4_v, F4, AcceleratorRead);
  autoView(F5_v, F5, AcceleratorRead);
  autoView(d_v, diagonal, AcceleratorWriteDiscard);
  autoView(t_v, triangle, AcceleratorWriteDiscard);
  accelerator_for(ss, grid->oSites(), Simd::Nsimd(), {
    typedef decltype(coalescedRead(F0_v[ss]())) M;  // one colour matrix
    const M f0 = coalescedRead(F0_v[ss]());  // Bx  (fillCloverYZ, csw_r)
    const M f1 = coalescedRead(F1_v[ss]());  // By  (fillCloverXZ, csw_r)
    const M f2 = coalescedRead(F2_v[ss]());  // Bz  (fillCloverXY, csw_r)
    const M f3 = coalescedRead(F3_v[ss]());  // Ex  (fillCloverXT, csw_t)
    const M f4 = coalescedRead(F4_v[ss]());  // Ey  (fillCloverYT, csw_t)
    const M f5 = coalescedRead(F5_v[ss]());  // Ez  (fillCloverZT, csw_t)
    M zero;
    zeroit(zero);
    decltype(coalescedRead(d_v[ss])) dd;
    decltype(coalescedRead(t_v[ss])) tt;
    // the six kept spin blocks (s_row, s_col)
    const int sr[6] = {0, 0, 1, 2, 2, 3};
    const int sc[6] = {0, 1, 1, 2, 3, 3};
    for (int blk = 0; blk < 6; blk++) {
      const int s_row = sr[blk], s_col = sc[blk];
      // what each fill kernel wrote at (s_row, s_col); zero where it wrote nothing (T = Zero())
      M v[6];
      for (int k = 0; k < 6; k++) v[k] = zero;
      if (s_row != s_col) {  // (0,1) and (2,3)
        v[0] = timesMinusI(f0);                          // YZ: -i Bx at (0,1),(2,3)
        v[1] = -f1;                                      // XZ: -By  at (0,1),(2,3)
        v[3] = (s_row == 0) ? timesI(f3) : timesMinusI(f3);  // XT: i Ex at (0,1), -i Ex at (2,3)
        v[4] = (s_row == 0) ? (M)(-f4) : f4;             // YT: -Ey at (0,1), Ey at (2,3)
      } else {
        // XY: -i Bz at (0,0),(2,2), i Bz at (1,1),(3,3)
        v[2] = (s_row == 0 || s_row == 2) ? timesMinusI(f2) : timesI(f2);
        // ZT: i Ez at (0,0),(3,3), -i Ez at (1,1),(2,2)
        v[5] = (s_row == 0 || s_row == 3) ? timesI(f5) : timesMinusI(f5);
      }
      M acc = HasenOpaque(HasenOpaque(v[0]) * csw_r);       // TmpOriginal  = fill * csw_r
      acc = HasenOpaque(acc + HasenOpaque(v[1]) * csw_r);   // TmpOriginal += fill * csw_r
      acc = HasenOpaque(acc + HasenOpaque(v[2]) * csw_r);
      acc = HasenOpaque(acc + HasenOpaque(v[3]) * csw_t);   // TmpOriginal += fill * csw_t
      acc = HasenOpaque(acc + HasenOpaque(v[4]) * csw_t);
      acc = HasenOpaque(acc + HasenOpaque(v[5]) * csw_t);
      if (s_row == s_col) acc = acc + diag_mass;            // InstantiateClover: Clover += diag_mass
      // ConvertLayout's map
      const int block = s_row / Nhs;
      const int s_row_block = s_row % Nhs;
      const int s_col_block = s_col % Nhs;
      for (int c_row = 0; c_row < Nc; c_row++)
        for (int c_col = 0; c_col < Nc; c_col++) {
          const int i = s_row_block * Nc + c_row;
          const int j = s_col_block * Nc + c_col;
          if (i == j) dd()(block)(i) = acc()(c_row, c_col);
          else if (i < j) tt()(block)(CH::triangle_index(i, j)) = acc()(c_row, c_col);
        }
    }
    coalescedWrite(d_v[ss], dd);
    coalescedWrite(t_v[ss], tt);
  });
}

// ---- the import itself ----
template <class Impl>
void FastImportGaugeCompact(CompactWilsonCloverFermion<Impl, CompactCloverHelpers<Impl>> &op,
                            const typename Impl::GaugeField &U, bool share, bool gpuinv, bool timers) {
  typedef CompactWilsonCloverFermion<Impl, CompactCloverHelpers<Impl>> Op;
  typedef WilsonCloverHelpers<Impl> Helpers;
  typedef CompactWilsonCloverHelpers<Impl> CompactHelpers;
  typedef CompactCloverHelpers<Impl> CloverHelpers;
  typedef typename Impl::GaugeLinkField GaugeLinkField;
  typedef typename Op::CloverField CloverField;

  // Stock calls ModifyBoundaries when fixedBoundaries (open BC); not reproduced here.
  GRID_ASSERT(!op.fixedBoundaries);

  double t0 = usecond();
  conformable(U.Grid(), op.GaugeGrid());
  GridBase *grid = U.Grid();
  WilsonFermion<Impl> &base = op;

  // Shared operator fields (HASEN_GRID_SHARE_OP_FIELDS=1, SharedOperatorFields.h) are keyed by the
  // field-strength cache's epoch, so they need the cache (share). The field strength then comes
  // first, to know the epoch before the links; otherwise the stock order, links first.
  const bool opshare = share && op.LinksShared();
  bool hit = false;
  int64_t epoch = -1;
  bool links_reused = false;
  double wilson_s = 0.0, fieldstrength_s = 0.0;
  std::unique_ptr<GaugeLinkField> own[6];
  const GaugeLinkField *F[6];

  // Doubled-link store: the base-class import by qualified name (no virtual dispatch), skipped
  // when the shared links already hold this U.
  auto import_links = [&]() {
    const double a = usecond();
    if (opshare && op.LinksTag().epoch == epoch) {
      op.MarkLinksSeen();
      links_reused = true;
    } else {
      if (FastLinksEnabled()) FastWilsonImportGauge<Impl>(base, U);  // HASEN_GRID_FAST_LINKS on (default)
      else base.WilsonFermion<Impl>::ImportGauge(U);
      if (opshare) op.LinksTag().epoch = epoch;
    }
    if (timers) accelerator_barrier();
    wilson_s = (usecond() - a) / 1.0e6;
  };
  // Field strength: shared (cache) or per import (stock).
  auto field_strength = [&]() {
    const double a = usecond();
    if (share) {
      SharedFieldStrength<Impl>(U, F, hit, &epoch);
    } else {
      GaugeLinkField *Fw[6];
      for (int i = 0; i < 6; ++i) {
        own[i].reset(new GaugeLinkField(grid));
        Fw[i] = own[i].get();
      }
      FastImportFieldStrength<Impl>(Fw, U);
      for (int i = 0; i < 6; ++i) F[i] = own[i].get();
    }
    if (timers) accelerator_barrier();
    fieldstrength_s = (usecond() - a) / 1.0e6;
  };
  if (opshare) {
    field_strength();
    import_links();
  } else {
    import_links();
    field_strength();
  }
  double t2 = usecond();

  // Clover term, exactly the stock expressions (csw_r, csw_t already carry the 0.5).
  // HASEN_GRID_FUSED_CLOVER_BUILD on (default): the same values from one kernel, no CloverField (above).
  // TmpInverse is never opened by CompactCloverHelpers (InstantiateClover and InvertClover
  // ignore it); the fused path makes one only for the host inversion's signature.
  std::unique_ptr<CloverField> TmpInverse;
  double t3, t4;
  if (FusedCloverBuildEnabled()) {
    FusedCompactCloverBuild<Impl>(F, op.csw_r, op.csw_t, op.diag_mass, op.Diagonal, op.Triangle);
    if (timers) accelerator_barrier();
    t3 = t4 = usecond();
  } else {
    CloverField TmpOriginal(grid);
    TmpInverse.reset(new CloverField(grid));
    TmpOriginal  = Helpers::fillCloverYZ(*F[0]) * op.csw_r;
    TmpOriginal += Helpers::fillCloverXZ(*F[1]) * op.csw_r;
    TmpOriginal += Helpers::fillCloverXY(*F[2]) * op.csw_r;
    TmpOriginal += Helpers::fillCloverXT(*F[3]) * op.csw_t;
    TmpOriginal += Helpers::fillCloverYT(*F[4]) * op.csw_t;
    TmpOriginal += Helpers::fillCloverZT(*F[5]) * op.csw_t;
    if (timers) accelerator_barrier();
    t3 = usecond();

    CloverHelpers::InstantiateClover(TmpOriginal, *TmpInverse, op.csw_t, op.diag_mass);
    CompactHelpers::ConvertLayout(TmpOriginal, op.Diagonal, op.Triangle);
    if (timers) accelerator_barrier();
    t4 = usecond();
  }

  if (gpuinv) {
    FastImportInvertCloverDevice<Impl>(op.Diagonal, op.Triangle, op.DiagonalInv, op.TriangleInv);
  } else {
    if (!TmpInverse) TmpInverse.reset(new CloverField(grid));
    CloverHelpers::InvertClover(*TmpInverse, op.Diagonal, op.Triangle, op.DiagonalInv, op.TriangleInv,
                                op.fixedBoundaries);
  }
  if (timers) accelerator_barrier();
  double t5 = usecond();

  // Shared off-diagonal halves: skipped when they already hold this U's (mass-independent).
  const bool trishare = opshare && op.TriangleShared();
  const bool tri_reused = trishare && op.TriangleTag().epoch == epoch;
  if (gpuinv) {
    // Device-resident import: the eight checkerboard copies on the device as well. The stock
    // pickCheckerboard is a host thread_for (CpuWrite/CpuRead views, Lattice_transfer.h); after the
    // device inversion it would force a device->host copy of the four full fields here and a
    // host->device copy of the eight half fields at their next device use.
    // acceleratorPickCheckerboard (same header) is the same element copy on the device: exact.
    acceleratorPickCheckerboard(Even, op.DiagonalEven,    op.Diagonal);
    if (!tri_reused) acceleratorPickCheckerboard(Even, op.TriangleEven,    op.Triangle);
    acceleratorPickCheckerboard(Odd,  op.DiagonalOdd,     op.Diagonal);
    if (!tri_reused) acceleratorPickCheckerboard(Odd,  op.TriangleOdd,     op.Triangle);
    acceleratorPickCheckerboard(Even, op.DiagonalInvEven, op.DiagonalInv);
    acceleratorPickCheckerboard(Even, op.TriangleInvEven, op.TriangleInv);
    acceleratorPickCheckerboard(Odd,  op.DiagonalInvOdd,  op.DiagonalInv);
    acceleratorPickCheckerboard(Odd,  op.TriangleInvOdd,  op.TriangleInv);
  } else {
    pickCheckerboard(Even, op.DiagonalEven,    op.Diagonal);
    if (!tri_reused) pickCheckerboard(Even, op.TriangleEven,    op.Triangle);
    pickCheckerboard(Odd,  op.DiagonalOdd,     op.Diagonal);
    if (!tri_reused) pickCheckerboard(Odd,  op.TriangleOdd,     op.Triangle);
    pickCheckerboard(Even, op.DiagonalInvEven, op.DiagonalInv);
    pickCheckerboard(Even, op.TriangleInvEven, op.TriangleInv);
    pickCheckerboard(Odd,  op.DiagonalInvOdd,  op.DiagonalInv);
    pickCheckerboard(Odd,  op.TriangleInvOdd,  op.TriangleInv);
  }
  if (tri_reused) {
    op.MarkTriangleSeen();
  } else {
    op.MarkTriangleWritten(trishare ? epoch : -1);
  }
  if (timers) {
    accelerator_barrier();
    double t6 = usecond();
    static long n = 0;
    static double cum = 0.0;
    ++n;
    cum += (t6 - t0) / 1.0e6;
    if (grid->IsBoss()) {
      // Formatted in a local stream: std::cout's flags and precision stay as the caller set them.
      const bool dp = std::is_same<Impl, WilsonImplD>::value;
      std::ostringstream s;
      s << std::fixed << std::setprecision(6) << "ImportTimer fast prec=" << (dp ? "D" : "F")
        << " fs=" << (share ? (hit ? "hit" : "miss") : "own") << " inv=" << (gpuinv ? "gpu" : "host")
        << " wilson_s=" << wilson_s << " fieldstrength_s=" << fieldstrength_s
        << " fill_s=" << (t3 - t2) / 1e6 << " inst_convert_s=" << (t4 - t3) / 1e6
        << " invert_s=" << (t5 - t4) / 1e6 << " pick_s=" << (t6 - t5) / 1e6
        << " total_s=" << (t6 - t0) / 1e6 << " n=" << n << " cum_total_s=" << cum;
      if (opshare) s << " links=" << (links_reused ? "reused" : "import") << " tri=" << (tri_reused ? "reused" : "pick");
      std::cout << GridLogMessage << s.str() << std::endl;
    }
  }
}

template <class Op, bool ok = FastImportSupported<Op>::value>
struct FastImportDispatch {
  template <class GF>
  static void run(Op &, const GF &, bool, bool, bool) {
    std::cout << GridLogError << "FastImportGauge: unsupported operator type; HASEN_GRID_SHARE_FIELDSTRENGTH"
              << " and HASEN_GRID_GPU_CLOVER_INV support only CompactWilsonCloverFermion<WilsonImplD|F,"
              << " CompactCloverHelpers>" << std::endl;
    GRID_ASSERT(0);
  }
};
template <class Op>
struct FastImportDispatch<Op, true> {
  template <class GF>
  static void run(Op &op, const GF &U, bool share, bool gpuinv, bool timers) {
    FastImportGaugeCompact(op, U, share, gpuinv, timers);
  }
};

// Explicit switches (unit test); FastImportGauge reads them from the environment.
template <class Op, class GF>
inline void FastImportGaugeWith(Op &op, const GF &U, bool share, bool gpuinv, bool timers) {
  FastImportDispatch<Op>::run(op, U, share, gpuinv, timers);
}
template <class Op, class GF>
inline void FastImportGauge(Op &op, const GF &U) {
  FastImportGaugeWith(op, U, ShareFieldStrengthEnabled(), GpuCloverInvEnabled(), ImportTimersEnabled());
}

// What GuardedImportGauge calls for a performed import. Both gates off: the stock op.ImportGauge
// (timed as a whole under HASEN_GRID_IMPORT_TIMERS=1).
template <class Op, class GF>
inline void ImportGaugeDispatch(Op &op, const GF &U) {
  if (FastImportEnabled()) {
    FastImportGauge(op, U);
    return;
  }
  if (!ImportTimersEnabled()) {
    op.ImportGauge(U);
    return;
  }
  accelerator_barrier();
  const double t0 = usecond();
  op.ImportGauge(U);
  accelerator_barrier();
  const double t1 = usecond();
  static long n = 0;
  static double cum = 0.0;
  ++n;
  cum += (t1 - t0) / 1.0e6;
  if (U.Grid()->IsBoss()) {
    const bool dp = sizeof(typename GF::scalar_type) == sizeof(ComplexD);
    std::ostringstream s;
    s << std::fixed << std::setprecision(6) << "ImportTimer stock prec=" << (dp ? "D" : "F")
      << " total_s=" << (t1 - t0) / 1e6 << " n=" << n << " cum_total_s=" << cum;
    std::cout << GridLogMessage << s.str() << std::endl;
  }
}

NAMESPACE_END(Grid);
