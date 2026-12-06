// hmc_reversibility.h  (pure-Grid HMC driver: MD reversibility test, validation runs only)
//
// HASEN_GRID_REVERSIBILITY=1 runs every trajectory as
//
//   refresh (momenta + pseudofermion heatbath, ONCE)  -> save P0, H0 (U0 = the chain state)
//   integrate forward                                 -> U1, P1, H1 = S(U1)
//   accept/reject on H1 - H0 (stock Metropolis, the sRNG draw at the stock place)
//   turning point: the backward leg starts as a NEW trajectory for the multigrid setup
//   flip P, integrate back                            -> U2, P2, H2 = S(U2)
//   compare (U2, -P2) with (U0, P0), print one [Reversibility] line
//   continue the chain from U1 if accepted, else from U0 (never from U2)
//
// i.e. Chroma's ReverseCheckP (lib/update/molecdyn/hmc/abs_hmc.h, ReverseCheckFrequency 1): the
// reverse check runs after the accept/reject and does not change which state the chain takes.
// The backward leg draws no random number (no refresh; the multigrid setup reseeds its own
// RNGs), so the chain's RNG streams are those of a run without the test. It does leave the
// solver state of the backward leg behind (the multigrid generations, any rebuild it made), so
// a run with the test is a validation run, not a production run.
//
// The backward leg as a new trajectory (branch hmc-reversibility-v2): the multigrid setup's
// history is what the test measures, so at the turning point the driver's hook does to the
// hierarchy what the end of a trajectory does in a chain, GridMGHierarchy::NoteTrajectoryEnd
// (the GridMGTrajResetObserver's call). With GRID_MG_TRAJ_RESET=1 (the default since branch
// mg-rf-default; RF, C) the backward leg's first multigrid solve, its first force at U1,
// therefore builds cold, as the next trajectory's first solve would at U1 in a chain; with
// GRID_MG_TRAJ_RESET=0 (A) the setup carries over as A's does from one trajectory to the next, a
// pending soft trigger included (executed at the backward leg's first gauge import, as at the
// next trajectory's). The log shows every setup action of both legs
// (the hierarchy's "build #", "recoarsen #", "refresh #" lines, between the [Reversibility]
// markers), and the hierarchy's counts at the start of the forward leg, at the turning point and
// at the end of the backward leg. The forward leg is exactly a trajectory of a run without the
// test.
//
// Nothing else is reset between the legs: the pseudofermions keep their heatbath values (refresh
// is called once). The forward and backward legs
// call the same Integrator::integrate, whose step is palindromic (MinimumNorm2, ForceGradient,
// nested levels), so with flipped momenta it runs the forward sequence in reverse. Smearing is
// a function of the thin links only (stout chain rule, and the batched pullback of
// HASEN_GRID_BATCH_SMEAR sums the same terms in a fixed order); before the backward leg the
// smeared fields are recomputed from U1 as refresh() does from U0 before the forward leg
// (integrate ends with a reunitarisation after its last set_Field).
//
// HASEN_GRID_REVERSIBILITY_MG_REBUILD=1 (needs the Grid-MG hierarchy): at the turning point the
// driver's hook also marks the hierarchy for a soft-tier action (GRID_MG_SOFT_ACTION: a rebuild
// with =rebuild, a warm refresh by default; executed at the next gauge import, the backward
// leg's first force), so the backward leg runs on a setup made at U1 while the forward leg ran
// on the one built at U0: a deliberately history-dependent force, to show the test sees it.
// With GRID_MG_TRAJ_RESET=1 (the default) the turning point's cold rebuild consumes that action,
// so the switch acts only with GRID_MG_TRAJ_RESET=0 (A: GRID_MG_SOFT_ACTION=rebuild
// GRID_MG_TRAJ_RESET=0).
//
// Quantities (Chroma names, lcm_hmc.h reverseCheckMetrics and abs_hmc.h):
//   dU = U2 - U0, dP = (-P2) - P0 (momenta flipped back, as Chroma does), per link (x, mu),
//   |.| the Frobenius norm of the 3x3 matrix, N = Nd * V links:
//     max  = max_{x,mu} |d_mu(x)|
//     mean = (1/N) sum_{x,mu} |d_mu(x)|
//     rms  = sqrt( (1/N) sum_{x,mu} |d_mu(x)|^2 )
//     chroma = (1/N) sum_mu sqrt( sum_x |d_mu(x)|^2 )   = Chroma's DeltaQPerSite / DeltaPPerSite
//   chroma ~ rms / sqrt(V): it is NOT volume independent; compare volumes through rms.
//   Momenta: Grid's CPS MD time (HMC_MOMENTUM_DENOMINATOR = 2, KE = |P|^2 / 2) against Chroma's
//   KE = |P|^2 (exact_hamiltonian.h mesKE), so P_Grid = sqrt(2) P_Chroma. dP max/mean/rms are in
//   Grid units; dP chroma is divided by sqrt(HMC_MOMENTUM_DENOMINATOR), i.e. in Chroma's units.
//   dH_fwd = H1 - H0 (the trajectory's dH), ddH = H2 - H0 (signed; Chroma prints |ddH|), split
//   into ddKE = KE2 - KE0 and ddPE = ddH - ddKE.
//
// Switch off (unset, empty or 0): this file is not used; the driver calls
// HybridMonteCarlo::evolve as before. The loop below repeats HybridMonteCarlo::evolve and
// evolve_hmc_step (Grid/qcd/hmc/HMC.h, upstream develop 3232b438) line for line, with the same
// log lines, so the forward leg prints and computes exactly what a run without the test does.
// PerformRandomShift is not repeated: the driver sets it false and HMC.h compiles it out.

#pragma once

#include <Grid/Grid.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <functional>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace Grid {

struct HmcReversibilitySwitches {
  bool on = false;          // HASEN_GRID_REVERSIBILITY
  bool mg_rebuild = false;  // HASEN_GRID_REVERSIBILITY_MG_REBUILD

  // Strict parse, as the driver's other switches: unset, empty or 0 = off; 1 = on; else exit.
  static bool Gate(const char *name)
  {
    const char *v = std::getenv(name);
    if (v == nullptr || *v == '\0') return false;
    const std::string s(v);
    if (s == "1") return true;
    if (s == "0") return false;
    std::cerr << name << "=" << v << ": must be 0 or 1." << std::endl;
    exit(EXIT_FAILURE);
    return false;
  }
  static HmcReversibilitySwitches FromEnv()
  {
    HmcReversibilitySwitches s;
    s.on = Gate("HASEN_GRID_REVERSIBILITY");
    s.mg_rebuild = Gate("HASEN_GRID_REVERSIBILITY_MG_REBUILD");
    if (s.mg_rebuild && !s.on) {
      std::cerr << "HASEN_GRID_REVERSIBILITY_MG_REBUILD=1 needs HASEN_GRID_REVERSIBILITY=1."
                << std::endl;
      exit(EXIT_FAILURE);
    }
    return s;
  }
};

struct HmcReversibilityStats {
  RealD max = 0.0, mean = 0.0, rms = 0.0, chroma = 0.0;
};

// The driver's hooks into its solver state (all optional; empty without the Grid-MG hierarchy).
//   turning_point  runs between the legs: the end of a trajectory for the multigrid setup
//                  (NoteTrajectoryEnd), plus the deliberate rebuild of _MG_REBUILD
//   turning_desc   one line saying what turning_point does in this run
//   mg_state       the hierarchy's counts (builds, recoarsens, refreshes, generation), logged at
//                  the start of the forward leg, at the turning point and at the end
struct HmcReversibilityHooks {
  std::function<void()> turning_point;
  std::string turning_desc;
  std::function<std::string()> mg_state;
};

// Per-link statistics of a gauge-shaped field d (definitions in the file header).
template <class Field>
HmcReversibilityStats HmcReversibilityLinkStats(const Field &d)
{
  GridBase *grid = d.Grid();
  const RealD nlinks = RealD(Nd) * RealD(grid->gSites());
  RealD sum_abs = 0.0, sum_sq = 0.0, max_sq = 0.0, chroma = 0.0;
  for (int mu = 0; mu < Nd; ++mu) {
    auto dmu = PeekIndex<LorentzIndex>(d, mu);
    const RealD n2 = norm2(dmu);  // sum_x |d_mu(x)|^2, Grid's deterministic reduction
    chroma += std::sqrt(n2);
    sum_sq += n2;

    typedef typename decltype(dmu)::vector_object vobj;
    typedef typename vobj::tensor_reduced vscalar;
    typedef typename vscalar::scalar_object scalar;
    Lattice<vscalar> ln2 = localNorm2(dmu);
    RealD s = 0.0, m = 0.0;
    {
      autoView(ln2_v, ln2, CpuRead);  // one host view for the loop, as maxLocalNorm2
      for (int l = 0; l < grid->lSites(); ++l) {
        Coordinate coor;
        scalar val;
        grid->LocalIndexToLocalCoor(l, coor);
        peekLocalSite(val, ln2_v, coor);
        const RealD r = real(TensorRemove(val));
        s += std::sqrt(r);
        m = std::max(m, r);
      }
    }
    grid->GlobalSum(s);
    grid->GlobalMax(m);
    sum_abs += s;
    max_sq = std::max(max_sq, m);
  }
  HmcReversibilityStats st;
  st.max = std::sqrt(max_sq);
  st.mean = sum_abs / nlinks;
  st.rms = std::sqrt(sum_sq / nlinks);
  st.chroma = chroma / nlinks;
  return st;
}

// HybridMonteCarlo::metropolis_test (private there), verbatim: same sRNG draw, same lines.
inline bool HmcReversibilityMetropolis(const RealD DeltaH, GridSerialRNG &sRNG)
{
  RealD rn_test;
  RealD prob = std::exp(-DeltaH);
  random(sRNG, rn_test);

  std::cout << GridLogHMC << "--------------------------------------------------\n";
  std::cout << GridLogHMC << "exp(-dH) = " << prob << "  Random = " << rn_test << "\n";
  std::cout << GridLogHMC << "Acc. Probability = " << ((prob < 1.0) ? prob : 1.0) << "\n";

  if ((prob > 1.0) || (rn_test <= prob)) {  // accepted
    std::cout << GridLogHMC << "Metropolis_test -- ACCEPTED\n";
    std::cout << GridLogHMC << "--------------------------------------------------\n";
    return true;
  } else {  // rejected
    std::cout << GridLogHMC << "Metropolis_test -- REJECTED\n";
    std::cout << GridLogHMC << "--------------------------------------------------\n";
    return false;
  }
}

// HybridMonteCarlo::evolve with the reversibility test in every trajectory (file header).
// hooks.turning_point, if set, runs between the legs (the driver's multigrid hook).
template <class IntegratorType>
void EvolveWithReversibilityTest(
    const HMCparameters &Params, IntegratorType &TheIntegrator, GridSerialRNG &sRNG,
    GridParallelRNG &pRNG,
    const std::vector<HmcObservable<typename IntegratorType::Field> *> &Observables,
    typename IntegratorType::Field &Ucur, const HmcReversibilityHooks &hooks)
{
  const std::function<void()> &turning_point = hooks.turning_point;
  auto mg_line = [&hooks](int t, const char *where) {
    if (hooks.mg_state)
      std::cout << GridLogMessage << "[Reversibility] traj " << t << ": " << where << ": "
                << hooks.mg_state() << std::endl;
  };
  typedef typename IntegratorType::Field Field;
  typedef typename IntegratorType::FieldImplementation FieldImplementation;
  GridBase *grid = Ucur.Grid();

  Field Ucopy(grid);  // the evolved copy, as HybridMonteCarlo::evolve
  Field Ufwd(grid);   // the forward leg's end point U1: the chain's candidate
  Field P0(grid);     // the momenta after the refresh
  Field diff(grid);

  auto kinetic = [](Field &P) -> RealD {
    return -FieldImplementation::FieldSquareNorm(P) / HMC_MOMENTUM_DENOMINATOR;
  };

  Params.print_parameters();
  TheIntegrator.print_actions();
  std::cout << GridLogMessage << "[Reversibility] HASEN_GRID_REVERSIBILITY=1: every trajectory "
            << "runs forward, flips the momenta and runs back with the same pseudofermions, the "
            << "backward leg starting as a new trajectory for the solver setup; the chain "
            << "continues from the forward leg after the accept/reject (validation run). Turning "
            << "point: " << (hooks.turning_desc.empty() ? std::string("nothing (no multigrid)")
                                                         : hooks.turning_desc)
            << std::endl;

  unsigned int FinalTrajectory =
      Params.Trajectories + Params.NoMetropolisUntil + Params.StartTrajectory;

  for (int traj = Params.StartTrajectory; traj < FinalTrajectory; ++traj) {

    std::cout << GridLogHMC << "-- # Trajectory = " << traj << "\n";

    if (traj < Params.StartTrajectory + Params.NoMetropolisUntil) {
      std::cout << GridLogHMC << "-- Thermalization" << std::endl;
    }

    double t0 = usecond();
    Ucopy = Ucur;
    Field &U = Ucopy;

    // ---------------- forward leg: evolve_hmc_step, line for line ----------------------------
    TheIntegrator.reset_timer();
    mg_line(traj + 1, "forward leg start (before the refresh)");

    std::cout << GridLogMessage << "--------------------------------------------------\n";
    std::cout << GridLogMessage << "Refresh momenta and pseudofermions";
    TheIntegrator.refresh(U, sRNG, pRNG);
    std::cout << GridLogMessage << "--------------------------------------------------\n";

    std::cout << GridLogMessage << "--------------------------------------------------\n";
    std::cout << GridLogMessage << "Compute initial action";
    RealD H0 = TheIntegrator.Sinitial(U);
    std::cout << GridLogMessage << "--------------------------------------------------\n";

    std::streamsize current_precision = std::cout.precision();
    std::cout.precision(15);
    std::cout << GridLogHMC << "Total H before trajectory = " << H0 << "\n";
    std::cout.precision(current_precision);

    P0 = TheIntegrator.P;  // after the momentum refresh and the pseudofermion heatbath
    const RealD KE0 = kinetic(P0);

    std::cout << GridLogMessage << "--------------------------------------------------\n";
    std::cout << GridLogMessage << " Molecular Dynamics evolution ";
    TheIntegrator.integrate(U);
    std::cout << GridLogMessage << "--------------------------------------------------\n";

    std::cout << GridLogMessage << "--------------------------------------------------\n";
    std::cout << GridLogMessage << "Compute final action";
    RealD H1 = TheIntegrator.S(U);
    std::cout << GridLogMessage << "--------------------------------------------------\n";

    std::cout.precision(15);
    std::cout << GridLogHMC << "--------------------------------------------------\n";
    std::cout << GridLogHMC << "Total H after trajectory  = " << H1 << "  dH = " << H1 - H0 << "\n";
    std::cout << GridLogHMC << "--------------------------------------------------\n";
    std::cout.precision(current_precision);

    const RealD DeltaH = H1 - H0;

    // Metropolis-Hastings test, as HybridMonteCarlo::evolve, before the backward leg (Chroma's
    // order); the backward leg draws no random number.
    bool accept = true;
    if (Params.MetropolisTest && traj >= Params.StartTrajectory + Params.NoMetropolisUntil) {
      accept = HmcReversibilityMetropolis(DeltaH, sRNG);
    } else {
      std::cout << GridLogHMC << "Skipping Metropolis test" << std::endl;
    }
    Ufwd = U;
    double t1 = usecond();

    // ---------------- backward leg: flip, integrate back, a new trajectory for the solver -----
    mg_line(traj + 1, "turning point (end of the forward leg)");
    std::cout << GridLogMessage << "[Reversibility] traj " << traj + 1
              << ": backward leg (momenta flipped, same pseudofermions; a new trajectory for the"
              << " solver setup)" << std::endl;
    if (turning_point) {
      std::cout << GridLogMessage << "[Reversibility] traj " << traj + 1 << ": turning point: "
                << hooks.turning_desc << std::endl;
      turning_point();
    }
    TheIntegrator.Smearer.set_Field(U);  // smeared fields of U1, as refresh() does for U0
    TheIntegrator.reverse_momenta();
    TheIntegrator.integrate(U);
    RealD H2 = TheIntegrator.S(U);
    const RealD KE2 = kinetic(TheIntegrator.P);
    double t2 = usecond();
    mg_line(traj + 1, "end of the backward leg");

    diff = U - Ucur;  // U2 - U0
    const HmcReversibilityStats sU = HmcReversibilityLinkStats(diff);
    diff = TheIntegrator.P + P0;  // -( (-P2) - P0 ): same norms
    const HmcReversibilityStats sP = HmcReversibilityLinkStats(diff);
    const RealD pscale = 1.0 / std::sqrt(HMC_MOMENTUM_DENOMINATOR);  // Grid -> Chroma momenta

    const RealD ddH = H2 - H0;
    const RealD ddKE = KE2 - KE0;
    {
      std::ostringstream os;
      os << std::scientific << std::setprecision(4);
      os << "[Reversibility] traj " << traj + 1 << ": dU max " << sU.max << " mean " << sU.mean
         << " dP max " << sP.max << " mean " << sP.mean << std::setprecision(9)
         << " dH_fwd " << DeltaH << " ddH " << ddH << std::setprecision(4)
         << " | chroma dQ " << sU.chroma << " dP " << sP.chroma * pscale << " |ddH| "
         << std::fabs(ddH);
      std::cout << GridLogMessage << os.str() << std::endl;
    }
    {
      std::ostringstream os;
      os << std::setprecision(15) << "[Reversibility] traj " << traj + 1 << " detail: H0 " << H0
         << " H1 " << H1 << " H2 " << H2 << std::scientific << std::setprecision(4)
         << " ddKE " << ddKE << " ddPE " << ddH - ddKE << " dU rms " << sU.rms << " dP rms "
         << sP.rms << " (Grid units; Chroma dP = Grid / " << std::sqrt(HMC_MOMENTUM_DENOMINATOR)
         << ") links " << RealD(Nd) * RealD(grid->gSites()) << std::defaultfloat
         << std::setprecision(6) << " forward s " << (t1 - t0) / 1e6 << " backward s "
         << (t2 - t1) / 1e6 << " turning-point hook " << (turning_point ? "yes" : "no")
         << " accept " << (accept ? "yes" : "no");
      std::cout << GridLogMessage << os.str() << std::endl;
    }

    // The chain: forward leg's end point if accepted, else unchanged (never the backward one).
    if (accept) Ucur = Ufwd;

    // Both legs and the check (the split is on the detail line above).
    double t3 = usecond();
    std::cout << GridLogHMC << "Total time for trajectory (s): " << (t3 - t0) / 1e6 << std::endl;

    TheIntegrator.print_timer();

    TheIntegrator.Smearer.set_Field(Ucur);
    for (int obs = 0; obs < Observables.size(); obs++) {
      std::cout << GridLogDebug << "Observables # " << obs << std::endl;
      std::cout << GridLogDebug << "Observables total " << Observables.size() << std::endl;
      std::cout << GridLogDebug << "Observables pointer " << Observables[obs] << std::endl;
      Observables[obs]->TrajectoryComplete(traj + 1, TheIntegrator.Smearer, sRNG, pRNG);
    }
    std::cout << GridLogHMC << ":::::::::::::::::::::::::::::::::::::::::::" << std::endl;
  }
}

}  // namespace Grid
