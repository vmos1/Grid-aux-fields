// test_mg_upstream_ab.cc  (grid-perf-profile, branch mg-upstream-port)
//
// Side-by-side light-quark solves: our multigrid (GridMGHierarchy, deprecated Grid classes)
// against the same multigrid built from upstream Grid's current classes (UpstreamMGHierarchy,
// mg_upstream_hierarchy.h). Spec: __docs/2026_11_25_handoff_mg_port_to_upstream_classes.md,
// "Proposed first step". Standalone, not the HMC.
//
// Arms (--arms, any subset of A,B,B2):
//   A   GridMGHierarchy + GridMGSchurSolver, exactly as the HMC runs them;
//   B   UpstreamMGHierarchy with upstream's exact coarsest-level solve (DenseCoarseMatrix);
//   B2  UpstreamMGHierarchy with our coarsest-level solve (1 GCR pass at coarse2_tol).
// B and B2 share one hierarchy (level 1 and level 2 built once) and take arm A's level-1
// near-null vectors, so the comparison is of the solve machinery, not of two random setups.
//
// As the HMC: one hierarchy, built at the first mass of --masses (the donor, PF0), serves every
// rung; each rung's solve is the normal-equation solve (Mpc^dag Mpc)^-1 of its own fp64 Schur
// operator (SchurDifferentiableOperator, Odd checkerboard, stout-smeared links) at --tol.
// Sources: --nsrc Gaussian sources on Odd, the same for every rung and arm. For each (rung,
// source) the arms run one after another, the order rotated by source. One untimed warm-up
// normal-equation solve per arm comes first (first-use allocations, library handles).
//
// Printed: the build split of each arm, the Galerkin defects, device memory in use after each
// build and the maximum over the solves, one SOLVE line per solve, and a summary per rung and
// arm. Pass: every Mpc solve's true residual <= rsd_tol_factor * tol (the HMC's hard-tier
// bound), and level-2 Galerkin of B below 1e-4. Speed is read from the summary, not graded.
//
// Usage (one rank per GPU):
//   test_mg_upstream_ab --grid 48.48.48.96 --mpi 1.2.2.4 --cfg <lime> --csw 1.20536588031793
//                       --masses -0.2416,-0.2400,-0.2320 [--tol 1e-11] [--nsrc 3] [--arms A,B,B2]
//                       [--block2 auto|a.b.c.d] [--stout-rho 0.125] [--stout-nsmear 1]
//                       [--warmup 1] <the HMC's Grid flags>
// GRID_MG_* variables tune both hierarchies (grid_mg_params.h).

#include <Grid/Grid.h>

#include "grid_mg/grid_mg_hierarchy.h"
#include "grid_mg/grid_mg_params.h"
#include "grid_mg/grid_mg_schur_solver.h"
#include "grid_mg/mg_upstream_hierarchy.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

// Labels for Nsight Systems: one NVTX range per build and per solve, so a profile can be cut by
// arm. Header-only NVTX 3 from the CUDA toolkit; no effect without a profiler attached.
#ifdef GRID_CUDA
#include <nvtx3/nvToolsExt.h>
#define AB_RANGE_PUSH(s) nvtxRangePushA(s)
#define AB_RANGE_POP() nvtxRangePop()
#else
#define AB_RANGE_PUSH(s)
#define AB_RANGE_POP()
#endif

using namespace Grid;

namespace {

typedef CompactWilsonCloverFermion<WilsonImplR, CompactCloverHelpers<WilsonImplR>> WCF;
typedef GridMGHierarchy::WCF_f WCF_f;

std::string arg_string(int argc, char **argv, const std::string &opt, const std::string &fallback)
{
  if (!GridCmdOptionExists(argv, argv + argc, opt)) return fallback;
  return GridCmdOptionPayload(argv, argv + argc, opt);
}
double arg_double(int argc, char **argv, const std::string &opt, double fallback)
{
  const std::string s = arg_string(argc, argv, opt, "");
  return s.empty() ? fallback : std::stod(s);
}
int arg_int(int argc, char **argv, const std::string &opt, int fallback)
{
  const std::string s = arg_string(argc, argv, opt, "");
  return s.empty() ? fallback : std::stoi(s);
}
std::vector<std::string> split(const std::string &s, char sep)
{
  std::vector<std::string> out;
  std::stringstream ss(s);
  std::string item;
  while (std::getline(ss, item, sep))
    if (!item.empty()) out.push_back(item);
  return out;
}

bool parse_block(const std::string &s, Coordinate &out)
{
  const std::vector<std::string> items = split(s, '.');
  if (items.size() != 4) return false;
  std::vector<int> v;
  for (const auto &it : items) {
    for (char c : it)
      if (c < '0' || c > '9') return false;
    v.push_back(std::stoi(it));
    if (v.back() < 1) return false;
  }
  out = Coordinate(v);
  return true;
}

// Largest block2 <= `want` per dimension that arm A's geometry admits (as test_grid_mg_odd).
Coordinate auto_block2(GridBase *GridF, const Coordinate &block, const Coordinate &want)
{
  if (GridMGHierarchy::CheckGeometry(GridF, block, want).empty()) return want;
  const Coordinate fine = GridF->GlobalDimensions();
  const Coordinate procs = GridF->_processors;
  const Coordinate simd = GridF->_simd_layout;
  Coordinate b2 = want;
  for (int d = 0; d < 4; ++d) {
    const int c1 = fine[d] / block[d];
    int pick = 1;
    for (int b = want[d]; b >= 1; --b) {
      if (c1 % b != 0) continue;
      const int c2 = c1 / b;
      if (c2 % procs[d] != 0) continue;
      if ((c2 / procs[d]) % simd[d] != 0) continue;
      pick = b;
      break;
    }
    b2[d] = pick;
  }
  return b2;
}

// Device memory in use on the fullest GPU, GB (cudaMemGetInfo: Grid's cache, BLAS stores,
// kernel stack, comms buffers, everything). 0 on a non-CUDA build.
double device_used_gb(GridBase *g)
{
  double used = 0.0;
#ifdef GRID_CUDA
  size_t free_b = 0, total_b = 0;
  cudaMemGetInfo(&free_b, &total_b);
  used = (double)(total_b - free_b) / (1024.0 * 1024.0 * 1024.0);
#endif
  g->GlobalMax(used);
  return used;
}

double sync_time(GridBase *g)
{
  accelerator_barrier();
  g->Barrier();
  return usecond();
}

struct Record {
  std::string arm;
  int rung = 0;
  int src = 0;
  int it1 = 0, it2 = 0;
  double seconds = 0.0;
  RealD mpc_res1 = 0, mpc_res2 = 0;
  RealD normal_res = 0;
  // Device allocations and frees that reached the CUDA runtime during the solve (misses of
  // Grid's allocation cache; MemoryManager counters, this rank), and cache hits.
  uint64_t dev_alloc = 0, dev_free = 0, cache_hits = 0;
};

}  // namespace

int main(int argc, char **argv)
{
  Grid_init(&argc, &argv);
  bool pass = true;
  {
    const std::string cfg = arg_string(
        argc, argv, "--cfg",
        "/global/cfs/cdirs/m4599/Users/vayyar/grid_qcd/data/cl3_16_48_b6p1_m0p2450_a_cfg_11100.lime");
    const double csw = arg_double(argc, argv, "--csw", 1.24930970916466);
    const double tol = arg_double(argc, argv, "--tol", 1.0e-11);
    const int nsrc = arg_int(argc, argv, "--nsrc", 3);
    const int warmup = arg_int(argc, argv, "--warmup", 1);
    const std::string arms_arg = arg_string(argc, argv, "--arms", "A,B,B2");
    const std::string block2_arg = arg_string(argc, argv, "--block2", "auto");
    const double stout_rho = arg_double(argc, argv, "--stout-rho", 0.125);
    const int stout_nsmear = arg_int(argc, argv, "--stout-nsmear", 1);
    std::vector<double> masses;
    for (const auto &m : split(arg_string(argc, argv, "--masses", "-0.245"), ','))
      masses.push_back(std::stod(m));
    GRID_ASSERT(!masses.empty());
    GRID_ASSERT(nsrc >= 1);

    std::vector<std::string> arms = split(arms_arg, ',');
    for (const auto &a : arms) {
      if (a != "A" && a != "B" && a != "B2") {
        std::cerr << "test_mg_upstream_ab: --arms takes A, B, B2; got " << a << std::endl;
        Grid_finalize();
        return 2;
      }
    }
    // Arm A is always built: it supplies the level-1 near-null vectors of B and B2.
    const bool runA = std::count(arms.begin(), arms.end(), "A") > 0;
    const bool wantB = std::count(arms.begin(), arms.end(), "B") > 0;
    const bool wantB2 = std::count(arms.begin(), arms.end(), "B2") > 0;

    // ---- grids: as the driver builds them ----
    const Coordinate latt = GridDefaultLatt();
    const Coordinate mpi = GridDefaultMpi();
    GridCartesian Grid_(latt, GridDefaultSimd(Nd, vComplex::Nsimd()), mpi);
    GridRedBlackCartesian RBGrid_(&Grid_);
    GridCartesian GridF(latt, GridDefaultSimd(Nd, vComplexF::Nsimd()), mpi);
    GridRedBlackCartesian RBGridF(&GridF);
    const bool boss = Grid_.IsBoss();
    const int cb = Odd;

    // ---- parameters ----
    GridMGParams params = GridMGParams::from_env();
    if (block2_arg == "auto") {
      const Coordinate chosen = auto_block2(&GridF, params.block, params.block2);
      if (boss && !(chosen == params.block2))
        std::cout << "BLOCK2 auto: " << GridMGParams::CoordinateString(params.block2)
                  << " does not fit this geometry; using " << GridMGParams::CoordinateString(chosen)
                  << std::endl;
      params.block2 = chosen;
    } else if (!parse_block(block2_arg, params.block2)) {
      std::cerr << "test_mg_upstream_ab: --block2 must be auto or a.b.c.d, got " << block2_arg
                << std::endl;
      Grid_finalize();
      return 2;
    }
    const std::string geom_err = GridMGHierarchy::CheckGeometry(&GridF, params.block, params.block2);
    if (!geom_err.empty()) {
      if (boss)
        std::cout << "GEOMETRY unusable: " << geom_err << std::endl << "TEST RESULT: FAIL" << std::endl;
      Grid_finalize();
      return 1;
    }
    if (boss) {
      std::cout << "PARAMS " << params.Summary() << std::endl;
      std::cout << "RUN lattice " << GridMGParams::CoordinateString(latt) << " mpi "
                << GridMGParams::CoordinateString(mpi) << " cfg " << cfg << " csw " << csw
                << " masses " << arg_string(argc, argv, "--masses", "-0.245") << " (hierarchy at "
                << masses[0] << ") tol " << tol << " nsrc " << nsrc << " arms " << arms_arg
                << " warmup " << warmup << " stout rho " << stout_rho << " nsmear " << stout_nsmear
                << std::endl;
    }

    // ---- gauge field: read, as the driver's IMPORT_CFG branch ----
    LatticeGaugeField Umu(&Grid_);
    {
      FILE *fp = std::fopen(cfg.c_str(), "rb");
      if (!fp) {
        if (boss) std::cout << "cannot open --cfg " << cfg << std::endl << "TEST RESULT: FAIL" << std::endl;
        Grid_finalize();
        return 1;
      }
      char magic[16] = {0};
      const size_t nread = std::fread(magic, 1, sizeof(magic), fp);
      std::fclose(fp);
      FieldMetaData header;
      if (nread >= 12 && std::memcmp(magic, "BEGIN_HEADER", 12) == 0) {
        NerscIO::readConfiguration<GaugeStatistics<PeriodicGimplR>>(Umu, header, cfg);
      } else {
#ifdef HAVE_LIME
        IldgReader IR;
        IR.open(cfg);
        IR.readConfiguration(Umu, header);
        IR.close();
#else
        if (boss) std::cout << "this Grid has no LIME; cannot read " << cfg << std::endl;
        GRID_ASSERT(0);
#endif
      }
    }
    const double plaq = WilsonLoops<PeriodicGimplR>::avgPlaquette(Umu);

    // ---- stout smearing: as the driver ----
    Smear_Stout<PeriodicGimplR> Stout(stout_rho);
    SmearedConfiguration<PeriodicGimplR> Smear(&Grid_, stout_nsmear, Stout);
    Smear.set_Field(Umu);
    LatticeGaugeField &Usm = (stout_nsmear > 0) ? Smear.get_SmearedU() : Umu;
    const double plaq_sm = WilsonLoops<PeriodicGimplR>::avgPlaquette(Usm);
    if (boss) std::cout << "GAUGE plaquette " << plaq << " smeared " << plaq_sm << std::endl;

    // ---- the fp32 operator at the donor mass: both hierarchies precondition with it ----
    WilsonImplParams impl_p, impl_pF;
    impl_p.boundary_phases = std::vector<Complex>({1., 1., 1., -1.});
    impl_pF.boundary_phases = std::vector<Complex>({1., 1., 1., -1.});
    WilsonAnisotropyCoefficients anis;
    LatticeGaugeFieldF UsmF(&GridF);
    precisionChange(UsmF, Usm);
    WCF_f opF(UsmF, GridF, RBGridF, masses[0], csw, csw, /*cF=*/1.0, anis, impl_pF);
    const double mem_start = device_used_gb(&Grid_);

    // ---- arm A: build (it also makes the level-1 vectors every arm uses) ----
    GridMGHierarchy H(opF, &GridF, &RBGridF, cb, params, "A");
    H.SetGauge(Usm);
    AB_RANGE_PUSH("build A");
    H.Build();
    AB_RANGE_POP();
    const double setupA = H.LastSetupSeconds();
    double g1A = 0.0, g2A = 0.0;
    {
      typedef GridMGHierarchy::CoarseVector1 CV1;
      typedef GridMGHierarchy::CoarseVector2 CV2;
      GridParallelRNG CRNG1(H.Coarse1Grid());
      CRNG1.SeedFixedIntegers(std::vector<int>({5, 6, 7, 8}));
      {
        CV1 c_src(H.Coarse1Grid()), c_res(H.Coarse1Grid()), c_proj(H.Coarse1Grid());
        LatticeFermionF f_prom(&RBGridF), f_mat(&RBGridF);
        f_prom.Checkerboard() = cb;
        f_mat.Checkerboard() = cb;
        random(CRNG1, c_src);
        H.Level1Subspace().PromoteFromSubspace(c_src, f_prom);
        H.FineSchur().Op(f_prom, f_mat);
        H.Level1Subspace().ProjectToSubspace(c_proj, f_mat);
        H.Level1Operator().M(c_src, c_res);
        c_proj = c_proj - c_res;
        g1A = std::sqrt(norm2(c_proj) / norm2(c_res));
      }
      {
        CV1 f_rand(H.Coarse1Grid()), f_prom(H.Coarse1Grid()), f_mat(H.Coarse1Grid());
        CV2 c_src(H.Coarse2Grid()), c_res(H.Coarse2Grid()), c_proj(H.Coarse2Grid());
        random(CRNG1, f_rand);
        H.Level2Subspace().ProjectToSubspace(c_src, f_rand);
        H.Level2Subspace().PromoteFromSubspace(c_src, f_prom);
        H.Level1Apply().Op(f_prom, f_mat);
        H.Level2Subspace().ProjectToSubspace(c_proj, f_mat);
        H.Level2Operator().M(c_src, c_res);
        c_proj = c_proj - c_res;
        g2A = std::sqrt(norm2(c_proj) / norm2(c_res));
      }
    }
    const double mem_afterA = device_used_gb(&Grid_);
    if (boss)
      std::cout << "BUILD arm=A setup_s=" << setupA << " galerkin_L1=" << g1A
                << " galerkin_L2=" << g2A << " device_used_gb=" << mem_afterA
                << " (start " << mem_start << ")" << std::endl;

    // ---- arms B, B2: one upstream-class hierarchy on arm A's level-1 vectors ----
    std::unique_ptr<UpstreamMGHierarchy> HB;
    double g1B = 0.0, g2B = 0.0, mem_afterB = mem_afterA;
    if (wantB || wantB2) {
      HB.reset(new UpstreamMGHierarchy(H.FineSchur(), &GridF, &RBGridF, &RBGrid_, cb, params,
                                       wantB, wantB2, "B"));
      AB_RANGE_PUSH("build B");
      HB->Build(H.Level1Subspace().subspace);
      AB_RANGE_POP();
      g1B = HB->CertifyLevel1();
      g2B = HB->CertifyLevel2();
      mem_afterB = device_used_gb(&Grid_);
      const UpstreamMGHierarchy::BuildTimes &bt = HB->Times();
      const double gb = 1024.0 * 1024.0 * 1024.0;
      double blas = (double)HB->DeviceBytes() / gb;
      Grid_.GlobalMax(blas);
      if (boss)
        std::cout << "BUILD arm=B setup_s=" << bt.total << " (l1_coarsen " << bt.l1_coarsen
                  << " l2_vectors " << bt.l2_vectors << " l2_coarsen " << bt.l2_coarsen
                  << " dense " << bt.dense << " chains " << bt.chains
                  << "; level-1 vectors are arm A's) galerkin_L1=" << g1B << " galerkin_L2=" << g2B
                  << " device_used_gb=" << mem_afterB << " blas_store_gb=" << blas << std::endl;
      if (!(g2B < 1.0e-4)) pass = false;
    }

    // ---- sources: Gaussian on Odd, drawn once ----
    std::vector<LatticeFermionD> sources;
    sources.reserve(nsrc + 1);
    {
      GridParallelRNG RNG4(&Grid_);
      RNG4.SeedFixedIntegers(std::vector<int>({11, 22, 33, 44}));
      LatticeFermionD full(&Grid_);
      for (int i = 0; i < nsrc + 1; ++i) {  // the last one is the warm-up source
        gaussian(RNG4, full);
        sources.emplace_back(&RBGrid_);
        pickCheckerboard(cb, sources.back(), full);
      }
    }

    const RealD bound = params.rsd_tol_factor * tol;
    std::vector<Record> records;
    std::map<std::string, double> mem_peak;

    for (int k = 0; k < (int)masses.size(); ++k) {
      WCF op(Usm, Grid_, RBGrid_, masses[k], csw, csw, /*cF=*/1.0, anis, impl_p);
      SchurDifferentiableOperator<WilsonImplR> Mpc(op);
      const std::string rk = "r" + std::to_string(k);
      GridMGSchurSolver SA(H, tol, cb, "A_" + rk, /*donor=*/false);
      std::unique_ptr<UpstreamMGSchurSolver> SB, SB2;
      if (wantB) SB.reset(new UpstreamMGSchurSolver(*HB, UpstreamMGHierarchy::Bottom::Dense, tol, "B_" + rk));
      if (wantB2) SB2.reset(new UpstreamMGSchurSolver(*HB, UpstreamMGHierarchy::Bottom::GCR, tol, "B2_" + rk));

      auto run = [&](const std::string &arm, const LatticeFermionD &src, int isrc, bool timed) {
        LatticeFermionD sol(&RBGrid_), res(&RBGrid_);
        sol = Zero();
        sol.Checkerboard() = cb;
        Record r;
        r.arm = arm;
        r.rung = k;
        r.src = isrc;
        const uint64_t na0 = MemoryManager::DeviceAllocCalls, nf0 = MemoryManager::DeviceFreeCalls,
                       nh0 = MemoryManager::DeviceCacheHits;
        const double t0 = sync_time(&Grid_);
        const std::string range = (timed ? "solve " : "warmup ") + arm + " r" + std::to_string(k) +
                                  " s" + std::to_string(isrc);
        AB_RANGE_PUSH(range.c_str());
        if (arm == "A") {
          SA(Mpc, src, sol);
          r.it1 = SA.Last(1).iterations;
          r.it2 = SA.Last(2).iterations;
          r.mpc_res1 = SA.Last(1).true_residual;
          r.mpc_res2 = SA.Last(2).true_residual;
        } else {
          UpstreamMGSchurSolver &S = (arm == "B") ? *SB : *SB2;
          S(Mpc, src, sol);
          r.it1 = S.Last(1).iterations;
          r.it2 = S.Last(2).iterations;
          r.mpc_res1 = S.Last(1).true_residual;
          r.mpc_res2 = S.Last(2).true_residual;
        }
        r.seconds = (sync_time(&Grid_) - t0) / 1.0e6;
        AB_RANGE_POP();
        r.dev_alloc = MemoryManager::DeviceAllocCalls - na0;
        r.dev_free = MemoryManager::DeviceFreeCalls - nf0;
        r.cache_hits = MemoryManager::DeviceCacheHits - nh0;
        Mpc.HermOp(sol, res);
        res = res - src;
        r.normal_res = std::sqrt(norm2(res) / norm2(src));
        const double mem = device_used_gb(&Grid_);
        mem_peak[arm] = std::max(mem_peak[arm], mem);
        const bool ok = (sol.Checkerboard() == cb) && (r.mpc_res1 <= bound) && (r.mpc_res2 <= bound);
        if (timed) {
          records.push_back(r);
          if (!ok) pass = false;
        }
        if (boss)
          std::cout << (timed ? "SOLVE" : "WARMUP") << " arm=" << arm << " rung=" << k
                    << " mass=" << masses[k] << " src=" << isrc << " iters=" << r.it1 << ","
                    << r.it2 << " seconds=" << r.seconds << " mpc_residuals=" << r.mpc_res1
                    << "," << r.mpc_res2 << " normal_residual=" << r.normal_res
                    << " device_used_gb=" << mem << " dev_alloc=" << r.dev_alloc
                    << " dev_free=" << r.dev_free << " cache_hits=" << r.cache_hits
                    << (ok ? " ok" : " BAD") << std::endl;
      };

      if (k == 0 && warmup)
        for (const auto &a : arms) run(a, sources[nsrc], -1, false);

      for (int i = 0; i < nsrc; ++i) {
        std::vector<std::string> order(arms);
        std::rotate(order.begin(), order.begin() + (i % (int)order.size()), order.end());
        for (const auto &a : order) run(a, sources[i], i, true);
      }
    }

    // ---- summary: per rung and arm, means over sources ----
    if (boss) {
      std::cout << "SUMMARY (means over " << nsrc << " sources; iterations per Mpc solve,"
                << " seconds per normal-equation solve = two Mpc solves)" << std::endl;
      std::cout << "SUMMARY rung mass arm iters seconds ratio_to_A max_mpc_residual dev_alloc dev_free"
                << std::endl;
      for (int k = 0; k < (int)masses.size(); ++k) {
        double secA = 0.0;
        for (const auto &a : arms) {
          double it = 0.0, sec = 0.0, worst = 0.0, na = 0.0, nf = 0.0;
          int n = 0;
          for (const auto &r : records) {
            if (r.rung != k || r.arm != a) continue;
            it += 0.5 * (r.it1 + r.it2);
            sec += r.seconds;
            worst = std::max(worst, (double)std::max(r.mpc_res1, r.mpc_res2));
            na += r.dev_alloc;
            nf += r.dev_free;
            ++n;
          }
          if (n == 0) continue;
          it /= n;
          sec /= n;
          if (a == "A") secA = sec;
          std::cout << "SUMMARY " << k << " " << masses[k] << " " << a << " " << it << " " << sec
                    << " " << (secA > 0.0 ? sec / secA : 0.0) << " " << worst << " " << na / n
                    << " " << nf / n << std::endl;
        }
      }
      std::cout << "SUMMARY build_s A " << setupA;
      if (HB) std::cout << " B " << HB->Times().total << " (excl. level-1 vectors)";
      std::cout << std::endl;
      std::cout << "SUMMARY galerkin_L1 A " << g1A << " B " << g1B << " | galerkin_L2 A " << g2A
                << " B " << g2B << std::endl;
      std::cout << "SUMMARY device_used_gb start " << mem_start << " after_A_build " << mem_afterA
                << " after_B_build " << mem_afterB;
      for (const auto &m : mem_peak) std::cout << " max_during_" << m.first << " " << m.second;
      std::cout << std::endl;
      if (!runA)
        std::cout << "NOTE arm A was built (it supplies the level-1 vectors) but not timed" << std::endl;
      std::cout << "TEST RESULT: " << (pass ? "PASS" : "FAIL") << std::endl;
    }
  }
  Grid_finalize();
  return pass ? 0 : 1;
}
