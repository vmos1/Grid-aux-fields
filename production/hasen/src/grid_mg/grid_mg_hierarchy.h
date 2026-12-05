// grid_mg_hierarchy.h  (pure-Grid HMC: the fp32 three-level multigrid as a rung solver)
//
// GridMGHierarchy: the fp32 three-level multigrid preconditioner of the HMC's light-quark ratio
// rungs, built on ONE fp32 compact-clover operator (the donor mass) and used by fp64 outer
// solves of the rungs' Schur operators. One hierarchy per donor mass; rungs that share it use
// it unchanged (the hybrid's model). M2 design: __docs/2026_09_29_pure_grid_m2_mg_solver_design.md
// §2 item 4; the coarse levels are upstream Grid's current multigrid classes.
//
// Who does what:
//   this class           the gauge field (fp64 U -> persistent fp32 copy -> opF), generations,
//                        gauge fingerprints, the state of the two rebuild tiers, and the level-1
//                        near-null vectors: GCR inverse iteration from Gaussian noise on the fp32
//                        Schur operator (ProbeMG::create_subspace_gcr, mg_solvers.h) into an
//                        Aggregation, then gamma5-doubled (QUDA's spin_block_size 2);
//   UpstreamMGHierarchy  everything coarser, from upstream Grid's classes (mg_upstream_hierarchy.h):
//                        both coarse operators (MultiGeneralCoarsenedOperator), the transfers
//                        (MultiRHSBlockProject), the level-2 near-null vectors, the dense
//                        (DenseCoarseMatrix) and/or GCR coarsest level, the V-cycles, the
//                        fp64/fp32 seam, and the outer fp64 Krylov the rung solvers call
//                        (Levels().OuterSolve, from GridMGSchurSolver).
// Every numerical setting is GridMGParams' (grid_mg_params.h, GMG3 recipe by default).
//
//   SetGauge(U)  fp64 U -> persistent fp32 UmuF (persistent precision-change map), then
//                opF.ImportGauge(UmuF); ++generation. A hierarchy that is not built yet, or has
//                a soft-tier rebuild pending, is marked needs-build. Nothing else: the coarse
//                levels stay frozen between rebuilds (the hybrid's "thin update").
//   SetGaugeIfNew(U)  (M3, the MG heatbath) imports U only if the CURRENT generation's import
//                was not of U: the gauge fingerprint (gauge_fingerprint.h) of U and of opF's
//                doubled links are recorded per generation once TrackGauge() is on; a
//                fingerprint recorded at an older generation never counts. TrackGauge() off
//                (every run without HASEN_GRID_MG_HEATBATH_RUNGS) = SetGauge exactly as in M2.
//   Build()      frees the previous coarse levels, reseeds the setup RNG from params.seed, makes
//                the level-1 near-null vectors, hands them to UpstreamMGHierarchy::Build (its
//                transfer keeps its own copy) and frees them. A build is a pure function of the
//                current gauge field and the parameters. Grids and RNGs are created once in the
//                constructor and reused.
//
// The multigrid this class used to build itself on Grid's deprecated classes
// (DeprecatedGeneralCoarsenedMatrix with the probe's FlexibleGCR / MGPreconditioner chain, the
// former default) was removed on branch mg-cleanup (2026-12-03); it stays reachable at the
// fork's tag on commit 8b076175.
//
// Lifetimes: UpstreamMGHierarchy references schurF_ and counts_, so it is declared after them
// and destroyed before them. The OpCounts object is per hierarchy (never share one between
// hierarchies).

#pragma once

#include <Grid/Grid.h>
#include <Grid/qcd/action/pseudofermion/hasen/fast_import.h>  // ImportGaugeDispatch

#include "gauge_fingerprint.h"
#include "grid_mg_params.h"
#include "mg_solvers.h"
#include "mg_upstream_hierarchy.h"

#include <memory>
#include <sstream>
#include <string>
#include <vector>

namespace Grid {

// The solve chains a hierarchy carries, one per coarsest level (at least one), and the fp64
// red-black grid of the action operators the rung solvers solve on (the fp64/fp32 seam converts
// to it). At namespace scope, not nested, so a caller can brace-initialise it before the class.
struct GridMGChainOptions {
  bool dense = false;           // the exact dense coarsest level (DenseCoarseMatrix)
  bool gcr = true;              // one GCR pass at coarse2_tol on A2 + coarse2_shift
  GridBase *rbGridD = nullptr;  // required
};

class GridMGHierarchy {
 public:
  // The driver's WCF_f (gen_qcd_hasenbusch_tune_compact_schur.cc): the only instantiation
  // libGrid provides for the compact clover operator.
  typedef CompactWilsonCloverFermion<WilsonImplF, CompactCloverHelpers<WilsonImplF>> WCF_f;
  // The operator the HMC ratio action solves (SchurDifferentiableOperator is a
  // SchurDiagMooeeOperator): Mpc = M_oo - M_oe M_ee^-1 M_eo on the Odd checkerboard.
  typedef SchurDiagMooeeOperator<WCF_f, LatticeFermionF> SchurOpF;

  // Level-1 near-null vectors: kNbasis made by inverse iteration, gamma5-doubled to 2*kNbasis.
  typedef Aggregation<vSpinColourVectorF, vTComplexF, kNbasis> Subspace1Half;
  typedef Aggregation<vSpinColourVectorF, vTComplexF, 2 * kNbasis> Subspace1;
  typedef UpstreamMGHierarchy::Bottom Bottom;
  typedef GridMGChainOptions ChainOptions;

  // Empty string = the geometry is usable; otherwise a message naming the offending dimension.
  // Checks every divisibility the grid constructors and subdivides() would assert on, so a bad
  // (lattice, --mpi, block, block2) combination fails with a readable line instead of a bare
  // assert: the coarse grids split over the same ranks as the fine one, and the level-1 blocks
  // must not straddle the fp32 fine grid's SIMD lanes. Public so a caller can test candidate
  // blocks.
  static std::string CheckGeometry(GridBase *GridF, const Coordinate &block,
                                   const Coordinate &block2)
  {
    const Coordinate fine = GridF->GlobalDimensions();
    const Coordinate procs = GridF->_processors;
    const Coordinate simd = GridF->_simd_layout;
    std::ostringstream err;
    if (fine.size() != 4 || block.size() != 4 || block2.size() != 4)
      return "lattice, block and block2 must all be 4D";
    if (block[0] % 2 != 0) {
      err << "block " << GridMGParams::CoordinateString(block)
          << ": x block must be even (the red-black grid halves x)";
      return err.str();
    }
    for (int d = 0; d < 4; ++d) {
      if (fine[d] % block[d] != 0) {
        err << "dim " << d << ": lattice " << fine[d] << " not divisible by block " << block[d];
        return err.str();
      }
      const int c1 = fine[d] / block[d];
      if (c1 % procs[d] != 0) {
        err << "dim " << d << ": level-1 extent " << c1 << " not divisible by " << procs[d]
            << " ranks";
        return err.str();
      }
      const int c1loc = c1 / procs[d];
      if (c1loc % simd[d] != 0) {
        err << "dim " << d << ": level-1 local extent " << c1loc
            << " not divisible by the fp32 SIMD layout " << simd[d] << " (change --mpi or block)";
        return err.str();
      }
      if (c1 % block2[d] != 0) {
        err << "dim " << d << ": level-1 extent " << c1 << " not divisible by block2 "
            << block2[d];
        return err.str();
      }
      const int c2 = c1 / block2[d];
      if (c2 % procs[d] != 0) {
        err << "dim " << d << ": level-2 extent " << c2 << " not divisible by " << procs[d]
            << " ranks";
        return err.str();
      }
    }
    return "";
  }

  GridMGHierarchy(WCF_f &opF, GridCartesian *GridF, GridRedBlackCartesian *RBGridF, int cb,
                  const GridMGParams &params, std::string name, const ChainOptions &chains)
      : opF_(opF), GridF_(GridF), RBGridF_(RBGridF), cb_(cb), params_(params),
        name_(std::move(name)), UmuF_(GridF), schurF_(opF)
  {
    GRID_ASSERT(cb_ == Even || cb_ == Odd);
    GRID_ASSERT(chains.rbGridD != nullptr);
    GRID_ASSERT(chains.dense || chains.gcr);
    if (opF_.FermionRedBlackGrid() != (GridBase *)RBGridF_ || opF_.GaugeGrid() != (GridBase *)GridF_) {
      std::cout << GridLogError << Tag() << "opF was not built on the GridF/RBGridF passed in"
                << std::endl;
      GRID_ASSERT(0);
    }
    const std::string bad = CheckGeometry(GridF_, params_.block, params_.block2);
    if (!bad.empty()) {
      std::cout << GridLogError << Tag() << "unusable MG geometry: " << bad << " (lattice "
                << GridMGParams::CoordinateString(GridF_->GlobalDimensions()) << ", mpi "
                << GridMGParams::CoordinateString(GridF_->_processors) << ", fp32 simd "
                << GridMGParams::CoordinateString(GridF_->_simd_layout) << ", block "
                << GridMGParams::CoordinateString(params_.block) << ", block2 "
                << GridMGParams::CoordinateString(params_.block2) << ")" << std::endl;
      GRID_ASSERT(0);
    }
    // The level-1 grid of the near-null vectors' Aggregation (create_subspace_gcr works on the
    // fine grid only; the coarse operators live on UpstreamMGHierarchy's own grids).
    Coordinate c1 = GridF_->GlobalDimensions();
    for (int d = 0; d < 4; ++d) c1[d] = c1[d] / params_.block[d];
    Coarse1F_.reset(new GridCartesian(c1, GridF_->_simd_layout, GridF_->_processors));
    subdivides(Coarse1F_.get(), RBGridF_);  // the gate the block transfers assert internally

    // Fine noise must come from an RNG on the FULL fp32 grid: GridParallelRNG::fill of a
    // checkerboarded field builds its temporary on the RNG's own grid (Lattice_rng.h:370).
    rngF_.reset(new GridParallelRNG(GridF_));

    std::cout << GridLogMessage << Tag() << "cb " << (cb_ == Odd ? "Odd" : "Even") << " mass "
              << opF_.Mass() << " | fine "
              << GridMGParams::CoordinateString(GridF_->GlobalDimensions())
              << " | upstream Grid multigrid classes, coarsest level:"
              << (chains.dense ? " dense" : "") << (chains.gcr ? " gcr" : "") << std::endl;
    // Tallies into counts_, so the solve log's vcycle_applies keep their meaning.
    upstream_.reset(new UpstreamMGHierarchy(schurF_, GridF_, RBGridF_, chains.rbGridD, cb_,
                                            params_, chains.dense, chains.gcr,
                                            name_ + " upstream", &counts_));
  }

  ~GridMGHierarchy() { DestroyLevels(); }

  GridMGHierarchy(const GridMGHierarchy &) = delete;
  GridMGHierarchy &operator=(const GridMGHierarchy &) = delete;

  // ---- gauge update: fp32 import only (the "thin update") ------------------------------
  void SetGauge(const LatticeGaugeField &U)
  {
    ImportGaugeF(U);
    if (track_gauge_) RecordGauge(GaugeTraceFingerprint(U));  // M3 only; off = the M2 path
  }

  // ---- M3: gauge identity per generation (the MG heatbath, HASEN_GRID_MG_HEATBATH_RUNGS) ----
  // From now on every import records the fingerprint of U and of opF's doubled links, tagged
  // with the generation it produced. Call before the first SetGauge (the driver does, when it
  // builds the heatbath solvers); an earlier untracked generation simply never matches.
  void TrackGauge() { track_gauge_ = true; }
  bool TracksGauge() const { return track_gauge_; }
  // True iff the current generation's import was of a field with U's fingerprint AND opF still
  // holds the links that import produced (another importer into the same fp32 operator, e.g. a
  // mixed-CG heatbath on the rung below, is detected by the second check).
  bool Carries(const LatticeGaugeField &U) const { return Carries(GaugeTraceFingerprint(U)); }
  // Import U unless the current generation already carries it. Returns true if it imported.
  bool SetGaugeIfNew(const LatticeGaugeField &U)
  {
    GRID_ASSERT(track_gauge_);
    const GaugeFingerprint fp = GaugeTraceFingerprint(U);
    if (Carries(fp)) return false;
    ImportGaugeF(U);
    RecordGauge(fp);
    return true;
  }

  // ---- (re)build every level on the current fp32 operator --------------------------------
  void Build()
  {
    if (generation_ == 0) {
      std::cout << GridLogError << Tag() << "Build() before any SetGauge(): no gauge imported"
                << std::endl;
      GRID_ASSERT(0);
    }
    const GridMGParams &p = params_;
    const int inner_verbose = (p.verbose >= 3) ? 1 : 0;
    const std::string reason = !build_reason_.empty() ? build_reason_
                               : builds_ == 0         ? std::string("initial")
                               : rebuild_pending_     ? std::string("pending (soft tier)")
                                                      : std::string("explicit");
    build_reason_.clear();

    // GRID_MG_MEM_LOG=2: before and after the previous levels are freed (build #k's "start"
    // against build #k-1's "end" is what the solves in between left behind).
    if (p.mem_log >= 2) MemLog(builds_ + 1, "start");
    DestroyLevels();
    ++builds_;
    if (p.mem_log >= 2) MemLog(builds_, "released");
    auto sync = [this]() -> double {
      accelerator_barrier();
      GridF_->Barrier();
      return usecond();
    };
    const double t0 = sync();

    // ---- level 1: null vectors on the fp32 Schur operator, gamma5-doubled in fp32 --------
    rngF_->SeedFixedIntegers(
        std::vector<int>({p.seed, p.seed + 1, p.seed + 2, p.seed + 3}));
    UV_.reset(new Subspace1(Coarse1F_.get(), RBGridF_, cb_));
    {
      Subspace1Half Agg(Coarse1F_.get(), RBGridF_, cb_);
      ProbeMG::create_subspace_gcr(*rngF_, schurF_, Agg, kNbasis, p.subspace_tol,
                                   p.subspace_rounds, p.subspace_mmax, p.subspace_nstep,
                                   p.subspace_maxiter, /*use_fast_gcr=*/true, /*quiet=*/true,
                                   /*relax=*/false, /*from_subspace=*/false, inner_verbose);
      // gamma5 chirality doubling, as Test_general_coarse_wilson.cc (QUDA spin_block_size 2).
      Gamma G5(Gamma::Algebra::Gamma5);
      for (int b = 0; b < kNbasis; ++b) {
        UV_->subspace[b] = Agg.subspace[b];
        UV_->subspace[b + kNbasis] = G5 * Agg.subspace[b];
      }
    }
    for (int b = 0; b < 2 * kNbasis; ++b) GRID_ASSERT(UV_->subspace[b].Checkerboard() == cb_);
    const double t1 = sync();
    if (p.mem_log >= 2) MemLog(builds_, "level-1-vectors");

    // ---- every coarser level: upstream's classes from these vectors ----------------------
    upstream_->Build(UV_->subspace);
    UV_.reset();  // the upstream transfer holds the basis (BLAS store): one copy, not two
    const double tu = sync();
    built_ = true;
    needs_build_ = false;
    rebuild_pending_ = false;
    built_generation_ = generation_;
    last_setup_s_ = (tu - t0) / 1.0e6;
    const UpstreamMGHierarchy::BuildTimes &bt = upstream_->Times();
    std::cout << GridLogMessage << Tag() << "build #" << builds_ << " (" << reason << ", gen "
              << generation_ << "): level-1 vectors " << (t1 - t0) / 1.0e6
              << " s, upstream classes " << (tu - t1) / 1.0e6 << " s (level-1 coarsen "
              << bt.l1_coarsen << ", level-2 vectors " << bt.l2_vectors << ", level-2 coarsen "
              << bt.l2_coarsen << ", dense bottom " << bt.dense << ", chains " << bt.chains
              << "), total " << last_setup_s_ << " s" << std::endl;
    if (p.mem_log >= 1) MemLog(builds_, "end");
  }

  // ---- interface used by GridMGSchurSolver -------------------------------------------------
  // Soft tier: rebuild at the next SetGauge.
  void NotePendingRebuild()
  {
    if (!rebuild_pending_ && params_.verbose >= 1)
      std::cout << GridLogMessage << Tag() << "rebuild pending (soft tier), executed at the next"
                << " SetGauge" << std::endl;
    rebuild_pending_ = true;
  }
  // Hard tier: rebuild now, on the fp32 operator's current gauge field.
  void ForceRebuildNow()
  {
    build_reason_ = "forced (hard tier)";
    Build();
  }
  // Which coarsest levels the solve chains carry.
  bool HasBottom(Bottom b) const { return upstream_->Has(b); }
  // The built coarse levels and solve chains (OuterSolve; the Galerkin checks of the test).
  UpstreamMGHierarchy &Levels()
  {
    GRID_ASSERT(built_);
    return *upstream_;
  }
  int Generation() const { return generation_; }
  bool Built() const { return built_; }
  bool NeedsBuild() const { return needs_build_; }
  bool RebuildPending() const { return rebuild_pending_; }
  int BuiltGeneration() const { return built_generation_; }
  int Builds() const { return builds_; }
  double LastSetupSeconds() const { return last_setup_s_; }
  int Checkerboard() const { return cb_; }
  const std::string &Name() const { return name_; }
  const GridMGParams &Params() const { return params_; }
  const ProbeMG::OpCounts &Counts() const { return counts_; }

 private:
  std::string Tag() const { return "[GridMG " + name_ + "] "; }
  // GRID_MG_MEM_LOG: one device memory line (collective over GridF_'s ranks, see GridMGMemLog).
  void MemLog(int build, const char *where)
  {
    GridMGMemLog(GridF_, Tag(), build, where, upstream_ ? upstream_->DeviceBytes() : 0);
  }

  // The M2 SetGauge body: fp64 U -> persistent fp32 UmuF_ -> import into opF_; ++generation.
  void ImportGaugeF(const LatticeGaugeField &U)
  {
    if (!ws_gauge_) {
      ws_gauge_.reset(new precisionChangeWorkspace(GridF_, U.Grid()));
      ws_gauge_in_ = U.Grid();
    }
    GRID_ASSERT(U.Grid() == ws_gauge_in_);
    precisionChange(UmuF_, U, *ws_gauge_);
    // The fork's import dispatch (hasen/fast_import.h): device clover build and inverse when
    // HASEN_GRID_SHARE_FIELDSTRENGTH / HASEN_GRID_GPU_CLOVER_INV are on, the stock
    // opF_.ImportGauge(UmuF_) when both are off. The doubled links (opF_.Umu) are the stock
    // ones on either path, so the fingerprints of RecordGauge / Carries do not change.
    ImportGaugeDispatch(opF_, UmuF_);
    ++generation_;
    if (!built_) needs_build_ = true;
    if (rebuild_pending_) needs_build_ = true;
  }
  // M3: tag the import just made (generation_) with U's fingerprint and opF's doubled links'.
  void RecordGauge(const GaugeFingerprint &fpU)
  {
    fp_gauge_ = fpU;
    fp_links_ = GaugeTraceFingerprint(opF_.Umu);
    fp_generation_ = generation_;
  }
  bool Carries(const GaugeFingerprint &fpU) const
  {
    // The generation check: a fingerprint recorded for an older generation (an untracked
    // import happened since) never counts.
    if (!track_gauge_ || generation_ == 0 || fp_generation_ != generation_) return false;
    if (fpU != fp_gauge_) return false;
    return GaugeTraceFingerprint(opF_.Umu) == fp_links_;
  }

  void DestroyLevels()
  {
    // The upstream level objects reference only schurF_ and counts_ (fixed members).
    if (upstream_) upstream_->Release();
    UV_.reset();
    built_ = false;
  }

  // ---- fixed for the hierarchy's life (declared first => destroyed last) ----
  WCF_f &opF_;
  GridCartesian *GridF_;
  GridRedBlackCartesian *RBGridF_;
  int cb_;
  GridMGParams params_;
  std::string name_;
  std::unique_ptr<GridCartesian> Coarse1F_;  // the level-1 Aggregation's grid (constructor)
  std::unique_ptr<GridParallelRNG> rngF_;
  LatticeGaugeFieldF UmuF_;
  std::unique_ptr<precisionChangeWorkspace> ws_gauge_;
  GridBase *ws_gauge_in_ = nullptr;
  SchurOpF schurF_;
  ProbeMG::OpCounts counts_;
  // Grids made once in its constructor, levels by its Build. After schurF_ and counts_, which
  // it references, so it is destroyed before them.
  std::unique_ptr<UpstreamMGHierarchy> upstream_;

  // ---- made and freed by Build() ----
  std::unique_ptr<Subspace1> UV_;  // the gamma5-doubled level-1 vectors, until upstream copies them

  // ---- state ----
  bool built_ = false;
  bool needs_build_ = false;
  bool rebuild_pending_ = false;
  int generation_ = 0;
  int built_generation_ = -1;
  int builds_ = 0;
  double last_setup_s_ = 0.0;
  std::string build_reason_;
  // M3 gauge identity (TrackGauge); unused when off.
  bool track_gauge_ = false;
  int fp_generation_ = -1;
  GaugeFingerprint fp_gauge_, fp_links_;
};

}  // namespace Grid
