/*************************************************************************************

Grid physics library, www.github.com/paboyle/Grid

Source file: ./lib/qcd/hmc/integrators/Integrator.h

Copyright (C) 2015

Author: Azusa Yamaguchi <ayamaguc@staffmail.ed.ac.uk>
Author: Peter Boyle <paboyle@ph.ed.ac.uk>
Author: Guido Cossu <cossu@post.kek.jp>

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

See the full license in the file "LICENSE" in the top level distribution
directory
*************************************************************************************/
			   /*  END LEGAL */
			   //--------------------------------------------------------------------
#ifndef INTEGRATOR_INCLUDED
#define INTEGRATOR_INCLUDED

#include <memory>
// Force-max logging: HasenMaxLocalNorm2 = the device-side maximum, on by default, or upstream
// maxLocalNorm2 with HASEN_GRID_DEVICE_MAXNORM=0 (bit-identical, a fork path beside Lattice_reduction.h).
#include <Grid/qcd/action/pseudofermion/hasen/max_local_norm.h>

NAMESPACE_BEGIN(Grid);

class IntegratorParameters: Serializable {
public:
  GRID_SERIALIZABLE_CLASS_MEMBERS(IntegratorParameters,
				  std::string, name,      // name of the integrator
				  unsigned int, MDsteps,  // number of outer steps
				  RealD, trajL)           // trajectory length

  IntegratorParameters(int MDsteps_ = 10, RealD trajL_ = 1.0)
  : MDsteps(MDsteps_),
    trajL(trajL_) {};

  template <class ReaderClass, typename std::enable_if<isReader<ReaderClass>::value, int >::type = 0 >
  IntegratorParameters(ReaderClass & Reader)
  {
    std::cout << GridLogMessage << "Reading integrator\n";
    read(Reader, "Integrator", *this);
  }

  void print_parameters() const {
    std::cout << GridLogMessage << "[Integrator] Type               : " << name << std::endl;
    std::cout << GridLogMessage << "[Integrator] Trajectory length  : " << trajL << std::endl;
    std::cout << GridLogMessage << "[Integrator] Number of MD steps : " << MDsteps << std::endl;
    std::cout << GridLogMessage << "[Integrator] Step size          : " << trajL/MDsteps << std::endl;
  }
};

/*! @brief Class for Molecular Dynamics management */
template <class FieldImplementation_, class SmearingPolicy, class RepresentationPolicy>
class Integrator {
protected:
public:
  typedef FieldImplementation_ FieldImplementation;
  typedef typename FieldImplementation::Field MomentaField;  //for readability
  typedef typename FieldImplementation::Field Field;

  int levels;  // number of integration levels
  double t_U;  // Track time passing on each level and for U and for P
  std::vector<double> t_P;  

  MomentaField P;
  SmearingPolicy& Smearer;
  RepresentationPolicy Representations;
  IntegratorParameters Params;

  //Filters allow the user to manipulate the conjugate momentum, for example to freeze links in DDHMC
  //It is applied whenever the momentum is updated / refreshed
  //The default filter does nothing
  MomentumFilterBase<MomentaField> const* MomFilter;

  const ActionSet<Field, RepresentationPolicy> as;

  ActionSet<Field,RepresentationPolicy> LevelForces;
  
  //Get a pointer to a shared static instance of the "do-nothing" momentum filter to serve as a default
  static MomentumFilterBase<MomentaField> const* getDefaultMomFilter(){ 
    static MomentumFilterNone<MomentaField> filter;
    return &filter;
  }

  void update_P(Field& U, int level, double ep) 
  {
    t_P[level] += ep;
    update_P(P, U, level, ep);
    std::cout << GridLogIntegrator << "[" << level << "] P " << " dt " << ep << " : t_P " << t_P[level] << std::endl;
  }

  // to be used by the actionlevel class to iterate
  // over the representations
  struct _updateP 
  {
    template <class FieldType, class GF, class Repr>
    void operator()(std::vector<Action<FieldType>*> repr_set, Repr& Rep,
                    GF& Mom, GF& U, double ep) {
      for (int a = 0; a < repr_set.size(); ++a) {
        FieldType forceR(U.Grid());
        // Implement smearing only for the fundamental representation now
        repr_set.at(a)->deriv(Rep.U, forceR);
        GF force = Rep.RtoFundamentalProject(forceR);  // Ta for the fundamental rep
        Real force_abs = std::sqrt(norm2(force)/(U.Grid()->gSites()));
        std::cout << GridLogIntegrator << "Hirep Force average: " << force_abs << std::endl;
	Mom -= force * ep* HMC_MOMENTUM_DENOMINATOR;; 
      }
    }
  } update_P_hireps{};

 
  //////////////////////////////////////////////////////////////////////////////////////////
  // Runtime gates of the batched smearing pullback (update_P_batched below).  Read once
  // (function-local statics).  Strict parse: unset, empty or 0 = off; 1 = on; else exit.
  //////////////////////////////////////////////////////////////////////////////////////////
  static bool batch_smear_gate(const char *name) {
    const char *v = std::getenv(name);
    if (v == nullptr || *v == '\0') return false;
    const std::string s(v);
    if (s == "1") return true;
    if (s == "0") return false;
    std::cerr << name << "=" << v << ": must be 0 or 1." << std::endl;
    exit(EXIT_FAILURE);
    return false;
  }
  static bool batch_smear_on(void) {
    static const bool on = batch_smear_gate("HASEN_GRID_BATCH_SMEAR");
    return on;
  }
  static bool batch_smear_check(void) {
    static const bool chk = batch_smear_gate("HASEN_GRID_BATCH_SMEAR_CHECK");
    return chk;
  }

  void update_P(MomentaField& Mom, Field& U, int level, double ep) {
    // input U actually not used in the fundamental case
    // Fundamental updates, include smearing

    GRID_ASSERT(as.size()==LevelForces.size());
    
    // HASEN_GRID_BATCH_SMEAR=1: one smearing pullback per call (update_P_batched).
    // Off (default): the stock per-action loop below, unchanged.
    if (batch_smear_on()) {
      update_P_batched(Mom, U, level, ep);
      return;
    }

    Field level_force(U.Grid()); level_force =Zero();
    for (int a = 0; a < as[level].actions.size(); ++a) {

      double start_full = usecond();
      Field force(U.Grid());
      conformable(U.Grid(), Mom.Grid());

      double start_force = usecond();

      // MemoryManager::Print() each call cudaMemGetInfo's which synchronizes
      // the device — gates async kernel overlap and dominates wallclock per
      // call. Disabled by default; INTEGRATOR_VERBOSE_MEM=1 re-enables.
      bool _verbose_mem = std::getenv("INTEGRATOR_VERBOSE_MEM") != nullptr;
      if (_verbose_mem) MemoryManager::Print();
      as[level].actions.at(a)->deriv_timer_start();
      as[level].actions.at(a)->deriv(Smearer, force);  // deriv should NOT include Ta
      as[level].actions.at(a)->deriv_timer_stop();
      if (_verbose_mem) MemoryManager::Print();

      auto name = as[level].actions.at(a)->action_name();

      force = FieldImplementation::projectForce(force); // Ta for gauge fields
      double end_force = usecond();
      
      MomFilter->applyFilter(force);

      std::cout << GridLogIntegrator << " update_P : Level [" << level <<"]["<<a <<"] "<<name<<" dt "<<ep<<  std::endl;

      // track the total
      level_force = level_force+force;

      Real force_abs   = std::sqrt(norm2(force)/U.Grid()->gSites()); //average per-site norm.  nb. norm2(latt) = \sum_x norm2(latt[x]) 
      Real impulse_abs = force_abs * ep * HMC_MOMENTUM_DENOMINATOR;    

      Real force_max   = std::sqrt(HasenMaxLocalNorm2(force));
      Real impulse_max = force_max * ep * HMC_MOMENTUM_DENOMINATOR;    

      as[level].actions.at(a)->deriv_log(force_abs,force_max,impulse_abs,impulse_max);
      
      std::cout << GridLogIntegrator<< "["<<level<<"]["<<a<<"] dt           : " << ep <<" "<<name<<std::endl;
      std::cout << GridLogIntegrator<< "["<<level<<"]["<<a<<"] Force average: " << force_abs <<" "<<name<<std::endl;
      std::cout << GridLogIntegrator<< "["<<level<<"]["<<a<<"] Force max    : " << force_max <<" "<<name<<std::endl;
      std::cout << GridLogIntegrator<< "["<<level<<"]["<<a<<"] Fdt average  : " << impulse_abs <<" "<<name<<std::endl;
      std::cout << GridLogIntegrator<< "["<<level<<"]["<<a<<"] Fdt max      : " << impulse_max <<" "<<name<<std::endl;

      Mom -= force * ep* HMC_MOMENTUM_DENOMINATOR;; 
      double end_full = usecond();
      double time_full  = (end_full - start_full) / 1e3;
      double time_force = (end_force - start_force) / 1e3;
      std::cout << GridLogMessage << "["<<level<<"]["<<a<<"] P update elapsed time: " << time_full << " ms (force: " << time_force << " ms)"  << std::endl;

    }

    {
      // total force
      Real force_abs   = std::sqrt(norm2(level_force)/U.Grid()->gSites()); //average per-site norm.  nb. norm2(latt) = \sum_x norm2(latt[x]) 
      Real impulse_abs = force_abs * ep * HMC_MOMENTUM_DENOMINATOR;    

      Real force_max   = std::sqrt(HasenMaxLocalNorm2(level_force));
      Real impulse_max = force_max * ep * HMC_MOMENTUM_DENOMINATOR;    
      LevelForces[level].actions.at(0)->deriv_log(force_abs,force_max,impulse_abs,impulse_max);
    }

    // Force from the other representations
    as[level].apply(update_P_hireps, Representations, Mom, U, ep);

  }

  //////////////////////////////////////////////////////////////////////////////////////////
  // Batched smearing pullback.  Gate HASEN_GRID_BATCH_SMEAR=1 (default off: update_P runs
  // the stock loop above).  Every momentum update goes through update_P(Mom,U,level,ep),
  // including ForceGradient::FG_update_P (both of its calls), so all integrators batch.
  //
  // The stout chain rule Smearer.smeared_force() is linear in its argument, and so are
  // projectForce (Ta) and the default momentum filter.  For the smeared actions of a level
  //   sum_a Ta(Ta(pullback(F_a))) == Ta(Ta(pullback(sum_a F_a)))   (up to summation order),
  // where F_a = dS_a/dU_smeared.  So each smeared action's RAW derivative (what
  // ActionBase::deriv(ConfigurationBase&,...) computes before its pullback: deriv on
  // Smearer.get_U(true)) is summed, unprojected, into force_sm, and smeared_force runs ONCE
  // per call instead of once per smeared action.  Unsmeared actions (is_smeared=false, e.g.
  // the gauge action) keep the stock call deriv(Smearer, force) and the stock projection,
  // filter, logging and momentum update.  Assumes no smeared action overrides
  // deriv(ConfigurationBase&,...) (stock JacobianAction does, but it is unsmeared).
  //
  // Logging.  A smeared action's per-action lines are labelled "(raw, pre-pullback)": norms
  // of Ta(dS/dU_smeared), NOT the post-pullback numbers of the stock lines, and its deriv_log
  // (deriv_num, "Force average size", FORCES summaries) holds the raw numbers too.  The
  // level's pulled-back smeared sum is logged once as "[level] batched smeared force ...",
  // with the stock norm definitions.  The LevelForces total keeps its stock meaning (post
  // pullback, all actions).  deriv_us of a smeared action now excludes the pullback; the
  // pullback time goes to LevelForces[level]'s deriv timer, printed by print_timer.
  //
  // HASEN_GRID_BATCH_SMEAR_CHECK=1 (read only with the gate on): also pulls back each
  // smeared action separately (the stock way), sums those, and prints per call the relative
  // difference to the batched force.  Diagnostic only: the momentum update is unchanged.
  //////////////////////////////////////////////////////////////////////////////////////////
  void update_P_batched(MomentaField& Mom, Field& U, int level, double ep) {

    const bool check = batch_smear_check();
    static bool announced = false;
    if (!announced) {
      announced = true;
      std::cout << GridLogMessage << "HASEN_GRID_BATCH_SMEAR=1: batched smearing pullback ON"
                << " (one smeared_force per update_P call; smeared per-action force lines are"
                << " RAW, pre-pullback)" << std::endl;
      if (check)
        std::cout << GridLogMessage << "HASEN_GRID_BATCH_SMEAR_CHECK=1: per-action pullbacks"
                  << " also computed and compared (diagnostic, slower)" << std::endl;
    }

    int n_smeared = 0;
    for (int a = 0; a < as[level].actions.size(); ++a)
      if (as[level].actions.at(a)->is_smeared) n_smeared++;

    Field level_force(U.Grid()); level_force =Zero();

    // Running sum of the RAW smeared-action derivatives, unprojected (smeared_force needs the
    // full U_s*Sigma).  Allocated once per call, only on a level that has smeared actions.
    std::unique_ptr<Field> force_sm;
    std::unique_ptr<Field> force_ref;  // CHECK: stock per-action pullbacks, summed
    if (n_smeared > 0) {
      force_sm.reset(new Field(U.Grid())); *force_sm = Zero();
      if (check) { force_ref.reset(new Field(U.Grid())); *force_ref = Zero(); }
    }

    for (int a = 0; a < as[level].actions.size(); ++a) {

      double start_full = usecond();
      Field force(U.Grid());
      conformable(U.Grid(), Mom.Grid());

      double start_force = usecond();

      auto act = as[level].actions.at(a);
      const bool smeared = act->is_smeared;

      bool _verbose_mem = std::getenv("INTEGRATOR_VERBOSE_MEM") != nullptr;
      if (_verbose_mem) MemoryManager::Print();
      act->deriv_timer_start();
      if (smeared) act->deriv(Smearer.get_U(true), force);  // RAW dS/dU_smeared, no pullback
      else         act->deriv(Smearer, force);              // stock call
      act->deriv_timer_stop();
      if (_verbose_mem) MemoryManager::Print();

      auto name = act->action_name();

      if (smeared) {
        *force_sm = *force_sm + force;
        if (check) {
          Field fref(force);
          Smearer.smeared_force(fref);
          fref = FieldImplementation::projectForce(fref);
          MomFilter->applyFilter(fref);
          *force_ref = *force_ref + fref;
        }
      }

      force = FieldImplementation::projectForce(force); // Ta (smeared: for the raw log only)
      double end_force = usecond();

      Real force_abs, impulse_abs, force_max, impulse_max;
      if (!smeared) {
        // Stock path for an unsmeared action.
        MomFilter->applyFilter(force);

        std::cout << GridLogIntegrator << " update_P : Level [" << level <<"]["<<a <<"] "<<name<<" dt "<<ep<<  std::endl;

        level_force = level_force+force;

        force_abs   = std::sqrt(norm2(force)/U.Grid()->gSites());
        impulse_abs = force_abs * ep * HMC_MOMENTUM_DENOMINATOR;
        force_max   = std::sqrt(HasenMaxLocalNorm2(force));
        impulse_max = force_max * ep * HMC_MOMENTUM_DENOMINATOR;

        act->deriv_log(force_abs,force_max,impulse_abs,impulse_max);

        std::cout << GridLogIntegrator<< "["<<level<<"]["<<a<<"] dt           : " << ep <<" "<<name<<std::endl;
        std::cout << GridLogIntegrator<< "["<<level<<"]["<<a<<"] Force average: " << force_abs <<" "<<name<<std::endl;
        std::cout << GridLogIntegrator<< "["<<level<<"]["<<a<<"] Force max    : " << force_max <<" "<<name<<std::endl;
        std::cout << GridLogIntegrator<< "["<<level<<"]["<<a<<"] Fdt average  : " << impulse_abs <<" "<<name<<std::endl;
        std::cout << GridLogIntegrator<< "["<<level<<"]["<<a<<"] Fdt max      : " << impulse_max <<" "<<name<<std::endl;

        Mom -= force * ep* HMC_MOMENTUM_DENOMINATOR;;
      } else {
        // Smeared action: log the RAW force (Ta of dS/dU_smeared); momentum update deferred.
        std::cout << GridLogIntegrator << " update_P : Level [" << level <<"]["<<a <<"] "<<name<<" dt "<<ep<<" (smeared: raw force, pullback batched)"<<  std::endl;

        force_abs   = std::sqrt(norm2(force)/U.Grid()->gSites());
        impulse_abs = force_abs * ep * HMC_MOMENTUM_DENOMINATOR;
        force_max   = std::sqrt(HasenMaxLocalNorm2(force));
        impulse_max = force_max * ep * HMC_MOMENTUM_DENOMINATOR;

        act->deriv_log(force_abs,force_max,impulse_abs,impulse_max);

        std::cout << GridLogIntegrator<< "["<<level<<"]["<<a<<"] dt           : " << ep <<" "<<name<<std::endl;
        std::cout << GridLogIntegrator<< "["<<level<<"]["<<a<<"] Force average (raw, pre-pullback): " << force_abs <<" "<<name<<std::endl;
        std::cout << GridLogIntegrator<< "["<<level<<"]["<<a<<"] Force max     (raw, pre-pullback): " << force_max <<" "<<name<<std::endl;
        std::cout << GridLogIntegrator<< "["<<level<<"]["<<a<<"] Fdt average   (raw, pre-pullback): " << impulse_abs <<" "<<name<<std::endl;
        std::cout << GridLogIntegrator<< "["<<level<<"]["<<a<<"] Fdt max       (raw, pre-pullback): " << impulse_max <<" "<<name<<std::endl;
      }

      double end_full = usecond();
      double time_full  = (end_full - start_full) / 1e3;
      double time_force = (end_force - start_force) / 1e3;
      std::cout << GridLogMessage << "["<<level<<"]["<<a<<"] P update elapsed time: " << time_full << " ms (force: " << time_force << " ms)"
                << (smeared ? " [raw deriv, pullback batched]" : "") << std::endl;

    }

    if (n_smeared > 0) {
      // ONE chain-rule pullback for all smeared actions of this level.
      Field &fsm = *force_sm;
      double start_full = usecond();
      LevelForces[level].actions.at(0)->deriv_timer_start();
      Smearer.smeared_force(fsm);
      LevelForces[level].actions.at(0)->deriv_timer_stop();
      fsm = FieldImplementation::projectForce(fsm); // Ta, as the stock loop applies per action
      double end_force = usecond();

      MomFilter->applyFilter(fsm);

      level_force = level_force+fsm;

      Real force_abs   = std::sqrt(norm2(fsm)/U.Grid()->gSites());
      Real impulse_abs = force_abs * ep * HMC_MOMENTUM_DENOMINATOR;
      Real force_max   = std::sqrt(HasenMaxLocalNorm2(fsm));
      Real impulse_max = force_max * ep * HMC_MOMENTUM_DENOMINATOR;

      std::cout << GridLogIntegrator<< "["<<level<<"] batched smeared dt           : " << ep <<" ("<<n_smeared<<" smeared actions, one pullback)"<<std::endl;
      std::cout << GridLogIntegrator<< "["<<level<<"] batched smeared force average: " << force_abs <<std::endl;
      std::cout << GridLogIntegrator<< "["<<level<<"] batched smeared force max    : " << force_max <<std::endl;
      std::cout << GridLogIntegrator<< "["<<level<<"] batched smeared Fdt average  : " << impulse_abs <<std::endl;
      std::cout << GridLogIntegrator<< "["<<level<<"] batched smeared Fdt max      : " << impulse_max <<std::endl;

      if (check) {
        Field diff(U.Grid());
        diff = fsm - *force_ref;
        RealD n2d = norm2(diff);
        RealD n2r = norm2(*force_ref);
        RealD mxd = std::sqrt(HasenMaxLocalNorm2(diff));
        RealD mxr = std::sqrt(HasenMaxLocalNorm2(*force_ref));
        std::streamsize prec = std::cout.precision();
        std::cout.precision(6);
        std::cout << GridLogMessage << "["<<level<<"] HASEN_GRID_BATCH_SMEAR_CHECK"
                  << " norm2(batched-unbatched)/norm2(unbatched) = " << n2d/n2r
                  << "  sqrt = " << std::sqrt(n2d/n2r)
                  << "  max-norm ratio = " << mxd/mxr
                  << "  (" << n_smeared << " smeared actions, dt " << ep << ")" << std::endl;
        std::cout.precision(prec);
      }

      Mom -= fsm * ep* HMC_MOMENTUM_DENOMINATOR;;
      double end_full = usecond();
      double time_full  = (end_full - start_full) / 1e3;
      double time_force = (end_force - start_full) / 1e3;
      std::cout << GridLogMessage << "["<<level<<"] batched smeared P update elapsed time: " << time_full << " ms (pullback+Ta: " << time_force << " ms)"  << std::endl;
    }

    {
      // total force
      Real force_abs   = std::sqrt(norm2(level_force)/U.Grid()->gSites()); //average per-site norm.  nb. norm2(latt) = \sum_x norm2(latt[x])
      Real impulse_abs = force_abs * ep * HMC_MOMENTUM_DENOMINATOR;

      Real force_max   = std::sqrt(HasenMaxLocalNorm2(level_force));
      Real impulse_max = force_max * ep * HMC_MOMENTUM_DENOMINATOR;
      LevelForces[level].actions.at(0)->deriv_log(force_abs,force_max,impulse_abs,impulse_max);
    }

    // Force from the other representations (never smeared: stock)
    as[level].apply(update_P_hireps, Representations, Mom, U, ep);

  }

  void update_U(Field& U, double ep) 
  {
    update_U(P, U, ep);

    t_U += ep;
    int fl = levels - 1;
    std::cout << GridLogIntegrator << "   " << "[" << fl << "] U " << " dt " << ep << " : t_U " << t_U << std::endl;
  }
  
  void update_U(MomentaField& Mom, Field& U, double ep) 
  {
    MomentaField MomFiltered(Mom.Grid());
    MomFiltered = Mom;
    MomFilter->applyFilter(MomFiltered);

    // exponential of Mom*U in the gauge fields case
    FieldImplementation::update_field(MomFiltered, U, ep);

    // Update the smeared fields, can be implemented as observer
    Smearer.set_Field(U);

    // Update the higher representations fields
    Representations.update(U);  // void functions if fundamental representation
  }

  virtual void step(Field& U, int level, int first, int last) = 0;

public:
  Integrator(GridBase* grid, IntegratorParameters Par,
             ActionSet<Field, RepresentationPolicy>& Aset,
             SmearingPolicy& Sm)
    : Params(Par),
      as(Aset),
      P(grid),
      levels(Aset.size()),
      Smearer(Sm),
      Representations(grid) 
  {
    t_P.resize(levels, 0.0);
    t_U = 0.0;
    // initialization of smearer delegated outside of Integrator

    //Default the momentum filter to "do-nothing"
    MomFilter = getDefaultMomFilter();

    for (int level = 0; level < as.size(); ++level) {
      int multiplier = as.at(level).multiplier;
      ActionLevel<Field, RepresentationPolicy> * Level = new ActionLevel<Field, RepresentationPolicy>(multiplier);
      Level->push_back(new EmptyAction<Field>); 
      LevelForces.push_back(*Level);
      // does it copy by value or reference??
      // - answer it copies by value, BUT the action level contains a reference that is NOT updated.
      // Unsafe code in Guido's area
    }
  };

  virtual ~Integrator()
  {
    // Pain in the ass to clean up the Level pointers
    // Guido's design is at fault as per comment above in constructor
  }

  virtual std::string integrator_name() = 0;
  
  //Set the momentum filter allowing for manipulation of the conjugate momentum
  void setMomentumFilter(const MomentumFilterBase<MomentaField> &filter){
    MomFilter = &filter;
  }

  //Access the conjugate momentum
  const MomentaField & getMomentum() const{ return P; }
  

  void reset_timer(void)
  {
    GRID_ASSERT(as.size()==LevelForces.size());
    for (int level = 0; level < as.size(); ++level) {
      for (int actionID = 0; actionID < as[level].actions.size(); ++actionID) {
        as[level].actions.at(actionID)->reset_timer();
      }
      int actionID=0;
      GRID_ASSERT(LevelForces.at(level).actions.size()==1);
      LevelForces.at(level).actions.at(actionID)->reset_timer();
    }
  }
  void print_timer(void)
  {
    std::cout << GridLogMessage << ":::::::::::::::::::::::::::::::::::::::::" << std::endl;
    std::cout << GridLogMessage << " Refresh cumulative timings "<<std::endl;
    std::cout << GridLogMessage << "--------------------------- "<<std::endl;
    for (int level = 0; level < as.size(); ++level) {
      for (int actionID = 0; actionID < as[level].actions.size(); ++actionID) {
	std::cout << GridLogMessage 
		  << as[level].actions.at(actionID)->action_name()
		  <<"["<<level<<"]["<< actionID<<"] "
		  << as[level].actions.at(actionID)->refresh_us*1.0e-6<<" s"<< std::endl;
      }
    }
    std::cout << GridLogMessage << "--------------------------- "<<std::endl;
    std::cout << GridLogMessage << " Action cumulative timings "<<std::endl;
    std::cout << GridLogMessage << "--------------------------- "<<std::endl;
    for (int level = 0; level < as.size(); ++level) {
      for (int actionID = 0; actionID < as[level].actions.size(); ++actionID) {
	std::cout << GridLogMessage 
		  << as[level].actions.at(actionID)->action_name()
		  <<"["<<level<<"]["<< actionID<<"] "
		  << as[level].actions.at(actionID)->S_us*1.0e-6<<" s"<< std::endl;
      }
    }
    std::cout << GridLogMessage << "--------------------------- "<<std::endl;
    std::cout << GridLogMessage << " Force cumulative timings "<<std::endl;
    std::cout << GridLogMessage << "------------------------- "<<std::endl;
    for (int level = 0; level < as.size(); ++level) {
      for (int actionID = 0; actionID < as[level].actions.size(); ++actionID) {
	std::cout << GridLogMessage 
		  << as[level].actions.at(actionID)->action_name()
		  <<"["<<level<<"]["<< actionID<<"] "
		  << as[level].actions.at(actionID)->deriv_us*1.0e-6<<" s"<< std::endl;
      }
      if (batch_smear_on()) {
	std::cout << GridLogMessage
		  << LevelForces[level].actions.at(0)->action_name()
		  <<"["<<level<<"] batched smeared pullback "
		  << LevelForces[level].actions.at(0)->deriv_us*1.0e-6<<" s"<< std::endl;
      }
    }
    std::cout << GridLogMessage << "--------------------------- "<<std::endl;
    std::cout << GridLogMessage << " Dslash counts "<<std::endl;
    std::cout << GridLogMessage << "------------------------- "<<std::endl;
    uint64_t full, partial, dirichlet;
    DslashGetCounts(dirichlet,partial,full);
    std::cout << GridLogMessage << " Full BCs               : "<<full<<std::endl;
    std::cout << GridLogMessage << " Partial dirichlet BCs  : "<<partial<<std::endl;
    std::cout << GridLogMessage << " Dirichlet BCs          : "<<dirichlet<<std::endl;

    std::cout << GridLogMessage << "--------------------------- "<<std::endl;
    std::cout << GridLogMessage << " Force average size "<<std::endl;
    std::cout << GridLogMessage << "------------------------- "<<std::endl;
    for (int level = 0; level < as.size(); ++level) {
      for (int actionID = 0; actionID < as[level].actions.size(); ++actionID) {
	std::cout << GridLogMessage 
		  << as[level].actions.at(actionID)->action_name()
		  <<"["<<level<<"]["<< actionID<<"] :\n\t\t "
		  <<" force max " << as[level].actions.at(actionID)->deriv_max_average()
		  <<" norm "      << as[level].actions.at(actionID)->deriv_norm_average()
		  <<" Fdt max  "  << as[level].actions.at(actionID)->Fdt_max_average()
		  <<" Fdt norm "  << as[level].actions.at(actionID)->Fdt_norm_average()
		  <<" calls "     << as[level].actions.at(actionID)->deriv_num
		  << std::endl;
      }
      int actionID=0;
      std::cout << GridLogMessage 
		  << LevelForces[level].actions.at(actionID)->action_name()
		  <<"["<<level<<"]["<< actionID<<"] :\n\t\t "
		  <<" force max " << LevelForces[level].actions.at(actionID)->deriv_max_average()
		  <<" norm "      << LevelForces[level].actions.at(actionID)->deriv_norm_average()
		  <<" Fdt max  "  << LevelForces[level].actions.at(actionID)->Fdt_max_average()
		  <<" Fdt norm "  << LevelForces[level].actions.at(actionID)->Fdt_norm_average()
		  <<" calls "     << LevelForces[level].actions.at(actionID)->deriv_num
		  << std::endl;
    }
    std::cout << GridLogMessage << ":::::::::::::::::::::::::::::::::::::::::"<< std::endl;
  }
  
  void print_parameters()
  {
    std::cout << GridLogMessage << "[Integrator] Name : "<< integrator_name() << std::endl;
    Params.print_parameters();
  }

  void print_actions()
  {
    std::cout << GridLogMessage << ":::::::::::::::::::::::::::::::::::::::::" << std::endl;
    std::cout << GridLogMessage << "[Integrator] Action summary: "<<std::endl;
    for (int level = 0; level < as.size(); ++level) {
      std::cout << GridLogMessage << "[Integrator] ---- Level: "<< level << std::endl;
      for (int actionID = 0; actionID < as[level].actions.size(); ++actionID) {
	std::cout << GridLogMessage << "["<< as[level].actions.at(actionID)->action_name() << "] ID: " << actionID << std::endl;
	std::cout << as[level].actions.at(actionID)->LogParameters();
      }
    }
    std::cout << " [Integrator] Total Force loggers: "<< LevelForces.size() <<std::endl;
    for (int level = 0; level < LevelForces.size(); ++level) {
      std::cout << GridLogMessage << "[Integrator] ---- Level: "<< level << std::endl;
      for (int actionID = 0; actionID < LevelForces[level].actions.size(); ++actionID) {
	std::cout << GridLogMessage << "["<< LevelForces[level].actions.at(actionID)->action_name() << "] ID: " << actionID << std::endl;
      }
    }
    std::cout << GridLogMessage << ":::::::::::::::::::::::::::::::::::::::::"<< std::endl;
  }

  void reverse_momenta()
  {
    P *= -1.0;
  }

  // to be used by the actionlevel class to iterate
  // over the representations
  struct _refresh {
    template <class FieldType, class Repr>
    void operator()(std::vector<Action<FieldType>*> repr_set, Repr& Rep, GridSerialRNG & sRNG, GridParallelRNG& pRNG) {
      for (int a = 0; a < repr_set.size(); ++a){
        repr_set.at(a)->refresh(Rep.U, sRNG, pRNG);
      
	std::cout << GridLogDebug << "Hirep refreshing pseudofermions" << std::endl;
      }
    }
  } refresh_hireps{};

  // Initialization of momenta and actions
  void refresh(Field& U,  GridSerialRNG & sRNG, GridParallelRNG& pRNG) 
  {
    GRID_ASSERT(P.Grid() == U.Grid());
    std::cout << GridLogIntegrator << "Integrator refresh" << std::endl;

    std::cout << GridLogIntegrator << "Generating momentum" << std::endl;
    FieldImplementation::generate_momenta(P, sRNG, pRNG);

    // Update the smeared fields, can be implemented as observer
    // necessary to keep the fields updated even after a reject
    // of the Metropolis
    std::cout << GridLogIntegrator << "Updating smeared fields" << std::endl;
    Smearer.set_Field(U);
    // Set the (eventual) representations gauge fields

    std::cout << GridLogIntegrator << "Updating representations" << std::endl;
    Representations.update(U);

    // The Smearer is attached to a pointer of the gauge field
    // automatically gets the correct field
    // whether or not has been accepted in the previous sweep
    for (int level = 0; level < as.size(); ++level) {
      for (int actionID = 0; actionID < as[level].actions.size(); ++actionID) {
        // get gauge field from the SmearingPolicy and
        // based on the boolean is_smeared in actionID
	auto name = as[level].actions.at(actionID)->action_name();
        std::cout << GridLogMessage << "refresh [" << level << "][" << actionID << "] "<<name << std::endl;

	as[level].actions.at(actionID)->refresh_timer_start();
        as[level].actions.at(actionID)->refresh(Smearer, sRNG, pRNG);
	as[level].actions.at(actionID)->refresh_timer_stop();

      }

      // Refresh the higher representation actions
      as[level].apply(refresh_hireps, Representations, sRNG, pRNG);
    }

  }

  // to be used by the actionlevel class to iterate
  // over the representations
  struct _S {
    template <class FieldType, class Repr>
    void operator()(std::vector<Action<FieldType>*> repr_set, Repr& Rep, int level, RealD& H) {
      
      for (int a = 0; a < repr_set.size(); ++a) {
        RealD Hterm = repr_set.at(a)->S(Rep.U);
        std::cout << GridLogMessage << "S Level " << level << " term " << a << " H Hirep = " << Hterm << std::endl;
        H += Hterm;

      }
    }
  } S_hireps{};

  // Calculate action
  RealD S(Field& U) 
  {  // here also U not used

    GRID_ASSERT(as.size()==LevelForces.size());
    std::cout << GridLogIntegrator << "Integrator action\n";

    RealD H = - FieldImplementation::FieldSquareNorm(P)/HMC_MOMENTUM_DENOMINATOR; // - trace (P*P)/denom

    RealD Hterm;

    // Actions
    for (int level = 0; level < as.size(); ++level) {
      for (int actionID = 0; actionID < as[level].actions.size(); ++actionID) {

	MemoryManager::Print();
        // get gauge field from the SmearingPolicy and
        // based on the boolean is_smeared in actionID
        std::cout << GridLogMessage << "S [" << level << "][" << actionID << "] action eval " << std::endl;
	        as[level].actions.at(actionID)->S_timer_start();
        Hterm = as[level].actions.at(actionID)->S(Smearer);
   	        as[level].actions.at(actionID)->S_timer_stop();
        std::cout << GridLogMessage << "S [" << level << "][" << actionID << "] H = " << Hterm << std::endl;
        H += Hterm;
	MemoryManager::Print();

      }
      as[level].apply(S_hireps, Representations, level, H);
    }

    return H;
  }

  struct _Sinitial {
    template <class FieldType, class Repr>
    void operator()(std::vector<Action<FieldType>*> repr_set, Repr& Rep, int level, RealD& H) {
      
      for (int a = 0; a < repr_set.size(); ++a) {

        RealD Hterm = repr_set.at(a)->Sinitial(Rep.U);

        std::cout << GridLogMessage << "Sinitial Level " << level << " term " << a << " H Hirep = " << Hterm << std::endl;
        H += Hterm;

      }
    }
  } Sinitial_hireps{};

  RealD Sinitial(Field& U) 
  {  // here also U not used

    std::cout << GridLogIntegrator << "Integrator initial action\n";

    RealD H = - FieldImplementation::FieldSquareNorm(P)/HMC_MOMENTUM_DENOMINATOR; // - trace (P*P)/denom

    RealD Hterm;

    // Actions
    for (int level = 0; level < as.size(); ++level) {
      for (int actionID = 0; actionID < as[level].actions.size(); ++actionID) {
        // get gauge field from the SmearingPolicy and
        // based on the boolean is_smeared in actionID
        std::cout << GridLogMessage << "S [" << level << "][" << actionID << "] action eval " << std::endl;

	as[level].actions.at(actionID)->S_timer_start();
        Hterm = as[level].actions.at(actionID)->S(Smearer);
	as[level].actions.at(actionID)->S_timer_stop();

        std::cout << GridLogMessage << "S [" << level << "][" << actionID << "] H = " << Hterm << std::endl;
        H += Hterm;
      }
      as[level].apply(Sinitial_hireps, Representations, level, H);
    }

    return H;
  }

  
  void integrate(Field& U) 
  {
    // reset the clocks
    t_U = 0;
    for (int level = 0; level < as.size(); ++level) {
      t_P[level] = 0;
    }

    for (int stp = 0; stp < Params.MDsteps; ++stp) {  // MD step
      int first_step = (stp == 0);
      int last_step = (stp == Params.MDsteps - 1);
      this->step(U, 0, first_step, last_step);
    }

    // Check the clocks all match on all levels
    for (int level = 0; level < as.size(); ++level) {
      GRID_ASSERT(fabs(t_U - t_P[level]) < 1.0e-6);  // must be the same
      std::cout << GridLogIntegrator << " times[" << level << "]= " << t_P[level] << " " << t_U << std::endl;
    }

    FieldImplementation::Project(U);

    // and that we indeed got to the end of the trajectory
    GRID_ASSERT(fabs(t_U - Params.trajL) < 1.0e-6);

  }

};

NAMESPACE_END(Grid);

#endif  // INTEGRATOR_INCLUDED

