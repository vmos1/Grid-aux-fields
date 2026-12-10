// params.h  (physics and solver defaults of gen_qcd_hasenbusch_tune_compact_schur.cc)
//
// Each runtime value can be overridden by the environment variable named beside it. The
// defaults are those of a 16^3x48 Wilson-clover ensemble at beta 6.1 (light and strange mass
// -0.2450); the launchers set every value explicitly for the ensemble they run.
#pragma once
#include <Grid/Grid.h>
#include <cstdlib>
#include <string>
#include <vector>

namespace HasenHMC {

using namespace Grid;

namespace detail {
inline RealD env_real(const char *name, RealD def) {
  if (const char *s = std::getenv(name); s && *s) return std::atof(s);
  return def;
}
inline int env_int(const char *name, int def) {
  if (const char *s = std::getenv(name); s && *s) return std::atoi(s);
  return def;
}
// The driver's on/off switches: unset or empty = off, "0" = off, "1" = on; any other value
// stops the run, so a typo can neither turn a switch on nor leave it silently off.
inline bool env_switch(const char *name) {
  const char *s = std::getenv(name);
  if (!s || !*s) return false;
  const std::string v(s);
  if (v == "1") return true;
  if (v == "0") return false;
  std::cerr << name << "=" << s << ": must be 0 or 1.\n";
  exit(1);
}
inline Coordinate env_latt(const char *name,
                            const std::vector<int> &def) {
  const char *s = std::getenv(name);
  if (!s || !*s) return Coordinate(def);
  std::vector<int> v; std::string t;
  for (const char *p = s; *p; ++p) {
    if (*p == '.') { if (!t.empty()) v.push_back(std::atoi(t.c_str())); t.clear(); }
    else t.push_back(*p);
  }
  if (!t.empty()) v.push_back(std::atoi(t.c_str()));
  if ((int)v.size() != Nd) return Coordinate(def);
  return Coordinate(v);
}
}

// ===== Lattice geometry (override: LATT=L.L.L.T) =====
inline Coordinate lattice_size() {
  return detail::env_latt("LATT", std::vector<int>{16, 16, 16, 48});
}

// ===== Quark masses and clover coefficient (env var in the trailing comment) =====
inline const RealD mass_light   = detail::env_real("MASS_LIGHT",   -0.2450); // MASS_LIGHT
inline const RealD mass_strange = detail::env_real("MASS_STRANGE", -0.2450); // MASS_STRANGE
inline const RealD csw          = detail::env_real("CSW",           1.24930970916466); // CSW

// ===== Gauge action =====
inline const RealD beta   = detail::env_real("BETA",   6.1);               // BETA

// ===== Stout smearing of the links the fermion actions use =====
inline const RealD stout_rho_inv   = detail::env_real("STOUT_RHO",    0.125); // STOUT_RHO
inline const int   stout_nsmear_inv = detail::env_int("STOUT_NSMEAR", 1);      // STOUT_NSMEAR

// ===== Solver =====
constexpr RealD cg_tol = 1e-8;   // default tolerance of the action, heatbath and strange solves
constexpr int   cg_max = 30000;  // CG iteration cap

}  // namespace HasenHMC
