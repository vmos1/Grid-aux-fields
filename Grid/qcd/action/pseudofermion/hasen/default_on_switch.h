#pragma once
// default_on_switch.h: how the five force-work switches are read (force work plan 12-03,
// __docs/2026_12_03_force_work_plan.md): HASEN_GRID_PADDED_SMEAR, HASEN_GRID_FS_STENCIL,
// HASEN_GRID_FAST_LINKS, HASEN_GRID_FUSED_CLOVER_BUILD, HASEN_GRID_DEVICE_MAXNORM.
// Default ON since 2026-12-03 (user decision, after the 16^3 gate and the 48^3 timing showed
// every path exact): unset or empty = the fast path; 1 = the fast path; 0 = the original path
// (upstream Grid's own code, kept for comparison); any other value exits with an error.
// Each caller reads its switch once (function-local static).
#include <cstdlib>
#include <cstring>
#include <iostream>

namespace Grid {

inline bool HasenDefaultOnSwitch(const char *name)
{
  const char *e = std::getenv(name);
  if (e == nullptr || *e == '\0') return true;  // default: the fast path
  if (std::strcmp(e, "1") == 0) return true;
  if (std::strcmp(e, "0") == 0) return false;   // the original (upstream) path
  std::cerr << "ERROR: " << name << "=" << e << ": must be 0 (original upstream path) or 1 (fast path;"
            << " unset or empty = 1, the default)." << std::endl;
  std::exit(EXIT_FAILURE);
  return false;
}

}  // namespace Grid
