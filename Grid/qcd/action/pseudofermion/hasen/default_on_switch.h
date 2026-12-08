/*************************************************************************************

    Grid physics library, www.github.com/paboyle/Grid

    Source file: ./lib/qcd/action/pseudofermion/hasen/default_on_switch.h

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
// default_on_switch.h: how the four default-on switches are read: HASEN_GRID_PADDED_SMEAR,
// HASEN_GRID_FS_STENCIL, HASEN_GRID_FAST_LINKS, HASEN_GRID_FUSED_CLOVER_BUILD.
// Unset or empty = the fast path; 1 = the fast path; 0 = the original path (upstream Grid's
// own code, kept for comparison); any other value stops the run with an error message and a
// GRID_ASSERT.
// Each caller reads its switch once (function-local static).
#include <Grid/GridCore.h>
#include <cstdlib>
#include <cstring>
#include <iostream>

NAMESPACE_BEGIN(Grid);

inline bool HasenDefaultOnSwitch(const char *name)
{
  const char *e = std::getenv(name);
  if (e == nullptr || *e == '\0') return true;  // default: the fast path
  if (std::strcmp(e, "1") == 0) return true;
  if (std::strcmp(e, "0") == 0) return false;   // the original (upstream) path
  std::cerr << "ERROR: " << name << "=" << e << ": must be 0 (original upstream path) or 1 (fast path;"
            << " unset or empty = 1, the default)." << std::endl;
  const bool switch_value_is_0_or_1 = false;
  GRID_ASSERT(switch_value_is_0_or_1);
  return false;
}

NAMESPACE_END(Grid);
