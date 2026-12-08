/*************************************************************************************

    Grid physics library, www.github.com/paboyle/Grid

    Source file: ./tests/forces/Test_wilsonclover_schur_csw_force.cc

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
/////////////////////////////////////////////////////////////////////////////////////////////
// Finite-difference test of the even-odd Wilson-clover forces with separate spatial and
// temporal clover coefficients, as Test_wilsonclover_csw_force does for MDeriv.
//
// det(M^dag M) = det(Mee^dag Mee) det(Mpc^dag Mpc) with Mpc = Moo - Moe Mee^{-1} Meo on the odd
// sites. Two actions carry the two factors, and each is tested on its own:
//   TwoFlavourSchurCloverAction     S = phi^dag (Mpc^dag Mpc)^{-1} phi. Its clover force goes
//                                   through MooDeriv and MeeDeriv, or, with the fused clover
//                                   force switched on, through one FusedCloverForce pass.
//   QCDLogDetCompactCloverEOAction  S = -2 ln|det Mee|, with its own clover derivative loop.
// The clover term multiplies the spatial planes by csw_r and the planes that contain the
// temporal direction by csw_t, and each derivative must do the same. As in
// Test_wilsonclover_csw_force, a case passes if |discrepancy / dS| from ForceTest
// (ForceTest.h) at the smallest eps, 0.005, is below 1e-2. Here a correct Schur force gives
// about 1e-4 and csw_r on the temporal planes about 0.4. The log-det action changes little
// along the test direction (|dS| below 0.01), so its correct force gives a few 1e-3. The
// ratios of successive discrepancies are printed for information only.
//
// Cases, each with (csw_r, csw_t) = (1.0, 2.0) and (1.0, 1.0): the Schur action with
// WilsonCloverFermionD, with CompactWilsonCloverFermionD, and with CompactWilsonCloverFermionD
// and the fused clover force; the log-det action with CompactWilsonCloverFermionD.
/////////////////////////////////////////////////////////////////////////////////////////////
#include <Grid/Grid.h>
#include <Grid/qcd/action/pseudofermion/TwoFlavourSchurCloverAction.h>
#include <Grid/qcd/action/pseudofermion/QCDLogDetCompactCloverEOAction.h>

using namespace std;
using namespace Grid;

#include "ForceTest.h"

bool CheckForce(Action<LatticeGaugeField> &action, LatticeGaugeField &U, const std::string &label,
                RealD csw_r, RealD csw_t)
{
  std::stringstream name;
  name << label << " csw_r " << csw_r << " csw_t " << csw_t;
  MomentumFilterNone<LatticeGaugeField> FilterNone;
  const int neps = 3;
  RealD eps = 0.02, d[neps], dS[neps];
  for (int i = 0; i < neps; i++, eps *= 0.5) {
    d[i] = ForceTest<GimplTypesR>(action, U, FilterNone, eps, &dS[i]);
    std::cout << GridLogMessage << name.str() << ": eps " << eps << " dS " << dS[i] << " discrepancy " << d[i];
    if (i > 0) std::cout << "  ratio to previous " << d[i-1] / d[i];
    std::cout << std::endl;
  }
  RealD rel = std::fabs(d[neps-1] / dS[neps-1]);
  bool ok = rel < 1.0e-2;
  std::cout << GridLogMessage << "CSWFORCE " << name.str() << " rel " << rel
            << " ratio " << d[neps-2] / d[neps-1] << (ok ? " PASS" : " FAIL") << std::endl;
  return ok;
}

int main(int argc, char **argv)
{
  Grid_init(&argc, &argv);
  std::cout << std::setprecision(14);

  GridCartesian         *UGrid   = SpaceTimeGrid::makeFourDimGrid(GridDefaultLatt(), GridDefaultSimd(Nd, vComplex::Nsimd()), GridDefaultMpi());
  GridRedBlackCartesian *UrbGrid = SpaceTimeGrid::makeFourDimRedBlackGrid(UGrid);

  std::vector<int> seeds({11, 12, 13, 14});
  GridParallelRNG RNG4(UGrid);
  RNG4.SeedFixedIntegers(seeds);

  LatticeGaugeField U(UGrid);
  SU<Nc>::HotConfiguration(RNG4, U);

  const RealD mass = 0.1;
  const std::vector<std::vector<RealD>> csw({{1.0, 2.0}, {1.0, 1.0}});
  ConjugateGradient<LatticeFermion> CG(1.0e-12, 10000);

  bool pass = true;
  for (auto &c : csw) {
    const RealD csw_r = c[0], csw_t = c[1];
    {
      WilsonCloverFermionD Dw(U, *UGrid, *UrbGrid, mass, csw_r, csw_t);
      TwoFlavourSchurCloverAction<WilsonImplD, WilsonCloverFermionD> Schur(Dw, CG, CG);
      pass = CheckForce(Schur, U, "Schur_WilsonClover", csw_r, csw_t) && pass;
    }
    {
      CompactWilsonCloverFermionD Dc(U, *UGrid, *UrbGrid, mass, csw_r, csw_t);
      TwoFlavourSchurCloverAction<WilsonImplD, CompactWilsonCloverFermionD> Schur(Dc, CG, CG);
      pass = CheckForce(Schur, U, "Schur_CompactWilsonClover", csw_r, csw_t) && pass;

      FusedCloverForceEnabled() = true;
      pass = CheckForce(Schur, U, "SchurFused_CompactWilsonClover", csw_r, csw_t) && pass;
      FusedCloverForceEnabled() = false;

      QCDLogDetCompactCloverEOAction<WilsonImplD> LogDet(Dc, 2);
      pass = CheckForce(LogDet, U, "LogDet_CompactWilsonClover", csw_r, csw_t) && pass;
    }
  }

  std::cout << GridLogMessage << "TEST RESULT: " << (pass ? "PASS" : "FAIL") << std::endl;
  GRID_ASSERT(pass);
  Grid_finalize();
}
