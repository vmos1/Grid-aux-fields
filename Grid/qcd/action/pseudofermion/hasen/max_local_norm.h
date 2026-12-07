#pragma once
// max_local_norm.h
//
// HasenMaxLocalNorm2(arg) is maxLocalNorm2(arg) (upstream Grid/lattice/Lattice_reduction.h),
// the global maximum over sites of the site norm2, which the integrator's force logging
// (Integrator.h update_P / update_P_batched, "Force max" / "Fdt max") calls several times on
// every force call.
//
// HASEN_GRID_DEVICE_MAXNORM (read once, default_on_switch.h; default on:
// unset, empty or 1 = this path; 0 = the upstream maxLocalNorm2, untouched; any other value
// exits with an error): the same per-site norms (localNorm2, unchanged), then the
// maximum on the device: one kernel takes the maximum over the SIMD lanes of each outer site,
// 8 bytes per outer site go to the host instead of the whole norm field, the host takes the
// maximum of those, and GlobalMax as before. The upstream path copies the whole norm field to
// the host and walks every site with LocalIndexToLocalCoor + peekLocalSite. A maximum of the
// same doubles: bit-identical whenever the norms are finite (a NaN norm is handled as
// upstream on the first site only; elsewhere the two may differ).
#include <Grid/GridCore.h>
#include <Grid/qcd/action/pseudofermion/hasen/default_on_switch.h>
#include <cstdlib>
#include <vector>

NAMESPACE_BEGIN(Grid);

inline bool DeviceMaxNormEnabled()
{
  static const bool on = HasenDefaultOnSwitch("HASEN_GRID_DEVICE_MAXNORM");  // default on
  return on;
}

// The device-side maximum, unconditionally (so a test can compare it with maxLocalNorm2).
template <class vobj>
inline RealD HasenMaxLocalNorm2Device(const Lattice<vobj> &arg)
{
  typedef typename vobj::tensor_reduced vscalar;  // iScalar<iScalar<.... <vPODtype> > >
  Lattice<vscalar> inner = localNorm2(arg);        // as maxLocalNorm2

  GridBase *grid = arg.Grid();
  const uint64_t osites = grid->oSites();
  const int Nsimd = vscalar::Nsimd();

  // persistent, grow-only buffers (one pair per vscalar type)
  static deviceVector<RealD> dmax;
  static std::vector<RealD> hmax;
  if (dmax.size() < osites) dmax.resize(osites);
  if (hmax.size() < osites) hmax.resize(osites);
  RealD *dmax_p = &dmax[0];
  {
    autoView(inner_v, inner, AcceleratorRead);
    accelerator_for(ss, osites, 1, {
      RealD m = 0.0;
      for (int l = 0; l < Nsimd; l++) {
        const RealD r = real(TensorRemove(extractLane(l, inner_v[ss])));
        if ((l == 0) || (r > m)) m = r;
      }
      dmax_p[ss] = m;
    });
  }
  acceleratorCopyFromDevice(dmax_p, &hmax[0], osites * sizeof(RealD));
  RealD max = 0.0;
  for (uint64_t ss = 0; ss < osites; ss++)
    if ((ss == 0) || (hmax[ss] > max)) max = hmax[ss];
  grid->GlobalMax(max);
  return max;
}

template <class vobj>
inline RealD HasenMaxLocalNorm2(const Lattice<vobj> &arg)
{
  if (!DeviceMaxNormEnabled()) return maxLocalNorm2(arg);
  return HasenMaxLocalNorm2Device(arg);
}

NAMESPACE_END(Grid);
