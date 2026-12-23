/*!
 * \file numerics_simd_gpu.cpp
 * \brief Tests of the compressible flow edge fluxes on the device, against the SIMD (CPU) path.
 * \author P. Gomes
 * \version 8.6.0 "Harrier"
 *
 * SU2 Project Website: https://su2code.github.io
 *
 * The SU2 Project is maintained by the SU2 Foundation
 * (http://su2foundation.org)
 *
 * Copyright 2012-2026, SU2 Contributors (cf. AUTHORS.md)
 *
 * SU2 is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Lesser General Public
 * License as published by the Free Software Foundation; either
 * version 2.1 of the License, or (at your option) any later version.
 *
 * SU2 is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU
 * Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public
 * License along with SU2. If not, see <http://www.gnu.org/licenses/>.
 */

#include "../../Common/include/code_config.hpp"

#ifdef SU2_ENABLE_GEOMETRY_DEVICE

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <random>
#include <string>
#include <numeric>
#include <vector>

#include <cuda_runtime.h>

#include "catch.hpp"
#include "../../SU2_CFD/include/numerics/flow/convection/ausm_slau.hpp"
#include "../../SU2_CFD/include/numerics/flow/flow_diffusion.hpp"
#include "../../Common/include/geometry/CGeometry.hpp"
#include "../../SU2_CFD/include/limiters/CLimiterDetails.hpp"
#include "../../SU2_CFD/include/numerics_simd/flow/convection/scalar_upwind_flux.hpp"
#include "../../SU2_CFD/include/numerics_simd/flow/convection/slau_flux.hpp"
#include "../../SU2_CFD/include/gradients/AdPreacc.hpp"
#include "../../SU2_CFD/include/gradients/greenGaussPoint.hpp"
#include "../../SU2_CFD/include/numerics_simd/flow/convection/upwind_flux.hpp"
#include "../../SU2_CFD/include/numerics_simd/flow/convection/centered_flux.hpp"
#include "../../SU2_CFD/include/numerics_simd/flow/diffusion/viscous_terms.hpp"
#include "../../SU2_CFD/include/numerics_simd/flow/edgeFluxDeviceCheck.hpp"
#include "../../SU2_CFD/include/numerics_simd/flow/computeEdgeFluxesGPU.hpp"
#include "block_diff.hpp"

/*============================================================================================================
 * Compressible flow edge fluxes and Jacobians: SIMD (CPU) against one edge per thread (GPU).
 *
 * The same functions, ef::upwindEdgeFlux and ef::centeredEdgeFlux, run for packs of edges (the type of the values
 * is the SIMD array of the CPU numerics), for one edge on the host (type double) and for one edge per thread on the
 * device (type double). The data is synthetic: a few points and edges between them, with random but physical states
 * and arbitrary gradients, limiters, etc. The policy is that the results agree up to a relative difference of
 * kTolerance, as for the other kernels, the host (-O3 -march=native -ffast-math) is free to rewrite expressions
 * (reciprocals, products contracted to FMAs), the device compiler is not, and the math library functions differ.
 * The difference is measured per edge, relative to the largest entry of the edge's flux or Jacobian block (the
 * individual entries cancel).
 *============================================================================================================*/

namespace {

/*--- Observed on an RTX 3080 Ti (sm_86): 1e-13 for most schemes (bitwise for a fourth to a half of the entries), up to
 *    2e-13 for the 3D Roe schemes and 8e-13 for the 3D MSW, whose flux splitting adds and subtracts terms of similar
 *    size and uses exp. The host SIMD against the host scalar code differs by as much as the device does, so the
 *    differences come from the compilation (FMAs and the order of the sums) and not from the device. ---*/
constexpr double kTolerance = 1e-12;

template <size_t nDim>
struct Synthetic {
  static constexpr size_t nPrimVar = nDim + 9;
  static constexpr size_t nGradRows = nDim + 4;
  static constexpr size_t nVar = nDim + 2;

  size_t nEdge, nPoint;
  std::vector<unsigned long> node0, node1;
  std::vector<double> normal, coord, prim, gradRecon, gradPrim, limiter, lambda, sensor, lapl, roeDissip, gridVel,
      tauWall, turb;
  std::vector<unsigned short> nNeighbor;
  std::vector<uint8_t> outlier;
  std::vector<int8_t> counter;

  /*--- With "paired" the edges are (0,1), (2,3)..., nPoint is 2*nEdge, so every point is in one edge. ---*/
  Synthetic(size_t nEdge_, size_t nPoint_, unsigned seed, bool paired = false) : nEdge(nEdge_), nPoint(nPoint_) {
    std::mt19937_64 gen(seed);
    std::uniform_real_distribution<double> uni(0.0, 1.0), sgn(-1.0, 1.0);

    /*--- Edges between distinct points. ---*/
    std::uniform_int_distribution<unsigned long> pick(0, nPoint - 1);
    node0.resize(nEdge);
    node1.resize(nEdge);
    for (size_t iEdge = 0; iEdge < nEdge; ++iEdge) {
      if (paired) {
        node0[iEdge] = 2 * iEdge;
        node1[iEdge] = 2 * iEdge + 1;
        continue;
      }
      node0[iEdge] = pick(gen);
      do node1[iEdge] = pick(gen);
      while (node1[iEdge] == node0[iEdge]);
    }
    normal.resize(nEdge * nDim);
    for (auto& x : normal) x = 1e-2 * sgn(gen);
    counter.resize(nEdge);
    for (auto& c : counter) c = (uni(gen) < 0.2) ? int8_t(1 + 20 * uni(gen)) : int8_t(0);

    /*--- Points, with a physical state (air). ---*/
    constexpr double gamma = 1.4, R = 287.058, cp = gamma * R / (gamma - 1);
    coord.resize(nPoint * nDim);
    for (auto& x : coord) x = 0.2 * uni(gen);
    prim.resize(nPoint * nPrimVar);
    for (size_t iPoint = 0; iPoint < nPoint; ++iPoint) {
      double* V = &prim[iPoint * nPrimVar];
      const double T = 250 + 100 * uni(gen), p = 1e5 * (0.8 + 0.4 * uni(gen)), rho = p / (R * T);
      double v2 = 0;
      V[0] = T;
      for (size_t iDim = 0; iDim < nDim; ++iDim) {
        V[1 + iDim] = 200 * sgn(gen);
        v2 += V[1 + iDim] * V[1 + iDim];
      }
      const double mu = 1.8e-5 * (0.8 + 0.4 * uni(gen));
      V[nDim + 1] = p;
      V[nDim + 2] = rho;
      V[nDim + 3] = cp * T + 0.5 * v2;
      V[nDim + 4] = std::sqrt(gamma * R * T);
      V[nDim + 5] = mu;
      V[nDim + 6] = mu * 10 * uni(gen);
      V[nDim + 7] = cp * mu / 0.72;
      V[nDim + 8] = cp;
    }
    /*--- Gradients (T, v, p, rho, h) and limiters, large enough for some edges to be non-physical. ---*/
    const double gradScale[] = {100, 300, 300, 300, 2e5, 10, 1e5};
    auto fillGradient = [&](std::vector<double>& g) {
      g.resize(nPoint * nGradRows * nDim);
      for (size_t iPoint = 0; iPoint < nPoint; ++iPoint)
        for (size_t iRow = 0; iRow < nGradRows; ++iRow)
          for (size_t iDim = 0; iDim < nDim; ++iDim)
            g[(iPoint * nGradRows + iRow) * nDim + iDim] = gradScale[iRow] * sgn(gen);
    };
    fillGradient(gradRecon);
    fillGradient(gradPrim);
    limiter.resize(nPoint * nGradRows);
    for (auto& x : limiter) x = uni(gen);

    lambda.resize(nPoint);
    sensor.resize(nPoint);
    roeDissip.resize(nPoint);
    tauWall.resize(nPoint);
    nNeighbor.resize(nPoint);
    outlier.resize(nPoint);
    turb.resize(nPoint * 2);
    for (size_t iPoint = 0; iPoint < nPoint; ++iPoint) {
      lambda[iPoint] = 100 + 900 * uni(gen);
      sensor[iPoint] = uni(gen);
      roeDissip[iPoint] = uni(gen);
      tauWall[iPoint] = (uni(gen) < 0.3) ? 0.0 : 10 * uni(gen);
      nNeighbor[iPoint] = static_cast<unsigned short>(3 + 6 * uni(gen));
      outlier[iPoint] = (uni(gen) < 0.1) ? uint8_t(255 * uni(gen)) : uint8_t(0);
      turb[iPoint * 2] = 1 + 10 * uni(gen);
      turb[iPoint * 2 + 1] = uni(gen);
    }
    lapl.resize(nPoint * nVar);
    for (size_t iPoint = 0; iPoint < nPoint; ++iPoint)
      for (size_t iVar = 0; iVar < nVar; ++iVar) lapl[iPoint * nVar + iVar] = (iVar < nVar - 1 ? 1.0 : 1e3) * sgn(gen);
    gridVel.resize(nPoint * nDim);
    for (auto& x : gridVel) x = 5 * sgn(gen);
  }

  ef::FlowView View() {
    ef::FlowView v;
    v.edgeNodes[0] = node0.data();
    v.edgeNodes[1] = node1.data();
    v.normal = {normal.data(), nDim};
    v.coord = {coord.data(), nDim};
    v.primitives = {prim.data(), nPrimVar};
    v.gradRecon = {gradRecon.data(), nGradRows * nDim, nDim};
    v.gradPrim = {gradPrim.data(), nGradRows * nDim, nDim};
    v.limiter = {limiter.data(), nGradRows};
    v.lambda = {lambda.data()};
    v.sensor = {sensor.data()};
    v.undivLaplacian = {lapl.data(), nVar};
    v.roeDissip = {roeDissip.data()};
    v.gridVel = {gridVel.data(), nDim};
    v.tauWall = {tauWall.data()};
    v.turbSolution = {turb.data(), 2};
    v.nNeighbor = nNeighbor.data();
    v.outlier = outlier.data();
    v.nonPhysCounter = counter.data();
    return v;
  }
};

struct Result {
  std::vector<double> flux, jac_i, jac_j;
  std::vector<int8_t> counter;
};

/*--- Pack of edges, as the CPU numerics do. ---*/
template <size_t nDim, class Flux, class Terms, bool Upwind>
Result RunSIMD(const ef::FlowParams& p, bool implicit, double ramp, const ef::FlowView& view, size_t nEdge) {
  constexpr size_t nVar = nDim + 2;
  REQUIRE(nEdge % Double::Size == 0);
  Result res;
  res.flux.resize(nEdge * nVar);
  res.jac_i.assign(nEdge * nVar * nVar, 0.0);
  res.jac_j.assign(nEdge * nVar * nVar, 0.0);

  for (size_t k = 0; k < nEdge; k += Double::Size) {
    Int iEdge(k, 1);
    VectorDbl<nVar> flux;
    MatrixDbl<nVar> jac_i, jac_j;
    if constexpr (Upwind) {
      ef::upwindEdgeFlux<Double, nDim, Flux, Terms, detail::AdPreacc>(iEdge, p, implicit, ramp, view, flux, jac_i,
                                                                      jac_j);
    } else {
      ef::centeredEdgeFlux<Double, nDim, Flux, Terms, detail::AdPreacc>(iEdge, p, implicit, view, flux, jac_i, jac_j);
    }
    for (size_t lane = 0; lane < Double::Size; ++lane) {
      for (size_t iVar = 0; iVar < nVar; ++iVar) {
        res.flux[(k + lane) * nVar + iVar] = flux(iVar)[lane];
        for (size_t jVar = 0; jVar < nVar; ++jVar) {
          res.jac_i[(k + lane) * nVar * nVar + iVar * nVar + jVar] = jac_i(iVar, jVar)[lane];
          res.jac_j[(k + lane) * nVar * nVar + iVar * nVar + jVar] = jac_j(iVar, jVar)[lane];
        }
      }
    }
  }
  return res;
}

/*--- One edge at a time on the host, with the type of the device. ---*/
template <size_t nDim, class Flux, class Terms, bool Upwind>
Result RunScalar(const ef::FlowParams& p, bool implicit, double ramp, const ef::FlowView& view, size_t nEdge) {
  constexpr size_t nVar = nDim + 2;
  Result res;
  res.flux.resize(nEdge * nVar);
  res.jac_i.assign(nEdge * nVar * nVar, 0.0);
  res.jac_j.assign(nEdge * nVar * nVar, 0.0);

  for (size_t iEdge = 0; iEdge < nEdge; ++iEdge) {
    Vector<double, nVar> flux;
    Matrix<double, nVar, nVar> jac_i, jac_j;
    if constexpr (Upwind) {
      ef::upwindEdgeFlux<double, nDim, Flux, Terms, gg::NoPreacc>(iEdge, p, implicit, ramp, view, flux, jac_i, jac_j);
    } else {
      ef::centeredEdgeFlux<double, nDim, Flux, Terms, gg::NoPreacc>(iEdge, p, implicit, view, flux, jac_i, jac_j);
    }
    for (size_t iVar = 0; iVar < nVar; ++iVar) {
      res.flux[iEdge * nVar + iVar] = flux(iVar);
      for (size_t jVar = 0; jVar < nVar; ++jVar) {
        res.jac_i[iEdge * nVar * nVar + iVar * nVar + jVar] = jac_i(iVar, jVar);
        res.jac_j[iEdge * nVar * nVar + iVar * nVar + jVar] = jac_j(iVar, jVar);
      }
    }
  }
  return res;
}

/*--- Largest difference per edge, relative to the largest entry of the edge's block. ---*/
struct Diff {
  double max = 0.0;
  size_t nBitwise = 0, nTotal = 0;
};

Diff Compare(const std::vector<double>& a, const std::vector<double>& b, size_t nEdge) {
  Diff d;
  REQUIRE(a.size() == b.size());
  const size_t n = a.size() / nEdge;
  for (size_t iEdge = 0; iEdge < nEdge; ++iEdge) {
    double scale = 0.0, diff = 0.0;
    for (size_t k = 0; k < n; ++k) {
      const double x = a[iEdge * n + k], y = b[iEdge * n + k];
      scale = std::max(scale, std::max(std::abs(x), std::abs(y)));
      diff = std::max(diff, std::abs(x - y));
      d.nBitwise += (std::memcmp(&x, &y, sizeof(double)) == 0);
      ++d.nTotal;
    }
    if (scale > 0) d.max = std::max(d.max, diff / scale);
    else CHECK(diff == 0.0);
  }
  return d;
}

template <size_t nDim>
using ViscousTerms = ef::CompressibleViscousTerms<nDim, ef::IdealGasThermo, false>;

/*--- Run one configuration on the three paths and compare. ---*/
template <size_t nDim, class Flux, class Terms, bool Upwind>
void CheckScheme(const std::string& name, ef_device::Scheme scheme, bool viscous, const ef::FlowParams& p,
                 bool implicit = true, double ramp = 1.0) {
  constexpr size_t nVar = nDim + 2;
  const size_t nEdge = 128, nPoint = 60;
  Synthetic<nDim> data(nEdge, nPoint, 12345 + nDim);
  /*--- Each path updates its own copy of the counters of the non-physical reconstructions. ---*/
  Synthetic<nDim> dataScalar = data, dataDevice = data;

  const auto cpu = RunSIMD<nDim, Flux, Terms, Upwind>(p, implicit, ramp, data.View(), nEdge);
  auto scalar = RunScalar<nDim, Flux, Terms, Upwind>(p, implicit, ramp, dataScalar.View(), nEdge);

  std::vector<double> flux, jac_i, jac_j;
  REQUIRE(ef_device::ComputeEdgeFluxes(nDim, scheme, viscous, p, implicit, ramp, dataDevice.View(), nEdge, nPoint,
                                       flux, jac_i, jac_j));

  const Diff dFlux = Compare(cpu.flux, flux, nEdge);
  const Diff dScalarFlux = Compare(cpu.flux, scalar.flux, nEdge);
  Diff dJac, dScalarJac;
  if (implicit) {
    dJac = Compare(cpu.jac_i, jac_i, nEdge);
    const Diff dj = Compare(cpu.jac_j, jac_j, nEdge);
    dJac.max = std::max(dJac.max, dj.max);
    dJac.nBitwise += dj.nBitwise;
    dJac.nTotal += dj.nTotal;
    dScalarJac = Compare(cpu.jac_i, scalar.jac_i, nEdge);
    const Diff ds = Compare(cpu.jac_j, scalar.jac_j, nEdge);
    dScalarJac.max = std::max(dScalarJac.max, ds.max);
    dScalarJac.nBitwise += ds.nBitwise;
    dScalarJac.nTotal += ds.nTotal;
  }
  (void)nVar;

  std::cout << std::scientific << std::setprecision(2) << "Edge flux " << nDim << "D " << name
            << ": device vs SIMD max rel. diff flux " << dFlux.max << " jac " << dJac.max << " (bitwise "
            << dFlux.nBitwise << "/" << dFlux.nTotal << " flux, " << dJac.nBitwise << "/" << dJac.nTotal
            << " jac), host scalar vs SIMD flux " << dScalarFlux.max << " jac " << dScalarJac.max << " (bitwise "
            << dScalarFlux.nBitwise << "/" << dScalarFlux.nTotal << ", " << dScalarJac.nBitwise << "/"
            << dScalarJac.nTotal << ")" << std::endl;

  CHECK(dFlux.max <= kTolerance);
  CHECK(dJac.max <= kTolerance);
  CHECK(dScalarFlux.max <= kTolerance);
  CHECK(dScalarJac.max <= kTolerance);

  /*--- The memory of the non-physical reconstructions is also part of the result. ---*/
  CHECK(data.counter == dataDevice.counter);
  CHECK(data.counter == dataScalar.counter);
}

ef::FlowParams BaseParams() {
  ef::FlowParams p;
  p.gamma = 1.4;
  p.gasConst = 287.058;
  p.entropyFix = 0.001;
  p.roeKappa = 0.5;
  p.mswAlpha = 2.0;
  p.fixFactor = 4.0;
  p.kappa0 = 1.0;
  p.kappa2 = 0.5;
  p.kappa4 = 0.02;
  p.prandtlTurb = 0.9;
  p.correct = true;
  return p;
}

template <size_t nDim>
void CheckAll() {
  auto p = BaseParams();

  /*--- Roe, with U-MUSCL and the point limiters, the edge limiter or none, and the viscous terms. ---*/
  for (auto limiter : {LIMITER::VENKATAKRISHNAN, LIMITER::VAN_ALBADA_EDGE, LIMITER::NONE}) {
    p.muscl = true;
    p.umusclKappa = 0.25;
    p.limiterType = limiter;
    CheckScheme<nDim, ef::RoeFlux<nDim>, ef::NoViscousTerms<nDim>, true>("Roe MUSCL", ef_device::Scheme::ROE, false, p,
                                                                         true, 0.9);
    CheckScheme<nDim, ef::RoeFlux<nDim>, ViscousTerms<nDim>, true>("Roe MUSCL viscous", ef_device::Scheme::ROE, true, p,
                                                                   true, 0.9);
  }

  /*--- Roe, 1st order, explicit, with grid motion and low dissipation. ---*/
  p.muscl = false;
  p.dynamicGrid = true;
  for (auto type : {FD, FD_DUCROS, NTS, NTS_DUCROS}) {
    p.roeLowDiss = type;
    CheckScheme<nDim, ef::RoeFlux<nDim>, ef::NoViscousTerms<nDim>, true>("Roe low diss.", ef_device::Scheme::ROE, false, p);
  }
  p.roeLowDiss = NO_ROELOWDISS;
  CheckScheme<nDim, ef::RoeFlux<nDim>, ViscousTerms<nDim>, true>("Roe explicit dynamic grid viscous", ef_device::Scheme::ROE,
                                                                 true, p, false);

  /*--- Viscous terms with the corrections of the stress tensor. ---*/
  p = BaseParams();
  p.muscl = true;
  p.limiterType = LIMITER::VENKATAKRISHNAN;
  p.useSA_QCR = true;
  p.wallFun = true;
  CheckScheme<nDim, ef::RoeFlux<nDim>, ViscousTerms<nDim>, true>("Roe viscous QCR wall function", ef_device::Scheme::ROE,
                                                                 true, p);

  /*--- MSW. ---*/
  p = BaseParams();
  p.muscl = true;
  p.limiterType = LIMITER::VENKATAKRISHNAN;
  p.umusclKappa = 0.0;
  CheckScheme<nDim, ef::MSWFlux<nDim>, ef::NoViscousTerms<nDim>, true>("MSW", ef_device::Scheme::MSW, false, p);
  p.dynamicGrid = true;
  CheckScheme<nDim, ef::MSWFlux<nDim>, ef::NoViscousTerms<nDim>, true>("MSW dynamic grid", ef_device::Scheme::MSW, false, p);

  /*--- Centered schemes. ---*/
  p = BaseParams();
  CheckScheme<nDim, ef::JSTFlux<nDim>, ef::NoViscousTerms<nDim>, false>("JST", ef_device::Scheme::JST, false, p);
  CheckScheme<nDim, ef::JSTFlux<nDim>, ViscousTerms<nDim>, false>("JST viscous", ef_device::Scheme::JST, true, p);
  CheckScheme<nDim, ef::JSTkeFlux<nDim>, ef::NoViscousTerms<nDim>, false>("JST_KE", ef_device::Scheme::JST_KE, false, p);
  CheckScheme<nDim, ef::JSTmatFlux<nDim>, ef::NoViscousTerms<nDim>, false>("JST_MAT", ef_device::Scheme::JST_MAT, false, p);
  CheckScheme<nDim, ef::LaxFlux<nDim>, ef::NoViscousTerms<nDim>, false>("LAX", ef_device::Scheme::LAX, false, p);
  p.dynamicGrid = true;
  CheckScheme<nDim, ef::JSTFlux<nDim>, ViscousTerms<nDim>, false>("JST viscous dynamic grid", ef_device::Scheme::JST, true,
                                                                  p);
  CheckScheme<nDim, ef::JSTmatFlux<nDim>, ef::NoViscousTerms<nDim>, false>("JST_MAT dynamic grid",
                                                                           ef_device::Scheme::JST_MAT, false, p);
  CheckScheme<nDim, ef::JSTFlux<nDim>, ef::NoViscousTerms<nDim>, false>("JST explicit", ef_device::Scheme::JST, false, p,
                                                                        false);
}

/*============================================================================================================
 * The device edge kernel of the solver (ef_device::CEdgeFluxDevice): the same functions, plus the assembly into the
 * residual and the blocks of the matrix, one launch per colour.
 *
 * (1) Per edge: the edges connect pairs of points, every point is in one edge, so each entry of the assembled
 *     residual and matrix is the flux or Jacobian of one edge (the residual of the first point of an edge is the
 *     flux, the L block is minus jac_i, the U block is jac_j), exactly, and they are compared with the SIMD result
 *     of the host (what CNumericsSIMD::ComputeFlux computes before it updates the linear system), as above.
 * (2) Assembly: random edges with many edges per point, a colouring, a permuted L index, against the accumulation of
 *     the per-edge results (host scalar code) with the formulas of CSysVector::UpdateBlocks and CSysMatrix::SetBlocks,
 *     colour by colour. The edge values differ from the device ones as in (1), and the sums of the cancelling terms
 *     are compared relative to the largest entry of the whole array.
 *============================================================================================================*/

template <class T>
class DeviceCopy {
  T* ptr_ = nullptr;
  size_t n_ = 0;

 public:
  explicit DeviceCopy(const std::vector<T>& host) : n_(host.size()) {
    REQUIRE(cudaMalloc(&ptr_, std::max<size_t>(1, n_) * sizeof(T)) == cudaSuccess);
    REQUIRE(cudaMemcpy(ptr_, host.data(), n_ * sizeof(T), cudaMemcpyHostToDevice) == cudaSuccess);
  }
  ~DeviceCopy() { cudaFree(ptr_); }
  DeviceCopy(const DeviceCopy&) = delete;
  DeviceCopy& operator=(const DeviceCopy&) = delete;
  T* get() const { return ptr_; }
  std::vector<T> Download() const {
    std::vector<T> host(n_);
    REQUIRE(cudaMemcpy(host.data(), ptr_, n_ * sizeof(T), cudaMemcpyDeviceToHost) == cudaSuccess);
    return host;
  }
};

/*--- Constants of the kernel of the device, from those of the host test. ---*/
ef::EdgeKernelSetup MakeSetup(size_t nDim, ef::FluxScheme scheme, bool viscous, const ef::FlowParams& p) {
  ef::EdgeKernelSetup setup;
  setup.nDim = static_cast<unsigned>(nDim);
  setup.scheme = scheme;
  setup.viscous = viscous;
  setup.supported = true;
  setup.params = p;
  return setup;
}

/*--- (1) ---*/
template <size_t nDim, class Flux, class Terms, bool Upwind>
void CheckKernel(const std::string& name, ef::FluxScheme scheme, bool viscous, const ef::FlowParams& p,
                 bool implicit = true, double ramp = 1.0) {
  constexpr size_t nVar = nDim + 2;
  const size_t nEdge = 128, nPoint = 2 * nEdge;
  Synthetic<nDim> data(nEdge, nPoint, 777 + nDim, true);
  Synthetic<nDim> dataDevice = data;

  const auto cpu = RunSIMD<nDim, Flux, Terms, Upwind>(p, implicit, ramp, data.View(), nEdge);

  /*--- One colour with all the edges, the L block of an edge is at the same index as the U block. ---*/
  std::vector<uint32_t> all(nEdge), toLower(nEdge);
  std::iota(all.begin(), all.end(), 0u);
  std::iota(toLower.begin(), toLower.end(), 0u);
  ef_device::CEdgeFluxDevice device(nPoint, nEdge, dataDevice.node0.data(), dataDevice.node1.data(), toLower.data(),
                                    {{all.data(), all.size()}});
  REQUIRE_FALSE(device.ColoringRebuilt());

  /*--- Poisoned targets, to prove that the kernel clears them. ---*/
  DeviceCopy<double> dRes(std::vector<double>(nPoint * nVar, 7.0));
  DeviceCopy<double> dDiag(std::vector<double>(nPoint * nVar * nVar, 7.0));
  DeviceCopy<double> dLower(std::vector<double>(nEdge * nVar * nVar, 7.0));
  DeviceCopy<double> dUpper(std::vector<double>(nEdge * nVar * nVar, 7.0));
  ef_device::AssemblyTargets targets{dRes.get(), dDiag.get(), dLower.get(), dUpper.get(), nEdge, nEdge};

  REQUIRE(device.Compute(MakeSetup(nDim, scheme, viscous, p), implicit, ramp, ef::FlowView(), dataDevice.View(), targets,
                         ef_device::ClearMode::ALL));

  const auto res = dRes.Download();
  std::vector<double> flux(nEdge * nVar), jac_i, jac_j;
  for (size_t iEdge = 0; iEdge < nEdge; ++iEdge) {
    for (size_t iVar = 0; iVar < nVar; ++iVar) {
      flux[iEdge * nVar + iVar] = res[(2 * iEdge) * nVar + iVar];
      /*--- The second point of the edge gets the opposite. ---*/
      CHECK(res[(2 * iEdge + 1) * nVar + iVar] == -flux[iEdge * nVar + iVar]);
    }
  }
  const Diff dFlux = Compare(cpu.flux, flux, nEdge);
  Diff dJac;
  if (implicit) {
    const auto lower = dLower.Download(), upper = dUpper.Download(), diag = dDiag.Download();
    jac_j = upper;
    jac_i.resize(lower.size());
    for (size_t k = 0; k < lower.size(); ++k) jac_i[k] = -lower[k];
    dJac = Compare(cpu.jac_i, jac_i, nEdge);
    const Diff dj = Compare(cpu.jac_j, jac_j, nEdge);
    dJac.max = std::max(dJac.max, dj.max);
    dJac.nBitwise += dj.nBitwise;
    dJac.nTotal += dj.nTotal;
    /*--- The diagonal blocks: D(first point) = jac_i, D(second point) = -jac_j. ---*/
    for (size_t iEdge = 0; iEdge < nEdge; ++iEdge) {
      for (size_t k = 0; k < nVar * nVar; ++k) {
        CHECK(diag[(2 * iEdge) * nVar * nVar + k] == jac_i[iEdge * nVar * nVar + k]);
        CHECK(diag[(2 * iEdge + 1) * nVar * nVar + k] == -jac_j[iEdge * nVar * nVar + k]);
      }
    }
  } else {
    /*--- Explicit: the matrix is not touched . ---*/
    for (double x : dUpper.Download()) CHECK(x == 7.0);
  }

  std::cout << std::scientific << std::setprecision(2) << "Edge kernel " << nDim << "D " << name
            << ": device (assembled) vs SIMD max rel. diff flux " << dFlux.max << " jac " << dJac.max << " (bitwise "
            << dFlux.nBitwise << "/" << dFlux.nTotal << " flux, " << dJac.nBitwise << "/" << dJac.nTotal << " jac)"
            << std::endl;
  CHECK(dFlux.max <= kTolerance);
  CHECK(dJac.max <= kTolerance);
  /*--- The kernel updates the counters of the non-physical reconstructions on the device and returns them. ---*/
  CHECK(data.counter == dataDevice.counter);
}

template <size_t nDim>
void CheckKernelAll() {
  auto p = BaseParams();

  for (auto limiter : {LIMITER::VENKATAKRISHNAN, LIMITER::VAN_ALBADA_EDGE, LIMITER::NONE}) {
    p.muscl = true;
    p.umusclKappa = 0.25;
    p.limiterType = limiter;
    CheckKernel<nDim, ef::RoeFlux<nDim>, ef::NoViscousTerms<nDim>, true>("Roe MUSCL", ef::FluxScheme::ROE, false, p, true,
                                                                         0.9);
    CheckKernel<nDim, ef::RoeFlux<nDim>, ViscousTerms<nDim>, true>("Roe MUSCL viscous", ef::FluxScheme::ROE, true, p, true,
                                                                   0.9);
  }
  p.muscl = false;
  p.dynamicGrid = true;
  for (auto type : {FD, NTS_DUCROS}) {
    p.roeLowDiss = type;
    CheckKernel<nDim, ef::RoeFlux<nDim>, ef::NoViscousTerms<nDim>, true>("Roe low diss.", ef::FluxScheme::ROE, false, p);
  }
  p.roeLowDiss = NO_ROELOWDISS;
  CheckKernel<nDim, ef::RoeFlux<nDim>, ViscousTerms<nDim>, true>("Roe explicit dynamic grid viscous",
                                                                 ef::FluxScheme::ROE, true, p, false);
  p = BaseParams();
  p.muscl = true;
  p.limiterType = LIMITER::VENKATAKRISHNAN;
  p.useSA_QCR = true;
  p.wallFun = true;
  CheckKernel<nDim, ef::RoeFlux<nDim>, ViscousTerms<nDim>, true>("Roe viscous QCR wall function", ef::FluxScheme::ROE,
                                                                 true, p);

  p = BaseParams();
  CheckKernel<nDim, ef::JSTFlux<nDim>, ef::NoViscousTerms<nDim>, false>("JST", ef::FluxScheme::JST, false, p);
  CheckKernel<nDim, ef::JSTFlux<nDim>, ViscousTerms<nDim>, false>("JST viscous", ef::FluxScheme::JST, true, p);
  CheckKernel<nDim, ef::JSTFlux<nDim>, ef::NoViscousTerms<nDim>, false>("JST explicit", ef::FluxScheme::JST, false, p,
                                                                        false);
  p.dynamicGrid = true;
  CheckKernel<nDim, ef::JSTFlux<nDim>, ViscousTerms<nDim>, false>("JST viscous dynamic grid", ef::FluxScheme::JST, true,
                                                                  p);

  /*--- The other schemes of the SIMD numerics: JST_KE, JST_MAT, LAX (centered) and MSW (upwind, with the sensor). ---*/
  p = BaseParams();
  CheckKernel<nDim, ef::JSTkeFlux<nDim>, ef::NoViscousTerms<nDim>, false>("JST_KE", ef::FluxScheme::JST_KE, false, p);
  CheckKernel<nDim, ef::JSTkeFlux<nDim>, ViscousTerms<nDim>, false>("JST_KE viscous", ef::FluxScheme::JST_KE, true, p);
  CheckKernel<nDim, ef::JSTkeFlux<nDim>, ef::NoViscousTerms<nDim>, false>("JST_KE explicit", ef::FluxScheme::JST_KE,
                                                                          false, p, false);
  CheckKernel<nDim, ef::JSTmatFlux<nDim>, ef::NoViscousTerms<nDim>, false>("JST_MAT", ef::FluxScheme::JST_MAT, false, p);
  CheckKernel<nDim, ef::JSTmatFlux<nDim>, ViscousTerms<nDim>, false>("JST_MAT viscous", ef::FluxScheme::JST_MAT, true,
                                                                     p);
  CheckKernel<nDim, ef::JSTmatFlux<nDim>, ef::NoViscousTerms<nDim>, false>("JST_MAT explicit", ef::FluxScheme::JST_MAT,
                                                                           false, p, false);
  CheckKernel<nDim, ef::LaxFlux<nDim>, ef::NoViscousTerms<nDim>, false>("LAX", ef::FluxScheme::LAX, false, p);
  CheckKernel<nDim, ef::LaxFlux<nDim>, ViscousTerms<nDim>, false>("LAX viscous", ef::FluxScheme::LAX, true, p);
  CheckKernel<nDim, ef::LaxFlux<nDim>, ef::NoViscousTerms<nDim>, false>("LAX explicit", ef::FluxScheme::LAX, false, p,
                                                                        false);
  p.dynamicGrid = true;
  CheckKernel<nDim, ef::JSTmatFlux<nDim>, ViscousTerms<nDim>, false>("JST_MAT viscous dynamic grid",
                                                                     ef::FluxScheme::JST_MAT, true, p);

  p = BaseParams();
  p.muscl = false;
  CheckKernel<nDim, ef::MSWFlux<nDim>, ef::NoViscousTerms<nDim>, true>("MSW", ef::FluxScheme::MSW, false, p);
  CheckKernel<nDim, ef::MSWFlux<nDim>, ViscousTerms<nDim>, true>("MSW viscous", ef::FluxScheme::MSW, true, p);
  CheckKernel<nDim, ef::MSWFlux<nDim>, ef::NoViscousTerms<nDim>, true>("MSW explicit", ef::FluxScheme::MSW, false, p,
                                                                       false);
  for (auto limiter : {LIMITER::VENKATAKRISHNAN, LIMITER::VAN_ALBADA_EDGE, LIMITER::NONE}) {
    p.muscl = true;
    p.umusclKappa = 0.25;
    p.limiterType = limiter;
    CheckKernel<nDim, ef::MSWFlux<nDim>, ef::NoViscousTerms<nDim>, true>("MSW MUSCL", ef::FluxScheme::MSW, false, p, true,
                                                                         0.9);
    CheckKernel<nDim, ef::MSWFlux<nDim>, ViscousTerms<nDim>, true>("MSW MUSCL viscous", ef::FluxScheme::MSW, true, p,
                                                                   true, 0.9);
  }
  p.dynamicGrid = true;
  CheckKernel<nDim, ef::MSWFlux<nDim>, ef::NoViscousTerms<nDim>, true>("MSW MUSCL dynamic grid", ef::FluxScheme::MSW,
                                                                       false, p);
}

/*--- (2) ---*/
template <size_t nDim, class Flux, class Terms, bool Upwind>
void CheckAssembly(const std::string& name, ef::FluxScheme scheme, bool viscous, const ef::FlowParams& p,
                   bool badColoring) {
  constexpr size_t nVar = nDim + 2;
  constexpr size_t blk = nVar * nVar;
  const size_t nEdge = 256, nPoint = 60;
  Synthetic<nDim> data(nEdge, nPoint, 4321 + nDim);
  Synthetic<nDim> dataDevice = data;
  const double ramp = 0.9;

  /*--- First fit colouring in the order of the edges, and an arbitrary index of the L blocks. ---*/
  std::vector<std::vector<uint32_t>> colors;
  {
    std::vector<std::vector<char>> used(nPoint);
    for (size_t iEdge = 0; iEdge < nEdge; ++iEdge) {
      size_t c = 0;
      auto taken = [&](size_t iPoint, size_t color) { return color < used[iPoint].size() && used[iPoint][color]; };
      while (taken(data.node0[iEdge], c) || taken(data.node1[iEdge], c)) ++c;
      if (c >= colors.size()) colors.resize(c + 1);
      colors[c].push_back(static_cast<uint32_t>(iEdge));
      for (auto iPoint : {data.node0[iEdge], data.node1[iEdge]}) {
        used[iPoint].resize(std::max(used[iPoint].size(), c + 1), 0);
        used[iPoint][c] = 1;
      }
    }
  }
  std::vector<uint32_t> toLower(nEdge);
  std::iota(toLower.begin(), toLower.end(), 0u);
  std::mt19937_64 gen(99);
  std::shuffle(toLower.begin(), toLower.end(), gen);

  /*--- Per edge results with the host scalar code, accumulated colour by colour like the CPU loop does. ---*/
  const auto edge = RunScalar<nDim, Flux, Terms, Upwind>(p, true, ramp, data.View(), nEdge);
  std::vector<double> res(nPoint * nVar, 0.0), diag(nPoint * blk, 0.0), lower(nEdge * blk, 0.0), upper(nEdge * blk, 0.0);
  for (const auto& color : colors) {
    for (auto iEdge : color) {
      const size_t i = data.node0[iEdge], j = data.node1[iEdge];
      for (size_t v = 0; v < nVar; ++v) {
        res[i * nVar + v] += edge.flux[iEdge * nVar + v];
        res[j * nVar + v] -= edge.flux[iEdge * nVar + v];
      }
      for (size_t k = 0; k < blk; ++k) {
        diag[i * blk + k] += edge.jac_i[iEdge * blk + k];
        diag[j * blk + k] -= edge.jac_j[iEdge * blk + k];
        upper[iEdge * blk + k] = edge.jac_j[iEdge * blk + k];
        lower[size_t(toLower[iEdge]) * blk + k] = -edge.jac_i[iEdge * blk + k];
      }
    }
  }

  /*--- A colouring that is not one (all the edges in one colour) must be replaced. ---*/
  std::vector<ef_device::EdgeColor> hostColors;
  std::vector<uint32_t> all(nEdge);
  std::iota(all.begin(), all.end(), 0u);
  if (badColoring) {
    hostColors.push_back({all.data(), all.size()});
  } else {
    for (const auto& color : colors) hostColors.push_back({color.data(), color.size()});
  }
  ef_device::CEdgeFluxDevice device(nPoint, nEdge, dataDevice.node0.data(), dataDevice.node1.data(), toLower.data(),
                                    hostColors);
  CHECK(device.ColoringRebuilt() == badColoring);

  DeviceCopy<double> dRes(std::vector<double>(res.size(), 3.0));
  DeviceCopy<double> dDiag(std::vector<double>(diag.size(), 3.0));
  DeviceCopy<double> dLower(std::vector<double>(lower.size(), 3.0));
  DeviceCopy<double> dUpper(std::vector<double>(upper.size(), 3.0));
  ef_device::AssemblyTargets targets{dRes.get(), dDiag.get(), dLower.get(), dUpper.get(), nEdge, nEdge};
  std::vector<double> massFlux(nEdge, -1.0);
  REQUIRE(device.Compute(MakeSetup(nDim, scheme, viscous, p), true, ramp, ef::FlowView(), dataDevice.View(), targets,
                         ef_device::ClearMode::ALL, massFlux.data()));

  const auto dr = ef_device::CompareBlocks(dRes.Download().data(), res.data(), nPoint, nVar);
  const auto dd = ef_device::CompareBlocks(dDiag.Download().data(), diag.data(), nPoint, blk);
  const auto du = ef_device::CompareBlocks(dUpper.Download().data(), upper.data(), nEdge, blk);
  const auto dl = ef_device::CompareBlocks(dLower.Download().data(), lower.data(), nEdge, blk);
  /*--- The density flux of an edge is the first entry of its flux. ---*/
  double dMass = 0.0, scaleMass = 0.0;
  for (size_t iEdge = 0; iEdge < nEdge; ++iEdge) {
    dMass = std::max(dMass, std::abs(massFlux[iEdge] - edge.flux[iEdge * nVar]));
    scaleMass = std::max(scaleMass, std::abs(edge.flux[iEdge * nVar]));
  }

  std::cout << std::scientific << std::setprecision(2) << "Edge assembly " << nDim << "D " << name << " (" << colors.size()
            << " colors" << (badColoring ? ", rebuilt" : "") << "): max rel. diff to the array maximum residual "
            << dr.maxRelGlobal << " D " << dd.maxRelGlobal << ", to the block maximum U " << du.maxRelBlock << " L "
            << dl.maxRelBlock << ", density flux " << dMass / scaleMass << std::endl;
  CHECK(dr.maxRelGlobal <= kTolerance);
  CHECK(dd.maxRelGlobal <= kTolerance);
  CHECK(du.maxRelBlock <= kTolerance);
  CHECK(dl.maxRelBlock <= kTolerance);
  CHECK(dMass <= kTolerance * scaleMass);
  CHECK(dr.nNonFinite + dd.nNonFinite + du.nNonFinite + dl.nNonFinite == 0);
}

template <size_t nDim>
void CheckAssemblyAll() {
  auto p = BaseParams();
  p.muscl = true;
  p.umusclKappa = 0.25;
  p.limiterType = LIMITER::VENKATAKRISHNAN;
  CheckAssembly<nDim, ef::RoeFlux<nDim>, ViscousTerms<nDim>, true>("Roe MUSCL viscous", ef::FluxScheme::ROE, true, p, false);
  CheckAssembly<nDim, ef::RoeFlux<nDim>, ef::NoViscousTerms<nDim>, true>("Roe MUSCL", ef::FluxScheme::ROE, false, p,
                                                                         true);
  p = BaseParams();
  CheckAssembly<nDim, ef::JSTFlux<nDim>, ViscousTerms<nDim>, false>("JST viscous", ef::FluxScheme::JST, true, p, false);
  CheckAssembly<nDim, ef::JSTFlux<nDim>, ef::NoViscousTerms<nDim>, false>("JST", ef::FluxScheme::JST, false, p, true);
  CheckAssembly<nDim, ef::JSTkeFlux<nDim>, ViscousTerms<nDim>, false>("JST_KE viscous", ef::FluxScheme::JST_KE, true, p,
                                                                      false);
  CheckAssembly<nDim, ef::JSTmatFlux<nDim>, ef::NoViscousTerms<nDim>, false>("JST_MAT", ef::FluxScheme::JST_MAT, false,
                                                                             p, true);
  CheckAssembly<nDim, ef::LaxFlux<nDim>, ViscousTerms<nDim>, false>("LAX viscous", ef::FluxScheme::LAX, true, p, false);
  p.muscl = true;
  p.umusclKappa = 0.25;
  p.limiterType = LIMITER::VENKATAKRISHNAN;
  CheckAssembly<nDim, ef::MSWFlux<nDim>, ViscousTerms<nDim>, true>("MSW MUSCL viscous", ef::FluxScheme::MSW, true, p,
                                                                   false);
  CheckAssembly<nDim, ef::MSWFlux<nDim>, ef::NoViscousTerms<nDim>, true>("MSW MUSCL", ef::FluxScheme::MSW, false, p,
                                                                         true);
}

/*============================================================================================================
 * SLAU and SLAU2 have no SIMD numerics: ef::scalarUpwindEdgeFlux (host and the device edge kernel of the solver)
 * against the classes of the scalar edge loop of the CPU, CUpwSLAU_Flow / CUpwSLAU2_Flow and CAvgGrad_Flow, with the
 * reconstruction of CEulerSolver::Upwind_Residual (which is part of the solver, it is repeated here).
 *============================================================================================================*/

/*--- Round-off of the Jacobians of the CPU numerics themselves: a change of one ulp of the input moves them by 1.2e-12
 *    (3D). The accurate Jacobians are differences for a perturbation of 1e-4, which amplifies it to 3e-10. ---*/
constexpr double kToleranceJacobian = 1e-11;
constexpr double kToleranceFiniteDiff = 1e-8;

struct SlauCase {
  bool slau2 = false;
  bool viscous = false;
  bool implicit = true;
  bool accurate = false;
  ENUM_ROELOWDISS lowDiss = NO_ROELOWDISS;
  bool muscl = false;
  LIMITER limiter = LIMITER::NONE;
  double kappa = 0.0, ramp = 1.0;
  bool correct = true, qcr = false;
};

/*--- Flow regimes on top of the random data (the edges connect pairs of points): subsonic, supersonic in both
 *    directions and both ways (|M| > 1 branches), stagnation and reconstructions that are not physical. ---*/
template <size_t nDim>
void SlauStates(Synthetic<nDim>& data) {
  constexpr size_t nPrimVar = Synthetic<nDim>::nPrimVar;
  constexpr size_t nRows = Synthetic<nDim>::nGradRows;
  std::mt19937_64 gen(2024);
  std::uniform_real_distribution<double> uni(0.0, 1.0), sgn(-1.0, 1.0);

  /*--- Gradients of (T, v, p, rho, h) by meaning. ---*/
  for (auto* g : {&data.gradRecon, &data.gradPrim}) {
    for (size_t iPoint = 0; iPoint < data.nPoint; ++iPoint) {
      for (size_t iRow = 0; iRow < nRows; ++iRow) {
        double scale = 300;
        if (iRow == 0) scale = 100;
        if (iRow == nDim + 1) scale = 2e4;
        if (iRow == nDim + 2) scale = 0.5;
        if (iRow == nDim + 3) scale = 1e5;
        for (size_t iDim = 0; iDim < nDim; ++iDim) (*g)[(iPoint * nRows + iRow) * nDim + iDim] = scale * sgn(gen);
      }
    }
  }

  for (size_t iEdge = 0; iEdge < data.nEdge; ++iEdge) {
    const auto regime = iEdge % 8;
    double n[nDim], area = 0;
    for (size_t iDim = 0; iDim < nDim; ++iDim) area += std::pow(data.normal[iEdge * nDim + iDim], 2);
    for (size_t iDim = 0; iDim < nDim; ++iDim) n[iDim] = data.normal[iEdge * nDim + iDim] / std::sqrt(area);

    for (size_t side = 0; side < 2; ++side) {
      const size_t iPoint = side == 0 ? data.node0[iEdge] : data.node1[iEdge];
      double* V = &data.prim[iPoint * nPrimVar];
      const double c = V[nDim + 4];
      double v2 = 0;
      for (size_t iDim = 0; iDim < nDim; ++iDim) {
        double& u = V[1 + iDim];
        if (regime == 1) u = (1.5 + uni(gen)) * c * n[iDim] + 20 * sgn(gen);
        if (regime == 2) u = -(1.5 + uni(gen)) * c * n[iDim] + 20 * sgn(gen);
        if (regime == 3) u = (side == 0 ? 1.5 : -1.5) * c * n[iDim];
        if (regime == 4) u = 0.0;
        if (regime == 5) u = (1.0 + 0.2 * sgn(gen)) * c * n[iDim]; /*--- About sonic. ---*/
        v2 += u * u;
      }
      V[nDim + 3] = V[nDim + 8] * V[0] + 0.5 * v2;
      /*--- Negative pressure or density (regime 6), negative sound speed (regime 7). ---*/
      for (size_t iDim = 0; iDim < nDim; ++iDim) {
        const double along = (side == 0 ? 1.0 : -1.0) * (data.coord[data.node1[iEdge] * nDim + iDim] -
                                                         data.coord[data.node0[iEdge] * nDim + iDim]);
        if (regime == 6 && side == iEdge / 8 % 2) {
          const size_t row = (iEdge / 16 % 2) ? nDim + 1 : nDim + 2;
          data.gradRecon[(iPoint * nRows + row) * nDim + iDim] = -1e8 * along;
        }
        if (regime == 7) data.gradRecon[(iPoint * nRows + nDim + 3) * nDim + iDim] = -1e9 * along;
      }
      if (regime == 6 || regime == 7) data.outlier[iPoint] = 0;
    }
    /*--- Limiters that do not remove the non-physical values, and no memory of earlier reconstructions. ---*/
    if (regime == 6 || regime == 7) data.counter[iEdge] = 0;
  }
  for (size_t iEdge = 6; iEdge < data.nEdge; iEdge += 8) {
    for (auto iPoint : {data.node0[iEdge], data.node1[iEdge], data.node0[iEdge + 1], data.node1[iEdge + 1]}) {
      for (size_t iRow = 0; iRow < nRows; ++iRow) data.limiter[iPoint * nRows + iRow] = 1.0;
    }
  }
}

/*--- The scalar loop of the CPU, one edge. ---*/
template <size_t nDim>
Result RunSlauCPU(const SlauCase& c, const CConfig* config, Synthetic<nDim>& data, size_t& nNonPhysical) {
  constexpr size_t nVar = nDim + 2;
  constexpr size_t nPrimVar = Synthetic<nDim>::nPrimVar;
  constexpr size_t nRows = Synthetic<nDim>::nGradRows;
  const size_t nEdge = data.nEdge;
  const bool lowDiss = c.lowDiss != NO_ROELOWDISS;

  std::unique_ptr<CNumerics> conv;
  if (c.slau2) {
    conv.reset(new CUpwSLAU2_Flow(nDim, nVar, config, lowDiss));
  } else {
    conv.reset(new CUpwSLAU_Flow(nDim, nVar, config, lowDiss));
  }
  CAvgGrad_Flow visc(nDim, nVar, c.correct, config);

  Result res;
  res.flux.resize(nEdge * nVar);
  res.jac_i.assign(nEdge * nVar * nVar, 0.0);
  res.jac_j.assign(nEdge * nVar * nVar, 0.0);
  nNonPhysical = 0;

  for (size_t iEdge = 0; iEdge < nEdge; ++iEdge) {
    const size_t iPoint = data.node0[iEdge], jPoint = data.node1[iEdge];
    const su2double* V_i = &data.prim[iPoint * nPrimVar];
    const su2double* V_j = &data.prim[jPoint * nPrimVar];
    const su2double* Coord_i = &data.coord[iPoint * nDim];
    const su2double* Coord_j = &data.coord[jPoint * nDim];
    const su2double* Normal = &data.normal[iEdge * nDim];

    conv->SetNormal(Normal);

    su2double Primitive_i[nPrimVar] = {0.0}, Primitive_j[nPrimVar] = {0.0};
    if (!c.muscl) {
      conv->SetPrimitive(V_i, V_j);
    } else {
      for (size_t iVar = 0; iVar < nRows; ++iVar) {
        const su2double V_ij = V_j[iVar] - V_i[iVar];
        su2double proj_i = 0.0, proj_j = 0.0;
        for (size_t iDim = 0; iDim < nDim; ++iDim) {
          proj_i += data.gradRecon[(iPoint * nRows + iVar) * nDim + iDim] * (Coord_j[iDim] - Coord_i[iDim]);
          proj_j += data.gradRecon[(jPoint * nRows + iVar) * nDim + iDim] * (Coord_j[iDim] - Coord_i[iDim]);
        }
        proj_i = c.ramp * LimiterHelpers<>::umusclProjection(proj_i, V_ij, c.kappa);
        proj_j = c.ramp * LimiterHelpers<>::umusclProjection(proj_j, V_ij, c.kappa);
        su2double lim_i = 1.0, lim_j = 1.0;
        if (c.limiter != LIMITER::NONE) {
          lim_i = data.limiter[iPoint * nRows + iVar];
          lim_j = data.limiter[jPoint * nRows + iVar];
        }
        lim_i *= 1 - data.outlier[iPoint] / 255.0;
        lim_j *= 1 - data.outlier[jPoint] / 255.0;
        Primitive_i[iVar] = V_i[iVar] + 0.5 * lim_i * proj_i;
        Primitive_j[iVar] = V_j[iVar] - 0.5 * lim_j * proj_j;
      }
      const bool neg_i = (Primitive_i[nDim + 1] < 0.0) || (Primitive_i[nDim + 2] < 0.0);
      const bool neg_j = (Primitive_j[nDim + 1] < 0.0) || (Primitive_j[nDim + 2] < 0.0);
      const su2double R = sqrt(fabs(Primitive_j[nDim + 2] / Primitive_i[nDim + 2]));
      su2double sq_vel = 0.0;
      for (size_t iDim = 0; iDim < nDim; ++iDim) {
        const su2double roeVelocity = (R * Primitive_j[iDim + 1] + Primitive_i[iDim + 1]) / (R + 1);
        sq_vel += pow(roeVelocity, 2);
      }
      const su2double roeEnthalpy = (R * Primitive_j[nDim + 3] + Primitive_i[nDim + 3]) / (R + 1);
      bool bad = ((1.4 - 1) * (roeEnthalpy - 0.5 * sq_vel) < 0.0) || neg_i || neg_j;

      /*--- CFlowVariable::UpdateNonPhysicalEdgeCounter. ---*/
      if (bad) data.counter[iEdge] = 21;
      data.counter[iEdge] = std::max<int8_t>(0, data.counter[iEdge] - 1);
      bad = data.counter[iEdge] > 0;
      nNonPhysical += bad;

      conv->SetPrimitive(bad ? V_i : Primitive_i, bad ? V_j : Primitive_j);
    }
    if (lowDiss) {
      conv->SetDissipation(data.roeDissip[iPoint], data.roeDissip[jPoint]);
      conv->SetSensor(data.sensor[iPoint], data.sensor[jPoint]);
    }

    const auto flux = conv->ComputeResidual(config);
    for (size_t iVar = 0; iVar < nVar; ++iVar) {
      res.flux[iEdge * nVar + iVar] = flux[iVar];
      if (!c.implicit) continue;
      for (size_t jVar = 0; jVar < nVar; ++jVar) {
        res.jac_i[iEdge * nVar * nVar + iVar * nVar + jVar] = flux.jacobian_i[iVar][jVar];
        res.jac_j[iEdge * nVar * nVar + iVar * nVar + jVar] = flux.jacobian_j[iVar][jVar];
      }
    }

    if (!c.viscous) continue;
    visc.SetCoord(Coord_i, Coord_j);
    visc.SetNormal(Normal);
    visc.SetPrimitive(V_i, V_j);
    visc.SetPrimVarGradient(CMatrixView<const su2double>(&data.gradPrim[iPoint * nRows * nDim], nDim),
                            CMatrixView<const su2double>(&data.gradPrim[jPoint * nRows * nDim], nDim));
    visc.SetTau_Wall(-1.0, -1.0);
    const auto viscous = visc.ComputeResidual(config);
    for (size_t iVar = 0; iVar < nVar; ++iVar) {
      res.flux[iEdge * nVar + iVar] -= viscous[iVar];
      if (!c.implicit) continue;
      for (size_t jVar = 0; jVar < nVar; ++jVar) {
        res.jac_i[iEdge * nVar * nVar + iVar * nVar + jVar] -= viscous.jacobian_i[iVar][jVar];
        res.jac_j[iEdge * nVar * nVar + iVar * nVar + jVar] -= viscous.jacobian_j[iVar][jVar];
      }
    }
  }
  return res;
}

/*--- The shared function on the host. ---*/
template <size_t nDim, class Flux, class Terms>
Result RunSlauHost(const ef::FlowParams& p, bool implicit, double ramp, const ef::FlowView& view, size_t nEdge) {
  constexpr size_t nVar = nDim + 2;
  Result res;
  res.flux.resize(nEdge * nVar);
  res.jac_i.assign(nEdge * nVar * nVar, 0.0);
  res.jac_j.assign(nEdge * nVar * nVar, 0.0);
  for (size_t iEdge = 0; iEdge < nEdge; ++iEdge) {
    Vector<double, nVar> flux;
    Matrix<double, nVar, nVar> jac_i, jac_j;
    ef::scalarUpwindEdgeFlux<nDim, Flux, Terms>(iEdge, p, implicit, ramp, view, flux, jac_i, jac_j);
    for (size_t iVar = 0; iVar < nVar; ++iVar) {
      res.flux[iEdge * nVar + iVar] = flux(iVar);
      if (!implicit) continue;
      for (size_t jVar = 0; jVar < nVar; ++jVar) {
        res.jac_i[iEdge * nVar * nVar + iVar * nVar + jVar] = jac_i(iVar, jVar);
        res.jac_j[iEdge * nVar * nVar + iVar * nVar + jVar] = jac_j(iVar, jVar);
      }
    }
  }
  return res;
}

template <size_t nDim>
void CheckSlau(const std::string& name, const SlauCase& c) {
  constexpr size_t nVar = nDim + 2;
  const size_t nEdge = 256, nPoint = 2 * nEdge;

  std::stringstream options;
  options << "SOLVER= " << (c.qcr ? "RANS\nKIND_TURB_MODEL= SA\nSA_OPTIONS= QCR2000" : "NAVIER_STOKES") << "\n";
  options << "REYNOLDS_NUMBER= 1000\nCONV_NUM_METHOD_FLOW= " << (c.slau2 ? "SLAU2" : "SLAU") << "\n";
  options << "USE_ACCURATE_FLUX_JACOBIANS= " << (c.accurate ? "YES" : "NO") << "\n";
  const char* lowDissName[] = {"FD", "NTS", "NTS_DUCROS", "FD_DUCROS"};
  if (c.lowDiss != NO_ROELOWDISS) {
    const auto k = c.lowDiss == FD ? 0 : c.lowDiss == NTS ? 1 : c.lowDiss == NTS_DUCROS ? 2 : 3;
    options << "ROE_LOW_DISSIPATION= " << lowDissName[k] << "\n";
  }
  std::streambuf* original = std::cout.rdbuf(nullptr);
  std::unique_ptr<CConfig> config(new CConfig(options, SU2_COMPONENT::SU2_CFD, false));
  std::cout.rdbuf(original);
  config->SetKind_TimeIntScheme(c.implicit ? EULER_IMPLICIT : EULER_EXPLICIT);
  REQUIRE(config->GetGamma() == 1.4);
  REQUIRE(config->GetPrandtl_Turb() == 0.9);
  REQUIRE(config->GetKind_RoeLowDiss() == c.lowDiss);

  ef::FlowParams p;
  p.gamma = 1.4;
  p.gasConst = 287.058;
  p.prandtlTurb = 0.9;
  p.muscl = c.muscl;
  p.limiterType = c.limiter;
  p.umusclKappa = c.kappa;
  p.roeLowDiss = c.lowDiss;
  p.accurateJacobian = c.accurate;
  p.correct = c.correct;
  p.useSA_QCR = c.qcr;

  Synthetic<nDim> data(nEdge, nPoint, 99 + nDim, true);
  SlauStates(data);
  /*--- No wall functions, as CConfig requires. ---*/
  Synthetic<nDim> dataHost = data, dataDevice = data;

  size_t nNonPhysical = 0;
  const auto cpu = RunSlauCPU<nDim>(c, config.get(), data, nNonPhysical);
  if (c.muscl) {
    /*--- The regimes 6 and 7 must be non-physical, and not every edge. ---*/
    CHECK(nNonPhysical >= nEdge / 8);
    CHECK(nNonPhysical <= nEdge * 3 / 4);
  }

  Result host;
  using NoTerms = ef::NoViscousTerms<nDim>;
  auto runHost = [&](auto flux) {
    using Flux = decltype(flux);
    if (c.viscous) return RunSlauHost<nDim, Flux, ViscousTerms<nDim>>(p, c.implicit, c.ramp, dataHost.View(), nEdge);
    return RunSlauHost<nDim, Flux, NoTerms>(p, c.implicit, c.ramp, dataHost.View(), nEdge);
  };
  host = c.slau2 ? runHost(ef::SLAUFlux<nDim, true>()) : runHost(ef::SLAUFlux<nDim, false>());

  /*--- The kernel of the solver, one edge per pair of points, so the assembled entries are those of the edges. ---*/
  std::vector<uint32_t> all(nEdge), toLower(nEdge);
  std::iota(all.begin(), all.end(), 0u);
  std::iota(toLower.begin(), toLower.end(), 0u);
  ef_device::CEdgeFluxDevice device(nPoint, nEdge, dataDevice.node0.data(), dataDevice.node1.data(), toLower.data(),
                                    {{all.data(), all.size()}});
  DeviceCopy<double> dRes(std::vector<double>(nPoint * nVar, 7.0));
  DeviceCopy<double> dDiag(std::vector<double>(nPoint * nVar * nVar, 7.0));
  DeviceCopy<double> dLower(std::vector<double>(nEdge * nVar * nVar, 7.0));
  DeviceCopy<double> dUpper(std::vector<double>(nEdge * nVar * nVar, 7.0));
  ef_device::AssemblyTargets targets{dRes.get(), dDiag.get(), dLower.get(), dUpper.get(), nEdge, nEdge};
  std::vector<double> massFlux(nEdge, -1.0);
  const auto scheme = c.slau2 ? ef::FluxScheme::SLAU2 : ef::FluxScheme::SLAU;
  REQUIRE(device.Compute(MakeSetup(nDim, scheme, c.viscous, p), c.implicit, c.ramp, ef::FlowView(), dataDevice.View(),
                         targets, ef_device::ClearMode::ALL, massFlux.data()));

  Result dev;
  const auto res = dRes.Download();
  dev.flux.resize(nEdge * nVar);
  for (size_t iEdge = 0; iEdge < nEdge; ++iEdge) {
    for (size_t iVar = 0; iVar < nVar; ++iVar) dev.flux[iEdge * nVar + iVar] = res[2 * iEdge * nVar + iVar];
    CHECK(massFlux[iEdge] == res[2 * iEdge * nVar]);
  }
  dev.jac_j = dUpper.Download();
  dev.jac_i = dLower.Download();
  for (auto& x : dev.jac_i) x = -x;

  auto jacDiff = [&](const Result& r) {
    if (!c.implicit) return 0.0;
    return std::max(Compare(cpu.jac_i, r.jac_i, nEdge).max, Compare(cpu.jac_j, r.jac_j, nEdge).max);
  };
  const double dFlux = Compare(cpu.flux, dev.flux, nEdge).max, dJac = jacDiff(dev);
  const double hFlux = Compare(cpu.flux, host.flux, nEdge).max, hJac = jacDiff(host);

  std::cout << std::scientific << std::setprecision(2) << (c.slau2 ? "SLAU2 " : "SLAU ") << nDim << "D " << name
            << ": vs CNumerics max rel. diff, device flux " << dFlux << " jac " << dJac << ", host flux " << hFlux
            << " jac " << hJac << ", non-physical edges " << nNonPhysical << "/" << nEdge << std::endl;

  const double jacTolerance = c.accurate ? kToleranceFiniteDiff : kToleranceJacobian;
  CHECK(dFlux <= kTolerance);
  CHECK(hFlux <= kTolerance);
  CHECK(dJac <= jacTolerance);
  CHECK(hJac <= jacTolerance);
  CHECK(data.counter == dataDevice.counter);
  CHECK(data.counter == dataHost.counter);
}

template <size_t nDim>
void CheckSlauAll() {
  for (bool slau2 : {false, true}) {
    for (bool accurate : {false, true}) {
      const std::string jac = accurate ? " accurate Jac." : "";
      SlauCase c;
      c.slau2 = slau2;
      c.accurate = accurate;
      CheckSlau<nDim>("first order" + jac, c);
      c.viscous = true;
      CheckSlau<nDim>("first order viscous" + jac, c);
      c.muscl = true;
      c.limiter = LIMITER::VENKATAKRISHNAN;
      c.kappa = 0.25;
      c.ramp = 0.9;
      CheckSlau<nDim>("MUSCL limited viscous" + jac, c);
      c.limiter = LIMITER::NONE;
      c.viscous = false;
      CheckSlau<nDim>("MUSCL" + jac, c);
      for (auto type : {FD, FD_DUCROS, NTS, NTS_DUCROS}) {
        c.lowDiss = type;
        c.viscous = true;
        CheckSlau<nDim>("MUSCL low diss. " + std::to_string(type) + jac, c);
      }
    }
    SlauCase c;
    c.slau2 = slau2;
    c.viscous = true;
    c.implicit = false;
    c.muscl = true;
    CheckSlau<nDim>("explicit", c);
    c.implicit = true;
    c.correct = false;
    c.qcr = true;
    CheckSlau<nDim>("QCR, no gradient correction", c);
  }
}

}  // namespace

TEST_CASE("SLAU and SLAU2 edge flux against the CPU numerics, 2D", "[CUDA]") { CheckSlauAll<2>(); }

TEST_CASE("SLAU and SLAU2 edge flux against the CPU numerics, 3D", "[CUDA]") { CheckSlauAll<3>(); }

TEST_CASE("Compressible flow edge fluxes on the GPU, 2D", "[CUDA]") { CheckAll<2>(); }

TEST_CASE("Compressible flow edge fluxes on the GPU, 3D", "[CUDA]") { CheckAll<3>(); }

TEST_CASE("Edge kernel of the flow on the GPU, per edge, 2D", "[CUDA]") { CheckKernelAll<2>(); }

TEST_CASE("Edge kernel of the flow on the GPU, per edge, 3D", "[CUDA]") { CheckKernelAll<3>(); }

TEST_CASE("Edge kernel of the flow on the GPU, assembly with colors, 2D", "[CUDA]") { CheckAssemblyAll<2>(); }

TEST_CASE("Edge kernel of the flow on the GPU, assembly with colors, 3D", "[CUDA]") { CheckAssemblyAll<3>(); }

TEST_CASE("Edge kernel of the flow on the GPU, schemes without a kernel", "[CUDA]") {
  auto setup = MakeSetup(2, ef::FluxScheme::ROE, false, BaseParams());
  for (auto scheme : {ef::FluxScheme::ROE, ef::FluxScheme::MSW, ef::FluxScheme::JST, ef::FluxScheme::JST_KE,
                      ef::FluxScheme::JST_MAT, ef::FluxScheme::LAX, ef::FluxScheme::SLAU, ef::FluxScheme::SLAU2}) {
    setup.scheme = scheme;
    CHECK(ef_device::CEdgeFluxDevice::HasKernel(setup));
  }
  /*--- The kernel of SLAU has no edge limiter. ---*/
  setup.scheme = ef::FluxScheme::SLAU2;
  setup.params.muscl = true;
  setup.params.limiterType = LIMITER::VAN_ALBADA_EDGE;
  CHECK_FALSE(ef_device::CEdgeFluxDevice::HasKernel(setup));
  setup.params.muscl = false;
  CHECK(ef_device::CEdgeFluxDevice::HasKernel(setup));
  /*--- A scheme of the host that the device does not know, and a dimension that it does not have. ---*/
  setup.scheme = static_cast<ef::FluxScheme>(99);
  CHECK_FALSE(ef_device::CEdgeFluxDevice::HasKernel(setup));
  setup.scheme = ef::FluxScheme::ROE;
  setup.nDim = 1;
  CHECK_FALSE(ef_device::CEdgeFluxDevice::HasKernel(setup));
  setup.nDim = 2;
  CHECK(ef_device::CEdgeFluxDevice::HasKernel(setup));
  setup.supported = false; /*--- e.g. the viscous terms of a real gas. ---*/
  CHECK_FALSE(ef_device::CEdgeFluxDevice::HasKernel(setup));
  setup.supported = true;
  setup.params.uq = true;
  CHECK_FALSE(ef_device::CEdgeFluxDevice::HasKernel(setup));
}

#endif
