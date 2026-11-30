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
#include <random>
#include <string>
#include <vector>

#include "catch.hpp"
#include "../../SU2_CFD/include/gradients/AdPreacc.hpp"
#include "../../SU2_CFD/include/gradients/greenGaussPoint.hpp"
#include "../../SU2_CFD/include/numerics_simd/flow/convection/upwind_flux.hpp"
#include "../../SU2_CFD/include/numerics_simd/flow/convection/centered_flux.hpp"
#include "../../SU2_CFD/include/numerics_simd/flow/diffusion/viscous_terms.hpp"
#include "../../SU2_CFD/include/numerics_simd/flow/edgeFluxDeviceCheck.hpp"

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

  Synthetic(size_t nEdge_, size_t nPoint_, unsigned seed) : nEdge(nEdge_), nPoint(nPoint_) {
    std::mt19937_64 gen(seed);
    std::uniform_real_distribution<double> uni(0.0, 1.0), sgn(-1.0, 1.0);

    /*--- Edges between distinct points. ---*/
    std::uniform_int_distribution<unsigned long> pick(0, nPoint - 1);
    node0.resize(nEdge);
    node1.resize(nEdge);
    for (size_t iEdge = 0; iEdge < nEdge; ++iEdge) {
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

}  // namespace

TEST_CASE("Compressible flow edge fluxes on the GPU, 2D", "[CUDA]") { CheckAll<2>(); }

TEST_CASE("Compressible flow edge fluxes on the GPU, 3D", "[CUDA]") { CheckAll<3>(); }

#endif
