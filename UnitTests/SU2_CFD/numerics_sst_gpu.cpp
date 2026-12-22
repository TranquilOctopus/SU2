/*!
 * \file numerics_sst_gpu.cpp
 * \brief Unit tests of the Menter SST numerics on the device: edge flux, blending functions, eddy viscosity and source.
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
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "catch.hpp"
#include "../../SU2_CFD/include/gradients/AdPreacc.hpp"
#include "../../SU2_CFD/include/gradients/greenGaussPoint.hpp"
#include "../../SU2_CFD/include/numerics/turbulent/sstDeviceCheck.hpp"
#include "../../SU2_CFD/include/numerics/turbulent/turb_sources.hpp"
#include "../../SU2_CFD/include/numerics_simd/flow/edge_view_host.hpp"
#include "../../SU2_CFD/include/numerics/turbulent/turb_sst_edge_flux.hpp"
#include "../../SU2_CFD/include/variables/CIncNSVariable.hpp"
#include "../../SU2_CFD/include/variables/CNSVariable.hpp"
#include "../../SU2_CFD/include/variables/CTurbSSTVariable.hpp"

/*============================================================================================================
 * Menter SST numerics: the code of the host (what the solver runs) against the same code on flat views of the data,
 * and against one edge or point per thread on the device.
 *
 * Edge flux: CScalarFlux_SST::ComputeFlux runs with the real variable classes (CNSVariable, CTurbSSTVariable: the path
 * of CScalarSolver::EdgeFluxResidual), with flat views of the same data on the host, and on the device. Blending
 * functions, eddy viscosity and source: the expressions that the shared functions replaced (copied here), the
 * classes of the solver (CTurbSSTVariable::SetBlendingFunc, CSourcePieceWise_TurbSST::ComputeResidual), the shared
 * functions on the host, and on the device. The states are synthetic: random but physical, with the edge cases of the
 * model (k close to zero, large omega, points at and next to the wall).
 *
 * The policy is that the results agree up to a relative difference of kTolerance, as for the other kernels. The host
 * is compiled with -O3 -march=native -ffast-math, and is free to rewrite expressions (reciprocals, products
 * contracted into FMAs), the device compiler is not (it contracts, and does not reassociate), and the math library
 * functions (pow, tanh) differ. The differences are measured per edge (point), relative to the largest entry of the
 * flux (the Jacobians, the residual), and the number of bitwise equal values is reported with them.
 *============================================================================================================*/

namespace {

constexpr double kTolerance = 1e-12;

using Indices = CEulerVariable::CIndices<unsigned short>;

/*--- Largest difference per row of "n" values (an edge, a point), relative to the largest value of the row. ---*/
struct Diff {
  double max = 0.0;
  size_t nBitwise = 0, nTotal = 0;
  void Merge(const Diff& other) {
    max = std::max(max, other.max);
    nBitwise += other.nBitwise;
    nTotal += other.nTotal;
  }
};

/*--- Values [first, first + n) of each of the "stride" values of a row. ---*/
Diff Compare(const std::vector<double>& a, const std::vector<double>& b, size_t stride, size_t first, size_t n) {
  Diff d;
  REQUIRE(a.size() == b.size());
  const size_t nRow = a.size() / stride;
  for (size_t iRow = 0; iRow < nRow; ++iRow) {
    double scale = 0.0, diff = 0.0;
    for (size_t k = first; k < first + n; ++k) {
      const double x = a[iRow * stride + k], y = b[iRow * stride + k];
      REQUIRE(std::isfinite(x));
      REQUIRE(std::isfinite(y));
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

/*--- Component "c" of the "stride" values of each point, the difference relative to the largest value of the field. The
 *    source is a sum of production and destruction terms that cancel at some points, where the difference relative to
 *    the (small) result would measure the cancellation and not the code. ---*/
Diff CompareField(const std::vector<double>& a, const std::vector<double>& b, size_t stride = 1, size_t c = 0) {
  Diff d;
  REQUIRE(a.size() == b.size());
  double scale = 0.0, diff = 0.0;
  for (size_t i = c; i < a.size(); i += stride) {
    REQUIRE(std::isfinite(a[i]));
    REQUIRE(std::isfinite(b[i]));
    scale = std::max(scale, std::abs(a[i]));
    diff = std::max(diff, std::abs(a[i] - b[i]));
    d.nBitwise += (std::memcmp(&a[i], &b[i], sizeof(double)) == 0);
    ++d.nTotal;
  }
  d.max = scale > 0 ? diff / scale : diff;
  return d;
}

/*--- All the components of a field of "stride" values per point. ---*/
Diff CompareFields(const std::vector<double>& a, const std::vector<double>& b, size_t stride) {
  Diff d;
  for (size_t c = 0; c < stride; ++c) d.Merge(CompareField(a, b, stride, c));
  return d;
}

std::unique_ptr<CConfig> MakeConfig(const std::string& options) {
  auto origBuf = std::cout.rdbuf();
  std::cout.rdbuf(nullptr);
  std::stringstream ss(options);
  std::unique_ptr<CConfig> config(new CConfig(ss, SU2_COMPONENT::SU2_CFD, false));
  std::cout.rdbuf(origBuf);
  return config;
}

/*--- The closure constants of the solver (CTurbSSTSolver), for the version 1994 or 2003. ---*/
void MakeConstants(bool v1994, su2double* c) {
  c[0] = 0.85;
  c[1] = 1.0;
  c[2] = 0.5;
  c[3] = 0.856;
  c[4] = 0.075;
  c[5] = 0.0828;
  c[6] = 0.09;
  c[7] = 0.31;
  if (v1994) {
    c[8] = c[4] / c[6] - c[2] * 0.41 * 0.41 / std::sqrt(c[6]);
    c[9] = c[5] / c[6] - c[3] * 0.41 * 0.41 / std::sqrt(c[6]);
    c[10] = 20.0;
  } else {
    c[8] = 5.0 / 9.0;
    c[9] = 0.44;
    c[10] = 10.0;
  }
}

/*--- Random state of a point of the SST model, with the edge cases of the model. ---*/
struct State {
  double k, omega, dist;
};

template <class Gen>
State RandomState(Gen& gen) {
  std::uniform_real_distribution<double> uni(0.0, 1.0);
  State s;
  const double r = uni(gen);
  /*--- k: of the order of the freestream turbulence to a few percent of the velocity squared, or zero. ---*/
  s.k = (r < 0.08) ? 1e-14 * uni(gen) : (r < 0.12 ? 0.0 : std::pow(10.0, -6.0 + 7.0 * uni(gen)));
  const double q = uni(gen);
  /*--- omega: from the freestream (a few) to the wall values of fine meshes, some very large. ---*/
  s.omega = (q < 0.08) ? 1e9 * (1.0 + uni(gen)) : std::pow(10.0, 0.5 + 6.0 * uni(gen));
  const double p = uni(gen);
  /*--- distance: at the wall (the source is zero), next to it, and away. ---*/
  s.dist = (p < 0.06) ? 1e-12 * uni(gen) : (p < 0.10 ? 1e-10 : (p < 0.2 ? 1e-9 + 1e-6 * uni(gen) : 1e-6 + 0.1 * uni(gen)));
  return s;
}

/*============================================================================================================
 * Edge flux.
 *============================================================================================================*/

template <size_t nDim>
struct EdgeFixture {
  static constexpr size_t nPrimVar = nDim + 9;

  size_t nEdge, nPoint;
  std::unique_ptr<CConfig> config;
  std::unique_ptr<CFlowVariable> flow;
  std::unique_ptr<CTurbSSTVariable> turb;
  std::vector<unsigned long> node0, node1;
  su2activematrix normal, coord, gridVel;
  su2activevector massFlux;

  EdgeFixture(size_t nEdge_, size_t nPoint_, unsigned seed, bool inc = false, const std::string& extra = "")
      : nEdge(nEdge_), nPoint(nPoint_) {
    config = MakeConfig(
        std::string(inc ? "SOLVER= INC_RANS\nVISCOSITY_MODEL= CONSTANT_VISCOSITY\n" : "SOLVER= RANS\n") +
        "KIND_TURB_MODEL= SST\n"
        "REYNOLDS_NUMBER= 5e6\n"
        "MUSCL_FLOW= YES\n"
        "SLOPE_LIMITER_FLOW= VENKATAKRISHNAN\n" + extra);
    const su2double velocity[3] = {1.0, 0.0, 0.0};
    if (inc) {
      flow.reset(new CIncNSVariable(0.0, velocity, 300.0, nPoint, nDim, nDim + 2, config.get()));
    } else {
      flow.reset(new CNSVariable(1.0, velocity, 1e5, nPoint, nDim, nDim + 2, config.get()));
    }
    su2double constants[11];
    MakeConstants(false, constants);
    turb.reset(new CTurbSSTVariable(1e-3, 100.0, 1e-3, nPoint, nDim, 2, constants, config.get()));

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
    normal.resize(nEdge, nDim);
    for (size_t iEdge = 0; iEdge < nEdge; ++iEdge)
      for (size_t iDim = 0; iDim < nDim; ++iDim) normal(iEdge, iDim) = 1e-2 * sgn(gen);
    massFlux.resize(nEdge);
    for (size_t iEdge = 0; iEdge < nEdge; ++iEdge) massFlux(iEdge) = 1e-3 * sgn(gen);

    coord.resize(nPoint, nDim);
    gridVel.resize(nPoint, nDim);
    for (size_t iPoint = 0; iPoint < nPoint; ++iPoint) {
      for (size_t iDim = 0; iDim < nDim; ++iDim) {
        coord(iPoint, iDim) = 0.2 * uni(gen);
        gridVel(iPoint, iDim) = 5 * sgn(gen);
      }
    }

    /*--- Flow: primitives (air), the gradients and the limiters of those that are reconstructed. ---*/
    const size_t nGradRows = flow->GetnPrimVarGrad();
    REQUIRE(nGradRows >= nDim + 3);
    for (size_t iPoint = 0; iPoint < nPoint; ++iPoint) {
      const double T = 250 + 100 * uni(gen), p = 1e5 * (0.8 + 0.4 * uni(gen)), rho = p / (287.058 * T);
      const double mu = 1.8e-5 * (0.8 + 0.4 * uni(gen));
      double v2 = 0.0;
      flow->SetPrimitive(iPoint, 0, inc ? p : T);
      for (size_t iDim = 0; iDim < nDim; ++iDim) {
        const double v = 200 * sgn(gen);
        v2 += v * v;
        flow->SetPrimitive(iPoint, 1 + iDim, v);
      }
      flow->SetPrimitive(iPoint, nDim + 1, inc ? T : p);
      flow->SetPrimitive(iPoint, nDim + 2, rho);
      flow->SetPrimitive(iPoint, nDim + 3, 1004.5 * T + 0.5 * v2);
      flow->SetPrimitive(iPoint, nDim + 4, std::sqrt(1.4 * 287.058 * T));
      flow->SetPrimitive(iPoint, nDim + 5, mu);
      flow->SetPrimitive(iPoint, nDim + 6, mu * 10 * uni(gen));
      flow->SetPrimitive(iPoint, nDim + 7, 1004.5 * mu / 0.72);
      flow->SetPrimitive(iPoint, nDim + 8, 1004.5);

      auto& gradRecon = flow->GetGradient_Reconstruction();
      for (size_t iRow = 0; iRow < nGradRows; ++iRow)
        for (size_t iDim = 0; iDim < nDim; ++iDim) gradRecon(iPoint, iRow, iDim) = 300 * sgn(gen);
      for (size_t iRow = 0; iRow < nGradRows; ++iRow) flow->GetLimiter_Primitive()(iPoint, iRow) = uni(gen);

      /*--- SST: k, omega, their gradients and limiters, and the blending function of the variable class. ---*/
      const State s = RandomState(gen);
      turb->GetSolution()(iPoint, 0) = s.k;
      turb->GetSolution()(iPoint, 1) = s.omega;
      for (size_t iDim = 0; iDim < nDim; ++iDim) {
        turb->GetGradient()(iPoint, 0, iDim) = 1e-1 * sgn(gen);
        turb->GetGradient()(iPoint, 1, iDim) = 1e3 * sgn(gen);
        for (size_t iVar = 0; iVar < 2; ++iVar)
          turb->GetGradient_Reconstruction()(iPoint, iVar, iDim) = turb->GetGradient()(iPoint, iVar, iDim) * sgn(gen);
      }
      for (size_t iVar = 0; iVar < 2; ++iVar) turb->GetLimiter()(iPoint, iVar) = uni(gen);
      turb->SetBlendingFunc(iPoint, mu, s.dist, rho, TURB_TRANS_MODEL::NONE);
    }
  }

  /*--- Host views of the data (they do not copy it). ---*/
  sa_device::EdgeFluxData Data() const {
    sa_device::EdgeFluxData d;
    d.edgeNodes[0] = node0.data();
    d.edgeNodes[1] = node1.data();
    d.normal = ef::makeMatrixView(normal);
    d.massFlux = massFlux.data();
    d.coord = ef::makeMatrixView(coord);
    d.gridVel = ef::makeMatrixView(gridVel);
    d.scalar.solution = ef::makeMatrixView(turb->GetSolution());
    d.scalar.gradient = ef::makeMatrix3View(turb->GetGradient());
    d.scalar.gradRecon = ef::makeMatrix3View(turb->GetGradient_Reconstruction());
    d.scalar.limiter = ef::makeMatrixView(turb->GetLimiter());
    d.scalar.f1 = ef::makeVectorView(turb->GetF1blending());
    d.flow.primitives = ef::makeMatrixView(flow->GetPrimitive());
    d.flow.gradRecon = ef::makeMatrix3View(flow->GetGradient_Reconstruction());
    d.flow.limiter = ef::makeMatrixView(flow->GetLimiter_Primitive());
    d.flow.nPrimVarGrad = static_cast<unsigned short>(flow->GetnPrimVarGrad());
    return d;
  }
};

template <size_t nDim>
void WriteResult(std::vector<double>& out, size_t iEdge, const EdgeResidual<su2double, 2>& res, bool implicit) {
  double* o = &out[20 * iEdge];
  for (int i = 0; i < 2; ++i) {
    o[i] = res.flux_i(i);
    o[2 + i] = res.flux_j(i);
  }
  if (implicit) {
    for (int i = 0; i < 2; ++i) {
      for (int j = 0; j < 2; ++j) {
        o[4 + 2 * i + j] = res.jac_ii(i, j);
        o[8 + 2 * i + j] = res.jac_ij(i, j);
        o[12 + 2 * i + j] = res.jac_ji(i, j);
        o[16 + 2 * i + j] = res.jac_jj(i, j);
      }
    }
  }
}

/*--- The path of the solver: the variable classes of the host. ---*/
template <size_t nDim>
std::vector<double> RunHost(const EdgeFixture<nDim>& f, const ScalarFluxOptions& opt,
                            const sf::ScalarFluxParams& params) {
  using Scheme = sgpu::CScalarFlux_SST<su2double, Indices, nDim, 2>;
  const Scheme flux(params, Indices(nDim, 0));

  const sgpu::EdgeSide<CTurbSSTVariable> side{*f.turb, f.flow.get(), CMatrixView<const su2double>(f.coord),
                                        CMatrixView<const su2double>(f.gridVel)};

  std::vector<double> out(20 * f.nEdge, 0.0);
  for (size_t iEdge = 0; iEdge < f.nEdge; ++iEdge) {
    const auto normal = gatherVariables<nDim>(iEdge, f.normal);
    const double massFlux = opt.boundedScalar ? f.massFlux(iEdge) : 0.0;
    const auto res = flux.ComputeFlux(opt, f.node0[iEdge], side, f.node1[iEdge], side, normal, massFlux);
    WriteResult<nDim>(out, iEdge, res, opt.implicit);
  }
  return out;
}

/*--- Flat views of the same data, on the host, with the type of the device. ---*/
template <size_t nDim>
std::vector<double> RunViews(const EdgeFixture<nDim>& f, const ScalarFluxOptions& opt,
                             const sf::ScalarFluxParams& params) {
  using Scheme = sgpu::CScalarFlux_SST<double, Indices, nDim, 2>;
  const Scheme flux(params, Indices(nDim, 0));

  const auto data = f.Data();
  const sgpu::EdgeSide<sf::ScalarNodesView> side{data.scalar, &data.flow, data.coord, data.gridVel};

  std::vector<double> out(20 * f.nEdge, 0.0);
  for (size_t iEdge = 0; iEdge < f.nEdge; ++iEdge) {
    const auto normal = gatherVariables<nDim>(iEdge, data.normal);
    const double massFlux = opt.boundedScalar ? data.massFlux[iEdge] : 0.0;
    const auto res = flux.template ComputeFlux<gg::NoPreacc>(opt, data.edgeNodes[0][iEdge], side,
                                                             data.edgeNodes[1][iEdge], side, normal, massFlux);
    WriteResult<nDim>(out, iEdge, res, opt.implicit);
  }
  return out;
}

template <size_t nDim>
void CheckEdgeFlux(const std::string& name, const ScalarFluxOptions& opt, const sf::ScalarFluxParams& params) {
  const size_t nEdge = 160, nPoint = 70;
  EdgeFixture<nDim> f(nEdge, nPoint, 8765 + nDim);

  const auto host = RunHost<nDim>(f, opt, params);
  const auto views = RunViews<nDim>(f, opt, params);

  std::vector<double> device;
  REQUIRE(sst_device::ComputeSSTEdgeFluxes(nDim, false, opt, params, f.Data(), nEdge, nPoint, device));

  /*--- Flux (both rows) and Jacobians (the four blocks) are compared separately. ---*/
  auto compare = [&](const std::vector<double>& x) {
    Diff d = Compare(host, x, 20, 0, 4);
    if (opt.implicit) d.Merge(Compare(host, x, 20, 4, 16));
    return d;
  };
  const Diff dViews = compare(views);
  const Diff dDevice = compare(device);

  std::cout << std::scientific << std::setprecision(2) << "SST edge flux " << nDim << "D " << name
            << ": views vs host max rel. diff " << dViews.max << " (bitwise " << dViews.nBitwise << "/" << dViews.nTotal
            << "), device vs host " << dDevice.max << " (bitwise " << dDevice.nBitwise << "/" << dDevice.nTotal << ")"
            << std::endl;

  CHECK(dViews.max <= kTolerance);
  CHECK(dDevice.max <= kTolerance);
}

ScalarFluxOptions Interior(bool muscl, bool accurate) {
  ScalarFluxOptions opt;
  opt.implicit = true;
  opt.convective = true;
  opt.viscous = true;
  opt.correctGradient = true;
  opt.muscl = muscl;
  opt.accurateJacobians = accurate;
  return opt;
}

template <size_t nDim>
void CheckEdgeFluxAll() {
  sf::ScalarFluxParams p;
  p.kappa = 0.25;
  p.umusclRamp = 0.9;
  p.kappaFlow = 0.5;

  /*--- First order, and MUSCL with the point limiter, the edge limiter and no limiter; with and without the exact
   * Jacobians of the cross diffusion coefficient. ---*/
  for (auto accurate : {false, true}) {
    const std::string model = accurate ? " accurate Jacobians" : "";
    p.limiterType = LIMITER::NONE;
    p.musclFlow = false;
    CheckEdgeFlux<nDim>("1st order" + model, Interior(false, accurate), p);

    for (auto limiter : {LIMITER::VENKATAKRISHNAN, LIMITER::VAN_ALBADA_EDGE, LIMITER::NONE}) {
      p.limiterType = limiter;
      p.limiterTypeFlow = LIMITER::VENKATAKRISHNAN;
      p.musclFlow = true;
      CheckEdgeFlux<nDim>("MUSCL, MUSCL velocity" + model, Interior(true, accurate), p);
      p.musclFlow = false;
      CheckEdgeFlux<nDim>("MUSCL" + model, Interior(true, accurate), p);
    }
  }

  /*--- The flow limiter of the velocity: none, and the edge limiter. ---*/
  p.limiterType = LIMITER::VENKATAKRISHNAN;
  p.musclFlow = true;
  for (auto limiter : {LIMITER::NONE, LIMITER::VAN_ALBADA_EDGE}) {
    p.limiterTypeFlow = limiter;
    CheckEdgeFlux<nDim>("MUSCL velocity limiter " + std::to_string(static_cast<int>(limiter)), Interior(true, true), p);
  }

  /*--- Grid motion and the bounded scalar (divides the mass flux by the density). ---*/
  p.limiterTypeFlow = LIMITER::VENKATAKRISHNAN;
  auto opt = Interior(true, true);
  opt.dynamicGrid = true;
  CheckEdgeFlux<nDim>("dynamic grid", opt, p);
  opt = Interior(true, true);
  opt.boundedScalar = true;
  CheckEdgeFlux<nDim>("bounded scalar", opt, p);

  /*--- Explicit, and the boundary flags: convection only, one row, the diffusion with one row. ---*/
  opt = Interior(true, true);
  opt.implicit = false;
  CheckEdgeFlux<nDim>("explicit", opt, p);
  opt = Interior(false, true);
  opt.viscous = false;
  opt.correctGradient = false;
  opt.oneSided = true;
  CheckEdgeFlux<nDim>("boundary, convective", opt, p);
  opt = Interior(false, true);
  opt.convective = false;
  opt.oneSided = true;
  CheckEdgeFlux<nDim>("boundary, diffusive", opt, p);
}

/*============================================================================================================
 * Points: blending functions, eddy viscosity, source.
 *============================================================================================================*/

struct PointFixture {
  unsigned nDim;
  size_t nPoint;
  std::vector<double> k, omega, rho, mu, muT, dist, strain, volume, vorticity, gradient, F1, F2, CDkw;
  size_t nPrimVar, nGradRows;
  std::vector<double> primVar, primGrad;

  PointFixture(unsigned nDim_, size_t nPoint_, unsigned seed) : nDim(nDim_), nPoint(nPoint_) {
    nPrimVar = nDim + 9;
    nGradRows = nDim + 4;
    std::mt19937_64 gen(seed);
    std::uniform_real_distribution<double> uni(0.0, 1.0), sgn(-1.0, 1.0);

    k.resize(nPoint);
    omega.resize(nPoint);
    rho.resize(nPoint);
    mu.resize(nPoint);
    muT.resize(nPoint);
    dist.resize(nPoint);
    strain.resize(nPoint);
    volume.resize(nPoint);
    vorticity.resize(3 * nPoint);
    gradient.resize(2 * nDim * nPoint);
    F1.resize(nPoint);
    F2.resize(nPoint);
    CDkw.resize(nPoint);
    primVar.assign(nPrimVar * nPoint, 0.0);
    primGrad.assign(nGradRows * nDim * nPoint, 0.0);

    for (size_t i = 0; i < nPoint; ++i) {
      const State s = RandomState(gen);
      k[i] = s.k;
      omega[i] = s.omega;
      dist[i] = s.dist;
      rho[i] = 0.5 + uni(gen);
      mu[i] = 1.8e-5 * (0.8 + 0.4 * uni(gen));
      /*--- Eddy viscosity of the order of the molecular one to a few hundred times it (the V2003 source divides by it). ---*/
      muT[i] = mu[i] * (1e-3 + 1e3 * uni(gen));
      strain[i] = (uni(gen) < 0.05) ? 0.0 : 1e4 * uni(gen);
      volume[i] = 1e-6 * (0.5 + uni(gen));
      for (size_t c = 0; c < 3; ++c) vorticity[3 * i + c] = (nDim == 2 && c < 2) ? 0.0 : 1e4 * sgn(gen);
      if (uni(gen) < 0.05) std::fill_n(&vorticity[3 * i], 3, 0.0);
      for (size_t c = 0; c < nDim; ++c) {
        gradient[2 * nDim * i + c] = 1e-1 * sgn(gen);
        gradient[2 * nDim * i + nDim + c] = 1e3 * sgn(gen);
      }
      primVar[nPrimVar * i + nDim + 2] = rho[i];
      primVar[nPrimVar * i + nDim + 4] = 340.0;
      primVar[nPrimVar * i + nDim + 5] = mu[i];
      primVar[nPrimVar * i + nDim + 6] = muT[i];
      for (size_t r = 0; r < nGradRows; ++r)
        for (size_t d = 0; d < nDim; ++d) primGrad[(i * nGradRows + r) * nDim + d] = 1e3 * sgn(gen);
    }
  }

  sst_device::PointData Data() const {
    sst_device::PointData d;
    d.k = k.data();
    d.omega = omega.data();
    d.density = rho.data();
    d.laminarViscosity = mu.data();
    d.eddyViscosity = muT.data();
    d.dist = dist.data();
    d.strainMag = strain.data();
    d.volume = volume.data();
    d.vorticity = vorticity.data();
    d.gradient = gradient.data();
    d.F1 = F1.data();
    d.F2 = F2.data();
    return d;
  }
};

/*--- Constants of the model as the functions of the host take them. ---*/
const su2double kSigmaOm2 = 0.856, kBetaStar = 0.09, kA1 = 0.31;

/*--- CTurbSSTVariable::SetBlendingFunc, as it was before the functions were shared. ---*/
void ReferenceBlending(unsigned nDim, double prodLimConst, const PointFixture& f, size_t i, double& F1, double& F2,
                       double& CDkw) {
  const double* g = &f.gradient[2 * nDim * i];
  CDkw = 0.0;
  for (unsigned d = 0; d < nDim; d++) CDkw += g[d] * g[nDim + d];
  CDkw *= 2.0 * f.rho[i] * kSigmaOm2 / f.omega[i];
  CDkw = std::max(CDkw, std::pow(10.0, -prodLimConst));

  const double arg2A = std::sqrt(f.k[i]) / (kBetaStar * f.omega[i] * f.dist[i] + EPS * EPS);
  const double arg2B = 500.0 * f.mu[i] / (f.rho[i] * f.dist[i] * f.dist[i] * f.omega[i] + EPS * EPS);
  double arg2 = std::max(arg2A, arg2B);
  const double arg1 = std::min(arg2, 4.0 * f.rho[i] * kSigmaOm2 * f.k[i] / (CDkw * f.dist[i] * f.dist[i] + EPS * EPS));
  F1 = std::tanh(std::pow(arg1, 4.0));
  arg2 = std::max(2.0 * arg2A, arg2B);
  F2 = std::tanh(std::pow(arg2, 2.0));
}

/*--- The variable class of the solver on the same data. ---*/
void RunVariableBlending(unsigned nDim, bool v1994, PointFixture& f, std::vector<double>& out) {
  auto config = MakeConfig("SOLVER= RANS\nKIND_TURB_MODEL= SST\nREYNOLDS_NUMBER= 5e6\n");
  su2double constants[11];
  MakeConstants(v1994, constants);
  CTurbSSTVariable turb(1e-3, 100.0, 1e-3, f.nPoint, nDim, 2, constants, config.get());
  out.assign(3 * f.nPoint, 0.0);
  for (size_t i = 0; i < f.nPoint; ++i) {
    turb.GetSolution()(i, 0) = f.k[i];
    turb.GetSolution()(i, 1) = f.omega[i];
    for (size_t d = 0; d < nDim; ++d) {
      turb.GetGradient()(i, 0, d) = f.gradient[2 * nDim * i + d];
      turb.GetGradient()(i, 1, d) = f.gradient[2 * nDim * i + nDim + d];
    }
    turb.SetBlendingFunc(i, f.mu[i], f.dist[i], f.rho[i], TURB_TRANS_MODEL::NONE);
    out[3 * i] = turb.GetF1blending(i);
    out[3 * i + 1] = turb.GetF2blending(i);
    out[3 * i + 2] = turb.GetCrossDiff(i);
  }
}

void CheckBlending(unsigned nDim, bool v1994) {
  const size_t nPoint = 500;
  PointFixture f(nDim, nPoint, 31 + nDim);
  su2double constants[11];
  MakeConstants(v1994, constants);
  const double prodLimConst = constants[10];

  std::vector<double> ref(3 * nPoint), cls, host(3 * nPoint), dev;
  for (size_t i = 0; i < nPoint; ++i) ReferenceBlending(nDim, prodLimConst, f, i, ref[3 * i], ref[3 * i + 1], ref[3 * i + 2]);
  RunVariableBlending(nDim, v1994, f, cls);
  for (size_t i = 0; i < nPoint; ++i) {
    const double* g = &f.gradient[2 * nDim * i];
    SSTBlendingFunctions(nDim, g, g + nDim, f.k[i], f.omega[i], f.mu[i], f.dist[i], f.rho[i], kSigmaOm2, kBetaStar,
                         prodLimConst, host[3 * i], host[3 * i + 1], host[3 * i + 2]);
  }
  REQUIRE(sst_device::ComputeSSTBlending(nDim, kSigmaOm2, kBetaStar, prodLimConst, f.Data(), nPoint, dev));

  const Diff dCls = CompareFields(ref, cls, 3), dHost = CompareFields(ref, host, 3), dDev = CompareFields(ref, dev, 3);
  std::cout << std::scientific << std::setprecision(2) << "SST blending " << nDim << "D "
            << (v1994 ? "V1994" : "V2003") << " constants: variable class vs the replaced expressions " << dCls.max
            << " (bitwise " << dCls.nBitwise << "/" << dCls.nTotal << "), shared function on the host " << dHost.max
            << " (bitwise " << dHost.nBitwise << "/" << dHost.nTotal << "), device " << dDev.max << " (bitwise "
            << dDev.nBitwise << "/" << dDev.nTotal << ")" << std::endl;
  CHECK(dCls.max <= kTolerance);
  CHECK(dHost.max <= kTolerance);
  CHECK(dDev.max <= kTolerance);
  /*--- The functions are bounded. ---*/
  for (size_t i = 0; i < nPoint; ++i) {
    CHECK(dev[3 * i] >= 0.0);
    CHECK(dev[3 * i] <= 1.0);
    CHECK(dev[3 * i + 1] >= 0.0);
    CHECK(dev[3 * i + 1] <= 1.0);
  }
}

/*--- CTurbSSTSolver::Postprocessing, as it was. ---*/
double ReferenceEddyViscosity(bool v1994, const PointFixture& f, size_t i) {
  const double* vort = &f.vorticity[3 * i];
  const double VorticityMag = std::max(std::sqrt(vort[0] * vort[0] + vort[1] * vort[1] + vort[2] * vort[2]), 1e-12);
  const double StrainMag = std::max(f.strain[i], 1e-12);
  const double eddy_visc_var = v1994 ? VorticityMag : StrainMag;
  return std::max(0.0, f.rho[i] * kA1 * f.k[i] / std::max(kA1 * f.omega[i], eddy_visc_var * f.F2[i]));
}

void CheckEddyViscosity(bool v1994) {
  const size_t nPoint = 500;
  PointFixture f(3, nPoint, 77);
  std::mt19937_64 gen(5);
  std::uniform_real_distribution<double> uni(0.0, 1.0);
  for (size_t i = 0; i < nPoint; ++i) f.F2[i] = (uni(gen) < 0.1) ? (uni(gen) < 0.5 ? 0.0 : 1.0) : uni(gen);

  std::vector<double> ref(nPoint), host(nPoint), dev;
  for (size_t i = 0; i < nPoint; ++i) {
    ref[i] = ReferenceEddyViscosity(v1994, f, i);
    host[i] = SSTEddyViscosity(v1994, f.rho[i], kA1, f.k[i], f.omega[i], &f.vorticity[3 * i], f.strain[i], f.F2[i]);
  }
  REQUIRE(sst_device::ComputeSSTEddyViscosity(v1994, kA1, f.Data(), nPoint, dev));

  const Diff dHost = CompareField(ref, host), dDev = CompareField(ref, dev);
  std::cout << std::scientific << std::setprecision(2) << "SST eddy viscosity " << (v1994 ? "V1994" : "V2003")
            << ": shared function on the host vs the replaced expression " << dHost.max << " (bitwise "
            << dHost.nBitwise << "/" << dHost.nTotal << "), device " << dDev.max << " (bitwise " << dDev.nBitwise << "/"
            << dDev.nTotal << ")" << std::endl;
  CHECK(dHost.max <= kTolerance);
  CHECK(dDev.max <= kTolerance);
  for (size_t i = 0; i < nPoint; ++i) {
    CHECK(dev[i] >= 0.0);
    if (f.k[i] == 0.0) CHECK(dev[i] == 0.0);
  }
}

/*--- CSourcePieceWise_TurbSST::ComputeResidual for the base model, as it was (zeta terms are 0 there). ---*/
void ReferenceSource(const su2double* c, bool v1994, bool sust, double kAmb, double omegaAmb, const PointFixture& f,
                     size_t i, double* res, double* jac) {
  const double beta_1 = c[4], beta_2 = c[5], beta_star = c[6], alfa_1 = c[8], alfa_2 = c[9], prod_lim_const = c[10];
  const double F1 = f.F1[i], rho = f.rho[i], k = f.k[i], w = f.omega[i], Volume = f.volume[i];
  const double alfa_blended = F1 * alfa_1 + (1.0 - F1) * alfa_2;
  const double beta_blended = F1 * beta_1 + (1.0 - F1) * beta_2;
  const double zetaFMt = 0.0;
  res[0] = res[1] = 0.0;
  jac[0] = jac[1] = jac[2] = jac[3] = 0.0;
  if (f.dist[i] > 1e-10) {
    const double P_Base = f.strain[i];
    const double prod_limit = prod_lim_const * beta_star * rho * w * k;
    const double P = f.muT[i] * std::pow(P_Base, 2);
    double pk = std::max(0.0, std::min(P, prod_limit));
    double pw;
    if (v1994) pw = alfa_blended * rho * std::pow(P_Base, 2);
    else pw = (alfa_blended * rho / f.muT[i]) * pk;
    if (sust) {
      const double sust_k = beta_star * rho * kAmb * omegaAmb;
      const double sust_w = beta_blended * rho * omegaAmb * omegaAmb;
      pk = std::max(pk, sust_k);
      pw = std::max(pw, sust_w);
    }
    const double dk = beta_star * rho * w * k * (1.0 + zetaFMt);
    const double dw = beta_blended * rho * w * w * (1.0 - 0.09 / beta_blended * zetaFMt);
    res[0] += pk * Volume;
    res[1] += pw * Volume;
    res[0] -= dk * Volume;
    res[1] -= dw * Volume;
    jac[0] = -beta_star * w * Volume * (1.0 + zetaFMt);
    jac[1] = -beta_star * k * Volume * (1.0 + zetaFMt);
    jac[2] = 0.0;
    jac[3] = -2.0 * beta_blended * w * Volume * (1.0 - 0.09 / beta_blended * zetaFMt);
  }
}

/*--- The CPU source of the solver. ---*/
void RunCPUSource(const std::string& sstOptions, bool v1994, double kAmb, double omegaAmb, const PointFixture& f,
                  std::vector<double>& res, std::vector<double>& jac) {
  auto config = MakeConfig("SOLVER= RANS\nKIND_TURB_MODEL= SST\nREYNOLDS_NUMBER= 5e6\nSST_OPTIONS= " + sstOptions + "\n");
  su2double constants[11];
  MakeConstants(v1994, constants);
  CSourcePieceWise_TurbSST<Indices> numerics(f.nDim, 2, constants, kAmb, omegaAmb, config.get());

  for (size_t i = 0; i < f.nPoint; ++i) {
    const su2double* V = &f.primVar[f.nPrimVar * i];
    numerics.SetPrimitive(V, V);
    const su2double var[2] = {f.k[i], f.omega[i]};
    numerics.SetScalarVar(var, var);
    CMatrixView<const su2double> gradVar(&f.gradient[2 * f.nDim * i], f.nDim);
    numerics.SetScalarVarGradient(gradVar, gradVar);
    numerics.SetVorticity(&f.vorticity[3 * i], &f.vorticity[3 * i]);
    numerics.SetStrainMag(f.strain[i], f.strain[i]);
    CMatrixView<const su2double> primGrad(&f.primGrad[i * f.nGradRows * f.nDim], f.nDim);
    numerics.SetPrimVarGradient(primGrad, primGrad);
    numerics.SetVolume(f.volume[i]);
    numerics.SetDistance(f.dist[i], f.dist[i]);
    numerics.SetF1blending(f.F1[i], f.F1[i]);
    numerics.SetF2blending(f.F2[i]);

    const auto r = numerics.ComputeResidual(config.get());
    for (int a = 0; a < 2; ++a) {
      res[2 * i + a] = r.residual[a];
      for (int b = 0; b < 2; ++b) jac[4 * i + 2 * a + b] = r.jacobian_i[a][b];
    }
  }
}

void CheckSource(unsigned nDim, const std::string& sstOptions, bool v1994, bool sust) {
  const size_t nPoint = 500;
  PointFixture f(nDim, nPoint, 777 + nDim);
  std::mt19937_64 gen(11);
  std::uniform_real_distribution<double> uni(0.0, 1.0);
  /*--- The blending function of the points, from the reference. ---*/
  su2double c[11];
  MakeConstants(v1994, c);
  for (size_t i = 0; i < nPoint; ++i) {
    double cd;
    ReferenceBlending(nDim, c[10], f, i, f.F1[i], f.F2[i], cd);
    f.F1[i] = (uni(gen) < 0.1) ? (uni(gen) < 0.5 ? 0.0 : 1.0) : f.F1[i];
  }
  const double kAmb = 1e-3, omegaAmb = 50.0;
  SSTSourceConstants sc{c[4], c[5], c[6], c[7], c[8], c[9], c[10], kAmb, omegaAmb};

  std::vector<double> ref(2 * nPoint), refJac(4 * nPoint), cpuRes(2 * nPoint), cpuJac(4 * nPoint), hostRes(2 * nPoint),
      hostJac(4 * nPoint), devRes, devJac;
  for (size_t i = 0; i < nPoint; ++i) ReferenceSource(c, v1994, sust, kAmb, omegaAmb, f, i, &ref[2 * i], &refJac[4 * i]);
  RunCPUSource(sstOptions, v1994, kAmb, omegaAmb, f, cpuRes, cpuJac);
  for (size_t i = 0; i < nPoint; ++i) {
    SSTSourceResidual(sc, v1994, sust, f.rho[i], f.muT[i], f.k[i], f.omega[i], f.F1[i], f.strain[i], f.dist[i],
                      f.volume[i], &hostRes[2 * i], &hostJac[4 * i]);
  }
  REQUIRE(sst_device::ComputeSSTSource(sc, v1994, sust, f.Data(), nPoint, devRes, devJac));

  /*--- The residual and the Jacobian, component by component. ---*/
  auto cmp = [&](const std::vector<double>& r, const std::vector<double>& j) {
    Diff d = CompareFields(ref, r, 2);
    d.Merge(CompareFields(refJac, j, 4));
    return d;
  };
  const Diff dCpu = cmp(cpuRes, cpuJac), dHost = cmp(hostRes, hostJac), dDev = cmp(devRes, devJac);

  std::cout << std::scientific << std::setprecision(2) << "SST source " << nDim << "D " << sstOptions
            << ": CPU source vs the replaced expressions, max diff relative to the largest of the field " << dCpu.max
            << " (bitwise " << dCpu.nBitwise << "/" << dCpu.nTotal << "), shared function on the host " << dHost.max
            << " (bitwise " << dHost.nBitwise << "/" << dHost.nTotal << "), device " << dDev.max << " (bitwise "
            << dDev.nBitwise << "/" << dDev.nTotal << ")" << std::endl;

  CHECK(dCpu.max <= kTolerance);
  CHECK(dHost.max <= kTolerance);
  CHECK(dDev.max <= kTolerance);

  /*--- The points at the wall have no source. ---*/
  size_t nWall = 0;
  for (size_t i = 0; i < nPoint; ++i) {
    if (f.dist[i] <= 1e-10) {
      ++nWall;
      for (int a = 0; a < 2; ++a) CHECK(devRes[2 * i + a] == 0.0);
      for (int a = 0; a < 4; ++a) CHECK(devJac[4 * i + a] == 0.0);
    }
  }
  CHECK(nWall > 0);
}

}  // namespace

TEST_CASE("SST edge flux: device vs host", "[CUDA]") {
  CheckEdgeFluxAll<2>();
  CheckEdgeFluxAll<3>();
}

TEST_CASE("SST blending functions: device vs host", "[CUDA]") {
  for (unsigned nDim : {2u, 3u}) {
    CheckBlending(nDim, false);
    CheckBlending(nDim, true);
  }
}

TEST_CASE("SST eddy viscosity: device vs host", "[CUDA]") {
  CheckEddyViscosity(false);
  CheckEddyViscosity(true);
}

TEST_CASE("SST source: device vs host", "[CUDA]") {
  for (unsigned nDim : {2u, 3u}) {
    CheckSource(nDim, "V2003m", false, false);
    CheckSource(nDim, "V2003m, SUSTAINING", false, true);
    CheckSource(nDim, "V1994m", true, false);
    CheckSource(nDim, "V1994m, SUSTAINING", true, true);
    /*--- The dimensionless limit only changes the limits of the solution, not the source. ---*/
    CheckSource(nDim, "V2003m, DIMENSIONLESS_LIMIT", false, false);
  }
}

namespace {

/*============================================================================================================
 * Edge flux, incompressible: the device against the scheme that the CPU solver runs (CScalarFlux_SST of
 * turb_sst_edge_flux.hpp, constructed from the config), with the real incompressible variable class. The options of
 * the discretization come from the config for both, as in the solver.
 *============================================================================================================*/

template <size_t nDim>
void CheckIncompressibleEdgeFlux(const std::string& name, const std::string& extra, bool boundary) {
  using Inc = CIncEulerVariable::CIndices<unsigned short>;
  const size_t nEdge = 160, nPoint = 70;
  EdgeFixture<nDim> f(nEdge, nPoint, 2468 + nDim, true, extra);
  f.config->SetGlobalParam(MAIN_SOLVER::INC_RANS, RUNTIME_TURB_SYS);

  const auto opt = boundary ? ScalarFluxOptions::BoundaryConvective(*f.config, f.config->GetBounded_Turb())
                            : ScalarFluxOptions::Interior(*f.config, f.config->GetBounded_Turb(),
                                                          f.config->GetUse_Accurate_Turb_Jacobians());
  const auto params = sgpu::CScalarFlux_SST<su2double, Inc, nDim, 2>::ParamsFromConfig(*f.config);

  const CScalarFlux_SST<su2double, Inc, nDim, 2> flux(*f.config);
  const EdgeSide<CTurbSSTVariable> side{*f.turb, f.flow.get(), CMatrixView<const su2double>(f.coord),
                                       CMatrixView<const su2double>(f.gridVel)};
  std::vector<double> host(20 * nEdge, 0.0);
  for (size_t iEdge = 0; iEdge < nEdge; ++iEdge) {
    const auto normal = gatherVariables<nDim>(iEdge, f.normal);
    const su2double massFlux = opt.boundedScalar ? f.massFlux(iEdge) : su2double(0.0);
    const auto res = flux.ComputeFlux(opt, f.node0[iEdge], side, f.node1[iEdge], side, normal, massFlux);
    WriteResult<nDim>(host, iEdge, res, opt.implicit);
  }

  std::vector<double> device;
  REQUIRE(sst_device::ComputeSSTEdgeFluxes(nDim, true, opt, params, f.Data(), nEdge, nPoint, device));

  Diff d = Compare(host, device, 20, 0, 4);
  if (opt.implicit) d.Merge(Compare(host, device, 20, 4, 16));

  std::cout << std::scientific << std::setprecision(2) << "inc. SST edge flux " << nDim << "D " << name
            << ": device vs CPU solver scheme max rel. diff " << d.max << " (bitwise " << d.nBitwise << "/" << d.nTotal
            << ")" << std::endl;
  CHECK(d.max <= kTolerance);
}

template <size_t nDim>
void CheckIncompressibleEdgeFluxAll() {
  const std::string muscl = "MUSCL_TURB= YES\n";
  CheckIncompressibleEdgeFlux<nDim>("1st order", "MUSCL_TURB= NO\n", false);
  CheckIncompressibleEdgeFlux<nDim>("MUSCL", muscl + "SLOPE_LIMITER_TURB= VENKATAKRISHNAN\n", false);
  CheckIncompressibleEdgeFlux<nDim>("MUSCL no limiter", muscl + "SLOPE_LIMITER_TURB= NONE\n", false);
  CheckIncompressibleEdgeFlux<nDim>("accurate Jacobians", muscl + "USE_ACCURATE_TURB_JACOBIANS= YES\n", false);
  CheckIncompressibleEdgeFlux<nDim>("bounded scalar", "CONV_NUM_METHOD_TURB= BOUNDED_SCALAR\n", false);
  CheckIncompressibleEdgeFlux<nDim>("boundary, convective", "MUSCL_TURB= NO\n", true);
}

}  // namespace

TEST_CASE("SST edge flux, incompressible: device vs CPU", "[CUDA]") {
  CheckIncompressibleEdgeFluxAll<2>();
  CheckIncompressibleEdgeFluxAll<3>();
}

#endif
