/*!
 * \file numerics_sa_gpu.cpp
 * \brief Tests of the Spalart-Allmaras numerics (scalar edge flux, source, eddy viscosity, vorticity and strain rate)
 *        on the device, against the host.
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
#include "../../SU2_CFD/include/numerics/flow/vorticity_strain.hpp"
#include "../../SU2_CFD/include/numerics/turbulent/saDeviceCheck.hpp"
#include "../../SU2_CFD/include/numerics/turbulent/turb_sa_eddy_viscosity.hpp"
#include "../../SU2_CFD/include/numerics/turbulent/turb_sources.hpp"
#include "../../SU2_CFD/include/numerics_simd/flow/edge_view_host.hpp"
#include "../../SU2_CFD/include/numerics/turbulent/turb_sa_edge_flux.hpp"
#include "../../SU2_CFD/include/variables/CIncNSVariable.hpp"
#include "../../SU2_CFD/include/variables/CNSVariable.hpp"
#include "../../SU2_CFD/include/variables/CTurbSAVariable.hpp"

/*============================================================================================================
 * Spalart-Allmaras numerics: the code of the host (what the solver runs) against the same code on flat views of
 * the data, and against one edge or point per thread on the device.
 *
 * Edge flux: CScalarFlux_SA::ComputeFlux runs with the real variable classes (CNSVariable, CTurbSAVariable: the path
 * of CScalarSolver::EdgeFluxResidual), with flat views of the same data on the host, and on the device. Source: the
 * CPU source (CSourceBase_TurbSA::ComputeResidual, made by SAFactory) against SASourceResidual on the host and on the
 * device. Eddy viscosity, vorticity and strain rate: the functions that the solvers call, against the expressions that
 * they replaced (copied here) and the device. The data is synthetic: random but physical states, arbitrary gradients
 * and limiters, and a few negative values of nu tilde, wherever the SA-neg branches are.
 *
 * The policy is that the results agree up to a relative difference of kTolerance, as for the other kernels. The host
 * is compiled with -O3 -march=native -ffast-math, and is free to rewrite expressions (reciprocals, products
 * contracted into FMAs), the device compiler is not (it contracts, and does not reassociate), and the math library
 * functions (pow, exp, tanh) differ. The differences are measured per edge (point), relative to the largest entry of
 * the flux (the Jacobians, the residual), since the individual entries may cancel.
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

/*--- One value per point, the difference relative to the largest value of the field. The source is a sum of
 *    production and destruction terms (and so are its derivatives) that cancel at some points, where the difference
 *    relative to the (small) result would measure the cancellation and not the code. ---*/
Diff CompareField(const std::vector<double>& a, const std::vector<double>& b) {
  Diff d;
  REQUIRE(a.size() == b.size());
  double scale = 0.0, diff = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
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

std::unique_ptr<CConfig> MakeConfig(const std::string& options) {
  auto origBuf = std::cout.rdbuf();
  std::cout.rdbuf(nullptr);
  std::stringstream ss(options);
  std::unique_ptr<CConfig> config(new CConfig(ss, SU2_COMPONENT::SU2_CFD, false));
  std::cout.rdbuf(origBuf);
  return config;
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
  std::unique_ptr<CTurbSAVariable> turb;
  std::vector<unsigned long> node0, node1;
  su2activematrix normal, coord, gridVel;
  su2activevector massFlux;

  EdgeFixture(size_t nEdge_, size_t nPoint_, unsigned seed, bool inc = false, const std::string& extra = "")
      : nEdge(nEdge_), nPoint(nPoint_) {
    config = MakeConfig(
        std::string(inc ? "SOLVER= INC_RANS\nVISCOSITY_MODEL= CONSTANT_VISCOSITY\n" : "SOLVER= RANS\n") +
        "KIND_TURB_MODEL= SA\n"
        "REYNOLDS_NUMBER= 5e6\n"
        "MUSCL_FLOW= YES\n"
        "SLOPE_LIMITER_FLOW= VENKATAKRISHNAN\n" + extra);
    const su2double velocity[3] = {1.0, 0.0, 0.0};
    if (inc) {
      flow.reset(new CIncNSVariable(0.0, velocity, 300.0, nPoint, nDim, nDim + 2, config.get()));
    } else {
      flow.reset(new CNSVariable(1.0, velocity, 1e5, nPoint, nDim, nDim + 2, config.get()));
    }
    turb.reset(new CTurbSAVariable(1e-5, 0.0, nPoint, nDim, 1, config.get()));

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

      /*--- SA: nu tilde of a few times the laminar viscosity, some are negative. ---*/
      const double nu = mu / rho;
      turb->GetSolution()(iPoint, 0) = nu * (uni(gen) < 0.25 ? -1.0 - 3.0 * uni(gen) : 10.0 * uni(gen));
      for (size_t iDim = 0; iDim < nDim; ++iDim) {
        turb->GetGradient()(iPoint, 0, iDim) = 1e-3 * sgn(gen);
        turb->GetGradient_Reconstruction()(iPoint, 0, iDim) = 1e-3 * sgn(gen);
      }
      turb->GetLimiter()(iPoint, 0) = uni(gen);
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
    d.flow.primitives = ef::makeMatrixView(flow->GetPrimitive());
    d.flow.gradRecon = ef::makeMatrix3View(flow->GetGradient_Reconstruction());
    d.flow.limiter = ef::makeMatrixView(flow->GetLimiter_Primitive());
    d.flow.nPrimVarGrad = static_cast<unsigned short>(flow->GetnPrimVarGrad());
    return d;
  }
};

template <size_t nDim>
void WriteResult(std::vector<double>& out, size_t iEdge, const EdgeResidual<su2double, 1>& res, bool implicit) {
  double* o = &out[6 * iEdge];
  o[0] = res.flux_i(0);
  o[1] = res.flux_j(0);
  if (implicit) {
    o[2] = res.jac_ii(0, 0);
    o[3] = res.jac_ij(0, 0);
    o[4] = res.jac_ji(0, 0);
    o[5] = res.jac_jj(0, 0);
  }
}

/*--- The path of the solver: the variable classes of the host. ---*/
template <size_t nDim>
std::vector<double> RunHost(const EdgeFixture<nDim>& f, const ScalarFluxOptions& opt, const sf::ScalarFluxParams& params,
                            const sgpu::SAEdgeParams& sa) {
  using Scheme = sgpu::CScalarFlux_SA<su2double, Indices, nDim, 1>;
  const Scheme flux(params, Indices(nDim, 0), sa);

  const sgpu::EdgeSide<CTurbSAVariable> side{*f.turb, f.flow.get(), CMatrixView<const su2double>(f.coord),
                                       CMatrixView<const su2double>(f.gridVel)};

  std::vector<double> out(6 * f.nEdge, 0.0);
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
                             const sf::ScalarFluxParams& params, const sgpu::SAEdgeParams& sa) {
  using Scheme = sgpu::CScalarFlux_SA<double, Indices, nDim, 1>;
  const Scheme flux(params, Indices(nDim, 0), sa);

  const auto data = f.Data();
  const sgpu::EdgeSide<sf::ScalarNodesView> side{data.scalar, &data.flow, data.coord, data.gridVel};

  std::vector<double> out(6 * f.nEdge, 0.0);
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
void CheckEdgeFlux(const std::string& name, const ScalarFluxOptions& opt, const sf::ScalarFluxParams& params,
                   const sgpu::SAEdgeParams& sa) {
  const size_t nEdge = 160, nPoint = 70;
  EdgeFixture<nDim> f(nEdge, nPoint, 4321 + nDim);

  const auto host = RunHost<nDim>(f, opt, params, sa);
  const auto views = RunViews<nDim>(f, opt, params, sa);

  std::vector<double> device;
  REQUIRE(sa_device::ComputeSAEdgeFluxes(nDim, false, opt, params, sa, f.Data(), nEdge, nPoint, device));

  /*--- Flux (both rows) and Jacobians (the four blocks) are compared separately. ---*/
  auto compare = [&](const std::vector<double>& x) {
    Diff d = Compare(host, x, 6, 0, 2);
    if (opt.implicit) d.Merge(Compare(host, x, 6, 2, 4));
    return d;
  };
  const Diff dViews = compare(views);
  const Diff dDevice = compare(device);

  std::cout << std::scientific << std::setprecision(2) << "SA edge flux " << nDim << "D " << name
            << ": views vs host max rel. diff " << dViews.max << " (bitwise " << dViews.nBitwise << "/" << dViews.nTotal
            << "), device vs host " << dDevice.max << " (bitwise " << dDevice.nBitwise << "/" << dDevice.nTotal << ")"
            << std::endl;

  CHECK(dViews.max <= kTolerance);
  CHECK(dDevice.max <= kTolerance);
}

ScalarFluxOptions Interior(bool muscl) {
  ScalarFluxOptions opt;
  opt.implicit = true;
  opt.convective = true;
  opt.viscous = true;
  opt.correctGradient = true;
  opt.muscl = muscl;
  return opt;
}

template <size_t nDim>
void CheckEdgeFluxAll() {
  sf::ScalarFluxParams p;
  p.kappa = 0.25;
  p.umusclRamp = 0.9;
  p.kappaFlow = 0.5;
  sgpu::SAEdgeParams sa;

  /*--- SA-neg (frozen Jacobians) and standard SA with the exact Jacobians of the diffusion coefficient. ---*/
  for (auto negative : {true, false}) {
    sa.negativeSA = negative;
    sa.accurateJacobians = !negative;
    const std::string model = negative ? " SA-neg" : " SA accurate Jacobians";

    /*--- First order, and MUSCL with the point limiter, the edge limiter and no limiter. ---*/
    p.limiterType = LIMITER::NONE;
    p.musclFlow = false;
    CheckEdgeFlux<nDim>("1st order" + model, Interior(false), p, sa);

    for (auto limiter : {LIMITER::VENKATAKRISHNAN, LIMITER::VAN_ALBADA_EDGE, LIMITER::NONE}) {
      p.limiterType = limiter;
      p.limiterTypeFlow = LIMITER::VENKATAKRISHNAN;
      p.musclFlow = true;
      CheckEdgeFlux<nDim>("MUSCL, MUSCL velocity" + model, Interior(true), p, sa);
      p.musclFlow = false;
      CheckEdgeFlux<nDim>("MUSCL" + model, Interior(true), p, sa);
    }
  }

  /*--- The flow limiter of the velocity: none, and the edge limiter. ---*/
  sa.negativeSA = true;
  sa.accurateJacobians = false;
  p.limiterType = LIMITER::VENKATAKRISHNAN;
  p.musclFlow = true;
  for (auto limiter : {LIMITER::NONE, LIMITER::VAN_ALBADA_EDGE}) {
    p.limiterTypeFlow = limiter;
    CheckEdgeFlux<nDim>("MUSCL velocity limiter " + std::to_string(static_cast<int>(limiter)), Interior(true), p, sa);
  }

  /*--- Grid motion and the bounded scalar (divides the mass flux by the density). ---*/
  p.limiterTypeFlow = LIMITER::VENKATAKRISHNAN;
  auto opt = Interior(true);
  opt.dynamicGrid = true;
  CheckEdgeFlux<nDim>("dynamic grid", opt, p, sa);
  opt = Interior(true);
  opt.boundedScalar = true;
  CheckEdgeFlux<nDim>("bounded scalar", opt, p, sa);

  /*--- Explicit, and the boundary flags: convection only, one row. ---*/
  opt = Interior(true);
  opt.implicit = false;
  CheckEdgeFlux<nDim>("explicit", opt, p, sa);
  opt = Interior(false);
  opt.viscous = false;
  opt.correctGradient = false;
  opt.oneSided = true;
  CheckEdgeFlux<nDim>("boundary, convective", opt, p, sa);
  opt = Interior(false);
  opt.convective = false;
  opt.oneSided = true;
  CheckEdgeFlux<nDim>("boundary, diffusive", opt, p, sa);
}

/*============================================================================================================
 * Source.
 *============================================================================================================*/

struct SourceFixture {
  unsigned nDim;
  size_t nPoint;
  std::vector<double> nue, density, mu, dist, roughness, strainMag, volume, vorticity, velGrad, gradNue, primVar,
      primGrad;
  size_t nPrimVar, nGradRows;

  SourceFixture(unsigned nDim_, size_t nPoint_, unsigned seed) : nDim(nDim_), nPoint(nPoint_) {
    nPrimVar = nDim + 9;
    nGradRows = nDim + 4;
    std::mt19937_64 gen(seed);
    std::uniform_real_distribution<double> uni(0.0, 1.0), sgn(-1.0, 1.0);

    nue.resize(nPoint);
    density.resize(nPoint);
    mu.resize(nPoint);
    dist.resize(nPoint);
    roughness.resize(nPoint);
    strainMag.resize(nPoint);
    volume.resize(nPoint);
    vorticity.resize(3 * nPoint);
    velGrad.resize(nDim * nDim * nPoint);
    gradNue.resize(nDim * nPoint);
    primVar.assign(nPrimVar * nPoint, 0.0);
    primGrad.assign(nGradRows * nDim * nPoint, 0.0);

    for (size_t i = 0; i < nPoint; ++i) {
      density[i] = 0.5 + uni(gen);
      mu[i] = 1.8e-5 * (0.8 + 0.4 * uni(gen));
      const double nu = mu[i] / density[i];
      /*--- Some points have a negative nu tilde (SA-neg), some are at the wall (no source), some are rough. ---*/
      nue[i] = nu * (uni(gen) < 0.25 ? -1.0 - 3.0 * uni(gen) : 20.0 * uni(gen));
      dist[i] = (uni(gen) < 0.05) ? 1e-12 : 1e-4 + 1e-2 * uni(gen);
      roughness[i] = (uni(gen) < 0.3) ? 1e-3 * uni(gen) : 0.0;
      strainMag[i] = 1e3 * uni(gen);
      volume[i] = 1e-6 * (0.5 + uni(gen));
      for (size_t k = 0; k < 3; ++k) vorticity[3 * i + k] = (nDim == 2 && k < 2) ? 0.0 : 1e3 * sgn(gen);
      for (size_t k = 0; k < nDim; ++k) gradNue[nDim * i + k] = 1e-2 * sgn(gen);

      /*--- Primitives: only density and viscosity are read by the source. ---*/
      primVar[nPrimVar * i + nDim + 2] = density[i];
      primVar[nPrimVar * i + nDim + 5] = mu[i];
      /*--- Gradient of the primitives, whose rows 1..nDim are the gradient of the velocity. ---*/
      for (size_t r = 0; r < nGradRows; ++r)
        for (size_t d = 0; d < nDim; ++d) primGrad[(i * nGradRows + r) * nDim + d] = 1e3 * sgn(gen);
      for (size_t r = 0; r < nDim; ++r)
        for (size_t d = 0; d < nDim; ++d) velGrad[(i * nDim + r) * nDim + d] = primGrad[(i * nGradRows + 1 + r) * nDim + d];
    }
  }

  sa_device::SourceData Data() const {
    sa_device::SourceData d;
    d.nue = nue.data();
    d.density = density.data();
    d.laminarViscosity = mu.data();
    d.dist = dist.data();
    d.roughness = roughness.data();
    d.strainMag = strainMag.data();
    d.volume = volume.data();
    d.vorticity = vorticity.data();
    d.velGrad = velGrad.data();
    d.gradNue = gradNue.data();
    return d;
  }
};

/*--- The same function that the device runs, one point at a time on the host. ---*/
template <class Omega, class Ft2, class ModVort, class RFunc, class Terms>
void RunHostSourceImpl(bool rotation, const SourceFixture& f, std::vector<double>& res, std::vector<double>& jac) {
  for (size_t i = 0; i < f.nPoint; ++i) {
    const sa_device::RowView velGrad{f.velGrad.data() + i * f.nDim * f.nDim, f.nDim};
    const double nu = f.mu[i] / f.density[i];
    SASourceResidual<Omega, Ft2, ModVort, RFunc, Terms>(rotation, f.nue[i], nu, f.dist[i], f.roughness[i],
                                                        f.strainMag[i], &f.vorticity[3 * i], f.nDim, velGrad,
                                                        &f.gradNue[f.nDim * i], f.volume[i], res[i], jac[i]);
  }
}

template <class Ft2>
void RunHostSourceVariant(sa_device::SAVariant variant, bool rotation, const SourceFixture& f,
                          std::vector<double>& res, std::vector<double>& jac) {
  switch (variant) {
    case sa_device::SAVariant::BASELINE:
      RunHostSourceImpl<detail::Omega::Bsl, Ft2, detail::ModVort::Bsl, detail::r::Bsl, detail::SourceTerms::Bsl>(
          rotation, f, res, jac);
      break;
    case sa_device::SAVariant::NEGATIVE:
      RunHostSourceImpl<detail::Omega::Bsl, Ft2, detail::ModVort::Neg, detail::r::Bsl, detail::SourceTerms::Neg>(
          rotation, f, res, jac);
      break;
    case sa_device::SAVariant::EDWARDS:
      RunHostSourceImpl<detail::Omega::Edw, Ft2, detail::ModVort::Edw, detail::r::Edw, detail::SourceTerms::Bsl>(
          rotation, f, res, jac);
      break;
  }
}

/*--- The CPU source of the solver, made from the options by the factory. ---*/
void RunCPUSource(const std::string& saOptions, const SourceFixture& f, std::vector<double>& res,
                  std::vector<double>& jac) {
  auto config = MakeConfig("SOLVER= RANS\nKIND_TURB_MODEL= SA\nREYNOLDS_NUMBER= 5e6\nSA_OPTIONS= " + saOptions + "\n");
  std::unique_ptr<CNumerics> numerics(SAFactory<Indices>(f.nDim, config.get()));
  REQUIRE(numerics != nullptr);

  for (size_t i = 0; i < f.nPoint; ++i) {
    const su2double* V = &f.primVar[f.nPrimVar * i];
    numerics->SetPrimitive(V, V);
    numerics->SetScalarVar(&f.nue[i], &f.nue[i]);
    CMatrixView<const su2double> gradNue(&f.gradNue[f.nDim * i], f.nDim);
    numerics->SetScalarVarGradient(gradNue, gradNue);
    numerics->SetVorticity(&f.vorticity[3 * i], &f.vorticity[3 * i]);
    numerics->SetStrainMag(f.strainMag[i], f.strainMag[i]);
    CMatrixView<const su2double> primGrad(&f.primGrad[i * f.nGradRows * f.nDim], f.nDim);
    numerics->SetPrimVarGradient(primGrad, primGrad);
    numerics->SetVolume(f.volume[i]);
    numerics->SetDistance(f.dist[i], f.dist[i]);
    numerics->SetRoughness(f.roughness[i], f.roughness[i]);

    const auto r = numerics->ComputeResidual(config.get());
    res[i] = r.residual[0];
    jac[i] = r.jacobian_i[0][0];
  }
}

void CheckSource(unsigned nDim, const std::string& saOptions, sa_device::SAVariant variant, bool ft2, bool rotation) {
  const size_t nPoint = 400;
  SourceFixture f(nDim, nPoint, 777 + nDim);

  std::vector<double> cpuRes(nPoint), cpuJac(nPoint), hostRes(nPoint), hostJac(nPoint);
  RunCPUSource(saOptions, f, cpuRes, cpuJac);
  if (ft2) RunHostSourceVariant<detail::ft2::Nonzero>(variant, rotation, f, hostRes, hostJac);
  else RunHostSourceVariant<detail::ft2::Zero>(variant, rotation, f, hostRes, hostJac);

  std::vector<double> devRes, devJac;
  REQUIRE(sa_device::ComputeSASource(nDim, variant, ft2, rotation, f.Data(), nPoint, devRes, devJac));

  /*--- One value per row: the residual and the Jacobian have their own relative differences. ---*/
  const Diff dHostRes = CompareField(cpuRes, hostRes), dHostJac = CompareField(cpuJac, hostJac);
  const Diff dDevRes = CompareField(cpuRes, devRes), dDevJac = CompareField(cpuJac, devJac);

  std::cout << std::scientific << std::setprecision(2) << "SA source " << nDim << "D " << saOptions
            << ": host function vs CPU source max diff relative to the largest, residual " << dHostRes.max << " jac " << dHostJac.max
            << " (bitwise " << dHostRes.nBitwise << "/" << dHostRes.nTotal << "), device vs CPU residual "
            << dDevRes.max << " jac " << dDevJac.max << " (bitwise " << dDevRes.nBitwise << "/" << dDevRes.nTotal
            << ")" << std::endl;

  CHECK(dHostRes.max <= kTolerance);
  CHECK(dHostJac.max <= kTolerance);
  CHECK(dDevRes.max <= kTolerance);
  CHECK(dDevJac.max <= kTolerance);

  /*--- The points at the wall have no source. ---*/
  for (size_t i = 0; i < nPoint; ++i) {
    if (f.dist[i] < 1e-10) {
      CHECK(devRes[i] == 0.0);
      CHECK(devJac[i] == 0.0);
    }
  }
}

/*============================================================================================================
 * Eddy viscosity, vorticity and strain rate, with the expressions that the functions replaced.
 *============================================================================================================*/

/*--- CTurbSASolver::Postprocessing, as it was. ---*/
double ReferenceEddyViscosity(bool neg, double rho, double mu, double nuHat, double roughness, double wallDistance) {
  const double cv1_3 = 7.1 * 7.1 * 7.1, cR1 = 0.5, rough_const = 0.03;
  const double nu = mu / rho;
  const double dist = wallDistance + rough_const * roughness;
  double Ji = nuHat / nu;
  if (roughness > 1.0e-10) Ji += cR1 * roughness / (dist + EPS);
  const double Ji_3 = Ji * Ji * Ji;
  const double fv1 = Ji_3 / (Ji_3 + cv1_3);
  double muT = rho * fv1 * nuHat;
  if (neg && nuHat < 0) muT = 0.0;
  return muT;
}

void CheckEddyViscosity() {
  const size_t nPoint = 500;
  std::mt19937_64 gen(99);
  std::uniform_real_distribution<double> uni(0.0, 1.0);
  std::vector<double> rho(nPoint), mu(nPoint), nuHat(nPoint), rough(nPoint), dist(nPoint);
  for (size_t i = 0; i < nPoint; ++i) {
    rho[i] = 0.5 + uni(gen);
    mu[i] = 1.8e-5 * (0.8 + 0.4 * uni(gen));
    nuHat[i] = mu[i] / rho[i] * (uni(gen) < 0.25 ? -3.0 * uni(gen) : 20.0 * uni(gen));
    rough[i] = (uni(gen) < 0.3) ? 1e-3 * uni(gen) : 0.0;
    dist[i] = 1e-4 + 1e-2 * uni(gen);
  }

  for (auto neg : {false, true}) {
    std::vector<double> ref(nPoint), host(nPoint), device;
    for (size_t i = 0; i < nPoint; ++i) {
      ref[i] = ReferenceEddyViscosity(neg, rho[i], mu[i], nuHat[i], rough[i], dist[i]);
      host[i] = SAEddyViscosity(neg, rho[i], mu[i], nuHat[i], rough[i], dist[i]);
    }
    REQUIRE(sa_device::ComputeSAEddyViscosity(neg, nPoint, rho.data(), mu.data(), nuHat.data(), rough.data(),
                                              dist.data(), device));
    const Diff dHost = Compare(ref, host, 1, 0, 1), dDevice = Compare(ref, device, 1, 0, 1);
    std::cout << std::scientific << std::setprecision(2) << "SA eddy viscosity" << (neg ? " SA-neg" : "")
              << ": host function vs the previous expressions max rel. diff " << dHost.max << " (bitwise "
              << dHost.nBitwise << "/" << dHost.nTotal << "), device " << dDevice.max << " (bitwise " << dDevice.nBitwise
              << "/" << dDevice.nTotal << ")" << std::endl;
    CHECK(dHost.max <= kTolerance);
    CHECK(dDevice.max <= kTolerance);
    if (neg) {
      for (size_t i = 0; i < nPoint; ++i)
        if (nuHat[i] < 0) CHECK(device[i] == 0.0);
    }
  }
}

/*--- CFVMFlowSolverBase::ComputeVorticityAndStrainMag, as it was. ---*/
void ReferenceVorticityStrain(unsigned nDim, bool axisymmetric, const double* G, double vy, double y, double* vort,
                              double& strain) {
  auto VelocityGradient = [&](size_t i, size_t j) { return G[i * nDim + j]; };
  vort[0] = 0.0;
  vort[1] = 0.0;
  vort[2] = VelocityGradient(1, 0) - VelocityGradient(0, 1);
  if (nDim == 3) {
    vort[0] = VelocityGradient(2, 1) - VelocityGradient(1, 2);
    vort[1] = -(VelocityGradient(2, 0) - VelocityGradient(0, 2));
  }
  strain = 0.0;
  for (unsigned long iDim = 0; iDim < nDim; iDim++) strain += pow(VelocityGradient(iDim, iDim), 2);
  if (axisymmetric && y > EPS) strain += pow(vy / y, 2);
  strain += 2.0 * pow(0.5 * (VelocityGradient(0, 1) + VelocityGradient(1, 0)), 2);
  if (nDim == 3) {
    strain += 2.0 * pow(0.5 * (VelocityGradient(0, 2) + VelocityGradient(2, 0)), 2);
    strain += 2.0 * pow(0.5 * (VelocityGradient(1, 2) + VelocityGradient(2, 1)), 2);
  }
  strain = sqrt(2.0 * strain);
}

void CheckVorticityStrain(unsigned nDim) {
  const size_t nPoint = 500;
  std::mt19937_64 gen(5 + nDim);
  std::uniform_real_distribution<double> uni(0.0, 1.0), sgn(-1.0, 1.0);
  std::vector<double> grad(nDim * nDim * nPoint), vy(nPoint), y(nPoint);
  for (auto& g : grad) g = 1e3 * sgn(gen);
  for (size_t i = 0; i < nPoint; ++i) {
    vy[i] = 200 * sgn(gen);
    y[i] = (uni(gen) < 0.1) ? 0.0 : uni(gen);
  }

  for (auto axisymmetric : {false, true}) {
    std::vector<double> refVort(3 * nPoint), hostVort(3 * nPoint), refStrain(nPoint), hostStrain(nPoint);
    for (size_t i = 0; i < nPoint; ++i) {
      ReferenceVorticityStrain(nDim, axisymmetric, &grad[i * nDim * nDim], vy[i], y[i], &refVort[3 * i], refStrain[i]);
      const sa_device::RowView G{&grad[i * nDim * nDim], nDim};
      ComputeVorticityAtPoint(nDim, G, &hostVort[3 * i]);
      ComputeStrainMagAtPoint(nDim, axisymmetric, G, vy[i], y[i], hostStrain[i]);
    }
    std::vector<double> devVort, devStrain;
    REQUIRE(sa_device::ComputeVorticityStrain(nDim, axisymmetric, nPoint, grad.data(), vy.data(), y.data(), devVort,
                                              devStrain));

    const Diff dHostV = Compare(refVort, hostVort, 3, 0, 3), dHostS = Compare(refStrain, hostStrain, 1, 0, 1);
    const Diff dDevV = Compare(refVort, devVort, 3, 0, 3), dDevS = Compare(refStrain, devStrain, 1, 0, 1);
    std::cout << std::scientific << std::setprecision(2) << "Vorticity and strain " << nDim << "D"
              << (axisymmetric ? " axisymmetric" : "") << ": host function vs the previous expressions max rel. diff "
              << dHostV.max << " " << dHostS.max << " (bitwise " << dHostV.nBitwise << "/" << dHostV.nTotal << ", "
              << dHostS.nBitwise << "/" << dHostS.nTotal << "), device " << dDevV.max << " " << dDevS.max
              << std::endl;
    CHECK(dHostV.max <= kTolerance);
    CHECK(dHostS.max <= kTolerance);
    CHECK(dDevV.max <= kTolerance);
    CHECK(dDevS.max <= kTolerance);
  }
}

}  // namespace

TEST_CASE("SA edge flux: device vs host", "[CUDA]") {
  CheckEdgeFluxAll<2>();
  CheckEdgeFluxAll<3>();
}

TEST_CASE("SA source: device vs host", "[CUDA]") {
  using V = sa_device::SAVariant;
  for (unsigned nDim : {2u, 3u}) {
    /*--- Baseline and negative SA, with and without ft2 and the rotation correction, and Edwards SA. ---*/
    CheckSource(nDim, "NONE", V::BASELINE, false, false);
    CheckSource(nDim, "WITHFT2", V::BASELINE, true, false);
    CheckSource(nDim, "WITHFT2, ROTATION", V::BASELINE, true, true);
    CheckSource(nDim, "NEGATIVE, WITHFT2", V::NEGATIVE, true, false);
    CheckSource(nDim, "NEGATIVE, EXPERIMENTAL", V::NEGATIVE, false, false);
    CheckSource(nDim, "NEGATIVE, EXPERIMENTAL, ROTATION", V::NEGATIVE, false, true);
    CheckSource(nDim, "NEGATIVE, EXPERIMENTAL, WITHFT2, ROTATION", V::NEGATIVE, true, true);
    CheckSource(nDim, "EDWARDS", V::EDWARDS, false, false);
    CheckSource(nDim, "EDWARDS, EXPERIMENTAL, WITHFT2, ROTATION", V::EDWARDS, true, true);
  }
}

TEST_CASE("SA eddy viscosity, vorticity and strain rate: device vs host", "[CUDA]") {
  CheckEddyViscosity();
  CheckVorticityStrain(2);
  CheckVorticityStrain(3);
}

namespace {

/*============================================================================================================
 * Edge flux, incompressible: the device against the scheme that the CPU solver runs (CScalarFlux_SA of
 * turb_sa_edge_flux.hpp, constructed from the config), with the real incompressible variable class. The options of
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
  const auto params = sgpu::CScalarFlux_SA<su2double, Inc, nDim, 1>::ParamsFromConfig(*f.config);

  const CScalarFlux_SA<su2double, Inc, nDim, 1> flux(*f.config);
  const EdgeSide<CTurbSAVariable> side{*f.turb, f.flow.get(), CMatrixView<const su2double>(f.coord),
                                       CMatrixView<const su2double>(f.gridVel)};
  std::vector<double> host(6 * nEdge, 0.0);
  for (size_t iEdge = 0; iEdge < nEdge; ++iEdge) {
    const auto normal = gatherVariables<nDim>(iEdge, f.normal);
    const su2double massFlux = opt.boundedScalar ? f.massFlux(iEdge) : su2double(0.0);
    const auto res = flux.ComputeFlux(opt, f.node0[iEdge], side, f.node1[iEdge], side, normal, massFlux);
    WriteResult<nDim>(host, iEdge, res, opt.implicit);
  }

  std::vector<double> device;
  REQUIRE(sa_device::ComputeSAEdgeFluxes(nDim, true, opt, params, sgpu::SAEdgeParams::FromConfig(*f.config), f.Data(), nEdge, nPoint, device));

  Diff d = Compare(host, device, 6, 0, 2);
  if (opt.implicit) d.Merge(Compare(host, device, 6, 2, 4));

  std::cout << std::scientific << std::setprecision(2) << "inc. SA edge flux " << nDim << "D " << name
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
  CheckIncompressibleEdgeFlux<nDim>("SA-neg", muscl + "SA_OPTIONS= (NEGATIVE, WITHFT2)\n", false);
  CheckIncompressibleEdgeFlux<nDim>("accurate Jacobians", muscl + "USE_ACCURATE_TURB_JACOBIANS= YES\n", false);
  CheckIncompressibleEdgeFlux<nDim>("bounded scalar", "CONV_NUM_METHOD_TURB= BOUNDED_SCALAR\n", false);
  CheckIncompressibleEdgeFlux<nDim>("boundary, convective", "MUSCL_TURB= NO\n", true);
}

}  // namespace

TEST_CASE("SA edge flux, incompressible: device vs CPU", "[CUDA]") {
  CheckIncompressibleEdgeFluxAll<2>();
  CheckIncompressibleEdgeFluxAll<3>();
}

#endif
