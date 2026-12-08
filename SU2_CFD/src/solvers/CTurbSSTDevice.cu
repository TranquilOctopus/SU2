/*!
 * \file CTurbSSTDevice.cu
 * \brief Device kernels of the Menter SST turbulence model on the finest grid, see CTurbSSTDevice.hpp.
 * \note The kernels call the same functions as the CPU solver: CScalarFlux_SST::ComputeFlux (numerics/turbulent),
 *       SSTBlendingFunctions, SSTEddyViscosity and SSTSourceResidual (turb_sst_functions.hpp), ComputeVorticityAtPoint
 *       and ComputeStrainMagAtPoint. The device compiler contracts products into fused multiply-adds (-fmad=true) and
 *       the host compiler (-O3 -march=native -ffast-math) reassociates, and the math library of the device has its own
 *       tanh, pow and exp, so the results agree to round-off, not bit by bit (see the unit test
 *       UnitTests/SU2_CFD/turb_sst_gpu.cpp). The model independent kernels are those of CScalarTurbDevice<2>.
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

#include "../../../Common/include/basic_types/codi_host_only.hpp"

#include "../../include/solvers/CTurbSSTDevice.hpp"

#ifdef SU2_ENABLE_GEOMETRY_DEVICE

#include <stdexcept>
#include <type_traits>

#include "../../include/gradients/greenGaussPoint.hpp"
#include "../../include/numerics/flow/vorticity_strain.hpp"
#include "../../include/variables/CEulerVariable.hpp"
#include "../../include/variables/CIncEulerVariable.hpp"
#include "CScalarTurbDeviceImpl.cuh"

static_assert(std::is_same<su2double, double>::value, "The kernels of the device need su2double to be double.");

namespace sst_gpu {
namespace {

using turb_gpu::detail::BLOCK_SIZE;
using turb_gpu::detail::DevBuf;
using turb_gpu::detail::NumBlocks;
using turb_gpu::detail::PrimIdx;

constexpr unsigned NVAR = 2;

/*============================================================================================================
 * Blending functions.
 *============================================================================================================*/

struct BlendingArgs {
  unsigned short nDim;
  size_t nPoint;
  PrimIdx idx;
  const double* solution;
  const double* gradient;   /*!< \brief (point, variable, dimension): k then omega, 2 x nDim per point. */
  const double* prim;
  size_t primLd;
  const double* dist;
  double sigma_om2, beta_star, prod_lim_const;
  double* F1;
  double* F2;
  double* CDkw;
};

/*--- One thread per point: CTurbSSTVariable::SetBlendingFunc (the transition model is not on the device). ---*/
__global__ void BlendingKernel(BlendingArgs a) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= a.nPoint) return;

  const double* grad = a.gradient + NVAR * a.nDim * i;
  const double rho = a.prim[i * a.primLd + a.idx.density];
  const double mu = a.prim[i * a.primLd + a.idx.laminarViscosity];
  SSTBlendingFunctions(a.nDim, grad, grad + a.nDim, a.solution[NVAR * i], a.solution[NVAR * i + 1], mu, a.dist[i], rho,
                       a.sigma_om2, a.beta_star, a.prod_lim_const, a.F1[i], a.F2[i], a.CDkw[i]);
}

/*============================================================================================================
 * Eddy viscosity.
 *============================================================================================================*/

__global__ void EddyViscosityKernel(bool v1994, double a1, size_t nPoint, PrimIdx idx, const double* prim,
                                    size_t primLd, const double* solution, const double* vorticity,
                                    const double* strain, const double* F2, double* muT) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= nPoint) return;
  const double rho = prim[i * primLd + idx.density];
  muT[i] = SSTEddyViscosity(v1994, rho, a1, solution[NVAR * i], solution[NVAR * i + 1], vorticity + 3 * i, strain[i],
                            F2[i]);
}

/*============================================================================================================
 * Edge flux.
 *============================================================================================================*/

struct EdgeArgs {
  ScalarFluxOptions opt;
  sf::ScalarFluxParams params;
  ef::MatrixView<su2double> normal, coord, gridVel;
  sf::ScalarNodesView scalar;
  sf::FlowNodesView flow;
  const double* massFlux;
  const unsigned long* node0;
  const unsigned long* node1;
  const uint32_t* edgeToLower;
  double* residual;
  double* diagonal;
  double* lower;
  double* upper;
};

/*
 * One thread per edge of a colour: the flux and the four 2 x 2 Jacobians (the function shared with the CPU), then the
 * update of the residual and the matrix, the same as CSysVector::AddBlock and CSysMatrix::SetBlocks (four independent
 * blocks) do for the colouring update. Two edges of a colour never share a point, so there are no races.
 */
template <size_t nDim, class Indices>
__global__ void EdgeKernel(EdgeArgs a, const uint32_t* __restrict__ colorEdges, size_t nColorEdges) {
  const size_t k = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (k >= nColorEdges) return;
  const size_t iEdge = colorEdges[k];

  using Scheme = CScalarFlux_SST<double, Indices, nDim, NVAR>;
  const Indices idx(nDim, 0);
  const Scheme flux(a.params, idx);

  /*--- Both ends of the edge read the same data, as in the interior edge loop of the solver. ---*/
  const EdgeSide<sf::ScalarNodesView> side{a.scalar, &a.flow, a.coord, a.gridVel};

  const unsigned long iPoint = a.node0[iEdge], jPoint = a.node1[iEdge];
  const auto normal = gatherVariables<nDim>(static_cast<unsigned long>(iEdge), a.normal);
  const double massFlux = a.opt.boundedScalar ? a.massFlux[iEdge] : 0.0;

  const auto res = flux.template ComputeFlux<gg::NoPreacc>(a.opt, iPoint, side, jPoint, side, normal, massFlux);

  for (unsigned v = 0; v < NVAR; ++v) {
    a.residual[iPoint * NVAR + v] += res.flux_i(v);
    a.residual[jPoint * NVAR + v] += res.flux_j(v);
  }

  if (a.opt.implicit) {
    double* dii = a.diagonal + iPoint * NVAR * NVAR;
    double* djj = a.diagonal + jPoint * NVAR * NVAR;
    double* bij = a.upper + iEdge * NVAR * NVAR;
    double* bji = a.lower + static_cast<size_t>(a.edgeToLower[iEdge]) * NVAR * NVAR;
    for (unsigned r = 0; r < NVAR; ++r) {
      for (unsigned c = 0; c < NVAR; ++c) {
        dii[r * NVAR + c] += res.jac_ii(r, c);
        djj[r * NVAR + c] += res.jac_jj(r, c);
        bij[r * NVAR + c] = res.jac_ij(r, c);
        bji[r * NVAR + c] = res.jac_ji(r, c);
      }
    }
  }

  /*--- Bounded scalar: divergence correction of the edge, as CScalarSolver::EdgeFluxResidual. ---*/
  if (a.opt.boundedScalar) {
    for (unsigned v = 0; v < NVAR; ++v) {
      a.residual[iPoint * NVAR + v] += a.scalar.solution(iPoint, v) * (-massFlux);
      a.residual[jPoint * NVAR + v] += a.scalar.solution(jPoint, v) * massFlux;
    }
    if (a.opt.implicit) {
      for (unsigned v = 0; v < NVAR; ++v) {
        a.diagonal[iPoint * NVAR * NVAR + v * (NVAR + 1)] += -massFlux;
        a.diagonal[jPoint * NVAR * NVAR + v * (NVAR + 1)] += massFlux;
      }
    }
  }
}

/*============================================================================================================
 * Source.
 *============================================================================================================*/

struct SourceArgs {
  SSTSourceConstants constants;
  bool v1994, sustaining, implicit;
  size_t nPointDomain;
  PrimIdx idx;
  const double* solution;
  const double* prim;
  size_t primLd;
  const double* dist;
  const double* strain;
  const double* F1;
  const double* volume;
  double* residual;
  double* diagonal;
};

/*--- One thread per domain point: CSourcePieceWise_TurbSST::ComputeResidual (the shared base model), subtracted from the
 *    residual and the diagonal as CTurbSSTSolver::Source_Residual does. The eddy viscosity is the one of the primitives
 *    of the flow, as on the host. ---*/
__global__ void SourceKernel(SourceArgs a) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= a.nPointDomain) return;

  const double rho = a.prim[i * a.primLd + a.idx.density];
  const double muT = a.prim[i * a.primLd + a.idx.eddyViscosity];

  double residual[NVAR], jacobian[NVAR * NVAR];
  SSTSourceResidual(a.constants, a.v1994, a.sustaining, rho, muT, a.solution[NVAR * i], a.solution[NVAR * i + 1],
                    a.F1[i], a.strain[i], a.dist[i], a.volume[i], residual, jacobian);

  for (unsigned v = 0; v < NVAR; ++v) a.residual[NVAR * i + v] -= residual[v];
  if (a.implicit) {
    for (unsigned k = 0; k < NVAR * NVAR; ++k) a.diagonal[NVAR * NVAR * i + k] -= jacobian[k];
  }
}

}  // namespace

/*============================================================================================================
 * The class.
 *============================================================================================================*/

struct CTurbSSTDevice::SSTImpl {
  Setup setup;
  DevBuf<double> F1, F2, CDkw;
};

namespace {
turb_gpu::BaseParams MakeBaseParams(const Setup& setup) {
  turb_gpu::BaseParams p;
  p.nDim = setup.nDim;
  p.incompressible = setup.incompressible;
  p.axisymmetric = setup.axisymmetric;
  return p;
}
}  // namespace

CTurbSSTDevice::CTurbSSTDevice(const CGeometryDevice& geometry, const Setup& setup, size_t nEdge,
                               const unsigned long* node0, const unsigned long* node1, const uint32_t* edgeToLower,
                               const std::vector<ef_device::EdgeColor>& colors, const double* wallDistance,
                               bool separateReconGradient)
    : Base(geometry, MakeBaseParams(setup), nEdge, node0, node1, edgeToLower, colors, wallDistance,
           separateReconGradient),
      sst(new SSTImpl) {
  sst->setup = setup;
  const size_t nPoint = impl->nPoint;
  sst->F1.Reserve(nPoint);
  sst->F2.Reserve(nPoint);
  sst->CDkw.Reserve(nPoint);
  sst->F1.Zero();
  sst->F2.Zero();
  sst->CDkw.Zero();
}

CTurbSSTDevice::~CTurbSSTDevice() = default;

const Setup& CTurbSSTDevice::GetSetup() const { return sst->setup; }
double* CTurbSSTDevice::F1() { return sst->F1.Get(); }
const double* CTurbSSTDevice::F2() const { return sst->F2.Get(); }
const double* CTurbSSTDevice::CrossDiffusion() const { return sst->CDkw.Get(); }

void CTurbSSTDevice::UploadF1(const double* host) { sst->F1.Upload(host, impl->nPoint); }

void CTurbSSTDevice::ComputeBlending(const FlowInputs& flow) {
  auto& s = *impl;
  if (s.nPoint == 0) return;
  BlendingArgs a{static_cast<unsigned short>(s.nDim), s.nPoint, s.idx, s.solution.Get(), s.gradient.Get(),
                 flow.primitives.ptr, flow.primitives.ld, s.wallDist.Get(), sst->setup.sigma_om2,
                 sst->setup.source.beta_star, sst->setup.source.prod_lim_const, sst->F1.Get(), sst->F2.Get(),
                 sst->CDkw.Get()};
  s.Timed(s.times.blending, [&] {
    BlendingKernel<<<NumBlocks(s.nPoint), BLOCK_SIZE>>>(a);
    gpuErrChk(cudaGetLastError());
    gpuErrChk(cudaDeviceSynchronize());
  });
}

void CTurbSSTDevice::ComputeEddyViscosity(const FlowInputs& flow) {
  auto& s = *impl;
  if (s.nPoint == 0) return;
  s.Timed(s.times.eddyViscosity, [&] {
    EddyViscosityKernel<<<NumBlocks(s.nPoint), BLOCK_SIZE>>>(sst->setup.v1994, sst->setup.source.a1, s.nPoint, s.idx,
                                                             flow.primitives.ptr, flow.primitives.ld, s.solution.Get(),
                                                             s.vorticity.Get(), s.strain.Get(), sst->F2.Get(),
                                                             s.muT.Get());
    gpuErrChk(cudaGetLastError());
    gpuErrChk(cudaDeviceSynchronize());
  });
}

bool CTurbSSTDevice::ComputeEdgeResidual(const FlowInputs& flow, const EdgeInputs& edge,
                                         const ef_device::AssemblyTargets& targets, ef_device::ClearMode clear) {
  auto& s = *impl;
  if (edge.opt.dynamicGrid) return false;
  s.PrepareSweep(edge, targets, clear, flow, "CTurbSSTDevice");
  if (s.nEdge == 0) return true;

  const auto geom = s.geometry.GetGeomView();
  EdgeArgs a;
  a.opt = edge.opt;
  a.params = edge.params;
  a.normal = {geom.normal, geom.normalLd};
  a.coord = {geom.coord, geom.coordLd};
  a.gridVel = {};
  a.scalar.solution = {s.solution.Get(), NVAR};
  a.scalar.gradient = {s.gradient.Get(), NVAR * s.nDim, s.nDim};
  a.scalar.gradRecon = {s.separateRecon ? s.gradRecon.Get() : s.gradient.Get(), NVAR * s.nDim, s.nDim};
  a.scalar.limiter = {s.limiter.Get(), NVAR};
  a.scalar.f1 = {sst->F1.Get()};
  a.flow = s.FlowView(flow);
  a.massFlux = flow.edgeMassFlux;
  a.node0 = s.node0.Get();
  a.node1 = s.node1.Get();
  a.edgeToLower = s.edgeToLower.Get();
  a.residual = targets.residual;
  a.diagonal = targets.diagonal;
  a.lower = targets.lower;
  a.upper = targets.upper;

  const bool inc = sst->setup.incompressible;
  s.SweepColors([&](const uint32_t* edges, size_t n) {
    if (s.nDim == 2) {
      if (inc) {
        EdgeKernel<2, CIncEulerVariable::CIndices<unsigned short>><<<NumBlocks(n), BLOCK_SIZE>>>(a, edges, n);
      } else {
        EdgeKernel<2, CEulerVariable::CIndices<unsigned short>><<<NumBlocks(n), BLOCK_SIZE>>>(a, edges, n);
      }
    } else {
      if (inc) {
        EdgeKernel<3, CIncEulerVariable::CIndices<unsigned short>><<<NumBlocks(n), BLOCK_SIZE>>>(a, edges, n);
      } else {
        EdgeKernel<3, CEulerVariable::CIndices<unsigned short>><<<NumBlocks(n), BLOCK_SIZE>>>(a, edges, n);
      }
    }
  });
  return true;
}

void CTurbSSTDevice::ComputeSourceResidual(const FlowInputs& flow, bool implicit,
                                           const ef_device::AssemblyTargets& targets) {
  auto& s = *impl;
  if (s.nPointDomain == 0) return;
  const auto geom = s.geometry.GetGeomView();
  SourceArgs a{sst->setup.source, sst->setup.v1994, sst->setup.sustaining, implicit, s.nPointDomain, s.idx,
               s.solution.Get(), flow.primitives.ptr, flow.primitives.ld, s.wallDist.Get(), s.strain.Get(),
               sst->F1.Get(), geom.volume, targets.residual, targets.diagonal};
  s.Timed(s.times.source, [&] {
    SourceKernel<<<NumBlocks(s.nPointDomain), BLOCK_SIZE>>>(a);
    gpuErrChk(cudaGetLastError());
    gpuErrChk(cudaDeviceSynchronize());
  });
}

void CTurbSSTDevice::ComputeSourceOnly(const FlowInputs& flow, std::vector<double>& residual,
                                       std::vector<double>& jacobian) {
  auto& s = *impl;
  residual.assign(NVAR * s.nPointDomain, 0.0);
  jacobian.assign(NVAR * NVAR * s.nPointDomain, 0.0);
  if (s.nPointDomain == 0) return;

  /*--- The kernel subtracts the source from the targets: from zero, the results are minus the source. ---*/
  DevBuf<double> res, jac;
  res.Reserve(NVAR * s.nPoint);
  jac.Reserve(NVAR * NVAR * s.nPoint);
  res.Zero();
  jac.Zero();
  ef_device::AssemblyTargets targets;
  targets.residual = res.Get();
  targets.diagonal = jac.Get();
  ComputeSourceResidual(flow, true, targets);

  turb_gpu::DownloadArray(residual.data(), res.Get(), residual.size() * sizeof(double));
  turb_gpu::DownloadArray(jacobian.data(), jac.Get(), jacobian.size() * sizeof(double));
  for (auto& value : residual) value = 0.0 - value;
  for (auto& value : jacobian) value = 0.0 - value;
}

}  // namespace sst_gpu

#endif  // SU2_ENABLE_GEOMETRY_DEVICE
