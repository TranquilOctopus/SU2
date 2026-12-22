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
  su2mixedfloat* diagonal;
  su2mixedfloat* lower;
  su2mixedfloat* upper;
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

  using Scheme = sgpu::CScalarFlux_SST<double, Indices, nDim, NVAR>;
  const Indices idx(nDim, 0);
  const Scheme flux(a.params, idx);

  /*--- Both ends of the edge read the same data, as in the interior edge loop of the solver. ---*/
  const sgpu::EdgeSide<sf::ScalarNodesView> side{a.scalar, &a.flow, a.coord, a.gridVel};

  const unsigned long iPoint = a.node0[iEdge], jPoint = a.node1[iEdge];
  const auto normal = gatherVariables<nDim>(static_cast<unsigned long>(iEdge), a.normal);
  const double massFlux = a.opt.boundedScalar ? a.massFlux[iEdge] : 0.0;

  const auto res = flux.template ComputeFlux<gg::NoPreacc>(a.opt, iPoint, side, jPoint, side, normal, massFlux);

  for (unsigned v = 0; v < NVAR; ++v) {
    a.residual[iPoint * NVAR + v] += res.flux_i(v);
    a.residual[jPoint * NVAR + v] += res.flux_j(v);
  }

  if (a.opt.implicit) {
    su2mixedfloat* dii = a.diagonal + iPoint * NVAR * NVAR;
    su2mixedfloat* djj = a.diagonal + jPoint * NVAR * NVAR;
    su2mixedfloat* bij = a.upper + iEdge * NVAR * NVAR;
    su2mixedfloat* bji = a.lower + static_cast<size_t>(a.edgeToLower[iEdge]) * NVAR * NVAR;
    for (unsigned r = 0; r < NVAR; ++r) {
      for (unsigned c = 0; c < NVAR; ++c) {
        dii[r * NVAR + c] += static_cast<su2mixedfloat>(res.jac_ii(r, c));
        djj[r * NVAR + c] += static_cast<su2mixedfloat>(res.jac_jj(r, c));
        bij[r * NVAR + c] = static_cast<su2mixedfloat>(res.jac_ij(r, c));
        bji[r * NVAR + c] = static_cast<su2mixedfloat>(res.jac_ji(r, c));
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
        a.diagonal[iPoint * NVAR * NVAR + v * (NVAR + 1)] += static_cast<su2mixedfloat>(-massFlux);
        a.diagonal[jPoint * NVAR * NVAR + v * (NVAR + 1)] += static_cast<su2mixedfloat>(massFlux);
      }
    }
  }
}

/*============================================================================================================
 * Boundary conditions.
 *============================================================================================================*/

struct GhostArgs {
  ScalarFluxOptions opt;
  sf::ScalarFluxParams params;
  turb_gpu::GhostKind kind;
  size_t nVertex, nPrim;
  const unsigned long* point;
  const double* normal;      /*!< \brief nDim per vertex, outward. */
  const double* ghostPrim;   /*!< \brief nPrim per vertex. */
  const double* ghostSol;    /*!< \brief NVAR per vertex (far field, inlet). */
  sf::ScalarNodesView scalar;
  sf::FlowNodesView flow;
  ef::MatrixView<su2double> coord, gridVel;
  double* residual;
  su2mixedfloat* diagonal;
};

/*
 * One thread per vertex of a marker: the flux between the interior point and a ghost state (the flat views of one row
 * each: the ghost has no row in the matrix), the function of CScalarSolver::BoundaryFluxResidual. A point is once in a
 * marker, so there are no races, and the markers are launched in the order of the CPU loop (a corner point of two
 * markers receives the contributions in the same order). The convective flux alone is evaluated, which reads neither
 * the blending function nor the gradient.
 */
template <size_t nDim, class Indices>
__global__ void GhostKernel(GhostArgs a) {
  const size_t v = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (v >= a.nVertex) return;
  const unsigned long iPoint = a.point[v];

  using Scheme = sgpu::CScalarFlux_SST<double, Indices, nDim, NVAR>;
  const Indices idx(nDim, 0);
  const Scheme flux(a.params, idx);

  /*--- The ghost state: a single row. An outlet copies k and omega of the interior point (Neumann). ---*/
  double ghostValue[NVAR];
  for (unsigned k = 0; k < NVAR; ++k) {
    ghostValue[k] = (a.kind == turb_gpu::GhostKind::OUTLET) ? a.scalar.solution(iPoint, k) : a.ghostSol[v * NVAR + k];
  }
  sf::ScalarNodesView ghostScalar;
  ghostScalar.solution = {ghostValue, NVAR};
  sf::FlowNodesView ghostFlow;
  ghostFlow.primitives = {a.ghostPrim + v * a.nPrim, a.nPrim};

  const sgpu::EdgeSide<sf::ScalarNodesView> side_i{a.scalar, &a.flow, a.coord, a.gridVel};
  const sgpu::EdgeSide<sf::ScalarNodesView> side_j{ghostScalar, &ghostFlow, a.coord, a.gridVel};

  const ef::MatrixView<su2double> normals{a.normal, nDim};
  const auto normal = gatherVariables<nDim>(static_cast<unsigned long>(v), normals);

  /*--- Bounded scalar: mass flux of the boundary (CScalarSolver::BoundedScalarBCFlux), added to the residual and the
   *    diagonal before the flux. ---*/
  double massFlux = 0.0;
  if (a.opt.boundedScalar) {
    const double density = a.flow.primitives(iPoint, idx.Density());
    double dotProduct = 0.0;
    for (size_t iDim = 0; iDim < nDim; ++iDim) dotProduct += ghostFlow.primitives(0, idx.Velocity() + iDim) * normal(iDim);
    massFlux = density * dotProduct;
    for (unsigned k = 0; k < NVAR; ++k) a.residual[iPoint * NVAR + k] += a.scalar.solution(iPoint, k) * (-massFlux);
    if (a.opt.implicit) {
      for (unsigned k = 0; k < NVAR; ++k) {
        a.diagonal[iPoint * NVAR * NVAR + k * (NVAR + 1)] += static_cast<su2mixedfloat>(-massFlux);
      }
    }
  }

  const auto res = flux.template ComputeFlux<gg::NoPreacc>(a.opt, iPoint, side_i, 0ul, side_j, normal, massFlux);

  for (unsigned k = 0; k < NVAR; ++k) a.residual[iPoint * NVAR + k] += res.flux_i(k);
  if (a.opt.implicit) {
    for (unsigned r = 0; r < NVAR; ++r) {
      for (unsigned c = 0; c < NVAR; ++c) {
        a.diagonal[iPoint * NVAR * NVAR + r * NVAR + c] += static_cast<su2mixedfloat>(res.jac_ii(r, c));
      }
    }
  }
}

template <size_t nDim, class Indices>
void LaunchGhost(const GhostArgs& a) {
  if (a.nVertex == 0) return;
  GhostKernel<nDim, Indices><<<NumBlocks(a.nVertex), BLOCK_SIZE>>>(a);
  gpuErrChk(cudaGetLastError());
}

/*--- The values of the strong smooth wall condition: k = 0, omega = 60 mu / (rho beta_1 d^2) in the solution and in the
 *    old solution (the expression of CTurbSSTSolver::BC_HeatFlux_Wall, pow(d, 2) is d * d). ---*/
__global__ void WallValuesKernel(size_t n, const unsigned long* point, const double* nearest, PrimIdx idx,
                                 const double* prim, size_t primLd, double beta1, double* solution,
                                 double* solutionOld) {
  const size_t k = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (k >= n) return;
  const unsigned long p = point[k];
  const double density = prim[p * primLd + idx.density];
  const double laminarViscosity = prim[p * primLd + idx.laminarViscosity];
  const double d = nearest[k];
  const double omega = 60.0 * laminarViscosity / (density * beta1 * (d * d));
  solutionOld[p * NVAR] = 0.0;
  solutionOld[p * NVAR + 1] = omega;
  solution[p * NVAR] = 0.0;
  solution[p * NVAR + 1] = omega;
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
  su2mixedfloat* diagonal;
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
    for (unsigned k = 0; k < NVAR * NVAR; ++k) {
      a.diagonal[NVAR * NVAR * i + k] -= static_cast<su2mixedfloat>(jacobian[k]);
    }
  }
}

}  // namespace

/*============================================================================================================
 * The class.
 *============================================================================================================*/

struct CTurbSSTDevice::SSTImpl {
  Setup setup;
  DevBuf<double> F1, F2, CDkw;
  /*--- Per wall marker (the index of the base class): the nearest neighbour distance of its points. ---*/
  std::vector<std::unique_ptr<DevBuf<double>>> wallNearest;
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

void CTurbSSTDevice::ApplyGhostFlux(size_t iMarker, const FlowInputs& flow, const EdgeInputs& edge,
                                    const ef_device::AssemblyTargets& targets) {
  auto& s = *impl;
  auto& m = *s.ghosts.at(iMarker);
  if (m.n == 0) return;
  if (edge.opt.dynamicGrid) throw std::runtime_error("CTurbSSTDevice::ApplyGhostFlux: dynamic grids have no kernel.");

  const auto geom = s.geometry.GetGeomView();
  GhostArgs a;
  a.opt = edge.opt;
  a.params = edge.params;
  a.kind = m.kind;
  a.nVertex = m.n;
  a.nPrim = m.nPrim;
  a.point = m.point.Get();
  a.normal = m.normal.Get();
  a.ghostPrim = m.prim.Get();
  a.ghostSol = m.sol.Get();
  a.scalar.solution = {s.solution.Get(), NVAR};
  a.flow = s.FlowView(flow);
  a.flow.primitives = flow.primitives;
  a.coord = {geom.coord, geom.coordLd};
  a.gridVel = {};
  a.residual = targets.residual;
  a.diagonal = targets.diagonal;

  const bool inc = sst->setup.incompressible;
  if (s.nDim == 2) {
    if (inc) {
      LaunchGhost<2, CIncEulerVariable::CIndices<unsigned short>>(a);
    } else {
      LaunchGhost<2, CEulerVariable::CIndices<unsigned short>>(a);
    }
  } else {
    if (inc) {
      LaunchGhost<3, CIncEulerVariable::CIndices<unsigned short>>(a);
    } else {
      LaunchGhost<3, CEulerVariable::CIndices<unsigned short>>(a);
    }
  }
}

size_t CTurbSSTDevice::AddSSTWallMarker(size_t nPoint, const unsigned long* point, const double* nearestDistance) {
  const size_t index = Base::AddWallMarker(nPoint, point);
  if (sst->wallNearest.size() <= index) sst->wallNearest.resize(index + 1);
  sst->wallNearest[index].reset(new DevBuf<double>);
  if (nPoint > 0) sst->wallNearest[index]->Upload(nearestDistance, nPoint);
  return index;
}

void CTurbSSTDevice::ApplySSTWall(size_t iMarker, const FlowInputs& flow, const ef_device::AssemblyTargets& targets,
                                  bool implicit) {
  auto& s = *impl;
  const size_t n = s.walls.at(iMarker)->n;
  if (n == 0) return;
  WallValuesKernel<<<NumBlocks(n), BLOCK_SIZE>>>(n, s.walls[iMarker]->point.Get(), sst->wallNearest.at(iMarker)->Get(),
                                                 s.idx, flow.primitives.ptr, flow.primitives.ld,
                                                 sst->setup.source.beta_1, s.solution.Get(), s.solutionOld.Get());
  gpuErrChk(cudaGetLastError());
  /*--- The residual of the points is zero and the two rows of the matrix are deleted. ---*/
  Base::ApplyWall(iMarker, targets, implicit, false);
}

void CTurbSSTDevice::ComputeSourceOnly(const FlowInputs& flow, std::vector<double>& residual,
                                       std::vector<double>& jacobian) {
  auto& s = *impl;
  residual.assign(NVAR * s.nPointDomain, 0.0);
  jacobian.assign(NVAR * NVAR * s.nPointDomain, 0.0);
  if (s.nPointDomain == 0) return;

  /*--- The kernel subtracts the source from the targets: from zero, the results are minus the source. ---*/
  DevBuf<double> res;
  DevBuf<su2mixedfloat> jac;
  res.Reserve(NVAR * s.nPoint);
  jac.Reserve(NVAR * NVAR * s.nPoint);
  res.Zero();
  jac.Zero();
  ef_device::AssemblyTargets targets;
  targets.residual = res.Get();
  targets.diagonal = jac.Get();
  ComputeSourceResidual(flow, true, targets);

  turb_gpu::DownloadArray(residual.data(), res.Get(), residual.size() * sizeof(double));
  std::vector<su2mixedfloat> blocks(jacobian.size());
  turb_gpu::DownloadArray(blocks.data(), jac.Get(), blocks.size() * sizeof(su2mixedfloat));
  std::copy(blocks.begin(), blocks.end(), jacobian.begin());
  for (auto& value : residual) value = 0.0 - value;
  for (auto& value : jacobian) value = 0.0 - value;
}

}  // namespace sst_gpu

#endif  // SU2_ENABLE_GEOMETRY_DEVICE
