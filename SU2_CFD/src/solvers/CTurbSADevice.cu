/*!
 * \file CTurbSADevice.cu
 * \brief Device kernels of the Spalart-Allmaras turbulence model on the finest grid, see CTurbSADevice.hpp.
 * \note The kernels call the same functions as the CPU solver: CScalarFlux_SA::ComputeFlux (numerics/turbulent), the
 *       SA source (SASourceResidual), SAEddyViscosity, ComputeVorticityAtPoint and ComputeStrainMagAtPoint. The device
 *       compiler contracts products into fused multiply-adds (-fmad=true) and the host compiler (-O3 -march=native
 *       -ffast-math) reassociates, so the results agree to round-off, not bit by bit (see the unit test
 *       UnitTests/SU2_CFD/turb_sa_gpu.cpp). The model independent kernels are those of CScalarTurbDevice<1>.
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

#include "../../include/solvers/CTurbSADevice.hpp"

#ifdef SU2_ENABLE_GEOMETRY_DEVICE

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>

#include "../../include/gradients/greenGaussPoint.hpp"
#include "../../include/numerics/flow/vorticity_strain.hpp"
#include "../../include/numerics/turbulent/turb_sa_eddy_viscosity.hpp"
#include "../../include/numerics/turbulent/turb_sources.hpp"
#include "../../include/variables/CEulerVariable.hpp"
#include "../../include/variables/CIncEulerVariable.hpp"
#include "CScalarTurbDeviceImpl.cuh"

static_assert(std::is_same<su2double, double>::value, "The kernels of the device need su2double to be double.");

namespace sa_gpu {
namespace {

using turb_gpu::detail::BLOCK_SIZE;
using turb_gpu::detail::DevBuf;
using turb_gpu::detail::NumBlocks;
using turb_gpu::detail::PrimIdx;
using turb_gpu::detail::VelGrad;

/*============================================================================================================
 * Edge flux.
 *============================================================================================================*/

struct EdgeArgs {
  ScalarFluxOptions opt;
  sf::ScalarFluxParams params;
  sgpu::SAEdgeParams sa;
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
 * One thread per edge of a colour: the flux and the four Jacobians (the function shared with the CPU), then the update of
 * the residual and the matrix, the same as CSysVector::AddBlock and CSysMatrix::SetBlocks (four independent blocks) do
 * for the colouring update. Two edges of a colour never share a point, so there are no races.
 */
template <size_t nDim, class Indices>
__global__ void EdgeKernel(EdgeArgs a, const uint32_t* __restrict__ colorEdges, size_t nColorEdges) {
  const size_t k = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (k >= nColorEdges) return;
  const size_t iEdge = colorEdges[k];

  using Scheme = sgpu::CScalarFlux_SA<double, Indices, nDim, 1>;
  const Indices idx(nDim, 0);
  const Scheme flux(a.params, idx, a.sa);

  /*--- Both ends of the edge read the same data, as in the interior edge loop of the solver. ---*/
  const sgpu::EdgeSide<sf::ScalarNodesView> side{a.scalar, &a.flow, a.coord, a.gridVel};

  const unsigned long iPoint = a.node0[iEdge], jPoint = a.node1[iEdge];
  const auto normal = gatherVariables<nDim>(static_cast<unsigned long>(iEdge), a.normal);
  const double massFlux = a.opt.boundedScalar ? a.massFlux[iEdge] : 0.0;

  const auto res = flux.template ComputeFlux<gg::NoPreacc>(a.opt, iPoint, side, jPoint, side, normal, massFlux);

  a.residual[iPoint] += res.flux_i(0);
  a.residual[jPoint] += res.flux_j(0);

  if (a.opt.implicit) {
    a.diagonal[iPoint] += static_cast<su2mixedfloat>(res.jac_ii(0, 0));
    a.diagonal[jPoint] += static_cast<su2mixedfloat>(res.jac_jj(0, 0));
    a.upper[iEdge] = static_cast<su2mixedfloat>(res.jac_ij(0, 0));
    a.lower[a.edgeToLower[iEdge]] = static_cast<su2mixedfloat>(res.jac_ji(0, 0));
  }

  /*--- Bounded scalar: divergence correction of the edge, as CScalarSolver::EdgeFluxResidual. ---*/
  if (a.opt.boundedScalar) {
    a.residual[iPoint] += a.scalar.solution(iPoint, 0) * (-massFlux);
    a.residual[jPoint] += a.scalar.solution(jPoint, 0) * massFlux;
    if (a.opt.implicit) {
      a.diagonal[iPoint] += static_cast<su2mixedfloat>(-massFlux);
      a.diagonal[jPoint] += static_cast<su2mixedfloat>(massFlux);
    }
  }
}

/*============================================================================================================
 * Source.
 *============================================================================================================*/

struct SourceArgs {
  unsigned short nDim;
  bool rotation, implicit;
  size_t nPointDomain;
  PrimIdx idx;
  const double* nue;
  const double* prim;
  size_t primLd;
  const double* gradPrim;
  size_t gradLd;
  const double* dist;
  const double* roughness;
  const double* strain;
  const double* vorticity;
  const double* gradNue;
  const double* volume;
  double* residual;
  su2mixedfloat* diagonal;
};

template <class Omega, class Ft2, class ModVort, class RFunc, class Terms>
__global__ void SourceKernel(SourceArgs a) {
  const size_t iPoint = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (iPoint >= a.nPointDomain) return;

  const VelGrad velGrad{a.gradPrim + iPoint * a.gradLd + static_cast<size_t>(a.idx.velocity) * a.nDim, a.nDim};
  const double nu = a.prim[iPoint * a.primLd + a.idx.laminarViscosity] / a.prim[iPoint * a.primLd + a.idx.density];

  double residual, jacobian;
  SASourceResidual<Omega, Ft2, ModVort, RFunc, Terms>(a.rotation, a.nue[iPoint], nu, a.dist[iPoint], a.roughness[iPoint],
                                                      a.strain[iPoint], a.vorticity + 3 * iPoint, a.nDim, velGrad,
                                                      a.gradNue + a.nDim * iPoint, a.volume[iPoint], residual, jacobian);

  /*--- Subtracted from the residual and the diagonal, as CTurbSASolver::Source_Residual does. ---*/
  a.residual[iPoint] -= residual;
  if (a.implicit) a.diagonal[iPoint] -= static_cast<su2mixedfloat>(jacobian);
}

template <class Omega, class Ft2, class ModVort, class RFunc, class Terms>
void LaunchSource(const SourceArgs& a) {
  if (a.nPointDomain == 0) return;
  SourceKernel<Omega, Ft2, ModVort, RFunc, Terms><<<NumBlocks(a.nPointDomain), BLOCK_SIZE>>>(a);
  gpuErrChk(cudaGetLastError());
}

template <class Ft2>
void DispatchSource(Variant variant, const SourceArgs& a) {
  switch (variant) {
    case Variant::BASELINE:
      LaunchSource<detail::Omega::Bsl, Ft2, detail::ModVort::Bsl, detail::r::Bsl, detail::SourceTerms::Bsl>(a);
      break;
    case Variant::NEGATIVE:
      LaunchSource<detail::Omega::Bsl, Ft2, detail::ModVort::Neg, detail::r::Bsl, detail::SourceTerms::Neg>(a);
      break;
    case Variant::EDWARDS:
      LaunchSource<detail::Omega::Edw, Ft2, detail::ModVort::Edw, detail::r::Edw, detail::SourceTerms::Bsl>(a);
      break;
  }
}

/*============================================================================================================
 * Eddy viscosity.
 *============================================================================================================*/

__global__ void EddyViscosityKernel(bool negativeSA, size_t nPoint, PrimIdx idx, const double* prim, size_t primLd,
                                    const double* nuHat, const double* roughness, const double* wallDistance,
                                    double* muT) {
  const size_t iPoint = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (iPoint >= nPoint) return;
  const double rho = prim[iPoint * primLd + idx.density];
  const double mu = prim[iPoint * primLd + idx.laminarViscosity];
  muT[iPoint] = SAEddyViscosity(negativeSA, rho, mu, nuHat[iPoint], roughness[iPoint], wallDistance[iPoint]);
}

/*============================================================================================================
 * Boundary conditions.
 *============================================================================================================*/

struct GhostArgs {
  ScalarFluxOptions opt;
  sf::ScalarFluxParams params;
  sgpu::SAEdgeParams sa;
  GhostKind kind;
  size_t nVertex, nPrim;
  const unsigned long* point;
  const double* normal;      /*!< \brief nDim per vertex, outward. */
  const double* ghostPrim;   /*!< \brief nPrim per vertex. */
  const double* ghostSol;    /*!< \brief One per vertex (far field, inlet). */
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
 * markers receives the contributions in the same order).
 */
template <size_t nDim, class Indices>
__global__ void GhostKernel(GhostArgs a) {
  const size_t v = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (v >= a.nVertex) return;
  const unsigned long iPoint = a.point[v];

  using Scheme = sgpu::CScalarFlux_SA<double, Indices, nDim, 1>;
  const Indices idx(nDim, 0);
  const Scheme flux(a.params, idx, a.sa);

  /*--- The ghost state: a single row. An outlet copies nu tilde of the interior point (Neumann). ---*/
  double nuGhost = (a.kind == GhostKind::OUTLET) ? a.scalar.solution(iPoint, 0) : a.ghostSol[v];
  sf::ScalarNodesView ghostScalar;
  ghostScalar.solution = {&nuGhost, 1};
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
    a.residual[iPoint] += a.scalar.solution(iPoint, 0) * (-massFlux);
    if (a.opt.implicit) a.diagonal[iPoint] += static_cast<su2mixedfloat>(-massFlux);
  }

  const auto res = flux.template ComputeFlux<gg::NoPreacc>(a.opt, iPoint, side_i, 0ul, side_j, normal, massFlux);

  a.residual[iPoint] += res.flux_i(0);
  if (a.opt.implicit) a.diagonal[iPoint] += static_cast<su2mixedfloat>(res.jac_ii(0, 0));
}

template <size_t nDim, class Indices>
void LaunchGhost(const GhostArgs& a) {
  if (a.nVertex == 0) return;
  GhostKernel<nDim, Indices><<<NumBlocks(a.nVertex), BLOCK_SIZE>>>(a);
  gpuErrChk(cudaGetLastError());
}

/*============================================================================================================
 * Hybrid RANS/LES.
 *============================================================================================================*/

struct DESArgs {
  sa_des::Params par;
  unsigned nDim;
  size_t nPoint;
  PrimIdx idx;
  const double* prim;
  size_t primLd;
  const double* gradPrim;
  size_t gradLd;
  const double* vorticity;
  const double* muT;
  const double* wallDistance;
  const double* maxLength;
  const CGeometryDevice::PointIdx* nbrOuter;
  const CGeometryDevice::PointIdx* nbrIdx;
  const double* coord;
  size_t coordLd;
  double* vortexTilting;
  double* lengthScale;
  double* lesMode;

  __device__ VelGrad Gradient(size_t iPoint) const {
    return {gradPrim + iPoint * gradLd + static_cast<size_t>(idx.velocity) * nDim, nDim};
  }
};

__global__ void VortexTiltingKernel(DESArgs a) {
  const size_t iPoint = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (iPoint >= a.nPoint) return;
  a.vortexTilting[iPoint] = sa_des::VortexTilting(a.nDim, a.Gradient(iPoint), a.vorticity + 3 * iPoint, a.muT[iPoint],
                                                  a.prim[iPoint * a.primLd + a.idx.laminarViscosity]);
}

__global__ void LengthScaleKernel(DESArgs a) {
  const size_t iPoint = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (iPoint >= a.nPoint) return;

  sa_des::PointData p;
  p.iPoint = iPoint;
  p.nDim = a.nDim;
  p.wallDistance = a.wallDistance[iPoint];
  p.maxLength = a.maxLength[iPoint];
  p.density = a.prim[iPoint * a.primLd + a.idx.density];
  p.laminarViscosity = a.prim[iPoint * a.primLd + a.idx.laminarViscosity];
  p.eddyViscosity = a.muT[iPoint];
  p.vorticity = a.vorticity + 3 * iPoint;

  const auto begin = a.nbrOuter[iPoint];
  sa_des::LengthScale(a.par, p, a.Gradient(iPoint), a.nbrIdx + begin,
                      static_cast<unsigned long>(a.nbrOuter[iPoint + 1] - begin), a.coord, a.coordLd, a.vortexTilting,
                      a.lengthScale[iPoint], a.lesMode[iPoint]);
}

}  // namespace

/*============================================================================================================
 * The class.
 *============================================================================================================*/

struct CTurbSADevice::SAImpl {
  Setup setup;
  DevBuf<double> sourceDist, roughness;
  bool des = false;
  sa_des::Params desParams;
  DevBuf<double> maxLength, lengthScale, lesMode, prevLengthScale, prevLesMode, vortexTilting, zeroRoughness;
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

CTurbSADevice::CTurbSADevice(const CGeometryDevice& geometry, const Setup& setup, size_t nEdge,
                             const unsigned long* node0, const unsigned long* node1, const uint32_t* edgeToLower,
                             const std::vector<ef_device::EdgeColor>& colors, const double* wallDistance,
                             const double* roughness, bool separateReconGradient)
    : Base(geometry, MakeBaseParams(setup), nEdge, node0, node1, edgeToLower, colors, wallDistance,
           separateReconGradient),
      sa(new SAImpl) {
  sa->setup = setup;
  const size_t nPoint = impl->nPoint;

  /*--- The geometry that the source reads: the distance of the source is that of the CPU, "d += 0.03 * k_s". ---*/
  std::vector<double> sourceDist(wallDistance, wallDistance + nPoint);
  for (size_t iPoint = 0; iPoint < nPoint; ++iPoint) sourceDist[iPoint] += 0.03 * roughness[iPoint];
  sa->sourceDist.Upload(sourceDist.data(), nPoint);
  sa->roughness.Upload(roughness, nPoint);
}

CTurbSADevice::~CTurbSADevice() = default;

void CTurbSADevice::EnableDES(const sa_des::Params& params, const double* maxLength) {
  const size_t nPoint = impl->nPoint;
  sa->des = true;
  sa->desParams = params;
  sa->maxLength.Upload(maxLength, nPoint);
  for (auto* buffer : {&sa->lengthScale, &sa->lesMode, &sa->prevLengthScale, &sa->prevLesMode, &sa->zeroRoughness}) {
    buffer->Reserve(nPoint);
    buffer->Zero();
  }
  if (params.kind == SA_EDDES) {
    sa->vortexTilting.Reserve(nPoint);
    sa->vortexTilting.Zero();
  }
}

void CTurbSADevice::ComputeDESLengthScale(const FlowInputs& flow) {
  auto& s = *impl;
  if (!sa->des) throw std::logic_error("CTurbSADevice::ComputeDESLengthScale: EnableDES was not called.");
  if (s.nPoint == 0) return;
  const size_t bytes = s.nPoint * sizeof(double);
  gpuErrChk(cudaMemcpy(sa->prevLengthScale.Get(), sa->lengthScale.Get(), bytes, cudaMemcpyDeviceToDevice));
  gpuErrChk(cudaMemcpy(sa->prevLesMode.Get(), sa->lesMode.Get(), bytes, cudaMemcpyDeviceToDevice));

  const auto geom = s.geometry.GetGeomView();
  DESArgs a;
  a.par = sa->desParams;
  a.nDim = static_cast<unsigned>(s.nDim);
  a.nPoint = s.nPoint;
  a.idx = s.idx;
  a.prim = flow.primitives.ptr;
  a.primLd = flow.primitives.ld;
  a.gradPrim = flow.gradPrim.ptr;
  a.gradLd = flow.gradPrim.ld;
  a.vorticity = s.vorticity.Get();
  a.muT = s.muT.Get();
  a.wallDistance = s.wallDist.Get();
  a.maxLength = sa->maxLength.Get();
  a.nbrOuter = geom.nbrOuter;
  a.nbrIdx = geom.nbrIdx;
  a.coord = geom.coord;
  a.coordLd = geom.coordLd;
  a.vortexTilting = sa->vortexTilting.Get();
  a.lengthScale = sa->lengthScale.Get();
  a.lesMode = sa->lesMode.Get();

  if (a.par.kind == SA_EDDES) {
    VortexTiltingKernel<<<NumBlocks(s.nPoint), BLOCK_SIZE>>>(a);
    gpuErrChk(cudaGetLastError());
  }
  a.nPoint = s.nPointDomain;
  if (s.nPointDomain > 0) {
    LengthScaleKernel<<<NumBlocks(s.nPointDomain), BLOCK_SIZE>>>(a);
    gpuErrChk(cudaGetLastError());
  }
  gpuErrChk(cudaDeviceSynchronize());
  s.geometry.GetHalo().Exchange(sa->lengthScale.Get(), 1, 1);
}

void CTurbSADevice::DownloadPreviousDES(double* lengthScale, double* lesMode) {
  DownloadArray(lengthScale, sa->prevLengthScale.Get(), impl->nPoint * sizeof(double));
  DownloadArray(lesMode, sa->prevLesMode.Get(), impl->nPoint * sizeof(double));
}

void CTurbSADevice::UploadLengthScale(const double* host) { sa->lengthScale.Upload(host, impl->nPoint); }
void CTurbSADevice::UploadEddyViscosity(const double* host) { impl->muT.Upload(host, impl->nPoint); }

const double* CTurbSADevice::LengthScale() const { return sa->lengthScale.Get(); }
const double* CTurbSADevice::LESMode() const { return sa->lesMode.Get(); }
const double* CTurbSADevice::VortexTilting() const { return sa->vortexTilting.Get(); }

const Setup& CTurbSADevice::GetSetup() const { return sa->setup; }
const double* CTurbSADevice::SourceDistance() const { return sa->sourceDist.Get(); }
size_t CTurbSADevice::BytesUploaded() const {
  return Base::BytesUploaded() + sa->sourceDist.Uploaded() + sa->roughness.Uploaded() + sa->maxLength.Uploaded() +
         sa->lengthScale.Uploaded();
}

ResidualNorm CTurbSADevice::PrepareImplicitSystem(su2mixedfloat* diagonal, double* residual, double* increment) {
  return Base::PrepareImplicitSystem(diagonal, residual, increment)[0];
}

void CTurbSADevice::UpdateSolution(const double* increment, bool underRelaxation, double allowableRatio, double lower) {
  turb_gpu::UpdateOptions<1> options;
  options.underRelaxation = underRelaxation;
  options.allowableRatio = allowableRatio;
  options.lower[0] = lower;
  Base::UpdateSolution(increment, options);
}

size_t CTurbSADevice::AddGhostMarker(GhostKind kind, size_t nVertex, const unsigned long* point,
                                     const double* outwardNormal, size_t nPrim, double constantSolution) {
  return Base::AddGhostMarker(kind, nVertex, point, outwardNormal, nPrim, &constantSolution);
}

bool CTurbSADevice::ComputeEdgeResidual(const FlowInputs& flow, const EdgeInputs& edge,
                                        const ef_device::AssemblyTargets& targets, ef_device::ClearMode clear) {
  auto& s = *impl;
  if (edge.opt.dynamicGrid) return false;
  s.PrepareSweep(edge, targets, clear, flow, "CTurbSADevice");
  if (s.nEdge == 0) return true;

  const auto geom = s.geometry.GetGeomView();
  EdgeArgs a;
  a.opt = edge.opt;
  a.params = edge.params;
  a.sa = sa->setup.sa;
  a.normal = {geom.normal, geom.normalLd};
  a.coord = {geom.coord, geom.coordLd};
  a.gridVel = {};
  a.scalar.solution = {s.solution.Get(), 1};
  a.scalar.gradient = {s.gradient.Get(), s.nDim, s.nDim};
  a.scalar.gradRecon = {s.separateRecon ? s.gradRecon.Get() : s.gradient.Get(), s.nDim, s.nDim};
  a.scalar.limiter = {s.limiter.Get(), 1};
  a.flow = s.FlowView(flow);
  a.massFlux = flow.edgeMassFlux;
  a.node0 = s.node0.Get();
  a.node1 = s.node1.Get();
  a.edgeToLower = s.edgeToLower.Get();
  a.residual = targets.residual;
  a.diagonal = targets.diagonal;
  a.lower = targets.lower;
  a.upper = targets.upper;

  const bool inc = sa->setup.incompressible;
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

void CTurbSADevice::ComputeSourceResidual(const FlowInputs& flow, bool implicit,
                                          const ef_device::AssemblyTargets& targets) {
  auto& s = *impl;
  if (s.nPointDomain == 0) return;
  const auto geom = s.geometry.GetGeomView();
  SourceArgs a{static_cast<unsigned short>(s.nDim), sa->setup.rotation, implicit, s.nPointDomain, s.idx,
               s.solution.Get(), flow.primitives.ptr, flow.primitives.ld, flow.gradPrim.ptr, flow.gradPrim.ld,
               sa->sourceDist.Get(), sa->roughness.Get(), s.strain.Get(), s.vorticity.Get(), s.gradient.Get(),
               geom.volume, targets.residual, targets.diagonal};
  /*--- Hybrid RANS/LES: the length scale is the distance, and the host does not set a roughness. ---*/
  if (sa->des) {
    a.dist = sa->lengthScale.Get();
    a.roughness = sa->zeroRoughness.Get();
  }
  s.Timed(s.times.source, [&] {
    if (sa->setup.ft2) {
      DispatchSource<detail::ft2::Nonzero>(sa->setup.variant, a);
    } else {
      DispatchSource<detail::ft2::Zero>(sa->setup.variant, a);
    }
    gpuErrChk(cudaDeviceSynchronize());
  });
}

void CTurbSADevice::ComputeEddyViscosity(const FlowInputs& flow) {
  auto& s = *impl;
  if (s.nPoint == 0) return;
  s.Timed(s.times.eddyViscosity, [&] {
    EddyViscosityKernel<<<NumBlocks(s.nPoint), BLOCK_SIZE>>>(sa->setup.sa.negativeSA, s.nPoint, s.idx,
                                                             flow.primitives.ptr, flow.primitives.ld, s.solution.Get(),
                                                             sa->roughness.Get(), s.wallDist.Get(), s.muT.Get());
    gpuErrChk(cudaGetLastError());
    gpuErrChk(cudaDeviceSynchronize());
  });
}

void CTurbSADevice::ApplyGhostFlux(size_t iMarker, const FlowInputs& flow, const EdgeInputs& edge,
                                   const ef_device::AssemblyTargets& targets) {
  auto& s = *impl;
  auto& m = *s.ghosts.at(iMarker);
  if (m.n == 0) return;
  if (edge.opt.dynamicGrid) throw std::runtime_error("CTurbSADevice::ApplyGhostFlux: dynamic grids have no kernel.");

  const auto geom = s.geometry.GetGeomView();
  GhostArgs a;
  a.opt = edge.opt;
  a.params = edge.params;
  a.sa = sa->setup.sa;
  a.kind = m.kind;
  a.nVertex = m.n;
  a.nPrim = m.nPrim;
  a.point = m.point.Get();
  a.normal = m.normal.Get();
  a.ghostPrim = m.prim.Get();
  a.ghostSol = m.sol.Get();
  a.scalar.solution = {s.solution.Get(), 1};
  a.flow = s.FlowView(flow);
  a.flow.primitives = flow.primitives;
  a.coord = {geom.coord, geom.coordLd};
  a.gridVel = {};
  a.residual = targets.residual;
  a.diagonal = targets.diagonal;

  if (s.nDim == 2) {
    if (sa->setup.incompressible) {
      LaunchGhost<2, CIncEulerVariable::CIndices<unsigned short>>(a);
    } else {
      LaunchGhost<2, CEulerVariable::CIndices<unsigned short>>(a);
    }
  } else {
    if (sa->setup.incompressible) {
      LaunchGhost<3, CIncEulerVariable::CIndices<unsigned short>>(a);
    } else {
      LaunchGhost<3, CEulerVariable::CIndices<unsigned short>>(a);
    }
  }
}

}  // namespace sa_gpu

#endif  // SU2_ENABLE_GEOMETRY_DEVICE
