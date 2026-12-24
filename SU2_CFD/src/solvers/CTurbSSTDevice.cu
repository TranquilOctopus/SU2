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

#include "../../include/numerics/flow/vorticity_strain.hpp"
#include "CScalarTurbDeviceImpl.cuh"

static_assert(std::is_same<su2double, double>::value, "The kernels of the device need su2double to be double.");

namespace sst_gpu {

/*! \brief The flux of SST, for the edge and ghost boundary kernels of the base class. */
struct SSTFluxModel {
  template <size_t nDim, class Indices>
  __device__ auto MakeFlux(const sf::ScalarFluxParams& params, const Indices& idx) const {
    return sgpu::CScalarFlux_SST<double, Indices, nDim, 2>(params, idx);
  }
};

namespace {

using turb_gpu::detail::BLOCK_SIZE;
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
 * Wall boundary condition.
 *============================================================================================================*/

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

/*--- One thread per domain point: CSourcePieceWise_TurbSST::ComputeResidual (the shared base model), subtracted from
 *    the residual and the diagonal as CTurbSSTSolver::Source_Residual does. The eddy viscosity is the one of the
 *    primitives of the flow, as on the host. ---*/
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
  CDeviceBuffer<double> F1, F2, CDkw;
  /*--- Per wall marker (the index of the base class): the nearest neighbour distance of its points. ---*/
  std::vector<std::unique_ptr<CDeviceBuffer<double>>> wallNearest;
};

CTurbSSTDevice::CTurbSSTDevice(const CGeometryDevice& geometry, const Setup& setup, size_t nEdge,
                               const unsigned long* node0, const unsigned long* node1, const uint32_t* edgeToLower,
                               const std::vector<ef_device::EdgeColor>& colors, const double* wallDistance,
                               bool separateReconGradient)
    : Base(geometry, setup, nEdge, node0, node1, edgeToLower, colors, wallDistance,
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
double* CTurbSSTDevice::F1() { return sst->F1.get(); }
const double* CTurbSSTDevice::F2() const { return sst->F2.get(); }
const double* CTurbSSTDevice::CrossDiffusion() const { return sst->CDkw.get(); }

void CTurbSSTDevice::UploadF1(const double* host) { sst->F1.Upload(host, impl->nPoint); }

void CTurbSSTDevice::ComputeBlending(const FlowInputs& flow) {
  auto& s = *impl;
  if (s.nPoint == 0) return;
  BlendingArgs a{static_cast<unsigned short>(s.nDim), s.nPoint, s.idx, s.solution.get(), s.gradient.get(),
                 flow.primitives.ptr, flow.primitives.ld, s.wallDist.get(), sst->setup.sigma_om2,
                 sst->setup.source.beta_star, sst->setup.source.prod_lim_const, sst->F1.get(), sst->F2.get(),
                 sst->CDkw.get()};
  BlendingKernel<<<NumBlocks(s.nPoint), BLOCK_SIZE>>>(a);
  gpuErrChk(cudaGetLastError());
  gpuErrChk(cudaDeviceSynchronize());
}

void CTurbSSTDevice::ComputeEddyViscosity(const FlowInputs& flow) {
  auto& s = *impl;
  if (s.nPoint == 0) return;
  EddyViscosityKernel<<<NumBlocks(s.nPoint), BLOCK_SIZE>>>(sst->setup.v1994, sst->setup.source.a1, s.nPoint, s.idx,
                                                           flow.primitives.ptr, flow.primitives.ld, s.solution.get(),
                                                           s.vorticity.get(), s.strain.get(), sst->F2.get(),
                                                           s.muT.get());
  gpuErrChk(cudaGetLastError());
  gpuErrChk(cudaDeviceSynchronize());
}

bool CTurbSSTDevice::ComputeEdgeResidual(const FlowInputs& flow, const EdgeInputs& edge,
                                         const ef_device::AssemblyTargets& targets, ef_device::ClearMode clear) {
  return impl->EdgeResidual(SSTFluxModel{}, "CTurbSSTDevice", flow, edge, targets, clear, sst->F1.get());
}

void CTurbSSTDevice::ComputeSourceResidual(const FlowInputs& flow, bool implicit,
                                           const ef_device::AssemblyTargets& targets) {
  auto& s = *impl;
  if (s.nPointDomain == 0) return;
  const auto geom = s.geometry.GetGeomView();
  SourceArgs a{sst->setup.source, sst->setup.v1994, sst->setup.sustaining, implicit, s.nPointDomain, s.idx,
               s.solution.get(), flow.primitives.ptr, flow.primitives.ld, s.wallDist.get(), s.strain.get(),
               sst->F1.get(), geom.volume, targets.residual, targets.diagonal};
  SourceKernel<<<NumBlocks(s.nPointDomain), BLOCK_SIZE>>>(a);
  gpuErrChk(cudaGetLastError());
  gpuErrChk(cudaDeviceSynchronize());
}

void CTurbSSTDevice::ApplyGhostFlux(size_t marker, const FlowInputs& flow, const EdgeInputs& edge,
                                    const ef_device::AssemblyTargets& targets) {
  impl->GhostFlux(SSTFluxModel{}, "CTurbSSTDevice", marker, flow, edge, targets);
}

size_t CTurbSSTDevice::AddSSTWallMarker(size_t nPoint, const unsigned long* point, const double* nearestDistance) {
  const size_t index = Base::AddWallMarker(nPoint, point);
  if (sst->wallNearest.size() <= index) sst->wallNearest.resize(index + 1);
  sst->wallNearest[index].reset(new CDeviceBuffer<double>);
  if (nPoint > 0) sst->wallNearest[index]->Upload(nearestDistance, nPoint);
  return index;
}

void CTurbSSTDevice::ApplySSTWall(size_t iMarker, const FlowInputs& flow, const ef_device::AssemblyTargets& targets,
                                  bool implicit) {
  auto& s = *impl;
  const size_t n = s.walls.at(iMarker)->n;
  if (n == 0) return;
  WallValuesKernel<<<NumBlocks(n), BLOCK_SIZE>>>(n, s.walls[iMarker]->point.get(), sst->wallNearest.at(iMarker)->get(),
                                                 s.idx, flow.primitives.ptr, flow.primitives.ld,
                                                 sst->setup.source.beta_1, s.solution.get(), s.solutionOld.get());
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
  CDeviceBuffer<double> res;
  CDeviceBuffer<su2mixedfloat> jac;
  res.Reserve(NVAR * s.nPoint);
  jac.Reserve(NVAR * NVAR * s.nPoint);
  res.Zero();
  jac.Zero();
  ef_device::AssemblyTargets targets;
  targets.residual = res.get();
  targets.diagonal = jac.get();
  ComputeSourceResidual(flow, true, targets);

  turb_gpu::DownloadArray(residual.data(), res.get(), residual.size() * sizeof(double));
  std::vector<su2mixedfloat> blocks(jacobian.size());
  turb_gpu::DownloadArray(blocks.data(), jac.get(), blocks.size() * sizeof(su2mixedfloat));
  std::copy(blocks.begin(), blocks.end(), jacobian.begin());
  for (auto& value : residual) value = 0.0 - value;
  for (auto& value : jacobian) value = 0.0 - value;
}

}  // namespace sst_gpu

#endif  // SU2_ENABLE_GEOMETRY_DEVICE
