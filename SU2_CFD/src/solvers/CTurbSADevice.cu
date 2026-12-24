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

#include "../../include/numerics/flow/vorticity_strain.hpp"
#include "../../include/numerics/turbulent/turb_sa_eddy_viscosity.hpp"
#include "../../include/numerics/turbulent/turb_sources.hpp"
#include "CScalarTurbDeviceImpl.cuh"

static_assert(std::is_same<su2double, double>::value, "The kernels of the device need su2double to be double.");

namespace sa_gpu {

/*! \brief The flux of SA, for the edge and ghost boundary kernels of the base class. */
struct SAFluxModel {
  sgpu::SAEdgeParams sa;
  template <size_t nDim, class Indices>
  __device__ auto MakeFlux(const sf::ScalarFluxParams& params, const Indices& idx) const {
    return sgpu::CScalarFlux_SA<double, Indices, nDim, 1>(params, idx, sa);
  }
};

namespace {

using turb_gpu::detail::BLOCK_SIZE;
using turb_gpu::detail::NumBlocks;
using turb_gpu::detail::PrimIdx;
using turb_gpu::detail::VelGrad;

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
  CDeviceBuffer<double> sourceDist, roughness;
  bool des = false;
  sa_des::Params desParams;
  CDeviceBuffer<double> maxLength, lengthScale, lesMode, prevLengthScale, prevLesMode, vortexTilting, zeroRoughness;
};

CTurbSADevice::CTurbSADevice(const CGeometryDevice& geometry, const Setup& setup, size_t nEdge,
                             const unsigned long* node0, const unsigned long* node1, const uint32_t* edgeToLower,
                             const std::vector<ef_device::EdgeColor>& colors, const double* wallDistance,
                             const double* roughness, bool separateReconGradient)
    : Base(geometry, setup, nEdge, node0, node1, edgeToLower, colors, wallDistance,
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
  gpuErrChk(cudaMemcpy(sa->prevLengthScale.get(), sa->lengthScale.get(), bytes, cudaMemcpyDeviceToDevice));
  gpuErrChk(cudaMemcpy(sa->prevLesMode.get(), sa->lesMode.get(), bytes, cudaMemcpyDeviceToDevice));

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
  a.vorticity = s.vorticity.get();
  a.muT = s.muT.get();
  a.wallDistance = s.wallDist.get();
  a.maxLength = sa->maxLength.get();
  a.nbrOuter = geom.nbrOuter;
  a.nbrIdx = geom.nbrIdx;
  a.coord = geom.coord;
  a.coordLd = geom.coordLd;
  a.vortexTilting = sa->vortexTilting.get();
  a.lengthScale = sa->lengthScale.get();
  a.lesMode = sa->lesMode.get();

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
  s.geometry.GetHalo().Exchange(sa->lengthScale.get(), 1, 1);
}

void CTurbSADevice::DownloadPreviousDES(double* lengthScale, double* lesMode) {
  DownloadArray(lengthScale, sa->prevLengthScale.get(), impl->nPoint * sizeof(double));
  DownloadArray(lesMode, sa->prevLesMode.get(), impl->nPoint * sizeof(double));
}

void CTurbSADevice::UploadEddyViscosity(const double* host) { impl->muT.Upload(host, impl->nPoint); }

const double* CTurbSADevice::LengthScale() const { return sa->lengthScale.get(); }
const double* CTurbSADevice::LESMode() const { return sa->lesMode.get(); }
const double* CTurbSADevice::VortexTilting() const { return sa->vortexTilting.get(); }

const Setup& CTurbSADevice::GetSetup() const { return sa->setup; }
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
  return impl->EdgeResidual(SAFluxModel{sa->setup.sa}, "CTurbSADevice", flow, edge, targets, clear);
}

void CTurbSADevice::ComputeSourceResidual(const FlowInputs& flow, bool implicit,
                                          const ef_device::AssemblyTargets& targets) {
  auto& s = *impl;
  if (s.nPointDomain == 0) return;
  const auto geom = s.geometry.GetGeomView();
  SourceArgs a{static_cast<unsigned short>(s.nDim), sa->setup.rotation, implicit, s.nPointDomain, s.idx,
               s.solution.get(), flow.primitives.ptr, flow.primitives.ld, flow.gradPrim.ptr, flow.gradPrim.ld,
               sa->sourceDist.get(), sa->roughness.get(), s.strain.get(), s.vorticity.get(), s.gradient.get(),
               geom.volume, targets.residual, targets.diagonal};
  /*--- Hybrid RANS/LES: the length scale is the distance, and the host does not set a roughness. ---*/
  if (sa->des) {
    a.dist = sa->lengthScale.get();
    a.roughness = sa->zeroRoughness.get();
  }
  if (sa->setup.ft2) {
    DispatchSource<detail::ft2::Nonzero>(sa->setup.variant, a);
  } else {
    DispatchSource<detail::ft2::Zero>(sa->setup.variant, a);
  }
  gpuErrChk(cudaDeviceSynchronize());
}

void CTurbSADevice::ComputeEddyViscosity(const FlowInputs& flow) {
  auto& s = *impl;
  if (s.nPoint == 0) return;
  EddyViscosityKernel<<<NumBlocks(s.nPoint), BLOCK_SIZE>>>(sa->setup.sa.negativeSA, s.nPoint, s.idx,
                                                           flow.primitives.ptr, flow.primitives.ld, s.solution.get(),
                                                           sa->roughness.get(), s.wallDist.get(), s.muT.get());
  gpuErrChk(cudaGetLastError());
  gpuErrChk(cudaDeviceSynchronize());
}

void CTurbSADevice::ApplyGhostFlux(size_t marker, const FlowInputs& flow, const EdgeInputs& edge,
                                   const ef_device::AssemblyTargets& targets) {
  impl->GhostFlux(SAFluxModel{sa->setup.sa}, "CTurbSADevice", marker, flow, edge, targets);
}

}  // namespace sa_gpu

#endif  // SU2_ENABLE_GEOMETRY_DEVICE
