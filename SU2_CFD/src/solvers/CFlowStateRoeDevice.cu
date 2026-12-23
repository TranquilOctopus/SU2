/*!
 * \file CFlowStateRoeDevice.cu
 * \brief Device kernels of the low dissipation Roe schemes (ROE_LOW_DISSIPATION): the vorticity and strain rate of the
 *        flow, the dissipation coefficient (FD, NTS) and the Ducros shock sensor, see CFlowStateDevice.hpp.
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

#include "CFlowStateDeviceImpl.cuh"

#ifdef SU2_ENABLE_GEOMETRY_DEVICE

#include "../../include/numerics/flow/roe_dissipation.hpp"
#include "../../include/numerics/flow/vorticity_strain.hpp"

namespace flow_gpu {
namespace {

/*--- Gradient of the velocity of one point, from the rows of the gradient of the primitives (the velocity starts at
 *    variable 1). Zero if there is no gradient yet, as on the host before the first one. ---*/
struct PointVelGrad {
  const double* row;
  unsigned nDim;
  __device__ double operator()(size_t i, size_t j) const { return row ? row[(1 + i) * nDim + j] : 0.0; }
};

__global__ void VorticityStrainRoeKernel(size_t nPoint, unsigned short nDim, const double* gradient, size_t ld,
                                         double* vorticity, double* strain) {
  const size_t iPoint = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (iPoint >= nPoint) return;
  const PointVelGrad grad{gradient ? gradient + iPoint * ld : nullptr, nDim};
  ComputeVorticityAtPoint(nDim, grad, vorticity + 3 * iPoint);
  ComputeStrainMagAtPoint(nDim, false, grad, 0.0, 0.0, strain[iPoint]);
}

struct RoeArgs {
  size_t nPoint;
  unsigned nDim, nVar, nPrim;
  unsigned laminarViscosity, eddyViscosity;
  const double* solution;
  const double* primitives;
  const double* gradient;
  size_t ld;
  const double* vorticity;
  const double* strain;
  const double* wallDistance;
  const double* maxLength;
  double constDES, invTimeScale;
  double* dissipation;
};

template <bool Nts>
__global__ void RoeCoefficientKernel(RoeArgs a) {
  const size_t iPoint = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (iPoint >= a.nPoint) return;
  /*--- The density is the first variable of the solution (CEulerVariable::GetDensity). ---*/
  const double density = a.solution[iPoint * a.nVar];
  const double muLam = a.primitives[iPoint * a.nPrim + a.laminarViscosity];
  const double muT = a.primitives[iPoint * a.nPrim + a.eddyViscosity];
  if (Nts) {
    a.dissipation[iPoint] =
        roe_dissipation::NTS_Coefficient(a.vorticity + 3 * iPoint, a.strain[iPoint], density, muLam, muT,
                                         a.maxLength[iPoint], a.constDES, a.invTimeScale);
  } else {
    const PointVelGrad grad{a.gradient ? a.gradient + iPoint * a.ld : nullptr, a.nDim};
    a.dissipation[iPoint] =
        roe_dissipation::FD_Coefficient(a.nDim, grad, density, muLam, muT, a.wallDistance[iPoint]);
  }
}

__global__ void DucrosKernel(GeomRef g, size_t nPointDomain, unsigned nDim, bool nts, const double* gradient, size_t ld,
                             const double* vorticity, double* sensor) {
  const size_t iPoint = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (iPoint >= nPointDomain) return;
  const auto begin = g.nbrOuter[iPoint], end = g.nbrOuter[iPoint + 1];

  double Ducros_i = 0.0;
  for (auto k = begin; k <= end; ++k) {
    const size_t jPoint = (k < end) ? static_cast<size_t>(g.nbrIdx[k]) : iPoint;
    const PointVelGrad grad{gradient ? gradient + jPoint * ld : nullptr, nDim};
    Ducros_i = roe_dissipation::Max(Ducros_i, roe_dissipation::Ducros(nDim, grad, vorticity + 3 * jPoint, nts));
  }
  sensor[iPoint] = Ducros_i;
}

}  // namespace

void CFlowStateDevice::EnableRoeDissipation(ENUM_ROELOWDISS kind, double constDES, double invTimeScale,
                                            const double* wallDistance, const double* maxLength) {
  auto& s = *impl;
  s.roeKind = kind;
  s.roeConstDES = constDES;
  s.roeInvTimeScale = invTimeScale;
  s.roeWallDist.Upload(wallDistance, s.nPoint);
  s.roeMaxLength.Upload(maxLength, s.nPoint);
  s.roeDissipation.Resize(s.nPoint);
  s.vorticity.Resize(3 * s.nPoint);
  s.strain.Resize(s.nPoint);
  /*--- Zero as on the host before the first evaluation. ---*/
  s.roeDissipation.Zero();
  s.vorticity.Zero();
  s.strain.Zero();
}

void CFlowStateDevice::ComputeVorticityStrain(const double* gradient, size_t ld) {
  auto& s = *impl;
  if (s.roeKind == NO_ROELOWDISS || s.nPoint == 0) return;
  VorticityStrainRoeKernel<<<Blocks(s.nPoint), BLOCK_SIZE>>>(s.nPoint, static_cast<unsigned short>(s.nDim), gradient, ld,
                                                             s.vorticity.get(), s.strain.get());
  gpuErrChk(cudaGetLastError());
}

void CFlowStateDevice::ComputeRoeDissipation(const double* solution, const double* primitives, const double* gradient,
                                             size_t ld) {
  auto& s = *impl;
  if (s.roeKind == NO_ROELOWDISS) return;
  if (s.setup.incompressible) throw std::logic_error("CFlowStateDevice: no Roe scheme for incompressible flow.");
  const bool nts = (s.roeKind == NTS || s.roeKind == NTS_DUCROS);

  if (s.nPoint > 0) {
    /*--- Columns of the compressible primitives, see CEulerVariable::CIndices. ---*/
    RoeArgs a;
    a.nPoint = s.nPoint;
    a.nDim = static_cast<unsigned>(s.nDim);
    a.nVar = static_cast<unsigned>(s.nVar);
    a.nPrim = static_cast<unsigned>(s.nPrim);
    a.laminarViscosity = static_cast<unsigned>(s.nDim + 5);
    a.eddyViscosity = static_cast<unsigned>(s.nDim + 6);
    a.solution = solution;
    a.primitives = primitives;
    a.gradient = gradient;
    a.ld = ld;
    a.vorticity = s.vorticity.get();
    a.strain = s.strain.get();
    a.wallDistance = s.roeWallDist.get();
    a.maxLength = s.roeMaxLength.get();
    a.constDES = s.roeConstDES;
    a.invTimeScale = s.roeInvTimeScale;
    a.dissipation = s.roeDissipation.get();
    if (nts) {
      RoeCoefficientKernel<true><<<Blocks(s.nPoint), BLOCK_SIZE>>>(a);
    } else {
      RoeCoefficientKernel<false><<<Blocks(s.nPoint), BLOCK_SIZE>>>(a);
    }
    gpuErrChk(cudaGetLastError());
  }

  if (s.roeKind == FD_DUCROS || s.roeKind == NTS_DUCROS) {
    if (s.nPointDomain > 0) {
      DucrosKernel<<<Blocks(s.nPointDomain), BLOCK_SIZE>>>(s.Geom(), s.nPointDomain, static_cast<unsigned>(s.nDim),
                                                           s.roeKind == NTS_DUCROS, gradient, ld, s.vorticity.get(),
                                                           s.sensor.get());
      gpuErrChk(cudaGetLastError());
    }
    gpuErrChk(cudaDeviceSynchronize());
    s.Exchange(s.sensor.get(), 1, 1);
  }
}

const double* CFlowStateDevice::RoeDissipation() const {
  return impl->roeKind == NO_ROELOWDISS ? nullptr : impl->roeDissipation.get();
}

void CFlowStateDevice::DownloadRoeDissipation(double* host) {
  auto& s = *impl;
  if (s.roeKind == NO_ROELOWDISS || s.nPoint == 0) return;
  gpuErrChk(cudaMemcpy(host, s.roeDissipation.get(), s.nPoint * sizeof(double), cudaMemcpyDeviceToHost));
}

}  // namespace flow_gpu

#endif  // SU2_ENABLE_GEOMETRY_DEVICE
