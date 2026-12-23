/*!
 * \file CScalarTurbDevice.cu
 * \brief Model independent device kernels and state of the turbulence models on the finest grid, see
 *        CScalarTurbDevice.hpp.
 * \note The kernels are the ones that CTurbSADevice had before the model independent part was moved here (nVar = 1), with
 *       the loops over the equations added: for one equation the operations and their order are the same, so the SA
 *       model is unchanged bit by bit.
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

#include "CScalarTurbDeviceImpl.cuh"

#ifdef SU2_ENABLE_GEOMETRY_DEVICE

#include <limits>
#include <stdexcept>
#include <type_traits>

#include "../../../Common/include/toolboxes/CStartupProfile.hpp"
#include "../../include/numerics/flow/vorticity_strain.hpp"
#include "../../include/variables/CEulerVariable.hpp"
#include "../../include/variables/CIncEulerVariable.hpp"

static_assert(std::is_same<su2double, double>::value, "The kernels of the device need su2double to be double.");

namespace turb_gpu {
namespace {

using detail::BLOCK_SIZE;
using detail::NumBlocks;
using detail::REDUCE_BLOCK;
using detail::REDUCE_GRID;
constexpr unsigned long NO_POINT = ~0ul;

/*============================================================================================================
 * Vorticity and strain rate.
 *============================================================================================================*/

struct VorticityArgs {
  unsigned short nDim;
  bool axisymmetric;
  size_t nPoint;
  const double* gradPrim;
  size_t gradLd;
  detail::PrimIdx idx;
  const double* prim;
  size_t primLd;
  const double* coord;
  size_t coordLd;
  double* vorticity;
  double* strain;
};

__global__ void VorticityStrainKernel(VorticityArgs a) {
  const size_t iPoint = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (iPoint >= a.nPoint) return;

  const detail::VelGrad grad{a.gradPrim + iPoint * a.gradLd + static_cast<size_t>(a.idx.velocity) * a.nDim, a.nDim};
  ComputeVorticityAtPoint(a.nDim, grad, a.vorticity + 3 * iPoint);

  const double vy = a.prim[iPoint * a.primLd + a.idx.velocity + 1];
  const double y = a.coord[iPoint * a.coordLd + 1];
  ComputeStrainMagAtPoint(a.nDim, a.axisymmetric, grad, vy, y, a.strain[iPoint]);
}

/*============================================================================================================
 * Time step, Vol/dt.
 *============================================================================================================*/

__global__ void TimeStepKernel(size_t nPointDomain, const double* cflTurb, const double* cflFlow,
                               const double* flowDt, double* dt) {
  const size_t iPoint = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (iPoint >= nPointDomain) return;
  dt[iPoint] = cflTurb[iPoint] / cflFlow[iPoint] * flowDt[iPoint];
}

template <unsigned nVar>
__global__ void VolumeOverDtKernel(size_t nPointDomain, const double* dt, const double* volume,
                                   const double* periodicVolume, su2mixedfloat* diagonal, double* residual) {
  const size_t iPoint = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (iPoint >= nPointDomain) return;
  su2mixedfloat* block = diagonal + iPoint * nVar * nVar;
  if (dt[iPoint] != 0.0) {
    const double vol = volume[iPoint] + periodicVolume[iPoint];
    for (unsigned v = 0; v < nVar; ++v) block[v * (nVar + 1)] += static_cast<su2mixedfloat>(vol / dt[iPoint]);
  } else {
    /*--- CSysMatrix::SetVal2Diag: the block is cleared, then its diagonal is one. ---*/
    for (unsigned k = 0; k < nVar * nVar; ++k) block[k] = 0.0;
    for (unsigned v = 0; v < nVar; ++v) block[v * (nVar + 1)] += 1.0;
    for (unsigned v = 0; v < nVar; ++v) residual[iPoint * nVar + v] = 0.0;
  }
}

/*--- CScalarSolver::SetResidual_DualTime on a static mesh. The densities are one for the variables that are not
 *    conservative (null arrays). ---*/
template <unsigned nVar>
__global__ void DualTimeKernel(size_t nPointDomain, DualTimeInputs in, bool secondOrder, const double* volume,
                               const double* solution, const double* solutionN, const double* solutionN1,
                               double* residual, su2mixedfloat* diagonal) {
  const size_t iPoint = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (iPoint >= nPointDomain) return;
  double rhoN1 = 1.0, rhoN = 1.0, rho = 1.0;
  if (in.density != nullptr) {
    rho = in.density[iPoint * in.densityStride];
    rhoN = in.densityN[iPoint * in.historyStride];
    if (secondOrder) rhoN1 = in.densityN1[iPoint * in.historyStride];
  }
  const double vol = volume[iPoint], dt = in.timeStep;
  for (unsigned v = 0; v < nVar; ++v) {
    const size_t k = iPoint * nVar + v;
    double term;
    if (secondOrder) {
      term = (3.0 * rho * solution[k] - 4.0 * rhoN * solutionN[k] + 1.0 * rhoN1 * solutionN1[k]) * vol / (2.0 * dt);
      if (in.boundedScalar) term -= solution[k] * (3.0 * rho - 4.0 * rhoN + 1.0 * rhoN1) * vol / (2.0 * dt);
    } else {
      term = (rho * solution[k] - rhoN * solutionN[k]) * vol / dt;
      if (in.boundedScalar) term -= solution[k] * (rho - rhoN) * vol / dt;
    }
    residual[k] += term;
  }
  if (diagonal == nullptr) return;
  const double delta = secondOrder ? (vol * 3.0) / (2.0 * dt) : vol / dt;
  for (unsigned v = 0; v < nVar; ++v) {
    diagonal[iPoint * nVar * nVar + v * (nVar + 1)] += static_cast<su2mixedfloat>(delta);
  }
}

/*============================================================================================================
 * Strong wall condition.
 *============================================================================================================*/

struct WallArgs {
  size_t nPoint;
  const unsigned long* point;
  bool implicit, zeroOldSolution;
  double* solutionOld;
  double* residual;
  su2mixedfloat* diagonal;
  su2mixedfloat* lower;
  su2mixedfloat* upper;
  const CGeometryDevice::PointIdx* nbrOuter;
  const CGeometryDevice::EdgeIdx* edgeIdx;
  const unsigned long* node0;
  const uint32_t* edgeToLower;
};

/*
 * The strong condition of a smooth wall: the residual is zero (and the old solution, if asked), and the rows of the
 * matrix are deleted (CSysMatrix::DeleteValsRowi of every variable: the diagonal block is the identity, the blocks of the
 * row of L and U are zero). The U block of an edge is in the row of its first point, the L block in the row of its second
 * one.
 */
template <unsigned nVar>
__global__ void WallKernel(WallArgs a) {
  const size_t k = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (k >= a.nPoint) return;
  const unsigned long p = a.point[k];
  if (a.zeroOldSolution) {
    for (unsigned v = 0; v < nVar; ++v) a.solutionOld[p * nVar + v] = 0.0;
  }
  for (unsigned v = 0; v < nVar; ++v) a.residual[p * nVar + v] = 0.0;
  if (!a.implicit) return;
  for (unsigned i = 0; i < nVar * nVar; ++i) a.diagonal[p * nVar * nVar + i] = (i % (nVar + 1) == 0) ? 1.0 : 0.0;
  for (auto m = a.nbrOuter[p]; m < a.nbrOuter[p + 1]; ++m) {
    const unsigned long edge = a.edgeIdx[m];
    su2mixedfloat* block = (a.node0[edge] == p) ? a.upper + edge * nVar * nVar : a.lower + a.edgeToLower[edge] * nVar * nVar;
    for (unsigned i = 0; i < nVar * nVar; ++i) block[i] = 0.0;
  }
}

/*============================================================================================================
 * System, norms and update.
 *============================================================================================================*/

/*--- Right hand side -(residual), zero initial guess, Vol/dt in the diagonal, and the norm of the right hand side of
 *    the domain points of every equation, in the order of a thread (grid-stride loop) and a fixed tree. The halo rows
 *    are zero. ---*/
template <unsigned nVar>
__global__ void PrepareSystemKernel(size_t nPoint, size_t nPointDomain, const double* dt, const double* volume,
                                    const double* periodicVolume, su2mixedfloat* diagonal, double* residual,
                                    double* increment, double* partialSum, double* partialMax,
                                    unsigned long* partialIdx) {
  __shared__ double sSum[nVar][REDUCE_BLOCK];
  __shared__ double sMax[nVar][REDUCE_BLOCK];
  __shared__ unsigned long sIdx[nVar][REDUCE_BLOCK];

  double sum[nVar], mx[nVar];
  unsigned long idx[nVar];
  for (unsigned v = 0; v < nVar; ++v) {
    sum[v] = 0.0;
    mx[v] = 0.0;
    idx[v] = NO_POINT;
  }

  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < nPoint;
       i += static_cast<size_t>(gridDim.x) * blockDim.x) {
    if (i >= nPointDomain) {
      for (unsigned v = 0; v < nVar; ++v) {
        residual[i * nVar + v] = 0.0;
        increment[i * nVar + v] = 0.0;
      }
      continue;
    }
    su2mixedfloat* block = diagonal + i * nVar * nVar;
    if (dt[i] != 0.0) {
      for (unsigned v = 0; v < nVar; ++v) {
        block[v * (nVar + 1)] += static_cast<su2mixedfloat>((volume[i] + periodicVolume[i]) / dt[i]);
      }
    } else {
      for (unsigned k = 0; k < nVar * nVar; ++k) block[k] = 0.0;
      for (unsigned v = 0; v < nVar; ++v) block[v * (nVar + 1)] += 1.0;
      for (unsigned v = 0; v < nVar; ++v) residual[i * nVar + v] = 0.0;
    }
    for (unsigned v = 0; v < nVar; ++v) {
      const double rhs = -residual[i * nVar + v];
      residual[i * nVar + v] = rhs;
      increment[i * nVar + v] = 0.0;
      const double a = fabs(rhs);
      sum[v] += a * a;
      if (a > mx[v]) {
        mx[v] = a;
        idx[v] = i;
      }
    }
  }

  for (unsigned v = 0; v < nVar; ++v) {
    sSum[v][threadIdx.x] = sum[v];
    sMax[v][threadIdx.x] = mx[v];
    sIdx[v][threadIdx.x] = idx[v];
  }
  __syncthreads();
  for (int s = REDUCE_BLOCK / 2; s > 0; s >>= 1) {
    if (threadIdx.x < s) {
      for (unsigned v = 0; v < nVar; ++v) {
        sSum[v][threadIdx.x] += sSum[v][threadIdx.x + s];
        const double mo = sMax[v][threadIdx.x + s], mm = sMax[v][threadIdx.x];
        const unsigned long io = sIdx[v][threadIdx.x + s], im = sIdx[v][threadIdx.x];
        if (mo > mm || (mo == mm && io < im)) {
          sMax[v][threadIdx.x] = mo;
          sIdx[v][threadIdx.x] = io;
        }
      }
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    for (unsigned v = 0; v < nVar; ++v) {
      partialSum[v * REDUCE_GRID + blockIdx.x] = sSum[v][0];
      partialMax[v * REDUCE_GRID + blockIdx.x] = sMax[v][0];
      partialIdx[v * REDUCE_GRID + blockIdx.x] = sIdx[v][0];
    }
  }
}

/*--- The solution rows of a list of points, compact. ---*/
template <unsigned nVar>
__global__ void GatherRowsKernel(size_t n, const unsigned long* point, const double* solution, double* rows) {
  const size_t k = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (k >= n) return;
  for (unsigned v = 0; v < nVar; ++v) rows[k * nVar + v] = solution[point[k] * nVar + v];
}

template <unsigned nVar>
struct Limits {
  double lower[nVar], upper[nVar];
};

/*--- CTurbSolver::ComputeUnderRelaxationFactorHelper and CScalarSolver::CompleteImplicitIteration: the factor of a point
 *    from the ratio of the increment to the current solution (times the density for a conservative variable, then the
 *    minimum over the equations), then the clipped update of the solution from the old one. ---*/
template <unsigned nVar, bool Conservative>
__global__ void UpdateKernel(size_t nPointDomain, bool underRelaxation, double allowableRatio, double eps,
                             Limits<nVar> limits, const double* density, double* solution, const double* solutionOld,
                             const double* increment, double* relaxation, size_t densityStride) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= nPointDomain) return;

  double rho = 1.0;
  if (Conservative) rho = density[i * densityStride];

  double relax = 1.0;
  if (underRelaxation) {
    for (unsigned v = 0; v < nVar; ++v) {
      double current = solution[i * nVar + v];
      if (Conservative) current *= rho;
      const double ratio = fabs(increment[i * nVar + v] / (current + eps));
      if (ratio > allowableRatio) relax = fmin(allowableRatio / ratio, relax);
    }
    if (relax < 1e-10) relax = 0.0;
    relaxation[i] = relax;
  }

  for (unsigned v = 0; v < nVar; ++v) {
    const double du = increment[i * nVar + v];
    double value;
    if (Conservative) {
      value = (solutionOld[i * nVar + v] * rho + relax * du) / rho;
    } else {
      value = (solutionOld[i * nVar + v] * 1.0 + relax * du) / 1.0;
    }
    solution[i * nVar + v] = fmin(fmax(value, limits.lower[v]), limits.upper[v]);
  }
}

}  // namespace

void DownloadArray(void* host, const void* device, size_t bytes) {
  if (bytes > 0) gpuErrChk(cudaMemcpy(host, device, bytes, cudaMemcpyDeviceToHost));
}

/*============================================================================================================
 * The class.
 *============================================================================================================*/

template <unsigned nVar>
CScalarTurbDevice<nVar>::CScalarTurbDevice(const CGeometryDevice& geometry, const BaseParams& params, size_t nEdge,
                                           const unsigned long* node0, const unsigned long* node1,
                                           const uint32_t* edgeToLower,
                                           const std::vector<ef_device::EdgeColor>& colors, const double* wallDistance,
                                           bool separateReconGradient)
    : impl(new Impl(geometry, params)) {
  auto& s = *impl;
  if (params.nDim != 2 && params.nDim != 3) throw std::runtime_error("CScalarTurbDevice: only 2D and 3D are supported.");
  s.nPoint = geometry.GetnPoint();
  s.nPointDomain = geometry.GetnPointDomain();
  s.nEdge = nEdge;
  s.nDim = params.nDim;
  s.separateRecon = separateReconGradient;
  s.idx = params.incompressible ? detail::MakePrimIdx<CIncEulerVariable::CIndices<unsigned short>>(params.nDim)
                                : detail::MakePrimIdx<CEulerVariable::CIndices<unsigned short>>(params.nDim);

  /*--- Maps and colours, once: the colouring of the flow kernel. ---*/
  StartupProfile::Mark("Turbulence device: begin");
  auto coloring = ef_device::BuildEdgeColoring(s.nPoint, nEdge, node0, node1, colors);
  StartupProfile::Mark("Turbulence device: colouring");
  s.rebuilt = coloring.rebuilt;
  s.colorBegin = std::move(coloring.begin);
  s.node0.Upload(node0, nEdge);
  s.node1.Upload(node1, nEdge);
  s.edgeToLower.Upload(edgeToLower, nEdge);
  s.colorEdges.Upload(coloring.edges.data(), coloring.edges.size());

  s.wallDist.Upload(wallDistance, s.nPoint);

  /*--- State and results. ---*/
  s.solution.Reserve(s.nPoint * nVar);
  s.gradient.Reserve(s.nPoint * nVar * s.nDim);
  if (separateReconGradient) s.gradRecon.Reserve(s.nPoint * nVar * s.nDim);
  s.limiter.Reserve(s.nPoint * nVar);
  s.vorticity.Reserve(3 * s.nPoint);
  s.strain.Reserve(s.nPoint);
  s.muT.Reserve(s.nPoint);
  s.dt.Reserve(s.nPoint);
  s.cflTurb.Reserve(s.nPoint);
  s.cflFlow.Reserve(s.nPoint);
  s.solutionOld.Reserve(s.nPoint * nVar);
  s.underRelax.Reserve(s.nPoint);
  s.partialSum.Reserve(nVar * REDUCE_GRID);
  s.partialMax.Reserve(nVar * REDUCE_GRID);
  s.partialIdx.Reserve(nVar * REDUCE_GRID);
  for (auto* buffer : {&s.solution, &s.gradient, &s.gradRecon, &s.limiter, &s.vorticity, &s.strain, &s.muT, &s.dt,
                       &s.cflTurb, &s.cflFlow, &s.solutionOld}) {
    buffer->Zero();
  }
  /*--- 1 as on the host, it stays so without under-relaxation (negative SA), the CFL adaption reads it. ---*/
  const std::vector<double> ones(s.nPoint, 1.0);
  s.underRelax.Upload(ones.data(), s.nPoint);

  gpuErrChk(cudaEventCreate(&s.evStart));
  gpuErrChk(cudaEventCreate(&s.evStop));
}

template <unsigned nVar>
CScalarTurbDevice<nVar>::~CScalarTurbDevice() = default;

template <unsigned nVar>
const BaseParams& CScalarTurbDevice<nVar>::GetBaseParams() const {
  return impl->params;
}
template <unsigned nVar>
size_t CScalarTurbDevice<nVar>::NumColors() const {
  return impl->colorBegin.size() - 1;
}
template <unsigned nVar>
bool CScalarTurbDevice<nVar>::ColoringRebuilt() const {
  return impl->rebuilt;
}

template <unsigned nVar>
double* CScalarTurbDevice<nVar>::Solution() {
  return impl->solution.Get();
}
template <unsigned nVar>
double* CScalarTurbDevice<nVar>::Gradient() {
  return impl->gradient.Get();
}
template <unsigned nVar>
double* CScalarTurbDevice<nVar>::GradRecon() {
  return impl->separateRecon ? impl->gradRecon.Get() : impl->gradient.Get();
}
template <unsigned nVar>
double* CScalarTurbDevice<nVar>::Limiter() {
  return impl->limiter.Get();
}
template <unsigned nVar>
const double* CScalarTurbDevice<nVar>::Vorticity() const {
  return impl->vorticity.Get();
}
template <unsigned nVar>
const double* CScalarTurbDevice<nVar>::StrainMag() const {
  return impl->strain.Get();
}
template <unsigned nVar>
const double* CScalarTurbDevice<nVar>::EddyViscosity() const {
  return impl->muT.Get();
}
template <unsigned nVar>
const double* CScalarTurbDevice<nVar>::DeltaTime() const {
  return impl->dt.Get();
}
template <unsigned nVar>
const double* CScalarTurbDevice<nVar>::WallDistance() const {
  return impl->wallDist.Get();
}

template <unsigned nVar>
void CScalarTurbDevice<nVar>::UploadSolution(const double* host) {
  impl->solution.Upload(host, impl->nPoint * nVar);
  impl->counters.solutionUp += impl->nPoint * nVar * sizeof(double);
}

template <unsigned nVar>
void CScalarTurbDevice<nVar>::DownloadSolution(double* host) {
  DownloadArray(host, impl->solution.Get(), impl->nPoint * nVar * sizeof(double));
  impl->counters.solutionDown += impl->nPoint * nVar * sizeof(double);
  impl->bytesDown += impl->nPoint * nVar * sizeof(double);
}

template <unsigned nVar>
void CScalarTurbDevice<nVar>::DownloadEddyViscosity(double* host) {
  DownloadArray(host, impl->muT.Get(), impl->nPoint * sizeof(double));
  impl->counters.eddyViscosityDown += impl->nPoint * sizeof(double);
  impl->bytesDown += impl->nPoint * sizeof(double);
}

template <unsigned nVar>
void CScalarTurbDevice<nVar>::DownloadVorticityStrain(double* vorticity, double* strain) {
  DownloadArray(vorticity, impl->vorticity.Get(), 3 * impl->nPoint * sizeof(double));
  DownloadArray(strain, impl->strain.Get(), impl->nPoint * sizeof(double));
  impl->counters.vorticityDown += 4 * impl->nPoint * sizeof(double);
  impl->bytesDown += 4 * impl->nPoint * sizeof(double);
}

template <unsigned nVar>
double* CScalarTurbDevice<nVar>::SolutionOld() {
  return impl->solutionOld.Get();
}

template <unsigned nVar>
void CScalarTurbDevice<nVar>::SetOldSolution() {
  gpuErrChk(cudaMemcpy(impl->solutionOld.Get(), impl->solution.Get(), impl->nPoint * nVar * sizeof(double),
                       cudaMemcpyDeviceToDevice));
}

template <unsigned nVar>
void CScalarTurbDevice<nVar>::SetLocalCFL(const double* turb, const double* flow) {
  auto& s = *impl;
  const size_t bytes = s.nPoint * sizeof(double);
  auto sync = [&](detail::DevBuf<double>& dev, std::vector<double>& shadow, const double* host) {
    if (shadow.size() == s.nPoint && std::memcmp(shadow.data(), host, bytes) == 0) return;
    dev.Upload(host, s.nPoint);
    shadow.assign(host, host + s.nPoint);
    s.counters.cflUp += bytes;
  };
  sync(s.cflTurb, s.shadowCflTurb, turb);
  sync(s.cflFlow, s.shadowCflFlow, flow);
}

template <unsigned nVar>
double* CScalarTurbDevice<nVar>::LocalCFLData() {
  return impl->cflTurb.Get();
}

template <unsigned nVar>
double* CScalarTurbDevice<nVar>::FlowLocalCFLData() {
  return impl->cflFlow.Get();
}

template <unsigned nVar>
void CScalarTurbDevice<nVar>::DownloadLocalCFL(double* host) {
  auto& s = *impl;
  DownloadArray(host, s.cflTurb.Get(), s.nPoint * sizeof(double));
  s.shadowCflTurb.assign(host, host + s.nPoint);
  s.counters.cflDown += s.nPoint * sizeof(double);
}

template <unsigned nVar>
void CScalarTurbDevice<nVar>::DownloadDeltaTime(double* host) {
  DownloadArray(host, impl->dt.Get(), impl->nPointDomain * sizeof(double));
  impl->counters.deltaTimeDown += impl->nPointDomain * sizeof(double);
  impl->bytesDown += impl->nPointDomain * sizeof(double);
}

template <unsigned nVar>
const double* CScalarTurbDevice<nVar>::Stage(Slot slot, const double* host, size_t n) {
  impl->counters.stagedUp += n * sizeof(double);
  return impl->staging[static_cast<size_t>(slot)].Upload(host, n);
}

template <unsigned nVar>
const TransferCounters& CScalarTurbDevice<nVar>::Transfers() const {
  return impl->counters;
}
template <unsigned nVar>
double* CScalarTurbDevice<nVar>::EddyViscosityData() {
  return impl->muT.Get();
}
template <unsigned nVar>
const double* CScalarTurbDevice<nVar>::UnderRelaxation() const {
  return impl->underRelax.Get();
}

template <unsigned nVar>
void CScalarTurbDevice<nVar>::SetTiming(bool on) {
  impl->timing = on;
}
template <unsigned nVar>
const KernelTimes& CScalarTurbDevice<nVar>::Times() const {
  return impl->times;
}
template <unsigned nVar>
size_t CScalarTurbDevice<nVar>::BytesUploaded() const {
  return impl->BytesUp();
}
template <unsigned nVar>
size_t CScalarTurbDevice<nVar>::BytesDownloaded() const {
  return impl->bytesDown;
}

template <unsigned nVar>
void CScalarTurbDevice<nVar>::ComputeVorticityStrain(const FlowInputs& flow) {
  auto& s = *impl;
  if (s.nPoint == 0) return;
  const auto geom = s.geometry.GetGeomView();
  VorticityArgs a{static_cast<unsigned short>(s.nDim), s.params.axisymmetric, s.nPoint, flow.gradPrim.ptr,
                  flow.gradPrim.ld, s.idx, flow.primitives.ptr, flow.primitives.ld, geom.coord, geom.coordLd,
                  s.vorticity.Get(), s.strain.Get()};
  s.Timed(s.times.vorticityStrain, [&] {
    VorticityStrainKernel<<<NumBlocks(s.nPoint), BLOCK_SIZE>>>(a);
    gpuErrChk(cudaGetLastError());
    gpuErrChk(cudaDeviceSynchronize());
  });
}

template <unsigned nVar>
void CScalarTurbDevice<nVar>::ComputeTimeStep(const FlowInputs& flow) {
  auto& s = *impl;
  if (s.nPointDomain == 0) return;
  s.Timed(s.times.timeStep, [&] {
    TimeStepKernel<<<NumBlocks(s.nPointDomain), BLOCK_SIZE>>>(s.nPointDomain, s.cflTurb.Get(), s.cflFlow.Get(),
                                                              flow.deltaTime, s.dt.Get());
    gpuErrChk(cudaGetLastError());
    gpuErrChk(cudaDeviceSynchronize());
  });
}

template <unsigned nVar>
void CScalarTurbDevice<nVar>::AddVolumeOverTimeStep(su2mixedfloat* diagonal, double* residual) {
  auto& s = *impl;
  if (s.nPointDomain == 0) return;
  const auto geom = s.geometry.GetGeomView();
  s.Timed(s.times.diagonal, [&] {
    VolumeOverDtKernel<nVar><<<NumBlocks(s.nPointDomain), BLOCK_SIZE>>>(s.nPointDomain, s.dt.Get(), geom.volume,
                                                                        geom.periodicVolume, diagonal, residual);
    gpuErrChk(cudaGetLastError());
    gpuErrChk(cudaDeviceSynchronize());
  });
}

template <unsigned nVar>
void CScalarTurbDevice<nVar>::TimeLevelsModifiedOnHost() {
  auto& s = *impl;
  PreviousSolutionsModifiedOnHost();
  const std::vector<double> ones(s.nPoint, 1.0);
  s.underRelax.Upload(ones.data(), s.nPoint);
}

template <unsigned nVar>
void CScalarTurbDevice<nVar>::PreviousSolutionsModifiedOnHost() {
  impl->timeLevelsCurrent = false;
}

template <unsigned nVar>
void CScalarTurbDevice<nVar>::LocalCFLModifiedOnHost() {
  impl->shadowCflTurb.clear();
  impl->shadowCflFlow.clear();
}

template <unsigned nVar>
bool CScalarTurbDevice<nVar>::TimeLevelsCurrent() const {
  return impl->timeLevelsCurrent;
}

template <unsigned nVar>
void CScalarTurbDevice<nVar>::UploadTimeLevels(const double* solutionN, const double* solutionN1) {
  auto& s = *impl;
  s.solutionTimeN.Upload(solutionN, s.nPoint * nVar);
  s.secondOrder = (solutionN1 != nullptr);
  if (s.secondOrder) s.solutionTimeN1.Upload(solutionN1, s.nPoint * nVar);
  s.counters.solutionUp += (s.secondOrder ? 2 : 1) * s.nPoint * nVar * sizeof(double);
  s.timeLevelsCurrent = true;
}

template <unsigned nVar>
void CScalarTurbDevice<nVar>::AddDualTimeSource(const DualTimeInputs& inputs,
                                                const ef_device::AssemblyTargets& targets) {
  auto& s = *impl;
  if (!s.timeLevelsCurrent) throw std::logic_error("CScalarTurbDevice: the time levels were not uploaded.");
  if (s.nPointDomain == 0) return;
  DualTimeKernel<nVar><<<NumBlocks(s.nPointDomain), BLOCK_SIZE>>>(
      s.nPointDomain, inputs, s.secondOrder, s.geometry.GetGeomView().volume, s.solution.Get(), s.solutionTimeN.Get(),
      s.solutionTimeN1.Get(), targets.residual, targets.diagonal);
  gpuErrChk(cudaGetLastError());
}

template <unsigned nVar>
size_t CScalarTurbDevice<nVar>::AddGhostMarker(GhostKind kind, size_t nVertex, const unsigned long* point,
                                               const double* outwardNormal, size_t nPrim,
                                               const double* constantSolution) {
  auto& s = *impl;
  auto marker = std::make_unique<typename Impl::GhostMarker>();
  marker->kind = kind;
  marker->n = nVertex;
  marker->nPrim = nPrim;
  if (nVertex > 0) {
    marker->point.Upload(point, nVertex);
    marker->normal.Upload(outwardNormal, nVertex * s.nDim);
    marker->prim.Reserve(nVertex * nPrim);
    marker->prim.Zero();
    marker->sol.Reserve(nVertex * nVar);
    marker->sol.Zero();
    if (kind == GhostKind::FAR_FIELD) {
      std::vector<double> value(nVertex * nVar);
      for (size_t k = 0; k < nVertex; ++k) {
        for (unsigned v = 0; v < nVar; ++v) value[k * nVar + v] = constantSolution[v];
      }
      marker->sol.Upload(value.data(), nVertex * nVar);
    }
  }
  s.ghosts.push_back(std::move(marker));
  return s.ghosts.size() - 1;
}

template <unsigned nVar>
void CScalarTurbDevice<nVar>::SetGhostState(size_t iMarker, const double* primitives, const double* solution) {
  auto& s = *impl;
  auto& m = *s.ghosts.at(iMarker);
  if (m.n == 0) return;
  auto sync = [&](detail::DevBuf<double>& dev, std::vector<double>& shadow, const double* host, size_t n) {
    if (shadow.size() == n && std::memcmp(shadow.data(), host, n * sizeof(double)) == 0) return;
    dev.Upload(host, n);
    shadow.assign(host, host + n);
    s.counters.boundaryUp += n * sizeof(double);
  };
  sync(m.prim, m.shadowPrim, primitives, m.n * m.nPrim);
  if (m.kind == GhostKind::INLET && solution != nullptr) sync(m.sol, m.shadowSol, solution, m.n * nVar);
}

template <unsigned nVar>
size_t CScalarTurbDevice<nVar>::AddWallMarker(size_t nPoint, const unsigned long* point) {
  auto marker = std::make_unique<typename Impl::WallMarker>();
  marker->n = nPoint;
  if (nPoint > 0) marker->point.Upload(point, nPoint);
  impl->walls.push_back(std::move(marker));
  return impl->walls.size() - 1;
}

template <unsigned nVar>
void CScalarTurbDevice<nVar>::ApplyWall(size_t iMarker, const ef_device::AssemblyTargets& targets, bool implicit,
                                        bool zeroOldSolution) {
  auto& s = *impl;
  auto& m = *s.walls.at(iMarker);
  if (m.n == 0) return;
  if (implicit && (targets.diagonal == nullptr || targets.lower == nullptr || targets.upper == nullptr)) {
    throw std::runtime_error("CScalarTurbDevice::ApplyWall: a block array of the matrix is missing.");
  }
  const auto geom = s.geometry.GetGeomView();
  WallArgs a{m.n,
             m.point.Get(),
             implicit,
             zeroOldSolution,
             s.solutionOld.Get(),
             targets.residual,
             targets.diagonal,
             targets.lower,
             targets.upper,
             geom.nbrOuter,
             geom.edgeIdx,
             s.node0.Get(),
             s.edgeToLower.Get()};
  WallKernel<nVar><<<NumBlocks(m.n), BLOCK_SIZE>>>(a);
  gpuErrChk(cudaGetLastError());
}

template <unsigned nVar>
std::array<ResidualNorm, nVar> CScalarTurbDevice<nVar>::PrepareImplicitSystem(su2mixedfloat* diagonal, double* residual,
                                                                              double* increment) {
  auto& s = *impl;
  const auto geom = s.geometry.GetGeomView();
  PrepareSystemKernel<nVar><<<REDUCE_GRID, REDUCE_BLOCK>>>(s.nPoint, s.nPointDomain, s.dt.Get(), geom.volume,
                                                           geom.periodicVolume, diagonal, residual, increment,
                                                           s.partialSum.Get(), s.partialMax.Get(),
                                                           s.partialIdx.Get());
  gpuErrChk(cudaGetLastError());

  std::vector<double> sum(nVar * REDUCE_GRID), mx(nVar * REDUCE_GRID);
  std::vector<unsigned long> idx(nVar * REDUCE_GRID);
  gpuErrChk(cudaMemcpy(sum.data(), s.partialSum.Get(), nVar * REDUCE_GRID * sizeof(double), cudaMemcpyDeviceToHost));
  gpuErrChk(cudaMemcpy(mx.data(), s.partialMax.Get(), nVar * REDUCE_GRID * sizeof(double), cudaMemcpyDeviceToHost));
  gpuErrChk(cudaMemcpy(idx.data(), s.partialIdx.Get(), nVar * REDUCE_GRID * sizeof(unsigned long),
                       cudaMemcpyDeviceToHost));
  s.counters.scalarsDown += nVar * REDUCE_GRID * (2 * sizeof(double) + sizeof(unsigned long));
  s.bytesDown += nVar * REDUCE_GRID * (2 * sizeof(double) + sizeof(unsigned long));

  /*--- Final reduction in the fixed order of the blocks; like the CPU, the first point if the residual is zero. ---*/
  std::array<ResidualNorm, nVar> norms;
  for (unsigned v = 0; v < nVar; ++v) {
    ResidualNorm& norm = norms[v];
    unsigned long best = NO_POINT;
    for (int b = 0; b < REDUCE_GRID; ++b) {
      const size_t k = v * REDUCE_GRID + b;
      norm.sumSquares += sum[k];
      if (mx[k] > norm.maximum || (mx[k] == norm.maximum && idx[k] < best && idx[k] != NO_POINT)) {
        norm.maximum = mx[k];
        best = idx[k];
      }
    }
    norm.point = (best == NO_POINT) ? 0 : best;
  }
  return norms;
}

template <unsigned nVar>
void CScalarTurbDevice<nVar>::UpdateSolution(const double* increment, const UpdateOptions<nVar>& options) {
  auto& s = *impl;
  if (s.nPointDomain > 0) {
    Limits<nVar> limits;
    for (unsigned v = 0; v < nVar; ++v) {
      limits.lower[v] = options.lower[v];
      limits.upper[v] = options.upper[v];
    }
    const unsigned blocks = NumBlocks(s.nPointDomain);
    if (options.density != nullptr) {
      UpdateKernel<nVar, true><<<blocks, BLOCK_SIZE>>>(s.nPointDomain, options.underRelaxation, options.allowableRatio,
                                                       EPS, limits, options.density, s.solution.Get(),
                                                       s.solutionOld.Get(), increment, s.underRelax.Get(),
                                                       options.densityStride);
    } else {
      UpdateKernel<nVar, false><<<blocks, BLOCK_SIZE>>>(s.nPointDomain, options.underRelaxation, options.allowableRatio,
                                                        EPS, limits, nullptr, s.solution.Get(), s.solutionOld.Get(),
                                                        increment, s.underRelax.Get(), 1);
    }
    gpuErrChk(cudaGetLastError());
  }
  s.geometry.GetHalo().Exchange(s.solution.Get(), nVar, nVar);
}

template <unsigned nVar>
void CScalarTurbDevice<nVar>::SetHostRows(size_t n, const unsigned long* points) {
  auto& s = *impl;
  s.nRows = n;
  if (n == 0) return;
  s.rowPoint.Upload(points, n);
  s.rowBuffer.Reserve(n * nVar);
}

template <unsigned nVar>
void CScalarTurbDevice<nVar>::DownloadHostRows(double* compact) {
  auto& s = *impl;
  if (s.nRows == 0) return;
  GatherRowsKernel<nVar><<<NumBlocks(s.nRows), BLOCK_SIZE>>>(s.nRows, s.rowPoint.Get(), s.solution.Get(),
                                                             s.rowBuffer.Get());
  gpuErrChk(cudaGetLastError());
  DownloadArray(compact, s.rowBuffer.Get(), s.nRows * nVar * sizeof(double));
  s.counters.rowsDown += s.nRows * nVar * sizeof(double);
  s.bytesDown += s.nRows * nVar * sizeof(double);
}

template class CScalarTurbDevice<1>;
template class CScalarTurbDevice<2>;

}  // namespace turb_gpu

#endif  // SU2_ENABLE_GEOMETRY_DEVICE
