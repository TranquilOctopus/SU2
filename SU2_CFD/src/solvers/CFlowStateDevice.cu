/*!
 * \file CFlowStateDevice.cu
 * \brief Device kernels for the flow state of the finest grid of the compressible flow solvers, see
 *        CFlowStateDevice.hpp.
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

#include "../../include/solvers/CFlowStateDevice.hpp"

#ifdef SU2_ENABLE_GEOMETRY_DEVICE

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

#include "../../../Common/include/linear_algebra/GPUComms.cuh"

namespace flow_gpu {
namespace {

constexpr int BLOCK_SIZE = 128;
constexpr int REDUCE_BLOCK = 256;
constexpr int REDUCE_GRID = 64;  /*!< Blocks of the reductions: a fixed partition, independent of the number of points. */
constexpr double EPS_SU2 = 1.0E-16;
constexpr unsigned long NO_POINT = std::numeric_limits<unsigned long>::max();

inline unsigned Blocks(size_t n, int blockSize = BLOCK_SIZE) {
  return static_cast<unsigned>((n + blockSize - 1) / blockSize);
}

/*--- Owned device array. ---*/
template <class T>
class DevArray {
  T* ptr_ = nullptr;
  size_t n_ = 0;

 public:
  DevArray() = default;
  ~DevArray() { cudaFree(ptr_); }
  DevArray(const DevArray&) = delete;
  DevArray& operator=(const DevArray&) = delete;

  void Resize(size_t n) {
    if (n == n_) return;
    cudaFree(ptr_);
    ptr_ = nullptr;
    n_ = n;
    if (n_ > 0) gpuErrChk(cudaMalloc(&ptr_, n_ * sizeof(T)));
  }
  void Zero() {
    if (n_ > 0) gpuErrChk(cudaMemset(ptr_, 0, n_ * sizeof(T)));
  }
  void Upload(const T* host, size_t n) {
    Resize(n);
    if (n > 0) gpuErrChk(cudaMemcpy(ptr_, host, n * sizeof(T), cudaMemcpyHostToDevice));
  }
  T* get() const { return ptr_; }
  size_t size() const { return n_; }
};

/*--- Owned page-locked host array (staging buffers). ---*/
template <class T>
class PinnedArray {
  T* ptr_ = nullptr;
  size_t n_ = 0;

 public:
  PinnedArray() = default;
  ~PinnedArray() {
    if (ptr_ != nullptr) cudaFreeHost(ptr_);
  }
  PinnedArray(const PinnedArray&) = delete;
  PinnedArray& operator=(const PinnedArray&) = delete;

  void Resize(size_t n) {
    if (n == n_) return;
    if (ptr_ != nullptr) cudaFreeHost(ptr_);
    ptr_ = nullptr;
    n_ = n;
    if (n_ > 0) gpuErrChk(cudaMallocHost(&ptr_, n_ * sizeof(T)));
  }
  T* get() const { return ptr_; }
};

/*--- Constants of the primitives kernel. ---*/
struct PrimitiveArgs {
  double gamma, gammaMinusOne, gasConstant, dTde, cp;
  bool viscous;
  int viscosity;
  double muConstant, muRef, tRef, sRef;
  int conductivity;
  double prandtlLam, prandtlTurb, ktConstant;
};

/*--- The state of one point from its solution: velocity, velocity^2, density, pressure, speed of sound and
 *    temperature (CEulerVariable::SetVelocity, SetDensity, SetPressure, SetSoundSpeed, SetTemperature, with the
 *    thermodynamic state of CIdealGas::SetTDState_rhoe). Returns whether the state is not physical. ---*/
template <int nDim>
__device__ bool SetState(const PrimitiveArgs& a, const double* u, double* v, double& v2, double ke, double& temperature) {
  constexpr int nVar = nDim + 2;
  v2 = 0.0;
  for (int iDim = 0; iDim < nDim; ++iDim) {
    v[1 + iDim] = u[iDim + 1] / u[0];
    v2 += v[1 + iDim] * v[1 + iDim];
  }
  const double density = u[0];
  const double staticEnergy = u[nVar - 1] / u[0] - 0.5 * v2 - ke;

  /*--- CIdealGas::SetTDState_rhoe ---*/
  const double dPde = a.gammaMinusOne * density;
  const double pressure = dPde * staticEnergy;
  temperature = a.dTde * staticEnergy;
  const double soundSpeed2 = a.gamma * a.gasConstant * temperature;

  v[nDim + 2] = u[0];
  const bool checkDensity = v[nDim + 2] <= 0.0;
  v[nDim + 1] = pressure;
  const bool checkPressure = pressure <= 0.0;
  bool checkSound = false;
  if (soundSpeed2 < 0.0) {
    checkSound = true;
  } else {
    v[nDim + 4] = sqrt(soundSpeed2);
  }
  v[0] = temperature;
  const bool checkTemperature = temperature <= 0.0;
  return checkDensity || checkPressure || checkSound || checkTemperature;
}

/*--- One thread per point (halos too), CEulerVariable::SetPrimVar / CNSVariable::SetPrimVar. ---*/
template <int nDim>
__global__ void PrimitivesKernel(PrimitiveArgs a, size_t nPoint, double* solution, const double* solutionOld,
                                 double* primitives, double* velocity2, const double* muT, const double* kineticEnergy,
                                 unsigned int* nonPhysical) {
  constexpr int nVar = nDim + 2;
  constexpr int nPrim = nDim + 9;
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= nPoint) return;

  double* u = solution + i * nVar;
  double* v = primitives + i * nPrim;
  const double eddy = (muT != nullptr) ? muT[i] : 0.0;
  const double ke = (kineticEnergy != nullptr) ? kineticEnergy[i] : 0.0;

  double v2, temperature;
  bool bad = SetState<nDim>(a, u, v, v2, ke, temperature);
  if (bad) {
    /*--- Copy the old solution and recompute, the checks are not made again. ---*/
    for (int k = 0; k < nVar; ++k) u[k] = solutionOld[i * nVar + k];
    SetState<nDim>(a, u, v, v2, ke, temperature);
    atomicAdd(nonPhysical, 1u);
  }
  velocity2[i] = v2;

  /*--- Enthalpy (requires the pressure). ---*/
  v[nDim + 3] = (u[nVar - 1] + v[nDim + 1]) / u[0];

  if (!a.viscous) return;

  /*--- Laminar viscosity from the state of the fluid model (temperature, density). ---*/
  double mu = 0.0;
  if (a.viscosity == FluidParams::CONSTANT_VISCOSITY) {
    mu = a.muConstant;
  } else {
    const double tRefInv = 1.0 / a.tRef;
    const double tNonDim = tRefInv * temperature;
    mu = a.muRef * tNonDim * sqrt(tNonDim) * ((a.tRef + a.sRef) / (temperature + a.sRef));
  }
  v[nDim + 5] = mu;
  v[nDim + 6] = eddy;

  double kt = 0.0;
  switch (a.conductivity) {
    case FluidParams::CONSTANT_PRANDTL:
      kt = mu * a.cp / a.prandtlLam;
      break;
    case FluidParams::CONSTANT_PRANDTL_RANS:
      kt = a.cp * ((mu / a.prandtlLam) + (0.0 / a.prandtlTurb));
      break;
    case FluidParams::CONSTANT_CONDUCTIVITY:
      kt = a.ktConstant;
      break;
    default:
      kt = a.ktConstant + a.cp * 0.0 / a.prandtlTurb;
      break;
  }
  v[nDim + 7] = kt;
  v[nDim + 8] = a.cp;
}

/*--- Geometry as the kernels read it. ---*/
struct GeomRef {
  const CGeometryDevice::PointIdx* nbrOuter;
  const CGeometryDevice::PointIdx* nbrIdx;
  const CGeometryDevice::EdgeIdx* edgeIdx;
  const double* normal;
  const double* volume;
  const double* periodicVolume;
};

/*--- Inviscid and viscous spectral radius of the domain points from their edges (SetTime_Step_impl), one thread per
 *    point, the neighbors in the order of the adjacency. ---*/
template <int nDim>
__global__ void TimeStepEdgesKernel(GeomRef g, size_t nPointDomain, const double* solution, const double* primitives,
                                    bool viscous, double gamma, double prandtlTurb, double* lambdaInv,
                                    double* lambdaVisc) {
  constexpr int nVar = nDim + 2;
  constexpr int nPrim = nDim + 9;
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= nPointDomain) return;

  const double* vi = primitives + i * nPrim;
  double sumInv = 0.0, sumVisc = 0.0;
  for (auto k = g.nbrOuter[i]; k < g.nbrOuter[i + 1]; ++k) {
    const size_t j = g.nbrIdx[k];
    const double* n = g.normal + static_cast<size_t>(g.edgeIdx[k]) * nDim;
    const double* vj = primitives + j * nPrim;

    double area2 = 0.0;
    for (int d = 0; d < nDim; ++d) area2 += n[d] * n[d];

    double projI = 0.0, projJ = 0.0;
    for (int d = 0; d < nDim; ++d) projI += vi[1 + d] * n[d];
    for (int d = 0; d < nDim; ++d) projJ += vj[1 + d] * n[d];

    const double meanProjVel = 0.5 * (projI + projJ);
    const double meanSoundSpeed = (0.5 * (vi[nDim + 4] + vj[nDim + 4])) * sqrt(area2);
    sumInv += fabs(meanProjVel) + meanSoundSpeed;

    if (!viscous) continue;
    const double laminarVisc = 0.5 * (vi[nDim + 5] + vj[nDim + 5]);
    const double eddyVisc = 0.5 * (vi[nDim + 6] + vj[nDim + 6]);
    const double density = 0.5 * (solution[i * nVar] + solution[j * nVar]);
    const double thermalCond = 0.5 * (vi[nDim + 7] + vj[nDim + 7]);
    const double cp = 0.5 * (vi[nDim + 8] + vj[nDim + 8]);
    const double lambda1 = (4.0 / 3.0) * (laminarVisc + eddyVisc);
    const double lambda2 = (thermalCond / cp + eddyVisc / prandtlTurb) * gamma;
    sumVisc += ((lambda1 + lambda2) / density) * area2;
  }
  lambdaInv[i] = sumInv;
  if (viscous) lambdaVisc[i] = sumVisc;
}

/*--- The vertices of one marker add to the spectral radius of their (domain) points. A point is once in a marker. ---*/
template <int nDim>
__global__ void TimeStepBoundaryKernel(size_t nVertex, const unsigned long* node, const double* vertexNormal,
                                       const uint8_t* domain, const double* solution, const double* primitives,
                                       bool viscous, double gamma, double prandtlTurb, double* lambdaInv,
                                       double* lambdaVisc) {
  constexpr int nVar = nDim + 2;
  constexpr int nPrim = nDim + 9;
  const size_t k = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (k >= nVertex) return;
  const size_t i = node[k];
  if (!domain[i]) return;

  const double* n = vertexNormal + k * nDim;
  const double* vi = primitives + i * nPrim;
  double area2 = 0.0;
  for (int d = 0; d < nDim; ++d) area2 += n[d] * n[d];
  double proj = 0.0;
  for (int d = 0; d < nDim; ++d) proj += vi[1 + d] * n[d];
  const double soundSpeed = vi[nDim + 4] * sqrt(area2);
  lambdaInv[i] += fabs(proj) + soundSpeed;

  if (!viscous) return;
  const double lambda1 = (4.0 / 3.0) * (vi[nDim + 5] + vi[nDim + 6]);
  const double lambda2 = (vi[nDim + 7] / vi[nDim + 8] + vi[nDim + 6] / prandtlTurb) * gamma;
  lambdaVisc[i] += ((lambda1 + lambda2) / solution[i * nVar]) * area2;
}

/*--- Time step from the spectral radius and the local CFL, per block min and max of the (uncapped) value. ---*/
__global__ void TimeStepKernel(GeomRef g, size_t nPointDomain, const double* localCFL, const double* lambdaInv,
                               const double* lambdaVisc, bool viscous, double maxDeltaTime, double* deltaTime,
                               double* partialMin, double* partialMax) {
  __shared__ double sMin[REDUCE_BLOCK], sMax[REDUCE_BLOCK];
  constexpr double K_v = 0.25;

  double lo = 1e30, hi = 0.0;
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < nPointDomain;
       i += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const double vol = g.volume[i];
    if (vol != 0.0) {
      double local = localCFL[i] * vol / lambdaInv[i];
      if (viscous) {
        const double dtVisc = localCFL[i] * K_v * vol * vol / lambdaVisc[i];
        local = (dtVisc < local) ? dtVisc : local;
      }
      lo = (local < lo) ? local : lo;
      hi = (local > hi) ? local : hi;
      deltaTime[i] = (maxDeltaTime < local) ? maxDeltaTime : local;
    } else {
      deltaTime[i] = 0.0;
    }
  }
  sMin[threadIdx.x] = lo;
  sMax[threadIdx.x] = hi;
  __syncthreads();
  for (int s = REDUCE_BLOCK / 2; s > 0; s >>= 1) {
    if (threadIdx.x < s) {
      sMin[threadIdx.x] = (sMin[threadIdx.x + s] < sMin[threadIdx.x]) ? sMin[threadIdx.x + s] : sMin[threadIdx.x];
      sMax[threadIdx.x] = (sMax[threadIdx.x + s] > sMax[threadIdx.x]) ? sMax[threadIdx.x + s] : sMax[threadIdx.x];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    partialMin[blockIdx.x] = sMin[0];
    partialMax[blockIdx.x] = sMax[0];
  }
}

/*--- CFL adaption of the domain points (the loop of CSolver::AdaptCFLNumber), per block min, max and sum. ---*/
__global__ void AdaptCFLKernel(size_t nPointDomain, CFLAdaptRule<double> rule, const double* flowRelaxation,
                               const double* turbRelaxation, double turbReduction, double* localCFL, double* turbCFL,
                               double* turbFlowCFL, double* partialMin, double* partialMax, double* partialSum) {
  __shared__ double sMin[REDUCE_BLOCK], sMax[REDUCE_BLOCK], sSum[REDUCE_BLOCK];

  double lo = 1e30, hi = 0.0, sum = 0.0;
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < nPointDomain;
       i += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const double relaxFlow = flowRelaxation[i];
    const double relaxTurb = turbRelaxation ? turbRelaxation[i] : 1.0;
    const double CFL = rule(localCFL[i], (relaxTurb < relaxFlow) ? relaxTurb : relaxFlow);
    localCFL[i] = CFL;
    if (turbCFL) turbCFL[i] = CFL * turbReduction;
    if (turbFlowCFL) turbFlowCFL[i] = CFL;
    lo = (CFL < lo) ? CFL : lo;
    hi = (CFL > hi) ? CFL : hi;
    sum += CFL;
  }
  sMin[threadIdx.x] = lo;
  sMax[threadIdx.x] = hi;
  sSum[threadIdx.x] = sum;
  __syncthreads();
  for (int s = REDUCE_BLOCK / 2; s > 0; s >>= 1) {
    if (threadIdx.x < s) {
      sMin[threadIdx.x] = (sMin[threadIdx.x + s] < sMin[threadIdx.x]) ? sMin[threadIdx.x + s] : sMin[threadIdx.x];
      sMax[threadIdx.x] = (sMax[threadIdx.x + s] > sMax[threadIdx.x]) ? sMax[threadIdx.x + s] : sMax[threadIdx.x];
      sSum[threadIdx.x] += sSum[threadIdx.x + s];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    partialMin[blockIdx.x] = sMin[0];
    partialMax[blockIdx.x] = sMax[0];
    partialSum[blockIdx.x] = sSum[0];
  }
}

/*--- JST spectral radius (SetMax_Eigenvalue_impl), edges. ---*/
template <int nDim>
__global__ void JstLambdaEdgesKernel(GeomRef g, size_t nPointDomain, const double* primitives, double* lambda) {
  constexpr int nPrim = nDim + 9;
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= nPointDomain) return;
  const double* vi = primitives + i * nPrim;
  double sum = 0.0;
  for (auto k = g.nbrOuter[i]; k < g.nbrOuter[i + 1]; ++k) {
    const size_t j = g.nbrIdx[k];
    const double* n = g.normal + static_cast<size_t>(g.edgeIdx[k]) * nDim;
    const double* vj = primitives + j * nPrim;
    double area2 = 0.0;
    for (int d = 0; d < nDim; ++d) area2 += n[d] * n[d];
    const double area = sqrt(area2);
    double projI = 0.0, projJ = 0.0;
    for (int d = 0; d < nDim; ++d) projI += vi[1 + d] * n[d];
    for (int d = 0; d < nDim; ++d) projJ += vj[1 + d] * n[d];
    const double meanProjVel = 0.5 * (projI + projJ);
    const double meanSoundSpeed = (0.5 * (vi[nDim + 4] + vj[nDim + 4])) * area;
    sum += fabs(meanProjVel) + meanSoundSpeed;
  }
  lambda[i] = sum;
}

template <int nDim>
__global__ void JstLambdaBoundaryKernel(size_t nVertex, const unsigned long* node, const double* vertexNormal,
                                        const uint8_t* domain, const double* primitives, double* lambda) {
  constexpr int nPrim = nDim + 9;
  const size_t k = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (k >= nVertex) return;
  const size_t i = node[k];
  if (!domain[i]) return;
  const double* n = vertexNormal + k * nDim;
  const double* vi = primitives + i * nPrim;
  double area2 = 0.0;
  for (int d = 0; d < nDim; ++d) area2 += n[d] * n[d];
  const double area = sqrt(area2);
  double proj = 0.0;
  for (int d = 0; d < nDim; ++d) proj += vi[1 + d] * n[d];
  lambda[i] += fabs(proj) + vi[nDim + 4] * area;
}

/*--- JST pressure sensor and undivided Laplacian of the domain points. A point of a physical boundary only takes
 *    the contributions of the other points of physical boundaries. ---*/
template <int nDim>
__global__ void JstSensorKernel(GeomRef g, size_t nPointDomain, const double* primitives, const uint8_t* physBoundary,
                                double* sensor) {
  constexpr int nPrim = nDim + 9;
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= nPointDomain) return;
  const bool boundaryI = physBoundary[i] != 0;
  const double pi = primitives[i * nPrim + nDim + 1];
  double diff = 0.0, sum = 0.0;
  for (auto k = g.nbrOuter[i]; k < g.nbrOuter[i + 1]; ++k) {
    const size_t j = g.nbrIdx[k];
    if (boundaryI && !physBoundary[j]) continue;
    const double pj = primitives[j * nPrim + nDim + 1];
    diff += pj - pi;
    sum += pj + pi;
  }
  sensor[i] = fabs(diff) / sum;
}

/*--- Sensor of the MSW scheme (SetCentered_Dissipation_Sensor_impl with msw): the largest relative pressure
 *    difference to a neighbor (the CPU divides by the constant 1 that it keeps in place of the sum). ---*/
template <int nDim>
__global__ void MswSensorKernel(GeomRef g, size_t nPointDomain, const double* primitives, const uint8_t* physBoundary,
                                double* sensor) {
  constexpr int nPrim = nDim + 9;
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= nPointDomain) return;
  const bool boundaryI = physBoundary[i] != 0;
  const double pi = primitives[i * nPrim + nDim + 1];
  double largest = 0.0;
  for (auto k = g.nbrOuter[i]; k < g.nbrOuter[i + 1]; ++k) {
    const size_t j = g.nbrIdx[k];
    if (boundaryI && !physBoundary[j]) continue;
    const double pj = primitives[j * nPrim + nDim + 1];
    largest = fmax(largest, fabs(pj - pi) / fmin(pj, pi));
  }
  sensor[i] = fabs(largest) / 1.0;
}

template <int nDim>
__global__ void JstLaplacianKernel(GeomRef g, size_t nPointDomain, const double* solution, const double* primitives,
                                   const uint8_t* physBoundary, double* laplacian) {
  constexpr int nVar = nDim + 2;
  constexpr int nPrim = nDim + 9;
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= nPointDomain) return;
  const bool boundaryI = physBoundary[i] != 0;
  const double pi = primitives[i * nPrim + nDim + 1];
  double l[nVar];
  for (int v = 0; v < nVar; ++v) l[v] = 0.0;
  for (auto k = g.nbrOuter[i]; k < g.nbrOuter[i + 1]; ++k) {
    const size_t j = g.nbrIdx[k];
    if (boundaryI && !physBoundary[j]) continue;
    for (int v = 0; v < nVar; ++v) l[v] += solution[j * nVar + v] - solution[i * nVar + v];
    l[nVar - 1] += primitives[j * nPrim + nDim + 1] - pi;
  }
  for (int v = 0; v < nVar; ++v) laplacian[i * nVar + v] = l[v];
}

/*--- Per block reduction of the sum of squares and the maximum (first point of the maximum) of nVar variables, in the
 *    order of the points of a thread (grid-stride loop) and a fixed tree. ---*/
template <int nVar>
__device__ void ReduceNorms(double (&sSum)[nVar][REDUCE_BLOCK], double (&sMax)[nVar][REDUCE_BLOCK],
                            unsigned long (&sIdx)[nVar][REDUCE_BLOCK], double* partialSum, double* partialMax,
                            unsigned long* partialIdx) {
  __syncthreads();
  for (int s = REDUCE_BLOCK / 2; s > 0; s >>= 1) {
    if (threadIdx.x < s) {
      for (int v = 0; v < nVar; ++v) {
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
    for (int v = 0; v < nVar; ++v) {
      partialSum[blockIdx.x * nVar + v] = sSum[v][0];
      partialMax[blockIdx.x * nVar + v] = sMax[v][0];
      partialIdx[blockIdx.x * nVar + v] = sIdx[v][0];
    }
  }
}

/*--- The right hand side -(residual), the zero initial guess, Vol/dt in the diagonal, and the norms (domain points).
 *    The rows of the halo points are zeroed. ---*/
template <int nDim, bool kTrunc>
__global__ void PrepareSystemKernel(GeomRef g, size_t nPoint, size_t nPointDomain, const double* deltaTime,
                                    su2mixedfloat* diagonal, double* residual, double* increment, double* truncError,
                                    double* partialSum, double* partialMax, unsigned long* partialIdx) {
  constexpr int nVar = nDim + 2;
  constexpr int blk = nVar * nVar;
  __shared__ double sSum[nVar][REDUCE_BLOCK];
  __shared__ double sMax[nVar][REDUCE_BLOCK];
  __shared__ unsigned long sIdx[nVar][REDUCE_BLOCK];

  double sum[nVar], mx[nVar];
  unsigned long idx[nVar];
  for (int v = 0; v < nVar; ++v) {
    sum[v] = 0.0;
    mx[v] = 0.0;
    idx[v] = NO_POINT;
  }

  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < nPoint;
       i += static_cast<size_t>(gridDim.x) * blockDim.x) {
    double* r = residual + i * nVar;
    double* x = increment + i * nVar;
    if (i >= nPointDomain) {
      for (int v = 0; v < nVar; ++v) {
        r[v] = 0.0;
        x[v] = 0.0;
      }
      continue;
    }

    su2mixedfloat* d = diagonal + i * blk;
    const double dt = deltaTime[i];
    if (dt != 0.0) {
      const double vol = g.volume[i] + g.periodicVolume[i];
      const double delta = vol / dt;
      for (int v = 0; v < nVar; ++v) d[v * (nVar + 1)] += static_cast<su2mixedfloat>(delta);
    } else {
      for (int k = 0; k < blk; ++k) d[k] = 0.0;
      for (int v = 0; v < nVar; ++v) d[v * (nVar + 1)] += 1.0;
      for (int v = 0; v < nVar; ++v) r[v] = 0.0;
      /*--- As the CPU: no truncation error of the multigrid where there is no time step. ---*/
      if constexpr (kTrunc) {
        for (int v = 0; v < nVar; ++v) truncError[i * nVar + v] = 0.0;
      }
    }

    for (int v = 0; v < nVar; ++v) {
      /*--- Multigrid contribution to the residual (zero on the finest grid). ---*/
      double rhs;
      if constexpr (kTrunc) {
        rhs = -(r[v] + truncError[i * nVar + v]);
      } else {
        rhs = -(r[v] + 0.0);
      }
      r[v] = rhs;
      x[v] = 0.0;
      const double a = fabs(rhs);
      sum[v] += a * a;
      if (a > mx[v]) {
        mx[v] = a;
        idx[v] = i;
      }
    }
  }

  for (int v = 0; v < nVar; ++v) {
    sSum[v][threadIdx.x] = sum[v];
    sMax[v][threadIdx.x] = mx[v];
    sIdx[v][threadIdx.x] = idx[v];
  }
  ReduceNorms<nVar>(sSum, sMax, sIdx, partialSum, partialMax, partialIdx);
}

/*--- Under-relaxation factor (CEulerSolver::ComputeUnderRelaxationFactor) and update of the solution of the domain
 *    points. ---*/
template <int nDim>
__global__ void UpdateKernel(size_t nPointDomain, double allowableRatio, double* solution, const double* solutionOld,
                             const double* increment, double* underRelaxation) {
  constexpr int nVar = nDim + 2;
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= nPointDomain) return;
  double* u = solution + i * nVar;
  const double* du = increment + i * nVar;

  double ratio = fabs(du[0]) / fmax(u[0], EPS_SU2);
  double eOld = u[nVar - 1];
  double eNew = eOld + du[nVar - 1];
  const double rhoOld = fmax(u[0], EPS_SU2);
  const double rhoNew = fmax(rhoOld + du[0], EPS_SU2);
  for (int j = 1; j <= nDim; ++j) {
    const double mOld = u[j], mNew = u[j] + du[j];
    eOld -= 0.5 * (mOld * mOld) / rhoOld;
    eNew -= 0.5 * (mNew * mNew) / rhoNew;
  }
  ratio = fmax(ratio, fabs(eNew - eOld) / fmax(eOld, EPS_SU2));

  double relax = fmin(allowableRatio / fmax(ratio, EPS_SU2), 1.0);
  if (relax < 1e-10) relax = 0.0;
  underRelaxation[i] = relax;

  /*--- CVariable::AddSolution: the new solution is the old one plus the increment. ---*/
  const double* uo = solutionOld + i * nVar;
  for (int v = 0; v < nVar; ++v) u[v] = uo[v] + relax * du[v];
}

/*--- Update of the explicit schemes (CFVMFlowSolverBase::Explicit_Iteration_impl, identity preconditioner, no
 *    truncation error on the finest grid): the new solution is the old one minus alpha * dt / Vol * residual
 *    (CVariable::AddSolution), and the norms of the residual of the domain points. ---*/
template <int nDim, bool kTrunc>
__global__ void ExplicitUpdateKernel(GeomRef g, size_t nPointDomain, const double* deltaTime, double alpha,
                                     double* solution, const double* solutionOld, const double* residual,
                                     const double* truncError, double* partialSum, double* partialMax,
                                     unsigned long* partialIdx) {
  constexpr int nVar = nDim + 2;
  __shared__ double sSum[nVar][REDUCE_BLOCK];
  __shared__ double sMax[nVar][REDUCE_BLOCK];
  __shared__ unsigned long sIdx[nVar][REDUCE_BLOCK];

  double sum[nVar], mx[nVar];
  unsigned long idx[nVar];
  for (int v = 0; v < nVar; ++v) {
    sum[v] = 0.0;
    mx[v] = 0.0;
    idx[v] = NO_POINT;
  }

  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < nPointDomain;
       i += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const double vol = g.volume[i] + g.periodicVolume[i];
    const double delta = deltaTime[i] / vol;
    const double* r = residual + i * nVar;
    const double* uo = solutionOld + i * nVar;
    double* u = solution + i * nVar;
    for (int v = 0; v < nVar; ++v) {
      /*--- With the truncation error of the multigrid (coarse grids) the residual is the sum of the two. ---*/
      double res;
      if constexpr (kTrunc) {
        res = r[v] + truncError[i * nVar + v];
      } else {
        res = r[v];
      }
      u[v] = uo[v] + (-res * delta * alpha);
      const double a = fabs(res);
      sum[v] += a * a;
      if (a > mx[v]) {
        mx[v] = a;
        idx[v] = i;
      }
    }
  }

  for (int v = 0; v < nVar; ++v) {
    sSum[v][threadIdx.x] = sum[v];
    sMax[v][threadIdx.x] = mx[v];
    sIdx[v][threadIdx.x] = idx[v];
  }
  ReduceNorms<nVar>(sSum, sMax, sIdx, partialSum, partialMax, partialIdx);
}

__global__ void GatherRowsKernel(const double* src, size_t nCol, const unsigned long* idx, size_t nRows, double* pack) {
  const size_t k = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (k >= nRows * nCol) return;
  pack[k] = src[idx[k / nCol] * nCol + k % nCol];
}

/*--- The first nCol entries of rows of ld entries. ---*/
__global__ void GatherRowPrefixKernel(const double* src, size_t ld, size_t nCol, const unsigned long* idx, size_t nRows,
                                      double* pack) {
  const size_t k = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (k >= nRows * nCol) return;
  pack[k] = src[idx[k / nCol] * ld + k % nCol];
}

__global__ void ScatterRowsKernel(double* dst, size_t nCol, const unsigned long* idx, size_t nRows, const double* pack) {
  const size_t k = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (k >= nRows * nCol) return;
  dst[idx[k / nCol] * nCol + k % nCol] = pack[k];
}

__global__ void ZeroMomentumKernel(double* solutionOld, size_t nVar, size_t nDim, const unsigned long* points,
                                   size_t nPoints) {
  const size_t k = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (k >= nPoints) return;
  for (size_t d = 0; d < nDim; ++d) solutionOld[points[k] * nVar + 1 + d] = 0.0;
}

/*--- Rows of an array that are exchanged with the host. ---*/
struct RowSet {
  std::vector<unsigned long> rows;
  DevArray<unsigned long> deviceRows;
  DevArray<double> devicePack;
  PinnedArray<double> hostPack;

  void Setup(std::vector<unsigned long> points, size_t maxColumns) {
    std::sort(points.begin(), points.end());
    points.erase(std::unique(points.begin(), points.end()), points.end());
    rows = std::move(points);
    deviceRows.Upload(rows.data(), rows.size());
    devicePack.Resize(rows.size() * maxColumns);
    hostPack.Resize(rows.size() * maxColumns);
  }
};

}  // namespace

struct CFlowStateDevice::Impl {
  const CGeometryDevice& geometry;
  Setup setup;
  size_t nPoint, nPointDomain, nDim, nVar, nPrim;
  TransferCounters counters;

  DevArray<uint8_t> physBoundary;
  DevArray<double> lambdaInv, lambdaVisc, deltaTime, localCFL, underRelaxation;
  DevArray<double> turbRelaxation;  // of a turbulence model of the host (CFL adaption), allocated on first use
  bool localCFLAdapted = false;     // the device CFL numbers are newer than the host ones (CFL adaption)
  DevArray<double> lambda, sensor, laplacian;
  DevArray<double> truncError;  // multigrid forcing term of the coarse grids, allocated on first use
  DevArray<double> muT, kineticEnergy;
  DevArray<unsigned int> nonPhysical;
  DevArray<double> partialA, partialB, partialC;
  DevArray<unsigned long> partialIdx;
  DevArray<unsigned long> wallPoints;
  size_t nWall = 0;
  std::vector<double> cflShadow, muTShadow, keShadow;
  RowSet stateRows, residualRows, oldRows;

  /*--- The host CFL numbers to the device if the host changed them. After an adaption on the device the host array is
   *    the one of the last copy (or LocalCFLModifiedOnHost forgot it), so it does not overwrite the device one. ---*/
  void SyncLocalCFL(const double* host) {
    if (cflShadow.size() == nPoint && std::memcmp(cflShadow.data(), host, nPoint * sizeof(double)) == 0) return;
    localCFL.Upload(host, nPoint);
    cflShadow.assign(host, host + nPoint);
    localCFLAdapted = false;
    counters.cflUp += nPoint * sizeof(double);
  }

  Impl(const CGeometryDevice& g, const Setup& s) : geometry(g), setup(s) {
    nPoint = g.GetnPoint();
    nPointDomain = g.GetnPointDomain();
    nDim = s.nDim;
    nVar = nDim + 2;
    nPrim = nDim + 9;
  }

  GeomRef Geom() const {
    const auto view = geometry.GetGeomView();
    return GeomRef{view.nbrOuter, view.nbrIdx, view.edgeIdx, view.normal, view.volume, view.periodicVolume};
  }

  /*--- Rows between the host and a device array, through the pinned staging of the set. ---*/
  void Download(RowSet& set, const double* dev, double* host, size_t nCol, size_t& counter) {
    const size_t n = set.rows.size();
    if (n == 0) return;
    GatherRowsKernel<<<Blocks(n * nCol), BLOCK_SIZE>>>(dev, nCol, set.deviceRows.get(), n, set.devicePack.get());
    gpuErrChk(cudaGetLastError());
    gpuErrChk(cudaMemcpy(set.hostPack.get(), set.devicePack.get(), n * nCol * sizeof(double), cudaMemcpyDeviceToHost));
    counter += n * nCol * sizeof(double);
    const double* pack = set.hostPack.get();
    for (size_t k = 0; k < n; ++k) std::memcpy(host + set.rows[k] * nCol, pack + k * nCol, nCol * sizeof(double));
  }

  void Upload(RowSet& set, const double* host, double* dev, size_t nCol, size_t& counter) {
    const size_t n = set.rows.size();
    if (n == 0) return;
    double* pack = set.hostPack.get();
    for (size_t k = 0; k < n; ++k) std::memcpy(pack + k * nCol, host + set.rows[k] * nCol, nCol * sizeof(double));
    gpuErrChk(cudaMemcpy(set.devicePack.get(), pack, n * nCol * sizeof(double), cudaMemcpyHostToDevice));
    counter += n * nCol * sizeof(double);
    ScatterRowsKernel<<<Blocks(n * nCol), BLOCK_SIZE>>>(dev, nCol, set.deviceRows.get(), n, set.devicePack.get());
    gpuErrChk(cudaGetLastError());
  }

  /*--- The first nCol entries of the rows of ld entries of a device array, to the host array of the same layout. ---*/
  void DownloadPrefix(RowSet& set, const double* dev, double* host, size_t ld, size_t nCol, size_t& counter) {
    const size_t n = set.rows.size();
    if (n == 0) return;
    GatherRowPrefixKernel<<<Blocks(n * nCol), BLOCK_SIZE>>>(dev, ld, nCol, set.deviceRows.get(), n, set.devicePack.get());
    gpuErrChk(cudaGetLastError());
    gpuErrChk(cudaMemcpy(set.hostPack.get(), set.devicePack.get(), n * nCol * sizeof(double), cudaMemcpyDeviceToHost));
    counter += n * nCol * sizeof(double);
    const double* pack = set.hostPack.get();
    for (size_t k = 0; k < n; ++k) std::memcpy(host + set.rows[k] * ld, pack + k * nCol, nCol * sizeof(double));
  }

  void Exchange(double* data, size_t pitch, size_t width) { geometry.GetHalo().Exchange(data, pitch, width); }

  /*--- Final reduction of the per block partial results of the norms kernels, in a fixed order. ---*/
  ResidualNorms FinishNorms() {
    const size_t n = REDUCE_GRID * nVar;
    std::vector<double> sum(n), mx(n);
    std::vector<unsigned long> idx(n);
    gpuErrChk(cudaMemcpy(sum.data(), partialA.get(), n * sizeof(double), cudaMemcpyDeviceToHost));
    gpuErrChk(cudaMemcpy(mx.data(), partialB.get(), n * sizeof(double), cudaMemcpyDeviceToHost));
    gpuErrChk(cudaMemcpy(idx.data(), partialIdx.get(), n * sizeof(unsigned long), cudaMemcpyDeviceToHost));
    counters.scalarsDown += n * (2 * sizeof(double) + sizeof(unsigned long));

    ResidualNorms norms;
    norms.sumSquares.assign(nVar, 0.0);
    norms.maximum.assign(nVar, 0.0);
    norms.point.assign(nVar, 0);
    for (size_t v = 0; v < nVar; ++v) {
      unsigned long best = NO_POINT;
      for (int b = 0; b < REDUCE_GRID; ++b) {
        const size_t k = b * nVar + v;
        norms.sumSquares[v] += sum[k];
        if (mx[k] > norms.maximum[v] || (mx[k] == norms.maximum[v] && idx[k] < best && idx[k] != NO_POINT)) {
          norms.maximum[v] = mx[k];
          best = idx[k];
        }
      }
      /*--- Like the CPU, the first point if the residual is zero everywhere. ---*/
      norms.point[v] = (best == NO_POINT) ? 0 : best;
    }
    return norms;
  }
};

CFlowStateDevice::CFlowStateDevice(const CGeometryDevice& geometry, const Setup& setup,
                                   const std::vector<uint8_t>& physicalBoundary,
                                   const std::vector<unsigned long>& stateRows,
                                   const std::vector<unsigned long>& residualRows,
                                   const std::vector<unsigned long>& viscousWallPoints,
                                   const std::vector<unsigned long>& projectedPoints)
    : impl(new Impl(geometry, setup)) {
  auto& s = *impl;
  if (setup.nDim != 2 && setup.nDim != 3) throw std::invalid_argument("CFlowStateDevice: nDim must be 2 or 3.");
  if (physicalBoundary.size() != s.nPoint) throw std::invalid_argument("CFlowStateDevice: one boundary flag per point.");

  s.physBoundary.Upload(physicalBoundary.data(), s.nPoint);
  s.lambdaInv.Resize(s.nPoint);
  s.lambdaVisc.Resize(s.nPoint);
  s.deltaTime.Resize(s.nPoint);
  s.localCFL.Resize(s.nPoint);
  s.underRelaxation.Resize(s.nPoint);
  s.lambda.Resize(s.nPoint);
  s.sensor.Resize(s.nPoint);
  s.laplacian.Resize(s.nPoint * s.nVar);
  s.lambdaInv.Zero();
  s.lambdaVisc.Zero();
  s.deltaTime.Zero();
  /*--- 1 as on the host: the explicit schemes never compute it, the CFL adaption reads it. ---*/
  const std::vector<double> ones(s.nPoint, 1.0);
  s.underRelaxation.Upload(ones.data(), s.nPoint);
  s.lambda.Zero();
  s.sensor.Zero();
  s.laplacian.Zero();
  if (setup.turbulent) {
    s.muT.Resize(s.nPoint);
    s.muT.Zero();
  }
  if (setup.kineticEnergy) {
    s.kineticEnergy.Resize(s.nPoint);
    s.kineticEnergy.Zero();
  }
  s.nonPhysical.Resize(1);
  s.partialA.Resize(REDUCE_GRID * s.nVar);
  s.partialB.Resize(REDUCE_GRID * s.nVar);
  s.partialIdx.Resize(REDUCE_GRID * s.nVar);
  s.partialC.Resize(REDUCE_GRID);

  /*--- The rows of the gradient of the primitives (nPrim x nDim entries at most) go through the same staging. ---*/
  const size_t maxCols = std::max(std::max(s.nVar, s.nPrim), s.nPrim * s.nDim);
  s.stateRows.Setup(stateRows, maxCols);
  s.residualRows.Setup(residualRows, maxCols);
  s.oldRows.Setup(projectedPoints, maxCols);
  s.wallPoints.Upload(viscousWallPoints.data(), viscousWallPoints.size());
  s.nWall = viscousWallPoints.size();
}

CFlowStateDevice::~CFlowStateDevice() = default;

const double* CFlowStateDevice::Lambda() const { return impl->lambda.get(); }
const double* CFlowStateDevice::Sensor() const { return impl->sensor.get(); }
const double* CFlowStateDevice::Laplacian() const { return impl->laplacian.get(); }
const double* CFlowStateDevice::DeltaTime() const { return impl->deltaTime.get(); }
const TransferCounters& CFlowStateDevice::Transfers() const { return impl->counters; }
size_t CFlowStateDevice::GetNVar() const { return impl->nVar; }
size_t CFlowStateDevice::GetNPrim() const { return impl->nPrim; }
size_t CFlowStateDevice::NumStateRows() const { return impl->stateRows.rows.size(); }
size_t CFlowStateDevice::NumResidualRows() const { return impl->residualRows.rows.size(); }

void CFlowStateDevice::SetTurbulenceInputs(const double* muT, const double* kineticEnergy) {
  auto& s = *impl;
  auto sync = [&](DevArray<double>& dev, std::vector<double>& shadow, const double* host) {
    if (host == nullptr || dev.size() == 0) return;
    if (shadow.size() == s.nPoint && std::memcmp(shadow.data(), host, s.nPoint * sizeof(double)) == 0) return;
    dev.Upload(host, s.nPoint);
    shadow.assign(host, host + s.nPoint);
    s.counters.turbulenceUp += s.nPoint * sizeof(double);
  };
  if (std::getenv("SU2_GPU_CHECK_STATE") != nullptr && muT != nullptr) {
    size_t bad = 0;
    for (size_t i = 0; i < s.nPoint; ++i) bad += !std::isfinite(muT[i]);
    std::fprintf(stderr, "SU2_GPU_CHECK_STATE: host eddy viscosity input: %zu non-finite of %zu, first %g %g %g\n", bad,
                 s.nPoint, muT[0], muT[1], muT[2]);
  }
  sync(s.muT, s.muTShadow, muT);
  sync(s.kineticEnergy, s.keShadow, kineticEnergy);
}

double* CFlowStateDevice::MuTDevice() {
  auto& s = *impl;
  if (s.muT.size() == 0) return nullptr;
  /*--- What the host uploaded before is not the current one any more. ---*/
  s.muTShadow.clear();
  return s.muT.get();
}

void CFlowStateDevice::SetTurbulenceInputsDevice(const double* deviceMuT) {
  auto& s = *impl;
  if (s.muT.size() == 0 || deviceMuT == nullptr) return;
  gpuErrChk(cudaMemcpy(s.muT.get(), deviceMuT, s.nPoint * sizeof(double), cudaMemcpyDeviceToDevice));
  /*--- The copy of the host that was uploaded before is not the current one any more. ---*/
  s.muTShadow.clear();
}

namespace {
/*--- Every stride-th value of a device array to a contiguous one (the first variable of a model of several). ---*/
__global__ void StridedCopyKernel(size_t n, const double* source, size_t stride, double* target) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) target[i] = source[i * stride];
}
}  // namespace

void CFlowStateDevice::SetTurbulenceInputsDevice(const double* deviceMuT, const double* deviceKineticEnergy,
                                                 size_t kineticEnergyStride) {
  auto& s = *impl;
  SetTurbulenceInputsDevice(deviceMuT);
  if (s.kineticEnergy.size() == 0 || deviceKineticEnergy == nullptr || s.nPoint == 0) return;
  StridedCopyKernel<<<Blocks(s.nPoint), BLOCK_SIZE>>>(s.nPoint, deviceKineticEnergy, kineticEnergyStride,
                                                      s.kineticEnergy.get());
  gpuErrChk(cudaGetLastError());
  s.keShadow.clear();
}

double* CFlowStateDevice::KineticEnergyDevice() {
  auto& s = *impl;
  if (s.kineticEnergy.size() == 0) return nullptr;
  s.keShadow.clear();
  return s.kineticEnergy.get();
}

void CFlowStateDevice::DownloadGradientRows(const double* gradient, double* hostGradient, size_t rowLength,
                                            size_t width) {
  auto& s = *impl;
  s.DownloadPrefix(s.stateRows, gradient, hostGradient, rowLength, width, s.counters.gradientRowsDown);
}

unsigned long CFlowStateDevice::ComputePrimitives(double* solution, const double* solutionOld, double* primitives,
                                                  double* velocity2) {
  auto& s = *impl;
  const auto& f = s.setup.fluid;
  PrimitiveArgs a;
  a.gamma = f.gamma;
  a.gammaMinusOne = f.gamma - 1.0;
  a.gasConstant = f.gasConstant;
  a.dTde = a.gammaMinusOne / f.gasConstant;
  a.cp = f.gamma / a.gammaMinusOne * f.gasConstant;
  a.viscous = s.setup.viscous;
  a.viscosity = f.viscosity;
  a.muConstant = f.muConstant;
  a.muRef = f.muRef;
  a.tRef = f.tRef;
  a.sRef = f.sRef;
  a.conductivity = f.conductivity;
  a.prandtlLam = f.prandtlLam;
  a.prandtlTurb = f.prandtlTurb;
  a.ktConstant = f.ktConstant;

  s.nonPhysical.Zero();
  const double* muT = s.setup.turbulent ? s.muT.get() : nullptr;
  const double* ke = s.setup.kineticEnergy ? s.kineticEnergy.get() : nullptr;
  if (s.nPoint > 0) {
    if (s.nDim == 2) {
      PrimitivesKernel<2><<<Blocks(s.nPoint), BLOCK_SIZE>>>(a, s.nPoint, solution, solutionOld, primitives, velocity2,
                                                              muT, ke, s.nonPhysical.get());
    } else {
      PrimitivesKernel<3><<<Blocks(s.nPoint), BLOCK_SIZE>>>(a, s.nPoint, solution, solutionOld, primitives, velocity2,
                                                              muT, ke, s.nonPhysical.get());
    }
    gpuErrChk(cudaGetLastError());
  }
  unsigned int count = 0;
  gpuErrChk(cudaMemcpy(&count, s.nonPhysical.get(), sizeof(count), cudaMemcpyDeviceToHost));
  s.counters.scalarsDown += sizeof(count);

  /*--- SU2_GPU_CHECK_STATE: report the non-finite primitives (a debugging aid, it copies the primitives). ---*/
  static const bool check = [] {
    const char* env = std::getenv("SU2_GPU_CHECK_STATE");
    return env != nullptr && *env != '\0' && std::strcmp(env, "0") != 0;
  }();
  if (check) {
    std::vector<double> prim(s.nPoint * s.nPrim), mu(s.muT.size());
    gpuErrChk(cudaMemcpy(prim.data(), primitives, prim.size() * sizeof(double), cudaMemcpyDeviceToHost));
    if (!mu.empty()) gpuErrChk(cudaMemcpy(mu.data(), s.muT.get(), mu.size() * sizeof(double), cudaMemcpyDeviceToHost));
    std::vector<size_t> bad(s.nPrim, 0);
    for (size_t i = 0; i < s.nPoint; ++i)
      for (size_t c = 0; c < s.nPrim; ++c) bad[c] += !std::isfinite(prim[i * s.nPrim + c]);
    double lo = 1e300, hi = -1e300;
    for (double x : mu) {
      lo = std::min(lo, x);
      hi = std::max(hi, x);
    }
    std::fprintf(stderr, "SU2_GPU_CHECK_STATE: non-physical %u, muT [%g, %g], non-finite per primitive:", count, lo, hi);
    for (size_t c = 0; c < s.nPrim; ++c) std::fprintf(stderr, " %zu", bad[c]);
    std::fprintf(stderr, "\n");
  }
  return count;
}

namespace {
template <int nDim>
void LaunchSpectralRadius(const CGeometryDevice& geometry, const GeomRef& g, size_t nPointDomain, const double* primitives,
                          double* lambda) {
  if (nPointDomain > 0) {
    JstLambdaEdgesKernel<nDim><<<Blocks(nPointDomain), BLOCK_SIZE>>>(g, nPointDomain, primitives, lambda);
    gpuErrChk(cudaGetLastError());
  }
  for (size_t iMarker = 0; iMarker < geometry.GetnMarker(); ++iMarker) {
    const auto marker = geometry.GetMarker(iMarker);
    if (!MarkerContributesToSpectralRadius(marker.kindBC) || marker.nVertex == 0) continue;
    JstLambdaBoundaryKernel<nDim><<<Blocks(marker.nVertex), BLOCK_SIZE>>>(marker.nVertex, marker.node, marker.normal,
                                                                          geometry.GetDomain(), primitives, lambda);
    gpuErrChk(cudaGetLastError());
  }
}
}  // namespace

void CFlowStateDevice::ComputeSpectralRadius(const double* primitives) {
  auto& s = *impl;
  const GeomRef g = s.Geom();
  if (s.nDim == 2) {
    LaunchSpectralRadius<2>(s.geometry, g, s.nPointDomain, primitives, s.lambda.get());
  } else {
    LaunchSpectralRadius<3>(s.geometry, g, s.nPointDomain, primitives, s.lambda.get());
  }
  s.Exchange(s.lambda.get(), 1, 1);
}

void CFlowStateDevice::ComputeSensor(const double* primitives, bool msw) {
  auto& s = *impl;
  const GeomRef g = s.Geom();
  if (s.nPointDomain > 0) {
    if (s.nDim == 2) {
      if (msw) {
        MswSensorKernel<2><<<Blocks(s.nPointDomain), BLOCK_SIZE>>>(g, s.nPointDomain, primitives, s.physBoundary.get(),
                                                                   s.sensor.get());
      } else {
        JstSensorKernel<2><<<Blocks(s.nPointDomain), BLOCK_SIZE>>>(g, s.nPointDomain, primitives, s.physBoundary.get(),
                                                                   s.sensor.get());
      }
    } else {
      if (msw) {
        MswSensorKernel<3><<<Blocks(s.nPointDomain), BLOCK_SIZE>>>(g, s.nPointDomain, primitives, s.physBoundary.get(),
                                                                   s.sensor.get());
      } else {
        JstSensorKernel<3><<<Blocks(s.nPointDomain), BLOCK_SIZE>>>(g, s.nPointDomain, primitives, s.physBoundary.get(),
                                                                   s.sensor.get());
      }
    }
    gpuErrChk(cudaGetLastError());
  }
  s.Exchange(s.sensor.get(), 1, 1);
}

void CFlowStateDevice::ComputeLaplacian(const double* solution, const double* primitives) {
  auto& s = *impl;
  const GeomRef g = s.Geom();
  if (s.nPointDomain > 0) {
    if (s.nDim == 2) {
      JstLaplacianKernel<2><<<Blocks(s.nPointDomain), BLOCK_SIZE>>>(g, s.nPointDomain, solution, primitives,
                                                                    s.physBoundary.get(), s.laplacian.get());
    } else {
      JstLaplacianKernel<3><<<Blocks(s.nPointDomain), BLOCK_SIZE>>>(g, s.nPointDomain, solution, primitives,
                                                                    s.physBoundary.get(), s.laplacian.get());
    }
    gpuErrChk(cudaGetLastError());
  }
  s.Exchange(s.laplacian.get(), s.nVar, s.nVar);
}

void CFlowStateDevice::ComputeSensorAndLaplacian(const double* solution, const double* primitives) {
  ComputeSensor(primitives, false);
  ComputeLaplacian(solution, primitives);
}

namespace {
template <int nDim>
void LaunchTimeStepRadius(const CGeometryDevice& geometry, const GeomRef& g, size_t nPointDomain, const double* solution,
                          const double* primitives, bool viscous, double gamma, double prandtlTurb, double* lambdaInv,
                          double* lambdaVisc) {
  if (nPointDomain > 0) {
    TimeStepEdgesKernel<nDim><<<Blocks(nPointDomain), BLOCK_SIZE>>>(g, nPointDomain, solution, primitives, viscous, gamma,
                                                                    prandtlTurb, lambdaInv, lambdaVisc);
    gpuErrChk(cudaGetLastError());
  }
  for (size_t iMarker = 0; iMarker < geometry.GetnMarker(); ++iMarker) {
    const auto marker = geometry.GetMarker(iMarker);
    if (!MarkerContributesToSpectralRadius(marker.kindBC) || marker.nVertex == 0) continue;
    TimeStepBoundaryKernel<nDim><<<Blocks(marker.nVertex), BLOCK_SIZE>>>(
        marker.nVertex, marker.node, marker.normal, geometry.GetDomain(), solution, primitives, viscous, gamma,
        prandtlTurb, lambdaInv, lambdaVisc);
    gpuErrChk(cudaGetLastError());
  }
}
}  // namespace

TimeStepRange CFlowStateDevice::ComputeTimeStep(const double* solution, const double* primitives,
                                                const double* localCFL) {
  auto& s = *impl;
  s.SyncLocalCFL(localCFL);

  const GeomRef g = s.Geom();
  const auto& st = s.setup;
  if (s.nDim == 2) {
    LaunchTimeStepRadius<2>(s.geometry, g, s.nPointDomain, solution, primitives, st.viscous, st.gamma, st.prandtlTurb,
                            s.lambdaInv.get(), s.lambdaVisc.get());
  } else {
    LaunchTimeStepRadius<3>(s.geometry, g, s.nPointDomain, solution, primitives, st.viscous, st.gamma, st.prandtlTurb,
                            s.lambdaInv.get(), s.lambdaVisc.get());
  }
  TimeStepKernel<<<REDUCE_GRID, REDUCE_BLOCK>>>(g, s.nPointDomain, s.localCFL.get(), s.lambdaInv.get(),
                                                s.lambdaVisc.get(), st.viscous, st.maxDeltaTime, s.deltaTime.get(),
                                                s.partialA.get(), s.partialB.get());
  gpuErrChk(cudaGetLastError());

  std::vector<double> lo(REDUCE_GRID), hi(REDUCE_GRID);
  gpuErrChk(cudaMemcpy(lo.data(), s.partialA.get(), REDUCE_GRID * sizeof(double), cudaMemcpyDeviceToHost));
  gpuErrChk(cudaMemcpy(hi.data(), s.partialB.get(), REDUCE_GRID * sizeof(double), cudaMemcpyDeviceToHost));
  s.counters.scalarsDown += 2 * REDUCE_GRID * sizeof(double);

  TimeStepRange range;
  for (int b = 0; b < REDUCE_GRID; ++b) {
    range.min = (lo[b] < range.min) ? lo[b] : range.min;
    range.max = (hi[b] > range.max) ? hi[b] : range.max;
  }
  return range;
}

CFLRange CFlowStateDevice::AdaptLocalCFL(const double* hostLocalCFL, const CFLAdaptRule<double>& rule,
                                         const double* turbRelaxation, double turbReduction, double* turbCFL,
                                         double* turbFlowCFL) {
  auto& s = *impl;
  s.SyncLocalCFL(hostLocalCFL);

  AdaptCFLKernel<<<REDUCE_GRID, REDUCE_BLOCK>>>(s.nPointDomain, rule, s.underRelaxation.get(), turbRelaxation,
                                                turbReduction, s.localCFL.get(), turbCFL, turbFlowCFL,
                                                s.partialA.get(), s.partialB.get(), s.partialC.get());
  gpuErrChk(cudaGetLastError());
  s.localCFLAdapted = true;

  std::vector<double> lo(REDUCE_GRID), hi(REDUCE_GRID), sum(REDUCE_GRID);
  gpuErrChk(cudaMemcpy(lo.data(), s.partialA.get(), REDUCE_GRID * sizeof(double), cudaMemcpyDeviceToHost));
  gpuErrChk(cudaMemcpy(hi.data(), s.partialB.get(), REDUCE_GRID * sizeof(double), cudaMemcpyDeviceToHost));
  gpuErrChk(cudaMemcpy(sum.data(), s.partialC.get(), REDUCE_GRID * sizeof(double), cudaMemcpyDeviceToHost));
  s.counters.scalarsDown += 3 * REDUCE_GRID * sizeof(double);

  CFLRange range;
  for (int b = 0; b < REDUCE_GRID; ++b) {
    range.min = (lo[b] < range.min) ? lo[b] : range.min;
    range.max = (hi[b] > range.max) ? hi[b] : range.max;
    range.sum += sum[b];
  }
  return range;
}

const double* CFlowStateDevice::UploadTurbulenceRelaxation(const double* host) {
  auto& s = *impl;
  s.turbRelaxation.Upload(host, s.nPoint);
  s.counters.turbulenceUp += s.nPoint * sizeof(double);
  return s.turbRelaxation.get();
}

void CFlowStateDevice::DownloadLocalCFL(double* host) {
  auto& s = *impl;
  if (!s.localCFLAdapted) return;
  gpuErrChk(cudaMemcpy(host, s.localCFL.get(), s.nPoint * sizeof(double), cudaMemcpyDeviceToHost));
  s.cflShadow.assign(host, host + s.nPoint);
  s.localCFLAdapted = false;
  s.counters.cflDown += s.nPoint * sizeof(double);
}

void CFlowStateDevice::LocalCFLModifiedOnHost() {
  auto& s = *impl;
  /*--- Otherwise the device holds the values of the last copy, the comparison with them finds a change. ---*/
  if (!s.localCFLAdapted) return;
  s.cflShadow.clear();
  s.localCFLAdapted = false;
}

double* CFlowStateDevice::UnderRelaxation() { return impl->underRelaxation.get(); }

void CFlowStateDevice::DownloadDeltaTime(double* host, size_t nPointDomain) {
  auto& s = *impl;
  gpuErrChk(cudaMemcpy(host, s.deltaTime.get(), nPointDomain * sizeof(double), cudaMemcpyDeviceToHost));
  s.counters.timeStepDown += nPointDomain * sizeof(double);
}

double* CFlowStateDevice::TruncError() {
  auto& s = *impl;
  if (s.truncError.size() == 0) {
    s.truncError.Resize(s.nPoint * s.nVar);
    s.truncError.Zero();
  }
  return s.truncError.get();
}

ResidualNorms CFlowStateDevice::PrepareImplicitSystem(su2mixedfloat* diagonal, double* residual, double* increment,
                                                      double* truncError) {
  auto& s = *impl;
  const GeomRef g = s.Geom();
#define SU2_PREPARE_LAUNCH(DIM, TRUNC)                                                                           \
  PrepareSystemKernel<DIM, TRUNC><<<REDUCE_GRID, REDUCE_BLOCK>>>(g, s.nPoint, s.nPointDomain, s.deltaTime.get(), \
                                                                 diagonal, residual, increment, truncError,      \
                                                                 s.partialA.get(), s.partialB.get(),             \
                                                                 s.partialIdx.get())
  /*--- The finest grid has its own instance, the same code as without the multigrid. ---*/
  if (s.nDim == 2) {
    if (truncError != nullptr) SU2_PREPARE_LAUNCH(2, true); else SU2_PREPARE_LAUNCH(2, false);
  } else {
    if (truncError != nullptr) SU2_PREPARE_LAUNCH(3, true); else SU2_PREPARE_LAUNCH(3, false);
  }
#undef SU2_PREPARE_LAUNCH
  gpuErrChk(cudaGetLastError());

  return s.FinishNorms();
}

ResidualNorms CFlowStateDevice::ExplicitUpdate(double* solution, const double* solutionOld, const double* residual,
                                               double alpha, const double* truncError) {
  auto& s = *impl;
  const GeomRef g = s.Geom();
#define SU2_EXPLICIT_LAUNCH(DIM, TRUNC)                                                                         \
  ExplicitUpdateKernel<DIM, TRUNC><<<REDUCE_GRID, REDUCE_BLOCK>>>(g, s.nPointDomain, s.deltaTime.get(), alpha, \
                                                                  solution, solutionOld, residual, truncError, \
                                                                  s.partialA.get(), s.partialB.get(),          \
                                                                  s.partialIdx.get())
  if (s.nDim == 2) {
    if (truncError != nullptr) SU2_EXPLICIT_LAUNCH(2, true); else SU2_EXPLICIT_LAUNCH(2, false);
  } else {
    if (truncError != nullptr) SU2_EXPLICIT_LAUNCH(3, true); else SU2_EXPLICIT_LAUNCH(3, false);
  }
#undef SU2_EXPLICIT_LAUNCH
  gpuErrChk(cudaGetLastError());
  auto norms = s.FinishNorms();
  s.Exchange(solution, s.nVar, s.nVar);
  return norms;
}

void CFlowStateDevice::DownloadOldRows(const double* solutionOld, double* hostSolutionOld) {
  auto& s = *impl;
  s.Download(s.oldRows, solutionOld, hostSolutionOld, s.nVar, s.counters.stateRowsDown);
}

void CFlowStateDevice::UploadOldRows(const double* hostSolutionOld, double* solutionOld) {
  auto& s = *impl;
  s.Upload(s.oldRows, hostSolutionOld, solutionOld, s.nVar, s.counters.oldRowsUp);
}

void CFlowStateDevice::DownloadTruncRows(const double* truncError, double* hostTruncError) {
  auto& s = *impl;
  s.Download(s.oldRows, truncError, hostTruncError, s.nVar, s.counters.stateRowsDown);
}

void CFlowStateDevice::UploadTruncRows(const double* hostTruncError, double* truncError) {
  auto& s = *impl;
  s.Upload(s.oldRows, hostTruncError, truncError, s.nVar, s.counters.oldRowsUp);
}

void CFlowStateDevice::UpdateSolution(double* solution, const double* solutionOld, const double* increment) {
  auto& s = *impl;
  if (s.nPointDomain > 0) {
    if (s.nDim == 2) {
      UpdateKernel<2><<<Blocks(s.nPointDomain), BLOCK_SIZE>>>(s.nPointDomain, s.setup.maxUpdateFraction, solution,
                                                              solutionOld, increment, s.underRelaxation.get());
    } else {
      UpdateKernel<3><<<Blocks(s.nPointDomain), BLOCK_SIZE>>>(s.nPointDomain, s.setup.maxUpdateFraction, solution,
                                                              solutionOld, increment, s.underRelaxation.get());
    }
    gpuErrChk(cudaGetLastError());
  }
  s.Exchange(solution, s.nVar, s.nVar);
}

void CFlowStateDevice::SetOldSolution(double* solutionOld, const double* solution) {
  auto& s = *impl;
  gpuErrChk(cudaMemcpy(solutionOld, solution, s.nPoint * s.nVar * sizeof(double), cudaMemcpyDeviceToDevice));
}

void CFlowStateDevice::SetWallMomentumOldToZero(double* solutionOld) {
  auto& s = *impl;
  if (s.nWall == 0) return;
  ZeroMomentumKernel<<<Blocks(s.nWall), BLOCK_SIZE>>>(solutionOld, s.nVar, s.nDim, s.wallPoints.get(), s.nWall);
  gpuErrChk(cudaGetLastError());
}

void CFlowStateDevice::DownloadStateRows(const double* solution, double* hostSolution, const double* primitives,
                                         double* hostPrimitives, const double* velocity2, double* hostVelocity2) {
  auto& s = *impl;
  s.Download(s.stateRows, solution, hostSolution, s.nVar, s.counters.stateRowsDown);
  s.Download(s.stateRows, primitives, hostPrimitives, s.nPrim, s.counters.stateRowsDown);
  s.Download(s.stateRows, velocity2, hostVelocity2, 1, s.counters.stateRowsDown);
}

void CFlowStateDevice::DownloadResidualRows(const double* residual, double* hostResidual) {
  auto& s = *impl;
  s.Download(s.residualRows, residual, hostResidual, s.nVar, s.counters.residualRowsDown);
}

void CFlowStateDevice::UploadResidualRows(const double* hostResidual, double* residual) {
  auto& s = *impl;
  s.Upload(s.residualRows, hostResidual, residual, s.nVar, s.counters.residualRowsUp);
}

}  // namespace flow_gpu

#endif  // SU2_ENABLE_GEOMETRY_DEVICE
