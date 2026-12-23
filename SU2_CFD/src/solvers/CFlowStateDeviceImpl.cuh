/*!
 * \file CFlowStateDeviceImpl.cuh
 * \brief State of flow_gpu::CFlowStateDevice and the helpers shared by the kernels of the two flow regimes.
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

#pragma once

#include <algorithm>
#include <cstring>
#include <limits>
#include <vector>

#include "../../include/solvers/CFlowStateDevice.hpp"
#include "../../../Common/include/linear_algebra/GPUComms.cuh"

namespace flow_gpu {
namespace detail {

constexpr int BLOCK_SIZE = 128;
constexpr int REDUCE_BLOCK = 256;
/*!< Blocks of the reductions: a fixed partition, independent of the number of points. */
constexpr int REDUCE_GRID = 64;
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

/*--- Geometry as the kernels read it. ---*/
struct GeomRef {
  const CGeometryDevice::PointIdx* nbrOuter;
  const CGeometryDevice::PointIdx* nbrIdx;
  const CGeometryDevice::EdgeIdx* edgeIdx;
  const double* normal;
  const double* volume;
  const double* periodicVolume;
};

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

}  // namespace detail

using namespace detail;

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
  /*--- Low dissipation Roe schemes. ---*/
  ENUM_ROELOWDISS roeKind = NO_ROELOWDISS;
  double roeConstDES = 0.0, roeInvTimeScale = 0.0;
  DevArray<double> roeDissipation, roeWallDist, roeMaxLength, vorticity, strain;
  /*--- Time levels of the dual time stepping, allocated by the first upload. ---*/
  DevArray<double> solutionTimeN, solutionTimeN1, densityTimeN, densityTimeN1;
  bool timeLevelsCurrent = false;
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
    nPrim = s.incompressible ? nDim + 10 : nDim + 9;
  }

  GeomRef Geom() const {
    const auto view = geometry.GetGeomView();
    return GeomRef{view.nbrOuter, view.nbrIdx, view.edgeIdx, view.normal, view.volume, view.periodicVolume};
  }

  /*--- Rows between the host and a device array, through the pinned staging of the set. ---*/
  void Download(RowSet& set, const double* dev, double* host, size_t nCol, size_t& counter);
  void Upload(RowSet& set, const double* host, double* dev, size_t nCol, size_t& counter);
  /*--- The first nCol entries of the rows of ld entries of a device array, to the host array of the same layout. ---*/
  void DownloadPrefix(RowSet& set, const double* dev, double* host, size_t ld, size_t nCol, size_t& counter);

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

/*--- The kernels of the incompressible regime (CFlowStateIncDevice.cu) for the methods that both regimes share. ---*/
namespace inc {
unsigned long ComputePrimitives(CFlowStateDevice::Impl& s, double* solution, const double* solutionOld,
                                double* primitives, double* velocity2);
void LaunchTimeStepRadius(CFlowStateDevice::Impl& s, const double* primitives);
void LaunchSpectralRadius(CFlowStateDevice::Impl& s, const double* primitives);
void LaunchSensor(CFlowStateDevice::Impl& s, const double* primitives);
void LaunchLaplacian(CFlowStateDevice::Impl& s, const double* solution);
void LaunchPrepareSystem(CFlowStateDevice::Impl& s, su2mixedfloat* diagonal, double* residual, double* increment,
                         double* truncError, const double* primitives);
void LaunchExplicitUpdate(CFlowStateDevice::Impl& s, double* solution, const double* solutionOld,
                          const double* residual, double alpha, const double* truncError, const double* primitives);
void LaunchUpdate(CFlowStateDevice::Impl& s, double* solution, const double* solutionOld, const double* increment);
void LaunchDualTime(CFlowStateDevice::Impl& s, const double* solution, const double* primitives, double timeStep,
                    double* residual, su2mixedfloat* diagonal);
}  // namespace inc

}  // namespace flow_gpu
