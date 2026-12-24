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

#include "../../../Common/include/containers/CDeviceBuffer.hpp"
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

/*--- The norms of the nVar residuals of the points of one thread, then of its block (see ReduceNorms). ---*/
template <int nVar>
struct NormAccumulator {
  double sum[nVar], mx[nVar];
  unsigned long idx[nVar];

  __device__ void Init() {
    for (int v = 0; v < nVar; ++v) {
      sum[v] = 0.0;
      mx[v] = 0.0;
      idx[v] = NO_POINT;
    }
  }

  __device__ void Add(int v, double value, unsigned long point) {
    const double a = fabs(value);
    sum[v] += a * a;
    if (a > mx[v]) {
      mx[v] = a;
      idx[v] = point;
    }
  }

  /*--- Called once by every thread of the block. ---*/
  __device__ void Reduce(double* partialSum, double* partialMax, unsigned long* partialIdx) {
    __shared__ double sSum[nVar][REDUCE_BLOCK];
    __shared__ double sMax[nVar][REDUCE_BLOCK];
    __shared__ unsigned long sIdx[nVar][REDUCE_BLOCK];
    for (int v = 0; v < nVar; ++v) {
      sSum[v][threadIdx.x] = sum[v];
      sMax[v][threadIdx.x] = mx[v];
      sIdx[v][threadIdx.x] = idx[v];
    }
    ReduceNorms<nVar>(sSum, sMax, sIdx, partialSum, partialMax, partialIdx);
  }
};

/*--- Rows of an array that are exchanged with the host. ---*/
struct RowSet {
  std::vector<unsigned long> rows;
  CDeviceBuffer<unsigned long> deviceRows;
  CDeviceBuffer<double> devicePack;
  CPinnedBuffer<double> hostPack;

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

  CDeviceBuffer<uint8_t> physBoundary;
  CDeviceBuffer<double> lambdaInv, lambdaVisc, deltaTime, localCFL, underRelaxation;
  CDeviceBuffer<double> turbRelaxation;  // of a turbulence model of the host (CFL adaption), allocated on first use
  bool localCFLAdapted = false;     // the device CFL numbers are newer than the host ones (CFL adaption)
  CDeviceBuffer<double> lambda, sensor, laplacian;
  /*--- Low dissipation Roe schemes. ---*/
  ENUM_ROELOWDISS roeKind = NO_ROELOWDISS;
  double roeConstDES = 0.0, roeInvTimeScale = 0.0;
  CDeviceBuffer<double> roeDissipation, roeWallDist, roeMaxLength, vorticity, strain;
  /*--- Time levels of the dual time stepping, allocated by the first upload. ---*/
  CDeviceBuffer<double> solutionTimeN, solutionTimeN1, densityTimeN, densityTimeN1;
  bool timeLevelsCurrent = false;
  CDeviceBuffer<double> truncError;  // multigrid forcing term of the coarse grids, allocated on first use
  CDeviceBuffer<double> muT, kineticEnergy;
  CDeviceBuffer<unsigned int> nonPhysical;
  CDeviceBuffer<double> partialA, partialB, partialC;
  CDeviceBuffer<unsigned long> partialIdx;
  CDeviceBuffer<unsigned long> wallPoints;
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

  /*--- Widens [lo, hi] with the per block minima and maxima that a kernel left in partialA and partialB. ---*/
  void CombineMinMax(double& lo, double& hi) {
    std::vector<double> partialMin(REDUCE_GRID), partialMax(REDUCE_GRID);
    gpuErrChk(cudaMemcpy(partialMin.data(), partialA.get(), REDUCE_GRID * sizeof(double), cudaMemcpyDeviceToHost));
    gpuErrChk(cudaMemcpy(partialMax.data(), partialB.get(), REDUCE_GRID * sizeof(double), cudaMemcpyDeviceToHost));
    counters.scalarsDown += 2 * REDUCE_GRID * sizeof(double);
    for (int b = 0; b < REDUCE_GRID; ++b) {
      lo = (partialMin[b] < lo) ? partialMin[b] : lo;
      hi = (partialMax[b] > hi) ? partialMax[b] : hi;
    }
  }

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

namespace detail {

/*--- The kernels that both regimes share. A regime is described by
 *    - a spectral model: the number of primitives beyond nDim, the speed of sound of an edge and of a vertex, and the
 *      viscous coefficient (to be multiplied by the squared area) of an edge and of a vertex,
 *    - a time term: what Vol/dt adds to a diagonal block,
 *    - an explicit residual: the residual of a point that the explicit update applies. ---*/

/*--- Inviscid and viscous spectral radius of the domain points from their edges (SetTime_Step_impl), one thread per
 *    point, the neighbors in the order of the adjacency. ---*/
template <int nDim, class Model>
__global__ void SpectralEdgesKernel(GeomRef g, size_t nPointDomain, Model model, const double* solution,
                                    const double* primitives, bool viscous, double* lambdaInv, double* lambdaVisc) {
  constexpr int nPrim = nDim + Model::PRIM_EXTRA;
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
    const double meanSoundSpeed = model.template EdgeSoundSpeed<nDim>(vi, vj) * sqrt(area2);
    sumInv += fabs(meanProjVel) + meanSoundSpeed;

    if (!viscous) continue;
    sumVisc += model.template EdgeViscous<nDim>(vi, vj, solution, i, j) * area2;
  }
  lambdaInv[i] = sumInv;
  if (viscous) lambdaVisc[i] = sumVisc;
}

/*--- The vertices of one marker add to the spectral radius of their (domain) points. A point is once in a marker. ---*/
template <int nDim, class Model>
__global__ void SpectralBoundaryKernel(size_t nVertex, const unsigned long* node, const double* vertexNormal,
                                       const uint8_t* domain, Model model, const double* solution,
                                       const double* primitives, bool viscous, double* lambdaInv, double* lambdaVisc) {
  constexpr int nPrim = nDim + Model::PRIM_EXTRA;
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
  const double soundSpeed = model.template SoundSpeed<nDim>(vi) * sqrt(area2);
  lambdaInv[i] += fabs(proj) + soundSpeed;

  if (!viscous) return;
  lambdaVisc[i] += model.template VertexViscous<nDim>(vi, solution, i) * area2;
}

/*--- The right hand side -(residual), the zero initial guess, the time term in the diagonal, and the norms (domain
 *    points). The rows of the halo points are zeroed. ---*/
template <int nDim, bool kTrunc, class TimeTerm>
__global__ void PrepareSystemKernel(GeomRef g, size_t nPoint, size_t nPointDomain, const double* deltaTime,
                                    TimeTerm timeTerm, su2mixedfloat* diagonal, double* residual, double* increment,
                                    double* truncError, double* partialSum, double* partialMax,
                                    unsigned long* partialIdx) {
  constexpr int nVar = nDim + 2;
  constexpr int blk = nVar * nVar;
  NormAccumulator<nVar> norms;
  norms.Init();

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
      timeTerm.template Add<nDim>(i, vol, dt, d);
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
      norms.Add(v, rhs, i);
    }
  }

  norms.Reduce(partialSum, partialMax, partialIdx);
}

/*--- Update of the explicit schemes (CFVMFlowSolverBase::Explicit_Iteration_impl): the new solution is the old one
 *    minus alpha * dt / Vol * residual (CVariable::AddSolution), and the norms of that residual of the domain points.
 *    With the truncation error of the multigrid (coarse grids) the residual is the sum of the two. ---*/
template <int nDim, bool kTrunc, class Residual>
__global__ void ExplicitUpdateKernel(GeomRef g, size_t nPointDomain, const double* deltaTime, double alpha,
                                     Residual explicitResidual, double* solution, const double* solutionOld,
                                     const double* residual, const double* truncError, double* partialSum,
                                     double* partialMax, unsigned long* partialIdx) {
  constexpr int nVar = nDim + 2;
  NormAccumulator<nVar> norms;
  norms.Init();

  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < nPointDomain;
       i += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const double vol = g.volume[i] + g.periodicVolume[i];
    const double delta = deltaTime[i] / vol;
    const double* uo = solutionOld + i * nVar;
    double* u = solution + i * nVar;

    double res[nVar];
    explicitResidual.template Get<nDim, kTrunc>(i, residual + i * nVar, truncError, res);

    for (int v = 0; v < nVar; ++v) {
      u[v] = uo[v] + (-res[v] * delta * alpha);
      norms.Add(v, res[v], i);
    }
  }

  norms.Reduce(partialSum, partialMax, partialIdx);
}

}  // namespace detail

/*--- Spectral radius of the domain points: edges, then the vertices of the markers that contribute. Without viscous
 *    terms lambdaVisc is not used. ---*/
template <int nDim, class Model>
void LaunchSpectralKernels(CFlowStateDevice::Impl& s, const Model& model, const double* solution,
                           const double* primitives, bool viscous, double* lambdaInv, double* lambdaVisc) {
  if (s.nPointDomain > 0) {
    SpectralEdgesKernel<nDim><<<Blocks(s.nPointDomain), BLOCK_SIZE>>>(s.Geom(), s.nPointDomain, model, solution,
                                                                      primitives, viscous, lambdaInv, lambdaVisc);
    gpuErrChk(cudaGetLastError());
  }
  for (size_t iMarker = 0; iMarker < s.geometry.GetnMarker(); ++iMarker) {
    const auto marker = s.geometry.GetMarker(iMarker);
    if (!MarkerContributesToSpectralRadius(marker.kindBC) || marker.nVertex == 0) continue;
    SpectralBoundaryKernel<nDim><<<Blocks(marker.nVertex), BLOCK_SIZE>>>(
        marker.nVertex, marker.node, marker.normal, s.geometry.GetDomain(), model, solution, primitives, viscous,
        lambdaInv, lambdaVisc);
    gpuErrChk(cudaGetLastError());
  }
}

template <class Model>
void LaunchSpectral(CFlowStateDevice::Impl& s, const Model& model, const double* solution, const double* primitives,
                    bool viscous, double* lambdaInv, double* lambdaVisc) {
  if (s.nDim == 2) {
    LaunchSpectralKernels<2>(s, model, solution, primitives, viscous, lambdaInv, lambdaVisc);
  } else {
    LaunchSpectralKernels<3>(s, model, solution, primitives, viscous, lambdaInv, lambdaVisc);
  }
}

/*--- The finest grid has its own instance (kTrunc false), the same code as without the multigrid. ---*/
template <int nDim, bool kTrunc, class TimeTerm>
void LaunchPrepareKernel(CFlowStateDevice::Impl& s, const TimeTerm& timeTerm, su2mixedfloat* diagonal, double* residual,
                         double* increment, double* truncError) {
  PrepareSystemKernel<nDim, kTrunc><<<REDUCE_GRID, REDUCE_BLOCK>>>(
      s.Geom(), s.nPoint, s.nPointDomain, s.deltaTime.get(), timeTerm, diagonal, residual, increment, truncError,
      s.partialA.get(), s.partialB.get(), s.partialIdx.get());
}

template <class TimeTerm>
void LaunchPrepare(CFlowStateDevice::Impl& s, const TimeTerm& timeTerm, su2mixedfloat* diagonal, double* residual,
                   double* increment, double* truncError) {
  const bool trunc = truncError != nullptr;
  if (s.nDim == 2) {
    if (trunc) LaunchPrepareKernel<2, true>(s, timeTerm, diagonal, residual, increment, truncError);
    else LaunchPrepareKernel<2, false>(s, timeTerm, diagonal, residual, increment, truncError);
  } else {
    if (trunc) LaunchPrepareKernel<3, true>(s, timeTerm, diagonal, residual, increment, truncError);
    else LaunchPrepareKernel<3, false>(s, timeTerm, diagonal, residual, increment, truncError);
  }
  gpuErrChk(cudaGetLastError());
}

template <int nDim, bool kTrunc, class Residual>
void LaunchExplicitKernel(CFlowStateDevice::Impl& s, const Residual& explicitResidual, double* solution,
                          const double* solutionOld, const double* residual, double alpha, const double* truncError) {
  ExplicitUpdateKernel<nDim, kTrunc><<<REDUCE_GRID, REDUCE_BLOCK>>>(
      s.Geom(), s.nPointDomain, s.deltaTime.get(), alpha, explicitResidual, solution, solutionOld, residual, truncError,
      s.partialA.get(), s.partialB.get(), s.partialIdx.get());
}

template <class Residual>
void LaunchExplicit(CFlowStateDevice::Impl& s, const Residual& explicitResidual, double* solution,
                    const double* solutionOld, const double* residual, double alpha, const double* truncError) {
  const bool trunc = truncError != nullptr;
  if (s.nDim == 2) {
    if (trunc) LaunchExplicitKernel<2, true>(s, explicitResidual, solution, solutionOld, residual, alpha, truncError);
    else LaunchExplicitKernel<2, false>(s, explicitResidual, solution, solutionOld, residual, alpha, truncError);
  } else {
    if (trunc) LaunchExplicitKernel<3, true>(s, explicitResidual, solution, solutionOld, residual, alpha, truncError);
    else LaunchExplicitKernel<3, false>(s, explicitResidual, solution, solutionOld, residual, alpha, truncError);
  }
  gpuErrChk(cudaGetLastError());
}

/*--- The kernels of the incompressible regime (CFlowStateIncDevice.cu) for the methods that both regimes share. ---*/
namespace inc {
unsigned long ComputePrimitives(CFlowStateDevice::Impl& s, double* solution, const double* solutionOld,
                                double* primitives, double* velocity2);
/*--- As LaunchSpectral with the incompressible speed of sound. ---*/
void LaunchSpectralRadius(CFlowStateDevice::Impl& s, const double* primitives, bool viscous, double* lambdaInv,
                          double* lambdaVisc);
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
