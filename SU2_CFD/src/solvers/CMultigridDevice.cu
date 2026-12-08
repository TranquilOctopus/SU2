/*!
 * \file CMultigridDevice.cu
 * \brief Device kernels of the transfer operators of the multigrid, see CMultigridDevice.hpp.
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

#include "../../include/solvers/CMultigridDevice.hpp"

#ifdef SU2_ENABLE_GEOMETRY_DEVICE

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

#include "../../../Common/include/linear_algebra/GPUComms.cuh"

namespace mg_gpu {

/*--- Compare, host side. ---*/

void DiffStats::Merge(const DiffStats& other) {
  n += other.n;
  nBitwise += other.nBitwise;
  nSignZero += other.nSignZero;
  nNonFinite += other.nNonFinite;
  maxAbs = std::max(maxAbs, other.maxAbs);
  if (other.maxRel > maxRel) {
    maxRel = other.maxRel;
    worst = other.worst;
  }
}

DiffStats Compare(const double* cpu, const double* dev, size_t n) {
  DiffStats s;
  s.n = n;
  for (size_t i = 0; i < n; ++i) {
    uint64_t a, b;
    std::memcpy(&a, &cpu[i], sizeof(a));
    std::memcpy(&b, &dev[i], sizeof(b));
    if (a == b) continue;
    ++s.nBitwise;
    if (cpu[i] == dev[i]) {
      ++s.nSignZero;  // +0 versus -0
      continue;
    }
    if (!std::isfinite(cpu[i]) || !std::isfinite(dev[i])) {
      ++s.nNonFinite;
      s.maxAbs = HUGE_VAL;
      s.maxRel = HUGE_VAL;
      s.worst = i;
      continue;
    }
    const double d = std::fabs(cpu[i] - dev[i]);
    const double m = std::max(std::fabs(cpu[i]), std::fabs(dev[i]));
    s.maxAbs = std::max(s.maxAbs, d);
    const double rel = d / m;
    if (rel > s.maxRel) {
      s.maxRel = rel;
      s.worst = i;
    }
  }
  return s;
}

namespace {

constexpr int BLOCK_SIZE = 128;
constexpr int MAXV = 8;  // most variables of a row (compressible flow has nDim + 2 <= 5)

inline unsigned Blocks(size_t n) { return static_cast<unsigned>((n + BLOCK_SIZE - 1) / BLOCK_SIZE); }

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
  void Upload(const T* host, size_t n) {
    Resize(n);
    if (n > 0) gpuErrChk(cudaMemcpy(ptr_, host, n * sizeof(T), cudaMemcpyHostToDevice));
  }
  void Download(T* host, size_t n) const {
    if (n > 0) gpuErrChk(cudaMemcpy(host, ptr_, n * sizeof(T), cudaMemcpyDeviceToHost));
  }
  T* get() const { return ptr_; }
  size_t size() const { return n_; }
};

/*--- Kernels. One thread per point, the sums over the children and the neighbours run in the order of the host. ---*/

__global__ void RestrictKernel(size_t nDomain, size_t nVar, size_t nDim, const unsigned long* cOuter,
                               const unsigned long* cIdx, const double* volF, const double* volC, const double* fine,
                               const uint8_t* wall, const double* rho, size_t rhoStride, double* coarse) {
  const size_t c = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (c >= nDomain) return;
  double acc[MAXV];
  for (size_t v = 0; v < nVar; ++v) acc[v] = 0.0;
  /*--- gcc: one division per coarse point, w = volume * scale, acc = fma(w, fine, acc). ---*/
  const double scale = __ddiv_rn(1.0, volC[c]);
  for (unsigned long k = cOuter[c]; k < cOuter[c + 1]; ++k) {
    const size_t f = cIdx[k];
    const double w = __dmul_rn(volF[f], scale);
    for (size_t v = 0; v < nVar; ++v) acc[v] = __fma_rn(w, fine[f * nVar + v], acc[v]);
  }
  /*--- No-slip wall: Solution(c, 1 + d) = density * 0.0. ---*/
  if (wall[c]) {
    for (size_t d = 0; d < nDim; ++d) acc[1 + d] = __dmul_rn(rho[c * rhoStride], 0.0);
  }
  for (size_t v = 0; v < nVar; ++v) coarse[c * nVar + v] = acc[v];
}

/*--- MultigridProjectEulerWall for the vertices of one marker (domain vertices with a usable normal). ---*/
__global__ void EulerProjectKernel(size_t n, size_t nVar, size_t nDim, const unsigned long* node, const double* un,
                                   double* sol) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  double* s = sol + node[i] * nVar + 1;
  const double* u = un + i * nDim;
  /*--- As compiled by gcc with -ffast-math: no 0.0 + start value, the third product is fused in 3D. ---*/
  double mn = __dadd_rn(__dmul_rn(s[0], u[0]), __dmul_rn(s[1], u[1]));
  if (nDim == 3) mn = __fma_rn(s[2], u[2], mn);
  for (size_t d = 0; d < nDim; ++d) s[d] = __fma_rn(-mn, u[d], s[d]);
}

/*--- SetRestricted_EddyVisc: coarse = sum over the children of eddy * area_child / area_parent. ---*/
__global__ void EddyViscosityKernel(size_t nDomain, const unsigned long* cOuter, const unsigned long* cIdx,
                                    const double* volF, const double* volC, const double* fine, const uint8_t* wall,
                                    double* coarse) {
  const size_t c = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (c >= nDomain) return;
  double acc = 0.0;
  for (unsigned long k = cOuter[c]; k < cOuter[c + 1]; ++k) {
    const size_t f = cIdx[k];
    acc += fine[f] * volF[f] / volC[c];
  }
  coarse[c] = wall[c] ? 0.0 : acc;
}

/*--- The restriction of one variable of the solution (CSolver::MultigridRestriction: one division per coarse point,
 *    w = volume * scale, acc = fma(w, fine, acc)), read from every stride-th value of the fine array. ---*/
__global__ void KineticEnergyKernel(size_t nDomain, const unsigned long* cOuter, const unsigned long* cIdx,
                                    const double* volF, const double* volC, const double* fine, size_t fineStride,
                                    double* coarse) {
  const size_t c = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (c >= nDomain) return;
  double acc = 0.0;
  const double scale = __ddiv_rn(1.0, volC[c]);
  for (unsigned long k = cOuter[c]; k < cOuter[c + 1]; ++k) {
    const size_t f = cIdx[k];
    const double w = __dmul_rn(volF[f], scale);
    acc = __fma_rn(w, fine[f * fineStride], acc);
  }
  coarse[c] = acc;
}

__global__ void ResidualTermKernel(size_t nDomain, size_t nVar, const double* trunc, double* res) {
  const size_t p = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (p >= nDomain) return;
  for (size_t v = 0; v < nVar; ++v) res[p * nVar + v] = __dadd_rn(res[p * nVar + v], trunc[p * nVar + v]);
}

__global__ void ForcingKernel(size_t nPoint, size_t nDomain, size_t nVar, size_t nDim, double factor,
                              const unsigned long* cOuter, const unsigned long* cIdx, const double* fineRes,
                              const uint8_t* wall, const double* coarseRes, double* trunc) {
  const size_t c = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (c >= nPoint) return;
  double t[MAXV];
  if (c < nDomain) {
    double acc[MAXV];
    for (size_t v = 0; v < nVar; ++v) acc[v] = 0.0;
    for (unsigned long k = cOuter[c]; k < cOuter[c + 1]; ++k) {
      const size_t f = cIdx[k];
      for (size_t v = 0; v < nVar; ++v) acc[v] = __fma_rn(factor, fineRes[f * nVar + v], acc[v]);
    }
    /*--- The truncation error was set to zero and the sum added to it. ---*/
    for (size_t v = 0; v < nVar; ++v) t[v] = __dadd_rn(0.0, acc[v]);
  } else {
    for (size_t v = 0; v < nVar; ++v) t[v] = trunc[c * nVar + v];
  }
  if (wall[c]) {
    for (size_t d = 0; d < nDim; ++d) t[1 + d] = 0.0;
  }
  if (c < nDomain) {
    for (size_t v = 0; v < nVar; ++v) t[v] = __dsub_rn(t[v], coarseRes[c * nVar + v]);
  }
  for (size_t v = 0; v < nVar; ++v) trunc[c * nVar + v] = t[v];
}

__global__ void ProlongKernel(size_t nDomain, size_t nVar, const unsigned long* cOuter, const unsigned long* cIdx,
                              const double* volF, const double* volC, const double* fine, const double* coarse,
                              double* solOld) {
  const size_t c = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (c >= nDomain) return;
  double acc[MAXV];
  for (size_t v = 0; v < nVar; ++v) acc[v] = 0.0;
  /*--- gcc hoists the reciprocal of the parent volume: weight = child volume * (1 / parent volume). ---*/
  const double rp = __ddiv_rn(1.0, volC[c]);
  for (unsigned long k = cOuter[c]; k < cOuter[c + 1]; ++k) {
    const size_t f = cIdx[k];
    const double w = __dmul_rn(volF[f], rp);
    for (size_t v = 0; v < nVar; ++v) acc[v] = __fma_rn(-fine[f * nVar + v], w, acc[v]);
  }
  for (size_t v = 0; v < nVar; ++v) solOld[c * nVar + v] = __dadd_rn(acc[v], coarse[c * nVar + v]);
}

/*--- Correction zero at no-slip walls: SetVelocity_Old(zero) = 0.0 * Solution(c, 0). ---*/
__global__ void WallCorrectionKernel(size_t nPoint, size_t nVar, size_t nDim, const uint8_t* wall, const double* coarse,
                                     double* solOld) {
  const size_t c = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (c >= nPoint || !wall[c]) return;
  for (size_t d = 0; d < nDim; ++d) solOld[c * nVar + 1 + d] = __dmul_rn(0.0, coarse[c * nVar]);
}

__global__ void ScatterKernel(size_t nPoint, size_t nVar, const unsigned long* cOuter, const unsigned long* cIdx,
                              const double* solOld, double* fineRes) {
  const size_t c = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (c >= nPoint) return;
  for (unsigned long k = cOuter[c]; k < cOuter[c + 1]; ++k) {
    const size_t f = cIdx[k];
    for (size_t v = 0; v < nVar; ++v) fineRes[f * nVar + v] = solOld[c * nVar + v];
  }
}

__global__ void SmoothSumKernel(size_t nDomain, size_t nVar, const CGeometryDevice::PointIdx* nbrOuter,
                                const CGeometryDevice::PointIdx* nbrIdx, const double* res, double* sum) {
  const size_t p = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (p >= nDomain) return;
  double acc[MAXV];
  for (size_t v = 0; v < nVar; ++v) acc[v] = 0.0;
  for (auto k = nbrOuter[p]; k < nbrOuter[p + 1]; ++k) {
    const size_t j = nbrIdx[k];
    for (size_t v = 0; v < nVar; ++v) acc[v] = __dadd_rn(acc[v], res[j * nVar + v]);
  }
  for (size_t v = 0; v < nVar; ++v) sum[p * nVar + v] = acc[v];
}

__global__ void SmoothUpdateKernel(size_t nDomain, size_t nVar, double coeff, const CGeometryDevice::PointIdx* nbrOuter,
                                   const double* sum, const double* old, double* res) {
  const size_t p = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (p >= nDomain) return;
  const double nNeigh = static_cast<double>(nbrOuter[p + 1] - nbrOuter[p]);
  const double denom = __fma_rn(coeff, nNeigh, 1.0);
  const double factor = __ddiv_rn(1.0, denom);
  for (size_t v = 0; v < nVar; ++v)
    res[p * nVar + v] = __dmul_rn(__fma_rn(coeff, sum[p * nVar + v], old[p * nVar + v]), factor);
}

__global__ void RestoreKernel(size_t n, size_t nVar, const unsigned long* node, const double* old, double* res) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const size_t p = node[i];
  for (size_t v = 0; v < nVar; ++v) res[p * nVar + v] = old[p * nVar + v];
}

__global__ void SetCorrectionKernel(size_t nDomain, size_t nVar, double factor, double* res, double* sol) {
  const size_t p = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (p >= nDomain) return;
  for (size_t v = 0; v < nVar; ++v) {
    double r = res[p * nVar + v];
    /*--- Prevent a fine grid divergence due to a coarse grid divergence. ---*/
    if (r != r) {
      r = 0.0;
      res[p * nVar + v] = r;
    }
    sol[p * nVar + v] = __fma_rn(factor, r, sol[p * nVar + v]);
  }
}

}  // namespace

struct CTransitionDevice::Impl {
  const CGeometryDevice& fineGeo;
  const CGeometryDevice& coarseGeo;
  size_t nDim, nVar, nFine, nCoarse, nFineDomain, nCoarseDomain;
  size_t bytes = 0;
  bool haloOk = false;

  DevArray<unsigned long> childOuter, childIdx, parent, fineBoundary;
  DevArray<uint8_t> wall;
  struct EulerWall {
    size_t n = 0;
    DevArray<unsigned long> node;
    DevArray<double> un;
  };
  std::vector<std::unique_ptr<EulerWall>> euler;
  DevArray<double> smoothOld, smoothSum;           // scratch of the smoother (fine rows)
  DevArray<double> s0, s1, s2, s3, s4;             // scratch of the host wrappers

  Impl(const TransitionHostData& d, const CGeometryDevice& fine, const CGeometryDevice& coarse)
      : fineGeo(fine),
        coarseGeo(coarse),
        nDim(d.nDim),
        nVar(d.nVar),
        nFine(d.nFine),
        nCoarse(d.nCoarse),
        nFineDomain(d.nFineDomain),
        nCoarseDomain(d.nCoarseDomain) {
    childOuter.Upload(d.childOuter.data(), d.childOuter.size());
    childIdx.Upload(d.childIdx.data(), d.childIdx.size());
    parent.Upload(d.parent.data(), d.parent.size());
    wall.Upload(d.wallFlag.data(), d.wallFlag.size());
    fineBoundary.Upload(d.fineBoundary.data(), d.fineBoundary.size());
    bytes = (d.childOuter.size() + d.childIdx.size() + d.parent.size() + d.fineBoundary.size()) * sizeof(unsigned long) +
            d.wallFlag.size();
    for (const auto& w : d.eulerWalls) {
      euler.emplace_back(new EulerWall());
      auto& e = *euler.back();
      e.n = w.node.size();
      e.node.Upload(w.node.data(), w.node.size());
      e.un.Upload(w.unitNormal.data(), w.unitNormal.size());
      bytes += w.node.size() * sizeof(unsigned long) + w.unitNormal.size() * sizeof(double);
    }
    haloOk = fine.GetHalo().IsComplete() && coarse.GetHalo().IsComplete();
  }

  void ProjectEulerWalls(double* sol) {
    for (auto& e : euler) {
      if (e->n == 0) continue;
      EulerProjectKernel<<<Blocks(e->n), BLOCK_SIZE>>>(e->n, nVar, nDim, e->node.get(), e->un.get(), sol);
      gpuErrChk(cudaPeekAtLastError());
    }
  }
};

CTransitionDevice::CTransitionDevice(const TransitionHostData& data, const CGeometryDevice& fine,
                                     const CGeometryDevice& coarse)
    : impl(new Impl(data, fine, coarse)) {}

CTransitionDevice::~CTransitionDevice() = default;

size_t CTransitionDevice::GetnPointFine() const { return impl->nFine; }
size_t CTransitionDevice::GetnPointCoarse() const { return impl->nCoarse; }
size_t CTransitionDevice::GetnVar() const { return impl->nVar; }
bool CTransitionDevice::HaloComplete() const { return impl->haloOk; }
size_t CTransitionDevice::GetBytes() const { return impl->bytes; }

void CTransitionDevice::RestrictSolution(const double* fineSol, const double* coarseDensity, double* coarseSol,
                                         size_t densityStride) {
  auto& m = *impl;
  if (m.nCoarseDomain > 0) {
    RestrictKernel<<<Blocks(m.nCoarseDomain), BLOCK_SIZE>>>(
        m.nCoarseDomain, m.nVar, m.nDim, m.childOuter.get(), m.childIdx.get(), m.fineGeo.GetGeomView().volume,
        m.coarseGeo.GetGeomView().volume, fineSol, m.wall.get(), coarseDensity, densityStride, coarseSol);
    gpuErrChk(cudaPeekAtLastError());
  }
  m.ProjectEulerWalls(coarseSol);
  if (m.haloOk) m.coarseGeo.GetHalo().Exchange(coarseSol, m.nVar, m.nVar);
}

void CTransitionDevice::RestrictEddyViscosity(const double* fineMuT, double* coarseMuT) {
  auto& m = *impl;
  if (m.nCoarseDomain > 0) {
    EddyViscosityKernel<<<Blocks(m.nCoarseDomain), BLOCK_SIZE>>>(
        m.nCoarseDomain, m.childOuter.get(), m.childIdx.get(), m.fineGeo.GetGeomView().volume,
        m.coarseGeo.GetGeomView().volume, fineMuT, m.wall.get(), coarseMuT);
    gpuErrChk(cudaPeekAtLastError());
  }
  if (m.haloOk) m.coarseGeo.GetHalo().Exchange(coarseMuT, 1, 1);
}

void CTransitionDevice::RestrictKineticEnergy(const double* fineSolution, size_t fineStride, double* coarseKineticEnergy) {
  auto& m = *impl;
  if (m.nCoarseDomain > 0) {
    KineticEnergyKernel<<<Blocks(m.nCoarseDomain), BLOCK_SIZE>>>(
        m.nCoarseDomain, m.childOuter.get(), m.childIdx.get(), m.fineGeo.GetGeomView().volume,
        m.coarseGeo.GetGeomView().volume, fineSolution, fineStride, coarseKineticEnergy);
    gpuErrChk(cudaPeekAtLastError());
  }
  if (m.haloOk) m.coarseGeo.GetHalo().Exchange(coarseKineticEnergy, 1, 1);
}

void CTransitionDevice::AddResidualTerm(const double* fineTrunc, double* fineRes) {
  auto& m = *impl;
  if (m.nFineDomain == 0) return;
  ResidualTermKernel<<<Blocks(m.nFineDomain), BLOCK_SIZE>>>(m.nFineDomain, m.nVar, fineTrunc, fineRes);
  gpuErrChk(cudaPeekAtLastError());
}

void CTransitionDevice::ForcingTerm(double factor, const double* fineRes, const double* coarseRes,
                                    double* coarseTrunc) {
  auto& m = *impl;
  if (m.nCoarse == 0) return;
  ForcingKernel<<<Blocks(m.nCoarse), BLOCK_SIZE>>>(m.nCoarse, m.nCoarseDomain, m.nVar, m.nDim, factor,
                                                   m.childOuter.get(), m.childIdx.get(), fineRes, m.wall.get(),
                                                   coarseRes, coarseTrunc);
  gpuErrChk(cudaPeekAtLastError());
}

void CTransitionDevice::ProlongCorrection(const double* fineSol, const double* coarseSol, double* coarseSolOld,
                                          double* fineRes) {
  auto& m = *impl;
  if (m.nCoarseDomain > 0) {
    ProlongKernel<<<Blocks(m.nCoarseDomain), BLOCK_SIZE>>>(
        m.nCoarseDomain, m.nVar, m.childOuter.get(), m.childIdx.get(), m.fineGeo.GetGeomView().volume,
        m.coarseGeo.GetGeomView().volume, fineSol, coarseSol, coarseSolOld);
    gpuErrChk(cudaPeekAtLastError());
  }
  m.ProjectEulerWalls(coarseSolOld);
  if (m.nCoarse > 0) {
    WallCorrectionKernel<<<Blocks(m.nCoarse), BLOCK_SIZE>>>(m.nCoarse, m.nVar, m.nDim, m.wall.get(), coarseSol,
                                                           coarseSolOld);
    gpuErrChk(cudaPeekAtLastError());
  }
  if (m.haloOk) m.coarseGeo.GetHalo().Exchange(coarseSolOld, m.nVar, m.nVar);
  if (m.nCoarse > 0) {
    ScatterKernel<<<Blocks(m.nCoarse), BLOCK_SIZE>>>(m.nCoarse, m.nVar, m.childOuter.get(), m.childIdx.get(),
                                                    coarseSolOld, fineRes);
    gpuErrChk(cudaPeekAtLastError());
  }
}

void CTransitionDevice::SmoothCorrection(unsigned nSmooth, double coeff, double* fineRes) {
  auto& m = *impl;
  if (nSmooth == 0) return;
  const size_t n = m.nFine * m.nVar;
  m.smoothOld.Resize(n);
  m.smoothSum.Resize(n);
  gpuErrChk(cudaMemcpy(m.smoothOld.get(), fineRes, n * sizeof(double), cudaMemcpyDeviceToDevice));
  const auto view = m.fineGeo.GetGeomView();
  const size_t nB = m.fineBoundary.size();
  for (unsigned it = 0; it < nSmooth; ++it) {
    if (m.nFineDomain > 0) {
      SmoothSumKernel<<<Blocks(m.nFineDomain), BLOCK_SIZE>>>(m.nFineDomain, m.nVar, view.nbrOuter, view.nbrIdx,
                                                            fineRes, m.smoothSum.get());
      SmoothUpdateKernel<<<Blocks(m.nFineDomain), BLOCK_SIZE>>>(m.nFineDomain, m.nVar, coeff, view.nbrOuter,
                                                               m.smoothSum.get(), m.smoothOld.get(), fineRes);
      gpuErrChk(cudaPeekAtLastError());
    }
    if (nB > 0) {
      RestoreKernel<<<Blocks(nB), BLOCK_SIZE>>>(nB, m.nVar, m.fineBoundary.get(), m.smoothOld.get(), fineRes);
      gpuErrChk(cudaPeekAtLastError());
    }
    if (m.haloOk) m.fineGeo.GetHalo().Exchange(fineRes, m.nVar, m.nVar);
  }
}

void CTransitionDevice::SetCorrection(double factor, double* fineRes, double* fineSol) {
  auto& m = *impl;
  if (m.nFineDomain > 0) {
    SetCorrectionKernel<<<Blocks(m.nFineDomain), BLOCK_SIZE>>>(m.nFineDomain, m.nVar, factor, fineRes, fineSol);
    gpuErrChk(cudaPeekAtLastError());
  }
  if (m.haloOk) m.fineGeo.GetHalo().Exchange(fineSol, m.nVar, m.nVar);
}

/*--- Host wrappers. ---*/

void CTransitionDevice::RestrictSolutionHost(const double* fineSol, const double* coarseDensity, double* coarseSol) {
  auto& m = *impl;
  m.s0.Upload(fineSol, m.nFine * m.nVar);
  m.s1.Upload(coarseDensity, m.nCoarse);
  m.s2.Upload(coarseSol, m.nCoarse * m.nVar);
  RestrictSolution(m.s0.get(), m.s1.get(), m.s2.get());
  gpuErrChk(cudaDeviceSynchronize());
  m.s2.Download(coarseSol, m.nCoarse * m.nVar);
}

void CTransitionDevice::AddResidualTermHost(const double* fineTrunc, double* fineRes) {
  auto& m = *impl;
  m.s0.Upload(fineTrunc, m.nFine * m.nVar);
  m.s1.Upload(fineRes, m.nFine * m.nVar);
  AddResidualTerm(m.s0.get(), m.s1.get());
  gpuErrChk(cudaDeviceSynchronize());
  m.s1.Download(fineRes, m.nFine * m.nVar);
}

void CTransitionDevice::ForcingTermHost(double factor, const double* fineRes, const double* coarseRes,
                                        double* coarseTrunc) {
  auto& m = *impl;
  m.s0.Upload(fineRes, m.nFine * m.nVar);
  m.s1.Upload(coarseRes, m.nCoarse * m.nVar);
  m.s2.Upload(coarseTrunc, m.nCoarse * m.nVar);
  ForcingTerm(factor, m.s0.get(), m.s1.get(), m.s2.get());
  gpuErrChk(cudaDeviceSynchronize());
  m.s2.Download(coarseTrunc, m.nCoarse * m.nVar);
}

void CTransitionDevice::ProlongCorrectionHost(const double* fineSol, const double* coarseSol, double* coarseSolOld,
                                              double* fineRes) {
  auto& m = *impl;
  m.s0.Upload(fineSol, m.nFine * m.nVar);
  m.s1.Upload(coarseSol, m.nCoarse * m.nVar);
  m.s2.Upload(coarseSolOld, m.nCoarse * m.nVar);
  m.s3.Upload(fineRes, m.nFine * m.nVar);
  ProlongCorrection(m.s0.get(), m.s1.get(), m.s2.get(), m.s3.get());
  gpuErrChk(cudaDeviceSynchronize());
  m.s2.Download(coarseSolOld, m.nCoarse * m.nVar);
  m.s3.Download(fineRes, m.nFine * m.nVar);
}

void CTransitionDevice::SmoothCorrectionHost(unsigned nSmooth, double coeff, double* fineRes) {
  auto& m = *impl;
  m.s0.Upload(fineRes, m.nFine * m.nVar);
  SmoothCorrection(nSmooth, coeff, m.s0.get());
  gpuErrChk(cudaDeviceSynchronize());
  m.s0.Download(fineRes, m.nFine * m.nVar);
}

void CTransitionDevice::SetCorrectionHost(double factor, double* fineRes, double* fineSol) {
  auto& m = *impl;
  m.s0.Upload(fineRes, m.nFine * m.nVar);
  m.s1.Upload(fineSol, m.nFine * m.nVar);
  SetCorrection(factor, m.s0.get(), m.s1.get());
  gpuErrChk(cudaDeviceSynchronize());
  m.s0.Download(fineRes, m.nFine * m.nVar);
  m.s1.Download(fineSol, m.nFine * m.nVar);
}

}  // namespace mg_gpu

#endif  // SU2_ENABLE_GEOMETRY_DEVICE
