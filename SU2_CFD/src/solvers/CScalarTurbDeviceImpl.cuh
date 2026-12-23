/*!
 * \file CScalarTurbDeviceImpl.cuh
 * \brief The device state of CScalarTurbDevice and the small helpers that the kernels of the models share. Internal
 *        header of the sources of the device (the classes of the models include it to reach the state of the base).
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

#include "../../include/solvers/CScalarTurbDevice.hpp"

#ifdef SU2_ENABLE_GEOMETRY_DEVICE

#include <algorithm>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "../../../Common/include/linear_algebra/GPUComms.cuh"

namespace turb_gpu {
namespace detail {

constexpr int BLOCK_SIZE = 128;

inline unsigned NumBlocks(size_t n) { return static_cast<unsigned>((n + BLOCK_SIZE - 1) / BLOCK_SIZE); }

/*--- Owned device array. ---*/
template <class T>
class DevBuf {
  T* ptr_ = nullptr;
  size_t n_ = 0;
  size_t uploaded_ = 0;

 public:
  DevBuf() = default;
  ~DevBuf() { cudaFree(ptr_); }
  DevBuf(const DevBuf&) = delete;
  DevBuf& operator=(const DevBuf&) = delete;

  /*--- Only grows, the contents are not kept. ---*/
  void Reserve(size_t n) {
    if (n <= n_) return;
    cudaFree(ptr_);
    ptr_ = nullptr;
    n_ = 0;
    gpuErrChk(cudaMalloc(&ptr_, n * sizeof(T)));
    n_ = n;
  }
  void Zero() {
    if (n_ > 0) gpuErrChk(cudaMemset(ptr_, 0, n_ * sizeof(T)));
  }
  T* Upload(const T* host, size_t n) {
    Reserve(n);
    if (n > 0) gpuErrChk(cudaMemcpy(ptr_, host, n * sizeof(T), cudaMemcpyHostToDevice));
    uploaded_ += n * sizeof(T);
    return ptr_;
  }
  T* Get() const { return ptr_; }
  size_t Uploaded() const { return uploaded_; }
};

/*--- Gradient of the velocity of a point as the functions of the numerics read it: [i][j] and (i, j). ---*/
struct VelGrad {
  const double* ptr;
  size_t ld;
  SU2_HOST_DEVICE const double* operator[](size_t i) const { return ptr + i * ld; }
  SU2_HOST_DEVICE const double& operator()(size_t i, size_t j) const { return ptr[i * ld + j]; }
};

/*--- Positions of the variables of the primitives that the kernels read. ---*/
struct PrimIdx {
  unsigned density = 0, laminarViscosity = 0, velocity = 0, eddyViscosity = 0;
};

template <class Indices>
PrimIdx MakePrimIdx(unsigned nDim) {
  const Indices idx(nDim, 0);
  return {idx.Density(), idx.LaminarViscosity(), idx.Velocity(), idx.EddyViscosity()};
}

constexpr int REDUCE_BLOCK = 256;
constexpr int REDUCE_GRID = 64;  /*!< Blocks of the reductions: a fixed partition, independent of the number of points. */

}  // namespace detail

template <unsigned nVar>
struct CScalarTurbDevice<nVar>::Impl {
  const CGeometryDevice& geometry;
  BaseParams params;
  detail::PrimIdx idx;
  size_t nPoint = 0, nPointDomain = 0, nEdge = 0, nDim = 0;
  bool separateRecon = false;

  detail::DevBuf<unsigned long> node0, node1;
  detail::DevBuf<uint32_t> edgeToLower, colorEdges;
  std::vector<size_t> colorBegin;
  bool rebuilt = false;

  detail::DevBuf<double> wallDist;
  detail::DevBuf<double> solution, gradient, gradRecon, limiter;
  detail::DevBuf<double> vorticity, strain, muT, dt, cflTurb, cflFlow;
  detail::DevBuf<double> staging[static_cast<size_t>(Slot::NUM_SLOTS)];

  detail::DevBuf<double> solutionOld, underRelax;
  detail::DevBuf<double> solutionTimeN, solutionTimeN1; /*!< \brief Dual time stepping, reserved on first upload. */
  bool timeLevelsCurrent = false, secondOrder = false;
  detail::DevBuf<double> partialSum, partialMax;
  detail::DevBuf<unsigned long> partialIdx;
  std::vector<double> shadowCflTurb, shadowCflFlow;
  detail::DevBuf<unsigned long> rowPoint;   /*!< Points whose solution rows the host reads (SetHostRows). */
  detail::DevBuf<double> rowBuffer;
  size_t nRows = 0;
  TransferCounters counters;

  struct GhostMarker {
    GhostKind kind = GhostKind::FAR_FIELD;
    size_t n = 0, nPrim = 0;
    detail::DevBuf<unsigned long> point;
    detail::DevBuf<double> normal, prim, sol;
    std::vector<double> shadowPrim, shadowSol;
  };
  struct WallMarker {
    size_t n = 0;
    detail::DevBuf<unsigned long> point;
  };
  std::vector<std::unique_ptr<GhostMarker>> ghosts;
  std::vector<std::unique_ptr<WallMarker>> walls;

  bool timing = false;
  KernelTimes times;
  std::vector<cudaEvent_t> events;
  cudaEvent_t evStart = nullptr, evStop = nullptr;
  size_t bytesDown = 0;

  Impl(const CGeometryDevice& g, const BaseParams& p) : geometry(g), params(p) {}

  ~Impl() {
    for (auto event : events) cudaEventDestroy(event);
    if (evStart) cudaEventDestroy(evStart);
    if (evStop) cudaEventDestroy(evStop);
  }

  /*--- Runs f, and with the timing on measures it. ---*/
  template <class F>
  void Timed(float& ms, F&& f) {
    if (!timing) {
      f();
      return;
    }
    gpuErrChk(cudaEventRecord(evStart));
    f();
    gpuErrChk(cudaEventRecord(evStop));
    gpuErrChk(cudaEventSynchronize(evStop));
    gpuErrChk(cudaEventElapsedTime(&ms, evStart, evStop));
  }

  /*--- Bytes uploaded by the state of the base (the derived classes add theirs). ---*/
  size_t BytesUp() const {
    size_t total = node0.Uploaded() + node1.Uploaded() + edgeToLower.Uploaded() + colorEdges.Uploaded() +
                   wallDist.Uploaded() + solution.Uploaded() + cflTurb.Uploaded() + cflFlow.Uploaded();
    for (const auto& buffer : staging) total += buffer.Uploaded();
    return total;
  }

  sf::FlowNodesView FlowView(const FlowInputs& flow) const {
    sf::FlowNodesView v;
    v.primitives = flow.primitives;
    v.gradRecon = flow.gradRecon;
    v.limiter = flow.limiter;
    v.nPrimVarGrad = flow.nPrimVarGrad;
    return v;
  }

  /*--- Checks the targets of an edge sweep and clears what the edges add to (CScalarSolver::CommonPreprocessing). ---*/
  void PrepareSweep(const EdgeInputs& edge, const ef_device::AssemblyTargets& targets, ef_device::ClearMode clear,
                    const FlowInputs& flow, const char* who) {
    if (targets.residual == nullptr ||
        (edge.opt.implicit && (targets.diagonal == nullptr || targets.lower == nullptr || targets.upper == nullptr))) {
      throw std::runtime_error(std::string(who) + "::ComputeEdgeResidual: a target of the assembly is missing.");
    }
    if (edge.opt.boundedScalar && flow.edgeMassFlux == nullptr) {
      throw std::runtime_error(std::string(who) +
                               "::ComputeEdgeResidual: the bounded scalar needs the mass flux of the edges.");
    }
    if (nEdge == 0) return;

    if (clear != ef_device::ClearMode::NONE) {
      gpuErrChk(cudaMemset(targets.residual, 0, nPoint * nVar * sizeof(double)));
      if (edge.opt.implicit) {
        gpuErrChk(cudaMemset(targets.diagonal, 0, nPoint * nVar * nVar * sizeof(su2mixedfloat)));
        if (clear == ef_device::ClearMode::ALL) {
          gpuErrChk(cudaMemset(targets.lower, 0, targets.nnzLower * nVar * nVar * sizeof(su2mixedfloat)));
          gpuErrChk(cudaMemset(targets.upper, 0, targets.nnzUpper * nVar * nVar * sizeof(su2mixedfloat)));
        }
      }
    }
  }

  /*--- One launch per colour (launch(colorEdges, nEdgesOfTheColour)), with the CUDA events of the timing. ---*/
  template <class Launch>
  void SweepColors(Launch&& launch) {
    const size_t nColor = colorBegin.size() - 1;
    std::vector<cudaEvent_t>* ev = nullptr;
    if (timing) {
      while (events.size() < nColor + 1) {
        cudaEvent_t event;
        gpuErrChk(cudaEventCreate(&event));
        events.push_back(event);
      }
      ev = &events;
    }

    const uint32_t* edges = colorEdges.Get();
    if (ev) gpuErrChk(cudaEventRecord((*ev)[0]));
    for (size_t iColor = 0; iColor < nColor; ++iColor) {
      const size_t n = colorBegin[iColor + 1] - colorBegin[iColor];
      if (n > 0) launch(edges + colorBegin[iColor], n);
      if (ev) gpuErrChk(cudaEventRecord((*ev)[iColor + 1]));
    }
    gpuErrChk(cudaGetLastError());
    gpuErrChk(cudaDeviceSynchronize());
    gpuErrChk(cudaGetLastError());

    if (timing) {
      times.perColor.resize(nColor);
      for (size_t iColor = 0; iColor < nColor; ++iColor) {
        gpuErrChk(cudaEventElapsedTime(&times.perColor[iColor], events[iColor], events[iColor + 1]));
      }
      gpuErrChk(cudaEventElapsedTime(&times.edge, events[0], events[nColor]));
    }
  }
};

}  // namespace turb_gpu

#endif  // SU2_ENABLE_GEOMETRY_DEVICE
