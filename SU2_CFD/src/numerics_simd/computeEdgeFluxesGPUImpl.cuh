/*!
 * \file computeEdgeFluxesGPUImpl.cuh
 * \brief State of ef_device::CEdgeFluxDevice, shared by the compressible and the incompressible edge kernels.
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

#include <array>
#include <vector>

#include "../../include/numerics_simd/flow/computeEdgeFluxesGPU.hpp"
#include "../../../Common/include/linear_algebra/GPUComms.cuh"

namespace ef_device {

constexpr int BLOCK_SIZE = 128;

/*--- Device buffer that only grows. ---*/
class DeviceBuffer {
  void* ptr_ = nullptr;
  size_t bytes_ = 0;
  size_t uploaded_ = 0;

 public:
  /*--- Bytes copied to the buffer by Upload since it was created. ---*/
  size_t Uploaded() const { return uploaded_; }

  DeviceBuffer() = default;
  ~DeviceBuffer() { cudaFree(ptr_); }
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;

  void Reserve(size_t bytes) {
    if (bytes <= bytes_) return;
    cudaFree(ptr_);
    ptr_ = nullptr;
    bytes_ = 0;
    gpuErrChk(cudaMalloc(&ptr_, bytes));
    bytes_ = bytes;
  }
  template <class T>
  T* Get() const {
    return static_cast<T*>(ptr_);
  }
  template <class T>
  T* Upload(const T* host, size_t n) {
    Reserve(n * sizeof(T));
    if (n > 0) gpuErrChk(cudaMemcpy(ptr_, host, n * sizeof(T), cudaMemcpyHostToDevice));
    uploaded_ += n * sizeof(T);
    return Get<T>();
  }
};

/*--- Slots of the staging buffers of the data that comes from the host. ---*/
enum Slot {
  SLOT_NORMAL, SLOT_COORD, SLOT_PRIMITIVES, SLOT_GRAD_RECON, SLOT_GRAD_PRIM, SLOT_LIMITER, SLOT_LAMBDA, SLOT_SENSOR, SLOT_LAPLACIAN, SLOT_ROE_DISSIP, SLOT_GRID_VEL,
  SLOT_TAU_WALL, SLOT_N_NEIGHBOR, SLOT_OUTLIER, SLOT_NUM_SLOTS
};

struct CEdgeFluxDevice::Impl {
  size_t nPoint = 0, nEdge = 0;
  DeviceBuffer node0, node1, edgeToLower, colorEdges;
  std::vector<size_t> colorBegin;
  bool rebuilt = false;

  std::array<DeviceBuffer, SLOT_NUM_SLOTS> staging;
  DeviceBuffer counter, massFlux, countResult;
  bool resident = false, counterReady = false, neighborsReady = false, outliersReady = false;
  std::vector<cudaEvent_t> events;
  size_t bytesDown = 0;

  size_t BytesUp() const {
    size_t total = node0.Uploaded() + node1.Uploaded() + edgeToLower.Uploaded() + colorEdges.Uploaded() +
                   counter.Uploaded() + massFlux.Uploaded();
    for (const auto& buffer : staging) total += buffer.Uploaded();
    return total;
  }
};

}  // namespace ef_device
