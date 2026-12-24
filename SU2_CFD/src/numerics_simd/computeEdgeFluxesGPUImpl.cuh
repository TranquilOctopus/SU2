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

#include "../../include/numerics_simd/device/computeEdgeFluxesGPU.hpp"
#include "../../../Common/include/containers/CDeviceBuffer.hpp"
#include "../../../Common/include/linear_algebra/GPUComms.cuh"

namespace ef_device {

constexpr int BLOCK_SIZE = 128;

/*--- Slots of the staging buffers of the data that comes from the host. ---*/
enum Slot {
  SLOT_NORMAL, SLOT_COORD, SLOT_PRIMITIVES, SLOT_GRAD_RECON, SLOT_GRAD_PRIM, SLOT_LIMITER, SLOT_LAMBDA, SLOT_SENSOR, SLOT_LAPLACIAN, SLOT_ROE_DISSIP, SLOT_GRID_VEL,
  SLOT_TAU_WALL, SLOT_NUM_SLOTS
};

struct CEdgeFluxDevice::Impl {
  size_t nPoint = 0, nEdge = 0;
  CDeviceBuffer<unsigned long> node0, node1;
  CDeviceBuffer<uint32_t> edgeToLower, colorEdges;
  std::vector<size_t> colorBegin;
  bool rebuilt = false;

  /*--- Staging copies of the host data: the fields of doubles by slot, the two of other types. ---*/
  std::array<CDeviceBuffer<double>, SLOT_NUM_SLOTS> staging;
  CDeviceBuffer<unsigned short> nNeighbor;
  CDeviceBuffer<uint8_t> outlier;
  CDeviceBuffer<int8_t> counter;
  CDeviceBuffer<double> massFlux;
  CDeviceBuffer<unsigned long long> countResult;
  bool resident = false, counterReady = false, neighborsReady = false, outliersReady = false;
  size_t bytesDown = 0;

  size_t BytesUp() const {
    size_t total = node0.Uploaded() + node1.Uploaded() + edgeToLower.Uploaded() + colorEdges.Uploaded() +
                   nNeighbor.Uploaded() + outlier.Uploaded() + counter.Uploaded() + massFlux.Uploaded();
    for (const auto& buffer : staging) total += buffer.Uploaded();
    return total;
  }
};

}  // namespace ef_device
