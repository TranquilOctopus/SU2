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
#include <stdexcept>
#include <string>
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

/*! \brief What the kernel arguments of the flux functions have in common: the data, the maps and the targets. */
struct EdgeLoopArgs {
  ef::FlowView view;
  double umusclRamp;
  bool implicit;
  const unsigned long* node0;
  const unsigned long* node1;
  const uint32_t* edgeToLower;
  double* residual;
  su2mixedfloat* diagonal;
  su2mixedfloat* lower;
  su2mixedfloat* upper;
  double* massFlux;
};

/*! \brief One launch per colour: launch(edges of the colour, number of blocks, number of edges). */
template <class Launch>
void ForEachColor(const uint32_t* colorEdges, const std::vector<size_t>& colorBegin, Launch&& launch) {
  const size_t nColor = colorBegin.size() - 1;
  for (size_t iColor = 0; iColor < nColor; ++iColor) {
    const size_t n = colorBegin[iColor + 1] - colorBegin[iColor];
    if (n > 0) launch(colorEdges + colorBegin[iColor], static_cast<unsigned>((n + BLOCK_SIZE - 1) / BLOCK_SIZE), n);
  }
  gpuErrChk(cudaGetLastError());
}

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

  void CheckTargets(const AssemblyTargets& targets, bool implicit, const char* who) const {
    if (targets.residual == nullptr || (implicit && (targets.diagonal == nullptr || targets.lower == nullptr ||
                                                     targets.upper == nullptr))) {
      throw std::runtime_error(std::string(who) + ": a target of the assembly is missing.");
    }
  }

  /*--- Copy of a host field (if set) to its staging buffer, the view of the device then points there. ---*/
  void Stage(ef::MatrixView<double>& dst, const ef::MatrixView<double>& src, Slot slot, size_t rows) {
    if (src.ptr != nullptr) dst = {staging[slot].Upload(src.ptr, rows * src.ld), src.ld};
  }
  void Stage(ef::VectorView<double>& dst, const ef::VectorView<double>& src, Slot slot) {
    if (src.ptr != nullptr) dst = {staging[slot].Upload(src.ptr, nPoint)};
  }
  void Stage(ef::Matrix3View<double>& dst, const ef::Matrix3View<double>& src, Slot slot) {
    if (src.ptr != nullptr) dst = {staging[slot].Upload(src.ptr, nPoint * src.ld), src.ld, src.inner};
  }

  /*--- A host array that is copied once in resident mode (every time otherwise), see SetResident. ---*/
  template <class T>
  T* StageOnce(CDeviceBuffer<T>& buffer, const T* host, size_t n, bool& ready) {
    if (resident && ready) return buffer.get();
    ready = true;
    return buffer.Upload(host, n);
  }

  /*--- The device array of the density flux of the edges, if the caller wants it (host not null). ---*/
  double* MassFluxBuffer(const double* host) {
    if (host == nullptr) return nullptr;
    massFlux.Reserve(nEdge);
    return massFlux.get();
  }

  void ClearTargets(const AssemblyTargets& targets, bool implicit, ClearMode clear, size_t nVar) const {
    if (clear == ClearMode::NONE) return;
    gpuErrChk(cudaMemset(targets.residual, 0, nPoint * nVar * sizeof(double)));
    if (!implicit) return;
    gpuErrChk(cudaMemset(targets.diagonal, 0, nPoint * nVar * nVar * sizeof(su2mixedfloat)));
    if (clear == ClearMode::ALL) {
      gpuErrChk(cudaMemset(targets.lower, 0, targets.nnzLower * nVar * nVar * sizeof(su2mixedfloat)));
      gpuErrChk(cudaMemset(targets.upper, 0, targets.nnzUpper * nVar * nVar * sizeof(su2mixedfloat)));
    }
  }

  EdgeLoopArgs LoopArgs(const ef::FlowView& view, double umusclRamp, bool implicit, const AssemblyTargets& targets,
                        double* deviceMassFlux) const {
    return {view, umusclRamp, implicit, node0.get(), node1.get(), edgeToLower.get(), targets.residual,
            targets.diagonal, targets.lower, targets.upper, deviceMassFlux};
  }

  /*--- After the kernels: the results that the host keeps (not in resident mode), null for those not asked for. The
   *    copies wait for the kernels (same stream). ---*/
  void CopyBack(int8_t* hostCounter, double* hostMassFlux) {
    if (hostCounter != nullptr && !resident) {
      gpuErrChk(cudaMemcpy(hostCounter, counter.get(), nEdge * sizeof(int8_t), cudaMemcpyDeviceToHost));
      bytesDown += nEdge * sizeof(int8_t);
    }
    if (hostMassFlux != nullptr && !resident) {
      gpuErrChk(cudaMemcpy(hostMassFlux, massFlux.get(), nEdge * sizeof(double), cudaMemcpyDeviceToHost));
      bytesDown += nEdge * sizeof(double);
    }
    gpuErrChk(cudaDeviceSynchronize());
    gpuErrChk(cudaGetLastError());
  }
};

}  // namespace ef_device
