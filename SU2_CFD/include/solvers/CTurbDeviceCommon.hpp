/*!
 * \file CTurbDeviceCommon.hpp
 * \brief What the host side of the turbulence models on the device (CTurbSASolverDevice.cpp,
 *        CTurbSSTSolverDevice.cpp) shares: the views of the flow data that the kernels read, and the comparison of a
 *        device array with a host one for the SU2_GPU_CHECK_TURB check.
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

#include "../../../Common/include/code_config.hpp"

/*--- Only exists in builds with CUDA that are not AD builds, the header is empty otherwise. ---*/
#ifdef SU2_ENABLE_GEOMETRY_DEVICE

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <vector>

#include "../../../Common/include/containers/CDeviceMirror.hpp"
#include "../numerics_simd/flow/edge_view_host.hpp"
#include "../variables/CFlowVariable.hpp"
#include "CFlowDeviceData.hpp"
#include "CScalarTurbDevice.hpp"
#include "CSolver.hpp"

namespace turb_gpu {

/*!
 * \brief The data of the flow that the kernels read, as views of device arrays: the mirrors that the flow solver keeps
 *        (primitives, gradients, limiters) if it has them, a copy of the host arrays otherwise (staged by the device
 *        object of the model).
 * \param[in] device - CScalarTurbDevice (any number of equations): its Stage method copies host arrays.
 * \param[in] requireDevice - With the model on the device the host copies of the flow data are not current: everything
 *            has to be on the device already, and the run ends otherwise.
 */
template <class Device>
FlowInputs MakeFlowInputs(Device& device, CSolver* flowSolver, const CConfig* config, const sf::ScalarFluxParams& params,
                          bool requireDevice) {
  auto* flowNodes = su2staticcast_p<CFlowVariable*>(flowSolver->GetNodes());
  auto* mirrors = flowSolver->GetFlowDeviceData();
  const size_t nPoint_ = flowNodes->GetPrimitive().rows();

  if (requireDevice && mirrors == nullptr) {
    SU2_MPI::Error("CUDA_OFFLOAD= (TURBULENCE): the flow solver has no device state.", CURRENT_FUNCTION);
  }
  auto stage = [&](Slot slot, const su2double* host, size_t n) {
    if (requireDevice) {
      SU2_MPI::Error("CUDA_OFFLOAD= (TURBULENCE): the flow data is not on the device.", CURRENT_FUNCTION);
    }
    return device.Stage(slot, host, n);
  };

  /*--- The device copy that the flow solver keeps of a host array, current, if there is one. ---*/
  auto onDevice = [&](CDeviceMirror<su2double>* mirror, const su2double* host) -> const su2double* {
    if (mirror == nullptr || host == nullptr || !mirror->IsAttached() || mirror->HostData() != host) return nullptr;
    mirror->ToDevice();
    return mirror->DeviceRead();
  };
  auto gradientOnDevice = [&](const su2double* host) -> const su2double* {
    if (mirrors == nullptr) return nullptr;
    if (auto* ptr = onDevice(&mirrors->gradient[0], host)) return ptr;
    return onDevice(&mirrors->gradient[1], host);
  };

  FlowInputs in;
  in.nPrimVarGrad = flowSolver->GetnPrimVarGrad();

  const auto prim = ef::makeMatrixView(flowNodes->GetPrimitive());
  const su2double* ptr = onDevice(mirrors ? &mirrors->primitives : nullptr, prim.ptr);
  if (ptr == nullptr) ptr = stage(Slot::PRIMITIVES, prim.ptr, nPoint_ * prim.ld);
  in.primitives = {ptr, prim.ld};

  const auto grad = ef::makeMatrix3View(flowNodes->GetGradient_Primitive());
  ptr = gradientOnDevice(grad.ptr);
  if (ptr == nullptr) ptr = stage(Slot::GRAD_PRIM, grad.ptr, nPoint_ * grad.ld);
  in.gradPrim = {ptr, grad.ld, grad.inner};

  /*--- The velocity is reconstructed along with the turbulence variables (and its limiter, if there is a point
   *    limiter). ---*/
  if (params.musclFlow) {
    const auto recon = ef::makeMatrix3View(flowNodes->GetGradient_Reconstruction());
    ptr = gradientOnDevice(recon.ptr);
    if (ptr == nullptr) ptr = stage(Slot::GRAD_RECON, recon.ptr, nPoint_ * recon.ld);
    in.gradRecon = {ptr, recon.ld, recon.inner};

    if (params.limiterTypeFlow != LIMITER::NONE) {
      const auto lim = ef::makeMatrixView(flowNodes->GetLimiter_Primitive());
      ptr = onDevice(mirrors ? &mirrors->limiter : nullptr, lim.ptr);
      if (ptr == nullptr) ptr = stage(Slot::LIMITER, lim.ptr, nPoint_ * lim.ld);
      in.limiter = {ptr, lim.ld};
    }
  }

  /*--- The density flux of the edges and the time step: the arrays of the flow state of the device if it has them. ---*/
  if (config->GetBounded_Turb()) {
    in.edgeMassFlux = flowSolver->GetEdgeMassFluxDevice();
    if (in.edgeMassFlux == nullptr) {
      const auto* massFlux = flowSolver->GetEdgeMassFluxes();
      if (massFlux != nullptr) in.edgeMassFlux = stage(Slot::MASS_FLUX, massFlux->data(), massFlux->size());
    }
  }

  auto* flowState = flowSolver->GetFlowStateDevice();
  in.deltaTime = flowState ? flowState->DeltaTime() : nullptr;
  if (in.deltaTime == nullptr) in.deltaTime = stage(Slot::DELTA_TIME, flowNodes->GetDelta_TimeData(), nPoint_);
  return in;
}

namespace check {

using Clock = std::chrono::steady_clock;

inline double Milliseconds(Clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

/*--- Difference between a device array and a host one, both row-major: rows [begin, end) of "rowLen" values, with the
 *    row length of each (the host containers may be padded). ---*/
struct FieldDiff {
  double maxAbs = 0.0, fieldMax = 0.0;
  size_t nBitwise = 0, nTotal = 0, nNonFinite = 0;

  /*--- Largest difference relative to the largest value of the field. ---*/
  double Rel() const { return fieldMax > 0.0 ? maxAbs / fieldMax : maxAbs; }
};

inline FieldDiff CompareRows(const double* dev, size_t devLd, const double* host, size_t hostLd, size_t rowLen,
                             size_t begin, size_t end) {
  FieldDiff d;
  for (size_t iRow = begin; iRow < end; ++iRow) {
    for (size_t k = 0; k < rowLen; ++k) {
      const double x = dev[iRow * devLd + k], y = host[iRow * hostLd + k];
      if (!std::isfinite(x) || !std::isfinite(y)) {
        ++d.nNonFinite;
        continue;
      }
      d.maxAbs = std::max(d.maxAbs, std::abs(x - y));
      d.fieldMax = std::max(d.fieldMax, std::max(std::abs(x), std::abs(y)));
      d.nBitwise += (std::memcmp(&x, &y, sizeof(double)) == 0) || (x == 0.0 && y == 0.0);  // -0 and +0 are one value
      ++d.nTotal;
    }
  }
  return d;
}

inline std::vector<double> Download(const double* device, size_t n) {
  std::vector<double> host(n);
  DownloadArray(host.data(), device, n * sizeof(double));
  return host;
}

/*--- The blocks of the matrix are su2mixedfloat (single precision with mixed precision), the comparisons are made in
 * double. HostBlocks converts blocks of the host matrix, DownloadBlocks brings those of the device first. ---*/
inline std::vector<double> HostBlocks(const su2mixedfloat* host, size_t n) { return std::vector<double>(host, host + n); }

inline std::vector<double> DownloadBlocks(const su2mixedfloat* device, size_t n) {
  std::vector<su2mixedfloat> host(n);
  DownloadArray(host.data(), device, n * sizeof(su2mixedfloat));
  return std::vector<double>(host.begin(), host.end());
}

}  // namespace check
}  // namespace turb_gpu

#endif  // SU2_ENABLE_GEOMETRY_DEVICE
