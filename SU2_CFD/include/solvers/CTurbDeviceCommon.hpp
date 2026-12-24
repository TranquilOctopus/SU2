/*!
 * \file CTurbDeviceCommon.hpp
 * \brief The views of the flow data that the kernels of the turbulence models read, for the host side of the models
 *        on the device (CTurbSolverDevice.cpp, CTurbSSTSolverDevice.cpp).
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

#include "../../../Common/include/containers/CDeviceMirror.hpp"
#include "../numerics_simd/device/edge_view_host.hpp"
#include "../variables/CFlowVariable.hpp"
#include "CFlowDeviceData.hpp"
#include "CScalarTurbDevice.hpp"
#include "CSolver.hpp"

namespace turb_gpu {

/*!
 * \brief The data of the flow that the kernels read, as views of the device arrays of the flow solver: the mirrors of
 *        primitives, gradients and limiters, and the arrays of its flow state. With the model on the device the host
 *        copies of the flow data are not current, everything has to be on the device and the run ends otherwise.
 */
inline FlowInputs MakeFlowInputs(CSolver* flowSolver, const CConfig* config, const sf::ScalarFluxParams& params) {
  auto* flowNodes = su2staticcast_p<CFlowVariable*>(flowSolver->GetNodes());
  auto* mirrors = flowSolver->GetFlowDeviceData();

  if (mirrors == nullptr) {
    SU2_MPI::Error("CUDA_OFFLOAD= (TURBULENCE): the flow solver has no device state.", CURRENT_FUNCTION);
  }
  auto required = [](const double* ptr) {
    if (ptr == nullptr) {
      SU2_MPI::Error("CUDA_OFFLOAD= (TURBULENCE): the flow data is not on the device.", CURRENT_FUNCTION);
    }
    return ptr;
  };

  /*--- The device copy that the flow solver keeps of a host array, current. ---*/
  auto onDevice = [&](CDeviceMirror<su2double>* mirror, const su2double* host) -> const su2double* {
    if (host == nullptr || !mirror->IsAttached() || mirror->HostData() != host) return nullptr;
    mirror->ToDevice();
    return mirror->DeviceRead();
  };
  auto gradientOnDevice = [&](const su2double* host) -> const su2double* {
    if (auto* ptr = onDevice(&mirrors->gradient[0], host)) return ptr;
    return onDevice(&mirrors->gradient[1], host);
  };

  FlowInputs in;
  in.nPrimVarGrad = flowSolver->GetnPrimVarGrad();

  const auto prim = ef::makeMatrixView(flowNodes->GetPrimitive());
  in.primitives = {required(onDevice(&mirrors->primitives, prim.ptr)), prim.ld};

  const auto grad = ef::makeMatrix3View(flowNodes->GetGradient_Primitive());
  in.gradPrim = {required(gradientOnDevice(grad.ptr)), grad.ld, grad.inner};

  /*--- The velocity is reconstructed along with the turbulence variables (and its limiter, if there is a point
   *    limiter). ---*/
  if (params.musclFlow) {
    const auto recon = ef::makeMatrix3View(flowNodes->GetGradient_Reconstruction());
    in.gradRecon = {required(gradientOnDevice(recon.ptr)), recon.ld, recon.inner};

    if (params.limiterTypeFlow != LIMITER::NONE) {
      const auto lim = ef::makeMatrixView(flowNodes->GetLimiter_Primitive());
      in.limiter = {required(onDevice(&mirrors->limiter, lim.ptr)), lim.ld};
    }
  }

  /*--- The density flux of the edges and the time step: the arrays of the flow state of the device. ---*/
  if (config->GetBounded_Turb()) {
    in.edgeMassFlux = flowSolver->GetEdgeMassFluxDevice();
    if (flowSolver->GetEdgeMassFluxes() != nullptr) required(in.edgeMassFlux);
  }

  auto* flowState = flowSolver->GetFlowStateDevice();
  in.deltaTime = required(flowState ? flowState->DeltaTime() : nullptr);
  return in;
}

}  // namespace turb_gpu

#endif  // SU2_ENABLE_GEOMETRY_DEVICE
