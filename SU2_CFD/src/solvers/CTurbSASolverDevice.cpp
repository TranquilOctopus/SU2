/*!
 * \file CTurbSASolverDevice.cpp
 * \brief What is particular to the SA turbulence model on the device (CTurbSADevice kernels), the iteration with
 *        CUDA_OFFLOAD= (..., TURBULENCE) is in CTurbSolverDevice.cpp.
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

#include "../../include/solvers/CTurbSASolver.hpp"

#ifdef SU2_ENABLE_GEOMETRY_DEVICE

#include <limits>

#include "../../include/numerics_simd/device/edge_view_host.hpp"
#include "../../include/variables/CEulerVariable.hpp"
#include "../../include/variables/CFlowVariable.hpp"

std::string CTurbSASolver::DeviceUnsupportedByModel(const CConfig* config) const {
  const auto sa = config->GetSAParsedOptions();
  if (nVar != 1) return "stochastic backscatter (more than one equation)";
  if (config->GetSBSParam().StochasticBackscatter) return "stochastic backscatter";
  if (config->GetKind_Trans_Model() != TURB_TRANS_MODEL::NONE) return "transition models";
  if (sa.comp || sa.bc) return "the compressibility correction and the BC transition model";
  if (sa.version != SA_OPTIONS::NONE && sa.version != SA_OPTIONS::NEG && sa.version != SA_OPTIONS::EDW) return "SA version";
  return "";
}

std::unique_ptr<turb_gpu::CTurbDeviceInterface> CTurbSASolver::CreateDevice(
    const CGeometry* geometry, const CConfig* config, const std::vector<ef_device::EdgeColor>& colors,
    const uint32_t* edgeToLower, const std::vector<double>& wallDistance) {
  sa_gpu::Setup setup;
  setup.nDim = geometry->GetnDim();
  setup.incompressible = (config->GetKind_Regime() == ENUM_REGIME::INCOMPRESSIBLE);
  setup.axisymmetric = config->GetAxisymmetric();
  const auto options = config->GetSAParsedOptions();
  switch (options.version) {
    case SA_OPTIONS::NEG: setup.variant = sa_gpu::Variant::NEGATIVE; break;
    case SA_OPTIONS::EDW: setup.variant = sa_gpu::Variant::EDWARDS; break;
    default: setup.variant = sa_gpu::Variant::BASELINE; break;
  }
  setup.ft2 = options.ft2;
  setup.rotation = options.rot;
  setup.sa = sgpu::SAEdgeParams::FromConfig(*config);

  const size_t nPoint_ = geometry->GetnPoint();
  std::vector<double> roughness(nPoint_);
  for (size_t iPoint = 0; iPoint < nPoint_; ++iPoint) roughness[iPoint] = geometry->nodes->GetRoughnessHeight(iPoint);

  std::unique_ptr<sa_gpu::CTurbSADevice> device(new sa_gpu::CTurbSADevice(
      geometry->GetDevice(config), setup, geometry->GetnEdge(), geometry->edges->GetNodePtr(0),
      geometry->edges->GetNodePtr(1), edgeToLower, colors, wallDistance.data(), roughness.data(),
      config->GetReconstructionGradientRequired()));
  if (config->GetKind_HybridRANSLES() != NO_HYBRIDRANSLES) {
    sa_des::Params des;
    des.kind = config->GetKind_HybridRANSLES();
    des.constDES = SU2_TYPE::GetValue(config->GetConst_DES());
    des.filterWidth = SU2_TYPE::GetValue(config->GetLES_FilterWidth());
    des.enforceLES = config->GetEnforceLES();
    std::vector<double> maxLength(nPoint_);
    for (size_t iPoint = 0; iPoint < nPoint_; ++iPoint) {
      maxLength[iPoint] = SU2_TYPE::GetValue(geometry->nodes->GetMaxLength(iPoint));
    }
    device->EnableDES(des, maxLength.data());
  }
  return device;
}

void CTurbSASolver::UploadInitialModelState(const CGeometry* geometry, const CConfig* config) {
  /*--- The DES length scale of the first iteration reads the eddy viscosity of that solution. ---*/
  if (config->GetKind_HybridRANSLES() != NO_HYBRIDRANSLES) DeviceSA().UploadEddyViscosity(nodes->GetmuTData());
}

sf::ScalarFluxParams CTurbSASolver::DeviceFluxParams(const CConfig* config) const {
  using Indices = CEulerVariable::CIndices<unsigned short>;
  return sgpu::CScalarFlux_SA<su2double, Indices, 2, 1>::ParamsFromConfig(*config);
}

void CTurbSASolver::DevicePreprocessing(CGeometry* geometry, CSolver** solver_container, CConfig* config) {
  CTurbSolver::DevicePreprocessing(geometry, solver_container, config);
  if (config->GetKind_HybridRANSLES() != NO_HYBRIDRANSLES) DeviceSA().ComputeDESLengthScale(deviceFlow);
}

void CTurbSASolver::ProvideDESToFlowNodes(CSolver** solver_container) {
  auto* flowSolver = solver_container[FLOW_SOL];
  if (flowSolver->GetFlowStateDevice() == nullptr) return;

  /*--- CUDA_OFFLOAD= (FLUXES): the evaluation of the primitives on the device does not copy the length scale and the
   *    LES mode to the flow nodes (only the output reads them), as CNSSolver::SetPrimitive_Variables does. Those of
   *    the last evaluation of the primitives are the ones that are about to be overwritten here. ---*/
  BEGIN_SU2_OMP_SAFE_GLOBAL_ACCESS {
    auto* flowNodes = flowSolver->GetNodes();
    for (unsigned long iPoint = 0; iPoint < nPoint; ++iPoint) {
      flowNodes->SetDES_LengthScale(iPoint, nodes->GetDES_LengthScale(iPoint));
      flowNodes->SetLES_Mode(iPoint, nodes->GetLES_Mode(iPoint));
    }
  }
  END_SU2_OMP_SAFE_GLOBAL_ACCESS
}

void CTurbSASolver::DeviceInletValues(CFluidModel* FluidModel, const CConfig* config, unsigned short val_marker,
                                      unsigned long iVertex, const su2double* V_inlet, double* values) {
  const su2double Nu_Factor = config->GetInlet_TurbVal(config->GetMarker_All_TagBound(val_marker))[0];
  su2double nuTilde = Inlet_TurbVars[val_marker][iVertex][0];

  /*--- As CTurbSASolver::BC_Inlet. ---*/
  if (config->GetInlet_Profile_From_File()) {
    nuTilde *= config->GetDensity_Ref() / config->GetViscosity_Ref();
  } else {
    su2double Density_Inlet;
    if (config->GetKind_Regime() == ENUM_REGIME::COMPRESSIBLE) {
      Density_Inlet = V_inlet[prim_idx.Density()];
      FluidModel->SetTDState_Prho(V_inlet[prim_idx.Pressure()], Density_Inlet);
    } else {
      /*--- Species transport is refused with the flow on the device, no scalars for the fluid model. ---*/
      FluidModel->SetTDState_T(V_inlet[prim_idx.Temperature()], nullptr);
      Density_Inlet = FluidModel->GetDensity();
    }
    const su2double Laminar_Viscosity_Inlet = FluidModel->GetLaminarViscosity();
    nuTilde = Nu_Factor * Laminar_Viscosity_Inlet / Density_Inlet;
    if (config->GetSAParsedOptions().bc) nuTilde *= 0.005;
  }
  values[0] = SU2_TYPE::GetValue(nuTilde);
}

void CTurbSASolver::DeviceWallBoundary(CGeometry* geometry, CConfig* config, unsigned short val_marker) {
  auto& device = DeviceSA();
  if (deviceWallSlot[val_marker] < 0) {
    std::vector<unsigned long> points;
    for (auto iVertex = 0u; iVertex < geometry->nVertex[val_marker]; iVertex++) {
      const auto iPoint = geometry->vertex[val_marker][iVertex]->GetNode();
      if (geometry->nodes->GetDomain(iPoint)) points.push_back(iPoint);
    }
    deviceWallSlot[val_marker] = static_cast<long>(device.AddWallMarker(points.size(), points.data()));
  }
  const bool implicit = (config->GetKind_TimeIntScheme() == EULER_IMPLICIT);
  device.ApplyWall(static_cast<size_t>(deviceWallSlot[val_marker]), DeviceTargets(), implicit);
}

void CTurbSASolver::DeviceUpdateSolution(const CConfig* config, const double* increment) {
  /*--- Under-relaxation (not for the negative SA), clipping of nu tilde. ---*/
  const bool negative = (config->GetSAParsedOptions().version == SA_OPTIONS::NEG);
  const double lower = negative ? std::numeric_limits<double>::lowest() : SU2_TYPE::GetValue(lowerlimit[0]);
  DeviceSA().UpdateSolution(increment, !negative, SU2_TYPE::GetValue(config->GetMaxUpdateFractionSA()), lower);
}

void CTurbSASolver::SyncHostFlowState(const CConfig* config) {
  if (!deviceRun || !turbDevice) return;
  CTurbSolver::SyncHostFlowState(config);

  /*--- Hybrid RANS/LES: the length scale and the LES mode of the flow nodes, those of the last evaluation of the
   *    primitives (the ones before the last preprocessing of the model), see ProvideDESToFlowNodes. ---*/
  BEGIN_SU2_OMP_SAFE_GLOBAL_ACCESS {
    if (deviceFlowSolver != nullptr && config->GetKind_HybridRANSLES() != NO_HYBRIDRANSLES) {
      auto* flowNodes = deviceFlowSolver->GetNodes();
      std::vector<double> lengthScale(nPoint), lesMode(nPoint);
      DeviceSA().DownloadPreviousDES(lengthScale.data(), lesMode.data());
      for (unsigned long iPoint = 0; iPoint < nPoint; ++iPoint) {
        flowNodes->SetDES_LengthScale(iPoint, lengthScale[iPoint]);
        flowNodes->SetLES_Mode(iPoint, lesMode[iPoint]);
      }
    }
  }
  END_SU2_OMP_SAFE_GLOBAL_ACCESS
}

#endif  // SU2_ENABLE_GEOMETRY_DEVICE
