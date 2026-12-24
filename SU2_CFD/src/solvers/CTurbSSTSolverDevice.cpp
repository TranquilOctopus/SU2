/*!
 * \file CTurbSSTSolverDevice.cpp
 * \brief What is particular to the SST turbulence model on the device (CTurbSSTDevice kernels), the iteration with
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

#include "../../include/solvers/CTurbSSTSolver.hpp"

#ifdef SU2_ENABLE_GEOMETRY_DEVICE

#include <algorithm>

#include "../../include/gradients/computeGradientsLeastSquaresGPU.hpp"
#include "../../include/numerics/turbulent/turb_sst_functions.hpp"
#include "../../include/solvers/CTurbDeviceCommon.hpp"
#include "../../include/variables/CEulerVariable.hpp"
#include "../../include/variables/CFlowVariable.hpp"
#include "../../include/variables/CTurbSSTVariable.hpp"

std::string CTurbSSTSolver::DeviceUnsupportedByModel(const CConfig* config) const {
  if (config->GetKind_HybridRANSLES() != NO_HYBRIDRANSLES) return "hybrid RANS/LES";
  if (config->GetKind_Trans_Model() != TURB_TRANS_MODEL::NONE) return "transition models";
  if (sstParsedOptions.production != SST_OPTIONS::NONE) {
    return "the production variants, the compressibility corrections and the UQ methodology";
  }
  return "";
}

std::unique_ptr<turb_gpu::CTurbDeviceInterface> CTurbSSTSolver::CreateDevice(
    const CGeometry* geometry, const CConfig* config, const std::vector<ef_device::EdgeColor>& colors,
    const uint32_t* edgeToLower, const std::vector<double>& wallDistance) {
  sst_gpu::Setup setup;
  setup.nDim = geometry->GetnDim();
  setup.incompressible = (config->GetKind_Regime() == ENUM_REGIME::INCOMPRESSIBLE);
  setup.axisymmetric = config->GetAxisymmetric();
  setup.v1994 = (sstParsedOptions.version == SST_OPTIONS::V1994);
  setup.sustaining = sstParsedOptions.sust;
  setup.sigma_om2 = constants[3];
  /*--- The constants of CSourcePieceWise_TurbSST: beta_1, beta_2, beta_star, a1, alfa_1, alfa_2, the production limiter
   *    and the ambient values of the sustaining terms (the free stream). ---*/
  setup.source = SSTSourceConstants{constants[4], constants[5], constants[6], constants[7], constants[8],
                                    constants[9], constants[10], Solution_Inf[0], Solution_Inf[1]};

  return std::unique_ptr<turb_gpu::CTurbDeviceInterface>(new sst_gpu::CTurbSSTDevice(
      geometry->GetDevice(config), setup, geometry->GetnEdge(), geometry->edges->GetNodePtr(0),
      geometry->edges->GetNodePtr(1), edgeToLower, colors, wallDistance.data(),
      config->GetReconstructionGradientRequired()));
}

void CTurbSSTSolver::UploadInitialModelState(const CGeometry* geometry, const CConfig* config) {
  DeviceSST().UploadF1(nodes->GetF1blending().data());

  /*--- The points whose solution the boundary conditions of the flow read on the host: the domain points of the
   *    boundaries (once, sorted, unique). ---*/
  hostRowPoints.clear();
  for (unsigned short iMarker = 0; iMarker < nMarker; ++iMarker) {
    for (auto iVertex = 0u; iVertex < geometry->nVertex[iMarker]; ++iVertex) {
      const auto iPoint = geometry->vertex[iMarker][iVertex]->GetNode();
      if (geometry->nodes->GetDomain(iPoint)) hostRowPoints.push_back(iPoint);
    }
  }
  std::sort(hostRowPoints.begin(), hostRowPoints.end());
  hostRowPoints.erase(std::unique(hostRowPoints.begin(), hostRowPoints.end()), hostRowPoints.end());
  DeviceSST().SetHostRows(hostRowPoints.size(), hostRowPoints.data());
  hostRowStage.resize(hostRowPoints.size() * nVar);
}

sf::ScalarFluxParams CTurbSSTSolver::DeviceFluxParams(const CConfig* config) const {
  using Indices = CEulerVariable::CIndices<unsigned short>;
  return sgpu::CScalarFlux_SST<su2double, Indices, 2, 2>::ParamsFromConfig(*config);
}

void CTurbSSTSolver::DevicePostprocessing(CGeometry* geometry, CConfig* config) {
  auto& device = DeviceSST();
  const auto& geomDevice = geometry->GetDevice(config);

  /*--- The gradient of the new solution, the blending functions (the source and the edges of the next iteration read
   *    them) and the eddy viscosity, from the flow data of this iteration (vorticity and strain were computed in the
   *    preprocessing from the flow gradient, which did not change since). ---*/
  ls_gpu::ComputeFieldGradient(geomDevice, config->GetKind_Gradient_Method() == WEIGHTED_LEAST_SQUARES, true,
                               device.Solution(), 2, device.Gradient(), 2, -1);

  const auto params = DeviceFluxParams(config);
  const auto flow = turb_gpu::MakeFlowInputs(deviceFlowSolver, config, params);
  device.ComputeBlending(flow);
  device.ComputeEddyViscosity(flow);

  deviceMuTValid = true;
  hostSolutionStale = true;
  hostGradientStale = true;
}

void CTurbSSTSolver::DeviceInletValues(CFluidModel* FluidModel, const CConfig* config, unsigned short val_marker,
                                       unsigned long iVertex, const su2double* V_inlet, double* values) {
  /*--- As CTurbSSTSolver::BC_Inlet. ---*/
  su2double Inlet_Vars[2];

  if (config->GetInlet_Profile_From_File()) {
    Inlet_Vars[0] = Inlet_TurbVars[val_marker][iVertex][0] / pow(config->GetVelocity_Ref(), 2);
    Inlet_Vars[1] = Inlet_TurbVars[val_marker][iVertex][1] * config->GetViscosity_Ref() /
                    (config->GetDensity_Ref() * pow(config->GetVelocity_Ref(), 2));
  } else {
    const su2double* Velocity_Inlet = &V_inlet[prim_idx.Velocity()];
    su2double Density_Inlet;
    if (config->GetKind_Regime() == ENUM_REGIME::COMPRESSIBLE) {
      Density_Inlet = V_inlet[prim_idx.Density()];
      FluidModel->SetTDState_Prho(V_inlet[prim_idx.Pressure()], Density_Inlet);
    } else {
      const su2double* Scalar_Inlet = nullptr;
      if (config->GetKind_Species_Model() != SPECIES_MODEL::NONE) {
        Scalar_Inlet = config->GetInlet_SpeciesVal(config->GetMarker_All_TagBound(val_marker));
      }
      FluidModel->SetTDState_T(V_inlet[prim_idx.Temperature()], Scalar_Inlet);
      Density_Inlet = FluidModel->GetDensity();
    }
    const su2double Laminar_Viscosity_Inlet = FluidModel->GetLaminarViscosity();
    const su2double* Turb_Properties = config->GetInlet_TurbVal(config->GetMarker_All_TagBound(val_marker));
    const su2double Intensity = Turb_Properties[0];
    const su2double viscRatio = Turb_Properties[1];
    const su2double VelMag2 = GeometryToolbox::SquaredNorm(nDim, Velocity_Inlet);
    Inlet_Vars[0] = 3.0 / 2.0 * (VelMag2 * pow(Intensity, 2));
    Inlet_Vars[1] = Density_Inlet * Inlet_Vars[0] / (Laminar_Viscosity_Inlet * viscRatio);
  }
  values[0] = SU2_TYPE::GetValue(Inlet_Vars[0]);
  values[1] = SU2_TYPE::GetValue(Inlet_Vars[1]);
}

void CTurbSSTSolver::DeviceWallBoundary(CGeometry* geometry, CSolver** solver_container, CConfig* config,
                                        unsigned short val_marker) {
  auto& device = DeviceSST();
  if (deviceWallSlot[val_marker] < 0) {
    std::vector<unsigned long> points;
    std::vector<double> distances;
    for (auto iVertex = 0u; iVertex < geometry->nVertex[val_marker]; iVertex++) {
      const auto iPoint = geometry->vertex[val_marker][iVertex]->GetNode();
      if (!geometry->nodes->GetDomain(iPoint)) continue;
      points.push_back(iPoint);
      distances.push_back(SU2_TYPE::GetValue(geometry->vertex[val_marker][iVertex]->GetNearestNeighborDistance()));
    }
    deviceWallSlot[val_marker] = static_cast<long>(device.AddSSTWallMarker(points.size(), points.data(), distances.data()));
  }
  const bool implicit = (config->GetKind_TimeIntScheme() == EULER_IMPLICIT);
  device.ApplySSTWall(static_cast<size_t>(deviceWallSlot[val_marker]), deviceFlow, DeviceTargets(), implicit);
}

void CTurbSSTSolver::SyncHostBoundaryRows() {
  if (hostRowPoints.empty()) return;
  DeviceSST().DownloadHostRows(hostRowStage.data());
  for (size_t k = 0; k < hostRowPoints.size(); ++k) {
    for (unsigned short iVar = 0; iVar < nVar; ++iVar) nodes->SetSolution(hostRowPoints[k], iVar, hostRowStage[k * nVar + iVar]);
  }
}

void CTurbSSTSolver::DeviceUpdateSolution(const CConfig* config, const double* increment) {
  /*--- Conservative under-relaxation, clipping of k and omega. ---*/
  turb_gpu::UpdateOptions<2> opt;
  opt.underRelaxation = true;
  opt.allowableRatio = SU2_TYPE::GetValue(config->GetMaxUpdateFractionSST());
  for (unsigned short iVar = 0; iVar < nVar; ++iVar) {
    opt.lower[iVar] = SU2_TYPE::GetValue(lowerlimit[iVar]);
    opt.upper[iVar] = SU2_TYPE::GetValue(upperlimit[iVar]);
  }
  opt.density = deviceFlow.primitives.ptr + prim_idx.Density();
  opt.densityStride = deviceFlow.primitives.ld;
  DeviceSST().UpdateSolution(increment, opt);

  SyncHostBoundaryRows();
}

#endif  // SU2_ENABLE_GEOMETRY_DEVICE
