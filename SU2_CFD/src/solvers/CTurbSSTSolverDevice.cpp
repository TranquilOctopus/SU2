/*!
 * \file CTurbSSTSolverDevice.cpp
 * \brief The SST turbulence model on the device: its iteration with CUDA_OFFLOAD= (..., TURBULENCE) (CTurbSSTDevice
 *        kernels, the gradient and limiter kernels of the flow on the solution of k and omega).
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
#include "../../../Common/include/toolboxes/CStartupProfile.hpp"

#ifdef SU2_ENABLE_GEOMETRY_DEVICE

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <sstream>

#include "../../include/gradients/computeGradientsLeastSquaresGPU.hpp"
#include "../../include/limiters/computeLimitersGPU.hpp"
#include "../../include/numerics/turbulent/turb_sst_functions.hpp"
#include "../../include/solvers/CTurbDeviceCommon.hpp"
#include "../../include/variables/CEulerVariable.hpp"
#include "../../include/variables/CFlowVariable.hpp"
#include "../../include/variables/CIncEulerVariable.hpp"
#include "../../include/variables/CTurbSSTVariable.hpp"

bool CTurbSSTSolver::DeviceSupported(const CGeometry* geometry, const CConfig* config, std::string& why) const {
  const auto kindGrad = config->GetKind_Gradient_Method();
  const auto kindRecon = config->GetKind_Gradient_Method_Recon();

  if (geometry->GetnDim() != 2 && geometry->GetnDim() != 3) why = "only 2D and 3D";
  else if (config->GetKind_HybridRANSLES() != NO_HYBRIDRANSLES) why = "hybrid RANS/LES";
  else if (config->GetKind_Trans_Model() != TURB_TRANS_MODEL::NONE) why = "transition models";
  else if (sstParsedOptions.production != SST_OPTIONS::NONE) {
    why = "the production variants, the compressibility corrections and the UQ methodology";
  } else if (config->GetAxisymmetric()) why = "axisymmetric flow";
  else if (config->GetDynamic_Grid()) why = "dynamic grids";
  else if (config->GetPyCustomSource()) why = "custom source terms";
  else if (config->GetTime_Marching() == TIME_MARCHING::HARMONIC_BALANCE) why = "harmonic balance";
  else if (ReducerStrategy) why = "the reducer strategy of the edge loop";
  else if (Jacobian.QuantizedStorage()) why = "quantized matrix storage";
  else if (kindGrad != GREEN_GAUSS && kindGrad != WEIGHTED_LEAST_SQUARES) why = "this gradient method";
  else if (config->GetReconstructionGradientRequired() && kindRecon != GREEN_GAUSS && kindRecon != LEAST_SQUARES &&
           kindRecon != WEIGHTED_LEAST_SQUARES) {
    why = "this reconstruction gradient method";
  } else if (config->GetKind_SlopeLimit() != LIMITER::NONE && !lim_gpu::IsSupported(config->GetKind_SlopeLimit())) {
    why = "this limiter";
  } else if (!geometry->GetDevice(config).GetHalo().IsComplete()) why = "periodic halos";
  else return true;
  return false;
}

void CTurbSSTSolver::InitDeviceSST(const CGeometry* geometry, const CConfig* config) {
  if (deviceSST) return;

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

  const size_t nPoint_ = geometry->GetnPoint(), nEdge = geometry->GetnEdge();

  /*--- Maps and colours, the colouring of the CPU loop if there is one (the kernel makes its own otherwise). ---*/
  std::vector<ef_device::EdgeColor> colors;
#ifdef HAVE_OMP
  for (const auto& color : EdgeColoring) colors.push_back({color.indices, color.size});
#endif
  std::vector<uint32_t> noMatrixMap;
  const uint32_t* edgeToLower = Jacobian.EdgeToLowerMap();
  if (edgeToLower == nullptr) {
    noMatrixMap.resize(nEdge);
    std::iota(noMatrixMap.begin(), noMatrixMap.end(), 0u);
    edgeToLower = noMatrixMap.data();
  }

  std::vector<double> wallDistance(nPoint_);
  for (size_t iPoint = 0; iPoint < nPoint_; ++iPoint) wallDistance[iPoint] = geometry->nodes->GetWall_Distance(iPoint);

  deviceSST.reset(new sst_gpu::CTurbSSTDevice(geometry->GetDevice(config), setup, nEdge, geometry->edges->GetNodePtr(0),
                                              geometry->edges->GetNodePtr(1), edgeToLower, colors,
                                              wallDistance.data(), config->GetReconstructionGradientRequired()));
  deviceSST->SetTiming(turb_gpu::TurbTimingRequested());
  StartupProfile::Mark("SST device setup");

  if (rank == MASTER_NODE) {
    std::cout << "CUDA kernels of the SST model: " << deviceSST->NumColors() << " edge colors"
              << (deviceSST->ColoringRebuilt() ? " (rebuilt, the coloring of the host was not usable)." : ".")
              << std::endl;
  }
}

/*--- CUDA_OFFLOAD= (..., TURBULENCE): the iteration of the model on the device. ---*/

void CTurbSSTSolver::DecideDeviceRun(CGeometry* geometry, CConfig* config) {
  if (deviceRunInit) return;
  deviceRunInit = true;
  deviceRun = config->GetCUDA_Offload(CUDA_OFFLOAD::TURBULENCE) && (MGLevel == MESH_0);
  if (!deviceRun) return;

  /*--- No silent fallback to the CPU: whatever the device cannot do ends the run. ---*/
  std::string why;
  if (!DeviceSupported(geometry, config, why)) {
    SU2_MPI::Error("CUDA_OFFLOAD= (TURBULENCE) is not available: " + why + ".", CURRENT_FUNCTION);
  }
}

ef_device::AssemblyTargets CTurbSSTSolver::DeviceTargets() {
  ef_device::AssemblyTargets targets;
  targets.residual = LinSysRes.GetDevicePointer();
  const auto blocks = Jacobian.DeviceBlockArrays();
  targets.diagonal = blocks.d;
  targets.lower = blocks.l;
  targets.upper = blocks.u;
  targets.nnzLower = blocks.nnzL;
  targets.nnzUpper = blocks.nnzU;
  return targets;
}

void CTurbSSTSolver::StartDeviceRun(CGeometry* geometry, CSolver** solver_container, CConfig* config) {
  if (deviceSST && deviceFlowSolver != nullptr) return;

  const auto targets = DeviceTargets();
  if (targets.residual == nullptr || targets.diagonal == nullptr || targets.lower == nullptr ||
      targets.upper == nullptr) {
    SU2_MPI::Error("CUDA_OFFLOAD= (TURBULENCE): the linear system of the SST model has no device arrays "
                   "(ENABLE_CUDA= YES is needed).", CURRENT_FUNCTION);
  }
  if (solver_container[FLOW_SOL]->GetFlowStateDevice() == nullptr) {
    SU2_MPI::Error("CUDA_OFFLOAD= (TURBULENCE): the flow solver does not keep its state on the device "
                   "(CUDA_OFFLOAD= FLUXES).", CURRENT_FUNCTION);
  }

  InitDeviceSST(geometry, config);
  deviceFlowSolver = solver_container[FLOW_SOL];
  deviceGhostSlot.assign(nMarker, -1);
  deviceWallSlot.assign(nMarker, -1);
  deviceGhostVertex.assign(nMarker, {});

  /*--- The solution and the blending function of the host (initial or restart) are the first ones on the device. ---*/
  deviceSST->UploadSolution(nodes->GetSolution().data());
  deviceSST->UploadF1(nodes->GetF1blending().data());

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
  deviceSST->SetHostRows(hostRowPoints.size(), hostRowPoints.data());
  hostRowStage.resize(hostRowPoints.size() * nVar);

  if (rank == MASTER_NODE) {
    std::cout << "CUDA_OFFLOAD: the SST model of the finest grid runs on the GPU (gradients, limiter, blending, edge "
              << "fluxes, source, boundary conditions, linear system, update, eddy viscosity); the host gets the "
              << "solution and the eddy viscosity only for the multigrid restriction and the output." << std::endl;
  }
}

void CTurbSSTSolver::DevicePreprocessing(CGeometry* geometry, CSolver** solver_container, CConfig* config) {
  StartDeviceRun(geometry, solver_container, config);
  auto& device = *deviceSST;
  /*--- A solution written on the host since the last iteration (Python interface). ---*/
  UploadModifiedSolution();
  const auto& geomDevice = geometry->GetDevice(config);
  const size_t nDim_ = geometry->GetnDim();

  auto* flowSolver = solver_container[FLOW_SOL];
  auto* flowNodes = su2staticcast_p<CFlowVariable*>(flowSolver->GetNodes());

  /*--- The constants of the iteration, as the CPU builds them for the edge loop. ---*/
  using Indices = CEulerVariable::CIndices<unsigned short>;
  deviceEdge.opt = ScalarFluxOptions::Interior(*config, config->GetBounded_Turb(), config->GetUse_Accurate_Turb_Jacobians());
  deviceEdge.params = sgpu::CScalarFlux_SST<su2double, Indices, 2, 2>::ParamsFromConfig(*config);

  /*--- Gradients and limiter of k and omega, as CScalarSolver::CommonPreprocessing. ---*/
  const bool limiter = (config->GetKind_SlopeLimit() != LIMITER::NONE) && (config->GetInnerIter() <= config->GetLimiterIter());
  const bool muscl = config->GetMUSCL();

  if (config->GetReconstructionGradientRequired()) {
    const auto method = config->GetKind_Gradient_Method_Recon();
    ls_gpu::ComputeFieldGradient(geomDevice, method != GREEN_GAUSS, method == WEIGHTED_LEAST_SQUARES, device.Solution(),
                                 2, device.GradRecon(), 2, -1);
  }
  ls_gpu::ComputeFieldGradient(geomDevice, config->GetKind_Gradient_Method() == WEIGHTED_LEAST_SQUARES, true,
                               device.Solution(), 2, device.Gradient(), 2, -1);
  hostGradientStale = true;
  if (limiter && muscl) {
    lim_gpu::ComputeFieldLimiter(*geometry, geomDevice, *config, config->GetKind_SlopeLimit(), config->GetMUSCL_Kappa(),
                                 device.Solution(), 2, device.GradRecon(), 2 * nDim_, device.Limiter(), 2, 2);
    hostLimiterStale = true;
  }

  /*--- The flow data, all on the device, and the CFLs. ---*/
  deviceFlow = turb_gpu::MakeFlowInputs(flowSolver, config, deviceEdge.params);
  device.SetLocalCFL(nodes->GetLocalCFLData(), flowNodes->GetLocalCFLData());

  /*--- Vorticity and strain rate of the flow (the host does not compute them with the model on the device). ---*/
  device.ComputeVorticityStrain(deviceFlow);
}

void CTurbSSTSolver::DevicePostprocessing(CGeometry* geometry, CConfig* config) {
  auto& device = *deviceSST;
  const auto& geomDevice = geometry->GetDevice(config);

  /*--- The gradient of the new solution, the blending functions (the source and the edges of the next iteration read
   *    them) and the eddy viscosity, from the flow data of this iteration (vorticity and strain were computed in the
   *    preprocessing from the flow gradient, which did not change since). ---*/
  ls_gpu::ComputeFieldGradient(geomDevice, config->GetKind_Gradient_Method() == WEIGHTED_LEAST_SQUARES, true,
                               device.Solution(), 2, device.Gradient(), 2, -1);

  using Indices = CEulerVariable::CIndices<unsigned short>;
  const auto params = sgpu::CScalarFlux_SST<su2double, Indices, 2, 2>::ParamsFromConfig(*config);
  const auto flow = turb_gpu::MakeFlowInputs(deviceFlowSolver, config, params);
  device.ComputeBlending(flow);
  device.ComputeEddyViscosity(flow);

  deviceMuTValid = true;
  hostSolutionStale = true;
  hostGradientStale = true;
}

void CTurbSSTSolver::DeviceGhostBoundary(CGeometry* geometry, CSolver** solver_container, CConfig* config,
                                         unsigned short val_marker, turb_gpu::GhostKind kind) {
  auto* flowSolver = solver_container[FLOW_SOL];
  auto& device = *deviceSST;
  const size_t nPrim = flowSolver->GetnPrimVar();

  if (deviceFlow.primitives.ld != nPrim) {
    SU2_MPI::Error("CUDA_OFFLOAD= (TURBULENCE): the primitives of the boundary have another layout than those of the "
                   "flow.", CURRENT_FUNCTION);
  }

  /*--- Once: the vertices of the marker that contribute (domain points) with their outward normals. ---*/
  if (deviceGhostSlot[val_marker] < 0) {
    std::vector<unsigned long> points;
    std::vector<double> normals;
    auto& vertices = deviceGhostVertex[val_marker];
    vertices.clear();
    for (auto iVertex = 0u; iVertex < geometry->nVertex[val_marker]; iVertex++) {
      const auto iPoint = geometry->vertex[val_marker][iVertex]->GetNode();
      if (!geometry->nodes->GetDomain(iPoint)) continue;
      vertices.push_back(iVertex);
      points.push_back(iPoint);
      /*--- Vertex normals point into the domain, the flux convention needs them outward. ---*/
      for (auto iDim = 0u; iDim < nDim; ++iDim) normals.push_back(-geometry->vertex[val_marker][iVertex]->GetNormal(iDim));
    }
    const double inf[2] = {SU2_TYPE::GetValue(Solution_Inf[0]), SU2_TYPE::GetValue(Solution_Inf[1])};
    deviceGhostSlot[val_marker] = static_cast<long>(
        device.AddGhostMarker(kind, points.size(), points.data(), normals.data(), nPrim, inf));
  }
  const auto& vertices = deviceGhostVertex[val_marker];

  /*--- The ghost state of the iteration: the characteristic primitives that the flow boundary condition set on the
   *    host, and, for an inlet, k and omega from them (as CTurbSSTSolver::BC_Inlet). ---*/
  ghostPrimStage.resize(vertices.size() * nPrim);
  for (size_t k = 0; k < vertices.size(); ++k) {
    const su2double* V = flowSolver->GetCharacPrimVar(val_marker, vertices[k]);
    for (size_t j = 0; j < nPrim; ++j) ghostPrimStage[k * nPrim + j] = SU2_TYPE::GetValue(V[j]);
  }

  if (kind == turb_gpu::GhostKind::INLET) {
    CFluidModel* FluidModel = flowSolver->GetFluidModel();
    ghostSolStage.resize(vertices.size() * nVar);
    for (size_t k = 0; k < vertices.size(); ++k) {
      const auto iVertex = vertices[k];
      const auto* V_inlet = flowSolver->GetCharacPrimVar(val_marker, iVertex);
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
      ghostSolStage[k * nVar + 0] = SU2_TYPE::GetValue(Inlet_Vars[0]);
      ghostSolStage[k * nVar + 1] = SU2_TYPE::GetValue(Inlet_Vars[1]);
    }
  }

  const auto slot = static_cast<size_t>(deviceGhostSlot[val_marker]);
  device.SetGhostState(slot, ghostPrimStage.data(), kind == turb_gpu::GhostKind::INLET ? ghostSolStage.data() : nullptr);

  /*--- The diffusive term at this boundary causes serious convergence problems: the convective flux alone (the outlet
   *    and the far field as well, as BoundaryFluxResidual of the CPU). ---*/
  turb_gpu::EdgeInputs boundary = deviceEdge;
  boundary.opt = ScalarFluxOptions::BoundaryConvective(*config, config->GetBounded_Turb());
  device.ApplyGhostFlux(slot, deviceFlow, boundary, DeviceTargets());
}

void CTurbSSTSolver::DeviceWallBoundary(CGeometry* geometry, CSolver** solver_container, CConfig* config,
                                        unsigned short val_marker) {
  auto& device = *deviceSST;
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
  deviceSST->DownloadHostRows(hostRowStage.data());
  for (size_t k = 0; k < hostRowPoints.size(); ++k) {
    for (unsigned short iVar = 0; iVar < nVar; ++iVar) nodes->SetSolution(hostRowPoints[k], iVar, hostRowStage[k * nVar + iVar]);
  }
}

void CTurbSSTSolver::DeviceImplicitIteration(CGeometry* geometry, CSolver** solver_container, CConfig* config) {
  /*--- Vol/dt in the diagonal, right hand side, zero initial guess, residual norms. ---*/
  std::array<turb_gpu::ResidualNorm, 2> norms;
  BEGIN_SU2_OMP_SAFE_GLOBAL_ACCESS {
    const auto targets = DeviceTargets();
    norms = deviceSST->PrepareImplicitSystem(targets.diagonal, targets.residual, LinSysSol.GetDevicePointer());
    /*--- The matrix is complete on the device (the host one is not used), and so is the right hand side. ---*/
    Jacobian.SetDeviceAssembled(true);
    System.SetDeviceResident(true);
  }
  END_SU2_OMP_SAFE_GLOBAL_ACCESS

  /*--- The residual norms, as ResidualReductions_FromAllThreads does with the ones of the threads. ---*/
  SetResToZero();
  BEGIN_SU2_OMP_SAFE_GLOBAL_ACCESS {
    for (unsigned short iVar = 0; iVar < nVar; ++iVar) {
      Residual_RMS[iVar] += norms[iVar].sumSquares;
      AddRes_Max(iVar, norms[iVar].maximum, geometry->nodes->GetGlobalIndex(norms[iVar].point),
                 geometry->nodes->GetCoord(norms[iVar].point));
    }
  }
  END_SU2_OMP_SAFE_GLOBAL_ACCESS
  SetResidual_RMS(geometry, config);

  auto iter = System.Solve(Jacobian, LinSysRes, LinSysSol, geometry, config);

  /*--- The update: conservative under-relaxation, clipping of k and omega, halo exchange. ---*/
  BEGIN_SU2_OMP_SAFE_GLOBAL_ACCESS {
    System.SetDeviceResident(false);
    SetIterLinSolver(iter);
    SetResLinSolver(System.GetResidual());
    Jacobian.SetDeviceAssembled(false);

    turb_gpu::UpdateOptions<2> opt;
    opt.underRelaxation = true;
    opt.allowableRatio = SU2_TYPE::GetValue(config->GetMaxUpdateFractionSST());
    for (unsigned short iVar = 0; iVar < nVar; ++iVar) {
      opt.lower[iVar] = SU2_TYPE::GetValue(lowerlimit[iVar]);
      opt.upper[iVar] = SU2_TYPE::GetValue(upperlimit[iVar]);
    }
    opt.density = deviceFlow.primitives.ptr + prim_idx.Density();
    opt.densityStride = deviceFlow.primitives.ld;
    deviceSST->UpdateSolution(LinSysSol.GetDevicePointer(), opt);

    hostSolutionStale = true;
    hostResidualStale = true;
    SyncHostBoundaryRows();
  }
  END_SU2_OMP_SAFE_GLOBAL_ACCESS
}

void CTurbSSTSolver::SetResidual_DualTime(CGeometry* geometry, CSolver** solver_container, CConfig* config,
                                        unsigned short iRKStep, unsigned short iMesh,
                                        unsigned short RunTime_EqSystem) {
  if (!deviceRun || !deviceSST) {
    CTurbSolver::SetResidual_DualTime(geometry, solver_container, config, iRKStep, iMesh, RunTime_EqSystem);
    return;
  }
  BEGIN_SU2_OMP_SAFE_GLOBAL_ACCESS {
    const bool secondOrder = (config->GetTime_Marching() == TIME_MARCHING::DT_STEPPING_2ND);
    if (!deviceSST->TimeLevelsCurrent()) {
      deviceSST->UploadTimeLevels(nodes->GetSolution_time_n().data(),
                                   secondOrder ? nodes->GetSolution_time_n1().data() : nullptr);
    }

    turb_gpu::DualTimeInputs inputs;
    inputs.boundedScalar = BoundedScalar;
    inputs.timeStep = SU2_TYPE::GetValue(config->GetDelta_UnstTimeND());
    /*--- k and omega are conservative: the density of each time level. ---*/
    CSolver::DeviceDensityTimeLevels levels;
    if (!solver_container[FLOW_SOL]->GetDeviceDensityTimeLevels(config, levels)) {
      SU2_MPI::Error("CUDA_OFFLOAD= (TURBULENCE): the flow solver has no density history on the device.",
                     CURRENT_FUNCTION);
    }
    inputs.density = levels.current;
    inputs.densityStride = levels.currentStride;
    inputs.densityN = levels.n;
    inputs.densityN1 = levels.n1;
    inputs.historyStride = levels.stride;
    deviceSST->AddDualTimeSource(inputs, DeviceTargets());
  }
  END_SU2_OMP_SAFE_GLOBAL_ACCESS
}

void CTurbSSTSolver::TimeLevelsModifiedOnHost() {
  if (!deviceRun || !deviceSST) return;
  SU2_OMP_SAFE_GLOBAL_ACCESS(deviceSST->TimeLevelsModifiedOnHost();)
}

void CTurbSSTSolver::PreviousSolutionsModifiedOnHost() {
  if (!deviceRun || !deviceSST) return;
  SU2_OMP_SAFE_GLOBAL_ACCESS(deviceSST->PreviousSolutionsModifiedOnHost();)
}

void CTurbSSTSolver::SolutionModifiedOnHost() {
  if (!deviceRun || !deviceSST) return;
  SU2_OMP_SAFE_GLOBAL_ACCESS(hostSolutionModified = true;)
}

void CTurbSSTSolver::SyncHostGradient() {
  if (!deviceRun || !deviceSST) return;
  BEGIN_SU2_OMP_SAFE_GLOBAL_ACCESS {
    if (hostGradientStale) {
      auto& gradient = nodes->GetGradient();
      turb_gpu::DownloadArray(gradient.data(), deviceSST->Gradient(), nPoint * nVar * nDim * sizeof(double));
      hostGradientStale = false;
    }
  }
  END_SU2_OMP_SAFE_GLOBAL_ACCESS
}

void CTurbSSTSolver::LocalCFLModifiedOnHost() {
  if (!deviceRun || !deviceSST) return;
  BEGIN_SU2_OMP_SAFE_GLOBAL_ACCESS {
    /*--- The host numbers are the current ones, not those of an adaption on the device. ---*/
    deviceSST->LocalCFLModifiedOnHost();
    hostLocalCFLStale = false;
  }
  END_SU2_OMP_SAFE_GLOBAL_ACCESS
}

void CTurbSSTSolver::Set_OldSolution() {
  if (deviceRun && deviceSST) {
    SU2_OMP_SAFE_GLOBAL_ACCESS(deviceSST->SetOldSolution();)
    return;
  }
  CSolver::Set_OldSolution();
}

void CTurbSSTSolver::SetTime_Step(CGeometry* geometry, CSolver** solver_container, CConfig* config,
                                  unsigned short iMesh, unsigned long Iteration) {
  if (deviceRun && deviceSST) {
    BEGIN_SU2_OMP_SAFE_GLOBAL_ACCESS {
      deviceSST->ComputeTimeStep(deviceFlow);
      hostDeltaTimeStale = true;
    }
    END_SU2_OMP_SAFE_GLOBAL_ACCESS
    return;
  }
  CTurbSolver::SetTime_Step(geometry, solver_container, config, iMesh, Iteration);
}

void CTurbSSTSolver::ImplicitEuler_Iteration(CGeometry* geometry, CSolver** solver_container, CConfig* config) {
  if (deviceRun && deviceSST) {
    DeviceImplicitIteration(geometry, solver_container, config);
    return;
  }
  CTurbSolver::ImplicitEuler_Iteration(geometry, solver_container, config);
}

void CTurbSSTSolver::SyncHostSolution() {
  if (!deviceRun || !deviceSST) return;
  BEGIN_SU2_OMP_SAFE_GLOBAL_ACCESS {
    if (hostSolutionStale) {
      deviceSST->DownloadSolution(nodes->GetSolution().data());
      if (deviceMuTValid) deviceSST->DownloadEddyViscosity(nodes->GetmuTData());
      hostSolutionStale = false;
    }
  }
  END_SU2_OMP_SAFE_GLOBAL_ACCESS
}

bool CTurbSSTSolver::GetDeviceCFLArraysForWrite(DeviceCFLArrays& arrays) {
  if (!deviceRun || !deviceSST) return false;
  arrays.localCFL = deviceSST->LocalCFLData();
  arrays.flowLocalCFL = deviceSST->FlowLocalCFLData();
  arrays.underRelaxation = deviceSST->UnderRelaxation();
  hostLocalCFLStale = true;
  return true;
}

void CTurbSSTSolver::SyncHostFlowState(const CConfig* config) {
  if (!deviceRun || !deviceSST) return;
  SyncHostSolution();

  BEGIN_SU2_OMP_SAFE_GLOBAL_ACCESS {
    if (hostLocalCFLStale) {
      deviceSST->DownloadLocalCFL(nodes->GetLocalCFLData());
      hostLocalCFLStale = false;
    }
    if (hostDeltaTimeStale) {
      deviceSST->DownloadDeltaTime(nodes->GetDelta_TimeData());
      hostDeltaTimeStale = false;
    }
  }
  END_SU2_OMP_SAFE_GLOBAL_ACCESS

  /*--- The limiter of the volume output. ---*/
  BEGIN_SU2_OMP_SAFE_GLOBAL_ACCESS {
    if (hostLimiterStale) {
      turb_gpu::DownloadArray(nodes->GetLimiter().data(), deviceSST->Limiter(), nPoint * nVar * sizeof(double));
      hostLimiterStale = false;
    }
  }
  END_SU2_OMP_SAFE_GLOBAL_ACCESS

  /*--- The residual of the output is the right hand side of the last system, which stays on the device. ---*/
  BEGIN_SU2_OMP_SAFE_GLOBAL_ACCESS {
    if (hostResidualStale) {
      turb_gpu::DownloadArray(&LinSysRes[0], LinSysRes.GetDevicePointer(), nPoint * nVar * sizeof(double));
      hostResidualStale = false;
    }
  }
  END_SU2_OMP_SAFE_GLOBAL_ACCESS

  /*--- The vorticity and the strain rate of the flow are computed here (not on the host) with the model on the
   *    device. ---*/
  BEGIN_SU2_OMP_SAFE_GLOBAL_ACCESS {
    if (deviceFlowSolver != nullptr) {
      auto* flowNodes = su2staticcast_p<CFlowVariable*>(deviceFlowSolver->GetNodes());
      const size_t nPoint_ = nPoint;
      std::vector<double> vorticity(3 * nPoint_), strain(nPoint_);
      deviceSST->DownloadVorticityStrain(vorticity.data(), strain.data());
      for (size_t iPoint = 0; iPoint < nPoint_; ++iPoint) {
        auto* v = flowNodes->GetVorticity(iPoint);
        for (size_t k = 0; k < 3; ++k) v[k] = vorticity[3 * iPoint + k];
        flowNodes->GetStrainMag()(iPoint) = strain[iPoint];
      }
    }
  }
  END_SU2_OMP_SAFE_GLOBAL_ACCESS
}

void CTurbSSTSolver::ReportDeviceTransfers(const CConfig* config, unsigned long iter) {
  if (!deviceRun || !deviceSST || !config->GetCUDA_Offload_Verbose() || !config->GetCUDA()) return;

  /*--- Everything of the model that crosses the bus, by what is moved (totals since the start). ---*/
  struct Kind {
    const char* name;
    size_t up, down;
  };
  const auto& t = deviceSST->Transfers();
  const auto matrix = Jacobian.GetTransferStats();
  const auto system = System.GetTransferStats();
  const std::vector<Kind> kinds = {
      {"SST solution (first upload, MG, output)", t.solutionUp, t.solutionDown},
      {"SST eddy viscosity (MG, output)", 0, t.eddyViscosityDown},
      {"vorticity, strain (output)", 0, t.vorticityDown},
      {"SST boundary solution rows (flow BCs)", 0, t.rowsDown},
      {"SST boundary ghost states", t.boundaryUp, 0},
      {"SST local CFL", t.cflUp, t.cflDown},
      {"SST local time step (output)", 0, t.deltaTimeDown},
      {"SST residual norms", 0, t.scalarsDown},
      {"SST matrix D", matrix.upDiagonal, 0},
      {"SST matrix L/U", matrix.upOffDiagonal, 0},
      {"SST right hand side", system.upRhs, 0},
      {"SST linear solution", system.upSolution, system.downSolution},
  };
  if (reportedKindUp.size() != kinds.size()) {
    reportedKindUp.assign(kinds.size(), 0);
    reportedKindDown.assign(kinds.size(), 0);
  }

  if (rank == MASTER_NODE) {
    for (const bool upward : {true, false}) {
      std::ostringstream line;
      line << std::fixed << std::setprecision(2);
      double total = 0.0;
      for (size_t k = 0; k < kinds.size(); ++k) {
        const size_t now = upward ? kinds[k].up : kinds[k].down;
        const size_t before = upward ? reportedKindUp[k] : reportedKindDown[k];
        total += (now - before) / 1.0e6;
        if (now != before) line << ", " << kinds[k].name << " " << (now - before) / 1.0e6;
      }
      std::cout << "CUDA_OFFLOAD iteration " << iter << " (SST model): " << (upward ? "host to device" : "device to host")
                << " by kind, total " << total << " MB (MB" << line.str() << ")." << std::endl;
    }
  }
  for (size_t k = 0; k < kinds.size(); ++k) {
    reportedKindUp[k] = kinds[k].up;
    reportedKindDown[k] = kinds[k].down;
  }
}

#endif  // SU2_ENABLE_GEOMETRY_DEVICE
