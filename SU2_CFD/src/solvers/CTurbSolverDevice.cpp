/*!
 * \file CTurbSolverDevice.cpp
 * \brief What the turbulence models share on the device: their iteration with CUDA_OFFLOAD= (..., TURBULENCE), driven
 *        through turb_gpu::CTurbDeviceInterface. CTurbSASolverDevice.cpp and CTurbSSTSolverDevice.cpp hold what is
 *        particular to a model.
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

#include "../../include/solvers/CTurbSolver.hpp"

#ifdef SU2_ENABLE_GEOMETRY_DEVICE

#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>

#include "../../include/gradients/computeGradientsLeastSquaresGPU.hpp"
#include "../../include/limiters/computeLimitersGPU.hpp"
#include "../../include/solvers/CTurbDeviceCommon.hpp"
#include "../../include/variables/CFlowVariable.hpp"

bool CTurbSolver::DeviceSupported(const CGeometry* geometry, const CConfig* config, std::string& why) const {
  const auto kindGrad = config->GetKind_Gradient_Method();
  const auto kindRecon = config->GetKind_Gradient_Method_Recon();

  why = DeviceUnsupportedByModel(config);
  if (!why.empty()) return false;

  if (geometry->GetnDim() != 2 && geometry->GetnDim() != 3) why = "only 2D and 3D";
  else if (config->GetAxisymmetric()) why = "axisymmetric flow";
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

void CTurbSolver::DecideDeviceRun(CGeometry* geometry, CConfig* config) {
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

ef_device::AssemblyTargets CTurbSolver::DeviceTargets() {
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

void CTurbSolver::StartDeviceRun(CGeometry* geometry, CSolver** solver_container, CConfig* config) {
  if (turbDevice && deviceFlowSolver != nullptr) return;

  const auto targets = DeviceTargets();
  if (targets.residual == nullptr || targets.diagonal == nullptr || targets.lower == nullptr ||
      targets.upper == nullptr) {
    SU2_MPI::Error("CUDA_OFFLOAD= (TURBULENCE): the linear system of the " + SolverName + " model has no device arrays "
                   "(ENABLE_CUDA= YES is needed).", CURRENT_FUNCTION);
  }
  if (solver_container[FLOW_SOL]->GetFlowStateDevice() == nullptr) {
    SU2_MPI::Error("CUDA_OFFLOAD= (TURBULENCE): the flow solver does not keep its state on the device "
                   "(CUDA_OFFLOAD= FLUXES).", CURRENT_FUNCTION);
  }

  if (!turbDevice) {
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

    turbDevice = CreateDevice(geometry, config, colors, edgeToLower, wallDistance);

    if (rank == MASTER_NODE) {
      std::cout << "CUDA kernels of the " << SolverName << " model: " << turbDevice->NumColors() << " edge colors"
                << (turbDevice->ColoringRebuilt() ? " (rebuilt, the coloring of the host was not usable)." : ".")
                << std::endl;
    }
  }

  deviceFlowSolver = solver_container[FLOW_SOL];
  deviceGhostSlot.assign(nMarker, -1);
  deviceWallSlot.assign(nMarker, -1);
  deviceGhostVertex.assign(nMarker, {});

  /*--- The solution of the host (initial or restart) is the first one on the device. ---*/
  turbDevice->UploadSolution(nodes->GetSolution().data());
  UploadInitialModelState(geometry, config);

  if (rank == MASTER_NODE) {
    const bool blending = config->GetKind_Turb_Model() == TURB_MODEL::SST;
    std::cout << "CUDA_OFFLOAD: the " << SolverName << " model of the finest grid runs on the GPU (gradients, limiter, "
              << (blending ? "blending, " : "")
              << "edge fluxes, source, boundary conditions, linear system, update, eddy viscosity); the host gets the "
              << "solution and the eddy viscosity only for the multigrid restriction and the output." << std::endl;
  }
}

void CTurbSolver::DevicePreprocessing(CGeometry* geometry, CSolver** solver_container, CConfig* config) {
  StartDeviceRun(geometry, solver_container, config);
  auto& device = *turbDevice;
  /*--- A solution written on the host since the last iteration (Python interface). ---*/
  UploadModifiedSolution();
  const auto& geomDevice = geometry->GetDevice(config);
  const size_t nDim_ = geometry->GetnDim();

  auto* flowSolver = solver_container[FLOW_SOL];
  auto* flowNodes = su2staticcast_p<CFlowVariable*>(flowSolver->GetNodes());

  /*--- The constants of the iteration, as the CPU builds them for the edge loop. ---*/
  deviceEdge.opt = ScalarFluxOptions::Interior(*config, config->GetBounded_Turb(), config->GetUse_Accurate_Turb_Jacobians());
  deviceEdge.params = DeviceFluxParams(config);

  /*--- Gradients and limiter of the turbulence variables, as CScalarSolver::CommonPreprocessing. ---*/
  const bool limiter = (config->GetKind_SlopeLimit() != LIMITER::NONE) && (config->GetInnerIter() <= config->GetLimiterIter());
  const bool muscl = config->GetMUSCL();

  if (config->GetReconstructionGradientRequired()) {
    const auto method = config->GetKind_Gradient_Method_Recon();
    ls_gpu::ComputeFieldGradient(geomDevice, method != GREEN_GAUSS, method == WEIGHTED_LEAST_SQUARES, device.Solution(),
                                 nVar, device.GradRecon(), nVar, -1);
  }
  ls_gpu::ComputeFieldGradient(geomDevice, config->GetKind_Gradient_Method() == WEIGHTED_LEAST_SQUARES, true,
                               device.Solution(), nVar, device.Gradient(), nVar, -1);
  hostGradientStale = true;
  if (limiter && muscl) {
    lim_gpu::ComputeFieldLimiter(*geometry, geomDevice, *config, config->GetKind_SlopeLimit(), config->GetMUSCL_Kappa(),
                                 device.Solution(), nVar, device.GradRecon(), nVar * nDim_, device.Limiter(), nVar, nVar);
    hostLimiterStale = true;
  }

  /*--- The flow data, all on the device, and the CFLs. ---*/
  deviceFlow = turb_gpu::MakeFlowInputs(flowSolver, config, deviceEdge.params);
  device.SetLocalCFL(nodes->GetLocalCFLData(), flowNodes->GetLocalCFLData());

  /*--- Vorticity and strain rate of the flow (the host does not compute them with the model on the device). ---*/
  device.ComputeVorticityStrain(deviceFlow);
}

void CTurbSolver::DeviceUpwindResidual() {
  if (!turbDevice->ComputeEdgeResidual(deviceFlow, deviceEdge, DeviceTargets(), ef_device::ClearMode::DIAGONAL)) {
    SU2_MPI::Error("CUDA_OFFLOAD= (TURBULENCE): the edge loop of this problem has no GPU kernel.", CURRENT_FUNCTION);
  }
}

void CTurbSolver::DeviceSourceResidual(const CConfig* config) {
  turbDevice->ComputeSourceResidual(deviceFlow, config->GetKind_TimeIntScheme() == EULER_IMPLICIT, DeviceTargets());
}

void CTurbSolver::DeviceGhostBoundary(CGeometry* geometry, CSolver** solver_container, CConfig* config,
                                      unsigned short val_marker, turb_gpu::GhostKind kind) {
  auto* flowSolver = solver_container[FLOW_SOL];
  auto& device = *turbDevice;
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
    std::vector<double> inf(nVar);
    for (unsigned short iVar = 0; iVar < nVar; ++iVar) inf[iVar] = SU2_TYPE::GetValue(Solution_Inf[iVar]);
    deviceGhostSlot[val_marker] = static_cast<long>(
        device.AddGhostMarker(kind, points.size(), points.data(), normals.data(), nPrim, inf.data()));
  }
  const auto& vertices = deviceGhostVertex[val_marker];

  /*--- The ghost state of the iteration: the characteristic primitives that the flow boundary condition set on the
   *    host, and, for an inlet, the turbulence variables from them. ---*/
  ghostPrimStage.resize(vertices.size() * nPrim);
  for (size_t k = 0; k < vertices.size(); ++k) {
    const su2double* V = flowSolver->GetCharacPrimVar(val_marker, vertices[k]);
    for (size_t j = 0; j < nPrim; ++j) ghostPrimStage[k * nPrim + j] = SU2_TYPE::GetValue(V[j]);
  }

  if (kind == turb_gpu::GhostKind::INLET) {
    ghostSolStage.resize(vertices.size() * nVar);
    for (size_t k = 0; k < vertices.size(); ++k) {
      DeviceInletValues(flowSolver->GetFluidModel(), config, val_marker, vertices[k],
                        flowSolver->GetCharacPrimVar(val_marker, vertices[k]), &ghostSolStage[k * nVar]);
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

void CTurbSolver::DeviceImplicitIteration(CGeometry* geometry, CSolver** solver_container, CConfig* config) {
  /*--- Vol/dt in the diagonal, right hand side, zero initial guess, residual norms. ---*/
  turb_gpu::ResidualNorm norms[2];
  BEGIN_SU2_OMP_SAFE_GLOBAL_ACCESS {
    const auto targets = DeviceTargets();
    turbDevice->PrepareSystemAndNorms(targets.diagonal, targets.residual, LinSysSol.GetDevicePointer(), norms);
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

  /*--- The update: under-relaxation and clipping as the model does it, halo exchange. ---*/
  BEGIN_SU2_OMP_SAFE_GLOBAL_ACCESS {
    System.SetDeviceResident(false);
    SetIterLinSolver(iter);
    SetResLinSolver(System.GetResidual());
    Jacobian.SetDeviceAssembled(false);

    DeviceUpdateSolution(config, LinSysSol.GetDevicePointer());

    hostSolutionStale = true;
    hostResidualStale = true;
  }
  END_SU2_OMP_SAFE_GLOBAL_ACCESS
}

void CTurbSolver::SetResidual_DualTime(CGeometry* geometry, CSolver** solver_container, CConfig* config,
                                        unsigned short iRKStep, unsigned short iMesh,
                                        unsigned short RunTime_EqSystem) {
  if (!deviceRun || !turbDevice) {
    CScalarSolver<CTurbVariable>::SetResidual_DualTime(geometry, solver_container, config, iRKStep, iMesh,
                                                      RunTime_EqSystem);
    return;
  }
  BEGIN_SU2_OMP_SAFE_GLOBAL_ACCESS {
    const bool secondOrder = (config->GetTime_Marching() == TIME_MARCHING::DT_STEPPING_2ND);
    if (!turbDevice->TimeLevelsCurrent()) {
      turbDevice->UploadTimeLevels(nodes->GetSolution_time_n().data(),
                                   secondOrder ? nodes->GetSolution_time_n1().data() : nullptr);
    }

    turb_gpu::DualTimeInputs inputs;
    inputs.boundedScalar = BoundedScalar;
    inputs.timeStep = SU2_TYPE::GetValue(config->GetDelta_UnstTimeND());
    /*--- Conservative variables (k and omega): the density of each time level. ---*/
    if (Conservative) {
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
    }
    turbDevice->AddDualTimeSource(inputs, DeviceTargets());
  }
  END_SU2_OMP_SAFE_GLOBAL_ACCESS
}

void CTurbSolver::TimeLevelsModifiedOnHost() {
  if (!deviceRun || !turbDevice) return;
  SU2_OMP_SAFE_GLOBAL_ACCESS(turbDevice->TimeLevelsModifiedOnHost();)
}

void CTurbSolver::PreviousSolutionsModifiedOnHost() {
  if (!deviceRun || !turbDevice) return;
  SU2_OMP_SAFE_GLOBAL_ACCESS(turbDevice->PreviousSolutionsModifiedOnHost();)
}

void CTurbSolver::SolutionModifiedOnHost() {
  if (!deviceRun || !turbDevice) return;
  SU2_OMP_SAFE_GLOBAL_ACCESS(hostSolutionModified = true;)
}

void CTurbSolver::SyncHostGradient() {
  if (!deviceRun || !turbDevice) return;
  BEGIN_SU2_OMP_SAFE_GLOBAL_ACCESS {
    if (hostGradientStale) {
      auto& gradient = nodes->GetGradient();
      turb_gpu::DownloadArray(gradient.data(), turbDevice->Gradient(), nPoint * nVar * nDim * sizeof(double));
      hostGradientStale = false;
    }
  }
  END_SU2_OMP_SAFE_GLOBAL_ACCESS
}

void CTurbSolver::LocalCFLModifiedOnHost() {
  if (!deviceRun || !turbDevice) return;
  BEGIN_SU2_OMP_SAFE_GLOBAL_ACCESS {
    /*--- The host numbers are the current ones, not those of an adaption on the device. ---*/
    turbDevice->LocalCFLModifiedOnHost();
    hostLocalCFLStale = false;
  }
  END_SU2_OMP_SAFE_GLOBAL_ACCESS
}

void CTurbSolver::Set_OldSolution() {
  if (deviceRun && turbDevice) {
    SU2_OMP_SAFE_GLOBAL_ACCESS(turbDevice->SetOldSolution();)
    return;
  }
  CSolver::Set_OldSolution();
}

void CTurbSolver::SetTime_Step(CGeometry* geometry, CSolver** solver_container, CConfig* config,
                                  unsigned short iMesh, unsigned long Iteration) {
  if (deviceRun && turbDevice) {
    BEGIN_SU2_OMP_SAFE_GLOBAL_ACCESS {
      turbDevice->ComputeTimeStep(deviceFlow);
      hostDeltaTimeStale = true;
    }
    END_SU2_OMP_SAFE_GLOBAL_ACCESS
    return;
  }
  CScalarSolver<CTurbVariable>::SetTime_Step(geometry, solver_container, config, iMesh, Iteration);
}

void CTurbSolver::ImplicitEuler_Iteration(CGeometry* geometry, CSolver** solver_container, CConfig* config) {
  if (deviceRun && turbDevice) {
    DeviceImplicitIteration(geometry, solver_container, config);
    return;
  }
  CScalarSolver<CTurbVariable>::ImplicitEuler_Iteration(geometry, solver_container, config);
}

void CTurbSolver::SyncHostSolution() {
  if (!deviceRun || !turbDevice) return;
  BEGIN_SU2_OMP_SAFE_GLOBAL_ACCESS {
    if (hostSolutionStale) {
      turbDevice->DownloadSolution(nodes->GetSolution().data());
      if (deviceMuTValid) turbDevice->DownloadEddyViscosity(nodes->GetmuTData());
      hostSolutionStale = false;
    }
  }
  END_SU2_OMP_SAFE_GLOBAL_ACCESS
}

bool CTurbSolver::GetDeviceCFLArraysForWrite(DeviceCFLArrays& arrays) {
  if (!deviceRun || !turbDevice) return false;
  arrays.localCFL = turbDevice->LocalCFLData();
  arrays.flowLocalCFL = turbDevice->FlowLocalCFLData();
  arrays.underRelaxation = turbDevice->UnderRelaxation();
  hostLocalCFLStale = true;
  return true;
}

void CTurbSolver::SyncHostFlowState(const CConfig* config) {
  if (!deviceRun || !turbDevice) return;
  SyncHostSolution();

  BEGIN_SU2_OMP_SAFE_GLOBAL_ACCESS {
    if (hostLocalCFLStale) {
      turbDevice->DownloadLocalCFL(nodes->GetLocalCFLData());
      hostLocalCFLStale = false;
    }
    if (hostDeltaTimeStale) {
      turbDevice->DownloadDeltaTime(nodes->GetDelta_TimeData());
      hostDeltaTimeStale = false;
    }
  }
  END_SU2_OMP_SAFE_GLOBAL_ACCESS

  /*--- The limiter of the volume output. ---*/
  BEGIN_SU2_OMP_SAFE_GLOBAL_ACCESS {
    if (hostLimiterStale) {
      turb_gpu::DownloadArray(nodes->GetLimiter().data(), turbDevice->Limiter(), nPoint * nVar * sizeof(double));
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
      turbDevice->DownloadVorticityStrain(vorticity.data(), strain.data());
      for (size_t iPoint = 0; iPoint < nPoint_; ++iPoint) {
        auto* v = flowNodes->GetVorticity(iPoint);
        for (size_t k = 0; k < 3; ++k) v[k] = vorticity[3 * iPoint + k];
        flowNodes->GetStrainMag()(iPoint) = strain[iPoint];
      }
    }
  }
  END_SU2_OMP_SAFE_GLOBAL_ACCESS
}

void CTurbSolver::ReportDeviceTransfers(const CConfig* config, unsigned long iter) {
  if (!deviceRun || !turbDevice || !config->GetCUDA_Offload_Verbose() || !config->GetCUDA()) return;

  /*--- Everything of the model that crosses the bus, by what is moved (totals since the start). ---*/
  struct Kind {
    std::string name;
    size_t up, down;
  };
  const auto& t = turbDevice->Transfers();
  const std::string& model = SolverName;
  const auto matrix = Jacobian.GetTransferStats();
  const auto system = System.GetTransferStats();
  const std::vector<Kind> kinds = {
      {model + " solution (first upload, MG, output)", t.solutionUp, t.solutionDown},
      {model + " eddy viscosity (MG, output)", 0, t.eddyViscosityDown},
      {"vorticity, strain (output)", 0, t.vorticityDown},
      {model + " boundary solution rows (flow BCs)", 0, t.rowsDown},
      {model + " boundary ghost states", t.boundaryUp, 0},
      {model + " local CFL", t.cflUp, t.cflDown},
      {model + " local time step (output)", 0, t.deltaTimeDown},
      {model + " residual norms", 0, t.scalarsDown},
      {model + " matrix D", matrix.upDiagonal, 0},
      {model + " matrix L/U", matrix.upOffDiagonal, 0},
      {model + " right hand side", system.upRhs, 0},
      {model + " linear solution", system.upSolution, system.downSolution},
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
      std::cout << "CUDA_OFFLOAD iteration " << iter << " (" << SolverName << " model): " << (upward ? "host to device" : "device to host")
                << " by kind, total " << total << " MB (MB" << line.str() << ")." << std::endl;
    }
  }
  for (size_t k = 0; k < kinds.size(); ++k) {
    reportedKindUp[k] = kinds[k].up;
    reportedKindDown[k] = kinds[k].down;
  }
}

#endif  // SU2_ENABLE_GEOMETRY_DEVICE
