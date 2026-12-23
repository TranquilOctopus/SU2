/*!
 * \file CTurbSASolverDevice.cpp
 * \brief The SA turbulence model on the device: the evaluation of its residual and Jacobian (CTurbSADevice kernels, the
 *        gradient and limiter kernels of the flow on the solution of SA) and the SU2_GPU_CHECK_TURB comparison with the
 *        CPU solver.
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
#include "../../../Common/include/toolboxes/CStartupProfile.hpp"

#ifdef SU2_ENABLE_GEOMETRY_DEVICE

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <sstream>

#include "../../include/gradients/computeGradientsLeastSquaresGPU.hpp"
#include "../../include/limiters/computeLimitersGPU.hpp"
#include "../../include/solvers/CTurbDeviceCommon.hpp"
#include "../../include/numerics_simd/flow/edge_view_host.hpp"
#include "../../include/variables/CEulerVariable.hpp"
#include "../../include/variables/CFlowVariable.hpp"
#include "../../include/variables/CIncEulerVariable.hpp"

namespace {
using turb_gpu::check::Clock;
using turb_gpu::check::CompareRows;
using turb_gpu::check::Download;
using turb_gpu::check::DownloadBlocks;
using turb_gpu::check::HostBlocks;
using turb_gpu::check::FieldDiff;
using turb_gpu::check::Milliseconds;
}  // namespace

bool CTurbSASolver::DeviceSupported(const CGeometry* geometry, const CConfig* config, std::string& why) const {
  const auto sa = config->GetSAParsedOptions();
  const auto kindGrad = config->GetKind_Gradient_Method();
  const auto kindRecon = config->GetKind_Gradient_Method_Recon();

  if (nVar != 1) why = "stochastic backscatter (more than one equation)";
  else if (geometry->GetnDim() != 2 && geometry->GetnDim() != 3) why = "only 2D and 3D";
  else if (config->GetSBSParam().StochasticBackscatter) why = "stochastic backscatter";
  else if (config->GetKind_Trans_Model() != TURB_TRANS_MODEL::NONE) why = "transition models";
  else if (sa.comp || sa.bc) why = "the compressibility correction and the BC transition model";
  else if (sa.version != SA_OPTIONS::NONE && sa.version != SA_OPTIONS::NEG && sa.version != SA_OPTIONS::EDW) why = "SA version";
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

void CTurbSASolver::InitDeviceSA(const CGeometry* geometry, const CConfig* config) {
  if (deviceSA) return;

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

  std::vector<double> wallDistance(nPoint_), roughness(nPoint_);
  for (size_t iPoint = 0; iPoint < nPoint_; ++iPoint) {
    wallDistance[iPoint] = geometry->nodes->GetWall_Distance(iPoint);
    roughness[iPoint] = geometry->nodes->GetRoughnessHeight(iPoint);
  }

  deviceSA.reset(new sa_gpu::CTurbSADevice(geometry->GetDevice(config), setup, nEdge, geometry->edges->GetNodePtr(0),
                                           geometry->edges->GetNodePtr(1), edgeToLower, colors, wallDistance.data(),
                                           roughness.data(), config->GetReconstructionGradientRequired()));
  deviceSA->SetTiming(sa_gpu::TurbTimingRequested());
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
    deviceSA->EnableDES(des, maxLength.data());
  }
  StartupProfile::Mark("SA device setup");

  if (rank == MASTER_NODE) {
    std::cout << "CUDA kernels of the SA model: " << deviceSA->NumColors() << " edge colors"
              << (deviceSA->ColoringRebuilt() ? " (rebuilt, the coloring of the host was not usable)." : ".")
              << std::endl;
  }
}

sa_gpu::FlowInputs CTurbSASolver::MakeDeviceFlowInputs(CSolver* flowSolver, const CConfig* config,
                                                       const sf::ScalarFluxParams& params, bool requireDevice) {
  return turb_gpu::MakeFlowInputs(*deviceSA, flowSolver, config, params, requireDevice);
}

bool CTurbSASolver::ResidualOnDevice(CGeometry* geometry, CSolver** solver_container, CConfig* config,
                                     bool uploadSolution) {
  std::string why;
  if (!DeviceSupported(geometry, config, why)) {
    if (!turbCheckReported && rank == MASTER_NODE) {
      std::cout << "The SA model is not available on the device for this case: " << why << "." << std::endl;
    }
    turbCheckReported = true;
    return false;
  }

  const bool implicit = (config->GetKind_TimeIntScheme() == EULER_IMPLICIT);

  /*--- Where to assemble to: the device copies of the residual and the matrix of the linear system. ---*/
  ef_device::AssemblyTargets targets;
  targets.residual = LinSysRes.GetDevicePointer();
  if (targets.residual == nullptr) {
    if (!turbCheckReported && rank == MASTER_NODE) {
      std::cout << "The SA model is not available on the device: the linear system has no device arrays "
                   "(ENABLE_CUDA= YES is needed)." << std::endl;
    }
    turbCheckReported = true;
    return false;
  }
  if (implicit) {
    const auto blocks = Jacobian.DeviceBlockArrays();
    if (blocks.d == nullptr || blocks.l == nullptr || blocks.u == nullptr) {
      turbCheckReported = true;
      return false;
    }
    targets.diagonal = blocks.d;
    targets.lower = blocks.l;
    targets.upper = blocks.u;
    targets.nnzLower = blocks.nnzL;
    targets.nnzUpper = blocks.nnzU;
  }

  InitDeviceSA(geometry, config);
  auto& device = *deviceSA;
  const auto& geomDevice = geometry->GetDevice(config);
  const size_t nDim_ = geometry->GetnDim();

  /*--- Hybrid RANS/LES: the check compares the source with the length scale of the host. ---*/
  if (config->GetKind_HybridRANSLES() != NO_HYBRIDRANSLES) {
    std::vector<double> lengthScale(geometry->GetnPoint());
    for (size_t iPoint = 0; iPoint < lengthScale.size(); ++iPoint) {
      lengthScale[iPoint] = SU2_TYPE::GetValue(nodes->GetDES_LengthScale(iPoint));
    }
    device.UploadLengthScale(lengthScale.data());
  }

  auto* flowSolver = solver_container[FLOW_SOL];
  auto* flowNodes = su2staticcast_p<CFlowVariable*>(flowSolver->GetNodes());

  /*--- The constants of this evaluation, as the CPU builds them for the edge loop. ---*/
  using Indices = CEulerVariable::CIndices<unsigned short>;
  sa_gpu::EdgeInputs edge;
  edge.opt = ScalarFluxOptions::Interior(*config, config->GetBounded_Turb(), config->GetUse_Accurate_Turb_Jacobians());
  edge.params = sgpu::CScalarFlux_SA<su2double, Indices, 2, 1>::ParamsFromConfig(*config);

  /*--- Preprocessing: gradients and limiter of nu tilde, as CScalarSolver::CommonPreprocessing. ---*/
  const bool limiter = (config->GetKind_SlopeLimit() != LIMITER::NONE) && (config->GetInnerIter() <= config->GetLimiterIter());
  const bool muscl = config->GetMUSCL();

  if (uploadSolution) device.UploadSolution(nodes->GetSolution().data());

  const bool timing = sa_gpu::TurbTimingRequested();
  auto t0 = Clock::now();
  if (config->GetReconstructionGradientRequired()) {
    const auto method = config->GetKind_Gradient_Method_Recon();
    ls_gpu::ComputeFieldGradient(geomDevice, method != GREEN_GAUSS, method == WEIGHTED_LEAST_SQUARES, device.Solution(),
                                 1, device.GradRecon(), 1, -1);
  }
  ls_gpu::ComputeFieldGradient(geomDevice, config->GetKind_Gradient_Method() == WEIGHTED_LEAST_SQUARES, true,
                               device.Solution(), 1, device.Gradient(), 1, -1);
  if (timing) deviceStageMs[0] = Milliseconds(t0);

  t0 = Clock::now();
  if (limiter && muscl) {
    lim_gpu::ComputeFieldLimiter(*geometry, geomDevice, *config, config->GetKind_SlopeLimit(), config->GetMUSCL_Kappa(),
                                 device.Solution(), 1, device.GradRecon(), nDim_, device.Limiter(), 1, 1);
  }
  if (timing) deviceStageMs[1] = Milliseconds(t0);

  /*--- The flow data (primitives, gradients, limiters) and the CFLs. ---*/
  const auto flow = MakeDeviceFlowInputs(flowSolver, config, edge.params);
  device.SetLocalCFL(nodes->GetLocalCFLData(), flowNodes->GetLocalCFLData());

  /*--- Vorticity and strain rate of the flow, then the edges and the source, in the order of the CPU. ---*/
  device.ComputeVorticityStrain(flow);
  if (!device.ComputeEdgeResidual(flow, edge, targets, ef_device::ClearMode::DIAGONAL)) return false;
  device.ComputeSourceResidual(flow, implicit, targets);
  device.ComputeTimeStep(flow);
  return true;
}

void CTurbSASolver::CheckResidualDevice(CGeometry* geometry, CSolver** solver_container, CConfig* config) {
  if (!ResidualOnDevice(geometry, solver_container, config, true)) return;
  ++turbChecks;

  const bool implicit = (config->GetKind_TimeIntScheme() == EULER_IMPLICIT);
  const size_t nPoint_ = geometry->GetnPoint(), nPointDomain_ = geometry->GetnPointDomain(), nDim_ = geometry->GetnDim();
  auto& device = *deviceSA;
  auto* flowNodes = su2staticcast_p<CFlowVariable*>(solver_container[FLOW_SOL]->GetNodes());

  const bool limiter = (config->GetKind_SlopeLimit() != LIMITER::NONE) && (config->GetInnerIter() <= config->GetLimiterIter());
  const bool muscl = config->GetMUSCL();

  struct Entry {
    std::string name;
    FieldDiff domain, halo;
  };
  std::vector<Entry> entries;
  auto add = [&](const std::string& name, const FieldDiff& domain, const FieldDiff& halo) {
    entries.push_back({name, domain, halo});
  };

  /*--- Vorticity and strain rate of the flow: all the points (the CPU computes them from the gradient of every point). ---*/
  {
    const auto vort = Download(device.Vorticity(), 3 * nPoint_);
    std::vector<double> hostVort(3 * nPoint_);
    for (size_t iPoint = 0; iPoint < nPoint_; ++iPoint) {
      const auto* v = flowNodes->GetVorticity(iPoint);
      for (size_t k = 0; k < 3; ++k) hostVort[3 * iPoint + k] = v[k];
    }
    add("vorticity", CompareRows(vort.data(), 3, hostVort.data(), 3, 3, 0, nPointDomain_),
        CompareRows(vort.data(), 3, hostVort.data(), 3, 3, nPointDomain_, nPoint_));

    const auto strain = Download(device.StrainMag(), nPoint_);
    std::vector<double> hostStrain(nPoint_);
    for (size_t iPoint = 0; iPoint < nPoint_; ++iPoint) hostStrain[iPoint] = flowNodes->GetStrainMag(iPoint);
    add("strain", CompareRows(strain.data(), 1, hostStrain.data(), 1, 1, 0, nPointDomain_),
        CompareRows(strain.data(), 1, hostStrain.data(), 1, 1, nPointDomain_, nPoint_));
  }

  /*--- Gradient (and the one for reconstruction if separate) and limiter of nu tilde. ---*/
  {
    const auto& hostGrad = nodes->GetGradient();
    const auto grad = Download(device.Gradient(), nPoint_ * nDim_);
    add("gradient", CompareRows(grad.data(), nDim_, hostGrad.data(), hostGrad.outerStride(), nDim_, 0, nPointDomain_),
        CompareRows(grad.data(), nDim_, hostGrad.data(), hostGrad.outerStride(), nDim_, nPointDomain_, nPoint_));
    if (config->GetReconstructionGradientRequired()) {
      const auto& hostRecon = nodes->GetGradient_Reconstruction();
      const auto recon = Download(device.GradRecon(), nPoint_ * nDim_);
      add("gradRecon", CompareRows(recon.data(), nDim_, hostRecon.data(), hostRecon.outerStride(), nDim_, 0, nPointDomain_),
          CompareRows(recon.data(), nDim_, hostRecon.data(), hostRecon.outerStride(), nDim_, nPointDomain_, nPoint_));
    }
    if (limiter && muscl) {
      const auto& hostLim = nodes->GetLimiter();
      const auto lim = Download(device.Limiter(), nPoint_);
      add("limiter", CompareRows(lim.data(), 1, hostLim.data(), hostLim.cols(), 1, 0, nPointDomain_),
          CompareRows(lim.data(), 1, hostLim.data(), hostLim.cols(), 1, nPointDomain_, nPoint_));
    }
  }

  /*--- Residual and the blocks of the matrix. ---*/
  {
    const auto res = Download(LinSysRes.GetDevicePointer(), nPoint_);
    const double* hostRes = LinSysRes.GetHostPointer();
    add("residual", CompareRows(res.data(), 1, hostRes, 1, 1, 0, nPointDomain_),
        CompareRows(res.data(), 1, hostRes, 1, 1, nPointDomain_, nPoint_));

    if (implicit) {
      const auto dev = Jacobian.DeviceBlockArrays();
      const auto host = Jacobian.HostBlockArrays();
      const auto d = DownloadBlocks(dev.d, nPoint_);
      const auto hostD = HostBlocks(host.d, nPoint_);
      add("D", CompareRows(d.data(), 1, hostD.data(), 1, 1, 0, nPointDomain_),
          CompareRows(d.data(), 1, hostD.data(), 1, 1, nPointDomain_, nPoint_));
      const auto l = DownloadBlocks(dev.l, dev.nnzL), u = DownloadBlocks(dev.u, dev.nnzU);
      const auto hostL = HostBlocks(host.l, dev.nnzL), hostU = HostBlocks(host.u, dev.nnzU);
      add("L", CompareRows(l.data(), 1, hostL.data(), 1, 1, 0, dev.nnzL), FieldDiff());
      add("U", CompareRows(u.data(), 1, hostU.data(), 1, 1, 0, dev.nnzU), FieldDiff());
    }
  }

  /*--- Time step of the domain points (the host one was computed before the residual). ---*/
  {
    const auto dt = Download(device.DeltaTime(), nPoint_);
    std::vector<double> hostDt(nPointDomain_);
    for (size_t iPoint = 0; iPoint < nPointDomain_; ++iPoint) hostDt[iPoint] = nodes->GetDelta_Time(iPoint);
    add("timeStep", CompareRows(dt.data(), 1, hostDt.data(), 1, 1, 0, nPointDomain_), FieldDiff());

    /*--- Vol/dt on the diagonal, from the device diagonal that was just compared: the device kernel against the
     *    formula of the host (the system of the run is not changed, the transfers of the solver overwrite the device
     *    arrays with the host ones). ---*/
    if (implicit) {
      const auto dev = Jacobian.DeviceBlockArrays();
      const auto host = Jacobian.HostBlockArrays();
      auto hostDiag = HostBlocks(host.d, nPoint_);
      for (size_t iPoint = 0; iPoint < nPointDomain_; ++iPoint) {
        const double dtHost = nodes->GetDelta_Time(iPoint);
        if (dtHost != 0.0) {
          const su2mixedfloat volOverDt = static_cast<su2mixedfloat>(
              (geometry->nodes->GetVolume(iPoint) + geometry->nodes->GetPeriodicVolume(iPoint)) / dtHost);
          hostDiag[iPoint] = static_cast<su2mixedfloat>(hostDiag[iPoint]) + volOverDt;
        } else {
          hostDiag[iPoint] = 1.0;
        }
      }
      device.AddVolumeOverTimeStep(dev.d, LinSysRes.GetDevicePointer());
      const auto d = DownloadBlocks(dev.d, nPoint_);
      add("D+Vol/dt", CompareRows(d.data(), 1, hostDiag.data(), 1, 1, 0, nPointDomain_), FieldDiff());
    }
  }

  /*--- Report: the largest difference of each quantity relative to the largest value of the field, domain rows and
   *    (apart) the halo rows, and how many entries are identical bit by bit. ---*/
  std::cout << std::scientific << std::setprecision(2) << "SU2_GPU_CHECK_TURB rank " << rank << " call " << turbChecks
            << " (" << geometry->GetnEdge() << " edges, " << device.NumColors()
            << " colors), max relative differences to the field maximum, domain rows [halo rows]:";
  for (const auto& e : entries) {
    std::cout << " " << e.name << " " << e.domain.Rel();
    if (e.halo.nTotal > 0) std::cout << " [" << e.halo.Rel() << "]";
    std::cout << " (bitwise " << e.domain.nBitwise << "/" << e.domain.nTotal << ")";
    if (e.domain.nNonFinite + e.halo.nNonFinite) std::cout << " NON-FINITE";
    std::cout << ";";
  }
  std::cout << std::endl;

  /*--- Kernel times: a few more evaluations after the one above (which did the initialization and the checks). ---*/
  if (sa_gpu::TurbTimingRequested()) {
    for (int rep = 0; rep < 3; ++rep) ResidualOnDevice(geometry, solver_container, config, true);
    const auto& t = device.Times();
    std::vector<float> sorted(t.perColor);
    std::sort(sorted.begin(), sorted.end());
    std::cout << std::fixed << std::setprecision(3) << "SU2_GPU_TURB_TIMING rank " << rank << " (ms): gradient "
              << deviceStageMs[0] << ", limiter " << deviceStageMs[1] << ", vorticity+strain " << t.vorticityStrain
              << ", edge sweep " << t.edge << " (" << sorted.size() << " colors, per color median "
              << (sorted.empty() ? 0.f : sorted[sorted.size() / 2]) << ", max " << (sorted.empty() ? 0.f : sorted.back())
              << "), source " << t.source << ", eddy viscosity " << t.eddyViscosity << ", time step " << t.timeStep
              << ", Vol/dt " << t.diagonal << ", edges " << geometry->GetnEdge()
              << ", points " << nPoint_ << "." << std::endl;
  }
}

void CTurbSASolver::CheckEddyViscosityDevice(CGeometry* geometry, CSolver** solver_container, CConfig* config) {
  std::string why;
  if (!DeviceSupported(geometry, config, why)) return;

  const size_t nPoint_ = geometry->GetnPoint(), nPointDomain_ = geometry->GetnPointDomain();
  InitDeviceSA(geometry, config);
  auto& device = *deviceSA;

  /*--- The solution after the update, the primitives of the flow (density and laminar viscosity). ---*/
  device.UploadSolution(nodes->GetSolution().data());
  sa_gpu::FlowInputs flow;
  auto* flowNodes = su2staticcast_p<CFlowVariable*>(solver_container[FLOW_SOL]->GetNodes());
  const auto prim = ef::makeMatrixView(flowNodes->GetPrimitive());
  flow.primitives = {device.Stage(sa_gpu::Slot::PRIMITIVES, prim.ptr, nPoint_ * prim.ld), prim.ld};
  device.ComputeEddyViscosity(flow);

  const auto muT = Download(device.EddyViscosity(), nPoint_);
  const double* hostMuT = nodes->GetmuTData();
  const auto domain = CompareRows(muT.data(), 1, hostMuT, 1, 1, 0, nPointDomain_);
  const auto halo = CompareRows(muT.data(), 1, hostMuT, 1, 1, nPointDomain_, nPoint_);
  std::cout << std::scientific << std::setprecision(2) << "SU2_GPU_CHECK_TURB rank " << rank
            << " eddy viscosity: max relative difference to the field maximum " << domain.Rel() << " [halo " << halo.Rel()
            << "] (bitwise " << domain.nBitwise << "/" << domain.nTotal << ")"
            << (domain.nNonFinite + halo.nNonFinite ? " NON-FINITE" : "") << "." << std::endl;
}

/*============================================================================================================
 * CUDA_OFFLOAD= (..., TURBULENCE): the iteration of the model on the device.
 *============================================================================================================*/

void CTurbSASolver::DecideDeviceRun(CGeometry* geometry, CConfig* config) {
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

ef_device::AssemblyTargets CTurbSASolver::DeviceTargets() {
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

void CTurbSASolver::StartDeviceRun(CGeometry* geometry, CSolver** solver_container, CConfig* config) {
  if (deviceSA && deviceFlowSolver != nullptr) return;

  const auto targets = DeviceTargets();
  if (targets.residual == nullptr || targets.diagonal == nullptr || targets.lower == nullptr ||
      targets.upper == nullptr) {
    SU2_MPI::Error("CUDA_OFFLOAD= (TURBULENCE): the linear system of the SA model has no device arrays "
                   "(ENABLE_CUDA= YES is needed).", CURRENT_FUNCTION);
  }
  if (solver_container[FLOW_SOL]->GetFlowStateDevice() == nullptr) {
    SU2_MPI::Error("CUDA_OFFLOAD= (TURBULENCE): the flow solver does not keep its state on the device "
                   "(CUDA_OFFLOAD= FLUXES).", CURRENT_FUNCTION);
  }

  InitDeviceSA(geometry, config);
  deviceFlowSolver = solver_container[FLOW_SOL];
  deviceGhostSlot.assign(nMarker, -1);
  deviceWallSlot.assign(nMarker, -1);
  deviceGhostVertex.assign(nMarker, {});

  /*--- The solution of the host (initial or restart) is the first one on the device. ---*/
  deviceSA->UploadSolution(nodes->GetSolution().data());
  /*--- The DES length scale of the first iteration reads the eddy viscosity of that solution. ---*/
  if (config->GetKind_HybridRANSLES() != NO_HYBRIDRANSLES) deviceSA->UploadEddyViscosity(nodes->GetmuTData());

  if (rank == MASTER_NODE) {
    std::cout << "CUDA_OFFLOAD: the SA model of the finest grid runs on the GPU (gradients, limiter, edge fluxes, source, "
              << "boundary conditions, linear system, update, eddy viscosity); the host gets the solution and the eddy "
              << "viscosity only for the multigrid restriction and the output." << std::endl;
  }
}

void CTurbSASolver::DevicePreprocessing(CGeometry* geometry, CSolver** solver_container, CConfig* config) {
  StartDeviceRun(geometry, solver_container, config);
  auto& device = *deviceSA;

  /*--- A solution written on the host since the last iteration (Python interface). ---*/
  if (hostSolutionModified) {
    device.UploadSolution(nodes->GetSolution().data());
    hostSolutionModified = false;
  }
  const auto& geomDevice = geometry->GetDevice(config);
  const size_t nDim_ = geometry->GetnDim();

  auto* flowSolver = solver_container[FLOW_SOL];
  auto* flowNodes = su2staticcast_p<CFlowVariable*>(flowSolver->GetNodes());

  /*--- The constants of the iteration, as the CPU builds them for the edge loop. ---*/
  using Indices = CEulerVariable::CIndices<unsigned short>;
  deviceEdge.opt = ScalarFluxOptions::Interior(*config, config->GetBounded_Turb(), config->GetUse_Accurate_Turb_Jacobians());
  deviceEdge.params = sgpu::CScalarFlux_SA<su2double, Indices, 2, 1>::ParamsFromConfig(*config);

  /*--- Gradients and limiter of nu tilde, as CScalarSolver::CommonPreprocessing. ---*/
  const bool limiter = (config->GetKind_SlopeLimit() != LIMITER::NONE) && (config->GetInnerIter() <= config->GetLimiterIter());
  const bool muscl = config->GetMUSCL();

  if (config->GetReconstructionGradientRequired()) {
    const auto method = config->GetKind_Gradient_Method_Recon();
    ls_gpu::ComputeFieldGradient(geomDevice, method != GREEN_GAUSS, method == WEIGHTED_LEAST_SQUARES, device.Solution(),
                                 1, device.GradRecon(), 1, -1);
  }
  ls_gpu::ComputeFieldGradient(geomDevice, config->GetKind_Gradient_Method() == WEIGHTED_LEAST_SQUARES, true,
                               device.Solution(), 1, device.Gradient(), 1, -1);
  hostGradientStale = true;
  if (limiter && muscl) {
    lim_gpu::ComputeFieldLimiter(*geometry, geomDevice, *config, config->GetKind_SlopeLimit(), config->GetMUSCL_Kappa(),
                                 device.Solution(), 1, device.GradRecon(), nDim_, device.Limiter(), 1, 1);
    hostLimiterStale = true;
  }

  /*--- The flow data, all on the device, and the CFLs. ---*/
  deviceFlow = MakeDeviceFlowInputs(flowSolver, config, deviceEdge.params, true);
  device.SetLocalCFL(nodes->GetLocalCFLData(), flowNodes->GetLocalCFLData());

  /*--- Vorticity and strain rate of the flow (the host does not compute them with the model on the device). ---*/
  device.ComputeVorticityStrain(deviceFlow);

  if (config->GetKind_HybridRANSLES() != NO_HYBRIDRANSLES) device.ComputeDESLengthScale(deviceFlow);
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

void CTurbSASolver::DeviceGhostBoundary(CGeometry* geometry, CSolver** solver_container, CConfig* config,
                                        unsigned short val_marker, sa_gpu::GhostKind kind) {
  auto* flowSolver = solver_container[FLOW_SOL];
  auto& device = *deviceSA;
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
    deviceGhostSlot[val_marker] = static_cast<long>(
        device.AddGhostMarker(kind, points.size(), points.data(), normals.data(), nPrim, Solution_Inf[0]));
  }
  const auto& vertices = deviceGhostVertex[val_marker];

  /*--- The ghost state of the iteration: the characteristic primitives that the flow boundary condition set on the
   *    host, and, for an inlet, nu tilde from them. ---*/
  ghostPrimStage.resize(vertices.size() * nPrim);
  for (size_t k = 0; k < vertices.size(); ++k) {
    const su2double* V = flowSolver->GetCharacPrimVar(val_marker, vertices[k]);
    for (size_t j = 0; j < nPrim; ++j) ghostPrimStage[k * nPrim + j] = SU2_TYPE::GetValue(V[j]);
  }

  if (kind == sa_gpu::GhostKind::INLET) {
    CFluidModel* FluidModel = flowSolver->GetFluidModel();
    const su2double* Turb_Properties = config->GetInlet_TurbVal(config->GetMarker_All_TagBound(val_marker));
    const su2double Nu_Factor = Turb_Properties[0];
    ghostSolStage.resize(vertices.size());
    for (size_t k = 0; k < vertices.size(); ++k) {
      const auto iVertex = vertices[k];
      su2double nuTilde = Inlet_TurbVars[val_marker][iVertex][0];
      const auto* V_inlet = flowSolver->GetCharacPrimVar(val_marker, iVertex);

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
      ghostSolStage[k] = SU2_TYPE::GetValue(nuTilde);
    }
  }

  const auto slot = static_cast<size_t>(deviceGhostSlot[val_marker]);
  device.SetGhostState(slot, ghostPrimStage.data(), kind == sa_gpu::GhostKind::INLET ? ghostSolStage.data() : nullptr);

  /*--- The diffusive term at this boundary causes serious convergence problems: the convective flux alone. ---*/
  sa_gpu::EdgeInputs boundary = deviceEdge;
  boundary.opt = ScalarFluxOptions::BoundaryConvective(*config, config->GetBounded_Turb());
  device.ApplyGhostFlux(slot, deviceFlow, boundary, DeviceTargets());
}

void CTurbSASolver::DeviceWallBoundary(CGeometry* geometry, CConfig* config, unsigned short val_marker) {
  auto& device = *deviceSA;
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

void CTurbSASolver::DeviceImplicitIteration(CGeometry* geometry, CSolver** solver_container, CConfig* config) {
  /*--- Vol/dt in the diagonal, right hand side, zero initial guess, residual norms. ---*/
  su2double rms = 0.0, maximum = 0.0;
  unsigned long maxPoint = 0;
  BEGIN_SU2_OMP_SAFE_GLOBAL_ACCESS {
    const auto targets = DeviceTargets();
    const auto norm = deviceSA->PrepareImplicitSystem(targets.diagonal, targets.residual, LinSysSol.GetDevicePointer());
    rms = norm.sumSquares;
    maximum = norm.maximum;
    maxPoint = norm.point;
    /*--- The matrix is complete on the device (the host one is not used), and so is the right hand side. ---*/
    Jacobian.SetDeviceAssembled(true);
    System.SetDeviceResident(true);
  }
  END_SU2_OMP_SAFE_GLOBAL_ACCESS

  /*--- The residual norms, as ResidualReductions_FromAllThreads does with the ones of the threads. ---*/
  SetResToZero();
  BEGIN_SU2_OMP_SAFE_GLOBAL_ACCESS {
    Residual_RMS[0] += rms;
    AddRes_Max(0, maximum, geometry->nodes->GetGlobalIndex(maxPoint), geometry->nodes->GetCoord(maxPoint));
  }
  END_SU2_OMP_SAFE_GLOBAL_ACCESS
  SetResidual_RMS(geometry, config);

  auto iter = System.Solve(Jacobian, LinSysRes, LinSysSol, geometry, config);

  /*--- The update: under-relaxation (not for the negative SA), clipping of nu tilde, halo exchange. ---*/
  BEGIN_SU2_OMP_SAFE_GLOBAL_ACCESS {
    System.SetDeviceResident(false);
    SetIterLinSolver(iter);
    SetResLinSolver(System.GetResidual());
    Jacobian.SetDeviceAssembled(false);

    const bool negative = (config->GetSAParsedOptions().version == SA_OPTIONS::NEG);
    const double lower = negative ? std::numeric_limits<double>::lowest() : SU2_TYPE::GetValue(lowerlimit[0]);
    deviceSA->UpdateSolution(LinSysSol.GetDevicePointer(), !negative, SU2_TYPE::GetValue(config->GetMaxUpdateFractionSA()),
                             lower);
    hostSolutionStale = true;
    hostResidualStale = true;
  }
  END_SU2_OMP_SAFE_GLOBAL_ACCESS
}

void CTurbSASolver::SetResidual_DualTime(CGeometry* geometry, CSolver** solver_container, CConfig* config,
                                        unsigned short iRKStep, unsigned short iMesh,
                                        unsigned short RunTime_EqSystem) {
  if (!deviceRun || !deviceSA) {
    CTurbSolver::SetResidual_DualTime(geometry, solver_container, config, iRKStep, iMesh, RunTime_EqSystem);
    return;
  }
  BEGIN_SU2_OMP_SAFE_GLOBAL_ACCESS {
    const bool secondOrder = (config->GetTime_Marching() == TIME_MARCHING::DT_STEPPING_2ND);
    if (!deviceSA->TimeLevelsCurrent()) {
      deviceSA->UploadTimeLevels(nodes->GetSolution_time_n().data(),
                                  secondOrder ? nodes->GetSolution_time_n1().data() : nullptr);
    }

    turb_gpu::DualTimeInputs inputs;
    inputs.boundedScalar = BoundedScalar;
    inputs.timeStep = SU2_TYPE::GetValue(config->GetDelta_UnstTimeND());
    /*--- nu tilde is not conservative: no density. ---*/
    deviceSA->AddDualTimeSource(inputs, DeviceTargets());
  }
  END_SU2_OMP_SAFE_GLOBAL_ACCESS
}

void CTurbSASolver::TimeLevelsModifiedOnHost() {
  if (!deviceRun || !deviceSA) return;
  SU2_OMP_SAFE_GLOBAL_ACCESS(deviceSA->TimeLevelsModifiedOnHost();)
}

void CTurbSASolver::PreviousSolutionsModifiedOnHost() {
  if (!deviceRun || !deviceSA) return;
  SU2_OMP_SAFE_GLOBAL_ACCESS(deviceSA->PreviousSolutionsModifiedOnHost();)
}

void CTurbSASolver::SolutionModifiedOnHost() {
  if (!deviceRun || !deviceSA) return;
  SU2_OMP_SAFE_GLOBAL_ACCESS(hostSolutionModified = true;)
}

void CTurbSASolver::SyncHostGradient() {
  if (!deviceRun || !deviceSA) return;
  BEGIN_SU2_OMP_SAFE_GLOBAL_ACCESS {
    if (hostGradientStale) {
      auto& gradient = nodes->GetGradient();
      sa_gpu::DownloadArray(gradient.data(), deviceSA->Gradient(), nPoint * nVar * nDim * sizeof(double));
      hostGradientStale = false;
    }
  }
  END_SU2_OMP_SAFE_GLOBAL_ACCESS
}

void CTurbSASolver::LocalCFLModifiedOnHost() {
  if (!deviceRun || !deviceSA) return;
  BEGIN_SU2_OMP_SAFE_GLOBAL_ACCESS {
    /*--- The host numbers are the current ones, not those of an adaption on the device. ---*/
    deviceSA->LocalCFLModifiedOnHost();
    hostLocalCFLStale = false;
  }
  END_SU2_OMP_SAFE_GLOBAL_ACCESS
}

void CTurbSASolver::Set_OldSolution() {
  if (deviceRun && deviceSA) {
    SU2_OMP_SAFE_GLOBAL_ACCESS(deviceSA->SetOldSolution();)
    return;
  }
  CSolver::Set_OldSolution();
}

void CTurbSASolver::SetTime_Step(CGeometry* geometry, CSolver** solver_container, CConfig* config,
                                 unsigned short iMesh, unsigned long Iteration) {
  if (deviceRun && deviceSA) {
    BEGIN_SU2_OMP_SAFE_GLOBAL_ACCESS {
      deviceSA->ComputeTimeStep(deviceFlow);
      hostDeltaTimeStale = true;
    }
    END_SU2_OMP_SAFE_GLOBAL_ACCESS
    return;
  }
  CTurbSolver::SetTime_Step(geometry, solver_container, config, iMesh, Iteration);
}

void CTurbSASolver::ImplicitEuler_Iteration(CGeometry* geometry, CSolver** solver_container, CConfig* config) {
  if (deviceRun && deviceSA) {
    DeviceImplicitIteration(geometry, solver_container, config);
    return;
  }
  CTurbSolver::ImplicitEuler_Iteration(geometry, solver_container, config);
}

void CTurbSASolver::SyncHostSolution() {
  if (!deviceRun || !deviceSA) return;
  BEGIN_SU2_OMP_SAFE_GLOBAL_ACCESS {
    if (hostSolutionStale) {
      deviceSA->DownloadSolution(nodes->GetSolution().data());
      if (deviceMuTValid) deviceSA->DownloadEddyViscosity(nodes->GetmuTData());
      hostSolutionStale = false;
    }
  }
  END_SU2_OMP_SAFE_GLOBAL_ACCESS
}

bool CTurbSASolver::GetDeviceCFLArraysForWrite(DeviceCFLArrays& arrays) {
  if (!deviceRun || !deviceSA) return false;
  arrays.localCFL = deviceSA->LocalCFLData();
  arrays.flowLocalCFL = deviceSA->FlowLocalCFLData();
  arrays.underRelaxation = deviceSA->UnderRelaxation();
  hostLocalCFLStale = true;
  return true;
}

void CTurbSASolver::SyncHostFlowState(const CConfig* config) {
  if (!deviceRun || !deviceSA) return;
  SyncHostSolution();

  BEGIN_SU2_OMP_SAFE_GLOBAL_ACCESS {
    if (hostLocalCFLStale) {
      deviceSA->DownloadLocalCFL(nodes->GetLocalCFLData());
      hostLocalCFLStale = false;
    }
    if (hostDeltaTimeStale) {
      deviceSA->DownloadDeltaTime(nodes->GetDelta_TimeData());
      hostDeltaTimeStale = false;
    }
  }
  END_SU2_OMP_SAFE_GLOBAL_ACCESS

  /*--- The limiter of the volume output. ---*/
  BEGIN_SU2_OMP_SAFE_GLOBAL_ACCESS {
    if (hostLimiterStale) {
      sa_gpu::DownloadArray(nodes->GetLimiter().data(), deviceSA->Limiter(), nPoint * sizeof(double));
      hostLimiterStale = false;
    }
  }
  END_SU2_OMP_SAFE_GLOBAL_ACCESS

  /*--- The residual of the output is the right hand side of the last system, which stays on the device. ---*/
  BEGIN_SU2_OMP_SAFE_GLOBAL_ACCESS {
    if (hostResidualStale) {
      sa_gpu::DownloadArray(&LinSysRes[0], LinSysRes.GetDevicePointer(), nPoint * sizeof(double));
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
      deviceSA->DownloadVorticityStrain(vorticity.data(), strain.data());
      for (size_t iPoint = 0; iPoint < nPoint_; ++iPoint) {
        auto* v = flowNodes->GetVorticity(iPoint);
        for (size_t k = 0; k < 3; ++k) v[k] = vorticity[3 * iPoint + k];
        flowNodes->GetStrainMag()(iPoint) = strain[iPoint];
      }
    }
  }
  END_SU2_OMP_SAFE_GLOBAL_ACCESS

  /*--- Hybrid RANS/LES: the length scale and the LES mode of the flow nodes, those of the last evaluation of the
   *    primitives (the ones before the last preprocessing of the model), see ProvideDESToFlowNodes. ---*/
  BEGIN_SU2_OMP_SAFE_GLOBAL_ACCESS {
    if (deviceFlowSolver != nullptr && config->GetKind_HybridRANSLES() != NO_HYBRIDRANSLES) {
      auto* flowNodes = deviceFlowSolver->GetNodes();
      std::vector<double> lengthScale(nPoint), lesMode(nPoint);
      deviceSA->DownloadPreviousDES(lengthScale.data(), lesMode.data());
      for (unsigned long iPoint = 0; iPoint < nPoint; ++iPoint) {
        flowNodes->SetDES_LengthScale(iPoint, lengthScale[iPoint]);
        flowNodes->SetLES_Mode(iPoint, lesMode[iPoint]);
      }
    }
  }
  END_SU2_OMP_SAFE_GLOBAL_ACCESS
}

void CTurbSASolver::ReportDeviceTransfers(const CConfig* config, unsigned long iter) {
  if (!deviceRun || !deviceSA || !config->GetCUDA_Offload_Verbose() || !config->GetCUDA()) return;

  /*--- Everything of the model that crosses the bus, by what is moved (totals since the start). ---*/
  struct Kind {
    const char* name;
    size_t up, down;
  };
  const auto& t = deviceSA->Transfers();
  const auto matrix = Jacobian.GetTransferStats();
  const auto system = System.GetTransferStats();
  const std::vector<Kind> kinds = {
      {"SA solution (first upload, MG, output)", t.solutionUp, t.solutionDown},
      {"SA eddy viscosity (MG, output)", 0, t.eddyViscosityDown},
      {"vorticity, strain (output)", 0, t.vorticityDown},
      {"SA boundary ghost states", t.boundaryUp, 0},
      {"SA local CFL", t.cflUp, t.cflDown},
      {"SA local time step (output)", 0, t.deltaTimeDown},
      {"SA flow data staged from the host", t.stagedUp, 0},
      {"SA residual norms", 0, t.scalarsDown},
      {"SA matrix D", matrix.upDiagonal, 0},
      {"SA matrix L/U", matrix.upOffDiagonal, 0},
      {"SA right hand side", system.upRhs, 0},
      {"SA linear solution", system.upSolution, system.downSolution},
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
      std::cout << "CUDA_OFFLOAD iteration " << iter << " (SA model): " << (upward ? "host to device" : "device to host")
                << " by kind, total " << total << " MB (MB" << line.str() << ")." << std::endl;
    }
  }
  for (size_t k = 0; k < kinds.size(); ++k) {
    reportedKindUp[k] = kinds[k].up;
    reportedKindDown[k] = kinds[k].down;
  }
}

#endif  // SU2_ENABLE_GEOMETRY_DEVICE
