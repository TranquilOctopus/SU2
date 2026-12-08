/*!
 * \file CTurbSSTSolverDevice.cpp
 * \brief The SST turbulence model on the device: the evaluation of its residual and Jacobian (CTurbSSTDevice kernels, the
 *        gradient and limiter kernels of the flow on the solution of k and omega) and the SU2_GPU_CHECK_TURB comparison
 *        with the CPU solver.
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
#include <cmath>
#include <iomanip>
#include <iostream>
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

namespace {
using turb_gpu::check::CompareRows;
using turb_gpu::check::Download;
using turb_gpu::check::FieldDiff;
}  // namespace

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

bool CTurbSSTSolver::ResidualOnDevice(CGeometry* geometry, CSolver** solver_container, CConfig* config,
                                      bool withSource) {
  std::string why;
  if (!DeviceSupported(geometry, config, why)) {
    if (!turbCheckReported && rank == MASTER_NODE) {
      std::cout << "The SST model is not available on the device for this case: " << why << "." << std::endl;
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
      std::cout << "The SST model is not available on the device: the linear system has no device arrays "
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

  InitDeviceSST(geometry, config);
  auto& device = *deviceSST;
  const auto& geomDevice = geometry->GetDevice(config);
  const size_t nDim_ = geometry->GetnDim();

  auto* flowSolver = solver_container[FLOW_SOL];
  auto* flowNodes = su2staticcast_p<CFlowVariable*>(flowSolver->GetNodes());

  /*--- The constants of this evaluation, as the CPU builds them for the edge loop. ---*/
  using Indices = CEulerVariable::CIndices<unsigned short>;
  turb_gpu::EdgeInputs edge;
  edge.opt = ScalarFluxOptions::Interior(*config, config->GetBounded_Turb(), config->GetUse_Accurate_Turb_Jacobians());
  edge.params = CScalarFlux_SST<su2double, Indices, 2, 2>::ParamsFromConfig(*config);

  /*--- Preprocessing: gradients and limiter of k and omega, as CScalarSolver::CommonPreprocessing. ---*/
  const bool limiter = (config->GetKind_SlopeLimit() != LIMITER::NONE) && (config->GetInnerIter() <= config->GetLimiterIter());
  const bool muscl = config->GetMUSCL();

  device.UploadSolution(nodes->GetSolution().data());

  if (config->GetReconstructionGradientRequired()) {
    const auto method = config->GetKind_Gradient_Method_Recon();
    ls_gpu::ComputeFieldGradient(geomDevice, method != GREEN_GAUSS, method == WEIGHTED_LEAST_SQUARES, device.Solution(),
                                 2, device.GradRecon(), 2, -1);
  }
  ls_gpu::ComputeFieldGradient(geomDevice, config->GetKind_Gradient_Method() == WEIGHTED_LEAST_SQUARES, true,
                               device.Solution(), 2, device.Gradient(), 2, -1);

  if (limiter && muscl) {
    lim_gpu::ComputeFieldLimiter(*geometry, geomDevice, *config, config->GetKind_SlopeLimit(), config->GetMUSCL_Kappa(),
                                 device.Solution(), 2, device.GradRecon(), 2 * nDim_, device.Limiter(), 2, 2);
  }

  /*--- The flow data (primitives, gradients, limiters) and the CFLs; the first blending function of the host (the one
   *    that the host edge loop and source read: computed at the end of the previous iteration). ---*/
  const auto flow = turb_gpu::MakeFlowInputs(device, flowSolver, config, edge.params, false);
  device.SetLocalCFL(nodes->GetLocalCFLData(), flowNodes->GetLocalCFLData());
  device.UploadF1(nodes->GetF1blending().data());

  /*--- Vorticity and strain rate of the flow, then the edges and the source, in the order of the CPU. ---*/
  device.ComputeVorticityStrain(flow);
  if (!device.ComputeEdgeResidual(flow, edge, targets, ef_device::ClearMode::DIAGONAL)) return false;
  if (withSource) device.ComputeSourceResidual(flow, implicit, targets);
  device.ComputeTimeStep(flow);
  return true;
}

namespace {
struct Entry {
  std::string name;
  FieldDiff domain, halo;
};

void Report(const std::vector<Entry>& entries, int rank, const std::string& stage, unsigned long call,
            size_t nEdge, size_t nColor) {
  /*--- The largest difference of each quantity relative to the largest value of the field, domain rows and (apart) the
   *    halo rows, and how many entries are identical bit by bit. ---*/
  std::cout << std::scientific << std::setprecision(2) << "SU2_GPU_CHECK_TURB rank " << rank << " SST " << stage
            << " call " << call << " (" << nEdge << " edges, " << nColor
            << " colors), max relative differences to the field maximum, domain rows [halo rows]:";
  for (const auto& e : entries) {
    std::cout << " " << e.name << " " << e.domain.Rel();
    if (e.halo.nTotal > 0) std::cout << " [" << e.halo.Rel() << "]";
    std::cout << " (bitwise " << e.domain.nBitwise << "/" << e.domain.nTotal << ", field max " << e.domain.fieldMax << ")";
    if (e.domain.nNonFinite + e.halo.nNonFinite) std::cout << " NON-FINITE";
    std::cout << ";";
  }
  std::cout << std::endl;
}
}  // namespace

void CTurbSSTSolver::CheckEdgeResidualDevice(CGeometry* geometry, CSolver** solver_container, CConfig* config) {
  if (!ResidualOnDevice(geometry, solver_container, config, false)) return;
  ++turbChecks;

  const bool implicit = (config->GetKind_TimeIntScheme() == EULER_IMPLICIT);
  const size_t nPoint_ = geometry->GetnPoint(), nPointDomain_ = geometry->GetnPointDomain(), nDim_ = geometry->GetnDim();
  auto& device = *deviceSST;
  auto* flowNodes = su2staticcast_p<CFlowVariable*>(solver_container[FLOW_SOL]->GetNodes());

  const bool limiter = (config->GetKind_SlopeLimit() != LIMITER::NONE) && (config->GetInnerIter() <= config->GetLimiterIter());
  const bool muscl = config->GetMUSCL();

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

  /*--- Gradient (and the one for reconstruction if separate) and limiter of k and omega. ---*/
  {
    const size_t row = 2 * nDim_;
    const auto& hostGrad = nodes->GetGradient();
    const auto grad = Download(device.Gradient(), nPoint_ * row);
    add("gradient", CompareRows(grad.data(), row, hostGrad.data(), hostGrad.outerStride(), row, 0, nPointDomain_),
        CompareRows(grad.data(), row, hostGrad.data(), hostGrad.outerStride(), row, nPointDomain_, nPoint_));
    if (config->GetReconstructionGradientRequired()) {
      const auto& hostRecon = nodes->GetGradient_Reconstruction();
      const auto recon = Download(device.GradRecon(), nPoint_ * row);
      add("gradRecon", CompareRows(recon.data(), row, hostRecon.data(), hostRecon.outerStride(), row, 0, nPointDomain_),
          CompareRows(recon.data(), row, hostRecon.data(), hostRecon.outerStride(), row, nPointDomain_, nPoint_));
    }
    if (limiter && muscl) {
      const auto& hostLim = nodes->GetLimiter();
      const auto lim = Download(device.Limiter(), nPoint_ * 2);
      add("limiter", CompareRows(lim.data(), 2, hostLim.data(), hostLim.cols(), 2, 0, nPointDomain_),
          CompareRows(lim.data(), 2, hostLim.data(), hostLim.cols(), 2, nPointDomain_, nPoint_));
    }
  }

  /*--- Residual and the blocks of the matrix of the edges (the source is not added yet). ---*/
  {
    const auto res = Download(LinSysRes.GetDevicePointer(), nPoint_ * 2);
    const double* hostRes = LinSysRes.GetHostPointer();
    add("edgeResidual", CompareRows(res.data(), 2, hostRes, 2, 2, 0, nPointDomain_),
        CompareRows(res.data(), 2, hostRes, 2, 2, nPointDomain_, nPoint_));

    if (implicit) {
      const auto dev = Jacobian.DeviceBlockArrays();
      const auto host = Jacobian.HostBlockArrays();
      const auto d = Download(dev.d, nPoint_ * 4);
      add("edgeD", CompareRows(d.data(), 4, host.d, 4, 4, 0, nPointDomain_),
          CompareRows(d.data(), 4, host.d, 4, 4, nPointDomain_, nPoint_));
      const auto l = Download(dev.l, dev.nnzL * 4), u = Download(dev.u, dev.nnzU * 4);
      add("edgeL", CompareRows(l.data(), 4, host.l, 4, 4, 0, dev.nnzL), FieldDiff());
      add("edgeU", CompareRows(u.data(), 4, host.u, 4, 4, 0, dev.nnzU), FieldDiff());
    }
  }

  Report(entries, rank, "edges", turbChecks, geometry->GetnEdge(), device.NumColors());
}

void CTurbSSTSolver::CheckResidualDevice(CGeometry* geometry, CSolver** solver_container, CConfig* config) {
  if (!ResidualOnDevice(geometry, solver_container, config, true)) return;
  ++turbChecks;

  const bool implicit = (config->GetKind_TimeIntScheme() == EULER_IMPLICIT);
  const size_t nPoint_ = geometry->GetnPoint(), nPointDomain_ = geometry->GetnPointDomain();
  auto& device = *deviceSST;
  auto* flowSolver = solver_container[FLOW_SOL];
  auto* flowNodes = su2staticcast_p<CFlowVariable*>(flowSolver->GetNodes());

  std::vector<Entry> entries;
  auto add = [&](const std::string& name, const FieldDiff& domain, const FieldDiff& halo) {
    entries.push_back({name, domain, halo});
  };

  /*--- Residual and diagonal after the edges and the source (the host values are those at the end of the source). ---*/
  {
    const auto res = Download(LinSysRes.GetDevicePointer(), nPoint_ * 2);
    const double* hostRes = LinSysRes.GetHostPointer();
    add("residual", CompareRows(res.data(), 2, hostRes, 2, 2, 0, nPointDomain_),
        CompareRows(res.data(), 2, hostRes, 2, 2, nPointDomain_, nPoint_));

    if (implicit) {
      const auto dev = Jacobian.DeviceBlockArrays();
      const auto host = Jacobian.HostBlockArrays();
      const auto d = Download(dev.d, nPoint_ * 4);
      add("D", CompareRows(d.data(), 4, host.d, 4, 4, 0, nPointDomain_),
          CompareRows(d.data(), 4, host.d, 4, 4, nPointDomain_, nPoint_));
    }
  }

  /*--- The source term alone (residual and 2 x 2 diagonal) of the device against the shared function of the host on the
   *    state of the host: the sum above is dominated by the edges. ---*/
  {
    std::vector<double> devRes, devJac;
    using Indices = CEulerVariable::CIndices<unsigned short>;
    const auto params = CScalarFlux_SST<su2double, Indices, 2, 2>::ParamsFromConfig(*config);
    device.ComputeSourceOnly(turb_gpu::MakeFlowInputs(device, flowSolver, config, params, false), devRes, devJac);

    std::vector<double> hostRes(2 * nPointDomain_), hostJac(4 * nPointDomain_);
    const SSTSourceConstants source{constants[4], constants[5], constants[6], constants[7], constants[8], constants[9],
                                    constants[10], Solution_Inf[0], Solution_Inf[1]};
    for (size_t iPoint = 0; iPoint < nPointDomain_; ++iPoint) {
      su2double residual[2], jacobian[4];
      SSTSourceResidual(source, sstParsedOptions.version == SST_OPTIONS::V1994, sstParsedOptions.sust,
                        flowNodes->GetDensity(iPoint), flowNodes->GetPrimitive(iPoint, prim_idx.EddyViscosity()),
                        nodes->GetSolution(iPoint, 0), nodes->GetSolution(iPoint, 1), nodes->GetF1blending(iPoint),
                        flowNodes->GetStrainMag(iPoint), geometry->nodes->GetWall_Distance(iPoint),
                        geometry->nodes->GetVolume(iPoint), residual, jacobian);
      for (size_t k = 0; k < 2; ++k) hostRes[2 * iPoint + k] = SU2_TYPE::GetValue(residual[k]);
      for (size_t k = 0; k < 4; ++k) hostJac[4 * iPoint + k] = SU2_TYPE::GetValue(jacobian[k]);
    }
    add("sourceResidual", CompareRows(devRes.data(), 2, hostRes.data(), 2, 2, 0, nPointDomain_), FieldDiff());
    add("sourceDiagonal", CompareRows(devJac.data(), 4, hostJac.data(), 4, 4, 0, nPointDomain_), FieldDiff());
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
      auto hostDiag = std::vector<double>(host.d, host.d + 4 * nPoint_);
      for (size_t iPoint = 0; iPoint < nPointDomain_; ++iPoint) {
        const double dtHost = nodes->GetDelta_Time(iPoint);
        double* block = &hostDiag[4 * iPoint];
        if (dtHost != 0.0) {
          const double vol = geometry->nodes->GetVolume(iPoint) + geometry->nodes->GetPeriodicVolume(iPoint);
          block[0] += vol / dtHost;
          block[3] += vol / dtHost;
        } else {
          block[0] = 1.0;
          block[1] = 0.0;
          block[2] = 0.0;
          block[3] = 1.0;
        }
      }
      device.AddVolumeOverTimeStep(dev.d, LinSysRes.GetDevicePointer());
      const auto d = Download(dev.d, nPoint_ * 4);
      add("D+Vol/dt", CompareRows(d.data(), 4, hostDiag.data(), 4, 4, 0, nPointDomain_), FieldDiff());
    }
  }

  Report(entries, rank, "source", turbChecks, geometry->GetnEdge(), device.NumColors());
}

void CTurbSSTSolver::CheckPostprocessingDevice(CGeometry* geometry, CSolver** solver_container, CConfig* config) {
  std::string why;
  if (!DeviceSupported(geometry, config, why)) return;

  const size_t nPoint_ = geometry->GetnPoint(), nPointDomain_ = geometry->GetnPointDomain(), nDim_ = geometry->GetnDim();
  InitDeviceSST(geometry, config);
  auto& device = *deviceSST;
  const auto& geomDevice = geometry->GetDevice(config);

  auto* flowSolver = solver_container[FLOW_SOL];
  auto* flowNodes = su2staticcast_p<CFlowVariable*>(flowSolver->GetNodes());

  /*--- The solution after the update, its gradient, the primitives of the flow (density, laminar viscosity) and the
   *    vorticity and strain rate from the gradient of the flow. ---*/
  device.UploadSolution(nodes->GetSolution().data());
  ls_gpu::ComputeFieldGradient(geomDevice, config->GetKind_Gradient_Method() == WEIGHTED_LEAST_SQUARES, true,
                               device.Solution(), 2, device.Gradient(), 2, -1);

  using Indices = CEulerVariable::CIndices<unsigned short>;
  const auto params = CScalarFlux_SST<su2double, Indices, 2, 2>::ParamsFromConfig(*config);
  const auto flow = turb_gpu::MakeFlowInputs(device, flowSolver, config, params, false);
  device.ComputeVorticityStrain(flow);
  device.ComputeBlending(flow);
  device.ComputeEddyViscosity(flow);

  std::vector<Entry> entries;
  auto add = [&](const std::string& name, const FieldDiff& domain, const FieldDiff& halo) {
    entries.push_back({name, domain, halo});
  };
  auto compare = [&](const std::string& name, const double* dev, const std::vector<double>& host) {
    add(name, CompareRows(dev, 1, host.data(), 1, 1, 0, nPointDomain_),
        CompareRows(dev, 1, host.data(), 1, 1, nPointDomain_, nPoint_));
  };

  {
    const size_t row = 2 * nDim_;
    const auto& hostGrad = nodes->GetGradient();
    const auto grad = Download(device.Gradient(), nPoint_ * row);
    add("gradient", CompareRows(grad.data(), row, hostGrad.data(), hostGrad.outerStride(), row, 0, nPointDomain_),
        CompareRows(grad.data(), row, hostGrad.data(), hostGrad.outerStride(), row, nPointDomain_, nPoint_));
  }

  std::vector<double> host(nPoint_);
  {
    const auto f1 = Download(device.F1(), nPoint_);
    for (size_t iPoint = 0; iPoint < nPoint_; ++iPoint) host[iPoint] = nodes->GetF1blending(iPoint);
    compare("F1", f1.data(), host);

    const auto f2 = Download(device.F2(), nPoint_);
    for (size_t iPoint = 0; iPoint < nPoint_; ++iPoint) host[iPoint] = nodes->GetF2blending(iPoint);
    compare("F2", f2.data(), host);

    const auto cd = Download(device.CrossDiffusion(), nPoint_);
    for (size_t iPoint = 0; iPoint < nPoint_; ++iPoint) host[iPoint] = nodes->GetCrossDiff(iPoint);
    compare("CDkw", cd.data(), host);

    const auto muT = Download(device.EddyViscosity(), nPoint_);
    for (size_t iPoint = 0; iPoint < nPoint_; ++iPoint) host[iPoint] = nodes->GetmuT(iPoint);
    compare("muT", muT.data(), host);
  }

  ++turbChecks;
  Report(entries, rank, "postprocessing", turbChecks, geometry->GetnEdge(), device.NumColors());
}

#endif  // SU2_ENABLE_GEOMETRY_DEVICE
