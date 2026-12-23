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

namespace {
using turb_gpu::check::CompareRows;
using turb_gpu::check::Download;
using turb_gpu::check::DownloadBlocks;
using turb_gpu::check::HostBlocks;
using turb_gpu::check::FieldDiff;

/*
 * The 2 x 2 blocks of the matrix: the entries (0,0), (0,1) and (1,1) are compared as the other fields (relative to
 * their maximum), the entry (1,0) apart, by the absolute difference relative to the largest entry of the block
 * diagonals. That entry is the cross diffusion coefficient lambda_ij (1 - omega_i / w_ij), which is zero where omega is
 * uniform and is round-off around zero elsewhere (the rounding of omega_i / w_ij times a coefficient of up to 1e7, see
 * the diagnosis of step 6.2): the difference of two implementations is noise of the size of the largest terms, not a
 * relative difference of the entry.
 */
struct BlockCompare {
  FieldDiff rest, offset;
};

double BlockDiagonalMax(const double* d, size_t n) {
  double mx = 0.0;
  for (size_t i = 0; i < n; ++i) mx = std::max(mx, std::max(std::abs(d[4 * i]), std::abs(d[4 * i + 3])));
  return mx;
}

BlockCompare CompareBlocks(const double* dev, const double* host, size_t begin, size_t end, double diagonalMax) {
  BlockCompare r;
  std::vector<double> devRest, hostRest;
  devRest.reserve(3 * (end - begin));
  hostRest.reserve(3 * (end - begin));
  for (size_t i = begin; i < end; ++i) {
    for (const size_t k : {size_t(0), size_t(1), size_t(3)}) {
      devRest.push_back(dev[4 * i + k]);
      hostRest.push_back(host[4 * i + k]);
    }
    const double x = dev[4 * i + 2], y = host[4 * i + 2];
    if (!std::isfinite(x) || !std::isfinite(y)) {
      ++r.offset.nNonFinite;
      continue;
    }
    r.offset.maxAbs = std::max(r.offset.maxAbs, std::abs(x - y));
    r.offset.nBitwise += (std::memcmp(&x, &y, sizeof(double)) == 0) || (x == 0.0 && y == 0.0);
    ++r.offset.nTotal;
  }
  r.offset.fieldMax = diagonalMax;
  r.rest = CompareRows(devRest.data(), 3, hostRest.data(), 3, 3, 0, end - begin);
  return r;
}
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
  edge.params = sgpu::CScalarFlux_SST<su2double, Indices, 2, 2>::ParamsFromConfig(*config);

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
      const auto d = DownloadBlocks(dev.d, nPoint_ * 4);
      const auto hostD = HostBlocks(host.d, nPoint_ * 4);
      const double diagonalMax =
          std::max(BlockDiagonalMax(d.data(), nPointDomain_), BlockDiagonalMax(hostD.data(), nPointDomain_));
      const auto bd = CompareBlocks(d.data(), hostD.data(), 0, nPointDomain_, diagonalMax);
      const auto bdHalo = CompareBlocks(d.data(), hostD.data(), nPointDomain_, nPoint_, diagonalMax);
      add("edgeD", bd.rest, bdHalo.rest);
      add("edgeD(1,0)/diag", bd.offset, bdHalo.offset);
      const auto l = DownloadBlocks(dev.l, dev.nnzL * 4), u = DownloadBlocks(dev.u, dev.nnzU * 4);
      const auto hostL = HostBlocks(host.l, dev.nnzL * 4), hostU = HostBlocks(host.u, dev.nnzU * 4);
      const auto bl = CompareBlocks(l.data(), hostL.data(), 0, dev.nnzL, diagonalMax);
      const auto bu = CompareBlocks(u.data(), hostU.data(), 0, dev.nnzU, diagonalMax);
      add("edgeL", bl.rest, FieldDiff());
      add("edgeL(1,0)/diag", bl.offset, FieldDiff());
      add("edgeU", bu.rest, FieldDiff());
      add("edgeU(1,0)/diag", bu.offset, FieldDiff());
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
      const auto d = DownloadBlocks(dev.d, nPoint_ * 4);
      const auto hostD = HostBlocks(host.d, nPoint_ * 4);
      const double diagonalMax =
          std::max(BlockDiagonalMax(d.data(), nPointDomain_), BlockDiagonalMax(hostD.data(), nPointDomain_));
      const auto bd = CompareBlocks(d.data(), hostD.data(), 0, nPointDomain_, diagonalMax);
      const auto bdHalo = CompareBlocks(d.data(), hostD.data(), nPointDomain_, nPoint_, diagonalMax);
      add("D", bd.rest, bdHalo.rest);
      add("D(1,0)/diag", bd.offset, bdHalo.offset);
    }
  }

  /*--- The source term alone (residual and 2 x 2 diagonal) of the device against the shared function of the host on the
   *    state of the host: the sum above is dominated by the edges. ---*/
  {
    std::vector<double> devRes, devJac;
    using Indices = CEulerVariable::CIndices<unsigned short>;
    const auto params = sgpu::CScalarFlux_SST<su2double, Indices, 2, 2>::ParamsFromConfig(*config);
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
      auto hostDiag = HostBlocks(host.d, 4 * nPoint_);
      for (size_t iPoint = 0; iPoint < nPointDomain_; ++iPoint) {
        const double dtHost = nodes->GetDelta_Time(iPoint);
        double* block = &hostDiag[4 * iPoint];
        if (dtHost != 0.0) {
          const double vol = geometry->nodes->GetVolume(iPoint) + geometry->nodes->GetPeriodicVolume(iPoint);
          const su2mixedfloat volOverDt = static_cast<su2mixedfloat>(vol / dtHost);
          block[0] = static_cast<su2mixedfloat>(block[0]) + volOverDt;
          block[3] = static_cast<su2mixedfloat>(block[3]) + volOverDt;
        } else {
          block[0] = 1.0;
          block[1] = 0.0;
          block[2] = 0.0;
          block[3] = 1.0;
        }
      }
      device.AddVolumeOverTimeStep(dev.d, LinSysRes.GetDevicePointer());
      const auto d = DownloadBlocks(dev.d, nPoint_ * 4);
      const double diagonalMax = std::max(BlockDiagonalMax(d.data(), nPointDomain_), BlockDiagonalMax(hostDiag.data(), nPointDomain_));
      const auto bd = CompareBlocks(d.data(), hostDiag.data(), 0, nPointDomain_, diagonalMax);
      add("D+Vol/dt", bd.rest, FieldDiff());
      add("D+Vol/dt(1,0)/diag", bd.offset, FieldDiff());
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
  const auto params = sgpu::CScalarFlux_SST<su2double, Indices, 2, 2>::ParamsFromConfig(*config);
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
  deviceFlow = turb_gpu::MakeFlowInputs(device, flowSolver, config, deviceEdge.params, true);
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
  const auto flow = turb_gpu::MakeFlowInputs(device, deviceFlowSolver, config, params, true);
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
      {"SST flow data staged from the host", t.stagedUp, 0},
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
