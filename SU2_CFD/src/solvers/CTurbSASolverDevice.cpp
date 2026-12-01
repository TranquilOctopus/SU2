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

#ifdef SU2_ENABLE_GEOMETRY_DEVICE

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <numeric>

#include "../../include/gradients/computeGradientsLeastSquaresGPU.hpp"
#include "../../include/limiters/computeLimitersGPU.hpp"
#include "../../include/numerics_simd/flow/edge_view_host.hpp"
#include "../../include/variables/CEulerVariable.hpp"
#include "../../include/variables/CFlowVariable.hpp"
#include "../../include/variables/CIncEulerVariable.hpp"

namespace {

using Clock = std::chrono::steady_clock;

double Milliseconds(Clock::time_point t0) {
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

FieldDiff CompareRows(const double* dev, size_t devLd, const double* host, size_t hostLd, size_t rowLen, size_t begin,
                      size_t end) {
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
      d.nBitwise += (std::memcmp(&x, &y, sizeof(double)) == 0);
      ++d.nTotal;
    }
  }
  return d;
}

std::vector<double> Download(const double* device, size_t n) {
  std::vector<double> host(n);
  sa_gpu::DownloadArray(host.data(), device, n * sizeof(double));
  return host;
}

}  // namespace

bool CTurbSASolver::DeviceSupported(const CGeometry* geometry, const CConfig* config, std::string& why) const {
  const auto sa = config->GetSAParsedOptions();
  const auto kindGrad = config->GetKind_Gradient_Method();
  const auto kindRecon = config->GetKind_Gradient_Method_Recon();

  if (nVar != 1) why = "stochastic backscatter (more than one equation)";
  else if (geometry->GetnDim() != 2 && geometry->GetnDim() != 3) why = "only 2D and 3D";
  else if (config->GetKind_HybridRANSLES() != NO_HYBRIDRANSLES) why = "hybrid RANS/LES";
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
  setup.sa = SAEdgeParams::FromConfig(*config);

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

  if (rank == MASTER_NODE) {
    std::cout << "CUDA kernels of the SA model: " << deviceSA->NumColors() << " edge colors"
              << (deviceSA->ColoringRebuilt() ? " (rebuilt, the coloring of the host was not usable)." : ".")
              << std::endl;
  }
}

sa_gpu::FlowInputs CTurbSASolver::MakeDeviceFlowInputs(CSolver* flowSolver, const CConfig* config,
                                                       const sf::ScalarFluxParams& params) {
  auto* flowNodes = su2staticcast_p<CFlowVariable*>(flowSolver->GetNodes());
  auto* mirrors = flowSolver->GetFlowDeviceData();
  const size_t nPoint_ = flowNodes->GetPrimitive().rows();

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

  sa_gpu::FlowInputs in;
  in.nPrimVarGrad = flowSolver->GetnPrimVarGrad();

  const auto prim = ef::makeMatrixView(flowNodes->GetPrimitive());
  const su2double* ptr = onDevice(mirrors ? &mirrors->primitives : nullptr, prim.ptr);
  if (ptr == nullptr) ptr = deviceSA->Stage(sa_gpu::Slot::PRIMITIVES, prim.ptr, nPoint_ * prim.ld);
  in.primitives = {ptr, prim.ld};

  const auto grad = ef::makeMatrix3View(flowNodes->GetGradient_Primitive());
  ptr = gradientOnDevice(grad.ptr);
  if (ptr == nullptr) ptr = deviceSA->Stage(sa_gpu::Slot::GRAD_PRIM, grad.ptr, nPoint_ * grad.ld);
  in.gradPrim = {ptr, grad.ld, grad.inner};

  /*--- The velocity is reconstructed along with nu tilde (and its limiter, if there is a point limiter). ---*/
  if (params.musclFlow) {
    const auto recon = ef::makeMatrix3View(flowNodes->GetGradient_Reconstruction());
    ptr = gradientOnDevice(recon.ptr);
    if (ptr == nullptr) ptr = deviceSA->Stage(sa_gpu::Slot::GRAD_RECON, recon.ptr, nPoint_ * recon.ld);
    in.gradRecon = {ptr, recon.ld, recon.inner};

    if (params.limiterTypeFlow != LIMITER::NONE) {
      const auto lim = ef::makeMatrixView(flowNodes->GetLimiter_Primitive());
      ptr = onDevice(mirrors ? &mirrors->limiter : nullptr, lim.ptr);
      if (ptr == nullptr) ptr = deviceSA->Stage(sa_gpu::Slot::LIMITER, lim.ptr, nPoint_ * lim.ld);
      in.limiter = {ptr, lim.ld};
    }
  }

  if (config->GetBounded_Turb()) {
    const auto* massFlux = flowSolver->GetEdgeMassFluxes();
    if (massFlux != nullptr) in.edgeMassFlux = deviceSA->Stage(sa_gpu::Slot::MASS_FLUX, massFlux->data(), massFlux->size());
  }

  in.deltaTime = deviceSA->Stage(sa_gpu::Slot::DELTA_TIME, flowNodes->GetDelta_TimeData(), nPoint_);
  return in;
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

  auto* flowSolver = solver_container[FLOW_SOL];
  auto* flowNodes = su2staticcast_p<CFlowVariable*>(flowSolver->GetNodes());

  /*--- The constants of this evaluation, as the CPU builds them for the edge loop. ---*/
  using Indices = CEulerVariable::CIndices<unsigned short>;
  sa_gpu::EdgeInputs edge;
  edge.opt = ScalarFluxOptions::Interior(*config, config->GetBounded_Turb(), config->GetUse_Accurate_Turb_Jacobians());
  edge.params = CScalarFlux_SA<su2double, Indices, 2, 1>::ParamsFromConfig(*config);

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
      const auto d = Download(dev.d, nPoint_);
      add("D", CompareRows(d.data(), 1, host.d, 1, 1, 0, nPointDomain_), CompareRows(d.data(), 1, host.d, 1, 1, nPointDomain_, nPoint_));
      const auto l = Download(dev.l, dev.nnzL), u = Download(dev.u, dev.nnzU);
      add("L", CompareRows(l.data(), 1, host.l, 1, 1, 0, dev.nnzL), FieldDiff());
      add("U", CompareRows(u.data(), 1, host.u, 1, 1, 0, dev.nnzU), FieldDiff());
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
      auto hostDiag = std::vector<double>(host.d, host.d + nPoint_);
      for (size_t iPoint = 0; iPoint < nPointDomain_; ++iPoint) {
        const double dtHost = nodes->GetDelta_Time(iPoint);
        if (dtHost != 0.0) {
          hostDiag[iPoint] += (geometry->nodes->GetVolume(iPoint) + geometry->nodes->GetPeriodicVolume(iPoint)) / dtHost;
        } else {
          hostDiag[iPoint] = 1.0;
        }
      }
      device.AddVolumeOverTimeStep(dev.d, LinSysRes.GetDevicePointer());
      const auto d = Download(dev.d, nPoint_);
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

#endif  // SU2_ENABLE_GEOMETRY_DEVICE
