/*!
 * \file unsteady_gpu.cpp
 * \brief Tests of the device kernels of the unsteady problems on static meshes (CUDA_OFFLOAD): the physical time
 *        derivative of dual time stepping of the flow (CFlowStateDevice) and of the turbulence models
 *        (CScalarTurbDevice) against SetResidual_DualTime of the host solvers, the time step of TIME_STEPPING and of
 *        the explicit pseudo time, and the reset of the local CFL numbers.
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

#include "../../Common/include/code_config.hpp"

#ifdef SU2_ENABLE_GEOMETRY_DEVICE

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "catch.hpp"
#include "../UnitQuadTestCase.hpp"
#include "../../SU2_CFD/include/solvers/CFlowStateDevice.hpp"
#include "../../SU2_CFD/include/solvers/CIncNSSolver.hpp"
#include "../../SU2_CFD/include/solvers/CTurbSADevice.hpp"
#include "../../SU2_CFD/include/solvers/CTurbSSTDevice.hpp"

namespace {

constexpr double kTolerance = 1e-12;

template <class T>
struct Dev {
  T* ptr = nullptr;
  size_t n = 0;
  explicit Dev(const std::vector<T>& host) : n(host.size()) {
    REQUIRE(cudaMalloc(&ptr, std::max<size_t>(n, 1) * sizeof(T)) == cudaSuccess);
    REQUIRE(cudaMemcpy(ptr, host.data(), n * sizeof(T), cudaMemcpyHostToDevice) == cudaSuccess);
  }
  ~Dev() { cudaFree(ptr); }
  Dev(const Dev&) = delete;
  std::vector<T> Down() const {
    std::vector<T> host(n);
    REQUIRE(cudaMemcpy(host.data(), ptr, n * sizeof(T), cudaMemcpyDeviceToHost) == cudaSuccess);
    return host;
  }
};

std::vector<double> Download(const double* ptr, size_t n) {
  std::vector<double> host(n);
  REQUIRE(cudaMemcpy(host.data(), ptr, n * sizeof(double), cudaMemcpyDeviceToHost) == cudaSuccess);
  return host;
}

/*--- Largest difference relative to the largest magnitude of the two arrays. ---*/
double Difference(const std::vector<double>& a, const std::vector<double>& b) {
  REQUIRE(a.size() == b.size());
  double diff = 0.0, scale = 1e-300;
  for (size_t k = 0; k < a.size(); ++k) {
    REQUIRE(std::isfinite(a[k]));
    diff = std::max(diff, std::fabs(a[k] - b[k]));
    scale = std::max(scale, std::fabs(b[k]));
  }
  return diff / scale;
}

std::string BoxMesh(unsigned nDim) {
  std::string c = "REF_ORIGIN_MOMENT_X=0.0\nREF_ORIGIN_MOMENT_Y=0.0\nREF_ORIGIN_MOMENT_Z=0.0\n";
  if (nDim == 3) {
    c += "MESH_FORMAT= BOX\nMARKER_HEATFLUX= (y_minus, 0.0)\nMARKER_SYM= (x_minus, z_minus)\n"
         "MARKER_FAR= (y_plus, z_plus, x_plus)\nMESH_BOX_SIZE= 9,7,6\nMESH_BOX_LENGTH= 2,1,1\nMESH_BOX_OFFSET= 0,0,0\n";
  } else {
    c += "MESH_FORMAT= RECTANGLE\nMARKER_HEATFLUX= (y_minus, 0.0)\nMARKER_SYM= (x_minus)\nMARKER_FAR= (x_plus, y_plus)\n"
         "MESH_BOX_SIZE= 21,13,1\nMESH_BOX_LENGTH= 2,1,1\nMESH_BOX_OFFSET= 0,0,0\n";
  }
  return c;
}

struct FlowCase {
  unsigned nDim = 2;
  bool secondOrder = true;
  bool incompressible = false;
  bool variableDensity = false;
  bool energy = true;
  bool implicit = true;

  std::string Config() const {
    std::string c = BoxMesh(nDim);
    c += std::string("TIME_DOMAIN= YES\nTIME_MARCHING= DUAL_TIME_STEPPING-") +
         (secondOrder ? "2ND" : "1ST") + "_ORDER\nTIME_STEP= 1e-3\n";
    c += std::string("TIME_DISCRE_FLOW= ") + (implicit ? "EULER_IMPLICIT" : "EULER_EXPLICIT") + "\n";
    if (!incompressible) return c + "SOLVER= NAVIER_STOKES\nINIT_OPTION= TD_CONDITIONS\nMACH_NUMBER= 0.5\n";
    c += "SOLVER= INC_NAVIER_STOKES\nVISCOSITY_MODEL= CONSTANT_VISCOSITY\nMU_CONSTANT= 0.02\n";
    c += "INC_DENSITY_INIT= 1.2\nINC_VELOCITY_INIT= (3.0, 1.0, 0.0)\nINC_TEMPERATURE_INIT= 310.0\n";
    c += std::string("INC_ENERGY_EQUATION= ") + (energy ? "YES" : "NO") + "\n";
    if (variableDensity) {
      c += "INC_DENSITY_MODEL= VARIABLE\nFLUID_MODEL= INC_IDEAL_GAS\nSPECIFIC_HEAT_CP= 1004.7\n"
           "MOLECULAR_WEIGHT= 28.96\n";
    }
    return c;
  }
};

/*--- Access to the protected setup of the incompressible device state. ---*/
struct IncSetupAccess : CIncEulerSolver {
  static auto Member() { return &IncSetupAccess::BuildDeviceFlowSetup; }
};

void RunDualTime(const FlowCase& c, unsigned seed) {
  UnitQuadTestCase testCase;
  testCase.config_options = c.Config();
  testCase.InitConfig();
  testCase.InitGeometry();
  testCase.InitSolver();
  auto& geometry = *testCase.geometry;
  auto& config = *testCase.config;
  auto* solver = testCase.solver[FLOW_SOL];
  auto* nodes = solver->GetNodes();
  /*--- The time integration scheme that the solvers read, as the iteration sets it. ---*/
  config.SetGlobalParam(config.GetKind_Solver(), RUNTIME_FLOW_SYS);
  REQUIRE((config.GetKind_TimeIntScheme() == EULER_IMPLICIT) == c.implicit);
  const size_t nDim = c.nDim, nVar = nDim + 2, nPoint = geometry.GetnPoint();
  REQUIRE(solver->GetnVar() == nVar);

  std::mt19937 gen(seed);
  std::uniform_real_distribution<double> uni(0.0, 1.0);
  for (size_t i = 0; i < nPoint; ++i) {
    for (size_t v = 0; v < nVar; ++v) {
      double value = 0.5 + uni(gen);
      /*--- Physical states: a large energy, or the enthalpy of a temperature of a few hundred kelvin. ---*/
      if (v == nVar - 1) value = c.incompressible ? 3e5 * (0.9 + 0.2 * uni(gen)) : 3.0 + uni(gen);
      if (c.incompressible && !c.energy && v == nVar - 1) value = 0.0;
      nodes->SetSolution(i, v, value);
    }
  }
  solver->Preprocessing(&geometry, testCase.solver, &config, MESH_0, NO_RK_ITER, RUNTIME_FLOW_SYS, true);

  /*--- The time levels, after the preprocessing (which recomputes a variable density history). ---*/
  auto& solutionN = nodes->GetSolution_time_n();
  auto& solutionN1 = nodes->GetSolution_time_n1();
  std::vector<double> densityN, densityN1;
  for (size_t i = 0; i < nPoint; ++i) {
    for (size_t v = 0; v < nVar; ++v) {
      solutionN(i, v) = nodes->GetSolution(i, v) * (0.9 + 0.2 * uni(gen));
      if (c.secondOrder) solutionN1(i, v) = nodes->GetSolution(i, v) * (0.9 + 0.2 * uni(gen));
    }
    if (c.variableDensity) {
      densityN.push_back(0.8 + 0.4 * uni(gen));
      static_cast<CIncEulerVariable*>(nodes)->SetDensity_time_n(i, densityN.back());
      if (c.secondOrder) {
        densityN1.push_back(0.8 + 0.4 * uni(gen));
        static_cast<CIncEulerVariable*>(nodes)->SetDensity_time_n1(i, densityN1.back());
      }
    }
  }

  /*--- Host, added to a residual and a diagonal that are not zero. ---*/
  std::vector<double> residual(nPoint * nVar), diagonal(nPoint * nVar * nVar, 0.0);
  for (auto& x : residual) x = uni(gen) - 0.5;
  for (size_t i = 0; i < nPoint; ++i)
    for (size_t v = 0; v < nVar; ++v) solver->LinSysRes(i, v) = residual[i * nVar + v];
  std::vector<su2mixedfloat> diagonal0(nPoint * nVar * nVar);
  for (auto& x : diagonal0) x = static_cast<su2mixedfloat>(uni(gen) - 0.5);
  if (c.implicit) {
    solver->Jacobian.SetValZero();
    for (size_t i = 0; i < nPoint; ++i) {
      auto* block = solver->Jacobian.GetBlock(i, i);
      for (size_t k = 0; k < nVar * nVar; ++k) block[k] = diagonal0[i * nVar * nVar + k];
    }
  }
  solver->SetResidual_DualTime(&geometry, testCase.solver, &config, 0, MESH_0, RUNTIME_FLOW_SYS);

  /*--- Device. ---*/
  const auto setup = c.incompressible
                         ? (static_cast<CIncEulerSolver*>(solver)->*IncSetupAccess::Member())(&config, testCase.solver)
                         : static_cast<CNSSolver*>(solver)->BuildDeviceFlowSetup(&config, testCase.solver);
  std::vector<uint8_t> physBoundary(nPoint, 0);
  flow_gpu::CFlowStateDevice state(geometry.GetDevice(&config), setup, physBoundary, {}, {}, {});
  CHECK(!state.TimeLevelsCurrent());

  const size_t nPrim = nodes->GetPrimitive().cols();
  const std::vector<double> solution(nodes->GetSolution().data(), nodes->GetSolution().data() + nPoint * nVar);
  const std::vector<double> primitives(nodes->GetPrimitive().data(), nodes->GetPrimitive().data() + nPoint * nPrim);
  Dev<double> dSol(solution), dPrim(primitives), dRes(residual);
  Dev<su2mixedfloat> dDiag(diagonal0);

  state.UploadTimeLevels(solutionN.data(), c.secondOrder ? solutionN1.data() : nullptr,
                         densityN.empty() ? nullptr : densityN.data(), densityN1.empty() ? nullptr : densityN1.data());
  CHECK(state.TimeLevelsCurrent());
  state.AddDualTimeSource(dSol.ptr, dPrim.ptr, config.GetDelta_UnstTimeND(), dRes.ptr,
                          c.implicit ? dDiag.ptr : nullptr);

  std::vector<double> expected(nPoint * nVar);
  for (size_t i = 0; i < nPoint; ++i)
    for (size_t v = 0; v < nVar; ++v) expected[i * nVar + v] = solver->LinSysRes(i, v);
  CHECK(expected != residual);
  const double worstRes = Difference(dRes.Down(), expected);
  CHECK(worstRes <= kTolerance);

  double worstDiag = 0.0;
  const auto diagOut = dDiag.Down();
  std::vector<double> device(diagOut.begin(), diagOut.end()), host(diagOut.size());
  if (c.implicit) {
    for (size_t i = 0; i < nPoint; ++i) {
      const auto* block = solver->Jacobian.GetBlock(i, i);
      for (size_t k = 0; k < nVar * nVar; ++k) host[i * nVar * nVar + k] = block[k];
    }
    worstDiag = Difference(device, host);
    CHECK(worstDiag <= (sizeof(su2mixedfloat) == sizeof(double) ? kTolerance : 1e-6));
  } else {
    CHECK(diagOut == diagonal0);
  }

  /*--- The under-relaxation is 1 again after the host reset it, and the device copies are stale. ---*/
  const std::vector<double> half(nPoint, 0.5);
  REQUIRE(cudaMemcpy(state.UnderRelaxation(), half.data(), nPoint * sizeof(double), cudaMemcpyHostToDevice) ==
          cudaSuccess);
  state.TimeLevelsModifiedOnHost();
  CHECK(Download(state.UnderRelaxation(), nPoint) == std::vector<double>(nPoint, 1.0));
  CHECK(!state.TimeLevelsCurrent());

  std::cout << std::scientific << std::setprecision(2) << "Dual time flow " << nDim << "D order "
            << (c.secondOrder ? 2 : 1) << (c.incompressible ? " inc" : " comp") << " variable density "
            << c.variableDensity << " energy " << c.energy << " implicit " << c.implicit << ": residual " << worstRes
            << ", diagonal " << worstDiag << std::endl;
}

/*--- The time step of TIME_STEPPING (one for all the points) and the limit of the explicit pseudo time of dual time
 *    stepping, against SetTime_Step_impl. ---*/
void RunTimeStep(unsigned nDim, bool timeStepping, unsigned seed) {
  UnitQuadTestCase testCase;
  testCase.config_options = BoxMesh(nDim);
  testCase.config_options += "SOLVER= NAVIER_STOKES\nINIT_OPTION= TD_CONDITIONS\nMACH_NUMBER= 0.5\n"
                             "TIME_DOMAIN= YES\nTIME_STEP= 1e-3\nTIME_DISCRE_FLOW= EULER_EXPLICIT\nCFL_NUMBER= 2.0\n";
  testCase.config_options += timeStepping ? "TIME_MARCHING= TIME_STEPPING\nUNST_CFL_NUMBER= 0.8\n"
                                          : "TIME_MARCHING= DUAL_TIME_STEPPING-1ST_ORDER\n";
  testCase.InitConfig();
  testCase.InitGeometry();
  testCase.InitSolver();
  auto& geometry = *testCase.geometry;
  auto& config = *testCase.config;
  config.SetGlobalParam(config.GetKind_Solver(), RUNTIME_FLOW_SYS);
  auto* solver = static_cast<CNSSolver*>(testCase.solver[FLOW_SOL]);
  auto* nodes = solver->GetNodes();
  const size_t nPoint = geometry.GetnPoint(), nPointDomain = geometry.GetnPointDomain(), nVar = nDim + 2;

  std::mt19937 gen(seed);
  std::uniform_real_distribution<double> uni(0.0, 1.0);
  for (size_t i = 0; i < nPoint; ++i) {
    for (size_t v = 0; v < nVar; ++v) nodes->SetSolution(i, v, (v == nVar - 1) ? 3.0 + uni(gen) : 0.5 + uni(gen));
    nodes->SetSolution(i, 0, 1.0 + 0.2 * uni(gen));
  }
  solver->Preprocessing(&geometry, testCase.solver, &config, MESH_0, NO_RK_ITER, RUNTIME_FLOW_SYS, true);
  const std::vector<double> solution(nodes->GetSolution().data(), nodes->GetSolution().data() + nPoint * nVar);
  const std::vector<double> primitives(nodes->GetPrimitive().data(),
                                       nodes->GetPrimitive().data() + nPoint * nodes->GetPrimitive().cols());
  const std::vector<double> cfl(nodes->GetLocalCFLData(), nodes->GetLocalCFLData() + nPoint);

  const auto setup = solver->BuildDeviceFlowSetup(&config, testCase.solver);
  std::vector<uint8_t> physBoundary(nPoint, 0);
  flow_gpu::CFlowStateDevice state(geometry.GetDevice(&config), setup, physBoundary, {}, {}, {});
  Dev<double> dSol(solution), dPrim(primitives);
  const auto range = state.ComputeTimeStep(dSol.ptr, dPrim.ptr, cfl.data());
  auto deviceDt = [&]() {
    std::vector<double> dt(nPoint);
    state.DownloadDeltaTime(dt.data(), nPointDomain);
    dt.resize(nPointDomain);
    return dt;
  };
  const auto local = deviceDt();

  double limit = 0.0;
  if (!timeStepping) {
    /*--- A physical time step that limits about half of the points. ---*/
    auto sorted = local;
    std::sort(sorted.begin(), sorted.end());
    config.SetDelta_UnstTimeND(1.5 * sorted[sorted.size() / 2]);
    limit = (2.0 / 3.0) * config.GetDelta_UnstTimeND();
  }
  solver->SetTime_Step(&geometry, testCase.solver, &config, MESH_0, 0);
  std::vector<double> hostDt(nPointDomain);
  for (size_t i = 0; i < nPointDomain; ++i) hostDt[i] = nodes->GetDelta_Time(i);

  if (timeStepping) {
    state.SetDomainDeltaTime(range.min);
    for (size_t i = 0; i < nPointDomain; ++i) CHECK(nodes->GetLocalCFL(i) == config.GetUnst_CFL());
  } else {
    state.LimitDomainDeltaTime(limit);
    CHECK(std::count(hostDt.begin(), hostDt.end(), limit) > 0);
    CHECK(std::count(hostDt.begin(), hostDt.end(), limit) < static_cast<long>(nPointDomain));
  }
  const double worst = Difference(deviceDt(), hostDt);
  CHECK(worst <= kTolerance);
  std::cout << std::scientific << std::setprecision(2) << "Time step " << nDim << "D "
            << (timeStepping ? "time stepping" : "explicit limit") << ": " << worst << std::endl;
}

/*--- The dual time term of the turbulence models against CScalarSolver::SetResidual_DualTime. ---*/
template <class Device>
void RunScalarDualTime(Device& device, CGeometry& geometry, CConfig& config, CSolver** solvers, bool sst,
                       bool secondOrder, bool bounded, unsigned seed) {
  auto* turb = solvers[TURB_SOL];
  auto* nodes = turb->GetNodes();
  auto* flowNodes = solvers[FLOW_SOL]->GetNodes();
  const size_t nPoint = geometry.GetnPoint(), nVar = sst ? 2 : 1;
  const size_t nFlow = solvers[FLOW_SOL]->GetnVar();
  std::mt19937 gen(seed);
  std::uniform_real_distribution<double> uni(0.0, 1.0);

  auto& flowN = flowNodes->GetSolution_time_n();
  auto& flowN1 = flowNodes->GetSolution_time_n1();
  const size_t nDim = geometry.GetnDim();
  std::vector<double> density(nPoint), densityN(nPoint * nFlow), densityN1(nPoint * nFlow);
  auto& solutionN = nodes->GetSolution_time_n();
  auto& solutionN1 = nodes->GetSolution_time_n1();
  for (size_t i = 0; i < nPoint; ++i) {
    density[i] = 0.8 + 0.4 * uni(gen);
    /*--- The density of the compressible flow (CFlowVariable::GetDensity) is the one of the solution. ---*/
    flowNodes->SetSolution(i, 0, density[i]);
    flowN(i, 0) = 0.8 + 0.4 * uni(gen);
    if (secondOrder) flowN1(i, 0) = 0.8 + 0.4 * uni(gen);
    densityN[i * nFlow] = flowN(i, 0);
    if (secondOrder) densityN1[i * nFlow] = flowN1(i, 0);
    for (size_t v = 0; v < nVar; ++v) {
      nodes->SetSolution(i, v, 0.1 + uni(gen));
      solutionN(i, v) = 0.1 + uni(gen);
      if (secondOrder) solutionN1(i, v) = 0.1 + uni(gen);
    }
  }

  std::vector<double> residual(nPoint * nVar);
  for (auto& x : residual) x = uni(gen) - 0.5;
  for (size_t i = 0; i < nPoint; ++i)
    for (size_t v = 0; v < nVar; ++v) turb->LinSysRes(i, v) = residual[i * nVar + v];
  turb->Jacobian.SetValZero();
  turb->SetResidual_DualTime(&geometry, solvers, &config, 0, MESH_0, RUNTIME_TURB_SYS);

  device.UploadSolution(nodes->GetSolution().data());
  CHECK(!device.TimeLevelsCurrent());
  device.UploadTimeLevels(solutionN.data(), secondOrder ? solutionN1.data() : nullptr);
  CHECK(device.TimeLevelsCurrent());

  Dev<double> dRes(residual), dDensity(density), dN(densityN), dN1(densityN1);
  Dev<su2mixedfloat> dDiag(std::vector<su2mixedfloat>(nPoint * nVar * nVar, 0));
  turb_gpu::DualTimeInputs inputs;
  inputs.boundedScalar = bounded;
  inputs.timeStep = config.GetDelta_UnstTimeND();
  if (sst) {
    inputs.density = dDensity.ptr;
    inputs.densityN = dN.ptr;
    inputs.densityN1 = dN1.ptr;
    inputs.historyStride = nFlow;
  }
  ef_device::AssemblyTargets targets{dRes.ptr, dDiag.ptr, nullptr, nullptr, 0, 0};
  device.AddDualTimeSource(inputs, targets);

  std::vector<double> expected(nPoint * nVar), hostDiag(nPoint * nVar * nVar);
  for (size_t i = 0; i < nPoint; ++i) {
    for (size_t v = 0; v < nVar; ++v) expected[i * nVar + v] = turb->LinSysRes(i, v);
    const auto* block = turb->Jacobian.GetBlock(i, i);
    for (size_t k = 0; k < nVar * nVar; ++k) hostDiag[i * nVar * nVar + k] = block[k];
  }
  CHECK(expected != residual);
  const double worstRes = Difference(dRes.Down(), expected);
  const auto diag = dDiag.Down();
  const double worstDiag = Difference(std::vector<double>(diag.begin(), diag.end()), hostDiag);
  CHECK(worstRes <= kTolerance);
  CHECK(worstDiag <= (sizeof(su2mixedfloat) == sizeof(double) ? kTolerance : 1e-6));

  /*--- The local CFL numbers of the host are copied again after it wrote them, even if they are the ones that were
   *    copied last (the device may have changed them), and the under-relaxation is 1. ---*/
  const std::vector<double> cfl(nPoint, 3.0), other(nPoint, 7.0);
  device.SetLocalCFL(cfl.data(), cfl.data());
  REQUIRE(cudaMemcpy(device.LocalCFLData(), other.data(), nPoint * sizeof(double), cudaMemcpyHostToDevice) ==
          cudaSuccess);
  device.SetLocalCFL(cfl.data(), cfl.data());
  CHECK(Download(device.LocalCFLData(), nPoint) == other);
  device.LocalCFLModifiedOnHost();
  device.SetLocalCFL(cfl.data(), cfl.data());
  CHECK(Download(device.LocalCFLData(), nPoint) == cfl);
  REQUIRE(cudaMemcpy(const_cast<double*>(device.UnderRelaxation()), other.data(), nPoint * sizeof(double), cudaMemcpyHostToDevice) ==
          cudaSuccess);
  device.TimeLevelsModifiedOnHost();
  CHECK(Download(device.UnderRelaxation(), nPoint) == std::vector<double>(nPoint, 1.0));
  CHECK(!device.TimeLevelsCurrent());

  std::cout << std::scientific << std::setprecision(2) << "Dual time " << (sst ? "SST " : "SA ") << nDim << "D order "
            << (secondOrder ? 2 : 1) << " bounded " << bounded << ": residual " << worstRes << ", diagonal "
            << worstDiag << std::endl;
}

void RunTurbulence(unsigned nDim, bool sst, bool secondOrder, bool bounded, unsigned seed) {
  UnitQuadTestCase testCase;
  testCase.config_options = BoxMesh(nDim);
  testCase.config_options += std::string("SOLVER= RANS\nKIND_TURB_MODEL= ") + (sst ? "SST" : "SA") +
                             "\nINIT_OPTION= TD_CONDITIONS\nMACH_NUMBER= 0.5\nTIME_DOMAIN= YES\nTIME_STEP= 1e-3\n";
  testCase.config_options += std::string("TIME_MARCHING= DUAL_TIME_STEPPING-") + (secondOrder ? "2ND" : "1ST") +
                             "_ORDER\n";
  testCase.config_options +=
      std::string("CONV_NUM_METHOD_TURB= ") + (bounded ? "BOUNDED_SCALAR" : "SCALAR_UPWIND") + "\n";
  testCase.InitConfig();
  testCase.InitGeometry();
  testCase.InitSolver();
  auto& geometry = *testCase.geometry;
  auto& config = *testCase.config;
  config.SetGlobalParam(config.GetKind_Solver(), RUNTIME_TURB_SYS);
  REQUIRE(config.GetKind_TimeIntScheme() == EULER_IMPLICIT);
  REQUIRE(config.GetBounded_Turb() == bounded);

  const size_t nPoint = geometry.GetnPoint(), nEdge = geometry.GetnEdge();
  std::vector<uint32_t> toLower(nEdge);
  std::iota(toLower.begin(), toLower.end(), 0u);
  const std::vector<double> dist(nPoint, 1.0), roughness(nPoint, 0.0);
  if (sst) {
    sst_gpu::Setup setup;
    setup.nDim = nDim;
    sst_gpu::CTurbSSTDevice device(geometry.GetDevice(&config), setup, nEdge, geometry.edges->GetNodePtr(0),
                                   geometry.edges->GetNodePtr(1), toLower.data(), {}, dist.data(), true);
    RunScalarDualTime(device, geometry, config, testCase.solver, sst, secondOrder, bounded, seed);
  } else {
    sa_gpu::Setup setup;
    setup.nDim = nDim;
    sa_gpu::CTurbSADevice device(geometry.GetDevice(&config), setup, nEdge, geometry.edges->GetNodePtr(0),
                                 geometry.edges->GetNodePtr(1), toLower.data(), {}, dist.data(), roughness.data(), true);
    RunScalarDualTime(device, geometry, config, testCase.solver, sst, secondOrder, bounded, seed);
  }
}

}  // namespace

TEST_CASE("Dual time term of the flow on the GPU matches the CPU (compressible)", "[CUDA]") {
  unsigned seed = 101;
  for (const unsigned nDim : {2u, 3u}) {
    for (const bool secondOrder : {false, true}) {
      FlowCase c;
      c.nDim = nDim;
      c.secondOrder = secondOrder;
      RunDualTime(c, ++seed);
      c.implicit = false;
      RunDualTime(c, ++seed);
    }
  }
}

TEST_CASE("Dual time term of the flow on the GPU matches the CPU (incompressible)", "[CUDA]") {
  unsigned seed = 201;
  for (const unsigned nDim : {2u, 3u}) {
    for (const bool secondOrder : {false, true}) {
      FlowCase c;
      c.nDim = nDim;
      c.secondOrder = secondOrder;
      c.incompressible = true;
      RunDualTime(c, ++seed);
      c.energy = false;
      RunDualTime(c, ++seed);
      c.energy = true;
      c.variableDensity = true;
      RunDualTime(c, ++seed);
      c.implicit = false;
      RunDualTime(c, ++seed);
    }
  }
}

TEST_CASE("Unsteady time step on the GPU matches the CPU", "[CUDA]") {
  for (const unsigned nDim : {2u, 3u}) {
    RunTimeStep(nDim, true, 301 + nDim);
    RunTimeStep(nDim, false, 311 + nDim);
  }
}

TEST_CASE("Dual time term of the turbulence models on the GPU matches the CPU", "[CUDA]") {
  unsigned seed = 401;
  for (const unsigned nDim : {2u, 3u}) {
    for (const bool sst : {false, true}) {
      for (const bool secondOrder : {false, true}) {
        RunTurbulence(nDim, sst, secondOrder, false, ++seed);
        RunTurbulence(nDim, sst, secondOrder, true, ++seed);
      }
    }
  }
}

#endif  // SU2_ENABLE_GEOMETRY_DEVICE
