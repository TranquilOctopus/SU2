/*!
 * \file flow_state_gpu.cpp
 * \brief Tests of the device kernels of the flow state of the compressible solvers (CFlowStateDevice): primitive
 *        variables, local time step, right hand side with its norms, the update of the solution, and the CFL
 *        adaption, against the host code of the solver.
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
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "catch.hpp"
#include "../UnitQuadTestCase.hpp"
#include "../../SU2_CFD/include/solvers/CFlowStateDevice.hpp"

/*============================================================================================================
 * The kernels do what the host code of CNSVariable::SetPrimVar, CFVMFlowSolverBase::SetTime_Step_impl,
 * PrepareImplicitIteration_impl and CEulerSolver::ComputeUnderRelaxationFactor do, with the same operations in the
 * same order for every point, so the results agree up to the rounding that the host compiler (-O3 -march=native
 * -ffast-math: FMAs, reciprocals) and nvcc (FMAs, no reciprocal) make differently: kTolerance, relative to the value.
 * The sums over the points of the residual norms use another order (a tree against the sequential sum of the host),
 * the maximum and its point, and the right hand side, are exact.
 *============================================================================================================*/

namespace {

constexpr double kTolerance = 1e-12;

template <class T>
struct Dev {
  T* ptr = nullptr;
  size_t n = 0;
  explicit Dev(size_t count) : n(count) { REQUIRE(cudaMalloc(&ptr, std::max<size_t>(n, 1) * sizeof(T)) == cudaSuccess); }
  Dev(const std::vector<T>& host) : Dev(host.size()) { Up(host); }
  ~Dev() { cudaFree(ptr); }
  Dev(const Dev&) = delete;
  void Up(const std::vector<T>& host) {
    REQUIRE(cudaMemcpy(ptr, host.data(), n * sizeof(T), cudaMemcpyHostToDevice) == cudaSuccess);
  }
  std::vector<T> Down() const {
    std::vector<T> host(n);
    REQUIRE(cudaMemcpy(host.data(), ptr, n * sizeof(T), cudaMemcpyDeviceToHost) == cudaSuccess);
    return host;
  }
};

double RelDiff(double a, double b) { return std::fabs(a - b) / std::max({std::fabs(a), std::fabs(b), 1e-300}); }

std::string MakeConfig(unsigned nDim, const char* viscosity, const char* scheme = nullptr) {
  std::string c = "SOLVER= NAVIER_STOKES\nINIT_OPTION= TD_CONDITIONS\nMACH_NUMBER= 0.5\n";
  if (scheme != nullptr) c += std::string("CONV_NUM_METHOD_FLOW= ") + scheme + "\nMUSCL_FLOW= NO\n";
  c += std::string("VISCOSITY_MODEL= ") + viscosity + "\n";
  c += "REF_ORIGIN_MOMENT_X=0.0\nREF_ORIGIN_MOMENT_Y=0.0\nREF_ORIGIN_MOMENT_Z=0.0\n";
  if (nDim == 3) {
    c += "MESH_FORMAT= BOX\nMARKER_HEATFLUX= (y_minus, 0.0)\nMARKER_SYM= (x_minus, z_minus)\n"
         "MARKER_FAR= (y_plus, z_plus, x_plus)\nMESH_BOX_SIZE= 9,7,6\nMESH_BOX_LENGTH= 2,1,1\nMESH_BOX_OFFSET= 0,0,0\n";
  } else {
    c += "MESH_FORMAT= RECTANGLE\nMARKER_HEATFLUX= (y_minus, 0.0)\nMARKER_SYM= (x_minus)\nMARKER_FAR= (x_plus, y_plus)\n"
         "MESH_BOX_SIZE= 21,13,1\nMESH_BOX_LENGTH= 2,1,1\nMESH_BOX_OFFSET= 0,0,0\n";
  }
  return c;
}

void RunStateComparison(unsigned nDim, const char* viscosity, unsigned seed) {
  UnitQuadTestCase testCase;
  testCase.config_options = MakeConfig(nDim, viscosity);
  testCase.InitConfig();
  testCase.InitGeometry();
  testCase.InitSolver();
  REQUIRE(testCase.geometry->GetnDim() == nDim);
  auto& geometry = *testCase.geometry;
  auto& config = *testCase.config;
  auto* solver = static_cast<CNSSolver*>(testCase.solver[FLOW_SOL]);
  auto* nodes = solver->GetNodes();

  const size_t nPoint = geometry.GetnPoint(), nPointDomain = geometry.GetnPointDomain();
  const size_t nVar = nDim + 2, nPrim = nDim + 9;
  std::mt19937 gen(seed);
  std::uniform_real_distribution<double> uni(0.0, 1.0);

  /*--- A solution that is physical, and then a few points that are not (negative energy), the old solution is the
   *    physical one. ---*/
  for (size_t iPoint = 0; iPoint < nPoint; ++iPoint) {
    const double rho = 0.8 + 0.4 * uni(gen);
    double ke = 0.0;
    for (size_t d = 0; d < nDim; ++d) {
      const double v = 0.3 * (uni(gen) - 0.5);
      nodes->SetSolution(iPoint, d + 1, rho * v);
      ke += 0.5 * rho * v * v;
    }
    nodes->SetSolution(iPoint, 0, rho);
    nodes->SetSolution(iPoint, nVar - 1, ke + rho * (1.5 + uni(gen)));
  }
  nodes->Set_OldSolution();
  for (size_t iPoint = 5; iPoint < nPoint; iPoint += nPoint / 4) nodes->SetSolution(iPoint, nVar - 1, -1.0);

  std::vector<double> solution0(nodes->GetSolution().data(), nodes->GetSolution().data() + nPoint * nVar);
  std::vector<double> solutionOld(nodes->GetSolution_OldMatrix().data(),
                                  nodes->GetSolution_OldMatrix().data() + nPoint * nVar);

  /*--- Host: primitive variables (the preprocessing of the output call does only that and the gradients). ---*/
  solver->Preprocessing(&geometry, testCase.solver, &config, MESH_0, NO_RK_ITER, RUNTIME_FLOW_SYS, true);
  const unsigned long hostNonPhysical = config.GetNonphysical_Points();
  const std::vector<double> hostPrim(nodes->GetPrimitive().data(), nodes->GetPrimitive().data() + nPoint * nPrim);
  const std::vector<double> hostSolution(nodes->GetSolution().data(), nodes->GetSolution().data() + nPoint * nVar);
  std::vector<double> hostVel2(nPoint);
  for (size_t i = 0; i < nPoint; ++i) hostVel2[i] = nodes->GetVelocity2(i);
  REQUIRE(hostNonPhysical > 0);

  /*--- Host: time step, from the primitives just computed, with a CFL number per point, some of them zero. ---*/
  for (size_t i = 0; i < nPoint; ++i) nodes->SetLocalCFL(i, (i % 7 == 3) ? 0.0 : 5.0 + 20.0 * uni(gen));
  solver->SetTime_Step(&geometry, testCase.solver, &config, MESH_0, 0);
  std::vector<double> hostDt(nPointDomain);
  for (size_t i = 0; i < nPointDomain; ++i) hostDt[i] = nodes->GetDelta_Time(i);
  const double hostMinDt = solver->GetMin_Delta_Time(), hostMaxDt = solver->GetMax_Delta_Time();
  const std::vector<double> cfl(nodes->GetLocalCFLData(), nodes->GetLocalCFLData() + nPoint);

  /*--- Device. ---*/
  const auto setup = solver->BuildDeviceFlowSetup(&config, testCase.solver);
  REQUIRE(setup.viscous);
  std::vector<uint8_t> physBoundary(nPoint);
  for (size_t i = 0; i < nPoint; ++i) physBoundary[i] = geometry.nodes->GetPhysicalBoundary(i);
  flow_gpu::CFlowStateDevice state(geometry.GetDevice(&config), setup, physBoundary, {}, {}, {});

  Dev<double> dSol(solution0), dOld(solutionOld), dPrim(nPoint * nPrim), dVel2(nPoint);
  const auto devNonPhysical = state.ComputePrimitives(dSol.ptr, dOld.ptr, dPrim.ptr, dVel2.ptr);
  CHECK(devNonPhysical == hostNonPhysical);

  const auto prim = dPrim.Down();
  const auto sol = dSol.Down();
  const auto vel2 = dVel2.Down();
  double worstPrim = 0.0, worstSol = 0.0, worstVel2 = 0.0;
  for (size_t k = 0; k < nPoint * nPrim; ++k) worstPrim = std::max(worstPrim, RelDiff(prim[k], hostPrim[k]));
  for (size_t k = 0; k < nPoint * nVar; ++k) worstSol = std::max(worstSol, RelDiff(sol[k], hostSolution[k]));
  for (size_t k = 0; k < nPoint; ++k) worstVel2 = std::max(worstVel2, RelDiff(vel2[k], hostVel2[k]));
  INFO("primitives " << worstPrim << ", restored solution " << worstSol << ", velocity2 " << worstVel2);
  CHECK(worstPrim <= kTolerance);
  CHECK(worstSol <= kTolerance);
  CHECK(worstVel2 <= kTolerance);

  /*--- Time step. ---*/
  const auto range = state.ComputeTimeStep(dSol.ptr, dPrim.ptr, cfl.data());
  std::vector<double> dt(nPoint);
  state.DownloadDeltaTime(dt.data(), nPointDomain);
  double worstDt = 0.0;
  for (size_t i = 0; i < nPointDomain; ++i) worstDt = std::max(worstDt, RelDiff(dt[i], hostDt[i]));
  INFO("time step " << worstDt);
  CHECK(worstDt <= kTolerance);
  CHECK(RelDiff(range.min, hostMinDt) <= kTolerance);
  CHECK(RelDiff(range.max, hostMaxDt) <= kTolerance);
  /*--- Points without time step (CFL 0) have a zero. ---*/
  for (size_t i = 3; i < nPointDomain; i += 7) CHECK(dt[i] == 0.0);

  /*--- Implicit system: Vol/dt in the diagonal (identity where the time step is zero), right hand side, norms. ---*/
  std::vector<double> diag(nPoint * nVar * nVar), res(nPoint * nVar);
  for (auto& x : diag) x = uni(gen) - 0.5;
  for (size_t k = 0; k < res.size(); ++k) res[k] = (uni(gen) - 0.5) * std::pow(10.0, 3.0 * uni(gen));
  size_t planted = nPointDomain / 2;
  while (planted % 7 == 3) ++planted;  // not a point without time step
  res[planted * nVar + 1] = 1e9;       // a clear maximum
  Dev<double> dDiag(diag), dRes(res), dInc(nPoint * nVar);
  std::vector<double> garbage(nPoint * nVar, 7.0);
  dInc.Up(garbage);
  const auto norms = state.PrepareImplicitSystem(dDiag.ptr, dRes.ptr, dInc.ptr);

  const auto diagOut = dDiag.Down(), rhs = dRes.Down(), inc = dInc.Down();
  std::vector<double> expSum(nVar, 0.0), expMax(nVar, 0.0);
  std::vector<size_t> expPoint(nVar, 0);
  double worstDiag = 0.0;
  for (size_t i = 0; i < nPoint; ++i) {
    for (size_t v = 0; v < nVar; ++v) {
      if (i >= nPointDomain) {
        CHECK(rhs[i * nVar + v] == 0.0);
        CHECK(inc[i * nVar + v] == 0.0);
        continue;
      }
      double r = res[i * nVar + v];
      double expectDiagEntry[1];
      (void)expectDiagEntry;
      if (dt[i] == 0.0) r = 0.0;
      const double expRhs = -(r + 0.0);
      CHECK(rhs[i * nVar + v] == expRhs);
      CHECK(inc[i * nVar + v] == 0.0);
      const double a = std::fabs(expRhs);
      expSum[v] += a * a;
      if (a > expMax[v]) {
        expMax[v] = a;
        expPoint[v] = i;
      }
    }
    if (i >= nPointDomain) continue;
    for (size_t r = 0; r < nVar; ++r) {
      for (size_t c = 0; c < nVar; ++c) {
        double e = diag[i * nVar * nVar + r * nVar + c];
        if (dt[i] == 0.0) {
          e = (r == c) ? 1.0 : 0.0;
        } else if (r == c) {
          e += (geometry.nodes->GetVolume(i) + geometry.nodes->GetPeriodicVolume(i)) / dt[i];
        }
        worstDiag = std::max(worstDiag, RelDiff(diagOut[i * nVar * nVar + r * nVar + c], e));
      }
    }
  }
  INFO("diagonal " << worstDiag);
  CHECK(worstDiag <= kTolerance);
  for (size_t v = 0; v < nVar; ++v) {
    CHECK(RelDiff(norms.sumSquares[v], expSum[v]) <= 1e-13);  // the sum is in another order
    CHECK(norms.maximum[v] == expMax[v]);
    CHECK(norms.point[v] == expPoint[v]);
  }
  CHECK(norms.point[1] == planted);

  /*--- Update with the under-relaxation of CEulerSolver::ComputeUnderRelaxationFactor (the formula of the host,
   *    the increments are small at most points and large at some). ---*/
  std::vector<double> increment(nPoint * nVar);
  for (size_t i = 0; i < nPoint; ++i) {
    const double scale = (i % 11 == 4) ? 3.0 : 0.01;
    for (size_t v = 0; v < nVar; ++v) increment[i * nVar + v] = scale * (uni(gen) - 0.5) * (v == nVar - 1 ? 3.0 : 1.0);
  }
  for (size_t v = 0; v < nVar; ++v) increment[7 * nVar + v] = -1e3 * sol[7 * nVar + v];  // below the threshold: zero
  Dev<double> dInc2(increment);
  state.UpdateSolution(dSol.ptr, dOld.ptr, dInc2.ptr);
  const auto updated = dSol.Down();

  const double allowable = config.GetMaxUpdateFractionFlow();
  double worstUpdate = 0.0;
  size_t nRelaxed = 0, nZeroed = 0;
  for (size_t i = 0; i < nPointDomain; ++i) {
    const double* u = &sol[i * nVar];
    const double* du = &increment[i * nVar];
    double ratio = std::fabs(du[0]) / std::max(u[0], EPS);
    double eOld = u[nVar - 1], eNew = eOld + du[nVar - 1];
    const double rhoOld = std::max(u[0], EPS), rhoNew = std::max(rhoOld + du[0], EPS);
    for (size_t j = 1; j <= nDim; ++j) {
      eOld -= 0.5 * std::pow(u[j], 2) / rhoOld;
      eNew -= 0.5 * std::pow(u[j] + du[j], 2) / rhoNew;
    }
    ratio = std::fmax(ratio, std::fabs(eNew - eOld) / std::max(eOld, EPS));
    double relax = std::fmin(allowable / std::fmax(ratio, EPS), 1.0);
    if (relax < 1e-10) relax = 0.0;
    nRelaxed += (relax < 1.0);
    nZeroed += (relax == 0.0);
    for (size_t v = 0; v < nVar; ++v) {
      worstUpdate = std::max(worstUpdate, RelDiff(updated[i * nVar + v], solutionOld[i * nVar + v] + relax * du[v]));
    }
  }
  INFO("update " << worstUpdate << ", relaxed points " << nRelaxed << ", zeroed " << nZeroed);
  CHECK(worstUpdate <= kTolerance);
  CHECK(nRelaxed > 0);
  CHECK(nZeroed > 0);

  /*--- Update of the explicit schemes (the explicit Euler scheme is the stage with alpha = 1) and the norms of the
   *    residual of the stage: u = u_old - alpha * dt / Vol * R, with the time step computed above (zero at some
   *    points, where the solution does not change). ---*/
  for (const double alpha : {1.0, 0.6667}) {
    std::vector<double> stageRes(nPoint * nVar);
    for (auto& x : stageRes) x = (uni(gen) - 0.5) * std::pow(10.0, 3.0 * uni(gen));
    stageRes[planted * nVar + 2] = -1e9;  // a clear maximum
    Dev<double> dSolE(solution0), dOldE(solutionOld), dResE(stageRes);
    const auto stageNorms = state.ExplicitUpdate(dSolE.ptr, dOldE.ptr, dResE.ptr, alpha);
    const auto stageSol = dSolE.Down();
    CHECK(dResE.Down() == stageRes);  // the residual is not modified

    double worstStage = 0.0;
    std::vector<double> sumE(nVar, 0.0), maxE(nVar, 0.0);
    std::vector<size_t> pointE(nVar, 0);
    for (size_t i = 0; i < nPointDomain; ++i) {
      const double delta = dt[i] / (geometry.nodes->GetVolume(i) + geometry.nodes->GetPeriodicVolume(i));
      for (size_t v = 0; v < nVar; ++v) {
        const double r = stageRes[i * nVar + v];
        worstStage = std::max(worstStage, RelDiff(stageSol[i * nVar + v], solutionOld[i * nVar + v] - r * delta * alpha));
        const double a = std::fabs(r);
        sumE[v] += a * a;
        if (a > maxE[v]) {
          maxE[v] = a;
          pointE[v] = i;
        }
      }
      if (dt[i] == 0.0) {
        for (size_t v = 0; v < nVar; ++v) CHECK(stageSol[i * nVar + v] == solutionOld[i * nVar + v]);
      }
    }
    INFO("explicit update, alpha " << alpha << ": " << worstStage);
    CHECK(worstStage <= kTolerance);
    for (size_t v = 0; v < nVar; ++v) {
      CHECK(RelDiff(stageNorms.sumSquares[v], sumE[v]) <= 1e-13);
      CHECK(stageNorms.maximum[v] == maxE[v]);
      CHECK(stageNorms.point[v] == pointE[v]);
    }
    CHECK(stageNorms.point[2] == planted);
  }
}

/*--- The data that the numerics of the centered schemes and of MSW read besides the primitives: the spectral radius,
 *    the pressure sensor (the one of MSW is another) and the undivided Laplacian, against the host code of the
 *    preprocessing. ---*/
void RunDissipationData(unsigned nDim, const char* scheme, bool lambda, bool sensor, bool laplacian, unsigned seed) {
  UnitQuadTestCase testCase;
  testCase.config_options = MakeConfig(nDim, "SUTHERLAND", scheme);
  testCase.InitConfig();
  testCase.InitGeometry();
  testCase.InitSolver();
  auto& geometry = *testCase.geometry;
  auto& config = *testCase.config;
  auto* solver = static_cast<CNSSolver*>(testCase.solver[FLOW_SOL]);
  auto* nodes = solver->GetNodes();
  const bool msw = (config.GetKind_Upwind_Flow() == UPWIND::MSW);

  const size_t nPoint = geometry.GetnPoint(), nPointDomain = geometry.GetnPointDomain();
  const size_t nVar = nDim + 2, nPrim = nDim + 9;
  std::mt19937 gen(seed);
  std::uniform_real_distribution<double> uni(0.0, 1.0);
  for (size_t iPoint = 0; iPoint < nPoint; ++iPoint) {
    const double rho = 0.8 + 0.4 * uni(gen);
    double ke = 0.0;
    for (size_t d = 0; d < nDim; ++d) {
      const double v = 0.5 * (uni(gen) - 0.5);
      nodes->SetSolution(iPoint, d + 1, rho * v);
      ke += 0.5 * rho * v * v;
    }
    nodes->SetSolution(iPoint, 0, rho);
    nodes->SetSolution(iPoint, nVar - 1, ke + rho * (1.5 + uni(gen)));
  }
  nodes->Set_OldSolution();
  const std::vector<double> solution(nodes->GetSolution().data(), nodes->GetSolution().data() + nPoint * nVar);

  /*--- Host: primitives, spectral radius, sensor and Laplacian of the preprocessing of the scheme. ---*/
  solver->Preprocessing(&geometry, testCase.solver, &config, MESH_0, NO_RK_ITER, RUNTIME_FLOW_SYS, false);

  const auto setup = solver->BuildDeviceFlowSetup(&config, testCase.solver);
  std::vector<uint8_t> physBoundary(nPoint);
  for (size_t i = 0; i < nPoint; ++i) physBoundary[i] = geometry.nodes->GetPhysicalBoundary(i);
  flow_gpu::CFlowStateDevice state(geometry.GetDevice(&config), setup, physBoundary, {}, {}, {});

  Dev<double> dSol(solution), dOld(solution), dPrim(nPoint * nPrim), dVel2(nPoint);
  CHECK(state.ComputePrimitives(dSol.ptr, dOld.ptr, dPrim.ptr, dVel2.ptr) == 0);

  double worstLambda = 0.0, worstSensor = 0.0, worstLaplacian = 0.0, largestSensor = 0.0;
  if (lambda) {
    state.ComputeSpectralRadius(dPrim.ptr);
    std::vector<double> lam(nPoint);
    REQUIRE(cudaMemcpy(lam.data(), state.Lambda(), nPoint * sizeof(double), cudaMemcpyDeviceToHost) == cudaSuccess);
    for (size_t i = 0; i < nPointDomain; ++i) worstLambda = std::max(worstLambda, RelDiff(lam[i], nodes->GetLambda(i)));
  }
  if (sensor) {
    state.ComputeSensor(dPrim.ptr, msw);
    std::vector<double> sens(nPoint);
    REQUIRE(cudaMemcpy(sens.data(), state.Sensor(), nPoint * sizeof(double), cudaMemcpyDeviceToHost) == cudaSuccess);
    for (size_t i = 0; i < nPointDomain; ++i) {
      worstSensor = std::max(worstSensor, RelDiff(sens[i], nodes->GetSensor(i)));
      largestSensor = std::max(largestSensor, nodes->GetSensor(i));
    }
    CHECK(largestSensor > 0.0);
  }
  if (laplacian) {
    state.ComputeLaplacian(dSol.ptr, dPrim.ptr);
    std::vector<double> lap(nPoint * nVar);
    REQUIRE(cudaMemcpy(lap.data(), state.Laplacian(), nPoint * nVar * sizeof(double), cudaMemcpyDeviceToHost) ==
            cudaSuccess);
    for (size_t i = 0; i < nPointDomain; ++i) {
      /*--- Relative to the largest entry of the point, the entries are differences and may cancel. ---*/
      double scale = 0.0;
      for (size_t v = 0; v < nVar; ++v) scale = std::max(scale, std::fabs(nodes->GetUndivided_Laplacian(i, v)));
      for (size_t v = 0; v < nVar; ++v) {
        worstLaplacian = std::max(worstLaplacian, std::fabs(lap[i * nVar + v] - nodes->GetUndivided_Laplacian(i, v)) /
                                                      std::max(scale, 1e-300));
      }
    }
  }
  INFO(scheme << " " << nDim << "D: spectral radius " << worstLambda << ", sensor " << worstSensor << ", Laplacian "
                << worstLaplacian);
  CHECK(worstLambda <= kTolerance);
  CHECK(worstSensor <= kTolerance);
  CHECK(worstLaplacian <= kTolerance);
}

/*--- The CFL adaption of the device against the rule of the CPU loop (CFLAdaptRule, the same function), which only
 *    multiplies and compares, so the CFL numbers are bit exact. Random CFL numbers around and between the limits,
 *    under-relaxation factors on and around the thresholds, with and without a turbulence model, twice in a row (the
 *    device holds the CFL numbers) and again after a write of the host. ---*/
void RunCFLAdaption(unsigned seed) {
  UnitQuadTestCase testCase;
  testCase.config_options = MakeConfig(3, "SUTHERLAND");
  testCase.InitConfig();
  testCase.InitGeometry();
  testCase.InitSolver();
  auto& geometry = *testCase.geometry;
  auto& config = *testCase.config;
  auto* solver = static_cast<CNSSolver*>(testCase.solver[FLOW_SOL]);

  const size_t nPoint = geometry.GetnPoint(), nPointDomain = geometry.GetnPointDomain();
  const auto setup = solver->BuildDeviceFlowSetup(&config, testCase.solver);
  std::vector<uint8_t> physBoundary(nPoint, 0);
  flow_gpu::CFlowStateDevice state(geometry.GetDevice(&config), setup, physBoundary, {}, {}, {});

  std::mt19937 gen(seed);
  std::uniform_real_distribution<double> uni(0.0, 1.0);
  const double cflMin = 1.3, cflMax = 97.0, factorDown = 0.7, factorUp = 1.17, turbReduction = 0.3;
  auto randomCFL = [&]() {
    const double r = uni(gen);
    if (r < 0.1) return cflMin;
    if (r < 0.2) return cflMax;
    return cflMin * 0.5 * std::pow(4.0 * cflMax / cflMin, uni(gen));
  };
  auto randomRelaxation = [&]() {
    const double values[] = {0.0, 0.05, std::nextafter(0.1, 0.0), 0.1, 0.5, std::nextafter(1.0, 0.0), 1.0, 1.0, 1.0};
    const double r = uni(gen);
    return (r < 0.9) ? values[static_cast<int>(r * 10.0)] : uni(gen);
  };

  /*--- Before any update the device under-relaxation is 1, as the one of the host. ---*/
  std::vector<double> relax0(nPoint);
  REQUIRE(cudaMemcpy(relax0.data(), state.UnderRelaxation(), nPoint * sizeof(double), cudaMemcpyDeviceToHost) ==
          cudaSuccess);
  CHECK(relax0 == std::vector<double>(nPoint, 1.0));

  size_t nDecrease = 0, nHold = 0, nIncrease = 0, nMin = 0, nMax = 0;

  for (int iCase = 0; iCase < 32; ++iCase) {
    const bool reduce = iCase & 1, canIncrease = iCase & 2, reset = iCase & 4, turbulent = iCase & 8;
    const double mgFactor = (iCase & 16) ? 0.25 : 1.0;
    const CFLAdaptRule<double> rule = {factorDown, factorUp, cflMin, cflMax, mgFactor, reduce, canIncrease, reset};

    std::vector<double> cfl(nPoint), relaxFlow(nPoint), relaxTurb(nPoint);
    for (size_t i = 0; i < nPoint; ++i) {
      cfl[i] = randomCFL();
      relaxFlow[i] = randomRelaxation();
      relaxTurb[i] = randomRelaxation();
    }
    REQUIRE(cudaMemcpy(state.UnderRelaxation(), relaxFlow.data(), nPoint * sizeof(double), cudaMemcpyHostToDevice) ==
            cudaSuccess);
    const double* dRelaxTurb = turbulent ? state.UploadTurbulenceRelaxation(relaxTurb.data()) : nullptr;
    Dev<double> dTurbCFL(std::vector<double>(nPoint, -1.0)), dTurbFlowCFL(std::vector<double>(nPoint, -1.0));

    std::vector<double> expected = cfl;
    auto adaptOnHost = [&](flow_gpu::CFLRange& range) {
      range = flow_gpu::CFLRange();
      for (size_t i = 0; i < nPointDomain; ++i) {
        const double relax = turbulent ? std::min(relaxFlow[i], relaxTurb[i]) : relaxFlow[i];
        const double before = expected[i];
        expected[i] = rule(before, relax);
        range.min = std::min(range.min, expected[i]);
        range.max = std::max(range.max, expected[i]);
        range.sum += expected[i];
        if (reset) continue;
        const bool down = relax < 0.1 || reduce, up = !down && relax >= 1.0 && canIncrease;
        nDecrease += down;
        nIncrease += up;
        nHold += !down && !up;
        const double factor = down ? factorDown : (up ? factorUp : 1.0);
        nMin += (before * factor <= cflMin);
        nMax += (before * factor >= cflMax);
      }
    };
    auto compare = [&](const flow_gpu::CFLRange& range, const flow_gpu::CFLRange& expRange) {
      std::vector<double> result(nPoint, -1.0);
      state.DownloadLocalCFL(result.data());
      for (size_t i = 0; i < nPoint; ++i) CHECK(result[i] == expected[i]);
      CHECK(range.min == expRange.min);
      CHECK(range.max == expRange.max);
      CHECK(RelDiff(range.sum, expRange.sum) <= 1e-13);  // the sum is in another order
    };

    INFO("case " << iCase);
    state.LocalCFLModifiedOnHost();
    flow_gpu::CFLRange expRange;

    /*--- Twice with the same host array: the second call starts from the device values. ---*/
    state.AdaptLocalCFL(cfl.data(), rule, dRelaxTurb, turbReduction, dTurbCFL.ptr, dTurbFlowCFL.ptr);
    adaptOnHost(expRange);
    const auto range = state.AdaptLocalCFL(cfl.data(), rule, dRelaxTurb, turbReduction, dTurbCFL.ptr,
                                           dTurbFlowCFL.ptr);
    adaptOnHost(expRange);
    compare(range, expRange);
    const auto turbCFL = dTurbCFL.Down(), turbFlowCFL = dTurbFlowCFL.Down();
    for (size_t i = 0; i < nPoint; ++i) {
      CHECK(turbCFL[i] == (i < nPointDomain ? expected[i] * turbReduction : -1.0));
      CHECK(turbFlowCFL[i] == (i < nPointDomain ? expected[i] : -1.0));
    }

    /*--- A write of the host after an adaption on the device, of the same values as before it. ---*/
    state.AdaptLocalCFL(cfl.data(), rule, dRelaxTurb, turbReduction, nullptr, nullptr);
    state.LocalCFLModifiedOnHost();
    expected = cfl;
    const auto again = state.AdaptLocalCFL(cfl.data(), rule, dRelaxTurb, turbReduction, nullptr, nullptr);
    adaptOnHost(expRange);
    compare(again, expRange);
  }
  CHECK(nDecrease > 0);
  CHECK(nHold > 0);
  CHECK(nIncrease > 0);
  CHECK(nMin > 0);
  CHECK(nMax > 0);
}

}  // namespace

TEST_CASE("Flow state on the GPU matches the CPU (3D, constant viscosity)", "[CUDA]") {
  RunStateComparison(3, "CONSTANT_VISCOSITY", 11);
}

TEST_CASE("Flow state on the GPU matches the CPU (3D, Sutherland)", "[CUDA]") {
  RunStateComparison(3, "SUTHERLAND", 12);
}

TEST_CASE("Flow state on the GPU matches the CPU (2D, Sutherland)", "[CUDA]") {
  RunStateComparison(2, "SUTHERLAND", 13);
}

TEST_CASE("Flow state on the GPU matches the CPU (2D, constant viscosity)", "[CUDA]") {
  RunStateComparison(2, "CONSTANT_VISCOSITY", 14);
}

TEST_CASE("Data of the JST family on the GPU matches the CPU", "[CUDA]") {
  for (const unsigned nDim : {2u, 3u}) {
    RunDissipationData(nDim, "JST", true, true, true, 21 + nDim);
    RunDissipationData(nDim, "JST_KE", true, true, false, 31 + nDim);
    RunDissipationData(nDim, "JST_MAT", false, true, true, 41 + nDim);
    RunDissipationData(nDim, "LAX-FRIEDRICH", true, false, false, 51 + nDim);
  }
}

TEST_CASE("Sensor of MSW on the GPU matches the CPU", "[CUDA]") {
  for (const unsigned nDim : {2u, 3u}) RunDissipationData(nDim, "MSW", false, true, false, 61 + nDim);
}

TEST_CASE("CFL adaption on the GPU matches the CPU rule", "[CUDA]") { RunCFLAdaption(71); }

#endif  // SU2_ENABLE_GEOMETRY_DEVICE
