/*!
 * \file flow_inc_gpu.cpp
 * \brief Tests of the device kernels of the density-based incompressible solver (CEdgeFluxDevice::ComputeInc and the
 *        incompressible regime of CFlowStateDevice) against the classes of the host: CIncEulerSolver/CIncNSSolver
 *        with their variables, fluid models and numerics (CUpwFDSInc_Flow, CCentJSTInc_Flow, CCentLaxInc_Flow, CAvgGradInc_Flow,
 *        CSourceIncBodyForce, CSourceBoussinesq).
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
#include <memory>
#include <random>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "catch.hpp"
#include "../UnitQuadTestCase.hpp"
#include "../../SU2_CFD/include/numerics/flow/convection/centered.hpp"
#include "../../SU2_CFD/include/numerics/flow/convection/fds.hpp"
#include "../../SU2_CFD/include/numerics/flow/flow_diffusion.hpp"
#include "../../SU2_CFD/include/numerics/flow/flow_sources.hpp"
#include "../../SU2_CFD/include/numerics_simd/device/computeEdgeFluxesGPU.hpp"
#include "../../SU2_CFD/include/numerics_simd/device/edge_view_host.hpp"
#include "../../SU2_CFD/include/solvers/CFlowStateDevice.hpp"
#include "../../SU2_CFD/include/solvers/CIncNSSolver.hpp"
#include "block_diff.hpp"

/*============================================================================================================
 * The kernels do what the host code does, with the same operations in the same order, so the results agree up to the
 * rounding that the host compiler (-O3 -march=native -ffast-math: FMAs, reciprocals, reassociation) and nvcc make
 * differently: kTolerance, relative to the largest entry of the block (row of the residual, block of the matrix) for
 * the edges, and to the value for the points. The order of the edges of the device (by color) differs from the one of
 * the host loop, which also only changes the rounding of the sums.
 *============================================================================================================*/

namespace {

constexpr double kTolerance = 1e-12;

template <class T>
struct Dev {
  T* ptr = nullptr;
  size_t n = 0;
  explicit Dev(size_t count) : n(count) {
    REQUIRE(cudaMalloc(&ptr, std::max<size_t>(n, 1) * sizeof(T)) == cudaSuccess);
  }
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

double MaxRelDiff(const std::vector<double>& a, const std::vector<double>& b) {
  REQUIRE(a.size() == b.size());
  double worst = 0.0;
  for (size_t k = 0; k < a.size(); ++k) {
    REQUIRE(std::isfinite(a[k]));
    REQUIRE(std::isfinite(b[k]));
    worst = std::max(worst, RelDiff(a[k], b[k]));
  }
  return worst;
}

/*--- Largest difference of blocks relative to the largest entry of the block. ---*/
double BlockRelDiff(const std::vector<double>& a, const std::vector<double>& b, size_t blockSize) {
  REQUIRE(a.size() == b.size());
  const auto diff = ef_device::CompareBlocks(a.data(), b.data(), a.size() / blockSize, blockSize);
  REQUIRE(diff.nNonFinite == 0);
  return diff.maxRelBlock;
}

/*--- The configuration of a case. ---*/
struct Case {
  unsigned nDim = 3;
  std::string solver = "INC_NAVIER_STOKES";
  std::string density = "CONSTANT";          // CONSTANT, BOUSSINESQ, VARIABLE
  std::string fluid = "CONSTANT_DENSITY";    // CONSTANT_DENSITY, INC_IDEAL_GAS, INC_IDEAL_GAS_POLY
  bool energy = true;
  std::string viscosity = "CONSTANT_VISCOSITY";
  std::string conductivity = "CONSTANT_PRANDTL";
  std::string turbConductivity = "CONSTANT_PRANDTL_TURB";
  std::string time = "EULER_IMPLICIT";
  bool muscl = true;
  std::string limiter = "VENKATAKRISHNAN";
  double kappa = 0.0;
  std::string conv = "FDS";                  // FDS, JST, LAX-FRIEDRICH, LD2
  std::string extra;

  std::string Config() const {
    std::string c = "SOLVER= " + solver + "\n";
    if (solver == "INC_RANS") c += "KIND_TURB_MODEL= SA\n";
    c += "INC_DENSITY_MODEL= " + density + "\nFLUID_MODEL= " + fluid + "\n";
    c += std::string("INC_ENERGY_EQUATION= ") + (energy ? "YES" : "NO") + "\n";
    c += "INC_DENSITY_INIT= 1.2\nINC_VELOCITY_INIT= (3.0, 1.0, 0.0)\nINC_TEMPERATURE_INIT= 310.0\n";
    c += "SPECIFIC_HEAT_CP= 1004.7\nMOLECULAR_WEIGHT= 28.96\nTEMPERATURE_LIMITS= (0.5, 3.0)\n";
    c += "CP_POLYCOEFFS= (1000.0, 0.1, 1e-5, 0.0, 0.0)\n";
    c += "MU_POLYCOEFFS= (1e-2, 4e-5, 1e-8, 0.0, 0.0)\n";
    c += "KT_POLYCOEFFS= (10.0, 0.05, 1e-5, 0.0, 0.0)\n";
    c += "VISCOSITY_MODEL= " + viscosity + "\nMU_CONSTANT= 0.02\n";
    c += "CONDUCTIVITY_MODEL= " + conductivity + "\nTHERMAL_CONDUCTIVITY_CONSTANT= 25.0\n";
    c += "TURBULENT_CONDUCTIVITY_MODEL= " + turbConductivity + "\n";
    c += "CONV_NUM_METHOD_FLOW= " + conv + "\n";
    c += "JST_SENSOR_COEFF= (0.5, 0.02)\nLAX_SENSOR_COEFF= 0.2\nCENTRAL_INC_JACOBIAN_FIX_FACTOR= 1.7\n";
    c += std::string("MUSCL_FLOW= ") + (muscl ? "YES" : "NO") + "\nSLOPE_LIMITER_FLOW= " + limiter + "\n";
    c += "MUSCL_KAPPA_FLOW= " + std::to_string(kappa) + "\n";
    c += "NUM_METHOD_GRAD= GREEN_GAUSS\n";
    if (conv == "FDS") c += "NUM_METHOD_GRAD_RECON= LEAST_SQUARES\n";
    c += "TIME_DISCRE_FLOW= " + time + "\n";
    c += "REF_ORIGIN_MOMENT_X=0.0\nREF_ORIGIN_MOMENT_Y=0.0\nREF_ORIGIN_MOMENT_Z=0.0\n";
    c += (solver == "INC_EULER") ? "MARKER_EULER= (y_minus)\n" : "MARKER_HEATFLUX= (y_minus, 0.0)\n";
    if (nDim == 3) {
      c += "MESH_FORMAT= BOX\nMARKER_SYM= (x_minus, z_minus)\n"
           "MARKER_FAR= (y_plus, z_plus, x_plus)\nMESH_BOX_SIZE= 7,6,5\nMESH_BOX_LENGTH= 2,1,1\n"
           "MESH_BOX_OFFSET= 0,0,0\n";
    } else {
      c += "MESH_FORMAT= RECTANGLE\nMARKER_SYM= (x_minus)\n"
           "MARKER_FAR= (x_plus, y_plus)\nMESH_BOX_SIZE= 17,11,1\nMESH_BOX_LENGTH= 2,1,1\nMESH_BOX_OFFSET= 0,0,0\n";
    }
    return c + extra;
  }
};

struct Problem {
  UnitQuadTestCase test;
  CGeometry* geometry = nullptr;
  CConfig* config = nullptr;
  CSolver* solver = nullptr;
  CVariable* nodes = nullptr;
  size_t nDim, nVar, nPrim, nPoint, nPointDomain, nEdge;

  explicit Problem(const Case& c) {
    test.config_options = c.Config();
    test.InitConfig();
    test.InitGeometry();
    test.InitSolver();
    geometry = test.geometry.get();
    config = test.config.get();
    solver = test.solver[FLOW_SOL];
    /*--- The integration scheme of the flow equations, as CSolver::Preprocessing callers set it. ---*/
    config->SetGlobalParam(config->GetKind_Solver(), RUNTIME_FLOW_SYS);
    nodes = solver->GetNodes();
    nDim = geometry->GetnDim();
    REQUIRE(nDim == c.nDim);
    nVar = nDim + 2;
    nPrim = nDim + 10;
    nPoint = geometry->GetnPoint();
    nPointDomain = geometry->GetnPointDomain();
    nEdge = geometry->GetnEdge();
    REQUIRE(solver->GetnPrimVar() == nPrim);
  }
};

/*--- The setup of the device kernels, with the values that the fluid model, the numerics and the solver get. ---*/
flow_gpu::Setup BuildSetup(const Problem& p) {
  const CConfig& config = *p.config;
  flow_gpu::Setup s;
  s.nDim = p.nDim;
  s.incompressible = true;
  s.viscous = config.GetViscous();
  s.turbulent = config.GetKind_Turb_Model() != TURB_MODEL::NONE;
  s.maxDeltaTime = config.GetMax_DeltaTime();

  auto& inc = s.inc;
  inc.energy = config.GetEnergy_Equation();
  inc.variableDensity = config.GetVariable_Density_Model();
  inc.bodyForce = config.GetBody_Force();
  inc.boussinesq = config.GetKind_DensityModel() == INC_DENSITYMODEL::BOUSSINESQ;
  for (size_t d = 0; d < p.nDim && inc.bodyForce; ++d) inc.bodyForceVector[d] = config.GetBody_Force_Vector()[d];
  inc.forceRef = config.GetForce_Ref();
  inc.densityFreeStream = config.GetDensity_FreeStreamND();
  inc.temperatureFreeStream = config.GetTemperature_FreeStreamND();
  inc.thermalExpansion = config.GetThermal_Expansion_CoeffND();

  auto& f = inc.fluid;
  using F = flow_gpu::IncFluidParams;
  switch (config.GetKind_FluidModel()) {
    case CONSTANT_DENSITY: f.model = F::CONSTANT_DENSITY; break;
    case INC_IDEAL_GAS: f.model = F::IDEAL_GAS; break;
    default: f.model = F::IDEAL_GAS_POLYNOMIAL; break;
  }
  f.density = config.GetDensity_FreeStreamND();
  f.cp = config.GetSpecific_Heat_CpND();
  f.stdRefTemp = STD_REF_TEMP / config.GetTemperature_Ref();
  f.gasConstant = config.GetGas_ConstantND();
  f.pressure = config.GetPressure_ThermodynamicND();
  f.temperatureMin = config.GetTemperatureLimits(0);
  f.temperatureMax = config.GetTemperatureLimits(1);
  for (int i = 0; i < F::N_POLY && f.model == F::IDEAL_GAS_POLYNOMIAL; ++i) f.cpCoeffs[i] = config.GetCp_PolyCoeffND(i);

  if (!s.viscous) return s;
  switch (config.GetKind_ViscosityModel()) {
    case VISCOSITYMODEL::CONSTANT:
      f.viscosity = F::CONSTANT_VISCOSITY;
      f.muConstant = config.GetMu_ConstantND(0);
      break;
    case VISCOSITYMODEL::SUTHERLAND:
      f.viscosity = F::SUTHERLAND;
      f.muRef = config.GetMu_RefND(0);
      f.tRef = config.GetMu_Temperature_RefND(0);
      f.sRef = config.GetMu_SND(0);
      break;
    default:
      f.viscosity = F::POLYNOMIAL_VISCOSITY;
      for (int i = 0; i < F::N_POLY; ++i) f.muCoeffs[i] = config.GetMu_PolyCoeffND(i);
      break;
  }
  const bool rans = config.GetKind_ConductivityModel_Turb() == CONDUCTIVITYMODEL_TURB::CONSTANT_PRANDTL;
  f.prandtlTurb = config.GetPrandtl_Turb(0);
  switch (config.GetKind_ConductivityModel()) {
    case CONDUCTIVITYMODEL::CONSTANT:
      f.conductivity = rans ? F::CONSTANT_CONDUCTIVITY_RANS : F::CONSTANT_CONDUCTIVITY;
      f.ktConstant = config.GetThermal_Conductivity_ConstantND(0);
      break;
    case CONDUCTIVITYMODEL::CONSTANT_PRANDTL:
      f.conductivity = rans ? F::CONSTANT_PRANDTL_RANS : F::CONSTANT_PRANDTL;
      f.prandtlLam = config.GetPrandtl_Lam(0);
      break;
    default:
      f.conductivity = rans ? F::POLYNOMIAL_CONDUCTIVITY_RANS : F::POLYNOMIAL_CONDUCTIVITY;
      for (int i = 0; i < F::N_POLY; ++i) f.ktCoeffs[i] = config.GetKt_PolyCoeffND(i);
      break;
  }
  return s;
}

std::vector<double> Copy(const su2activematrix& m) {
  return std::vector<double>(m.data(), m.data() + m.rows() * m.cols());
}
std::vector<double> Copy(const CSysVector<su2double>& v, size_t n) {
  std::vector<double> out(n);
  for (size_t k = 0; k < n; ++k) out[k] = v[k];
  return out;
}

/*--- Enthalpy (non-dimensional) of a temperature. ---*/
double Enthalpy(const flow_gpu::IncFluidParams& f, double t) {
  if (f.model != flow_gpu::IncFluidParams::IDEAL_GAS_POLYNOMIAL) return f.cp * (t - f.stdRefTemp);
  double h = f.cpCoeffs[0] * (t - f.stdRefTemp), ti = 1.0, tRefi = 1.0;
  for (int i = 1; i < flow_gpu::IncFluidParams::N_POLY; ++i) {
    ti *= t;
    tRefi *= f.stdRefTemp;
    h += f.cpCoeffs[i] * (ti * t - tRefi * f.stdRefTemp) / (i + 1);
  }
  return h;
}

/*--- A random solution (dynamic pressure, velocity, enthalpy), physical, then some points with a temperature out of
 *    the limits (below and above), the old solution is the physical one. ---*/
void RandomSolution(Problem& p, const flow_gpu::Setup& setup, std::mt19937& gen) {
  std::uniform_real_distribution<double> uni(0.0, 1.0);
  for (size_t i = 0; i < p.nPoint; ++i) {
    p.nodes->SetSolution(i, 0, 4.0 * (uni(gen) - 0.5));
    for (size_t d = 0; d < p.nDim; ++d) p.nodes->SetSolution(i, d + 1, 2.0 * (uni(gen) - 0.3));
    p.nodes->SetSolution(i, p.nDim + 1, Enthalpy(setup.inc.fluid, 0.8 + 0.6 * uni(gen)));
  }
  p.nodes->Set_OldSolution();
  for (size_t i = 5, k = 0; i < p.nPoint; i += p.nPoint / 7, ++k) {
    p.nodes->SetSolution(i, p.nDim + 1, Enthalpy(setup.inc.fluid, (k % 2 == 0) ? 0.2 : 4.0));
  }
}

/*============================================================================================================
 * Primitives, beta, pressure range, time step, sources, implicit system and update.
 *============================================================================================================*/

void RunState(const Case& c, unsigned seed) {
  Problem p(c);
  const size_t nDim = p.nDim, nVar = p.nVar, nPrim = p.nPrim, nPoint = p.nPoint, nPointDomain = p.nPointDomain;
  const auto setup = BuildSetup(p);
  std::mt19937 gen(seed);
  std::uniform_real_distribution<double> uni(0.0, 1.0);
  RandomSolution(p, setup, gen);

  std::vector<double> muT(nPoint, 0.0);
  if (setup.turbulent) {
    auto* turbNodes = p.test.solver[TURB_SOL]->GetNodes();
    for (size_t i = 0; i < nPoint; ++i) {
      muT[i] = 0.3 * uni(gen);
      turbNodes->SetmuT(i, muT[i]);
    }
  }

  const auto solution0 = Copy(p.nodes->GetSolution());
  const auto solutionOld = Copy(p.nodes->GetSolution_OldMatrix());
  const auto primitives0 = Copy(p.nodes->GetPrimitive());

  /*--- Host: primitives, beta and pressure range (the preprocessing of the output call). ---*/
  p.solver->Preprocessing(p.geometry, p.test.solver, p.config, MESH_0, NO_RK_ITER, RUNTIME_FLOW_SYS, true);
  const auto hostPrim = Copy(p.nodes->GetPrimitive());
  const auto hostSolution = Copy(p.nodes->GetSolution());
  std::vector<double> hostVel2(nPoint);
  for (size_t i = 0; i < nPoint; ++i) hostVel2[i] = p.nodes->GetVelocity2(i);
  REQUIRE(p.config->GetNonphysical_Points() > 0);

  /*--- A few points without volume (after the gradients of the host), which have no time step. The explicit update
   *    divides by the volume (as the CPU), so not there. ---*/
  const bool implicit = p.config->GetKind_TimeIntScheme() == EULER_IMPLICIT;
  if (implicit) {
    for (size_t i = 2; i < nPointDomain; i += nPointDomain / 3) p.geometry->nodes->SetVolume(i, 0.0);
  }

  /*--- Device. ---*/
  std::vector<uint8_t> physBoundary(nPoint, 0);
  flow_gpu::CFlowStateDevice state(p.geometry->GetDevice(p.config), setup, physBoundary, {}, {}, {});
  REQUIRE(state.GetNPrim() == nPrim);
  if (setup.turbulent) state.SetTurbulenceInputs(muT.data(), nullptr);

  Dev<double> dSol(solution0), dOld(solutionOld), dPrim(primitives0), dVel2(nPoint);
  CHECK(state.ComputePrimitives(dSol.ptr, dOld.ptr, dPrim.ptr, dVel2.ptr) == p.config->GetNonphysical_Points());

  const double maxVel2 = state.MaxVelocity2(dVel2.ptr);
  CHECK(RelDiff(std::max(1e-10, maxVel2), p.config->GetMax_Vel2()) <= kTolerance);
  state.SetBetaInc2(dPrim.ptr, std::max(4.1, p.config->GetBeta_Factor()) * std::max(1e-10, maxVel2));
  const auto range = state.ComputePressureRange(dPrim.ptr);
  CHECK(range.min == p.config->GetRangePressure(0));
  CHECK(range.max == p.config->GetRangePressure(1));

  const double worstPrim = MaxRelDiff(dPrim.Down(), hostPrim);
  const double worstSol = MaxRelDiff(dSol.Down(), hostSolution);
  const double worstVel2 = MaxRelDiff(dVel2.Down(), hostVel2);
  CHECK(worstPrim <= kTolerance);
  CHECK(worstSol <= kTolerance);
  CHECK(worstVel2 <= kTolerance);

  /*--- Time step, with a CFL number per point, some of them zero. ---*/
  for (size_t i = 0; i < nPoint; ++i) p.nodes->SetLocalCFL(i, (i % 7 == 3) ? 0.0 : 5.0 + 20.0 * uni(gen));
  p.solver->SetTime_Step(p.geometry, p.test.solver, p.config, MESH_0, 0);
  std::vector<double> hostDt(nPointDomain);
  for (size_t i = 0; i < nPointDomain; ++i) hostDt[i] = p.nodes->GetDelta_Time(i);
  const std::vector<double> cfl(p.nodes->GetLocalCFLData(), p.nodes->GetLocalCFLData() + nPoint);

  const auto dtRange = state.ComputeTimeStep(dSol.ptr, dPrim.ptr, cfl.data());
  std::vector<double> dt(nPoint);
  state.DownloadDeltaTime(dt.data(), nPointDomain);
  dt.resize(nPointDomain);
  const double worstDt = MaxRelDiff(dt, hostDt);
  CHECK(worstDt <= kTolerance);
  CHECK(RelDiff(dtRange.min, p.solver->GetMin_Delta_Time()) <= kTolerance);
  CHECK(RelDiff(dtRange.max, p.solver->GetMax_Delta_Time()) <= kTolerance);
  CHECK(std::count(dt.begin(), dt.end(), 0.0) > 0);

  /*--- Body force and Boussinesq sources, added to a residual. ---*/
  std::vector<double> residual(nPoint * nVar);
  for (auto& x : residual) x = uni(gen) - 0.5;
  for (size_t i = 0; i < nPoint; ++i)
    for (size_t v = 0; v < nVar; ++v) p.solver->LinSysRes(i, v) = residual[i * nVar + v];
  double worstSource = 0.0;
  if (setup.inc.bodyForce || setup.inc.boussinesq) {
    std::unique_ptr<CNumerics> source;
    if (setup.inc.bodyForce) {
      source.reset(new CSourceIncBodyForce(nDim, nVar, p.config));
    } else {
      source.reset(new CSourceBoussinesq(nDim, nVar, p.config));
    }
    std::vector<CNumerics*> numerics(MAX_TERMS * omp_get_max_threads(), nullptr);
    numerics[SOURCE_FIRST_TERM] = source.get();
    p.solver->Source_Residual(p.geometry, p.test.solver, numerics.data(), p.config, MESH_0);
    const auto expected = Copy(p.solver->LinSysRes, nPoint * nVar);
    CHECK(expected != residual);
    Dev<double> dRes(residual);
    state.AddSourceResidual(dSol.ptr, dPrim.ptr, dRes.ptr);
    worstSource = MaxRelDiff(dRes.Down(), expected);
    CHECK(worstSource <= kTolerance);
  }

  for (size_t k = 0; k < residual.size(); ++k) residual[k] = (uni(gen) - 0.5) * std::pow(10.0, 3.0 * uni(gen));
  size_t planted = nPointDomain / 2;
  while (dt[planted] == 0.0) ++planted;
  residual[planted * nVar + 1] = 1e9;  // a clear maximum
  double worstDiag = 0.0, worstSystem = 0.0, worstUpdate = 0.0, worstNorm = 0.0;

  auto compareNorms = [&](const flow_gpu::ResidualNorms& norms) {
    for (size_t v = 0; v < nVar; ++v) {
      /*--- The host does not report norms below EPS^2 (the energy row without energy equation). ---*/
      const double rms = std::max(std::sqrt(norms.sumSquares[v] / nPointDomain), EPS * EPS);
      worstNorm = std::max(worstNorm, RelDiff(rms, p.solver->GetRes_RMS(v)));
      worstNorm = std::max(worstNorm, RelDiff(std::max(norms.maximum[v], EPS * EPS), p.solver->GetRes_Max(v)));
      if (norms.maximum[v] > 0) CHECK(p.geometry->nodes->GetGlobalIndex(norms.point[v]) == p.solver->GetPoint_Max(v));
    }
    CHECK(worstNorm <= kTolerance);
  };

  /*--- Second pass with a truncation error of the multigrid, as on the coarse grids. ---*/
  std::vector<double> truncError(nPoint * nVar);
  for (auto& x : truncError) x = (uni(gen) - 0.5) * std::pow(10.0, 3.0 * uni(gen));
  Dev<double> dTrunc(truncError);

  for (const bool withTrunc : {false, true}) {
    for (size_t i = 0; i < nPoint; ++i) {
      for (size_t v = 0; v < nVar; ++v) {
        p.solver->LinSysRes(i, v) = residual[i * nVar + v];
        p.nodes->GetResTruncError(i)[v] = withTrunc ? truncError[i * nVar + v] : 0.0;
      }
    }
    double* trunc = withTrunc ? dTrunc.ptr : nullptr;

    if (implicit) {
      /*--- Vol/dt times the preconditioner added to the diagonal blocks (the identity where there is no time step). ---*/
      std::vector<su2mixedfloat> diagonal(nPoint * nVar * nVar);
      for (auto& x : diagonal) x = static_cast<su2mixedfloat>(uni(gen) - 0.5);
      p.solver->Jacobian.SetValZero();
      for (size_t i = 0; i < nPoint; ++i) {
        auto* block = p.solver->Jacobian.GetBlock(i, i);
        for (size_t k = 0; k < nVar * nVar; ++k) block[k] = diagonal[i * nVar * nVar + k];
      }
      p.solver->PrepareImplicitIteration(p.geometry, p.test.solver, p.config);

      Dev<su2mixedfloat> dDiag(diagonal);
      Dev<double> dRes(residual), dInc(std::vector<double>(nPoint * nVar, 7.0));
      const auto norms = state.PrepareImplicitSystem(dDiag.ptr, dRes.ptr, dInc.ptr, trunc, dPrim.ptr);

      const auto diagOut = dDiag.Down();
      std::vector<double> diag(diagOut.begin(), diagOut.begin() + nPointDomain * nVar * nVar), hostDiag(diag.size());
      for (size_t i = 0; i < nPointDomain; ++i) {
        const auto* block = p.solver->Jacobian.GetBlock(i, i);
        for (size_t k = 0; k < nVar * nVar; ++k) hostDiag[i * nVar * nVar + k] = block[k];
      }
      /*--- Each entry is compared relative to the largest one of the block (float blocks in mixed precision). ---*/
      worstDiag = BlockRelDiff(diag, hostDiag, nVar * nVar);
      CHECK(worstDiag <= (sizeof(su2mixedfloat) == sizeof(double) ? kTolerance : 1e-6));
      auto rhs = dRes.Down();
      const auto inc = dInc.Down();
      CHECK(std::all_of(inc.begin(), inc.end(), [](double x) { return x == 0.0; }));
      for (size_t k = nPointDomain * nVar; k < nPoint * nVar; ++k) CHECK(rhs[k] == 0.0);
      rhs.resize(nPointDomain * nVar);
      worstSystem = MaxRelDiff(rhs, Copy(p.solver->LinSysRes, nPointDomain * nVar));
      CHECK(worstSystem <= kTolerance);
      compareNorms(norms);

      /*--- Update of the solution (no under-relaxation). ---*/
      std::vector<double> increment(nPoint * nVar);
      for (auto& x : increment) x = 0.1 * (uni(gen) - 0.5);
      for (size_t i = 0; i < nPoint; ++i)
        for (size_t v = 0; v < nVar; ++v) p.solver->LinSysSol(i, v) = increment[i * nVar + v];
      p.solver->CompleteImplicitIteration(p.geometry, p.test.solver, p.config);
      Dev<double> dIncrement(increment);
      state.UpdateSolution(dSol.ptr, dOld.ptr, dIncrement.ptr);
      worstUpdate = MaxRelDiff(dSol.Down(), Copy(p.nodes->GetSolution()));
      CHECK(worstUpdate <= kTolerance);
    } else {
      /*--- Explicit update with the inverse preconditioner, the stages of the Runge-Kutta scheme of the host. The old
       *    solution is not modified, every stage starts from it. ---*/
      const bool rk = p.config->GetKind_TimeIntScheme() == RUNGE_KUTTA_EXPLICIT;
      const unsigned nStage = rk ? p.config->GetnRKStep() : 1;
      for (unsigned iStage = 0; iStage < nStage; ++iStage) {
        for (size_t i = 0; i < nPoint; ++i)
          for (size_t v = 0; v < nVar; ++v) p.solver->LinSysRes(i, v) = residual[i * nVar + v];
        if (rk) {
          p.solver->ExplicitRK_Iteration(p.geometry, p.test.solver, p.config, iStage);
        } else {
          p.solver->ExplicitEuler_Iteration(p.geometry, p.test.solver, p.config);
        }
        Dev<double> dRes(residual);
        const double alpha = rk ? p.config->Get_Alpha_RKStep(iStage) : 1.0;
        const auto norms = state.ExplicitUpdate(dSol.ptr, dOld.ptr, dRes.ptr, alpha, trunc, dPrim.ptr);
        CHECK(dRes.Down() == residual);
        /*--- The preconditioner adds terms that cancel: relative to the largest variable of the point. ---*/
        worstUpdate = std::max(worstUpdate, BlockRelDiff(dSol.Down(), Copy(p.nodes->GetSolution()), nVar));
        compareNorms(norms);
      }
      CHECK(worstUpdate <= kTolerance);
    }
  }

  std::cout << std::scientific << std::setprecision(2) << "Inc state " << c.nDim << "D " << c.fluid << " "
            << c.viscosity << " " << c.conductivity << " " << c.time << ": primitives " << worstPrim << ", solution "
            << worstSol << ", dt " << worstDt << ", sources " << worstSource << ", diagonal " << worstDiag << ", rhs "
            << worstSystem << ", update " << worstUpdate << ", norms " << worstNorm << std::endl;
}

/*============================================================================================================
 * Edges: CIncEulerSolver::Upwind_Residual (reconstruction, FDS, viscous terms, assembly) against the device kernel.
 *============================================================================================================*/

/*--- Access to the protected memory of the non-physical reconstructions. ---*/
struct CounterAccess : CFlowVariable {
  static auto Member() { return &CounterAccess::NonPhysicalEdgeCounter; }
};

void RunEdges(const Case& c, unsigned seed, bool coincidentPoints = false) {
  Problem p(c);
  const size_t nDim = p.nDim, nVar = p.nVar, nPoint = p.nPoint, nEdge = p.nEdge;
  CConfig& config = *p.config;
  const bool centered = config.GetKind_ConvNumScheme_Flow() == SPACE_CENTERED;
  const bool lax = centered && config.GetKind_Centered_Flow() == CENTERED::LAX;
  const bool ld2 = centered && config.GetKind_Centered_Flow() == CENTERED::LD2;
  const size_t nGrad = nDim + (centered ? 2 : 4), blk = nVar * nVar;
  std::mt19937 gen(seed);
  std::uniform_real_distribution<double> uni(0.0, 1.0), sgn(-1.0, 1.0);
  const bool implicit = config.GetKind_TimeIntScheme() == EULER_IMPLICIT;
  const bool viscous = config.GetViscous();
  auto* nodes = static_cast<CFlowVariable*>(p.nodes);

  /*--- Two points at the same position: no viscous Jacobian and no correction of the gradient on their edge. ---*/
  if (coincidentPoints) {
    const auto i = p.geometry->edges->GetNode(0, 0), j = p.geometry->edges->GetNode(0, 1);
    for (size_t d = 0; d < nDim; ++d) p.geometry->nodes->SetCoord(j, d, p.geometry->nodes->GetCoord(i, d));
  }

  /*--- Random states. ---*/
  auto& prim = const_cast<su2activematrix&>(nodes->GetPrimitive());
  for (size_t i = 0; i < nPoint; ++i) {
    prim(i, 0) = 50.0 * sgn(gen);
    for (size_t d = 0; d < nDim; ++d) prim(i, d + 1) = 3.0 * sgn(gen);
    prim(i, nDim + 1) = 0.5 + uni(gen);
    prim(i, nDim + 2) = 0.5 + uni(gen);
    prim(i, nDim + 3) = 4.0 * sgn(gen);
    prim(i, nDim + 4) = 10.0 + 50.0 * uni(gen);
    prim(i, nDim + 5) = 0.01 + 0.05 * uni(gen);
    prim(i, nDim + 6) = (config.GetKind_Turb_Model() != TURB_MODEL::NONE) ? 0.5 * uni(gen) : 0.0;
    prim(i, nDim + 7) = 0.1 + uni(gen);
    prim(i, nDim + 8) = 2.0 + 2.0 * uni(gen);
    prim(i, nDim + 9) = prim(i, nDim + 8);
  }
  /*--- Gradients large enough for some reconstructions of the temperature or density to be negative. ---*/
  auto fill = [&](CVectorOfMatrix& gradient) {
    for (size_t i = 0; i < nPoint; ++i)
      for (size_t v = 0; v < nGrad; ++v)
        for (size_t d = 0; d < nDim; ++d) gradient(i, v, d) = (v == 0 ? 100.0 : 4.0) * sgn(gen);
  };
  /*--- Not allocated for first order inviscid flow. ---*/
  const bool gradients = viscous || config.GetMUSCL_Flow();
  if (gradients) fill(nodes->GetGradient_Primitive());
  /*--- Spectral radius, sensor and undivided Laplacian of the centered schemes. ---*/
  if (centered) {
    for (size_t i = 0; i < nPoint; ++i) nodes->SetLambda(i, 1.0 + 20.0 * uni(gen));
    if (!lax) {
      auto& sensor = const_cast<su2activevector&>(nodes->GetSensor());
      auto& laplacian = const_cast<su2activematrix&>(nodes->GetUndivided_Laplacian());
      for (size_t i = 0; i < nPoint; ++i) {
        /*--- Sensors large enough to switch off the fourth order dissipation at some points. ---*/
        sensor(i) = 0.1 * uni(gen);
        for (size_t v = 0; v < nVar; ++v) laplacian(i, v) = 3.0 * sgn(gen);
      }
    }
  }
  if (config.GetMUSCL_Flow()) fill(nodes->GetGradient_Reconstruction());
  auto& limiter = nodes->GetLimiter_Primitive();
  const bool pointLimiter = config.GetMUSCL_Flow() && config.GetKind_SlopeLimit_Flow() != LIMITER::NONE &&
                            config.GetKind_SlopeLimit_Flow() != LIMITER::VAN_ALBADA_EDGE;
  if (pointLimiter) {
    for (size_t i = 0; i < nPoint; ++i)
      for (size_t v = 0; v < nGrad; ++v) limiter(i, v) = uni(gen);
  }
  auto& counter = nodes->*CounterAccess::Member();
  REQUIRE(counter.size() == nEdge);
  std::vector<int8_t> counter0(nEdge);
  for (size_t e = 0; e < nEdge; ++e) counter0[e] = counter(e) = (uni(gen) < 0.1) ? int8_t(1 + 20 * uni(gen)) : 0;
  config.SetMUSCLRampValue(0.8);

  /*--- Host. ---*/
  CUpwFDSInc_Flow convective(nDim, nVar, &config);
  CCentJSTInc_Flow jstNumerics(nDim, nVar, &config);
  CCentLaxInc_Flow laxNumerics(nDim, nVar, &config);
  CAvgGradInc_Flow diffusive(nDim, nVar, true, &config);
  std::vector<CNumerics*> numerics(MAX_TERMS * omp_get_max_threads(), nullptr);
  numerics[CONV_TERM] = &convective;
  if (centered) numerics[CONV_TERM] = lax ? static_cast<CNumerics*>(&laxNumerics) : &jstNumerics;
  numerics[VISC_TERM] = &diffusive;
  p.solver->LinSysRes.SetValZero();
  if (implicit) p.solver->Jacobian.SetValZero();  // not allocated for the explicit schemes
  if (centered) {
    p.solver->Centered_Residual(p.geometry, p.test.solver, numerics.data(), &config, MESH_0, 0);
  } else {
    p.solver->Upwind_Residual(p.geometry, p.test.solver, numerics.data(), &config, MESH_0);
  }
  const auto hostRes = Copy(p.solver->LinSysRes, nPoint * nVar);
  std::vector<int8_t> hostCounter(nEdge);
  for (size_t e = 0; e < nEdge; ++e) hostCounter[e] = counter(e);

  /*--- Device. ---*/
  ef::IncEdgeSetup setup;
  setup.nDim = nDim;
  setup.energy = config.GetEnergy_Equation();
  setup.variableDensity = config.GetVariable_Density_Model();
  setup.viscous = viscous;
  setup.correct = true;
  setup.muscl = config.GetMUSCL_Flow() && !centered;
  if (centered) {
    setup.scheme = lax ? ef::IncFluxScheme::LAX : ef::IncFluxScheme::JST;
    setup.ld2 = ld2;
    setup.kappa0 = config.GetKappa_1st_Flow();
    setup.kappa2 = config.GetKappa_2nd_Flow();
    setup.kappa4 = config.GetKappa_4th_Flow();
    setup.fixFactor = config.GetCent_Inc_Jac_Fix_Factor();
  }
  setup.umusclKappa = config.GetMUSCL_Kappa_Flow();
  setup.limiterType = config.GetKind_SlopeLimit_Flow();
  const double ramp = config.GetMUSCLRampValue() * config.GetNewtonKrylovRelaxation();

  ef::FlowView view;
  view.normal = ef::makeMatrixView(p.geometry->edges->GetNormal());
  view.coord = ef::makeMatrixView(p.geometry->nodes->GetCoord());
  view.primitives = ef::makeMatrixView(prim);
  if (setup.muscl) view.gradRecon = ef::makeMatrix3View(nodes->GetGradient_Reconstruction());
  if (gradients) view.gradPrim = ef::makeMatrix3View(nodes->GetGradient_Primitive());
  if (pointLimiter) view.limiter = ef::makeMatrixView(limiter);
  if (centered) {
    view.lambda = ef::makeVectorView(nodes->GetLambda());
    view.sensor = ef::makeVectorView(nodes->GetSensor());
    view.undivLaplacian = ef::makeMatrixView(nodes->GetUndivided_Laplacian());
    view.nNeighbor = p.geometry->nodes->GetnNeighbor().data();
  }
  std::vector<int8_t> devCounter = counter0;
  view.nonPhysCounter = devCounter.data();

  const unsigned long* node0 = p.geometry->edges->GetNodePtr(0);
  const unsigned long* node1 = p.geometry->edges->GetNodePtr(1);
  std::vector<uint32_t> edgeToLower(nEdge);
  for (size_t e = 0; e < nEdge; ++e) edgeToLower[e] = implicit ? p.solver->Jacobian.EdgeToLowerMap()[e] : e;
  ef_device::CEdgeFluxDevice device(nPoint, nEdge, node0, node1, edgeToLower.data(), {});
  REQUIRE(device.NumColors() > 3);

  /*--- Poisoned targets, to prove that the kernel clears them. ---*/
  Dev<double> dRes(std::vector<double>(nPoint * nVar, 7.0));
  Dev<su2mixedfloat> dDiag(std::vector<su2mixedfloat>(nPoint * blk, 7.0f));
  Dev<su2mixedfloat> dLower(std::vector<su2mixedfloat>(nEdge * blk, 7.0f));
  Dev<su2mixedfloat> dUpper(std::vector<su2mixedfloat>(nEdge * blk, 7.0f));
  ef_device::AssemblyTargets targets{dRes.ptr, dDiag.ptr, dLower.ptr, dUpper.ptr, nEdge, nEdge};
  std::vector<double> massFlux(nEdge, 0.0);
  REQUIRE(device.ComputeInc(setup, implicit, ramp, ef::FlowView(), view, targets, ef_device::ClearMode::ALL,
                            massFlux.data()));

  const double worstRes = BlockRelDiff(dRes.Down(), hostRes, nVar);
  CHECK(worstRes <= kTolerance);
  CHECK(devCounter == hostCounter);
  if (setup.muscl && setup.energy) {
    const auto nBad = std::count_if(hostCounter.begin(), hostCounter.end(), [](int8_t x) { return x > 0; });
    CHECK(nBad > static_cast<long>(nEdge / 100));
    CHECK(nBad < static_cast<long>(nEdge));
  } else {
    CHECK(devCounter == counter0);
  }

  /*--- The density flux of the edges is the convective one (of the states of the points in first order). ---*/
  double worstMass = 0.0;
  if (!setup.muscl && !centered) {
    std::vector<double> expected(nEdge);
    for (size_t e = 0; e < nEdge; ++e) {
      convective.SetNormal(p.geometry->edges->GetNormal(e));
      convective.SetPrimitive(prim[node0[e]], prim[node1[e]]);
      expected[e] = convective.ComputeResidual(&config)[0];
    }
    worstMass = MaxRelDiff(massFlux, expected);
    CHECK(worstMass <= kTolerance);
  }

  double worstDiag = 0.0, worstOff = 0.0;
  if (implicit) {
    auto toDouble = [](const std::vector<su2mixedfloat>& x) { return std::vector<double>(x.begin(), x.end()); };
    const auto diag = toDouble(dDiag.Down()), lower = toDouble(dLower.Down()), upper = toDouble(dUpper.Down());
    std::vector<double> hostDiag(diag.size()), hostLower(lower.size()), hostUpper(upper.size());
    for (size_t i = 0; i < nPoint; ++i) {
      const auto* block = p.solver->Jacobian.GetBlock(i, i);
      for (size_t k = 0; k < blk; ++k) hostDiag[i * blk + k] = block[k];
    }
    for (size_t e = 0; e < nEdge; ++e) {
      const auto* u = p.solver->Jacobian.GetBlock(node0[e], node1[e]);
      const auto* l = p.solver->Jacobian.GetBlock(node1[e], node0[e]);
      for (size_t k = 0; k < blk; ++k) {
        hostUpper[e * blk + k] = u[k];
        hostLower[edgeToLower[e] * blk + k] = l[k];
      }
    }
    worstDiag = BlockRelDiff(diag, hostDiag, blk);
    worstOff = std::max(BlockRelDiff(lower, hostLower, blk), BlockRelDiff(upper, hostUpper, blk));
    const double tol = sizeof(su2mixedfloat) == sizeof(double) ? kTolerance : 1e-5;
    CHECK(worstDiag <= tol);
    CHECK(worstOff <= tol);
  }

  std::cout << std::scientific << std::setprecision(2) << "Inc edges " << c.conv << " " << c.nDim << "D " << c.solver << " "
            << c.density << " energy " << c.energy << " muscl " << c.muscl << " " << c.limiter << " " << c.time
            << ": residual " << worstRes << ", diagonal " << worstDiag << ", off diagonal " << worstOff
            << ", mass flux " << worstMass << std::endl;
}

void RunAllEdges(unsigned nDim) {
  Case c;
  c.nDim = nDim;

  /*--- Inviscid (the host only supports constant density without energy). ---*/
  c.solver = "INC_EULER";
  c.energy = false;
  RunEdges(c, 1);
  c.muscl = false;
  c.time = "EULER_EXPLICIT";
  RunEdges(c, 2);

  /*--- Constant density with energy: point limiter, none with kappa, first order. ---*/
  c = Case();
  c.nDim = nDim;
  RunEdges(c, 3);
  c.limiter = "NONE";
  c.kappa = 0.33;
  RunEdges(c, 4);
  c.muscl = false;
  RunEdges(c, 5);
  c.time = "EULER_EXPLICIT";
  RunEdges(c, 6);

  /*--- Variable density, van Albada. ---*/
  c = Case();
  c.nDim = nDim;
  c.density = "VARIABLE";
  c.fluid = "INC_IDEAL_GAS";
  c.limiter = "VAN_ALBADA_EDGE";
  RunEdges(c, 7);

  /*--- Laminar, without and with energy. ---*/
  c = Case();
  c.nDim = nDim;
  c.energy = false;
  RunEdges(c, 8);
  c.energy = true;
  c.muscl = false;
  RunEdges(c, 9, true);

  /*--- Turbulent, variable density, implicit and explicit. ---*/
  c = Case();
  c.nDim = nDim;
  c.solver = "INC_RANS";
  c.density = "VARIABLE";
  c.fluid = "INC_IDEAL_GAS";
  RunEdges(c, 10);
  c.time = "RUNGE-KUTTA_EXPLICIT";
  c.limiter = "VAN_ALBADA_EDGE";
  RunEdges(c, 11);
}

/*--- The centered schemes: without energy (inviscid), laminar, with variable density (not LD2) and turbulent. ---*/
void RunCenteredEdges(unsigned nDim, const std::string& conv) {
  Case c;
  c.nDim = nDim;
  c.conv = conv;
  c.muscl = false;
  const bool ld2 = conv == "LD2";

  /*--- Inviscid, the CPU has no gradients for LD2 there. ---*/
  if (!ld2) {
    c.solver = "INC_EULER";
    c.energy = false;
    RunEdges(c, 51);
    c.time = "EULER_EXPLICIT";
    RunEdges(c, 52);
  }

  c = Case();
  c.nDim = nDim;
  c.conv = conv;
  c.muscl = false;
  RunEdges(c, 53);
  c.energy = false;
  RunEdges(c, 54, true);

  if (ld2) return;
  c.energy = true;
  c.solver = "INC_RANS";
  c.density = "VARIABLE";
  c.fluid = "INC_IDEAL_GAS";
  RunEdges(c, 55);
  c.time = "RUNGE-KUTTA_EXPLICIT";
  RunEdges(c, 56);
}

/*============================================================================================================
 * Spectral radius, density sensor and undivided Laplacian of the centered schemes.
 *============================================================================================================*/

void RunCenteredData(const Case& c, unsigned seed) {
  Problem p(c);
  const size_t nDim = p.nDim, nVar = p.nVar, nPoint = p.nPoint, nPointDomain = p.nPointDomain;
  const auto setup = BuildSetup(p);
  std::mt19937 gen(seed);
  std::uniform_real_distribution<double> uni(0.0, 1.0);
  RandomSolution(p, setup, gen);
  p.solver->Preprocessing(p.geometry, p.test.solver, p.config, MESH_0, NO_RK_ITER, RUNTIME_FLOW_SYS, true);

  /*--- The spectral radius uses the beta of the last evaluation, give it one that the preprocessing will replace. ---*/
  auto& prim = const_cast<su2activematrix&>(p.nodes->GetPrimitive());
  for (size_t i = 0; i < nPoint; ++i) prim(i, nDim + 4) = 5.0 + 20.0 * uni(gen);
  const auto primBefore = Copy(prim);

  std::vector<uint8_t> physBoundary(nPoint);
  for (size_t i = 0; i < nPoint; ++i) physBoundary[i] = p.geometry->nodes->GetPhysicalBoundary(i);
  flow_gpu::CFlowStateDevice state(p.geometry->GetDevice(p.config), setup, physBoundary, {}, {}, {});

  p.solver->Preprocessing(p.geometry, p.test.solver, p.config, MESH_0, NO_RK_ITER, RUNTIME_FLOW_SYS, false);

  Dev<double> dSol(Copy(p.nodes->GetSolution())), dPrim(primBefore);
  state.ComputeSpectralRadius(dPrim.ptr);
  auto download = [&](const double* ptr, size_t n) {
    std::vector<double> host(n);
    REQUIRE(cudaMemcpy(host.data(), ptr, n * sizeof(double), cudaMemcpyDeviceToHost) == cudaSuccess);
    return host;
  };
  std::vector<double> lambda(nPointDomain), sensor(nPointDomain), laplacian(nPointDomain * nVar);
  for (size_t i = 0; i < nPointDomain; ++i) lambda[i] = p.nodes->GetLambda()(i);
  const double worstLambda = MaxRelDiff(download(state.Lambda(), nPointDomain), lambda);
  CHECK(worstLambda <= kTolerance);

  double worstSensor = 0.0, worstLaplacian = 0.0;
  if (p.config->GetKind_Centered_Flow() != CENTERED::LAX) {
    /*--- The primitives of the second evaluation (same density). ---*/
    Dev<double> dNew(Copy(p.nodes->GetPrimitive()));
    state.ComputeSensorAndLaplacian(dSol.ptr, dNew.ptr);
    for (size_t i = 0; i < nPointDomain; ++i) {
      sensor[i] = p.nodes->GetSensor()(i);
      for (size_t v = 0; v < nVar; ++v) laplacian[i * nVar + v] = p.nodes->GetUndivided_Laplacian()(i, v);
    }
    const auto devSensor = download(state.Sensor(), nPointDomain);
    if (setup.inc.variableDensity) {
      worstSensor = MaxRelDiff(devSensor, sensor);
      CHECK(*std::max_element(sensor.begin(), sensor.end()) > 0.0);
    } else {
      /*--- Constant density: no second order dissipation. ---*/
      CHECK(devSensor == std::vector<double>(nPointDomain, 0.0));
      CHECK(sensor == devSensor);
    }
    worstLaplacian = MaxRelDiff(download(state.Laplacian(), nPointDomain * nVar), laplacian);
    CHECK(worstSensor <= kTolerance);
    CHECK(worstLaplacian <= kTolerance);
  }

  std::cout << std::scientific << std::setprecision(2) << "Inc centered data " << c.conv << " " << c.nDim << "D "
            << c.density << ": spectral radius " << worstLambda << ", sensor " << worstSensor << ", Laplacian "
            << worstLaplacian << std::endl;
}

}  // namespace

TEST_CASE("Incompressible JST, Lax-Friedrich and LD2 fluxes on the GPU match the CPU", "[CUDA]") {
  for (const unsigned nDim : {2u, 3u}) {
    for (const auto* conv : {"JST", "LAX-FRIEDRICH", "LD2"}) RunCenteredEdges(nDim, conv);
  }
}

TEST_CASE("Data of the incompressible centered schemes on the GPU matches the CPU", "[CUDA]") {
  for (const unsigned nDim : {2u, 3u}) {
    Case c;
    c.nDim = nDim;
    c.muscl = false;
    c.conv = "JST";
    RunCenteredData(c, 61);
    c.conv = "LAX-FRIEDRICH";
    RunCenteredData(c, 62);
    c.conv = "JST";
    c.density = "VARIABLE";
    c.fluid = "INC_IDEAL_GAS";
    RunCenteredData(c, 63);
  }
}

TEST_CASE("Incompressible edge fluxes on the GPU match the CPU (3D)", "[CUDA]") { RunAllEdges(3); }

TEST_CASE("Incompressible edge fluxes on the GPU match the CPU (2D)", "[CUDA]") { RunAllEdges(2); }

TEST_CASE("Incompressible flow state on the GPU matches the CPU (constant density)", "[CUDA]") {
  for (const unsigned nDim : {2u, 3u}) {
    Case c;
    c.nDim = nDim;
    c.solver = "INC_EULER";
    c.energy = false;
    RunState(c, 21);

    c = Case();
    c.nDim = nDim;
    c.extra = "BODY_FORCE= YES\nBODY_FORCE_VECTOR= (0.5, -9.81, 0.3)\n";
    RunState(c, 22);

    c.density = "BOUSSINESQ";
    c.conductivity = "CONSTANT_CONDUCTIVITY";
    c.turbConductivity = "NONE";
    c.extra = "";
    RunState(c, 23);
  }
}

TEST_CASE("Incompressible flow state on the GPU matches the CPU (variable density)", "[CUDA]") {
  for (const unsigned nDim : {2u, 3u}) {
    Case c;
    c.nDim = nDim;
    c.density = "VARIABLE";
    c.fluid = "INC_IDEAL_GAS";
    c.viscosity = "SUTHERLAND";
    c.extra = "BODY_FORCE= YES\nBODY_FORCE_VECTOR= (0.5, -9.81, 0.3)\n";
    RunState(c, 31);

    c.solver = "INC_RANS";
    c.extra = "";
    RunState(c, 32);
    c.conductivity = "CONSTANT_CONDUCTIVITY";
    RunState(c, 33);

    c.fluid = "INC_IDEAL_GAS_POLY";
    c.viscosity = "POLYNOMIAL_VISCOSITY";
    c.conductivity = "POLYNOMIAL_CONDUCTIVITY";
    RunState(c, 34);
    c.solver = "INC_NAVIER_STOKES";
    c.turbConductivity = "NONE";
    RunState(c, 35);
  }
}

TEST_CASE("Incompressible explicit update on the GPU matches the CPU", "[CUDA]") {
  for (const unsigned nDim : {2u, 3u}) {
    Case c;
    c.nDim = nDim;
    c.time = "EULER_EXPLICIT";
    RunState(c, 41);
    c.energy = false;
    c.solver = "INC_EULER";
    RunState(c, 42);
    c = Case();
    c.nDim = nDim;
    c.density = "VARIABLE";
    c.fluid = "INC_IDEAL_GAS";
    c.time = "RUNGE-KUTTA_EXPLICIT";
    RunState(c, 43);
  }
}

#endif  // SU2_ENABLE_GEOMETRY_DEVICE
