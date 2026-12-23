/*!
 * \file des_gpu.cpp
 * \brief Tests of the device kernels of hybrid RANS/LES (the vortex tilting, length scale and LES mode of CTurbSADevice)
 *        and of the low dissipation Roe schemes (the coefficient and the Ducros sensor of CFlowStateDevice) against the
 *        code of the CPU solvers.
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
#include "../../SU2_CFD/include/solvers/CTurbSADevice.hpp"
#include "../../SU2_CFD/include/variables/CNSVariable.hpp"

namespace {

/*--- The host is compiled with -ffast-math and the device with fused multiply-adds: round-off differences. ---*/
constexpr double kTolerance = 1e-12;

struct Dev {
  double* ptr = nullptr;
  size_t n = 0;
  explicit Dev(const std::vector<double>& host) : n(host.size()) {
    REQUIRE(cudaMalloc(&ptr, std::max<size_t>(n, 1) * sizeof(double)) == cudaSuccess);
    REQUIRE(cudaMemcpy(ptr, host.data(), n * sizeof(double), cudaMemcpyHostToDevice) == cudaSuccess);
  }
  ~Dev() { cudaFree(ptr); }
  Dev(const Dev&) = delete;
};

std::vector<double> Download(const double* ptr, size_t n) {
  std::vector<double> host(n);
  REQUIRE(cudaMemcpy(host.data(), ptr, n * sizeof(double), cudaMemcpyDeviceToHost) == cudaSuccess);
  return host;
}

/*--- Not a number and infinity by the bits: the tests are compiled with -ffast-math, which may remove std::isnan. ---*/
int Class(double x) {
  uint64_t bits;
  std::memcpy(&bits, &x, sizeof(x));
  if ((bits & 0x7ff0000000000000ULL) != 0x7ff0000000000000ULL) return 0;
  if (bits & 0x000fffffffffffffULL) return 1;
  return (bits >> 63) ? 3 : 2;
}

/*--- Largest difference of the finite values relative to the largest one; the others must be of the same kind. ---*/
double Difference(const std::vector<double>& device, const std::vector<double>& host, size_t* nonFinite = nullptr) {
  REQUIRE(device.size() == host.size());
  double diff = 0.0, scale = 1e-300;
  size_t mismatch = 0, nNonFinite = 0, first = 0;
  for (size_t k = 0; k < host.size(); ++k) {
    if (Class(device[k]) != Class(host[k])) {
      if (mismatch++ == 0) first = k;
      continue;
    }
    if (Class(host[k]) != 0) {
      ++nNonFinite;
      continue;
    }
    diff = std::max(diff, std::fabs(device[k] - host[k]));
    scale = std::max(scale, std::fabs(host[k]));
  }
  if (mismatch) {
    std::cout << mismatch << " values differ in kind, first " << first << ": device " << device[first] << " host "
              << host[first] << std::endl;
  }
  CHECK(mismatch == 0);
  if (nonFinite) *nonFinite = nNonFinite;
  return diff / scale;
}

std::string BoxMesh(unsigned nDim) {
  std::string c = "REF_ORIGIN_MOMENT_X=0.0\nREF_ORIGIN_MOMENT_Y=0.0\nREF_ORIGIN_MOMENT_Z=0.0\n";
  if (nDim == 3) {
    c += "MESH_FORMAT= BOX\nMARKER_HEATFLUX= (y_minus, 0.0)\nMARKER_SYM= (x_minus, z_minus)\n"
         "MARKER_FAR= (y_plus, z_plus, x_plus)\nMESH_BOX_SIZE= 9,7,6\nMESH_BOX_LENGTH= 2,1,0.4\nMESH_BOX_OFFSET= 0,0,0\n";
  } else {
    c += "MESH_FORMAT= RECTANGLE\nMARKER_HEATFLUX= (y_minus, 0.0)\nMARKER_SYM= (x_minus)\nMARKER_FAR= (x_plus, y_plus)\n"
         "MESH_BOX_SIZE= 21,13,1\nMESH_BOX_LENGTH= 2,0.6,1\nMESH_BOX_OFFSET= 0,0,0\n";
  }
  return c;
}

/*--- The states of a point that the formulas treat differently. ---*/
enum class Kind { GENERIC, ZERO_GRADIENT, PURE_STRAIN, SHEAR, SPANWISE_ONLY };

/*--- Gradient of the velocity of every point, the vorticity and the strain rate that go with it. ---*/
void FillFlowGradients(CGeometry& geometry, CFlowVariable* nodes, std::mt19937& gen, bool nearShear = false) {
  std::uniform_real_distribution<double> uni(-1.0, 1.0);
  const size_t nPoint = geometry.GetnPoint(), nDim = geometry.GetnDim();
  auto& gradient = nodes->GetGradient_Primitive();
  for (size_t i = 0; i < nPoint; ++i) {
    const auto kind = nearShear ? Kind::GENERIC : static_cast<Kind>(i % 5);
    /*--- Large and small gradients: the shielding function between 0 and 1. ---*/
    const double scale = std::pow(10.0, 1.5 * uni(gen));
    double g[3][3] = {};
    for (size_t a = 0; a < nDim; ++a)
      for (size_t b = 0; b < nDim; ++b) g[a][b] = scale * uni(gen);
    if (kind == Kind::ZERO_GRADIENT)
      for (auto& row : g)
        for (auto& x : row) x = 0.0;
    if (kind == Kind::PURE_STRAIN)
      for (size_t a = 0; a < nDim; ++a)
        for (size_t b = a + 1; b < nDim; ++b) g[b][a] = g[a][b];
    if (kind == Kind::SHEAR)
      for (size_t a = 0; a < nDim; ++a)
        for (size_t b = 0; b < nDim; ++b) g[a][b] = (a == 0 && b == 1) ? scale : 0.0;
    /*--- A strained shear layer with a small disturbance: the vortex tilting (its denominator has only the diagonal of
     *    the strain rate) is in the range where the delta of EDDES depends on it, and the shielding function is one
     *    away from the wall. ---*/
    if (nearShear) {
      for (size_t a = 0; a < nDim; ++a)
        for (size_t b = 0; b < nDim; ++b) g[a][b] = 100.0 * ((a == 0 && b == 1) + 0.5 * ((a == 0 && b == 0) - (a == 1 && b == 1)) + 0.1 * uni(gen));
    }
    for (size_t a = 0; a < nDim; ++a)
      for (size_t b = 0; b < nDim; ++b) gradient(i, a + 1, b) = g[a][b];

    auto* w = nodes->GetVorticity(i);
    w[0] = 0.0;
    w[1] = 0.0;
    w[2] = g[1][0] - g[0][1];
    if (nDim == 3) {
      w[0] = g[2][1] - g[1][2];
      w[1] = -(g[2][0] - g[0][2]);
    }
    double s = 0.0;
    for (size_t a = 0; a < nDim; ++a) s += std::pow(g[a][a], 2);
    s += 2.0 * std::pow(0.5 * (g[0][1] + g[1][0]), 2);
    if (nDim == 3) s += 2.0 * std::pow(0.5 * (g[0][2] + g[2][0]), 2) + 2.0 * std::pow(0.5 * (g[1][2] + g[2][1]), 2);
    nodes->GetStrainMag()(i) = std::sqrt(2.0 * s);
  }
}

/*--- Wall distances: zero on some points, else from much smaller to much larger than the cells. ---*/
void FillGeometry(CGeometry& geometry, CConfig& config, std::mt19937& gen) {
  std::uniform_real_distribution<double> uni(0.0, 1.0);
  geometry.SetMaxLength(&config);
  for (size_t i = 0; i < geometry.GetnPoint(); ++i) {
    geometry.nodes->SetWall_Distance(i, (i % 11 == 0) ? 0.0 : std::pow(10.0, -2.5 + 3.0 * uni(gen)));
  }
}

struct DESCase {
  unsigned nDim = 2;
  std::string model = "SA_DES";
  double filterWidth = -1.0;
  bool enforce = false;
  bool incompressible = false;
  bool nearShear = false;
};

void RunDES(const DESCase& c, unsigned seed) {
  UnitQuadTestCase testCase;
  testCase.config_options = BoxMesh(c.nDim);
  testCase.config_options += c.incompressible
                                 ? "SOLVER= INC_RANS\nVISCOSITY_MODEL= CONSTANT_VISCOSITY\nMU_CONSTANT= 0.02\n"
                                   "INC_DENSITY_INIT= 1.2\nINC_VELOCITY_INIT= (3.0, 1.0, 0.0)\n"
                                 : "SOLVER= RANS\nINIT_OPTION= TD_CONDITIONS\nMACH_NUMBER= 0.5\n";
  testCase.config_options += "KIND_TURB_MODEL= SA\nHYBRID_RANSLES= " + c.model + "\nDES_CONST= 0.61\n";
  if (c.filterWidth > 0) testCase.config_options += "LES_FILTER_WIDTH= " + std::to_string(c.filterWidth) + "\n";
  if (c.enforce) testCase.config_options += "ENFORCE_LES= YES\n";
  testCase.InitConfig();
  testCase.InitGeometry();
  auto& geometry = *testCase.geometry;
  auto& config = *testCase.config;
  std::mt19937 gen(seed);
  FillGeometry(geometry, config, gen);
  testCase.InitSolver();
  auto** solvers = testCase.solver;
  auto* flowNodes = static_cast<CFlowVariable*>(solvers[FLOW_SOL]->GetNodes());
  auto* turbNodes = solvers[TURB_SOL]->GetNodes();
  const size_t nPoint = geometry.GetnPoint(), nPointDomain = geometry.GetnPointDomain(), nDim = c.nDim;
  const size_t nEdge = geometry.GetnEdge();

  std::uniform_real_distribution<double> uni(0.0, 1.0);
  config.SetGlobalParam(config.GetKind_Solver(), RUNTIME_FLOW_SYS);
  solvers[FLOW_SOL]->Preprocessing(&geometry, solvers, &config, MESH_0, NO_RK_ITER, RUNTIME_FLOW_SYS, true);
  FillFlowGradients(geometry, flowNodes, gen, c.nearShear);
  auto* primitives = const_cast<double*>(flowNodes->GetPrimitive().data());
  const size_t nPrim = flowNodes->GetPrimitive().cols();
  const size_t iDensity = nDim + 2;
  const size_t iViscosity = nDim + 5; /* Both regimes, see CIndices. */
  std::vector<double> muT(nPoint), nuTilde(nPoint);
  for (size_t i = 0; i < nPoint; ++i) {
    const double density = 0.8 + 0.4 * uni(gen);
    primitives[i * nPrim + iDensity] = density;
    primitives[i * nPrim + iViscosity] = 1e-4 * (1.0 + uni(gen));
    /*--- The compressible density is that of the solution. ---*/
    if (!c.incompressible) solvers[FLOW_SOL]->GetNodes()->SetSolution(i, 0, density);
    REQUIRE(flowNodes->GetDensity(i) == density);
    REQUIRE(flowNodes->GetLaminarViscosity(i) == primitives[i * nPrim + iViscosity]);
    /*--- Zero eddy viscosity on some points, as on the walls. ---*/
    muT[i] = (i % 7 == 0) ? 0.0 : std::pow(10.0, -5.0 + 3.0 * uni(gen));
    if (c.nearShear) muT[i] = 1e-4 * (1.0 + uni(gen));
    turbNodes->SetmuT(i, muT[i]);
    nuTilde[i] = muT[i];
    turbNodes->SetSolution(i, 0, nuTilde[i]);
  }

  /*--- The CPU: vortex tilting and length scale in CTurbSASolver::Preprocessing. ---*/
  config.SetGlobalParam(config.GetKind_Solver(), RUNTIME_TURB_SYS);
  solvers[TURB_SOL]->Preprocessing(&geometry, solvers, &config, MESH_0, NO_RK_ITER, RUNTIME_TURB_SYS, false);
  std::vector<double> hostLength(nPoint), hostMode(nPoint), hostTilting(nPoint);
  for (size_t i = 0; i < nPoint; ++i) {
    hostLength[i] = turbNodes->GetDES_LengthScale(i);
    hostMode[i] = turbNodes->GetLES_Mode(i);
  }

  /*--- The device. ---*/
  std::vector<uint32_t> toLower(nEdge);
  std::iota(toLower.begin(), toLower.end(), 0u);
  std::vector<double> wall(nPoint), rough(nPoint), maxLength(nPoint);
  for (size_t i = 0; i < nPoint; ++i) {
    wall[i] = geometry.nodes->GetWall_Distance(i);
    maxLength[i] = geometry.nodes->GetMaxLength(i);
    rough[i] = 0.01 * uni(gen);
  }
  sa_gpu::Setup setup;
  setup.nDim = nDim;
  setup.incompressible = c.incompressible;
  setup.sa = sgpu::SAEdgeParams::FromConfig(config);
  sa_gpu::CTurbSADevice device(geometry.GetDevice(&config), setup, nEdge, geometry.edges->GetNodePtr(0),
                               geometry.edges->GetNodePtr(1), toLower.data(), {}, wall.data(), rough.data(), true);
  sa_des::Params par;
  par.kind = config.GetKind_HybridRANSLES();
  par.constDES = config.GetConst_DES();
  par.filterWidth = config.GetLES_FilterWidth();
  par.enforceLES = config.GetEnforceLES();
  REQUIRE(par.kind != NO_HYBRIDRANSLES);
  REQUIRE(par.enforceLES == c.enforce);
  device.EnableDES(par, maxLength.data());
  device.UploadSolution(nuTilde.data());
  device.UploadEddyViscosity(muT.data());

  auto& gradient = flowNodes->GetGradient_Primitive();
  const size_t gradLd = gradient.rows() * nDim;
  Dev dPrim(std::vector<double>(primitives, primitives + nPoint * nPrim));
  Dev dGrad(std::vector<double>(gradient.data(), gradient.data() + nPoint * gradLd));
  sa_gpu::FlowInputs flow;
  flow.primitives = {dPrim.ptr, nPrim};
  flow.gradPrim = {dGrad.ptr, gradLd, nDim};
  device.ComputeVorticityStrain(flow);
  device.ComputeDESLengthScale(flow);

  double worstTilting = 0.0;
  size_t tiltingNonFinite = 0;
  if (par.kind == SA_EDDES) {
    /*--- The vortex tilting of the variable class of the CPU, all the points. ---*/
    for (size_t i = 0; i < nPoint; ++i) hostTilting[i] = turbNodes->GetVortex_Tilting(i);
    worstTilting = Difference(Download(device.VortexTilting(), nPoint), hostTilting, &tiltingNonFinite);
    CHECK(worstTilting <= kTolerance);
    if (!c.nearShear) CHECK(tiltingNonFinite > 0);
  }
  if (c.nearShear) {
    /*--- Points whose mean vortex tilting is between the two limits of f_kh. ---*/
    size_t nRamp = 0;
    double lowest = 1e30, highest = -1e30;
    for (size_t i = 0; i < nPointDomain; ++i) {
      double mean = hostTilting[i];
      for (const auto j : geometry.nodes->GetPoints(i)) mean += hostTilting[j];
      mean /= (geometry.nodes->GetnPoint(i) + 1);
      lowest = std::min(lowest, mean);
      highest = std::max(highest, mean);
      nRamp += mean > 0.15 && mean < 0.3;
    }
    std::cout << "EDDES near shear: " << nRamp << "/" << nPointDomain << " points in the ramp of f_kh, mean tilting " << lowest << " to " << highest << std::endl;
    CHECK(nRamp > nPointDomain / 4);
  }

  auto length = Download(device.LengthScale(), nPoint);
  auto mode = Download(device.LESMode(), nPoint);
  length.resize(nPointDomain);
  mode.resize(nPointDomain);
  hostLength.resize(nPointDomain);
  hostMode.resize(nPointDomain);
  const double worstLength = Difference(length, hostLength);
  const double worstMode = Difference(mode, hostMode);
  CHECK(worstLength <= kTolerance);
  CHECK(worstMode <= kTolerance);

  /*--- The case is not trivial: the length scale differs from the wall distance. ---*/
  size_t nDiffer = 0, nLES = 0;
  for (size_t i = 0; i < nPointDomain; ++i) {
    nDiffer += std::fabs(hostLength[i] - wall[i]) > 1e-8 * wall[i];
    nLES += hostMode[i] > 0.01;
  }
  if (c.nearShear) CHECK(nDiffer > 0);
  else CHECK(nDiffer > nPointDomain / 10);
  CHECK(nLES > nPointDomain / 10);

  /*--- The previous values are those of the call before. ---*/
  const auto first = Download(device.LengthScale(), nPoint);
  const auto firstMode = Download(device.LESMode(), nPoint);
  std::vector<double> other = muT;
  for (auto& x : other) x = 30.0 * x + 1e-3;
  device.UploadEddyViscosity(other.data());
  device.ComputeDESLengthScale(flow);
  std::vector<double> previous(nPoint), previousMode(nPoint);
  device.DownloadPreviousDES(previous.data(), previousMode.data());
  CHECK(std::memcmp(previous.data(), first.data(), nPoint * sizeof(double)) == 0);
  CHECK(std::memcmp(previousMode.data(), firstMode.data(), nPoint * sizeof(double)) == 0);

  /*--- The source reads the length scale with no roughness: the same as a smooth wall at that distance. ---*/
  const auto distance = Download(device.LengthScale(), nPoint);
  sa_gpu::CTurbSADevice reference(geometry.GetDevice(&config), setup, nEdge, geometry.edges->GetNodePtr(0),
                                  geometry.edges->GetNodePtr(1), toLower.data(), {}, distance.data(),
                                  std::vector<double>(nPoint, 0.0).data(), true);
  auto source = [&](sa_gpu::CTurbSADevice& d) {
    d.UploadSolution(nuTilde.data());
    d.ComputeVorticityStrain(flow);
    Dev residual(std::vector<double>(nPoint, 0.0));
    ef_device::AssemblyTargets targets{residual.ptr, nullptr, nullptr, nullptr, 0, 0};
    d.ComputeSourceResidual(flow, false, targets);
    return Download(residual.ptr, nPoint);
  };
  const auto withDES = source(device), smooth = source(reference);
  CHECK(std::memcmp(withDES.data(), smooth.data(), nPoint * sizeof(double)) == 0);

  std::cout << std::scientific << std::setprecision(2) << "DES " << c.model << " " << nDim << "D filter "
            << c.filterWidth << " enforce " << c.enforce << (c.incompressible ? " inc" : "") << ": length " << worstLength
            << ", LES mode " << worstMode << ", vortex tilting " << worstTilting << " (" << tiltingNonFinite
            << " not finite), " << nDiffer << "/" << nPointDomain << " points differ from the wall distance" << std::endl;
}

/*--- Access to the protected functions of the solvers. ---*/
struct RoeAccess : CEulerSolver {
  static auto Dissipation() { return &RoeAccess::SetRoe_Dissipation; }
  static auto Ducros() { return &RoeAccess::SetUpwind_Ducros_Sensor; }
};

void RunRoe(unsigned nDim, const std::string& kind, unsigned seed) {
  UnitQuadTestCase testCase;
  testCase.config_options = BoxMesh(nDim);
  testCase.config_options += "SOLVER= RANS\nKIND_TURB_MODEL= SA\nINIT_OPTION= TD_CONDITIONS\nMACH_NUMBER= 0.5\n"
                             "CONV_NUM_METHOD_FLOW= ROE\nROE_LOW_DISSIPATION= " + kind + "\n";
  testCase.InitConfig();
  testCase.InitGeometry();
  auto& geometry = *testCase.geometry;
  auto& config = *testCase.config;
  std::mt19937 gen(seed);
  std::uniform_real_distribution<double> uni(0.0, 1.0);
  FillGeometry(geometry, config, gen);
  testCase.InitSolver();
  auto** solvers = testCase.solver;
  auto* solver = static_cast<CNSSolver*>(solvers[FLOW_SOL]);
  auto* nodes = static_cast<CNSVariable*>(solver->GetNodes());
  const size_t nPoint = geometry.GetnPoint(), nPointDomain = geometry.GetnPointDomain(), nVar = nDim + 2;
  config.SetGlobalParam(config.GetKind_Solver(), RUNTIME_FLOW_SYS);
  solver->Preprocessing(&geometry, solvers, &config, MESH_0, NO_RK_ITER, RUNTIME_FLOW_SYS, true);
  FillFlowGradients(geometry, nodes, gen);

  auto* primitives = const_cast<double*>(nodes->GetPrimitive().data());
  const size_t nPrim = nodes->GetPrimitive().cols();
  for (size_t i = 0; i < nPoint; ++i) {
    nodes->SetSolution(i, 0, 0.8 + 0.4 * uni(gen));
    primitives[i * nPrim + nDim + 5] = 1e-4 * (1.0 + uni(gen));
    primitives[i * nPrim + nDim + 6] = (i % 7 == 0) ? 0.0 : std::pow(10.0, -5.0 + 3.0 * uni(gen));
    REQUIRE(nodes->GetEddyViscosity(i) == primitives[i * nPrim + nDim + 6]);
    /*--- A delta of zero on some points, as on the coarse multigrid levels. ---*/
    if (i % 13 == 0) geometry.nodes->SetMaxLength(i, 0.0);
  }

  const auto kindDissipation = static_cast<ENUM_ROELOWDISS>(config.GetKind_RoeLowDiss());
  const bool ducros = (kindDissipation == FD_DUCROS || kindDissipation == NTS_DUCROS);
  (static_cast<CEulerSolver*>(solver)->*RoeAccess::Dissipation())(&geometry, &config);
  if (ducros) (static_cast<CEulerSolver*>(solver)->*RoeAccess::Ducros())(&geometry, &config);
  std::vector<double> hostDissipation(nPoint), hostSensor(nPoint);
  for (size_t i = 0; i < nPoint; ++i) {
    hostDissipation[i] = nodes->GetRoe_Dissipation(i);
    hostSensor[i] = nodes->GetSensor(i);
  }

  const auto setup = solver->BuildDeviceFlowSetup(&config, solvers);
  std::vector<uint8_t> physBoundary(nPoint, 0);
  flow_gpu::CFlowStateDevice state(geometry.GetDevice(&config), setup, physBoundary, {}, {}, {});
  CHECK(state.RoeDissipation() == nullptr);
  std::vector<double> wall(nPoint), maxLength(nPoint);
  for (size_t i = 0; i < nPoint; ++i) {
    wall[i] = geometry.nodes->GetWall_Distance(i);
    maxLength[i] = geometry.nodes->GetMaxLength(i);
  }
  state.EnableRoeDissipation(kindDissipation, config.GetConst_DES(),
                             config.GetModVel_FreeStream() / config.GetRefLength(), wall.data(), maxLength.data());

  auto& gradient = nodes->GetGradient_Primitive();
  const size_t gradLd = gradient.rows() * nDim;
  Dev dSol(std::vector<double>(nodes->GetSolution().data(), nodes->GetSolution().data() + nPoint * nVar));
  Dev dPrim(std::vector<double>(primitives, primitives + nPoint * nPrim));
  Dev dGrad(std::vector<double>(gradient.data(), gradient.data() + nPoint * gradLd));
  state.ComputeVorticityStrain(dGrad.ptr, gradLd);
  state.ComputeRoeDissipation(dSol.ptr, dPrim.ptr, dGrad.ptr, gradLd);

  size_t nonFinite = 0;
  const double worst = Difference(Download(state.RoeDissipation(), nPoint), hostDissipation, &nonFinite);
  CHECK(worst <= kTolerance);
  double worstSensor = 0.0;
  size_t nSensor = 0;
  if (ducros) {
    auto sensor = Download(state.Sensor(), nPoint);
    sensor.resize(nPointDomain);
    hostSensor.resize(nPointDomain);
    worstSensor = Difference(sensor, hostSensor);
    CHECK(worstSensor <= kTolerance);
    for (const auto x : hostSensor) nSensor += x > 0.01;
    CHECK(nSensor > nPointDomain / 20);
  }

  size_t nBetween = 0;
  for (const auto x : hostDissipation) nBetween += Class(x) == 0 && x > 1e-6 && x < 1.0 - 1e-6;
  CHECK(nBetween > nPoint / 20);

  /*--- Without a gradient (before the first one) it counts as zero. ---*/
  state.ComputeVorticityStrain(nullptr, 0);
  state.ComputeRoeDissipation(dSol.ptr, dPrim.ptr, nullptr, 0);
  Dev dZero(std::vector<double>(nPoint * gradLd, 0.0));
  const auto without = Download(state.RoeDissipation(), nPoint);
  state.ComputeVorticityStrain(dZero.ptr, gradLd);
  state.ComputeRoeDissipation(dSol.ptr, dPrim.ptr, dZero.ptr, gradLd);
  CHECK(std::memcmp(without.data(), Download(state.RoeDissipation(), nPoint).data(), nPoint * sizeof(double)) == 0);

  std::cout << std::scientific << std::setprecision(2) << "Roe " << kind << " " << nDim << "D: dissipation " << worst
            << " (" << nBetween << "/" << nPoint << " between 0 and 1, " << nonFinite << " not finite), sensor "
            << worstSensor << " (" << nSensor << " above 0.01)" << std::endl;
}

}  // namespace

TEST_CASE("Length scale of hybrid RANS/LES on the GPU matches the CPU", "[CUDA]") {
  unsigned seed = 501;
  for (const unsigned nDim : {2u, 3u}) {
    for (const char* model : {"SA_DES", "SA_DDES", "SA_ZDES", "SA_EDDES"}) {
      DESCase c;
      c.nDim = nDim;
      c.model = model;
      RunDES(c, ++seed);
      c.filterWidth = 0.07;
      RunDES(c, ++seed);
      c.filterWidth = -1.0;
      c.enforce = true;
      RunDES(c, ++seed);
      c.enforce = false;
      c.incompressible = true;
      RunDES(c, ++seed);
    }
  }
  DESCase ramp;
  ramp.nDim = 3;
  ramp.model = "SA_EDDES";
  ramp.nearShear = true;
  RunDES(ramp, ++seed);
}

TEST_CASE("Low dissipation Roe coefficient and Ducros sensor on the GPU match the CPU", "[CUDA]") {
  unsigned seed = 601;
  for (const unsigned nDim : {2u, 3u}) {
    for (const char* kind : {"FD", "NTS", "FD_DUCROS", "NTS_DUCROS"}) RunRoe(nDim, kind, ++seed);
  }
}

#endif  // SU2_ENABLE_GEOMETRY_DEVICE
