/*!
 * \file turb_sst_gpu.cpp
 * \brief Unit tests of the SST model on the device (CTurbSSTDevice, on top of CScalarTurbDevice<2>) against the host.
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
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "catch.hpp"
#include "../UnitQuadTestCase.hpp"
#include "../../Common/include/containers/container_decorators.hpp"
#include "../../Common/include/linear_algebra/CSysMatrix.hpp"
#include "../../SU2_CFD/include/gradients/computeGradientsGreenGauss.hpp"
#include "../../SU2_CFD/include/gradients/computeGradientsLeastSquares.hpp"
#include "../../SU2_CFD/include/gradients/computeGradientsLeastSquaresGPU.hpp"
#include "../../SU2_CFD/include/limiters/computeLimiters.hpp"
#include "../../SU2_CFD/include/limiters/computeLimitersGPU.hpp"
#include "../../SU2_CFD/include/numerics/flow/vorticity_strain.hpp"
#include "../../SU2_CFD/include/numerics/turbulent/turb_sst_functions.hpp"
#include "../../SU2_CFD/include/numerics_simd/device/edge_view_host.hpp"
#include "../../SU2_CFD/include/solvers/CTurbSSTDevice.hpp"
#include "../../SU2_CFD/include/variables/CNSVariable.hpp"
#include "../../SU2_CFD/include/variables/CIncNSVariable.hpp"
#include "../../SU2_CFD/include/variables/CTurbSSTVariable.hpp"

/*============================================================================================================
 * The SST model on the device (CTurbSSTDevice, CScalarTurbDevice<2>) against the code of the host.
 *
 * (1) Gradient and limiter of a field of two variables (k and omega): the kernels of the flow against the CPU functions.
 * (2) Per point: blending functions and cross diffusion (against CTurbSSTVariable::SetBlendingFunc), eddy viscosity,
 *     source (V1994 and V2003, with and without the sustaining terms), time step and Vol/dt (2 x 2 diagonal).
 * (3) Edges: flux and the four 2 x 2 Jacobians of every edge of a real mesh assembled into the residual and the matrix
 *     (colours, an arbitrary index of the L blocks, a colouring that is not one) against the assembly of the host, edge by
 *     edge with the variable classes of the solver and the update of CScalarSolver (colour by colour).
 * (4) The strong wall (two rows) against CSysMatrix::DeleteValsRowi, and the system (Vol/dt, right hand side, norms of
 *     both equations) and the conservative update (under-relaxation over both variables) against the host formulas.
 *
 * The policy is the one of the other device kernels: the results agree to a relative difference of kTolerance, relative to
 * the largest value of the array. The host (-O3 -march=native -ffast-math) is free to reassociate, the device compiler
 * contracts products into FMAs and has its own tanh and pow, so they are not bit identical.
 *============================================================================================================*/

namespace {

constexpr double kTolerance = 1e-12;
constexpr double kLimiterTolerance = 1e-13;
constexpr unsigned NV = 2;

using Indices = CEulerVariable::CIndices<unsigned short>;

template <class T>
class DeviceCopy {
  T* ptr_ = nullptr;
  size_t n_ = 0;

 public:
  explicit DeviceCopy(const std::vector<T>& host) : n_(host.size()) {
    REQUIRE(cudaMalloc(&ptr_, std::max<size_t>(1, n_) * sizeof(T)) == cudaSuccess);
    REQUIRE(cudaMemcpy(ptr_, host.data(), n_ * sizeof(T), cudaMemcpyHostToDevice) == cudaSuccess);
  }
  DeviceCopy(const T* host, size_t n) : DeviceCopy(std::vector<T>(host, host + n)) {}
  ~DeviceCopy() { cudaFree(ptr_); }
  DeviceCopy(const DeviceCopy&) = delete;
  DeviceCopy& operator=(const DeviceCopy&) = delete;
  T* get() const { return ptr_; }
  void Set(const std::vector<T>& host) {
    REQUIRE(host.size() == n_);
    REQUIRE(cudaMemcpy(ptr_, host.data(), n_ * sizeof(T), cudaMemcpyHostToDevice) == cudaSuccess);
  }
  std::vector<T> Download() const {
    std::vector<T> host(n_);
    REQUIRE(cudaMemcpy(host.data(), ptr_, n_ * sizeof(T), cudaMemcpyDeviceToHost) == cudaSuccess);
    return host;
  }
};

std::vector<double> DownloadArray(const double* device, size_t n) {
  std::vector<double> host(n);
  REQUIRE(cudaMemcpy(host.data(), device, n * sizeof(double), cudaMemcpyDeviceToHost) == cudaSuccess);
  return host;
}

void Upload(double* device, const std::vector<double>& host) {
  REQUIRE(cudaMemcpy(device, host.data(), host.size() * sizeof(double), cudaMemcpyHostToDevice) == cudaSuccess);
}

std::vector<double> Vec(const double* p, size_t n) { return std::vector<double>(p, p + n); }

/*--- Largest difference relative to the largest value of the arrays. ---*/
struct Diff {
  double maxAbs = 0.0, fieldMax = 0.0;
  size_t nBitwise = 0, nTotal = 0;
  double Rel() const { return fieldMax > 0.0 ? maxAbs / fieldMax : maxAbs; }
};

Diff CompareField(const std::vector<double>& a, const std::vector<double>& b) {
  Diff d;
  REQUIRE(a.size() == b.size());
  for (size_t i = 0; i < a.size(); ++i) {
    REQUIRE(std::isfinite(a[i]));
    REQUIRE(std::isfinite(b[i]));
    d.maxAbs = std::max(d.maxAbs, std::abs(a[i] - b[i]));
    d.fieldMax = std::max(d.fieldMax, std::max(std::abs(a[i]), std::abs(b[i])));
    d.nBitwise += (std::memcmp(&a[i], &b[i], sizeof(double)) == 0) || (a[i] == 0.0 && b[i] == 0.0);
    ++d.nTotal;
  }
  return d;
}

/*--- Same, relative to the largest value of every row (the gradient vectors). ---*/
double MaxRelPerRow(const std::vector<double>& a, const std::vector<double>& b, size_t rowLen, size_t nRows) {
  double worst = 0.0;
  for (size_t iRow = 0; iRow < nRows; ++iRow) {
    double scale = 0.0, diff = 0.0;
    for (size_t k = 0; k < rowLen; ++k) {
      scale = std::max(scale, std::max(std::abs(a[iRow * rowLen + k]), std::abs(b[iRow * rowLen + k])));
      diff = std::max(diff, std::abs(a[iRow * rowLen + k] - b[iRow * rowLen + k]));
    }
    if (scale > 0.0) worst = std::max(worst, diff / scale);
  }
  return worst;
}

std::unique_ptr<CConfig> MakeConfig(const std::string& options) {
  auto origBuf = std::cout.rdbuf();
  std::cout.rdbuf(nullptr);
  std::stringstream ss(options);
  std::unique_ptr<CConfig> config(new CConfig(ss, SU2_COMPONENT::SU2_CFD, false));
  std::cout.rdbuf(origBuf);
  return config;
}

/*--- Meshes with symmetry planes and Euler walls (where the corrections of the gradient act). ---*/
void InitMesh3D(UnitQuadTestCase& testCase) {
  testCase.config_options =
      "SOLVER= EULER\n"
      "MESH_FORMAT= BOX\n"
      "INIT_OPTION= TD_CONDITIONS\n"
      "MARKER_SYM= (x_minus, z_minus)\n"
      "MARKER_EULER= (y_minus, x_plus)\n"
      "MARKER_FAR= (y_plus, z_plus)\n"
      "MESH_BOX_SIZE= 9,7,6\n"
      "MESH_BOX_LENGTH= 2,1,1\n"
      "MESH_BOX_OFFSET= 0,0,0\n";
  testCase.InitConfig();
  testCase.InitGeometry();
  REQUIRE(testCase.geometry->GetnDim() == 3);
}

void InitMesh2D(UnitQuadTestCase& testCase) {
  testCase.config_options =
      "SOLVER= EULER\n"
      "MESH_FORMAT= RECTANGLE\n"
      "INIT_OPTION= TD_CONDITIONS\n"
      "MARKER_SYM= (x_minus)\n"
      "MARKER_EULER= (y_minus)\n"
      "MARKER_FAR= (x_plus, y_plus)\n"
      "MESH_BOX_SIZE= 21,13,1\n"
      "MESH_BOX_LENGTH= 2,1,1\n"
      "MESH_BOX_OFFSET= 0,0,0\n";
  testCase.InitConfig();
  testCase.InitGeometry();
  REQUIRE(testCase.geometry->GetnDim() == 2);
}

/*============================================================================================================
 * (1) Gradient and limiter of a field of two variables.
 *============================================================================================================*/

template <size_t nDim>
void FillField(const CGeometry& geometry, su2activematrix& field, unsigned seed) {
  std::mt19937_64 gen(seed);
  std::uniform_real_distribution<double> noise(-1.0, 1.0);
  for (size_t iPoint = 0; iPoint < field.rows(); ++iPoint) {
    const auto* x = geometry.nodes->GetCoord(iPoint);
    for (size_t iVar = 0; iVar < NV; ++iVar) {
      double s = 0.0;
      for (size_t iDim = 0; iDim < nDim; ++iDim) s += std::sin((1.7 + 0.6 * iVar) * x[iDim] + 0.9 + iDim + iVar);
      field(iPoint, iVar) = 3.0 + 2.0 * (s + 0.15 * noise(gen));
    }
  }
}

template <size_t nDim>
void CheckGradient(CGeometry& geometry, const CConfig& config, bool leastSquares, bool weighted, unsigned seed) {
  const size_t nPoint = geometry.GetnPoint(), nPointDomain = geometry.GetnPointDomain();
  su2activematrix field(nPoint, NV);
  FillField<nDim>(geometry, field, seed);

  C3DDoubleMatrix cpu(nPoint, NV, nDim, 0.0);
  C3DDoubleMatrix rMatrix(nPoint, nDim, nDim, 0.0);
  if (leastSquares) {
    computeGradientsLeastSquares(nullptr, MPI_QUANTITIES::SOLUTION, PERIODIC_NONE, geometry, config, weighted, field, 0, NV,
                                 -1, cpu, rMatrix);
  } else {
    detail::computeGradientsGreenGauss<nDim>(nullptr, MPI_QUANTITIES::SOLUTION, PERIODIC_NONE, geometry, config, field, 0,
                                             NV, -1, cpu);
  }

  DeviceCopy<double> dField(field.data(), nPoint * NV);
  DeviceCopy<double> dGrad(std::vector<double>(nPoint * NV * nDim, 0.0));
  ls_gpu::ComputeFieldGradient(geometry.GetDevice(&config), leastSquares, weighted, dField.get(), NV, dGrad.get(), NV, -1);
  const auto gpu = dGrad.Download();

  const size_t row = NV * nDim;
  std::vector<double> a(cpu.data(), cpu.data() + nPointDomain * row), b(gpu.begin(), gpu.begin() + nPointDomain * row);
  const auto d = CompareField(a, b);
  const double perRow = MaxRelPerRow(a, b, row, nPointDomain);
  std::cout << std::scientific << std::setprecision(2) << "SST gradient of k and omega " << nDim << "D "
            << (leastSquares ? (weighted ? "weighted least squares" : "least squares") : "Green-Gauss")
            << ": device vs CPU max rel. diff to the field maximum " << d.Rel() << ", per vector " << perRow
            << " (bitwise " << d.nBitwise << "/" << d.nTotal << ")" << std::endl;
  CHECK(d.Rel() <= kTolerance);
  CHECK(perRow <= kTolerance);
  if (!leastSquares) CHECK(d.nBitwise == d.nTotal);
}

template <size_t nDim>
void CheckLimiter(CGeometry& geometry, const CConfig& config, LIMITER kind, unsigned seed) {
  const size_t nPoint = geometry.GetnPoint(), nPointDomain = geometry.GetnPointDomain();
  su2activematrix field(nPoint, NV);
  FillField<nDim>(geometry, field, seed);

  /*--- A realistic reconstruction gradient (least squares on the CPU). ---*/
  C3DDoubleMatrix gradient(nPoint, NV, nDim, 0.0), rMatrix(nPoint, nDim, nDim, 0.0);
  computeGradientsLeastSquares(nullptr, MPI_QUANTITIES::SOLUTION, PERIODIC_NONE, geometry, config, true, field, 0, NV, -1,
                               gradient, rMatrix);

  const su2double kappa = 0.33;
  su2activematrix fieldMin(nPoint, NV), fieldMax(nPoint, NV), cpu(nPoint, NV);
  computeLimiters(kind, nullptr, MPI_QUANTITIES::SOLUTION_LIMITER, PERIODIC_NONE, PERIODIC_NONE, geometry, config, 0, NV,
                  kappa, field, gradient, fieldMin, fieldMax, cpu);

  DeviceCopy<double> dField(field.data(), nPoint * NV), dGrad(gradient.data(), nPoint * NV * nDim);
  DeviceCopy<double> dLim(std::vector<double>(nPoint * NV, 0.0));
  lim_gpu::ComputeFieldLimiter(geometry, geometry.GetDevice(&config), config, kind, kappa, dField.get(), NV, dGrad.get(),
                               NV * nDim, dLim.get(), NV, NV);
  const auto gpu = dLim.Download();

  size_t nPartial = 0;
  double maxRel = 0.0;
  for (size_t iPoint = 0; iPoint < nPointDomain; ++iPoint) {
    for (size_t iVar = 0; iVar < NV; ++iVar) {
      const double a = cpu(iPoint, iVar), b = gpu[iPoint * NV + iVar];
      nPartial += (a > 1e-12 && a < 1.0 - 1e-12);
      maxRel = std::max(maxRel, std::abs(a - b) / std::max(std::abs(a), std::abs(b)));
    }
  }
  std::cout << std::scientific << std::setprecision(2) << "SST limiter of k and omega " << nDim << "D "
            << lim_gpu::Name(kind) << ": device vs CPU max rel. diff " << maxRel << ", " << nPartial
            << " limiters strictly between 0 and 1" << std::endl;
  CHECK(nPartial > nPointDomain / 20);
  CHECK(maxRel <= kLimiterTolerance);
}

template <size_t nDim>
void CheckGradientAndLimiterAll(CGeometry& geometry, const CConfig& config) {
  CheckGradient<nDim>(geometry, config, false, false, 11);
  CheckGradient<nDim>(geometry, config, true, true, 12);
  CheckGradient<nDim>(geometry, config, true, false, 13);
  for (auto kind : {LIMITER::BARTH_JESPERSEN, LIMITER::VENKATAKRISHNAN, LIMITER::NISHIKAWA_R3, LIMITER::NISHIKAWA_R4,
                    LIMITER::NISHIKAWA_R5, LIMITER::VENKATAKRISHNAN_WANG}) {
    CheckLimiter<nDim>(geometry, config, kind, 21);
  }
}

/*============================================================================================================
 * Synthetic state of the flow and of SST on a real mesh.
 *============================================================================================================*/

constexpr su2double kConstants[11] = {0.85, 1.0, 0.5, 0.856, 0.075, 0.0828, 0.09, 0.31, 5.0 / 9.0, 0.44, 10.0};

/*--- The layout of the flow primitives, compressible or incompressible: the template argument "Indices" of the checks.
 *    Velocity, density and the viscosities are at the same place, temperature and pressure are swapped. ---*/
using CompIndices = CEulerVariable::CIndices<unsigned short>;
using IncIndices = CIncEulerVariable::CIndices<unsigned short>;

template <class Indices>
constexpr bool IsIncompressible() { return std::is_same<Indices, IncIndices>::value; }

template <class Indices>
std::unique_ptr<CFlowVariable> MakeFlow(size_t nPoint, size_t nDim, const CConfig* config) {
  const su2double velocity[3] = {1.0, 0.0, 0.0};
  if (IsIncompressible<Indices>()) {
    return std::unique_ptr<CFlowVariable>(new CIncNSVariable(0.0, velocity, 300.0, nPoint, nDim, nDim + 2, config));
  }
  return std::unique_ptr<CFlowVariable>(new CNSVariable(1.0, velocity, 1e5, nPoint, nDim, nDim + 2, config));
}

template <size_t nDim, class Indices = CompIndices>
struct State {
  static constexpr size_t nPrimVar = nDim + 9;

  CGeometry& geometry;
  size_t nPoint, nEdge;
  std::unique_ptr<CConfig> config;
  std::unique_ptr<CFlowVariable> flow;
  std::unique_ptr<CTurbSSTVariable> turb;
  su2activevector massFlux;
  std::vector<double> dist, volume, flowDt, cflTurb, cflFlow, density;

  State(CGeometry& g, unsigned seed) : geometry(g), nPoint(g.GetnPoint()), nEdge(g.GetnEdge()) {
    config = MakeConfig(
        std::string(IsIncompressible<Indices>() ? "SOLVER= INC_RANS\nVISCOSITY_MODEL= CONSTANT_VISCOSITY\n" : "SOLVER= RANS\n") +
        "KIND_TURB_MODEL= SST\n"
        "REYNOLDS_NUMBER= 5e6\n"
        "MUSCL_FLOW= YES\n"
        "SLOPE_LIMITER_FLOW= VENKATAKRISHNAN\n");
    flow = MakeFlow<Indices>(nPoint, nDim, config.get());
    turb.reset(new CTurbSSTVariable(1e-3, 100.0, 1e-5, nPoint, nDim, NV, kConstants, config.get()));

    std::mt19937_64 gen(seed);
    std::uniform_real_distribution<double> uni(0.0, 1.0), sgn(-1.0, 1.0);

    massFlux.resize(nEdge);
    for (size_t iEdge = 0; iEdge < nEdge; ++iEdge) massFlux(iEdge) = 1e-3 * sgn(gen);

    dist.resize(nPoint);
    volume.resize(nPoint);
    flowDt.resize(nPoint);
    cflTurb.resize(nPoint);
    cflFlow.resize(nPoint);
    density.resize(nPoint);

    const size_t nGradRows = flow->GetnPrimVarGrad();
    REQUIRE(nGradRows >= nDim + 3);
    for (size_t iPoint = 0; iPoint < nPoint; ++iPoint) {
      const double T = 250 + 100 * uni(gen), p = 1e5 * (0.8 + 0.4 * uni(gen)), rho = p / (287.058 * T);
      const double mu = 1.8e-5 * (0.8 + 0.4 * uni(gen));
      double v2 = 0.0;
      flow->SetPrimitive(iPoint, 0, IsIncompressible<Indices>() ? p : T);
      for (size_t iDim = 0; iDim < nDim; ++iDim) {
        const double v = 200 * sgn(gen);
        v2 += v * v;
        flow->SetPrimitive(iPoint, 1 + iDim, v);
      }
      flow->SetPrimitive(iPoint, nDim + 1, IsIncompressible<Indices>() ? T : p);
      flow->SetPrimitive(iPoint, nDim + 2, rho);
      flow->SetPrimitive(iPoint, nDim + 3, 1004.5 * T + 0.5 * v2);
      flow->SetPrimitive(iPoint, nDim + 4, std::sqrt(1.4 * 287.058 * T));
      flow->SetPrimitive(iPoint, nDim + 5, mu);
      flow->SetPrimitive(iPoint, nDim + 6, mu * 10 * uni(gen));
      flow->SetPrimitive(iPoint, nDim + 7, 1004.5 * mu / 0.72);
      flow->SetPrimitive(iPoint, nDim + 8, 1004.5);
      density[iPoint] = rho;

      auto& gradRecon = flow->GetGradient_Reconstruction();
      auto& gradPrim = flow->GetGradient_Primitive();
      for (size_t iRow = 0; iRow < nGradRows; ++iRow) {
        for (size_t iDim = 0; iDim < nDim; ++iDim) {
          gradRecon(iPoint, iRow, iDim) = 300 * sgn(gen);
          gradPrim(iPoint, iRow, iDim) = 300 * sgn(gen);
        }
        flow->GetLimiter_Primitive()(iPoint, iRow) = uni(gen);
      }

      /*--- SST: k from tiny to large, omega over six decades, the gradients of both, the limiter and F1. ---*/
      turb->GetSolution()(iPoint, 0) = (iPoint % 19 == 0) ? 1e-12 : std::pow(10.0, -9.0 + 8.0 * uni(gen));
      turb->GetSolution()(iPoint, 1) = std::pow(10.0, 6.0 * uni(gen));
      for (size_t iVar = 0; iVar < NV; ++iVar) {
        for (size_t iDim = 0; iDim < nDim; ++iDim) {
          turb->GetGradient()(iPoint, iVar, iDim) = (iVar == 0 ? 1e-2 : 1e2) * sgn(gen);
          turb->GetGradient_Reconstruction()(iPoint, iVar, iDim) = (iVar == 0 ? 1e-2 : 1e2) * sgn(gen);
        }
        turb->GetLimiter()(iPoint, iVar) = uni(gen);
      }
      turb->SetF1blending(iPoint, uni(gen));

      /*--- Geometry of the source and the time step. Some points are at the wall or have a zero time step. ---*/
      dist[iPoint] = (iPoint % 11 == 0) ? 0.0 : 1e-5 + 0.1 * uni(gen);
      volume[iPoint] = geometry.nodes->GetVolume(iPoint);
      flowDt[iPoint] = (iPoint % 13 == 0) ? 0.0 : 1e-3 * (0.5 + uni(gen));
      cflFlow[iPoint] = 1.0 + 9.0 * uni(gen);
      cflTurb[iPoint] = cflFlow[iPoint] * 0.5;
    }
  }
};

/*--- Row view of a host point matrix for the point functions. ---*/
struct HostRows {
  const double* ptr;
  size_t ld;
  const double* operator[](size_t i) const { return ptr + i * ld; }
  const double& operator()(size_t i, size_t j) const { return ptr[i * ld + j]; }
};

template <class Indices>
sst_gpu::Setup MakeSetup(unsigned nDim, bool v1994, bool sust) {
  sst_gpu::Setup setup;
  setup.nDim = nDim;
  setup.incompressible = IsIncompressible<Indices>();
  setup.v1994 = v1994;
  setup.sustaining = sust;
  setup.sigma_om2 = kConstants[3];
  const su2double alfa1 = v1994 ? kConstants[4] / kConstants[6] - kConstants[2] * 0.41 * 0.41 / std::sqrt(kConstants[6])
                                : kConstants[8];
  const su2double alfa2 = v1994 ? kConstants[5] / kConstants[6] - kConstants[3] * 0.41 * 0.41 / std::sqrt(kConstants[6])
                                : kConstants[9];
  setup.source = SSTSourceConstants{kConstants[4], kConstants[5], kConstants[6], kConstants[7], alfa1, alfa2,
                                    kConstants[10], 1e-3, 50.0};
  return setup;
}

/*--- The device object for a state: the geometry, the colouring of the first fit, an arbitrary index of the L blocks. ---*/
template <size_t nDim, class Indices = CompIndices>
struct Fixture {
  State<nDim, Indices> state;
  std::vector<uint32_t> toLower;
  std::unique_ptr<sst_gpu::CTurbSSTDevice> device;

  Fixture(CGeometry& geometry, const CConfig& config, const sst_gpu::Setup& setup, unsigned seed)
      : state(geometry, seed) {
    const size_t nEdge = geometry.GetnEdge();
    toLower.resize(nEdge);
    std::iota(toLower.begin(), toLower.end(), 0u);
    std::mt19937_64 gen(99);
    std::shuffle(toLower.begin(), toLower.end(), gen);
    device.reset(new sst_gpu::CTurbSSTDevice(geometry.GetDevice(&config), setup, nEdge, geometry.edges->GetNodePtr(0),
                                             geometry.edges->GetNodePtr(1), toLower.data(), {}, state.dist.data(), true));
  }
};

/*--- Device copies of the flow arrays, as views. ---*/
template <size_t nDim, class Indices = CompIndices>
struct DeviceFlow {
  DeviceCopy<double> prim, gradPrim, gradRecon, limiter, massFlux, dt;
  turb_gpu::FlowInputs inputs;

  explicit DeviceFlow(const State<nDim, Indices>& s)
      : prim(s.flow->GetPrimitive().data(), s.nPoint * s.flow->GetPrimitive().cols()),
        gradPrim(s.flow->GetGradient_Primitive().data(), s.nPoint * s.flow->GetGradient_Primitive().outerStride()),
        gradRecon(s.flow->GetGradient_Reconstruction().data(),
                  s.nPoint * s.flow->GetGradient_Reconstruction().outerStride()),
        limiter(s.flow->GetLimiter_Primitive().data(), s.nPoint * s.flow->GetLimiter_Primitive().cols()),
        massFlux(s.massFlux.data(), s.nEdge),
        dt(s.flowDt) {
    const auto p = ef::makeMatrixView(s.flow->GetPrimitive());
    const auto g = ef::makeMatrix3View(s.flow->GetGradient_Primitive());
    const auto r = ef::makeMatrix3View(s.flow->GetGradient_Reconstruction());
    const auto l = ef::makeMatrixView(s.flow->GetLimiter_Primitive());
    inputs.primitives = {prim.get(), p.ld};
    inputs.gradPrim = {gradPrim.get(), g.ld, g.inner};
    inputs.gradRecon = {gradRecon.get(), r.ld, r.inner};
    inputs.limiter = {limiter.get(), l.ld};
    inputs.nPrimVarGrad = static_cast<unsigned short>(s.flow->GetnPrimVarGrad());
    inputs.edgeMassFlux = massFlux.get();
    inputs.deltaTime = dt.get();
  }
};

template <size_t nDim, class Indices = CompIndices>
void UploadState(sst_gpu::CTurbSSTDevice& device, const State<nDim, Indices>& s) {
  const size_t nPoint = s.nPoint;
  Upload(device.Solution(), Vec(s.turb->GetSolution().data(), nPoint * NV));
  Upload(device.Gradient(), Vec(s.turb->GetGradient().data(), nPoint * NV * nDim));
  Upload(device.GradRecon(), Vec(s.turb->GetGradient_Reconstruction().data(), nPoint * NV * nDim));
  Upload(device.Limiter(), Vec(s.turb->GetLimiter().data(), nPoint * NV));
  device.UploadF1(s.turb->GetF1blending().data());
}

/*============================================================================================================
 * (2) Points.
 *============================================================================================================*/

template <size_t nDim, class Indices = CompIndices>
void CheckPoints(CGeometry& geometry, const CConfig& config, bool v1994, bool sust) {
  Fixture<nDim, Indices> f(geometry, config, MakeSetup<Indices>(nDim, v1994, sust), 555 + nDim);
  auto& s = f.state;
  DeviceFlow<nDim, Indices> flow(s);
  auto& device = *f.device;
  UploadState<nDim, Indices>(device, s);

  const size_t nPoint = s.nPoint, nDomain = geometry.GetnPointDomain();
  const unsigned velIdx = Indices(nDim, 0).Velocity();

  /*--- Vorticity and strain rate of the flow (the base class), then the blending functions and the eddy viscosity. ---*/
  device.ComputeVorticityStrain(flow.inputs);
  std::vector<double> hVort(3 * nPoint), hStrain(nPoint);
  for (size_t iPoint = 0; iPoint < nPoint; ++iPoint) {
    const HostRows grad{&s.flow->GetGradient_Primitive()(iPoint, velIdx, 0), nDim};
    ComputeVorticityAtPoint(nDim, grad, &hVort[3 * iPoint]);
    ComputeStrainMagAtPoint(nDim, false, grad, s.flow->GetVelocity(iPoint, 1), 0.0, hStrain[iPoint]);
  }
  const auto dv = CompareField(hVort, DownloadArray(device.Vorticity(), 3 * nPoint));
  const auto ds = CompareField(hStrain, DownloadArray(device.StrainMag(), nPoint));

  device.ComputeBlending(flow.inputs);
  const auto F1 = DownloadArray(device.F1(), nPoint), F2 = DownloadArray(device.F2(), nPoint),
             CD = DownloadArray(device.CrossDiffusion(), nPoint);

  /*--- Host: the variable class (the F1 of the state is overwritten, the device did the same). ---*/
  std::vector<double> hF1(nPoint), hF2(nPoint), hCD(nPoint), hMuT(nPoint);
  for (size_t iPoint = 0; iPoint < nPoint; ++iPoint) {
    s.turb->SetBlendingFunc(iPoint, s.flow->GetPrimitive(iPoint, nDim + 5), s.dist[iPoint], s.density[iPoint],
                            TURB_TRANS_MODEL::NONE);
    hF1[iPoint] = s.turb->GetF1blending(iPoint);
    hF2[iPoint] = s.turb->GetF2blending(iPoint);
    hCD[iPoint] = s.turb->GetCrossDiff(iPoint);
  }
  const auto d1 = CompareField(hF1, F1), d2 = CompareField(hF2, F2), dc = CompareField(hCD, CD);

  device.ComputeEddyViscosity(flow.inputs);
  const auto muT = DownloadArray(device.EddyViscosity(), nPoint);
  for (size_t iPoint = 0; iPoint < nPoint; ++iPoint) {
    hMuT[iPoint] = SSTEddyViscosity(v1994, s.density[iPoint], kConstants[7], s.turb->GetSolution()(iPoint, 0),
                                    s.turb->GetSolution()(iPoint, 1), &hVort[3 * iPoint], hStrain[iPoint], hF2[iPoint]);
  }
  const auto dm = CompareField(hMuT, muT);

  /*--- Source: the residual and the diagonal start from zero, the F1 is the one of the host (as in an iteration, it is
   *    the one of the previous Postprocessing: here the same). ---*/
  device.UploadF1(hF1.data());
  DeviceCopy<double> dRes(std::vector<double>(nPoint * NV, 0.0)), dDiag(std::vector<double>(nPoint * NV * NV, 0.0));
  ef_device::AssemblyTargets targets;
  targets.residual = dRes.get();
  targets.diagonal = dDiag.get();
  device.ComputeSourceResidual(flow.inputs, true, targets);
  const auto res = dRes.Download(), diag = dDiag.Download();

  const auto& setup = device.GetSetup();
  std::vector<double> hRes(nPoint * NV, 0.0), hDiag(nPoint * NV * NV, 0.0);
  size_t nSkipped = 0;
  for (size_t iPoint = 0; iPoint < nDomain; ++iPoint) {
    double residual[NV], jacobian[NV * NV];
    SSTSourceResidual(setup.source, v1994, sust, s.density[iPoint], s.flow->GetPrimitive(iPoint, nDim + 6),
                      s.turb->GetSolution()(iPoint, 0), s.turb->GetSolution()(iPoint, 1), hF1[iPoint], hStrain[iPoint],
                      s.dist[iPoint], s.volume[iPoint], residual, jacobian);
    nSkipped += (s.dist[iPoint] <= 1e-10);
    for (size_t v = 0; v < NV; ++v) hRes[NV * iPoint + v] -= residual[v];
    for (size_t k = 0; k < NV * NV; ++k) hDiag[NV * NV * iPoint + k] -= jacobian[k];
  }
  /*--- Halo rows are not touched. ---*/
  for (size_t k = nDomain * NV; k < nPoint * NV; ++k) CHECK(res[k] == 0.0);
  for (size_t k = nDomain * NV * NV; k < nPoint * NV * NV; ++k) CHECK(diag[k] == 0.0);
  const auto dr = CompareField(hRes, res), dd = CompareField(hDiag, diag);

  /*--- The same through ComputeSourceOnly (what the check of the solver uses): minus the above. ---*/
  std::vector<double> only, onlyJac;
  device.ComputeSourceOnly(flow.inputs, only, onlyJac);
  std::vector<double> negRes(hRes.begin(), hRes.begin() + nDomain * NV), negJac(hDiag.begin(), hDiag.begin() + nDomain * NV * NV);
  for (auto& x : negRes) x = 0.0 - x;
  for (auto& x : negJac) x = 0.0 - x;
  const auto dro = CompareField(negRes, only), djo = CompareField(negJac, onlyJac);

  std::cout << std::scientific << std::setprecision(2) << (IsIncompressible<Indices>() ? "inc. " : "") << "SST " << nDim << "D " << (v1994 ? "V1994m" : "V2003m")
            << (sust ? " SUSTAINING" : "") << ": device vs host max rel. diff to the field maximum vorticity "
            << dv.Rel() << " strain " << ds.Rel() << " F1 " << d1.Rel() << " F2 " << d2.Rel() << " CDkw " << dc.Rel()
            << " eddy viscosity " << dm.Rel() << " source residual " << dr.Rel() << " Jacobian " << dd.Rel()
            << " (bitwise F1 " << d1.nBitwise << "/" << d1.nTotal << ", source " << dr.nBitwise << "/" << dr.nTotal
            << ", " << nSkipped << " points without source)" << std::endl;
  CHECK(dv.Rel() <= kTolerance);
  CHECK(ds.Rel() <= kTolerance);
  CHECK(d1.Rel() <= kTolerance);
  CHECK(d2.Rel() <= kTolerance);
  CHECK(dc.Rel() <= kTolerance);
  CHECK(dm.Rel() <= kTolerance);
  CHECK(dr.Rel() <= kTolerance);
  CHECK(dd.Rel() <= kTolerance);
  CHECK(dro.Rel() <= kTolerance);
  CHECK(djo.Rel() <= kTolerance);
  CHECK(dr.fieldMax > 0.0);
  CHECK(nSkipped > 0);
}

/*--- Time step and Vol/dt with 2 x 2 blocks. ---*/
template <size_t nDim, class Indices = CompIndices>
void CheckTimeStep(CGeometry& geometry, const CConfig& config) {
  Fixture<nDim, Indices> f(geometry, config, MakeSetup<Indices>(nDim, false, false), 777 + nDim);
  auto& s = f.state;
  DeviceFlow<nDim, Indices> flow(s);
  auto& device = *f.device;
  const size_t nPoint = s.nPoint, nDomain = geometry.GetnPointDomain();

  device.SetLocalCFL(s.cflTurb.data(), s.cflFlow.data());
  device.ComputeTimeStep(flow.inputs);
  const auto dt = DownloadArray(device.DeltaTime(), nPoint);
  std::vector<double> hDt(nDomain), dtDomain(dt.begin(), dt.begin() + nDomain);
  size_t nZero = 0;
  for (size_t iPoint = 0; iPoint < nDomain; ++iPoint) {
    hDt[iPoint] = s.cflTurb[iPoint] / s.cflFlow[iPoint] * s.flowDt[iPoint];
    nZero += (hDt[iPoint] == 0.0);
  }
  const auto dDt = CompareField(hDt, dtDomain);

  /*--- Vol/dt on the diagonal of the 2 x 2 blocks, the identity (and a zero residual) where the time step is zero. ---*/
  std::vector<double> diag0(nPoint * 4), res0(nPoint * 2);
  for (size_t k = 0; k < diag0.size(); ++k) diag0[k] = 2.0 + 0.01 * k;
  for (size_t k = 0; k < res0.size(); ++k) res0[k] = 1.0 + 0.001 * k;
  DeviceCopy<double> dDiag(diag0), dRes(res0), dInc(res0);
  device.PrepareImplicitSystem(dDiag.get(), dRes.get(), dInc.get());
  const auto diag = dDiag.Download(), res = dRes.Download();
  std::vector<double> hDiag = diag0, hRes = res0;
  for (size_t iPoint = 0; iPoint < nDomain; ++iPoint) {
    double* block = &hDiag[4 * iPoint];
    if (hDt[iPoint] != 0.0) {
      const double vol = geometry.nodes->GetVolume(iPoint) + geometry.nodes->GetPeriodicVolume(iPoint);
      block[0] += vol / hDt[iPoint];
      block[3] += vol / hDt[iPoint];
    } else {
      block[0] = 1.0, block[1] = 0.0, block[2] = 0.0, block[3] = 1.0;
      hRes[2 * iPoint] = 0.0;
      hRes[2 * iPoint + 1] = 0.0;
    }
  }
  /*--- The right hand side of the system is -(residual), the halo rows of it are zero. ---*/
  for (size_t k = 0; k < hRes.size(); ++k) hRes[k] = k < 2 * nDomain ? -hRes[k] : 0.0;
  const auto dd = CompareField(hDiag, diag), dr = CompareField(hRes, res);
  std::cout << std::scientific << std::setprecision(2) << (IsIncompressible<Indices>() ? "inc. " : "") << "SST " << nDim << "D time step " << dDt.Rel()
            << " Vol/dt 2x2 diagonal " << dd.Rel() << " (" << nZero << " zero time steps)" << std::endl;
  CHECK(dDt.Rel() <= kTolerance);
  CHECK(dd.Rel() <= kTolerance);
  CHECK(dr.maxAbs == 0.0);
  CHECK(nZero > 0);
}

/*============================================================================================================
 * (3) Edges.
 *============================================================================================================*/

struct HostSystem {
  std::vector<double> res, diag, lower, upper;
};

/*--- The path of the solver on the host: the variable classes, the update of CScalarSolver (colour by colour). ---*/
template <size_t nDim, class Indices = CompIndices>
HostSystem AssembleOnHost(const State<nDim, Indices>& s, const std::vector<uint32_t>& toLower, const ScalarFluxOptions& opt,
                          const sf::ScalarFluxParams& params, const std::vector<std::vector<uint32_t>>& colors) {
  using Scheme = sgpu::CScalarFlux_SST<su2double, Indices, nDim, NV>;
  const Scheme flux(params, Indices(nDim, 0));
  const sgpu::EdgeSide<CTurbSSTVariable> side{*s.turb, s.flow.get(), CMatrixView<const su2double>(s.geometry.nodes->GetCoord()),
                                        CMatrixView<const su2double>()};

  HostSystem h;
  h.res.assign(s.nPoint * NV, 0.0);
  h.diag.assign(s.nPoint * NV * NV, 0.0);
  h.lower.assign(s.nEdge * NV * NV, 0.0);
  h.upper.assign(s.nEdge * NV * NV, 0.0);

  for (const auto& color : colors) {
    for (auto iEdge : color) {
      const auto iPoint = s.geometry.edges->GetNode(iEdge, 0), jPoint = s.geometry.edges->GetNode(iEdge, 1);
      const auto normal = gatherVariables<nDim>(static_cast<unsigned long>(iEdge), s.geometry.edges->GetNormal());
      const double massFlux = opt.boundedScalar ? s.massFlux(iEdge) : 0.0;
      const auto r = flux.ComputeFlux(opt, iPoint, side, jPoint, side, normal, massFlux);
      for (size_t v = 0; v < NV; ++v) {
        h.res[iPoint * NV + v] += r.flux_i(v);
        h.res[jPoint * NV + v] += r.flux_j(v);
      }
      if (opt.implicit) {
        for (size_t a = 0; a < NV; ++a) {
          for (size_t b = 0; b < NV; ++b) {
            h.diag[iPoint * 4 + a * NV + b] += r.jac_ii(a, b);
            h.diag[jPoint * 4 + a * NV + b] += r.jac_jj(a, b);
            h.upper[iEdge * 4 + a * NV + b] = r.jac_ij(a, b);
            h.lower[toLower[iEdge] * 4 + a * NV + b] = r.jac_ji(a, b);
          }
        }
      }
      if (opt.boundedScalar) {
        for (size_t v = 0; v < NV; ++v) {
          h.res[iPoint * NV + v] += s.turb->GetSolution()(iPoint, v) * (-massFlux);
          h.res[jPoint * NV + v] += s.turb->GetSolution()(jPoint, v) * massFlux;
          if (opt.implicit) {
            h.diag[iPoint * 4 + v * (NV + 1)] += -massFlux;
            h.diag[jPoint * 4 + v * (NV + 1)] += massFlux;
          }
        }
      }
    }
  }
  return h;
}

/*--- First fit colouring in the order of the edges. ---*/
template <size_t nDim, class Indices = CompIndices>
std::vector<std::vector<uint32_t>> FirstFit(const State<nDim, Indices>& s) {
  std::vector<std::vector<uint32_t>> colors;
  std::vector<std::vector<char>> used(s.nPoint);
  for (size_t iEdge = 0; iEdge < s.nEdge; ++iEdge) {
    const auto i = s.geometry.edges->GetNode(iEdge, 0), j = s.geometry.edges->GetNode(iEdge, 1);
    size_t c = 0;
    auto taken = [&](size_t iPoint, size_t color) { return color < used[iPoint].size() && used[iPoint][color]; };
    while (taken(i, c) || taken(j, c)) ++c;
    if (c >= colors.size()) colors.resize(c + 1);
    colors[c].push_back(static_cast<uint32_t>(iEdge));
    for (auto iPoint : {i, j}) {
      used[iPoint].resize(std::max(used[iPoint].size(), c + 1), 0);
      used[iPoint][c] = 1;
    }
  }
  return colors;
}

template <size_t nDim, class Indices = CompIndices>
void CheckEdges(CGeometry& geometry, const CConfig& config, const std::string& name, const ScalarFluxOptions& opt,
                const sf::ScalarFluxParams& params, bool badColoring) {
  const auto setup = MakeSetup<Indices>(nDim, false, false);
  const size_t nEdge = geometry.GetnEdge();

  State<nDim, Indices> s(geometry, 4321 + nDim);
  std::vector<uint32_t> toLower(nEdge);
  std::iota(toLower.begin(), toLower.end(), 0u);
  std::mt19937_64 gen(99);
  std::shuffle(toLower.begin(), toLower.end(), gen);

  const auto colors = FirstFit(s);
  std::vector<ef_device::EdgeColor> hostColors;
  std::vector<uint32_t> all(nEdge);
  std::iota(all.begin(), all.end(), 0u);
  if (badColoring) {
    hostColors.push_back({all.data(), all.size()});
  } else {
    for (const auto& color : colors) hostColors.push_back({color.data(), color.size()});
  }

  sst_gpu::CTurbSSTDevice device(geometry.GetDevice(&config), setup, nEdge, geometry.edges->GetNodePtr(0),
                                 geometry.edges->GetNodePtr(1), toLower.data(), hostColors, s.dist.data(), true);
  CHECK(device.ColoringRebuilt() == badColoring);

  const size_t nPoint = s.nPoint;
  UploadState<nDim, Indices>(device, s);
  DeviceFlow<nDim, Indices> flow(s);

  /*--- Poisoned targets, to prove that the kernel clears the residual and the diagonal and overwrites the blocks. ---*/
  DeviceCopy<double> dRes(std::vector<double>(nPoint * NV, 7.0)), dDiag(std::vector<double>(nPoint * 4, 7.0));
  DeviceCopy<double> dLower(std::vector<double>(nEdge * 4, 7.0)), dUpper(std::vector<double>(nEdge * 4, 7.0));
  ef_device::AssemblyTargets targets{dRes.get(), dDiag.get(), dLower.get(), dUpper.get(), nEdge, nEdge};

  turb_gpu::EdgeInputs edge;
  edge.opt = opt;
  edge.params = params;
  REQUIRE(device.ComputeEdgeResidual(flow.inputs, edge, targets, ef_device::ClearMode::DIAGONAL));

  const auto host = AssembleOnHost<nDim, Indices>(s, toLower, opt, params, colors);

  const auto dr = CompareField(host.res, dRes.Download());
  Diff dd, dl, du;
  if (opt.implicit) {
    dd = CompareField(host.diag, dDiag.Download());
    dl = CompareField(host.lower, dLower.Download());
    du = CompareField(host.upper, dUpper.Download());
  } else {
    /*--- Explicit: the matrix is not touched. ---*/
    for (double x : dUpper.Download()) CHECK(x == 7.0);
    for (double x : dDiag.Download()) CHECK(x == 7.0);
  }

  std::cout << std::scientific << std::setprecision(2) << (IsIncompressible<Indices>() ? "inc. " : "") << "SST edge assembly " << nDim << "D " << name << " ("
            << device.NumColors() << " colors" << (badColoring ? ", rebuilt" : "") << ", " << nEdge
            << " edges): device vs host max rel. diff to the array maximum residual " << dr.Rel() << " D " << dd.Rel()
            << " U " << du.Rel() << " L " << dl.Rel() << " (bitwise residual " << dr.nBitwise << "/" << dr.nTotal << ")"
            << std::endl;
  CHECK(dr.Rel() <= kTolerance);
  CHECK(dd.Rel() <= kTolerance);
  CHECK(du.Rel() <= kTolerance);
  CHECK(dl.Rel() <= kTolerance);
  CHECK(dr.fieldMax > 0.0);

  /*--- A second call without clearing adds to the residual and the diagonal (the others are overwritten). ---*/
  REQUIRE(device.ComputeEdgeResidual(flow.inputs, edge, targets, ef_device::ClearMode::NONE));
  std::vector<double> twice = host.res;
  for (auto& x : twice) x *= 2.0;
  CHECK(CompareField(twice, dRes.Download()).Rel() <= kTolerance);
  if (opt.implicit) CHECK(CompareField(host.upper, dUpper.Download()).Rel() <= kTolerance);
}

ScalarFluxOptions InteriorOptions(bool muscl) {
  ScalarFluxOptions opt;
  opt.implicit = true;
  opt.convective = true;
  opt.viscous = true;
  opt.correctGradient = true;
  opt.muscl = muscl;
  return opt;
}

template <size_t nDim, class Indices = CompIndices>
void CheckEdgesAll(CGeometry& geometry, const CConfig& config) {
  sf::ScalarFluxParams p;
  p.kappa = 0.25;
  p.umusclRamp = 0.9;
  p.kappaFlow = 0.5;
  p.limiterTypeFlow = LIMITER::VENKATAKRISHNAN;

  p.limiterType = LIMITER::NONE;
  p.musclFlow = false;
  CheckEdges<nDim, Indices>(geometry, config, "1st order", InteriorOptions(false), p, false);
  CheckEdges<nDim, Indices>(geometry, config, "1st order, rebuilt colouring", InteriorOptions(false), p, true);

  p.limiterType = LIMITER::VENKATAKRISHNAN;
  p.musclFlow = true;
  CheckEdges<nDim, Indices>(geometry, config, "MUSCL, MUSCL velocity", InteriorOptions(true), p, false);
  p.musclFlow = false;
  CheckEdges<nDim, Indices>(geometry, config, "MUSCL", InteriorOptions(true), p, false);
  p.limiterType = LIMITER::NONE;
  CheckEdges<nDim, Indices>(geometry, config, "MUSCL no limiter", InteriorOptions(true), p, false);

  auto opt = InteriorOptions(true);
  opt.boundedScalar = true;
  p.limiterType = LIMITER::VENKATAKRISHNAN;
  CheckEdges<nDim, Indices>(geometry, config, "bounded scalar", opt, p, false);

  opt = InteriorOptions(true);
  opt.implicit = false;
  CheckEdges<nDim, Indices>(geometry, config, "explicit", opt, p, false);
}

/*============================================================================================================
 * (4) Wall rows, system and update with two equations.
 *============================================================================================================*/

/*
 * The strong wall against CSysMatrix::DeleteValsRowi of a host matrix with 2 x 2 blocks and the pattern of the geometry,
 * filled with random values: the residual of the points is zero, both rows of the matrix are those of the identity
 * (the diagonal block is the identity, the blocks of the rows in L and U zero), the others are not touched. The old solution
 * is zero only if asked.
 */
template <size_t nDim, class Indices = CompIndices>
void CheckWall(CGeometry& geometry, const CConfig& config) {
  const size_t nPoint = geometry.GetnPoint(), nEdge = geometry.GetnEdge(), nPointDomain = geometry.GetnPointDomain();
  CSysMatrix<su2double> matrix;
  matrix.Initialize(nPoint, nPointDomain, NV, NV, true, &geometry, &config);
  const auto host = matrix.HostBlockArrays();
  REQUIRE(matrix.EdgeToLowerMap() != nullptr);
  REQUIRE(host.nnzU == nEdge);

  std::mt19937_64 gen(2024 + nDim);
  std::uniform_real_distribution<double> uni(1.0, 2.0);
  std::vector<double> res(nPoint * NV), solOld(nPoint * NV);
  for (auto& x : res) x = uni(gen);
  for (auto& x : solOld) x = uni(gen);
  for (size_t i = 0; i < nPoint * 4; ++i) host.d[i] = uni(gen);
  for (size_t k = 0; k < host.nnzL * 4; ++k) host.l[k] = uni(gen);
  for (size_t k = 0; k < host.nnzU * 4; ++k) host.u[k] = uni(gen);
  const std::vector<double> d0(host.d, host.d + nPoint * 4), l0(host.l, host.l + host.nnzL * 4),
      u0(host.u, host.u + host.nnzU * 4);

  /*--- Two wall markers (one point in both). ---*/
  std::vector<unsigned long> wallA, wallB;
  for (size_t p = 1; p < nPointDomain; p += 6) wallA.push_back(p);
  for (size_t p = 4; p < nPointDomain; p += 11) wallB.push_back(p);
  wallB.push_back(wallA.front());

  /*--- The CPU: the residual and the two rows of every point of the markers. ---*/
  std::vector<double> hRes = res, hSolOld = solOld;
  for (const auto* wall : {&wallA, &wallB}) {
    for (auto p : *wall) {
      for (size_t v = 0; v < NV; ++v) {
        hSolOld[p * NV + v] = 0.0;
        hRes[p * NV + v] = 0.0;
        matrix.DeleteValsRowi(p, v);
      }
    }
  }
  const std::vector<double> hD(host.d, host.d + nPoint * 4), hL(host.l, host.l + host.nnzL * 4),
      hU(host.u, host.u + host.nnzU * 4);

  /*--- The device, with the map of the matrix. ---*/
  State<nDim, Indices> s(geometry, 99);
  sst_gpu::CTurbSSTDevice device(geometry.GetDevice(&config), MakeSetup<Indices>(nDim, false, false), nEdge,
                                 geometry.edges->GetNodePtr(0), geometry.edges->GetNodePtr(1), matrix.EdgeToLowerMap(),
                                 {}, s.dist.data(), true);
  Upload(device.SolutionOld(), solOld);
  DeviceCopy<double> dRes(res), dDiag(d0), dLower(l0), dUpper(u0);
  ef_device::AssemblyTargets targets{dRes.get(), dDiag.get(), dLower.get(), dUpper.get(), host.nnzL, host.nnzU};
  const auto markerA = device.AddWallMarker(wallA.size(), wallA.data());
  const auto markerB = device.AddWallMarker(wallB.size(), wallB.data());
  device.ApplyWall(markerA, targets, true);
  device.ApplyWall(markerB, targets, true);

  CHECK(CompareField(hSolOld, DownloadArray(device.SolutionOld(), nPoint * NV)).maxAbs == 0.0);
  CHECK(CompareField(hRes, dRes.Download()).maxAbs == 0.0);
  CHECK(CompareField(hD, dDiag.Download()).maxAbs == 0.0);
  CHECK(CompareField(hL, dLower.Download()).maxAbs == 0.0);
  CHECK(CompareField(hU, dUpper.Download()).maxAbs == 0.0);
  /*--- Rows were really deleted. ---*/
  CHECK(CompareField(hL, l0).maxAbs > 0.0);
  CHECK(CompareField(hU, u0).maxAbs > 0.0);

  /*--- The old solution is kept if asked (SST sets its own wall values). ---*/
  Upload(device.SolutionOld(), solOld);
  DeviceCopy<double> kRes(res), kDiag(d0), kLower(l0), kUpper(u0);
  ef_device::AssemblyTargets keepTargets{kRes.get(), kDiag.get(), kLower.get(), kUpper.get(), host.nnzL, host.nnzU};
  device.ApplyWall(markerA, keepTargets, true, false);
  CHECK(CompareField(solOld, DownloadArray(device.SolutionOld(), nPoint * NV)).maxAbs == 0.0);

  /*--- Explicit: only the old solution and the residual. ---*/
  DeviceCopy<double> eRes(res), eDiag(d0), eLower(l0), eUpper(u0);
  ef_device::AssemblyTargets explicitTargets{eRes.get(), eDiag.get(), eLower.get(), eUpper.get(), host.nnzL, host.nnzU};
  device.ApplyWall(markerA, explicitTargets, false);
  CHECK(CompareField(d0, eDiag.Download()).maxAbs == 0.0);
  CHECK(CompareField(l0, eLower.Download()).maxAbs == 0.0);
  CHECK(CompareField(u0, eUpper.Download()).maxAbs == 0.0);
  for (auto p : wallA) {
    for (size_t v = 0; v < NV; ++v) CHECK(eRes.Download()[p * NV + v] == 0.0);
  }

  std::cout << "SST wall " << nDim << "D: " << wallA.size() + wallB.size() << " wall points, device rows identical to "
            << "CSysMatrix::DeleteValsRowi of both variables (" << nEdge << " edges)." << std::endl;
}

/*
 * Vol/dt, right hand side, zero guess and norms of both equations against CScalarSolver::PrepareImplicitIteration
 * (written out), then the conservative update against CTurbSolver::ComputeUnderRelaxationFactorHelper (written out) and
 * the CVariable::AddClippedSolution of the host variable, with the limits of the model.
 */
template <size_t nDim, class Indices = CompIndices>
void CheckSystemAndUpdate(CGeometry& geometry, const CConfig& config, bool conservative) {
  Fixture<nDim, Indices> f(geometry, config, MakeSetup<Indices>(nDim, false, false), 1357 + nDim);
  auto& s = f.state;
  auto& device = *f.device;
  DeviceFlow<nDim, Indices> flow(s);
  const size_t nPoint = s.nPoint, nPointDomain = geometry.GetnPointDomain();

  device.SetLocalCFL(s.cflTurb.data(), s.cflFlow.data());
  device.ComputeTimeStep(flow.inputs);
  const auto dt = DownloadArray(device.DeltaTime(), nPoint);

  std::mt19937_64 gen(8642 + nDim);
  std::uniform_real_distribution<double> uni(0.0, 1.0), sgn(-1.0, 1.0);
  std::vector<double> diag0(nPoint * 4), res0(nPoint * NV);
  for (auto& x : diag0) x = 1.0 + uni(gen);
  for (size_t k = 0; k < res0.size(); ++k) res0[k] = (k % 17 == 3) ? 0.0 : 1e-3 * sgn(gen);
  /*--- Points hold the largest residual of each equation, to find them. ---*/
  const size_t pMax0 = nPointDomain / 2 + 1, pMax1 = nPointDomain / 3 + 2;
  res0[pMax0 * NV] = -7.5;
  res0[pMax1 * NV + 1] = 9.5;

  DeviceCopy<double> dDiag(diag0), dRes(res0), dInc(std::vector<double>(nPoint * NV, 3.0));
  const auto norm = device.PrepareImplicitSystem(dDiag.get(), dRes.get(), dInc.get());

  /*--- The host: CScalarSolver::PrepareImplicitIteration, two equations. ---*/
  std::vector<double> hDiag = diag0, hRes = res0;
  double sumSquares[NV] = {0.0, 0.0}, maximum[NV] = {0.0, 0.0};
  size_t maxPoint[NV] = {0, 0};
  for (size_t i = 0; i < nPointDomain; ++i) {
    double* block = &hDiag[4 * i];
    if (dt[i] != 0.0) {
      const double vd = (s.geometry.nodes->GetVolume(i) + s.geometry.nodes->GetPeriodicVolume(i)) / dt[i];
      block[0] += vd;
      block[3] += vd;
    } else {
      block[0] = 1.0, block[1] = 0.0, block[2] = 0.0, block[3] = 1.0;
      hRes[NV * i] = hRes[NV * i + 1] = 0.0;
    }
    for (size_t v = 0; v < NV; ++v) {
      hRes[NV * i + v] = -hRes[NV * i + v];
      sumSquares[v] += hRes[NV * i + v] * hRes[NV * i + v];
      if (std::abs(hRes[NV * i + v]) > maximum[v]) {
        maximum[v] = std::abs(hRes[NV * i + v]);
        maxPoint[v] = i;
      }
    }
  }
  for (size_t i = nPointDomain * NV; i < nPoint * NV; ++i) hRes[i] = 0.0;
  CHECK(CompareField(hDiag, dDiag.Download()).maxAbs == 0.0);
  CHECK(CompareField(hRes, dRes.Download()).maxAbs == 0.0);
  for (double x : dInc.Download()) CHECK(x == 0.0);
  for (size_t v = 0; v < NV; ++v) {
    CHECK(std::abs(norm[v].sumSquares - sumSquares[v]) <= 1e-12 * sumSquares[v]);
    CHECK(norm[v].maximum == maximum[v]);
    CHECK(norm[v].point == maxPoint[v]);
  }
  CHECK(norm[0].point == pMax0);
  CHECK(norm[1].point == pMax1);

  /*--- The update. ---*/
  std::vector<double> solution(nPoint * NV), solOld(nPoint * NV), increment(nPoint * NV);
  for (size_t i = 0; i < nPoint; ++i) {
    for (size_t v = 0; v < NV; ++v) {
      const double scale = (v == 0) ? 1e-3 : 1e2;
      solution[i * NV + v] = scale * (0.1 + 5.0 * uni(gen));
      solOld[i * NV + v] = solution[i * NV + v] * (0.9 + 0.2 * uni(gen));
      /*--- Small, large (limited by the factor) and very negative (clipped) increments. ---*/
      switch ((i + v) % 4) {
        case 0: increment[i * NV + v] = 1e-3 * scale * sgn(gen); break;
        case 1: increment[i * NV + v] = 1e-1 * scale * sgn(gen); break;
        case 2: increment[i * NV + v] = -30.0 * solOld[i * NV + v]; break;
        default: increment[i * NV + v] = 0.0;
      }
    }
  }
  Upload(device.Solution(), solution);
  Upload(device.SolutionOld(), solOld);
  dInc.Set(increment);

  turb_gpu::UpdateOptions<NV> options;
  options.allowableRatio = 0.99;
  options.lower = {1.0e-10, 1.0e-4};
  options.upper = {1.0e10, 1.0e15};
  DeviceCopy<double> dRho(s.density);
  if (conservative) options.density = dRho.get();
  device.UpdateSolution(dInc.get(), options);

  /*--- The host: the helper of the solver for the factor (over both variables, with the density of a conservative
   *    variable), the variable class for the update. ---*/
  CTurbSSTVariable hostVar(1e-3, 100.0, 1e-5, nPoint, nDim, NV, kConstants, s.config.get());
  std::vector<double> relax(nPoint, 1.0);
  for (size_t i = 0; i < nPointDomain; ++i) {
    const double rho = conservative ? s.density[i] : 1.0;
    su2double local = 1.0;
    for (size_t v = 0; v < NV; ++v) {
      hostVar.GetSolution()(i, v) = solution[i * NV + v];
      hostVar.SetSolution_Old(i, v, solOld[i * NV + v]);
      const su2double current = solution[i * NV + v] * rho;
      const su2double ratio = std::fabs(increment[i * NV + v] / (current + EPS));
      if (ratio > options.allowableRatio) local = std::min<su2double>(options.allowableRatio / ratio, local);
    }
    if (local < 1e-10) local = 0.0;
    relax[i] = local;
    hostVar.SetUnderRelaxation(i, local);
    for (size_t v = 0; v < NV; ++v) {
      hostVar.AddClippedSolution(i, v, hostVar.GetUnderRelaxation(i) * increment[i * NV + v], options.lower[v],
                                 options.upper[v], rho, rho);
    }
  }
  std::vector<double> hSol(nPointDomain * NV);
  for (size_t i = 0; i < nPointDomain; ++i) {
    for (size_t v = 0; v < NV; ++v) hSol[i * NV + v] = hostVar.GetSolution()(i, v);
  }
  auto dSol = DownloadArray(device.Solution(), nPoint * NV);
  dSol.resize(nPointDomain * NV);
  const auto ds = CompareField(hSol, dSol);
  std::cout << std::scientific << std::setprecision(2) << (IsIncompressible<Indices>() ? "inc. " : "") << "SST update " << nDim << "D "
            << (conservative ? "conservative" : "non-conservative") << ": device vs host max rel. diff to the field maximum "
            << ds.Rel() << " (bitwise " << ds.nBitwise << "/" << ds.nTotal << ")" << std::endl;
  CHECK(ds.Rel() <= kTolerance);
  CHECK(ds.fieldMax > 0.0);

  auto devRelax = DownloadArray(device.UnderRelaxation(), nPoint);
  devRelax.resize(nPointDomain);
  relax.resize(nPointDomain);
  CHECK(CompareField(relax, devRelax).maxAbs == 0.0);
  bool anyLimited = false, anyOne = false;
  for (double x : relax) anyLimited = anyLimited || (x > 0.0 && x < 1.0);
  for (double x : relax) anyOne = anyOne || x == 1.0;
  CHECK(anyLimited);
  CHECK(anyOne);
  /*--- The clip: nothing is below the lower limits. ---*/
  for (size_t i = 0; i < nPointDomain; ++i) {
    CHECK(dSol[i * NV] >= options.lower[0]);
    CHECK(dSol[i * NV + 1] >= options.lower[1]);
  }
}

}  // namespace

TEST_CASE("SST on the GPU: gradient and limiter of k and omega (3D)", "[CUDA]") {
  UnitQuadTestCase testCase;
  InitMesh3D(testCase);
  CheckGradientAndLimiterAll<3>(*testCase.geometry, *testCase.config);
}

TEST_CASE("SST on the GPU: gradient and limiter of k and omega (2D)", "[CUDA]") {
  UnitQuadTestCase testCase;
  InitMesh2D(testCase);
  CheckGradientAndLimiterAll<2>(*testCase.geometry, *testCase.config);
}

TEST_CASE("SST on the GPU: blending, eddy viscosity and source per point (3D)", "[CUDA]") {
  UnitQuadTestCase testCase;
  InitMesh3D(testCase);
  for (auto v1994 : {false, true}) {
    for (auto sust : {false, true}) CheckPoints<3>(*testCase.geometry, *testCase.config, v1994, sust);
  }
}

TEST_CASE("SST on the GPU: blending, eddy viscosity and source per point (2D)", "[CUDA]") {
  UnitQuadTestCase testCase;
  InitMesh2D(testCase);
  for (auto v1994 : {false, true}) {
    for (auto sust : {false, true}) CheckPoints<2>(*testCase.geometry, *testCase.config, v1994, sust);
  }
}

TEST_CASE("SST on the GPU: time step and Vol/dt of the 2 x 2 diagonal (3D and 2D)", "[CUDA]") {
  {
    UnitQuadTestCase testCase;
    InitMesh3D(testCase);
    CheckTimeStep<3>(*testCase.geometry, *testCase.config);
  }
  UnitQuadTestCase testCase;
  InitMesh2D(testCase);
  CheckTimeStep<2>(*testCase.geometry, *testCase.config);
}

TEST_CASE("SST on the GPU: assembly of the edge fluxes into 2 x 2 blocks (3D)", "[CUDA]") {
  UnitQuadTestCase testCase;
  InitMesh3D(testCase);
  CheckEdgesAll<3>(*testCase.geometry, *testCase.config);
}

TEST_CASE("SST on the GPU: assembly of the edge fluxes into 2 x 2 blocks (2D)", "[CUDA]") {
  UnitQuadTestCase testCase;
  InitMesh2D(testCase);
  CheckEdgesAll<2>(*testCase.geometry, *testCase.config);
}

TEST_CASE("SST on the GPU: strong wall condition against CSysMatrix::DeleteValsRowi (2 x 2 blocks)", "[CUDA]") {
  {
    UnitQuadTestCase testCase;
    InitMesh3D(testCase);
    CheckWall<3>(*testCase.geometry, *testCase.config);
  }
  UnitQuadTestCase testCase;
  InitMesh2D(testCase);
  CheckWall<2>(*testCase.geometry, *testCase.config);
}

TEST_CASE("SST on the GPU: system, residual norms, under-relaxation and clipped update (3D and 2D)", "[CUDA]") {
  {
    UnitQuadTestCase testCase;
    InitMesh3D(testCase);
    CheckSystemAndUpdate<3>(*testCase.geometry, *testCase.config, true);
    CheckSystemAndUpdate<3>(*testCase.geometry, *testCase.config, false);
  }
  UnitQuadTestCase testCase;
  InitMesh2D(testCase);
  CheckSystemAndUpdate<2>(*testCase.geometry, *testCase.config, true);
  CheckSystemAndUpdate<2>(*testCase.geometry, *testCase.config, false);
}

TEST_CASE("SST on the GPU, incompressible: blending, eddy viscosity and source per point (3D)", "[CUDA]") {
  UnitQuadTestCase testCase;
  InitMesh3D(testCase);
  for (auto v1994 : {false, true}) {
    for (auto sust : {false, true}) CheckPoints<3, IncIndices>(*testCase.geometry, *testCase.config, v1994, sust);
  }
}

TEST_CASE("SST on the GPU, incompressible: blending, eddy viscosity and source per point (2D)", "[CUDA]") {
  UnitQuadTestCase testCase;
  InitMesh2D(testCase);
  for (auto v1994 : {false, true}) {
    for (auto sust : {false, true}) CheckPoints<2, IncIndices>(*testCase.geometry, *testCase.config, v1994, sust);
  }
}

TEST_CASE("SST on the GPU, incompressible: time step and Vol/dt of the 2 x 2 diagonal (3D and 2D)", "[CUDA]") {
  {
    UnitQuadTestCase testCase;
    InitMesh3D(testCase);
    CheckTimeStep<3, IncIndices>(*testCase.geometry, *testCase.config);
  }
  UnitQuadTestCase testCase;
  InitMesh2D(testCase);
  CheckTimeStep<2, IncIndices>(*testCase.geometry, *testCase.config);
}

TEST_CASE("SST on the GPU, incompressible: assembly of the edge fluxes into 2 x 2 blocks (3D)", "[CUDA]") {
  UnitQuadTestCase testCase;
  InitMesh3D(testCase);
  CheckEdgesAll<3, IncIndices>(*testCase.geometry, *testCase.config);
}

TEST_CASE("SST on the GPU, incompressible: assembly of the edge fluxes into 2 x 2 blocks (2D)", "[CUDA]") {
  UnitQuadTestCase testCase;
  InitMesh2D(testCase);
  CheckEdgesAll<2, IncIndices>(*testCase.geometry, *testCase.config);
}

TEST_CASE("SST on the GPU, incompressible: system, residual norms, under-relaxation and clipped update (3D and 2D)", "[CUDA]") {
  {
    UnitQuadTestCase testCase;
    InitMesh3D(testCase);
    CheckSystemAndUpdate<3, IncIndices>(*testCase.geometry, *testCase.config, true);
    CheckSystemAndUpdate<3, IncIndices>(*testCase.geometry, *testCase.config, false);
  }
  UnitQuadTestCase testCase;
  InitMesh2D(testCase);
  CheckSystemAndUpdate<2, IncIndices>(*testCase.geometry, *testCase.config, true);
  CheckSystemAndUpdate<2, IncIndices>(*testCase.geometry, *testCase.config, false);
}

#endif  // SU2_ENABLE_GEOMETRY_DEVICE
