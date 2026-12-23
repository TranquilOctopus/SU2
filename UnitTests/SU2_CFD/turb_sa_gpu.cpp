/*!
 * \file turb_sa_gpu.cpp
 * \brief Unit tests of the device kernels of the SA turbulence model (CTurbSADevice): the gradient and limiter of a
 *        scalar field (the kernels of the flow on any field), vorticity and strain rate, eddy viscosity, source,
 *        time step, Vol/dt, and the assembly of the edge fluxes into the residual and the matrix.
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
#include "../../SU2_CFD/include/numerics/turbulent/turb_sa_eddy_viscosity.hpp"
#include "../../SU2_CFD/include/numerics/turbulent/turb_sources.hpp"
#include "../../SU2_CFD/include/numerics_simd/device/edge_view_host.hpp"
#include "../../SU2_CFD/include/solvers/CTurbSADevice.hpp"
#include "../../SU2_CFD/include/variables/CNSVariable.hpp"
#include "../../SU2_CFD/include/variables/CIncNSVariable.hpp"
#include "../../SU2_CFD/include/variables/CTurbSAVariable.hpp"

/*============================================================================================================
 * The SA model on the device (CTurbSADevice) against the code of the host.
 *
 * (1) Gradient and limiter of a scalar field (the solution of SA, one variable): the kernels of the flow, which are
 *     generic, on a field of one variable, against the CPU functions, with symmetry planes and Euler walls.
 * (2) Per point: vorticity and strain rate, eddy viscosity, source (variants, with and without the ft2 term and the
 *     rotation correction), time step and Vol/dt, against the functions that the CPU solver calls.
 * (3) Edges: the flux and Jacobians of every edge of a real mesh (many edges per point, colours, an arbitrary index of
 *     the L blocks, a colouring that is not one) assembled into the residual and the matrix, against the assembly of
 *     the host, edge by edge with the variable classes of the solver and the update of CScalarSolver (colour by colour).
 *
 * The policy is the one of the other device kernels: the results agree to a relative difference of kTolerance. The
 * host (-O3 -march=native -ffast-math) is free to reassociate and the device compiler contracts products into FMAs,
 * so they are not bit identical. The sums of cancelling terms (the residual, the diagonal, the source) are compared
 * relative to the largest value of the whole array.
 *============================================================================================================*/

namespace {

constexpr double kTolerance = 1e-12;
constexpr double kLimiterTolerance = 1e-13;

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

/*--- Largest difference relative to the largest value of the arrays, over rows of n values. ---*/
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
    d.nBitwise += (std::memcmp(&a[i], &b[i], sizeof(double)) == 0);
    ++d.nTotal;
  }
  return d;
}

/*--- Same, relative to the largest value of every row (the gradient vectors, the limiters). ---*/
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
 * (1) Gradient and limiter of a scalar field.
 *============================================================================================================*/

template <size_t nDim>
void FillScalarField(const CGeometry& geometry, su2activematrix& field, unsigned seed) {
  std::mt19937_64 gen(seed);
  std::uniform_real_distribution<double> noise(-1.0, 1.0);
  for (size_t iPoint = 0; iPoint < field.rows(); ++iPoint) {
    const auto* x = geometry.nodes->GetCoord(iPoint);
    double s = 0.0;
    for (size_t iDim = 0; iDim < nDim; ++iDim) s += std::sin(1.7 * x[iDim] + 0.9 + iDim);
    field(iPoint, 0) = 3.0 + 2.0 * (s + 0.15 * noise(gen));
  }
}

/*--- GG (bit identical to the CPU in the tests of the flow), or least squares (to round-off): on a field of one
 *    variable, with the symmetry corrections of the scalars (idxVel = -1). ---*/
template <size_t nDim>
void CheckScalarGradient(CGeometry& geometry, const CConfig& config, bool leastSquares, bool weighted, unsigned seed) {
  const size_t nPoint = geometry.GetnPoint(), nPointDomain = geometry.GetnPointDomain();
  su2activematrix field(nPoint, 1);
  FillScalarField<nDim>(geometry, field, seed);

  C3DDoubleMatrix cpu(nPoint, 1, nDim, 0.0);
  C3DDoubleMatrix rMatrix(nPoint, nDim, nDim, 0.0);
  if (leastSquares) {
    computeGradientsLeastSquares(nullptr, MPI_QUANTITIES::SOLUTION, PERIODIC_NONE, geometry, config, weighted, field, 0, 1,
                                 -1, cpu, rMatrix);
  } else {
    detail::computeGradientsGreenGauss<nDim>(nullptr, MPI_QUANTITIES::SOLUTION, PERIODIC_NONE, geometry, config, field, 0,
                                             1, -1, cpu);
  }

  DeviceCopy<double> dField(field.data(), nPoint);
  DeviceCopy<double> dGrad(std::vector<double>(nPoint * nDim, 0.0));
  ls_gpu::ComputeFieldGradient(geometry.GetDevice(&config), leastSquares, weighted, dField.get(), 1, dGrad.get(), 1, -1);
  const auto gpu = dGrad.Download();

  std::vector<double> a(cpu.data(), cpu.data() + nPointDomain * nDim), b(gpu.begin(), gpu.begin() + nPointDomain * nDim);
  const auto d = CompareField(a, b);
  const double perRow = MaxRelPerRow(a, b, nDim, nPointDomain);
  std::cout << std::scientific << std::setprecision(2) << "Scalar gradient " << nDim << "D "
            << (leastSquares ? (weighted ? "weighted least squares" : "least squares") : "Green-Gauss")
            << ": device vs CPU max rel. diff to the field maximum " << d.Rel() << ", per vector " << perRow
            << " (bitwise " << d.nBitwise << "/" << d.nTotal << ")" << std::endl;
  CHECK(d.Rel() <= kTolerance);
  CHECK(perRow <= kTolerance);
  if (!leastSquares) CHECK(d.nBitwise == d.nTotal);
}

template <size_t nDim>
void CheckScalarLimiter(CGeometry& geometry, const CConfig& config, LIMITER kind, unsigned seed) {
  const size_t nPoint = geometry.GetnPoint(), nPointDomain = geometry.GetnPointDomain();
  su2activematrix field(nPoint, 1);
  FillScalarField<nDim>(geometry, field, seed);

  /*--- A realistic reconstruction gradient (least squares on the CPU). ---*/
  C3DDoubleMatrix gradient(nPoint, 1, nDim, 0.0), rMatrix(nPoint, nDim, nDim, 0.0);
  computeGradientsLeastSquares(nullptr, MPI_QUANTITIES::SOLUTION, PERIODIC_NONE, geometry, config, true, field, 0, 1, -1,
                               gradient, rMatrix);

  const su2double kappa = 0.33;
  su2activematrix fieldMin(nPoint, 1), fieldMax(nPoint, 1), cpu(nPoint, 1);
  computeLimiters(kind, nullptr, MPI_QUANTITIES::SOLUTION_LIMITER, PERIODIC_NONE, PERIODIC_NONE, geometry, config, 0, 1,
                  kappa, field, gradient, fieldMin, fieldMax, cpu);

  DeviceCopy<double> dField(field.data(), nPoint), dGrad(gradient.data(), nPoint * nDim);
  DeviceCopy<double> dLim(std::vector<double>(nPoint, 0.0));
  lim_gpu::ComputeFieldLimiter(geometry, geometry.GetDevice(&config), config, kind, kappa, dField.get(), 1, dGrad.get(),
                               nDim, dLim.get(), 1, 1);
  const auto gpu = dLim.Download();

  size_t nPartial = 0;
  double maxRel = 0.0;
  for (size_t iPoint = 0; iPoint < nPointDomain; ++iPoint) {
    const double a = cpu(iPoint, 0), b = gpu[iPoint];
    nPartial += (a > 1e-12 && a < 1.0 - 1e-12);
    maxRel = std::max(maxRel, std::abs(a - b) / std::max(std::abs(a), std::abs(b)));
  }
  std::cout << std::scientific << std::setprecision(2) << "Scalar limiter " << nDim << "D " << lim_gpu::Name(kind)
            << ": device vs CPU max rel. diff " << maxRel << ", " << nPartial << " limiters strictly between 0 and 1"
            << std::endl;
  CHECK(nPartial > nPointDomain / 20);
  CHECK(maxRel <= kLimiterTolerance);
}

template <size_t nDim>
void CheckScalarGradientAndLimiterAll(CGeometry& geometry, const CConfig& config) {
  CheckScalarGradient<nDim>(geometry, config, false, false, 11);
  CheckScalarGradient<nDim>(geometry, config, true, true, 12);
  CheckScalarGradient<nDim>(geometry, config, true, false, 13);
  for (auto kind : {LIMITER::BARTH_JESPERSEN, LIMITER::VENKATAKRISHNAN, LIMITER::NISHIKAWA_R3, LIMITER::NISHIKAWA_R4,
                    LIMITER::NISHIKAWA_R5, LIMITER::VENKATAKRISHNAN_WANG}) {
    CheckScalarLimiter<nDim>(geometry, config, kind, 21);
  }
}

/*============================================================================================================
 * Synthetic state of the flow and of SA on a real mesh.
 *============================================================================================================*/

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
  std::unique_ptr<CTurbSAVariable> turb;
  su2activevector massFlux;
  std::vector<double> dist, roughness, volume, flowDt, cflTurb, cflFlow, vorticity, strain;

  State(CGeometry& g, unsigned seed) : geometry(g), nPoint(g.GetnPoint()), nEdge(g.GetnEdge()) {
    config = MakeConfig(
        std::string(IsIncompressible<Indices>() ? "SOLVER= INC_RANS\nVISCOSITY_MODEL= CONSTANT_VISCOSITY\n" : "SOLVER= RANS\n") +
        "KIND_TURB_MODEL= SA\n"
        "REYNOLDS_NUMBER= 5e6\n"
        "MUSCL_FLOW= YES\n"
        "SLOPE_LIMITER_FLOW= VENKATAKRISHNAN\n");
    flow = MakeFlow<Indices>(nPoint, nDim, config.get());
    turb.reset(new CTurbSAVariable(1e-5, 0.0, nPoint, nDim, 1, config.get()));

    std::mt19937_64 gen(seed);
    std::uniform_real_distribution<double> uni(0.0, 1.0), sgn(-1.0, 1.0);

    massFlux.resize(nEdge);
    for (size_t iEdge = 0; iEdge < nEdge; ++iEdge) massFlux(iEdge) = 1e-3 * sgn(gen);

    dist.resize(nPoint);
    roughness.resize(nPoint);
    volume.resize(nPoint);
    flowDt.resize(nPoint);
    cflTurb.resize(nPoint);
    cflFlow.resize(nPoint);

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

      auto& gradRecon = flow->GetGradient_Reconstruction();
      auto& gradPrim = flow->GetGradient_Primitive();
      for (size_t iRow = 0; iRow < nGradRows; ++iRow) {
        for (size_t iDim = 0; iDim < nDim; ++iDim) {
          gradRecon(iPoint, iRow, iDim) = 300 * sgn(gen);
          gradPrim(iPoint, iRow, iDim) = 300 * sgn(gen);
        }
        flow->GetLimiter_Primitive()(iPoint, iRow) = uni(gen);
      }

      /*--- SA: nu tilde of a few times the laminar viscosity, some are negative. ---*/
      const double nu = mu / rho;
      turb->GetSolution()(iPoint, 0) = nu * (uni(gen) < 0.25 ? -1.0 - 3.0 * uni(gen) : 10.0 * uni(gen));
      for (size_t iDim = 0; iDim < nDim; ++iDim) {
        turb->GetGradient()(iPoint, 0, iDim) = 1e-3 * sgn(gen);
        turb->GetGradient_Reconstruction()(iPoint, 0, iDim) = 1e-3 * sgn(gen);
      }
      turb->GetLimiter()(iPoint, 0) = uni(gen);

      /*--- Geometry of the source and the time step. Some points are at the wall or have a zero time step. ---*/
      dist[iPoint] = (iPoint % 11 == 0) ? 0.0 : 1e-4 + 0.1 * uni(gen);
      roughness[iPoint] = (iPoint % 5 == 0) ? 1e-4 * uni(gen) : 0.0;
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

/*--- The device object for a state: the geometry, the colouring of the first fit, an arbitrary index of the L blocks. ---*/
template <size_t nDim, class Indices = CompIndices>
struct Fixture {
  State<nDim, Indices> state;
  std::vector<uint32_t> toLower;
  std::unique_ptr<sa_gpu::CTurbSADevice> device;

  Fixture(CGeometry& geometry, const CConfig& config, const sa_gpu::Setup& setup, unsigned seed, bool shuffle = true)
      : state(geometry, seed) {
    const size_t nEdge = geometry.GetnEdge();
    toLower.resize(nEdge);
    std::iota(toLower.begin(), toLower.end(), 0u);
    if (shuffle) {
      std::mt19937_64 gen(99);
      std::shuffle(toLower.begin(), toLower.end(), gen);
    }
    device.reset(new sa_gpu::CTurbSADevice(geometry.GetDevice(&config), setup, nEdge, geometry.edges->GetNodePtr(0),
                                           geometry.edges->GetNodePtr(1), toLower.data(), {}, state.dist.data(),
                                           state.roughness.data(), true));
  }
};

template <class Indices>
sa_gpu::Setup MakeSetup(unsigned nDim, sa_gpu::Variant variant, bool ft2, bool rotation) {
  sa_gpu::Setup setup;
  setup.nDim = nDim;
  setup.incompressible = IsIncompressible<Indices>();
  setup.variant = variant;
  setup.ft2 = ft2;
  setup.rotation = rotation;
  setup.sa.negativeSA = (variant == sa_gpu::Variant::NEGATIVE);
  return setup;
}

/*--- Device copies of the flow arrays, as views. ---*/
template <size_t nDim, class Indices = CompIndices>
struct DeviceFlow {
  DeviceCopy<double> prim, gradPrim, gradRecon, limiter, massFlux, dt;
  sa_gpu::FlowInputs inputs;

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

/*============================================================================================================
 * (2) Points.
 *============================================================================================================*/

template <size_t nDim, class Omega, class Ft2, class ModVort, class RFunc, class Terms, class Indices = CompIndices>
void CheckPointSource(CGeometry& geometry, const CConfig& config, sa_gpu::Variant variant, bool ft2, bool rotation,
                      const std::string& name) {
  Fixture<nDim, Indices> f(geometry, config, MakeSetup<Indices>(nDim, variant, ft2, rotation), 555 + nDim);
  auto& s = f.state;
  DeviceFlow<nDim, Indices> flow(s);
  auto& device = *f.device;

  Upload(device.Solution(), std::vector<double>(s.turb->GetSolution().data(), s.turb->GetSolution().data() + s.nPoint));
  Upload(device.Gradient(), std::vector<double>(s.turb->GetGradient().data(), s.turb->GetGradient().data() + s.nPoint * nDim));

  const size_t nPoint = s.nPoint, nDomain = geometry.GetnPointDomain();
  const unsigned velIdx = Indices(nDim, 0).Velocity();

  /*--- Vorticity and strain rate. ---*/
  device.ComputeVorticityStrain(flow.inputs);
  const auto dVort = DownloadArray(device.Vorticity(), 3 * nPoint), dStrain = DownloadArray(device.StrainMag(), nPoint);
  std::vector<double> hVort(3 * nPoint), hStrain(nPoint);
  for (size_t iPoint = 0; iPoint < nPoint; ++iPoint) {
    const HostRows grad{&s.flow->GetGradient_Primitive()(iPoint, velIdx, 0), nDim};
    ComputeVorticityAtPoint(nDim, grad, &hVort[3 * iPoint]);
    ComputeStrainMagAtPoint(nDim, false, grad, s.flow->GetVelocity(iPoint, 1), 0.0, hStrain[iPoint]);
  }
  const auto dv = CompareField(hVort, dVort), ds = CompareField(hStrain, dStrain);

  /*--- Source: residual and diagonal start from zero. ---*/
  Upload(device.Solution(), std::vector<double>(s.turb->GetSolution().data(), s.turb->GetSolution().data() + nPoint));
  DeviceCopy<double> dRes(std::vector<double>(nPoint, 0.0)), dDiag(std::vector<double>(nPoint, 0.0));
  ef_device::AssemblyTargets targets;
  targets.residual = dRes.get();
  targets.diagonal = dDiag.get();
  device.ComputeSourceResidual(flow.inputs, true, targets);
  const auto res = dRes.Download(), diag = dDiag.Download();

  std::vector<double> hRes(nPoint, 0.0), hDiag(nPoint, 0.0);
  for (size_t iPoint = 0; iPoint < nDomain; ++iPoint) {
    const double rho = s.flow->GetPrimitive(iPoint, nDim + 2), mu = s.flow->GetPrimitive(iPoint, nDim + 5);
    const HostRows velGrad{&s.flow->GetGradient_Primitive()(iPoint, velIdx, 0), nDim};
    double residual, jacobian;
    double dist = s.dist[iPoint];
    dist += 0.03 * s.roughness[iPoint];
    double gradNue[3];
    for (size_t iDim = 0; iDim < nDim; ++iDim) gradNue[iDim] = s.turb->GetGradient()(iPoint, 0, iDim);
    SASourceResidual<Omega, Ft2, ModVort, RFunc, Terms>(rotation, s.turb->GetSolution()(iPoint, 0), mu / rho, dist,
                                                        s.roughness[iPoint], hStrain[iPoint], &hVort[3 * iPoint], nDim,
                                                        velGrad, gradNue, s.volume[iPoint], residual, jacobian);
    hRes[iPoint] -= residual;
    hDiag[iPoint] -= jacobian;
  }
  /*--- Halo rows are not touched. ---*/
  for (size_t iPoint = nDomain; iPoint < nPoint; ++iPoint) {
    CHECK(res[iPoint] == 0.0);
    CHECK(diag[iPoint] == 0.0);
  }
  const auto dr = CompareField(hRes, res), dd = CompareField(hDiag, diag);

  std::cout << std::scientific << std::setprecision(2) << (IsIncompressible<Indices>() ? "inc. " : "") << "SA " << nDim << "D " << name
            << ": device vs host max rel. diff to the field maximum vorticity " << dv.Rel() << " strain " << ds.Rel()
            << " source residual " << dr.Rel() << " Jacobian " << dd.Rel() << " (bitwise " << dr.nBitwise << "/"
            << dr.nTotal << ")" << std::endl;
  CHECK(dv.Rel() <= kTolerance);
  CHECK(ds.Rel() <= kTolerance);
  CHECK(dr.Rel() <= kTolerance);
  CHECK(dd.Rel() <= kTolerance);
  CHECK(dr.fieldMax > 0.0);
}

template <size_t nDim, class Indices = CompIndices>
void CheckPointsAll(CGeometry& geometry, const CConfig& config) {
  using namespace detail;
  for (auto rot : {false, true}) {
    const std::string tag = rot ? " rotation" : "";
    CheckPointSource<nDim, Omega::Bsl, ft2::Zero, ModVort::Bsl, r::Bsl, SourceTerms::Bsl, Indices>(
        geometry, config, sa_gpu::Variant::BASELINE, false, rot, "baseline" + tag);
    CheckPointSource<nDim, Omega::Bsl, ft2::Nonzero, ModVort::Bsl, r::Bsl, SourceTerms::Bsl, Indices>(
        geometry, config, sa_gpu::Variant::BASELINE, true, rot, "baseline ft2" + tag);
    CheckPointSource<nDim, Omega::Bsl, ft2::Nonzero, ModVort::Neg, r::Bsl, SourceTerms::Neg, Indices>(
        geometry, config, sa_gpu::Variant::NEGATIVE, true, rot, "NEGATIVE, WITHFT2" + tag);
    CheckPointSource<nDim, Omega::Bsl, ft2::Zero, ModVort::Neg, r::Bsl, SourceTerms::Neg, Indices>(
        geometry, config, sa_gpu::Variant::NEGATIVE, false, rot, "NEGATIVE, EXPERIMENTAL" + tag);
    CheckPointSource<nDim, Omega::Edw, ft2::Zero, ModVort::Edw, r::Edw, SourceTerms::Bsl, Indices>(
        geometry, config, sa_gpu::Variant::EDWARDS, false, rot, "Edwards" + tag);
  }
}

/*--- Eddy viscosity, time step, Vol/dt. ---*/
template <size_t nDim, class Indices = CompIndices>
void CheckPointsOther(CGeometry& geometry, const CConfig& config) {
  for (auto negative : {false, true}) {
    Fixture<nDim, Indices> f(geometry, config,
                    MakeSetup<Indices>(nDim, negative ? sa_gpu::Variant::NEGATIVE : sa_gpu::Variant::BASELINE, negative, false),
                    777 + nDim);
    auto& s = f.state;
    DeviceFlow<nDim, Indices> flow(s);
    auto& device = *f.device;
    const size_t nPoint = s.nPoint, nDomain = geometry.GetnPointDomain();

    Upload(device.Solution(), std::vector<double>(s.turb->GetSolution().data(), s.turb->GetSolution().data() + nPoint));

    /*--- Eddy viscosity, all the points. ---*/
    device.ComputeEddyViscosity(flow.inputs);
    const auto muT = DownloadArray(device.EddyViscosity(), nPoint);
    std::vector<double> hMuT(nPoint);
    for (size_t iPoint = 0; iPoint < nPoint; ++iPoint) {
      hMuT[iPoint] = SAEddyViscosity(negative, s.flow->GetPrimitive(iPoint, nDim + 2),
                                     s.flow->GetPrimitive(iPoint, nDim + 5), s.turb->GetSolution()(iPoint, 0),
                                     s.roughness[iPoint], s.dist[iPoint]);
    }
    const auto dMu = CompareField(hMuT, muT);

    /*--- Time step of the domain points. ---*/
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

    /*--- Vol/dt on the diagonal, the identity (and a zero residual) where the time step is zero. ---*/
    std::vector<double> diag0(nPoint), res0(nPoint);
    for (size_t iPoint = 0; iPoint < nPoint; ++iPoint) {
      diag0[iPoint] = 2.0 + 0.01 * iPoint;
      res0[iPoint] = 1.0 + 0.001 * iPoint;
    }
    DeviceCopy<double> dDiag(diag0), dRes(res0), dInc(res0);
    device.PrepareImplicitSystem(dDiag.get(), dRes.get(), dInc.get());
    const auto diag = dDiag.Download(), res = dRes.Download();
    std::vector<double> hDiag = diag0, hRes = res0;
    for (size_t iPoint = 0; iPoint < nDomain; ++iPoint) {
      if (hDt[iPoint] != 0.0) {
        hDiag[iPoint] += (geometry.nodes->GetVolume(iPoint) + geometry.nodes->GetPeriodicVolume(iPoint)) / hDt[iPoint];
      } else {
        hDiag[iPoint] = 1.0;
        hRes[iPoint] = 0.0;
      }
    }
    /*--- The right hand side of the system is -(residual), the halo rows of it are zero. ---*/
    for (size_t iPoint = 0; iPoint < nPoint; ++iPoint) hRes[iPoint] = iPoint < nDomain ? -hRes[iPoint] : 0.0;
    const auto dDiagDiff = CompareField(hDiag, diag), dResDiff = CompareField(hRes, res);

    std::cout << std::scientific << std::setprecision(2) << (IsIncompressible<Indices>() ? "inc. " : "") << "SA " << nDim << "D " << (negative ? "negative" : "baseline")
              << ": device vs host max rel. diff to the field maximum eddy viscosity " << dMu.Rel() << " time step "
              << dDt.Rel() << " Vol/dt diagonal " << dDiagDiff.Rel() << " (" << nZero << " zero time steps)" << std::endl;
    CHECK(dMu.Rel() <= kTolerance);
    CHECK(dDt.Rel() <= kTolerance);
    CHECK(dDiagDiff.Rel() <= kTolerance);
    CHECK(dResDiff.maxAbs == 0.0);
    CHECK(nZero > 0);
    CHECK(dMu.fieldMax > 0.0);
  }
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
                          const sf::ScalarFluxParams& params, const sgpu::SAEdgeParams& sa,
                          const std::vector<std::vector<uint32_t>>& colors) {
  using Scheme = sgpu::CScalarFlux_SA<su2double, Indices, nDim, 1>;
  const Scheme flux(params, Indices(nDim, 0), sa);
  const sgpu::EdgeSide<CTurbSAVariable> side{*s.turb, s.flow.get(), CMatrixView<const su2double>(s.geometry.nodes->GetCoord()),
                                       CMatrixView<const su2double>()};

  HostSystem h;
  h.res.assign(s.nPoint, 0.0);
  h.diag.assign(s.nPoint, 0.0);
  h.lower.assign(s.nEdge, 0.0);
  h.upper.assign(s.nEdge, 0.0);

  for (const auto& color : colors) {
    for (auto iEdge : color) {
      const auto iPoint = s.geometry.edges->GetNode(iEdge, 0), jPoint = s.geometry.edges->GetNode(iEdge, 1);
      const auto normal = gatherVariables<nDim>(static_cast<unsigned long>(iEdge), s.geometry.edges->GetNormal());
      const double massFlux = opt.boundedScalar ? s.massFlux(iEdge) : 0.0;
      const auto r = flux.ComputeFlux(opt, iPoint, side, jPoint, side, normal, massFlux);
      h.res[iPoint] += r.flux_i(0);
      h.res[jPoint] += r.flux_j(0);
      if (opt.implicit) {
        h.diag[iPoint] += r.jac_ii(0, 0);
        h.diag[jPoint] += r.jac_jj(0, 0);
        h.upper[iEdge] = r.jac_ij(0, 0);
        h.lower[toLower[iEdge]] = r.jac_ji(0, 0);
      }
      if (opt.boundedScalar) {
        h.res[iPoint] += s.turb->GetSolution()(iPoint, 0) * (-massFlux);
        h.res[jPoint] += s.turb->GetSolution()(jPoint, 0) * massFlux;
        if (opt.implicit) {
          h.diag[iPoint] += -massFlux;
          h.diag[jPoint] += massFlux;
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
                const sf::ScalarFluxParams& params, bool negative, bool badColoring) {
  const auto setup = MakeSetup<Indices>(nDim, negative ? sa_gpu::Variant::NEGATIVE : sa_gpu::Variant::BASELINE, false, false);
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

  sa_gpu::CTurbSADevice device(geometry.GetDevice(&config), setup, nEdge, geometry.edges->GetNodePtr(0),
                               geometry.edges->GetNodePtr(1), toLower.data(), hostColors, s.dist.data(),
                               s.roughness.data(), true);
  CHECK(device.ColoringRebuilt() == badColoring);

  /*--- The state of SA on the device, the flow arrays. ---*/
  const size_t nPoint = s.nPoint;
  auto vec = [](const double* p, size_t n) { return std::vector<double>(p, p + n); };
  Upload(device.Solution(), vec(s.turb->GetSolution().data(), nPoint));
  Upload(device.Gradient(), vec(s.turb->GetGradient().data(), nPoint * nDim));
  Upload(device.GradRecon(), vec(s.turb->GetGradient_Reconstruction().data(), nPoint * nDim));
  Upload(device.Limiter(), vec(s.turb->GetLimiter().data(), nPoint));
  DeviceFlow<nDim, Indices> flow(s);

  /*--- Poisoned targets, to prove that the kernel clears the residual and the diagonal and overwrites the blocks. ---*/
  DeviceCopy<double> dRes(std::vector<double>(nPoint, 7.0)), dDiag(std::vector<double>(nPoint, 7.0));
  DeviceCopy<double> dLower(std::vector<double>(nEdge, 7.0)), dUpper(std::vector<double>(nEdge, 7.0));
  ef_device::AssemblyTargets targets{dRes.get(), dDiag.get(), dLower.get(), dUpper.get(), nEdge, nEdge};

  sa_gpu::EdgeInputs edge;
  edge.opt = opt;
  edge.params = params;
  REQUIRE(device.ComputeEdgeResidual(flow.inputs, edge, targets, ef_device::ClearMode::DIAGONAL));

  const auto host = AssembleOnHost<nDim, Indices>(s, toLower, opt, params, setup.sa, colors);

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

  std::cout << std::scientific << std::setprecision(2) << (IsIncompressible<Indices>() ? "inc. " : "") << "SA edge assembly " << nDim << "D " << name << " ("
            << device.NumColors() << " colors" << (badColoring ? ", rebuilt" : "") << ", " << nEdge
            << " edges): device vs host max rel. diff to the array maximum residual " << dr.Rel() << " D " << dd.Rel()
            << " U " << du.Rel() << " L " << dl.Rel() << std::endl;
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
  CheckEdges<nDim, Indices>(geometry, config, "1st order SA-neg", InteriorOptions(false), p, true, false);
  CheckEdges<nDim, Indices>(geometry, config, "1st order SA-neg, rebuilt colouring", InteriorOptions(false), p, true, true);

  p.limiterType = LIMITER::VENKATAKRISHNAN;
  p.musclFlow = true;
  CheckEdges<nDim, Indices>(geometry, config, "MUSCL, MUSCL velocity, SA-neg", InteriorOptions(true), p, true, false);
  p.musclFlow = false;
  CheckEdges<nDim, Indices>(geometry, config, "MUSCL, SA", InteriorOptions(true), p, false, false);
  p.limiterType = LIMITER::NONE;
  CheckEdges<nDim, Indices>(geometry, config, "MUSCL no limiter, SA", InteriorOptions(true), p, false, false);

  auto opt = InteriorOptions(true);
  opt.boundedScalar = true;
  p.limiterType = LIMITER::VENKATAKRISHNAN;
  CheckEdges<nDim, Indices>(geometry, config, "bounded scalar", opt, p, true, false);

  opt = InteriorOptions(true);
  opt.implicit = false;
  CheckEdges<nDim, Indices>(geometry, config, "explicit", opt, p, true, false);
}

/*============================================================================================================
 * (4) Boundaries: the flux against a ghost state (far field, inlet, outlet), the strong wall.
 *============================================================================================================*/

const char* KindName(sa_gpu::GhostKind kind) {
  switch (kind) {
    case sa_gpu::GhostKind::FAR_FIELD: return "far field";
    case sa_gpu::GhostKind::INLET: return "inlet";
    default: return "outlet";
  }
}

/*
 * The flux of a marker of the device against the host: CScalarSolver::BoundaryFluxResidual for the same ghost rows (the
 * variable classes, the convective one sided options of ScalarFluxOptions::BoundaryConvective) with, for the bounded
 * scalar, CScalarSolver::BoundedScalarBCFlux before it. The device adds to what the residual and the diagonal hold.
 */
template <size_t nDim, class Indices = CompIndices>
void CheckGhost(CGeometry& geometry, const CConfig& config, sa_gpu::GhostKind kind, bool bounded, bool implicit,
                bool negative) {
  const auto setup = MakeSetup<Indices>(nDim, negative ? sa_gpu::Variant::NEGATIVE : sa_gpu::Variant::BASELINE, false, false);
  Fixture<nDim, Indices> f(geometry, config, setup, 777 + nDim);
  auto& s = f.state;
  auto& device = *f.device;
  DeviceFlow<nDim, Indices> flow(s);
  constexpr size_t nPrim = nDim + (IsIncompressible<Indices>() ? 10 : 9);
  const size_t nPoint = s.nPoint, nEdge = s.nEdge, nPointDomain = geometry.GetnPointDomain();
  const double farFieldSolution = 4.2e-5;

  auto vec = [](const double* p, size_t n) { return std::vector<double>(p, p + n); };
  Upload(device.Solution(), vec(s.turb->GetSolution().data(), nPoint));

  /*--- The vertices: every fifth domain point, an outward normal and a ghost state of each. ---*/
  std::mt19937_64 gen(31 + nDim + static_cast<unsigned>(kind));
  std::uniform_real_distribution<double> uni(0.0, 1.0), sgn(-1.0, 1.0);
  std::vector<unsigned long> points;
  for (size_t p = 2; p < nPointDomain; p += 5) points.push_back(p);
  const size_t n = points.size();
  REQUIRE(n > 4);

  std::vector<double> normalVec(n * nDim), primRows(n * nPrim), solVec(n);
  su2activematrix normals(n, nDim);
  const Indices idx(nDim, 0);
  for (size_t k = 0; k < n; ++k) {
    for (size_t iDim = 0; iDim < nDim; ++iDim) {
      normalVec[k * nDim + iDim] = 0.01 * sgn(gen);
      normals(k, iDim) = normalVec[k * nDim + iDim];
    }
    for (size_t j = 0; j < nPrim; ++j) primRows[k * nPrim + j] = 0.5 + uni(gen);
    primRows[k * nPrim + idx.Density()] = 0.8 + 0.4 * uni(gen);
    for (size_t iDim = 0; iDim < nDim; ++iDim) primRows[k * nPrim + idx.Velocity() + iDim] = 200 * sgn(gen);
    solVec[k] = 1e-5 * (0.2 + 8.0 * uni(gen));
  }
  const size_t marker = device.AddGhostMarker(kind, n, points.data(), normalVec.data(), nPrim, farFieldSolution);
  device.SetGhostState(marker, primRows.data(), kind == sa_gpu::GhostKind::INLET ? solVec.data() : nullptr);

  /*--- Targets with something in them: the boundary adds. ---*/
  std::vector<double> res0(nPoint), diag0(nPoint);
  for (size_t i = 0; i < nPoint; ++i) {
    res0[i] = sgn(gen);
    diag0[i] = 1.0 + uni(gen);
  }
  DeviceCopy<double> dRes(res0), dDiag(diag0);
  DeviceCopy<double> dLower(std::vector<double>(nEdge, 7.0)), dUpper(std::vector<double>(nEdge, 7.0));
  ef_device::AssemblyTargets targets{dRes.get(), dDiag.get(), dLower.get(), dUpper.get(), nEdge, nEdge};

  ScalarFluxOptions opt;
  opt.implicit = implicit;
  opt.oneSided = true;
  opt.boundedScalar = bounded;
  sa_gpu::EdgeInputs edge;
  edge.opt = opt;
  device.ApplyGhostFlux(marker, flow.inputs, edge, targets);

  /*--- The host. ---*/
  using Scheme = sgpu::CScalarFlux_SA<su2double, Indices, nDim, 1>;
  const Scheme flux(edge.params, idx, setup.sa);
  CTurbSAVariable ghostTurb(1e-5, 0.0, n, nDim, 1, s.config.get());
  const auto ghostFlowNodes = MakeFlow<Indices>(n, nDim, s.config.get());
  CFlowVariable& ghostFlow = *ghostFlowNodes;
  for (size_t k = 0; k < n; ++k) {
    for (size_t j = 0; j < nPrim; ++j) ghostFlow.SetPrimitive(k, j, primRows[k * nPrim + j]);
    const double value = (kind == sa_gpu::GhostKind::FAR_FIELD) ? farFieldSolution
                         : (kind == sa_gpu::GhostKind::INLET)   ? solVec[k]
                                                                 : s.turb->GetSolution()(points[k], 0);
    ghostTurb.GetSolution()(k, 0) = value;
  }
  const CMatrixView<const su2double> coord(s.geometry.nodes->GetCoord());
  const sgpu::EdgeSide<CTurbSAVariable> side_i{*s.turb, s.flow.get(), coord, CMatrixView<const su2double>()};
  const sgpu::EdgeSide<CTurbSAVariable> side_j{ghostTurb, &ghostFlow, coord, CMatrixView<const su2double>()};

  std::vector<double> hRes = res0, hDiag = diag0;
  for (size_t k = 0; k < n; ++k) {
    const auto i = points[k];
    const auto normal = gatherVariables<nDim>(k, normals);
    double massFlux = 0.0;
    if (bounded) {
      double dotProduct = 0.0;
      for (size_t iDim = 0; iDim < nDim; ++iDim) dotProduct += primRows[k * nPrim + idx.Velocity() + iDim] * normals(k, iDim);
      /*--- The solver reads the density of the solution (flowNodes->GetDensity), the kernel that of the primitives: the
       *    same value in a run (the primitives are computed from the solution), different here, where the primitives
       *    are random. ---*/
      massFlux = s.flow->GetPrimitive()(i, idx.Density()) * dotProduct;
      hRes[i] += s.turb->GetSolution()(i, 0) * (-massFlux);
      if (implicit) hDiag[i] += -massFlux;
    }
    const auto r = flux.ComputeFlux(opt, i, side_i, k, side_j, normal, massFlux);
    hRes[i] += r.flux_i(0);
    if (implicit) hDiag[i] += r.jac_ii(0, 0);
  }

  const auto dr = CompareField(hRes, dRes.Download());
  const auto dd = CompareField(hDiag, dDiag.Download());
  std::cout << std::scientific << std::setprecision(2) << (IsIncompressible<Indices>() ? "inc. " : "") << "SA ghost boundary " << nDim << "D " << KindName(kind)
            << (bounded ? ", bounded scalar" : "") << (implicit ? "" : ", explicit") << " (" << n
            << " vertices): device vs host max rel. diff to the array maximum residual " << dr.Rel() << " diagonal "
            << dd.Rel() << std::endl;
  CHECK(dr.Rel() <= kTolerance);
  CHECK(dd.Rel() <= kTolerance);
  /*--- Something was added. ---*/
  CHECK(CompareField(res0, dRes.Download()).maxAbs > 0.0);
  /*--- The matrix off the diagonal is not touched. ---*/
  for (double x : dUpper.Download()) CHECK(x == 7.0);
  for (double x : dLower.Download()) CHECK(x == 7.0);
}

template <size_t nDim, class Indices = CompIndices>
void CheckGhostAll(CGeometry& geometry, const CConfig& config) {
  for (auto kind : {sa_gpu::GhostKind::FAR_FIELD, sa_gpu::GhostKind::INLET, sa_gpu::GhostKind::OUTLET}) {
    CheckGhost<nDim, Indices>(geometry, config, kind, false, true, true);
    CheckGhost<nDim, Indices>(geometry, config, kind, true, true, false);
  }
  CheckGhost<nDim, Indices>(geometry, config, sa_gpu::GhostKind::FAR_FIELD, false, false, true);
}

/*
 * The strong wall against CSysMatrix::DeleteValsRowi of a host matrix with the pattern of the geometry, filled with
 * random values: the old solution and the residual of the points are zero, the row of the matrix is the one of the
 * identity (diagonal one, the blocks of the row in L and U zero), the others are not touched.
 */
template <size_t nDim, class Indices = CompIndices>
void CheckWall(CGeometry& geometry, const CConfig& config) {
  const size_t nPoint = geometry.GetnPoint(), nEdge = geometry.GetnEdge(), nPointDomain = geometry.GetnPointDomain();
  CSysMatrix<su2double> matrix;
  matrix.Initialize(nPoint, nPointDomain, 1, 1, true, &geometry, &config);
  const auto host = matrix.HostBlockArrays();
  REQUIRE(matrix.EdgeToLowerMap() != nullptr);
  REQUIRE(host.nnzU == nEdge);

  std::mt19937_64 gen(2024 + nDim);
  std::uniform_real_distribution<double> uni(1.0, 2.0);
  std::vector<double> res(nPoint), solOld(nPoint);
  for (size_t i = 0; i < nPoint; ++i) {
    res[i] = uni(gen);
    solOld[i] = uni(gen);
    host.d[i] = uni(gen);
  }
  for (size_t k = 0; k < host.nnzL; ++k) host.l[k] = uni(gen);
  for (size_t k = 0; k < host.nnzU; ++k) host.u[k] = uni(gen);
  const std::vector<double> d0(host.d, host.d + nPoint), l0(host.l, host.l + host.nnzL), u0(host.u, host.u + host.nnzU);

  /*--- Two wall markers (one point in both). ---*/
  std::vector<unsigned long> wallA, wallB;
  for (size_t p = 1; p < nPointDomain; p += 6) wallA.push_back(p);
  for (size_t p = 4; p < nPointDomain; p += 11) wallB.push_back(p);
  wallB.push_back(wallA.front());

  /*--- The CPU: what BC_HeatFlux_Wall does to every point of the markers. ---*/
  std::vector<double> hRes = res, hSolOld = solOld;
  for (const auto* wall : {&wallA, &wallB}) {
    for (auto p : *wall) {
      hSolOld[p] = 0.0;
      hRes[p] = 0.0;
      matrix.DeleteValsRowi(p, 0);
    }
  }
  const std::vector<double> hD(host.d, host.d + nPoint), hL(host.l, host.l + host.nnzL), hU(host.u, host.u + host.nnzU);

  /*--- The device, with the map of the matrix. ---*/
  const auto setup = MakeSetup<Indices>(nDim, sa_gpu::Variant::NEGATIVE, false, false);
  State<nDim, Indices> s(geometry, 99);
  sa_gpu::CTurbSADevice device(geometry.GetDevice(&config), setup, nEdge, geometry.edges->GetNodePtr(0),
                               geometry.edges->GetNodePtr(1), matrix.EdgeToLowerMap(), {}, s.dist.data(),
                               s.roughness.data(), true);
  Upload(device.SolutionOld(), solOld);
  DeviceCopy<double> dRes(res), dDiag(d0), dLower(l0), dUpper(u0);
  ef_device::AssemblyTargets targets{dRes.get(), dDiag.get(), dLower.get(), dUpper.get(), host.nnzL, host.nnzU};
  const auto markerA = device.AddWallMarker(wallA.size(), wallA.data());
  const auto markerB = device.AddWallMarker(wallB.size(), wallB.data());
  device.ApplyWall(markerA, targets, true);
  device.ApplyWall(markerB, targets, true);

  CHECK(CompareField(hSolOld, DownloadArray(device.SolutionOld(), nPoint)).maxAbs == 0.0);
  CHECK(CompareField(hRes, dRes.Download()).maxAbs == 0.0);
  CHECK(CompareField(hD, dDiag.Download()).maxAbs == 0.0);
  CHECK(CompareField(hL, dLower.Download()).maxAbs == 0.0);
  CHECK(CompareField(hU, dUpper.Download()).maxAbs == 0.0);
  /*--- Rows were really deleted. ---*/
  CHECK(CompareField(hL, l0).maxAbs > 0.0);
  CHECK(CompareField(hU, u0).maxAbs > 0.0);

  /*--- Explicit: only the old solution and the residual. ---*/
  DeviceCopy<double> eRes(res), eDiag(d0), eLower(l0), eUpper(u0);
  ef_device::AssemblyTargets explicitTargets{eRes.get(), eDiag.get(), eLower.get(), eUpper.get(), host.nnzL, host.nnzU};
  device.ApplyWall(markerA, explicitTargets, false);
  CHECK(CompareField(d0, eDiag.Download()).maxAbs == 0.0);
  CHECK(CompareField(l0, eLower.Download()).maxAbs == 0.0);
  CHECK(CompareField(u0, eUpper.Download()).maxAbs == 0.0);
  for (auto p : wallA) CHECK(eRes.Download()[p] == 0.0);

  std::cout << "SA wall " << nDim << "D: " << wallA.size() + wallB.size() << " wall points, device rows identical to "
            << "CSysMatrix::DeleteValsRowi (" << nEdge << " edges)." << std::endl;
}

/*============================================================================================================
 * (5) The system and the update.
 *============================================================================================================*/

/*
 * Vol/dt, right hand side, zero guess and norm of the system against CScalarSolver::PrepareImplicitIteration
 * (written out for one equation), then the update against CTurbSolver::ComputeUnderRelaxationFactorHelper (written out)
 * and the CVariable::AddClippedSolution of the host variable, with and without the negative SA.
 */
template <size_t nDim, class Indices = CompIndices>
void CheckSystemAndUpdate(CGeometry& geometry, const CConfig& config, bool negative) {
  const auto setup = MakeSetup<Indices>(nDim, negative ? sa_gpu::Variant::NEGATIVE : sa_gpu::Variant::BASELINE, false, false);
  Fixture<nDim, Indices> f(geometry, config, setup, 1357 + nDim);
  auto& s = f.state;
  auto& device = *f.device;
  DeviceFlow<nDim, Indices> flow(s);
  const size_t nPoint = s.nPoint, nPointDomain = geometry.GetnPointDomain();

  /*--- The time step of the device (some points with a zero time step). ---*/
  device.SetLocalCFL(s.cflTurb.data(), s.cflFlow.data());
  device.ComputeTimeStep(flow.inputs);
  const auto dt = DownloadArray(device.DeltaTime(), nPoint);

  std::mt19937_64 gen(8642 + nDim);
  std::uniform_real_distribution<double> uni(0.0, 1.0), sgn(-1.0, 1.0);
  std::vector<double> diag0(nPoint), res0(nPoint);
  for (size_t i = 0; i < nPoint; ++i) {
    diag0[i] = 1.0 + uni(gen);
    res0[i] = (i % 17 == 3) ? 0.0 : 1e-3 * sgn(gen);
  }
  /*--- One point holds the largest residual, to find it. ---*/
  const size_t pMax = nPointDomain / 2 + 1;
  res0[pMax] = -7.5;

  DeviceCopy<double> dDiag(diag0), dRes(res0), dInc(std::vector<double>(nPoint, 3.0));
  const auto norm = device.PrepareImplicitSystem(dDiag.get(), dRes.get(), dInc.get());

  /*--- The host: CScalarSolver::PrepareImplicitIteration, one equation. ---*/
  std::vector<double> hDiag = diag0, hRes = res0;
  double sumSquares = 0.0, maximum = 0.0;
  size_t maxPoint = 0;
  for (size_t i = 0; i < nPointDomain; ++i) {
    if (dt[i] != 0.0) {
      hDiag[i] += (s.geometry.nodes->GetVolume(i) + s.geometry.nodes->GetPeriodicVolume(i)) / dt[i];
    } else {
      hDiag[i] = 1.0;
      hRes[i] = 0.0;
    }
    hRes[i] = -hRes[i];
    sumSquares += hRes[i] * hRes[i];
    if (std::abs(hRes[i]) > maximum) {
      maximum = std::abs(hRes[i]);
      maxPoint = i;
    }
  }
  for (size_t i = nPointDomain; i < nPoint; ++i) hRes[i] = 0.0;
  CHECK(CompareField(hDiag, dDiag.Download()).maxAbs == 0.0);
  CHECK(CompareField(hRes, dRes.Download()).maxAbs == 0.0);
  for (double x : dInc.Download()) CHECK(x == 0.0);
  CHECK(std::abs(norm.sumSquares - sumSquares) <= 1e-12 * sumSquares);
  CHECK(norm.maximum == maximum);
  CHECK(norm.point == maxPoint);
  CHECK(norm.point == pMax);

  /*--- The update. ---*/
  std::vector<double> solution(nPoint), solOld(nPoint), increment(nPoint);
  for (size_t i = 0; i < nPoint; ++i) {
    const double nu = 1e-5;
    solution[i] = nu * (0.1 + 5.0 * uni(gen));
    solOld[i] = solution[i] * (0.9 + 0.2 * uni(gen));
    /*--- Small, large (limited by the factor) and very negative (clipped) increments. ---*/
    switch (i % 4) {
      case 0: increment[i] = 1e-7 * sgn(gen); break;
      case 1: increment[i] = 1e-4 * sgn(gen); break;
      case 2: increment[i] = -3.0 * solOld[i]; break;
      default: increment[i] = 0.0;
    }
  }
  Upload(device.Solution(), solution);
  Upload(device.SolutionOld(), solOld);
  dInc.Set(increment);
  const double allowable = 0.99, lower = negative ? std::numeric_limits<double>::lowest() : EPS;
  device.UpdateSolution(dInc.get(), !negative, allowable, lower);

  /*--- The host: the helper of the solver for the factor (the variable class for the update). ---*/
  CTurbSAVariable host(1e-5, 0.0, nPoint, nDim, 1, s.config.get());
  std::vector<double> relax(nPoint, 1.0);
  for (size_t i = 0; i < nPointDomain; ++i) {
    host.GetSolution()(i, 0) = solution[i];
    host.SetSolution_Old(i, 0, solOld[i]);
    if (!negative) {
      su2double local = 1.0;
      const su2double ratio = std::fabs(increment[i] / (solution[i] + EPS));
      if (ratio > allowable) local = std::min<su2double>(allowable / ratio, local);
      if (local < 1e-10) local = 0.0;
      relax[i] = local;
    }
    host.SetUnderRelaxation(i, relax[i]);
    host.AddClippedSolution(i, 0, host.GetUnderRelaxation(i) * increment[i], lower, std::numeric_limits<double>::max());
  }
  std::vector<double> hSol(nPoint);
  for (size_t i = 0; i < nPointDomain; ++i) hSol[i] = host.GetSolution()(i, 0);
  std::vector<double> dSol = DownloadArray(device.Solution(), nPoint);
  dSol.resize(nPointDomain);
  hSol.resize(nPointDomain);
  const auto ds = CompareField(hSol, dSol);
  std::cout << std::scientific << std::setprecision(2) << (IsIncompressible<Indices>() ? "inc. " : "") << "SA update " << nDim << "D " << (negative ? "negative" : "baseline")
            << ": device vs host max rel. diff to the field maximum " << ds.Rel() << " (bitwise " << ds.nBitwise << "/"
            << ds.nTotal << ")" << std::endl;
  CHECK(ds.Rel() <= kTolerance);
  CHECK(ds.fieldMax > 0.0);
  if (!negative) {
    auto devRelax = DownloadArray(device.UnderRelaxation(), nPoint);
    devRelax.resize(nPointDomain);
    relax.resize(nPointDomain);
    CHECK(CompareField(relax, devRelax).maxAbs == 0.0);
    bool anyLimited = false, anyZeroOrOne = false;
    for (double x : relax) anyLimited = anyLimited || (x > 0.0 && x < 1.0);
    for (double x : relax) anyZeroOrOne = anyZeroOrOne || x == 1.0;
    CHECK(anyLimited);
    CHECK(anyZeroOrOne);
    /*--- The clip: nothing is below EPS. ---*/
    for (double x : dSol) CHECK(x >= EPS);
  } else {
    /*--- Negative SA: no limiting of the update, and values below zero are allowed. ---*/
    bool anyNegative = false;
    for (double x : dSol) anyNegative = anyNegative || x < 0.0;
    CHECK(anyNegative);
  }
}

}  // namespace

TEST_CASE("SA on the GPU: gradient and limiter of a scalar field (3D)", "[CUDA]") {
  UnitQuadTestCase testCase;
  InitMesh3D(testCase);
  CheckScalarGradientAndLimiterAll<3>(*testCase.geometry, *testCase.config);
}

TEST_CASE("SA on the GPU: gradient and limiter of a scalar field (2D)", "[CUDA]") {
  UnitQuadTestCase testCase;
  InitMesh2D(testCase);
  CheckScalarGradientAndLimiterAll<2>(*testCase.geometry, *testCase.config);
}

TEST_CASE("SA on the GPU: vorticity, strain rate and source per point (3D)", "[CUDA]") {
  UnitQuadTestCase testCase;
  InitMesh3D(testCase);
  CheckPointsAll<3>(*testCase.geometry, *testCase.config);
}

TEST_CASE("SA on the GPU: vorticity, strain rate and source per point (2D)", "[CUDA]") {
  UnitQuadTestCase testCase;
  InitMesh2D(testCase);
  CheckPointsAll<2>(*testCase.geometry, *testCase.config);
}

TEST_CASE("SA on the GPU: eddy viscosity, time step and Vol/dt (3D and 2D)", "[CUDA]") {
  {
    UnitQuadTestCase testCase;
    InitMesh3D(testCase);
    CheckPointsOther<3>(*testCase.geometry, *testCase.config);
  }
  UnitQuadTestCase testCase;
  InitMesh2D(testCase);
  CheckPointsOther<2>(*testCase.geometry, *testCase.config);
}

TEST_CASE("SA on the GPU: assembly of the edge fluxes (3D)", "[CUDA]") {
  UnitQuadTestCase testCase;
  InitMesh3D(testCase);
  CheckEdgesAll<3>(*testCase.geometry, *testCase.config);
}

TEST_CASE("SA on the GPU: assembly of the edge fluxes (2D)", "[CUDA]") {
  UnitQuadTestCase testCase;
  InitMesh2D(testCase);
  CheckEdgesAll<2>(*testCase.geometry, *testCase.config);
}

TEST_CASE("SA on the GPU: far field, inlet and outlet fluxes against a ghost state (3D)", "[CUDA]") {
  UnitQuadTestCase testCase;
  InitMesh3D(testCase);
  CheckGhostAll<3>(*testCase.geometry, *testCase.config);
}

TEST_CASE("SA on the GPU: far field, inlet and outlet fluxes against a ghost state (2D)", "[CUDA]") {
  UnitQuadTestCase testCase;
  InitMesh2D(testCase);
  CheckGhostAll<2>(*testCase.geometry, *testCase.config);
}

TEST_CASE("SA on the GPU: strong wall condition against CSysMatrix::DeleteValsRowi", "[CUDA]") {
  {
    UnitQuadTestCase testCase;
    InitMesh3D(testCase);
    CheckWall<3>(*testCase.geometry, *testCase.config);
  }
  UnitQuadTestCase testCase;
  InitMesh2D(testCase);
  CheckWall<2>(*testCase.geometry, *testCase.config);
}

TEST_CASE("SA on the GPU: system, residual norm, under-relaxation and clipped update (3D and 2D)", "[CUDA]") {
  {
    UnitQuadTestCase testCase;
    InitMesh3D(testCase);
    CheckSystemAndUpdate<3>(*testCase.geometry, *testCase.config, false);
    CheckSystemAndUpdate<3>(*testCase.geometry, *testCase.config, true);
  }
  UnitQuadTestCase testCase;
  InitMesh2D(testCase);
  CheckSystemAndUpdate<2>(*testCase.geometry, *testCase.config, false);
  CheckSystemAndUpdate<2>(*testCase.geometry, *testCase.config, true);
}

TEST_CASE("SA on the GPU, incompressible: vorticity, strain rate and source per point (3D)", "[CUDA]") {
  UnitQuadTestCase testCase;
  InitMesh3D(testCase);
  CheckPointsAll<3, IncIndices>(*testCase.geometry, *testCase.config);
}

TEST_CASE("SA on the GPU, incompressible: vorticity, strain rate and source per point (2D)", "[CUDA]") {
  UnitQuadTestCase testCase;
  InitMesh2D(testCase);
  CheckPointsAll<2, IncIndices>(*testCase.geometry, *testCase.config);
}

TEST_CASE("SA on the GPU, incompressible: eddy viscosity, time step and Vol/dt (3D and 2D)", "[CUDA]") {
  {
    UnitQuadTestCase testCase;
    InitMesh3D(testCase);
    CheckPointsOther<3, IncIndices>(*testCase.geometry, *testCase.config);
  }
  UnitQuadTestCase testCase;
  InitMesh2D(testCase);
  CheckPointsOther<2, IncIndices>(*testCase.geometry, *testCase.config);
}

TEST_CASE("SA on the GPU, incompressible: assembly of the edge fluxes (3D)", "[CUDA]") {
  UnitQuadTestCase testCase;
  InitMesh3D(testCase);
  CheckEdgesAll<3, IncIndices>(*testCase.geometry, *testCase.config);
}

TEST_CASE("SA on the GPU, incompressible: assembly of the edge fluxes (2D)", "[CUDA]") {
  UnitQuadTestCase testCase;
  InitMesh2D(testCase);
  CheckEdgesAll<2, IncIndices>(*testCase.geometry, *testCase.config);
}

TEST_CASE("SA on the GPU, incompressible: far field, inlet and outlet fluxes against a ghost state (3D)", "[CUDA]") {
  UnitQuadTestCase testCase;
  InitMesh3D(testCase);
  CheckGhostAll<3, IncIndices>(*testCase.geometry, *testCase.config);
}

TEST_CASE("SA on the GPU, incompressible: far field, inlet and outlet fluxes against a ghost state (2D)", "[CUDA]") {
  UnitQuadTestCase testCase;
  InitMesh2D(testCase);
  CheckGhostAll<2, IncIndices>(*testCase.geometry, *testCase.config);
}

TEST_CASE("SA on the GPU, incompressible: system, residual norm, under-relaxation and clipped update (3D and 2D)", "[CUDA]") {
  {
    UnitQuadTestCase testCase;
    InitMesh3D(testCase);
    CheckSystemAndUpdate<3, IncIndices>(*testCase.geometry, *testCase.config, false);
    CheckSystemAndUpdate<3, IncIndices>(*testCase.geometry, *testCase.config, true);
  }
  UnitQuadTestCase testCase;
  InitMesh2D(testCase);
  CheckSystemAndUpdate<2, IncIndices>(*testCase.geometry, *testCase.config, false);
  CheckSystemAndUpdate<2, IncIndices>(*testCase.geometry, *testCase.config, true);
}

#endif  // SU2_ENABLE_GEOMETRY_DEVICE
