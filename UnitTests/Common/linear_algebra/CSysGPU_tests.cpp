/*!
 * @file CSysGPU_tests.cpp
 * @brief Unit tests that compare the CUDA linear algebra with the CPU path: CSysVector expressions and
 *        reductions, the block sparse matrix-vector product, the Jacobi, LU-SGS and ILU preconditioners,
 *        and an FGMRES solve. Every test computes the same quantity with ENABLE_CUDA= NO and
 *        ENABLE_CUDA= YES on the same data and compares the results element-wise.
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

#include "catch.hpp"
#include "../../UnitQuadTestCase.hpp"
#include "../../../Common/include/linear_algebra/CSysMatrix.hpp"
#include "../../../Common/include/linear_algebra/CSysSolve.hpp"
#include "../../../Common/include/linear_algebra/CPreconditioner.hpp"
#include "../../../Common/include/linear_algebra/CSysMatrixGPUTest.hpp"
#include "../../../Common/include/linear_algebra/CSysFgmresGPU.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <iomanip>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <type_traits>
#include <vector>

#ifdef SU2_ENABLE_CUDA_KERNELS

namespace {

using TestScalar = su2mixedfloat;
using TestVec = CSysVector<TestScalar>;
using TestMat = CSysMatrix<TestScalar>;

/*--- Largest nVar used here, the block scratch arrays are sized for it. ---*/
constexpr unsigned short kMaxTestVar = 5;

/*--- Relative tolerance for vector expressions, dot products (scaled by the sum of absolute terms, since
 * the device reduction sums in a different order than the host) and the matrix-vector product. The kernels
 * are double precision, the only differences are reordering and possible fused multiply-adds, which stay
 * at a few ulp. ---*/
constexpr double kRelTol = 1e-12;

/*--- The ILU factorization on the device is computed by a fixed number of colored sweeps. With enough
 * sweeps it converges to the exact ILU(0) factors, which are unique for this pattern, so the comparison is
 * against the CPU factorization with a looser tolerance (the fixed point converges geometrically for a
 * diagonally dominant matrix; the rate here is well below 0.1 per sweep). ---*/
constexpr double kIluTol = 1e-10;
constexpr unsigned long kIluSweeps = 50;

/*! @brief Enables device vector expressions for its lifetime, always switches them off again. */
struct DeviceExpressions {
  explicit DeviceExpressions(bool on) { VecExpr::SetUseDeviceExpressions(on); }
  ~DeviceExpressions() { VecExpr::SetUseDeviceExpressions(false); }
};

/*! @brief Builds a config from the default unit test options plus one option line per entry. */
std::unique_ptr<CConfig> MakeConfig(std::initializer_list<std::string> lines) {
  UnitQuadTestCase base;
  for (const auto& line : lines) base.AddOption(line);
  std::stringstream ss(base.config_options);
  cout.rdbuf(nullptr);
  auto config = std::unique_ptr<CConfig>(new CConfig(ss, SU2_COMPONENT::SU2_CFD, false));
  cout.rdbuf(base.orig_buf);
  return config;
}

/*! @brief The 5x5x5 box mesh of the unit tests, used as the sparsity pattern of the matrices. */
struct Mesh {
  UnitQuadTestCase testCase;
  Mesh() {
    testCase.InitConfig();
    testCase.InitGeometry();
  }
  CGeometry* geo() { return testCase.geometry.get(); }
};

std::unique_ptr<TestMat> MakeMatrix(CGeometry* geo, const CConfig* config, unsigned short nVar) {
  auto mat = std::unique_ptr<TestMat>(new TestMat());
  mat->Initialize(geo->GetnPoint(), geo->GetnPointDomain(), nVar, nVar, true, geo, config);
  return mat;
}

/*! @brief Fills a diagonally dominant block matrix on the edge pattern of the mesh, deterministically from seed.
 * The diagonal blocks are 10 * identity plus noise, the off-diagonal blocks are small noise, so every
 * preconditioner is well conditioned. Calling it twice with the same seed gives identical host values. */
void FillDiagonallyDominant(TestMat& mat, CGeometry* geo, unsigned short nVar, unsigned seed) {
  std::mt19937 gen(seed);
  std::uniform_real_distribution<double> noise(-0.2, 0.2);

  su2double blk[kMaxTestVar][kMaxTestVar];
  su2double blk2[kMaxTestVar][kMaxTestVar];
  su2double zero[kMaxTestVar][kMaxTestVar] = {};

  auto randomBlock = [&](su2double (&out)[kMaxTestVar][kMaxTestVar], double diagonal) {
    for (unsigned short i = 0; i < kMaxTestVar; ++i)
      for (unsigned short j = 0; j < kMaxTestVar; ++j) out[i][j] = (i == j ? diagonal : 0.0) + noise(gen);
  };

  mat.SetValZero();
  for (unsigned long iPoint = 0; iPoint < geo->GetnPointDomain(); ++iPoint) {
    randomBlock(blk, 10.0);
    mat.SetBlock2Diag(iPoint, blk);
  }
  for (unsigned long iEdge = 0; iEdge < geo->GetnEdge(); ++iEdge) {
    const auto iPoint = geo->edges->GetNode(iEdge, 0);
    const auto jPoint = geo->edges->GetNode(iEdge, 1);
    randomBlock(blk, 0.0);
    randomBlock(blk2, 0.0);
    mat.SetBlocks(iEdge, iPoint, jPoint, zero, blk, blk2, zero);
  }
}

/*! @brief Deterministic host data in [-1, 1]. */
std::vector<double> RandomHost(unsigned long n, unsigned seed) {
  std::mt19937 gen(seed);
  std::uniform_real_distribution<double> dist(-1.0, 1.0);
  std::vector<double> values(n);
  for (auto& v : values) v = dist(gen);
  return values;
}

TestVec MakeVec(const std::vector<double>& host) {
  TestVec v(static_cast<unsigned long>(host.size()), 0.0);
  for (unsigned long i = 0; i < host.size(); ++i) v[i] = host[i];
  return v;
}

/*! @brief Compares two vectors on their first n entries, the worst relative difference (absolute below 1) must
 * stay within rtol. */
void CheckClose(const TestVec& ref, const TestVec& got, unsigned long n, double rtol) {
  double worstRel = 0.0;
  unsigned long worstIdx = 0;
  for (unsigned long i = 0; i < n; ++i) {
    const double r = SU2_TYPE::GetValue(ref[i]);
    const double g = SU2_TYPE::GetValue(got[i]);
    const double rel = std::fabs(g - r) / std::max(1.0, std::fabs(r));
    if (rel > worstRel) {
      worstRel = rel;
      worstIdx = i;
    }
  }
  INFO("worst relative difference " << worstRel << " at entry " << worstIdx << " of " << n);
  CHECK(worstRel <= rtol);
}

/*! @brief The expression shapes that the device vector kernels are instantiated for (CSysVectorGPU.cu). */
constexpr int kNumExpressions = 13;

void ApplyExpression(int kind, TestVec& R, const TestVec& A, const TestVec& B, const TestVec& C) {
  const TestScalar s1 = 0.7, s2 = -0.3, s3 = 1.25;
  switch (kind) {
    case 0:
      R = s1 * A;
      break;
    case 1:
      R = A * s1;
      break;
    case 2:
      R = A / s1;
      break;
    case 3:
      R = A * s1 + B * s2;
      break;
    case 4:
      R = A * s1 + B * s2 + C * s3;
      break;
    case 5:
      R = A - B;
      break;
    case 6:
      R = s1 * A + B;
      break;
    case 7:
      R = s1 * (A - s2 * B);
      break;
    case 8:
      R = s1 * (A - s2 * B) + C;
      break;
    case 9:
      R = A;
      break;
    case 10:
      R = s1;
      break;
    case 11:
      R = B;
      R -= s1 * A;
      break;
    default:
      R = B;
      R += A * s2;
      break;
  }
}

}  // namespace

TEST_CASE("CSysVector expressions on the device match the CPU", "[LinearAlgebra][CUDA]") {
  const unsigned long sizes[] = {1, 7, 1000, 100003};
  for (const auto n : sizes) {
    const auto A = MakeVec(RandomHost(n, 11));
    const auto B = MakeVec(RandomHost(n, 22));
    const auto C = MakeVec(RandomHost(n, 33));

    for (int kind = 0; kind < kNumExpressions; ++kind) {
      INFO("expression " << kind << ", size " << n);

      TestVec Rcpu(n, 0.0), Rgpu(n, 0.0);
      ApplyExpression(kind, Rcpu, A, B, C);

      /*--- The inputs cross the bus once, the result comes back once. ---*/
      A.HtDTransfer();
      B.HtDTransfer();
      C.HtDTransfer();
      {
        DeviceExpressions on(true);
        ApplyExpression(kind, Rgpu, A, B, C);
      }
      Rgpu.DtHTransfer();

      CheckClose(Rcpu, Rgpu, n, kRelTol);
    }
  }
}

TEST_CASE("CSysVector dot, norm and multiDot on the device match the CPU", "[LinearAlgebra][CUDA]") {
  const unsigned long sizes[] = {1, 7, 1000, 100003};
  for (const auto n : sizes) {
    INFO("size " << n);
    const auto ha = RandomHost(n, 44);
    const auto hb = RandomHost(n, 55);
    const auto A = MakeVec(ha);
    const auto B = MakeVec(hb);

    /*--- Scale of the rounding error: the sum of the absolute terms. ---*/
    double termScale = 0.0;
    for (unsigned long i = 0; i < n; ++i) termScale += std::fabs(ha[i] * hb[i]);

    const double cpuDot = SU2_TYPE::GetValue(A.dot(B));
    const double cpuNorm = SU2_TYPE::GetValue(A.norm());

    A.HtDTransfer();
    B.HtDTransfer();
    double gpuDot = 0.0, gpuNorm = 0.0;
    {
      DeviceExpressions on(true);
      gpuDot = SU2_TYPE::GetValue(A.dot(B));
      gpuNorm = SU2_TYPE::GetValue(A.norm());
    }

    CHECK(std::fabs(gpuDot - cpuDot) <= kRelTol * termScale);
    CHECK(std::fabs(gpuNorm - cpuNorm) <= kRelTol * cpuNorm);

    /*--- Tall matrices V (3 columns) and W (2 columns), one more random set for each. ---*/
    std::vector<TestVec> V, W;
    std::vector<std::vector<double>> hV, hW;
    for (unsigned seed = 100; seed < 103; ++seed) {
      hV.push_back(RandomHost(n, seed));
      V.push_back(MakeVec(hV.back()));
    }
    for (unsigned seed = 200; seed < 202; ++seed) {
      hW.push_back(RandomHost(n, seed));
      W.push_back(MakeVec(hW.back()));
    }

    const su2matrix<TestScalar> cpuM = TestVec::multiDot(V, 0, 3, W, 2);

    for (const auto& v : V) v.HtDTransfer();
    for (const auto& w : W) w.HtDTransfer();
    su2matrix<TestScalar> gpuM;
    {
      DeviceExpressions on(true);
      gpuM = TestVec::multiDot(V, 0, 3, W, 2);
    }

    REQUIRE(cpuM.rows() == 3);
    REQUIRE(cpuM.cols() == 2);
    REQUIRE(gpuM.rows() == 3);
    REQUIRE(gpuM.cols() == 2);
    for (unsigned long i = 0; i < 3; ++i)
      for (unsigned long j = 0; j < 2; ++j) {
        double scale = 0.0;
        for (unsigned long k = 0; k < n; ++k) scale += std::fabs(hV[i][k] * hW[j][k]);
        const double r = SU2_TYPE::GetValue(cpuM(i, j));
        const double g = SU2_TYPE::GetValue(gpuM(i, j));
        INFO("multiDot entry " << i << "," << j);
        CHECK(std::fabs(g - r) <= kRelTol * scale);
      }
  }
}

TEST_CASE("CSysVector multiDot on the device splits requests larger than one launch", "[LinearAlgebra][CUDA]") {
  /*--- Offset into V and {n, m}: one column, too many vectors on the long side (both orientations, as
   * multiDot swaps the operands to keep the long side first), too many entries, too many on both sides. ---*/
  struct Shape {
    size_t i0, n, m;
  };
  const Shape shapes[] = {{0, 600, 1}, {0, 300, 3}, {2, 3, 300}, {1, 40, 40}, {0, 70, 70}, {3, 129, 65}};
  const unsigned long size = 1000;

  for (const auto& shape : shapes) {
    INFO("i0 " << shape.i0 << ", n " << shape.n << ", m " << shape.m);

    std::vector<TestVec> V, W;
    std::vector<std::vector<double>> hV, hW;
    for (size_t i = 0; i < shape.i0 + shape.n; ++i) {
      hV.push_back(RandomHost(size, 1000 + i));
      V.push_back(MakeVec(hV.back()));
    }
    for (size_t j = 0; j < shape.m; ++j) {
      hW.push_back(RandomHost(size, 5000 + j));
      W.push_back(MakeVec(hW.back()));
    }

    const su2matrix<TestScalar> cpuM = TestVec::multiDot(V, shape.i0, shape.n, W, shape.m);

    for (const auto& v : V) v.HtDTransfer();
    for (const auto& w : W) w.HtDTransfer();
    su2matrix<TestScalar> gpuM;
    {
      DeviceExpressions on(true);
      gpuM = TestVec::multiDot(V, shape.i0, shape.n, W, shape.m);
    }

    REQUIRE(gpuM.rows() == shape.n);
    REQUIRE(gpuM.cols() == shape.m);
    for (size_t i = 0; i < shape.n; ++i) {
      for (size_t j = 0; j < shape.m; ++j) {
        double scale = 0.0;
        for (unsigned long k = 0; k < size; ++k) scale += std::fabs(hV[shape.i0 + i][k] * hW[j][k]);
        CHECK(std::fabs(SU2_TYPE::GetValue(gpuM(i, j)) - SU2_TYPE::GetValue(cpuM(i, j))) <= kRelTol * scale);
      }
    }
  }
}

TEST_CASE("CSysVector dot, norm and multiDot on the device are bitwise reproducible", "[LinearAlgebra][CUDA]") {
  /*--- Large enough for the full grid of the reductions (1024 blocks) with several elements per thread, and not a
   * multiple of the block size. The same reduction repeated many times has to give the same bits every time,
   * and match a long double host reference to the rounding error of the sum (scaled by the sum of the absolute
   * terms, which is what bounds it). ---*/
  const unsigned long n = 1000003;
  const int repeats = 50;
  constexpr double kDetTol = 1e-14;

  const auto ha = RandomHost(n, 4401);
  const auto hb = RandomHost(n, 5501);
  const auto A = MakeVec(ha);
  const auto B = MakeVec(hb);
  A.HtDTransfer();
  B.HtDTransfer();

  long double ref = 0.0L, scale = 0.0L;
  for (unsigned long i = 0; i < n; ++i) {
    ref += static_cast<long double>(ha[i]) * hb[i];
    scale += std::fabs(static_cast<long double>(ha[i]) * hb[i]);
  }

  /*--- Single dot product and norm. ---*/
  {
    DeviceExpressions on(true);
    const double dot0 = SU2_TYPE::GetValue(A.dot(B));
    const double norm0 = SU2_TYPE::GetValue(A.norm());
    CHECK(std::fabs(static_cast<long double>(dot0) - ref) <= kDetTol * scale);
    int differing = 0;
    for (int r = 0; r < repeats; ++r) {
      const double dot = SU2_TYPE::GetValue(A.dot(B));
      const double norm = SU2_TYPE::GetValue(A.norm());
      if (std::memcmp(&dot, &dot0, sizeof(double)) != 0) ++differing;
      if (std::memcmp(&norm, &norm0, sizeof(double)) != 0) ++differing;
    }
    CHECK(differing == 0);
  }

  /*--- Multi dot products, with and without the swap of the operands (n < m). ---*/
  struct Shape {
    size_t i0, n, m;
  };
  const Shape shapes[] = {{0, 13, 1}, {0, 2, 6}, {3, 4, 4}};
  std::vector<TestVec> V, W;
  std::vector<std::vector<double>> hV, hW;
  for (unsigned seed = 600; seed < 613; ++seed) {
    hV.push_back(RandomHost(n, seed));
    V.push_back(MakeVec(hV.back()));
  }
  for (unsigned seed = 700; seed < 706; ++seed) {
    hW.push_back(RandomHost(n, seed));
    W.push_back(MakeVec(hW.back()));
  }
  for (const auto& v : V) v.HtDTransfer();
  for (const auto& w : W) w.HtDTransfer();

  DeviceExpressions on(true);
  for (const auto& sh : shapes) {
    INFO("multiDot shape i0=" << sh.i0 << " n=" << sh.n << " m=" << sh.m);
    const su2matrix<TestScalar> first = TestVec::multiDot(V, sh.i0, sh.n, W, sh.m);
    REQUIRE(first.rows() == sh.n);
    REQUIRE(first.cols() == sh.m);

    for (size_t i = 0; i < sh.n; ++i)
      for (size_t j = 0; j < sh.m; ++j) {
        long double r = 0.0L, sc = 0.0L;
        for (unsigned long k = 0; k < n; ++k) {
          const long double t = static_cast<long double>(hV[sh.i0 + i][k]) * hW[j][k];
          r += t;
          sc += std::fabs(t);
        }
        CHECK(std::fabs(static_cast<long double>(SU2_TYPE::GetValue(first(i, j))) - r) <= kDetTol * sc);
      }

    int differing = 0;
    for (int rep = 0; rep < repeats; ++rep) {
      const su2matrix<TestScalar> again = TestVec::multiDot(V, sh.i0, sh.n, W, sh.m);
      for (size_t i = 0; i < sh.n; ++i)
        for (size_t j = 0; j < sh.m; ++j) {
          const double a = SU2_TYPE::GetValue(again(i, j)), b = SU2_TYPE::GetValue(first(i, j));
          if (std::memcmp(&a, &b, sizeof(double)) != 0) ++differing;
        }
    }
    CHECK(differing == 0);
  }
}

static void CheckMatVec(unsigned short nVar) {
  INFO("nVar " << nVar);
  Mesh mesh;
  CGeometry* geo = mesh.geo();
  auto cpuConfig = MakeConfig({"ENABLE_CUDA= NO", "LINEAR_SOLVER_PREC= ILU"});
  auto gpuConfig = MakeConfig({"ENABLE_CUDA= YES", "LINEAR_SOLVER_PREC= ILU"});

  auto matCpu = MakeMatrix(geo, cpuConfig.get(), nVar);
  auto matGpu = MakeMatrix(geo, gpuConfig.get(), nVar);
  FillDiagonallyDominant(*matCpu, geo, nVar, 1001);
  FillDiagonallyDominant(*matGpu, geo, nVar, 1001);

  const unsigned long nPoint = geo->GetnPoint();
  const unsigned long nPointDomain = geo->GetnPointDomain();
  const unsigned long nElm = nPoint * nVar;

  TestVec x(nPoint, nPointDomain, nVar, 0.0);
  const auto hx = RandomHost(nElm, 2002);
  for (unsigned long i = 0; i < nElm; ++i) x[i] = hx[i];

  TestVec yCpu(nPoint, nPointDomain, nVar, 0.0), yGpu(nPoint, nPointDomain, nVar, 0.0);
  matCpu->MatrixVectorProduct(x, yCpu, geo, cpuConfig.get());

  x.HtDTransfer();
  matGpu->HtDTransfer();
  matGpu->MatrixVectorProduct(x, yGpu, geo, gpuConfig.get());
  yGpu.DtHTransfer();

  CheckClose(yCpu, yGpu, nPointDomain * nVar, kRelTol);
}

TEST_CASE("Block sparse matrix-vector product on the device matches the CPU", "[LinearAlgebra][CUDA]") {
  CheckMatVec(1);
  CheckMatVec(4);
  CheckMatVec(5);
}

static void CheckPreconditioner(const std::string& prec, const std::string& gpuOption, unsigned short nVar,
                                double rtol) {
  INFO("preconditioner " << prec << ", nVar " << nVar);
  Mesh mesh;
  CGeometry* geo = mesh.geo();
  auto cpuConfig = MakeConfig({"ENABLE_CUDA= NO", prec});
  auto gpuConfig = MakeConfig({"ENABLE_CUDA= YES", prec, gpuOption});

  auto matCpu = MakeMatrix(geo, cpuConfig.get(), nVar);
  auto matGpu = MakeMatrix(geo, gpuConfig.get(), nVar);
  FillDiagonallyDominant(*matCpu, geo, nVar, 3003);
  FillDiagonallyDominant(*matGpu, geo, nVar, 3003);

  const unsigned long nPoint = geo->GetnPoint();
  const unsigned long nPointDomain = geo->GetnPointDomain();
  const unsigned long nElm = nPoint * nVar;

  TestVec x(nPoint, nPointDomain, nVar, 0.0);
  const auto hx = RandomHost(nElm, 4004);
  for (unsigned long i = 0; i < nElm; ++i) x[i] = hx[i];

  const auto kind = static_cast<ENUM_LINEAR_SOLVER_PREC>(cpuConfig->GetKind_Linear_Solver_Prec());
  TestVec yCpu(nPoint, nPointDomain, nVar, 0.0), yGpu(nPoint, nPointDomain, nVar, 0.0);

  auto precCpu = std::unique_ptr<CPreconditioner<TestScalar>>(
      CPreconditioner<TestScalar>::Create(kind, *matCpu, geo, cpuConfig.get()));
  precCpu->Build();
  (*precCpu)(x, yCpu);

  /*--- The device preconditioner is built from the device copy of the matrix, which the solver uploads
   * before the build (see CSysMatrixVectorProduct). ---*/
  matGpu->HtDTransfer();
  auto precGpu = std::unique_ptr<CPreconditioner<TestScalar>>(
      CPreconditioner<TestScalar>::Create(kind, *matGpu, geo, gpuConfig.get()));
  precGpu->Build();

  /*--- As in CSysSolve, the device preconditioner runs with the vectors on the device and the device
   * expression switch on. Without the switch the wrappers take the host path and never touch the device. ---*/
  x.HtDTransfer();
  {
    DeviceExpressions on(true);
    (*precGpu)(x, yGpu);
  }
  yGpu.DtHTransfer();

  CheckClose(yCpu, yGpu, nPointDomain * nVar, rtol);
}

TEST_CASE("Jacobi preconditioner on the device matches the CPU", "[LinearAlgebra][CUDA]") {
  CheckPreconditioner("LINEAR_SOLVER_PREC= JACOBI", "", 1, kRelTol);
  CheckPreconditioner("LINEAR_SOLVER_PREC= JACOBI", "", 4, kRelTol);
  CheckPreconditioner("LINEAR_SOLVER_PREC= JACOBI", "", 5, kRelTol);
}

TEST_CASE("LU-SGS preconditioner on the device matches the CPU", "[LinearAlgebra][CUDA]") {
  CheckPreconditioner("LINEAR_SOLVER_PREC= LU_SGS", "", 1, kRelTol);
  CheckPreconditioner("LINEAR_SOLVER_PREC= LU_SGS", "", 4, kRelTol);
  CheckPreconditioner("LINEAR_SOLVER_PREC= LU_SGS", "", 5, kRelTol);
}

TEST_CASE("ILU preconditioner on the device converges to the CPU ILU(0)", "[LinearAlgebra][CUDA]") {
  const std::string sweeps = "LINEAR_SOLVER_ILU_GPU_SWEEPS= " + std::to_string(kIluSweeps);
  CheckPreconditioner("LINEAR_SOLVER_PREC= ILU", sweeps, 1, kIluTol);
  CheckPreconditioner("LINEAR_SOLVER_PREC= ILU", sweeps, 4, kIluTol);
  CheckPreconditioner("LINEAR_SOLVER_PREC= ILU", sweeps, 5, kIluTol);
}

TEST_CASE("FGMRES solve on the device matches the CPU", "[LinearAlgebra][CUDA]") {
  const unsigned short nVar = 4;
  Mesh mesh;
  CGeometry* geo = mesh.geo();
  const std::string solver = "LINEAR_SOLVER= FGMRES";
  const std::string prec = "LINEAR_SOLVER_PREC= ILU";
  const std::string error = "LINEAR_SOLVER_ERROR= 1E-10";
  const std::string iter = "LINEAR_SOLVER_ITER= 500";
  const std::string sweeps = "LINEAR_SOLVER_ILU_GPU_SWEEPS= " + std::to_string(kIluSweeps);
  auto cpuConfig = MakeConfig({"ENABLE_CUDA= NO", solver, prec, error, iter});
  auto gpuConfig = MakeConfig({"ENABLE_CUDA= YES", solver, prec, error, iter, sweeps});

  auto matCpu = MakeMatrix(geo, cpuConfig.get(), nVar);
  auto matGpu = MakeMatrix(geo, gpuConfig.get(), nVar);
  FillDiagonallyDominant(*matCpu, geo, nVar, 5005);
  FillDiagonallyDominant(*matGpu, geo, nVar, 5005);

  const unsigned long nPoint = geo->GetnPoint();
  const unsigned long nPointDomain = geo->GetnPointDomain();
  const unsigned long nElm = nPoint * nVar;

  /*--- Manufactured solution, the right hand side is A times it. ---*/
  TestVec xTrue(nPoint, nPointDomain, nVar, 0.0);
  const auto hx = RandomHost(nElm, 6006);
  for (unsigned long i = 0; i < nElm; ++i) xTrue[i] = hx[i];
  TestVec rhs(nPoint, nPointDomain, nVar, 0.0);
  matCpu->MatrixVectorProduct(xTrue, rhs, geo, cpuConfig.get());

  TestVec xCpu(nPoint, nPointDomain, nVar, 0.0), xGpu(nPoint, nPointDomain, nVar, 0.0);

  CSysSolve<TestScalar> solverCpu;
  const auto iterCpu = solverCpu.Solve(*matCpu, rhs, xCpu, geo, cpuConfig.get());

  CSysSolve<TestScalar> solverGpu;
  const auto iterGpu = solverGpu.Solve(*matGpu, rhs, xGpu, geo, gpuConfig.get());

  CHECK(iterCpu < 500);
  CHECK(iterGpu < 500);

  double normTrue = 0.0;
  for (unsigned long i = 0; i < nElm; ++i) normTrue = std::max(normTrue, std::fabs(hx[i]));
  double errCpu = 0.0, errGpu = 0.0;
  for (unsigned long i = 0; i < nElm; ++i) {
    errCpu = std::max(errCpu, std::fabs(SU2_TYPE::GetValue(xCpu[i]) - hx[i]));
    errGpu = std::max(errGpu, std::fabs(SU2_TYPE::GetValue(xGpu[i]) - hx[i]));
  }
  INFO("iterations CPU " << iterCpu << ", GPU " << iterGpu);
  CHECK(errCpu <= 1e-7 * normTrue);
  CHECK(errGpu <= 1e-7 * normTrue);

  /*--- The two solutions are not bitwise equal (different reduction orders), they must agree to the
   * accuracy of the solve. ---*/
  CheckClose(xCpu, xGpu, nPointDomain * nVar, 1e-7);
}

/*! @brief Builds the GPU ILU of a random diagonally dominant matrix twice (the second build refines the first
 * with a different matrix, as in the solver) and applies it to a random vector after each build. Returns both
 * outputs. With legacy = true the old one-block-per-row kernels are used (SU2_GPU_ILU_LEGACY=1 while the
 * graphs are captured), otherwise the packed ones. */
static std::vector<double> RunGpuIlu(bool legacy, unsigned short nVar, unsigned long sweeps) {
  if (legacy) setenv("SU2_GPU_ILU_LEGACY", "1", 1);
  std::vector<double> out;
  {
    Mesh mesh;
    CGeometry* geo = mesh.geo();
    const std::string option = "LINEAR_SOLVER_ILU_GPU_SWEEPS= " + std::to_string(sweeps);
    auto config = MakeConfig({"ENABLE_CUDA= YES", "LINEAR_SOLVER_PREC= ILU", option});
    auto mat = MakeMatrix(geo, config.get(), nVar);
    const unsigned long nPoint = geo->GetnPoint();
    const unsigned long nPointDomain = geo->GetnPointDomain();
    const unsigned long nElm = nPoint * nVar;
    const auto kind = static_cast<ENUM_LINEAR_SOLVER_PREC>(config->GetKind_Linear_Solver_Prec());
    auto prec = std::unique_ptr<CPreconditioner<TestScalar>>(
        CPreconditioner<TestScalar>::Create(kind, *mat, geo, config.get()));

    for (unsigned pass = 0; pass < 2; ++pass) {
      FillDiagonallyDominant(*mat, geo, nVar, 7007 + 13 * pass);
      mat->HtDTransfer();
      prec->Build();

      TestVec x(nPoint, nPointDomain, nVar, 0.0), y(nPoint, nPointDomain, nVar, 0.0);
      const auto hx = RandomHost(nElm, 8008 + pass);
      for (unsigned long i = 0; i < nElm; ++i) x[i] = hx[i];
      x.HtDTransfer();
      {
        DeviceExpressions on(true);
        (*prec)(x, y);
      }
      y.DtHTransfer();
      for (unsigned long i = 0; i < nPointDomain * nVar; ++i) out.push_back(SU2_TYPE::GetValue(y[i]));
    }
  }
  if (legacy) unsetenv("SU2_GPU_ILU_LEGACY");
  return out;
}

TEST_CASE("Packed ILU kernels are bitwise identical to the one-block-per-row kernels", "[LinearAlgebra][CUDA]") {
  /*--- nVar 1, 4 and 5 are the sizes of the solver; 2 and 3 exercise the other packed layouts (8 and 3 rows per
   * warp). Few sweeps leave the factors far from the exact ILU(0), which is where a different operation order
   * would show; the exact result is covered by the test against the CPU above. ---*/
  for (const unsigned short nVar : {1, 2, 3, 4, 5}) {
    for (const unsigned long sweeps : {1ul, 2ul, 4ul}) {
      INFO("nVar " << nVar << ", sweeps " << sweeps);
      const auto ref = RunGpuIlu(true, nVar, sweeps);
      const auto got = RunGpuIlu(false, nVar, sweeps);
      REQUIRE(ref.size() == got.size());
      REQUIRE(!ref.empty());
      CHECK(std::memcmp(ref.data(), got.data(), ref.size() * sizeof(double)) == 0);
      /*--- The test is only meaningful if the result is not trivial. ---*/
      double norm = 0.0;
      for (const double v : got) norm += std::fabs(v);
      CHECK(norm > 0.0);
    }
  }
}

/*--- Sync-free triangular solve. The test problems are block patterns given by the lower neighbours of every row
 * (the upper pattern is the transpose, as in the ILU of a symmetric pattern) with random block values. ---*/

struct TriSolveProblem {
  SU2_GPU_TEST::IluPattern pattern;
  std::vector<TestScalar> valL, valU, valD, rhs;
  unsigned long nRows = 0;
};

/*! @brief lower[i] lists the columns j < i of row i in increasing order. The values are small (the solve is
 * contractive, the results stay in range even over 100k dependent rows), D plays the role of the inverted
 * diagonal blocks. */
TriSolveProblem MakeTriSolveProblem(unsigned nVar, const std::vector<std::vector<uint32_t>>& lower, unsigned seed) {
  TriSolveProblem p;
  const unsigned long n = lower.size();
  const unsigned long bs = nVar * nVar;
  p.nRows = n;
  auto& pat = p.pattern;
  pat.ptrL.assign(1, 0);
  std::vector<std::vector<uint32_t>> upper(n);
  for (unsigned long i = 0; i < n; ++i) {
    for (const auto j : lower[i]) {
      pat.colL.push_back(j);
      upper[j].push_back(static_cast<uint32_t>(i));
    }
    pat.ptrL.push_back(static_cast<uint32_t>(pat.colL.size()));
  }
  pat.ptrU.assign(1, 0);
  for (unsigned long i = 0; i < n; ++i) {
    for (const auto j : upper[i]) pat.colU.push_back(j);
    pat.ptrU.push_back(static_cast<uint32_t>(pat.colU.size()));
  }

  std::mt19937 gen(seed);
  std::uniform_real_distribution<double> small(-0.15, 0.15), diag(-1.0, 1.0);
  p.valL.resize(pat.colL.size() * bs);
  p.valU.resize(pat.colU.size() * bs);
  p.valD.resize(n * bs);
  p.rhs.resize(n * nVar);
  for (auto& v : p.valL) v = small(gen);
  for (auto& v : p.valU) v = small(gen);
  for (auto& v : p.valD) v = diag(gen);
  for (auto& v : p.rhs) v = diag(gen);
  return p;
}

/*! @brief Solves with the level-scheduled and the sync-free kernels, checks bitwise equality over many replays. */
void CheckSyncFreeSolve(unsigned nVar, const std::vector<std::vector<uint32_t>>& lower, unsigned seed, unsigned reps,
                        unsigned warps) {
  const auto p = MakeTriSolveProblem(nVar, lower, seed);
  const auto res = SU2_GPU_TEST::RunIluTriSolve<TestScalar>(nVar, p.nRows, p.pattern, p.valL, p.valU, p.valD, p.rhs,
                                                            reps, warps);
  INFO("nVar " << nVar << ", rows " << p.nRows << ", levels " << res.nLevels << ", chunks " << res.nChunks
                << ", warps " << warps << ", seed " << seed);
  REQUIRE(res.nRuns == reps);
  CHECK(res.nMismatch == 0);
  double norm = 0.0;
  bool finite = true;
  for (const double v : res.reference) {
    norm += std::fabs(v);
    finite = finite && std::isfinite(v);
  }
  CHECK(finite);
  CHECK(norm > 0.0);
}

/*! @brief Every row depends on up to maxNeighbours random rows among the previous window rows. */
std::vector<std::vector<uint32_t>> RandomBanded(unsigned long n, unsigned window, unsigned maxNeighbours,
                                                unsigned seed) {
  std::mt19937 gen(seed);
  std::vector<std::vector<uint32_t>> lower(n);
  for (unsigned long i = 1; i < n; ++i) {
    const unsigned long lo = i > window ? i - window : 0;
    const unsigned k = std::min<unsigned long>(gen() % (maxNeighbours + 1), i - lo);
    for (unsigned a = 0; a < k; ++a) lower[i].push_back(static_cast<uint32_t>(lo + gen() % (i - lo)));
    std::sort(lower[i].begin(), lower[i].end());
    lower[i].erase(std::unique(lower[i].begin(), lower[i].end()), lower[i].end());
  }
  return lower;
}

TEST_CASE("Sync-free ILU triangular solve is bitwise identical to the level-scheduled one", "[LinearAlgebra][CUDA]") {
  for (const unsigned nVar : {1u, 2u, 3u, 4u, 5u}) {
    /*--- Many levels: random neighbours within a window of 40 rows. ---*/
    CheckSyncFreeSolve(nVar, RandomBanded(6000, 40, 4, 11 + nVar), 100 + nVar, 60, 0);
    /*--- Neighbours anywhere before the row (fewer, irregular levels). ---*/
    CheckSyncFreeSolve(nVar, RandomBanded(30000, 30000, 6, 21 + nVar), 200 + nVar, 40, 0);
    /*--- Also with very few warps: one warp, then three, must neither deadlock nor change a bit. ---*/
    CheckSyncFreeSolve(nVar, RandomBanded(3000, 25, 3, 31 + nVar), 300 + nVar, 8, 1);
    CheckSyncFreeSolve(nVar, RandomBanded(3000, 25, 3, 41 + nVar), 400 + nVar, 8, 3);
  }
}

TEST_CASE("Sync-free ILU triangular solve on a deep chain and on wide levels", "[LinearAlgebra][CUDA]") {
  for (const unsigned nVar : {1u, 2u, 3u, 4u, 5u}) {
    /*--- Bidiagonal matrix, 100k levels of one row: the longest possible dependency chain. ---*/
    {
      std::vector<std::vector<uint32_t>> lower(100000);
      for (uint32_t i = 1; i < lower.size(); ++i) lower[i].push_back(i - 1);
      CheckSyncFreeSolve(nVar, lower, 500 + nVar, 20, 0);
      CheckSyncFreeSolve(nVar, lower, 510 + nVar, 3, 1);
    }
    /*--- 30 levels of 4000 rows, every row depends on up to 4 random rows of the previous level. ---*/
    {
      constexpr unsigned nLevels = 30, width = 4000;
      std::mt19937 gen(600 + nVar);
      std::vector<std::vector<uint32_t>> lower(static_cast<size_t>(nLevels) * width);
      for (unsigned l = 1; l < nLevels; ++l) {
        for (unsigned w = 0; w < width; ++w) {
          auto& row = lower[static_cast<size_t>(l) * width + w];
          const unsigned k = 1 + gen() % 4;
          for (unsigned a = 0; a < k; ++a) row.push_back((l - 1) * width + gen() % width);
          std::sort(row.begin(), row.end());
          row.erase(std::unique(row.begin(), row.end()), row.end());
        }
      }
      CheckSyncFreeSolve(nVar, lower, 700 + nVar, 40, 0);
    }
    /*--- Rows with no neighbours at all (one huge level), and a diagonal-heavy mix. ---*/
    CheckSyncFreeSolve(nVar, std::vector<std::vector<uint32_t>>(5000), 800 + nVar, 10, 0);
  }
}

/*--- Jacobi-iterated ILU triangular solves (LINEAR_SOLVER_ILU_GPU_TRISOLVE= JACOBI). ---*/

/*! @brief The same iteration on the host: forward y(k+1) = b - L y(k) from y(0) = b, then backward x(0) = D y,
 * x(k+1) = D (y - U x(k)), \p sweeps sweeps each, D being the stored (inverted) diagonal blocks. */
std::vector<double> HostJacobiSolve(unsigned nVar, const TriSolveProblem& p, unsigned sweeps) {
  const unsigned long n = p.nRows, bs = nVar * nVar;
  const auto& pat = p.pattern;
  auto offDiagonal = [&](const std::vector<uint32_t>& ptr, const std::vector<uint32_t>& col,
                         const std::vector<TestScalar>& val, const std::vector<double>& x, unsigned long i,
                         unsigned a) {
    double s = 0.0;
    for (auto k = ptr[i]; k < ptr[i + 1]; ++k)
      for (unsigned b = 0; b < nVar; ++b) s += SU2_TYPE::GetValue(val[k * bs + a * nVar + b]) * x[col[k] * nVar + b];
    return s;
  };
  std::vector<double> y(p.rhs.begin(), p.rhs.end()), next(n * nVar);
  for (unsigned s = 0; s < sweeps; ++s) {
    for (unsigned long i = 0; i < n; ++i)
      for (unsigned a = 0; a < nVar; ++a)
        next[i * nVar + a] = SU2_TYPE::GetValue(p.rhs[i * nVar + a]) - offDiagonal(pat.ptrL, pat.colL, p.valL, y, i, a);
    y = next;
  }
  auto applyD = [&](const std::vector<double>& v, unsigned long i, unsigned a) {
    double s = 0.0;
    for (unsigned b = 0; b < nVar; ++b) s += SU2_TYPE::GetValue(p.valD[i * bs + a * nVar + b]) * v[i * nVar + b];
    return s;
  };
  std::vector<double> x(n * nVar), rhs(n * nVar);
  for (unsigned long i = 0; i < n; ++i)
    for (unsigned a = 0; a < nVar; ++a) x[i * nVar + a] = applyD(y, i, a);
  for (unsigned s = 0; s < sweeps; ++s) {
    for (unsigned long i = 0; i < n; ++i)
      for (unsigned a = 0; a < nVar; ++a)
        rhs[i * nVar + a] = y[i * nVar + a] - offDiagonal(pat.ptrU, pat.colU, p.valU, x, i, a);
    for (unsigned long i = 0; i < n; ++i)
      for (unsigned a = 0; a < nVar; ++a) next[i * nVar + a] = applyD(rhs, i, a);
    x = next;
  }
  return x;
}

/*! @brief Largest absolute difference between two vectors, relative to the largest entry of the second. */
double RelativeMaxDifference(const std::vector<double>& a, const std::vector<double>& ref) {
  REQUIRE(a.size() == ref.size());
  double scale = 0.0, diff = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    scale = std::max(scale, std::fabs(ref[i]));
    diff = std::max(diff, std::fabs(a[i] - ref[i]));
  }
  return diff / std::max(scale, 1e-300);
}

TEST_CASE("Jacobi ILU triangular solve equals the host iteration, deterministically", "[LinearAlgebra][CUDA]") {
  for (const unsigned nVar : {1u, 2u, 3u, 4u, 5u}) {
    for (const unsigned sweeps : {1u, 2u, 3u, 5u}) {
      const auto lower = RandomBanded(4000, 40, 4, 900 + nVar);
      const auto p = MakeTriSolveProblem(nVar, lower, 950 + nVar + sweeps);
      /*--- Many replays on the device, all bitwise equal to the first (no atomics, double buffered). ---*/
      const auto res = SU2_GPU_TEST::RunIluJacobi<TestScalar>(nVar, p.nRows, p.pattern, p.valL, p.valU, p.valD, p.rhs,
                                                              sweeps, 25);
      INFO("nVar " << nVar << ", sweeps " << sweeps << ", levels " << res.nLevels);
      REQUIRE(res.nRuns == 25);
      CHECK(res.nMismatch == 0);
      const auto host = HostJacobiSolve(nVar, p, sweeps);
      CHECK(RelativeMaxDifference(res.jacobi, host) < 1e-13);
      /*--- With few sweeps the result is not the exact solve (the test would be vacuous otherwise). ---*/
      CHECK(RelativeMaxDifference(res.jacobi, res.exact) > 1e-8);
      /*--- A second, independent run gives the same bits. ---*/
      const auto again = SU2_GPU_TEST::RunIluJacobi<TestScalar>(nVar, p.nRows, p.pattern, p.valL, p.valU, p.valD,
                                                                p.rhs, sweeps, 1);
      CHECK(std::memcmp(res.jacobi.data(), again.jacobi.data(), res.jacobi.size() * sizeof(double)) == 0);
    }
  }
}

TEST_CASE("Jacobi ILU triangular solve converges to the exact solve as the sweeps grow", "[LinearAlgebra][CUDA]") {
  for (const unsigned nVar : {1u, 4u, 5u}) {
    const auto lower = RandomBanded(2500, 30, 3, 1100 + nVar);
    auto p = MakeTriSolveProblem(nVar, lower, 1200 + nVar);
    /*--- Well conditioned: small off-diagonal blocks, the inverted diagonal blocks close to the identity. ---*/
    const unsigned long bs = nVar * nVar;
    std::mt19937 gen(1300 + nVar);
    std::uniform_real_distribution<double> noise(-0.1, 0.1);
    for (auto& v : p.valL) v *= 0.2;
    for (auto& v : p.valU) v *= 0.2;
    for (unsigned long i = 0; i < p.nRows; ++i)
      for (unsigned a = 0; a < nVar; ++a)
        for (unsigned b = 0; b < nVar; ++b) p.valD[i * bs + a * nVar + b] = (a == b ? 1.0 : 0.0) + noise(gen);

    double previous = 1e300, first = 0.0;
    for (const unsigned sweeps : {1u, 2u, 4u, 8u, 16u, 32u, 64u}) {
      const auto res = SU2_GPU_TEST::RunIluJacobi<TestScalar>(nVar, p.nRows, p.pattern, p.valL, p.valU, p.valD, p.rhs,
                                                              sweeps, 1);
      const double err = RelativeMaxDifference(res.jacobi, res.exact);
      INFO("nVar " << nVar << ", sweeps " << sweeps << ", levels " << res.nLevels << ", error " << err);
      CHECK(err <= previous + 1e-14);
      if (sweeps == 1) first = err;
      previous = err;
    }
    CHECK(first > 1e-3);
    CHECK(previous < 1e-12);
  }
}

TEST_CASE("Jacobi ILU preconditioner on the device converges to the CPU ILU(0)", "[LinearAlgebra][CUDA]") {
  /*--- Every sweep count from the number of levels on is exact (the mesh has far fewer than 200 levels). ---*/
  const std::string options = "LINEAR_SOLVER_ILU_GPU_SWEEPS= " + std::to_string(kIluSweeps) +
                              "\nLINEAR_SOLVER_ILU_GPU_TRISOLVE= JACOBI\nLINEAR_SOLVER_ILU_GPU_TRISOLVE_SWEEPS= 200";
  CheckPreconditioner("LINEAR_SOLVER_PREC= ILU", options, 1, kIluTol);
  CheckPreconditioner("LINEAR_SOLVER_PREC= ILU", options, 4, kIluTol);
  CheckPreconditioner("LINEAR_SOLVER_PREC= ILU", options, 5, kIluTol);
}

TEST_CASE("FGMRES with the Jacobi ILU triangular solves converges", "[LinearAlgebra][CUDA]") {
  const unsigned short nVar = 4;
  Mesh mesh;
  CGeometry* geo = mesh.geo();
  auto cpuConfig = MakeConfig({"ENABLE_CUDA= NO", "LINEAR_SOLVER= FGMRES", "LINEAR_SOLVER_PREC= ILU"});
  auto gpuConfig = MakeConfig({"ENABLE_CUDA= YES", "LINEAR_SOLVER= FGMRES", "LINEAR_SOLVER_PREC= ILU",
                               "LINEAR_SOLVER_ERROR= 1E-10", "LINEAR_SOLVER_ITER= 500",
                               "LINEAR_SOLVER_ILU_GPU_SWEEPS= 4", "LINEAR_SOLVER_ILU_GPU_TRISOLVE= JACOBI",
                               "LINEAR_SOLVER_ILU_GPU_TRISOLVE_SWEEPS= 2"});
  auto matCpu = MakeMatrix(geo, cpuConfig.get(), nVar);
  auto matGpu = MakeMatrix(geo, gpuConfig.get(), nVar);
  FillDiagonallyDominant(*matCpu, geo, nVar, 5005);
  FillDiagonallyDominant(*matGpu, geo, nVar, 5005);

  const unsigned long nPoint = geo->GetnPoint();
  const unsigned long nPointDomain = geo->GetnPointDomain();
  const unsigned long nElm = nPoint * nVar;
  TestVec xTrue(nPoint, nPointDomain, nVar, 0.0);
  const auto hx = RandomHost(nElm, 6006);
  for (unsigned long i = 0; i < nElm; ++i) xTrue[i] = hx[i];
  TestVec rhs(nPoint, nPointDomain, nVar, 0.0), xGpu(nPoint, nPointDomain, nVar, 0.0);
  matCpu->MatrixVectorProduct(xTrue, rhs, geo, cpuConfig.get());

  CSysSolve<TestScalar> solverGpu;
  const auto iterGpu = solverGpu.Solve(*matGpu, rhs, xGpu, geo, gpuConfig.get());
  CHECK(iterGpu < 500);
  double normTrue = 0.0, errGpu = 0.0;
  for (unsigned long i = 0; i < nElm; ++i) normTrue = std::max(normTrue, std::fabs(hx[i]));
  for (unsigned long i = 0; i < nElm; ++i)
    errGpu = std::max(errGpu, std::fabs(SU2_TYPE::GetValue(xGpu[i]) - hx[i]));
  INFO("iterations " << iterGpu);
  CHECK(errGpu <= 1e-7 * normTrue);
}

/*--- Configuration errors of the Jacobi options. SU2_MPI::Error aborts, so these are hidden tests, each launched on
 * its own (see the script of step 4.3): every one must end in the abort with the message named in its comment. ---*/

TEST_CASE("Config error: LINEAR_SOLVER_ILU_GPU_TRISOLVE_SWEEPS= 0", "[.config-error]") {
  /*--- "LINEAR_SOLVER_ILU_GPU_TRISOLVE_SWEEPS must be at least 1" ---*/
  auto config = MakeConfig({"ENABLE_CUDA= YES", "LINEAR_SOLVER_PREC= ILU", "LINEAR_SOLVER_ILU_GPU_TRISOLVE= JACOBI",
                            "LINEAR_SOLVER_ILU_GPU_TRISOLVE_SWEEPS= 0"});
  FAIL("A Jacobi sweep count of 0 was not rejected");
}

TEST_CASE("Config error: JACOBI triangular solves without ILU", "[.config-error]") {
  /*--- "needs ENABLE_CUDA= YES and LINEAR_SOLVER_PREC= ILU" ---*/
  auto config = MakeConfig({"ENABLE_CUDA= YES", "LINEAR_SOLVER_PREC= LU_SGS", "LINEAR_SOLVER_ILU_GPU_TRISOLVE= JACOBI"});
  FAIL("JACOBI triangular solves with LU_SGS were not rejected");
}

TEST_CASE("Config error: JACOBI triangular solves without the GPU", "[.config-error]") {
  /*--- "needs ENABLE_CUDA= YES and LINEAR_SOLVER_PREC= ILU" ---*/
  auto config = MakeConfig({"ENABLE_CUDA= NO", "LINEAR_SOLVER_PREC= ILU", "LINEAR_SOLVER_ILU_GPU_TRISOLVE= JACOBI"});
  FAIL("JACOBI triangular solves without ENABLE_CUDA were not rejected");
}

TEST_CASE("Config error: Jacobi sweeps with the exact triangular solves", "[.config-error]") {
  /*--- "only applies with LINEAR_SOLVER_ILU_GPU_TRISOLVE= JACOBI" ---*/
  auto config = MakeConfig({"ENABLE_CUDA= YES", "LINEAR_SOLVER_PREC= ILU", "LINEAR_SOLVER_ILU_GPU_TRISOLVE_SWEEPS= 4"});
  FAIL("Jacobi sweeps with EXACT triangular solves were not rejected");
}

/*! @brief Timing of the sync-free against the level-scheduled solve on structured grids (hidden test, run it with
 * the name "[.bench]" and SU2_GPU_ILU_TEST_TIMING=1). Natural ordering, so the levels are the wavefronts. */
TEST_CASE("Sync-free ILU triangular solve timing", "[.bench]") {
  struct Grid {
    unsigned nx, ny, nz;
  };
  for (const Grid g : {Grid{400, 576, 1}, Grid{46, 46, 46}}) {
    std::vector<std::vector<uint32_t>> lower(static_cast<size_t>(g.nx) * g.ny * g.nz);
    auto id = [&](unsigned i, unsigned j, unsigned k) { return (static_cast<size_t>(k) * g.ny + j) * g.nx + i; };
    for (unsigned k = 0; k < g.nz; ++k)
      for (unsigned j = 0; j < g.ny; ++j)
        for (unsigned i = 0; i < g.nx; ++i) {
          auto& row = lower[id(i, j, k)];
          if (k > 0) row.push_back(static_cast<uint32_t>(id(i, j, k - 1)));
          if (j > 0) row.push_back(static_cast<uint32_t>(id(i, j - 1, k)));
          if (i > 0) row.push_back(static_cast<uint32_t>(id(i - 1, j, k)));
        }
    for (const unsigned nVar : {1u, 4u, 5u}) {
      const auto p = MakeTriSolveProblem(nVar, lower, 900 + nVar);
      const auto res =
          SU2_GPU_TEST::RunIluTriSolve<TestScalar>(nVar, p.nRows, p.pattern, p.valL, p.valU, p.valD, p.rhs, 5, 0);
      std::cout << "grid " << g.nx << "x" << g.ny << "x" << g.nz << " nVar " << nVar << ": levels " << res.nLevels
                << ", chunks " << res.nChunks << ", levels " << res.msLevels << " ms, sync-free " << res.msSyncFree
                << " ms, mismatches " << res.nMismatch << std::endl;
    }
  }
}

TEST_CASE("A matrix assembled on the device is completed with the boundary contributions", "[LinearAlgebra][CUDA]") {
  constexpr unsigned short nVar = 5;
  constexpr size_t blk = nVar * nVar;
  Mesh mesh;
  CGeometry* geo = mesh.geo();
  auto config = MakeConfig({"ENABLE_CUDA= YES", "LINEAR_SOLVER_PREC= JACOBI"});
  auto mat = MakeMatrix(geo, config.get(), nVar);
  const size_t nPoint = geo->GetnPoint(), nPointDomain = geo->GetnPointDomain();
  REQUIRE(nPointDomain > 80);

  /*--- The device matrix as an assembly kernel leaves it (here a random one, uploaded), and a copy of it. ---*/
  FillDiagonallyDominant(*mat, geo, nVar, 11);
  mat->HtDTransfer();
  const auto dev = mat->DeviceBlockArrays();
  const auto host = mat->HostBlockArrays();
  auto fromDevice = [](const double* ptr, size_t n) {
    std::vector<double> values(n);
    REQUIRE(cudaMemcpy(values.data(), ptr, n * sizeof(double), cudaMemcpyDeviceToHost) == cudaSuccess);
    return values;
  };
  const auto edgeD = fromDevice(dev.d, nPoint * blk);
  const auto edgeL = fromDevice(dev.l, dev.nnzL * blk);
  const auto edgeU = fromDevice(dev.u, dev.nnzU * blk);

  /*--- The points of the boundary conditions by what the host does there, with repeated points and points in two
   * lists: 17 is projected and deleted, 3 is projected and added, 9 is added and deleted. ---*/
  const std::vector<unsigned long> projected = {0, 3, 17, 40, 41, nPointDomain - 1, 3};
  const std::vector<unsigned long> deleted = {5, 9, 17, 23, 23, 60};
  const std::vector<unsigned long> added = {3, 9, 30, 70, 30};
  mat->SetBoundaryJoin(projected, deleted, added);

  std::vector<char> isProjected(nPointDomain, 0), isDeleted(nPointDomain, 0), isAdded(nPointDomain, 0);
  for (const auto p : projected) isProjected[p] = 1;
  for (const auto p : deleted) isDeleted[p] = !isProjected[p];
  for (const auto p : added) isAdded[p] = !isProjected[p];

  const auto& pattern = geo->GetSparsePattern(ConnectivityType::FiniteVolume, 0);
  std::vector<char> rowL(dev.nnzL, 0), rowU(dev.nnzU, 0);
  size_t nProjected = 0, nAdded = 0, nRowBlocks = 0;
  for (size_t p = 0; p < nPointDomain; ++p) {
    nAdded += isAdded[p];
    if (!isProjected[p]) continue;
    ++nProjected;
    for (auto k = pattern.l.outerPtr()[p]; k < pattern.l.outerPtr()[p + 1]; ++k) rowL[k] = 1, ++nRowBlocks;
    for (auto k = pattern.u.outerPtr()[p]; k < pattern.u.outerPtr()[p + 1]; ++k) rowU[k] = 1, ++nRowBlocks;
  }
  REQUIRE(nAdded == 3);
  REQUIRE(nRowBlocks > 0);

  /*--- The host iteration starts from zero, and gets the rows of the projected points (only) from the device. ---*/
  mat->SetValZero();
  mat->DownloadRewrittenRows();
  size_t wrong = 0;
  for (size_t k = 0; k < nPoint * blk; ++k) wrong += (host.d[k] != (isProjected[k / blk] ? edgeD[k] : 0.0));
  for (size_t k = 0; k < dev.nnzL * blk; ++k) wrong += (host.l[k] != (rowL[k / blk] ? edgeL[k] : 0.0));
  for (size_t k = 0; k < dev.nnzU * blk; ++k) wrong += (host.u[k] != (rowU[k / blk] ? edgeU[k] : 0.0));
  CHECK(wrong == 0);

  /*--- The boundary conditions: contributions to the diagonal blocks (here of every point, only those of the
   * projected and added points may reach the device), then strong rows. A row deleted while the deletes are not
   * recorded (point 60) and one of a point that is not declared (80) are host matters. ---*/
  const auto contribution = RandomHost(nPointDomain * blk, 77);
  for (size_t k = 0; k < nPointDomain * blk; ++k) host.d[k] += contribution[k];
  mat->DeleteValsRowi(60, 4);
  mat->RecordRowDeletes(true);
  for (const auto p : projected) mat->DeleteValsRowi(p, 1);
  size_t nRecorded = 0;
  for (const auto p : deleted) {
    /*--- The no-slip walls delete the rows of the momentum. ---*/
    mat->DeleteValsRowi(p, 1);
    mat->DeleteValsRowi(p, 2);
    nRecorded += isDeleted[p] ? 2 : 0;
  }
  mat->DeleteValsRowi(80, 3);
  mat->RecordRowDeletes(false);
  const auto bytesBefore = mat->GetTransferStats();

  mat->JoinBoundaryWithDevice();
  CHECK(mat->DeviceAssembled());

  /*--- Device: the edges; the host rows of the projected points; the host diagonal added at the added points; and the
   * identity rows (zero in L and U) where the delete-only points were deleted. ---*/
  auto expectedD = edgeD;
  auto expectedL = edgeL, expectedU = edgeU;
  for (size_t p = 0; p < nPointDomain; ++p) {
    for (size_t k = p * blk; k < (p + 1) * blk; ++k) {
      if (isProjected[p]) expectedD[k] = host.d[k];
      if (isAdded[p]) expectedD[k] += host.d[k];
    }
    for (const size_t row : {1, 2}) {
      if (!isDeleted[p]) continue;
      for (size_t c = 0; c < nVar; ++c) expectedD[p * blk + row * nVar + c] = (c == row) ? 1.0 : 0.0;
      for (auto k = pattern.l.outerPtr()[p]; k < pattern.l.outerPtr()[p + 1]; ++k)
        std::fill_n(&expectedL[k * blk + row * nVar], nVar, 0.0);
      for (auto k = pattern.u.outerPtr()[p]; k < pattern.u.outerPtr()[p + 1]; ++k)
        std::fill_n(&expectedU[k * blk + row * nVar], nVar, 0.0);
    }
  }
  for (size_t k = 0; k < dev.nnzL * blk; ++k)
    if (rowL[k / blk]) expectedL[k] = host.l[k];
  for (size_t k = 0; k < dev.nnzU * blk; ++k)
    if (rowU[k / blk]) expectedU[k] = host.u[k];

  const auto joinedD = fromDevice(dev.d, nPoint * blk);
  const auto joinedL = fromDevice(dev.l, dev.nnzL * blk);
  const auto joinedU = fromDevice(dev.u, dev.nnzU * blk);
  size_t wrongD = 0, wrongL = 0, wrongU = 0;
  for (size_t k = 0; k < nPoint * blk; ++k) wrongD += (joinedD[k] != expectedD[k]);
  for (size_t k = 0; k < dev.nnzL * blk; ++k) wrongL += (joinedL[k] != expectedL[k]);
  for (size_t k = 0; k < dev.nnzU * blk; ++k) wrongU += (joinedU[k] != expectedU[k]);
  CHECK(wrongD == 0);
  CHECK(wrongL == 0);
  CHECK(wrongU == 0);

  /*--- Bytes moved by the join: the diagonal blocks of the added points, the rows of the projected points, and one
   * pair of indices per recorded row. ---*/
  const auto bytes = mat->GetTransferStats();
  const size_t rowBytes = (nProjected + nRowBlocks) * blk * sizeof(double);
  CHECK(bytes.joinDiagonal - bytesBefore.joinDiagonal == nAdded * blk * sizeof(double));
  CHECK(bytes.joinRows - bytesBefore.joinRows == rowBytes + nRecorded * 2 * sizeof(unsigned long));
  CHECK(bytes.downRows == rowBytes);

  /*--- While the device matrix is complete the host one is not transferred, it is afterwards. ---*/
  mat->SetValZero();
  mat->HtDTransfer();
  CHECK(mat->GetTransferStats().upDiagonal == bytesBefore.upDiagonal);
  CHECK(mat->GetTransferStats().upOffDiagonal == bytesBefore.upOffDiagonal);
  CHECK(fromDevice(dev.l, dev.nnzL * blk) == joinedL);
  mat->SetDeviceAssembled(false);
  mat->HtDTransfer();
  CHECK(mat->GetTransferStats().upOffDiagonal > bytesBefore.upOffDiagonal);
  const auto zeroL = fromDevice(dev.l, dev.nnzL * blk);
  CHECK(*std::max_element(zeroL.begin(), zeroL.end()) == 0.0);

  /*--- The next iteration, with nothing from the boundary conditions, leaves the edge matrix: the recorded rows are
   * those of one iteration. ---*/
  FillDiagonallyDominant(*mat, geo, nVar, 11);
  mat->HtDTransfer();
  mat->SetValZero();
  mat->DownloadRewrittenRows();
  const auto bytesSecond = mat->GetTransferStats();
  mat->JoinBoundaryWithDevice();
  CHECK(mat->GetTransferStats().joinRows - bytesSecond.joinRows == rowBytes);
  CHECK(fromDevice(dev.d, nPoint * blk) == edgeD);
  CHECK(fromDevice(dev.l, dev.nnzL * blk) == edgeL);
  CHECK(fromDevice(dev.u, dev.nnzU * blk) == edgeU);
  mat->SetDeviceAssembled(false);
}

namespace {

/*! @brief v += V[0] * w[0] + ... four terms at a time, as the unrolled linear combination of CSysSolve evaluates it
 * with device expressions (one kernel per group of four terms). This is what the fused kernels replace. */
void UnfusedLinComb(const std::vector<TestVec>& V, size_t n, const std::vector<TestScalar>& w, TestVec& v) {
  for (size_t i = 0; i < n; i += 4) {
    switch (n - i) {
      case 1:
        v += V[i] * w[i];
        break;
      case 2:
        v += V[i] * w[i] + V[i + 1] * w[i + 1];
        break;
      case 3:
        v += V[i] * w[i] + V[i + 1] * w[i + 1] + V[i + 2] * w[i + 2];
        break;
      default:
        v += V[i] * w[i] + V[i + 1] * w[i + 1] + V[i + 2] * w[i + 2] + V[i + 3] * w[i + 3];
    }
  }
}

/*! @brief Number of entries of two vectors (all of them, ghost cells included) that differ in a single bit. */
unsigned long CountDifferingBits(const TestVec& a, const TestVec& b) {
  unsigned long bad = 0;
  for (unsigned long i = 0; i < a.GetNBlk() * a.GetNVar(); ++i) {
    const double x = SU2_TYPE::GetValue(a[i]), y = SU2_TYPE::GetValue(b[i]);
    if (std::memcmp(&x, &y, sizeof(double)) != 0) {
      if (bad < 4) UNSCOPED_INFO("entry " << i << ": " << std::setprecision(17) << x << " against " << y);
      ++bad;
    }
  }
  return bad;
}

bool SameBits(double x, double y) { return std::memcmp(&x, &y, sizeof(double)) == 0; }

}  // namespace

TEST_CASE("Fused linear combination kernels are bitwise identical to the unfused sequence", "[LinearAlgebra][CUDA]") {
  /*--- The shapes: a small vector (a single block), one with ghost cells that does not fill a block, and one large
   * enough for the full grid of the reductions (1024 blocks, several elements per thread). For every number of basis
   * vectors that matters (all remainders of the groups of four, one and several groups, every accumulator bucket of
   * the kernel, and the limit) the three fused kernels (update, update and squared norm, update and dot products,
   * and the dot products alone) are compared bit for bit, vector (halo included) and reductions, with the unfused
   * sequence: vector expressions, dot() and multiDot(). ---*/
  struct Size {
    unsigned long nDomain, nGhost;
  };
  const Size sizes[] = {{777, 5}, {100003, 517}, {1000003, 1234}};
  std::vector<size_t> counts;
  for (size_t n = 1; n <= TestVec::FUSED_MAX_VECTORS; ++n) counts.push_back(n);

  for (const auto& sz : sizes) {
    const unsigned long nElm = sz.nDomain + sz.nGhost;
    std::vector<TestVec> V;
    for (unsigned seed = 0; seed < TestVec::FUSED_MAX_VECTORS; ++seed) {
      const auto h = RandomHost(nElm, 9000 + seed);
      V.emplace_back(nElm, sz.nDomain, 1, h.data());
      V.back().HtDTransfer();
    }
    const auto hv = RandomHost(nElm, 9500);

    for (const auto n : counts) {
      INFO("size " << sz.nDomain << " + " << sz.nGhost << " ghost, n = " << n);
      auto hw = RandomHost(n, 9600 + n);
      std::vector<TestScalar> w(hw.begin(), hw.end());
      w[0] = 0;  // a zero weight is a legitimate value

      /*--- Unfused reference. multiDot() takes the vector to update as entry 0 of its first list and the basis as
       * its second list, like CSysSolve does with a single list. ---*/
      std::vector<TestVec> uvec;
      uvec.emplace_back(nElm, sz.nDomain, 1, hv.data());
      uvec[0].HtDTransfer();
      TestVec& vu = uvec[0];
      const TestVec v0(nElm, sz.nDomain, 1, hv.data());  // the vector before the update, on the host
      double sqRef = 0.0;
      su2matrix<TestScalar> dotRef, dotRef0;
      {
        DeviceExpressions on(true);
        dotRef0 = TestVec::multiDot(uvec, 0, 1, V, n);
        UnfusedLinComb(V, n, w, vu);
        sqRef = SU2_TYPE::GetValue(vu.squaredNorm());
        dotRef = TestVec::multiDot(uvec, 0, 1, V, n);
      }
      vu.DtHTransfer();

      /*--- Fused: update only. ---*/
      {
        TestVec vf(nElm, sz.nDomain, 1, hv.data());
        vf.HtDTransfer();
        DeviceExpressions on(true);
        TestVec::FusedLinComb(V, n, w.data(), vf);
        vf.DtHTransfer();
        CHECK(CountDifferingBits(vu, vf) == 0);
      }
      /*--- Fused: update and squared norm. ---*/
      {
        TestVec vf(nElm, sz.nDomain, 1, hv.data());
        vf.HtDTransfer();
        DeviceExpressions on(true);
        const double sq = SU2_TYPE::GetValue(TestVec::FusedLinCombSquaredNorm(V, n, w.data(), vf));
        vf.DtHTransfer();
        CHECK(CountDifferingBits(vu, vf) == 0);
        CHECK(SameBits(sq, sqRef));
      }
      /*--- Fused: update and dot products. ---*/
      {
        TestVec vf(nElm, sz.nDomain, 1, hv.data());
        vf.HtDTransfer();
        DeviceExpressions on(true);
        const su2matrix<TestScalar> d = TestVec::FusedLinCombMultiDot(V, n, w.data(), vf);
        vf.DtHTransfer();
        CHECK(CountDifferingBits(vu, vf) == 0);
        REQUIRE(d.rows() == 1);
        REQUIRE(d.cols() == n);
        REQUIRE(dotRef.rows() == 1);
        REQUIRE(dotRef.cols() == n);
        unsigned long bad = 0;
        for (size_t k = 0; k < n; ++k) bad += !SameBits(SU2_TYPE::GetValue(d(0, k)), SU2_TYPE::GetValue(dotRef(0, k)));
        CHECK(bad == 0);
      }
      /*--- Fused: dot products alone, the vector is not touched. ---*/
      {
        TestVec vf(nElm, sz.nDomain, 1, hv.data());
        vf.HtDTransfer();
        DeviceExpressions on(true);
        const su2matrix<TestScalar> d = TestVec::FusedLinCombMultiDot(V, n, nullptr, vf);
        vf.DtHTransfer();
        CHECK(CountDifferingBits(v0, vf) == 0);
        REQUIRE(d.cols() == n);
        unsigned long bad = 0;
        for (size_t k = 0; k < n; ++k) bad += !SameBits(SU2_TYPE::GetValue(d(0, k)), SU2_TYPE::GetValue(dotRef0(0, k)));
        CHECK(bad == 0);
      }
    }
  }
}

/*! @brief Timing of one Gram-Schmidt step of FGMRES, unfused (vector expressions, dot, multiDot) against the fused
 * kernels, at the size and the number of basis vectors of the 919k and 230k cases (hidden test, run it with the
 * name "[.bench]"). Prints the median of 15 repetitions in ms. */
TEST_CASE("Fused FGMRES orthogonalization timing", "[.bench]") {
  struct Shape {
    unsigned long nPoint, nVar;
  };
  for (const Shape sh : {Shape{919424, 4}, Shape{919424, 1}, Shape{230336, 4}, Shape{230336, 1}}) {
    const unsigned long nElm = sh.nPoint * sh.nVar;
    std::vector<TestVec> w;
    for (unsigned seed = 0; seed < 21; ++seed) {
      const auto h = RandomHost(nElm, 100 + seed);
      w.emplace_back(nElm, nElm, 1, h.data());
      w.back().HtDTransfer();
    }
    for (const size_t n : {1, 3, 6, 11, 16, 20}) {
      /*--- w[n] is the vector being orthogonalized, w[0..n-1] the basis (as in ModGramSchmidt at i = n - 1). ---*/
      std::vector<double> tUnfused, tFused;
      for (int rep = 0; rep < 15; ++rep) {
        DeviceExpressions on(true);
        const auto h0 = RandomHost(n, 7 + rep);
        std::vector<TestScalar> wt(h0.begin(), h0.end());
        auto t0 = std::chrono::steady_clock::now();
        {
          const auto h = TestVec::multiDot(w, n, 1, w, n);
          for (size_t k = 0; k < n; ++k) wt[k] = -h(0, k);
          UnfusedLinComb(w, n, wt, w[n]);
          if (n >= 6) {
            const auto dh = TestVec::multiDot(w, n, 1, w, n);
            for (size_t k = 0; k < n; ++k) wt[k] = -dh(0, k);
            UnfusedLinComb(w, n, wt, w[n]);
          }
          const TestScalar nrm = w[n].norm();
          w[n] /= nrm;
        }
        auto t1 = std::chrono::steady_clock::now();
        tUnfused.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());

        t0 = std::chrono::steady_clock::now();
        {
          const auto& h = TestVec::FusedLinCombMultiDot(w, n, nullptr, w[n]);
          for (size_t k = 0; k < n; ++k) wt[k] = -h(0, k);
          TestScalar norm2;
          if (n >= 6) {
            const auto& dh = TestVec::FusedLinCombMultiDot(w, n, wt.data(), w[n]);
            for (size_t k = 0; k < n; ++k) wt[k] = -dh(0, k);
          }
          norm2 = TestVec::FusedLinCombSquaredNorm(w, n, wt.data(), w[n]);
          w[n] /= sqrt(norm2);
        }
        t1 = std::chrono::steady_clock::now();
        tFused.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
      }
      std::sort(tUnfused.begin(), tUnfused.end());
      std::sort(tFused.begin(), tFused.end());
      std::cout << "nPoint " << sh.nPoint << " nVar " << sh.nVar << " n " << n << ": unfused " << tUnfused[7]
                << " ms, fused " << tFused[7] << " ms" << std::endl;
    }
  }
}


/*!
 * @brief Access to the host functions of the FGMRES control that the device control must reproduce bit for bit.
 * The class is a friend of CSysSolve.
 */
struct CSysSolveGPUTestAccess {
  static void Apply(const CSysSolve<double>& s, double sn, double cs, double& h1, double& h2) {
    s.ApplyGivens(sn, cs, h1, h2);
  }
  static void Generate(const CSysSolve<double>& s, double& dx, double& dy, double& sn, double& cs) {
    s.GenerateGivens(dx, dy, sn, cs);
  }
  static void Reduced(const CSysSolve<double>& s, int n, const su2matrix<double>& H, const su2vector<double>& rhs,
                      su2vector<double>& x) {
    s.SolveReduced(n, H, rhs, x);
  }
};

namespace {

/*! @brief Same value: the same bits, or both NaN (the sign and payload of a NaN are not defined by the arithmetic,
 * and nothing prints or compares them). */
bool SameValue(double x, double y) {
  return (std::isnan(x) && std::isnan(y)) || std::memcmp(&x, &y, sizeof(double)) == 0;
}

/*! @brief One input of the device control: the dot products of the two orthogonalizations (the second one is only
 * used from iteration 5) and the squared norm of the orthogonalized vector. */
struct ControlInput {
  std::vector<double> h, dh;
  double norm2;
};

}  // namespace

TEST_CASE("FGMRES device control arithmetic is bitwise identical to the host", "[LinearAlgebra][CUDA]") {
  /*--- The device control (Hessenberg column, norm and its test, Givens rotations, residual estimate) and the back
   * substitution against the host functions of CSysSolve and the host operations of ModGramSchmidt and
   * FGMRES_LinSolver, on random and adversarial inputs: tiny, huge and denormal values, zeros, a norm that is
   * zero, negative or NaN (the breakdown of the orthogonalization), a norm that is tiny against the dots (a
   * near breakdown), the cases |dy| > |dx|, |dy| < |dx|, |dy| = |dx| and dx = 0 of the rotation. Every trial is a
   * sequence of iterations like a solve, as the rotations of the earlier columns act on the new one. ---*/
  if constexpr (std::is_same_v<TestScalar, double>) {
    CSysSolve<double> host;
    FgmresGPUState& state = FgmresGPU::GetState(&host);
    std::mt19937_64 gen(20260707);
    std::normal_distribution<double> normal(0.0, 1.0);
    std::uniform_real_distribution<double> uniform(0.0, 1.0);
    std::uniform_int_distribution<int> pick(0, 11);

    auto scaleOf = [&](int kind) {
      switch (kind) {
        case 0: return 1.0;
        case 1: return 1e-150;
        case 2: return 1e150;
        case 3: return 1e-300;
        case 4: return 1e300;
        case 5: return 1e-310;  // denormal
        default: return std::pow(10.0, 40.0 * uniform(gen) - 20.0);
      }
    };

    unsigned long nIteration = 0, nBreak = 0, bad = 0;
    for (int trial = 0; trial < 400; ++trial) {
      const size_t nMax = 1 + static_cast<size_t>(uniform(gen) * 40.0);  // iterations of this trial, up to 40
      const int sk = pick(gen);
      const double beta0 = std::pow(10.0, 8.0 * uniform(gen) - 4.0) * (trial % 7 == 0 ? 1e-200 : 1.0);

      /*--- Host state, as FGMRES_LinSolver: g = (beta, 0, ...), H zero. ---*/
      su2vector<double> g(nMax + 1), sn(nMax + 1), cs(nMax + 1), y(nMax);
      g = 0.0;
      sn = 0.0;
      cs = 0.0;
      y = 0.0;
      su2matrix<double> H(nMax + 1, nMax);
      H = 0.0;
      g[0] = beta0;
      FgmresGPU::Begin(state, beta0);

      size_t done = 0;
      for (size_t i = 0; i < nMax; ++i) {
        ControlInput in;
        in.h.resize(i + 1);
        in.dh.resize(i + 1);
        const double sc = scaleOf(sk);
        for (size_t k = 0; k <= i; ++k) {
          in.h[k] = normal(gen) * sc;
          in.dh[k] = normal(gen) * sc * ((trial % 3 == 0) ? 1e-8 : 1.0);
          const int special = pick(gen);
          if (special == 0) in.h[k] = 0.0;
          if (special == 1) in.h[k] = -0.0;
          if (special == 2) in.dh[k] = 0.0;
        }
        /*--- The squared norm: comparable with the dots, tiny against them (near breakdown), huge, or one of
         * the special values. Cases of the rotation: the diagonal entry (h[i] + dh[i]) against sqrt(norm2). ---*/
        const double diag = (i < 5) ? in.h[i] : in.h[i] + in.dh[i];
        const double rootNorm = std::fabs(normal(gen)) * sc;
        int normCase = (trial + static_cast<int>(i)) % 9;
        if ((normCase == 5 || normCase == 6 || normCase == 7) && trial % 4 != 0) normCase = 8;  // few breakdowns
        switch (normCase) {
          case 0: in.norm2 = rootNorm * rootNorm; break;
          case 1: in.norm2 = 1e-34 * diag * diag; break;                  // near breakdown
          case 2: in.norm2 = diag * diag; break;                          // |dy| = |dx| (up to rounding)
          case 3: in.norm2 = 1e-300 * uniform(gen); break;
          case 4: in.norm2 = 1e300 * uniform(gen); break;
          case 5: in.norm2 = (i % 2) ? 0.0 : -0.0; break;                 // breakdown
          case 6: in.norm2 = -uniform(gen); break;                        // breakdown, sqrt is NaN
          case 7: in.norm2 = (i % 3 == 0) ? std::nan("") : uniform(gen); break;
          default: in.norm2 = 4.0 * diag * diag * uniform(gen) + 1e-20; break;
        }
        if (trial % 11 == 0 && i == 2) in.h[2] = in.dh[2] = 0.0, in.h[i] = 0.0;  // dx = 0 with dy != 0 when i = 2

        /*--- Host, the operations of ModGramSchmidt and FGMRES_LinSolver. ---*/
        for (size_t k = 0; k <= i; ++k) H(k, i) = (i < 5) ? in.h[k] : in.h[k] + in.dh[k];
        const double nrm = sqrt(in.norm2);
        const bool ok = !(nrm <= 0.0 || nrm != nrm);
        double betaHost = 0.0;
        if (!ok) {
          H(i + 1, i) = 0.0;
        } else {
          H(i + 1, i) = nrm;
          for (size_t k = 0; k < i; ++k) CSysSolveGPUTestAccess::Apply(host, sn[k], cs[k], H(k, i), H(k + 1, i));
          CSysSolveGPUTestAccess::Generate(host, H(i, i), H(i + 1, i), sn[i], cs[i]);
          CSysSolveGPUTestAccess::Apply(host, sn[i], cs[i], g[i], g[i + 1]);
          betaHost = fabs(g[i + 1]);
        }

        /*--- Device. ---*/
        FgmresGPU::Testing::ControlResult dev;
        FgmresGPU::Testing::RunControl(state, i, in.h.data(), in.dh.data(), in.norm2, dev);

        ++nIteration;
        INFO("trial " << trial << " iteration " << i << " ok " << ok << " norm2 " << std::setprecision(17) << in.norm2);
        bool same = (dev.ok == ok);
        if (!ok) ++nBreak;
        for (size_t k = 0; k <= i + 1; ++k) same = same && SameValue(dev.column[k], H(k, i));
        if (ok) {
          same = same && SameValue(dev.beta, betaHost) && SameValue(dev.sn, sn[i]) && SameValue(dev.cs, cs[i]) &&
                 SameValue(dev.norm, nrm) && dev.scale;
          for (size_t k = 0; k <= i + 1; ++k) same = same && SameValue(dev.g[k], g[k]);
        } else {
          same = same && !dev.scale;
        }
        if (!same) {
          ++bad;
          CHECK(same);
        }
        done = i + 1;
        if (!ok) {
          done = i;  // the host loop breaks, i columns are used
          break;
        }
      }

      /*--- Back substitution of the columns that were completed. ---*/
      su2vector<double> yHost(nMax);
      yHost = 0.0;
      CSysSolveGPUTestAccess::Reduced(host, static_cast<int>(done), H, g, yHost);
      std::vector<double> yDev(done + 1);
      if (done > 0) FgmresGPU::Testing::RunSolve(state, done, yDev.data());
      bool sameY = true;
      for (size_t k = 0; k < done; ++k) sameY = sameY && SameValue(yDev[k], yHost[k]);
      if (!sameY) ++bad;
      CHECK(sameY);
    }
    INFO(nIteration << " iterations, " << nBreak << " breakdowns");
    CHECK(bad == 0);
    CHECK(nIteration > 2000);
    CHECK(nBreak > 50);
  } else {
    SUCCEED("The device control is double only.");
  }
}

TEST_CASE("FGMRES with the device control is bitwise identical to the host control", "[LinearAlgebra][CUDA]") {
  /*--- The same solve of a diagonally dominant system on the device with the control on the host (the fused kernels
   * of B.1) and on the device, with the next iteration launched ahead or not: solution (halo included), number of
   * iterations and residual must be bit for bit the same. The iteration limits make the solves end by the limit, by
   * the tolerance (the iteration launched ahead is then discarded) and with a basis of 64, the limit of the
   * device control (65 uses the host control in both runs). ---*/
  if constexpr (std::is_same_v<TestScalar, double>) {
    const unsigned short nVar = 4;
    Mesh mesh;
    CGeometry* geo = mesh.geo();

    struct Setup {
      const char* prec;
      unsigned long iterations;
      const char* error;
    };
    const Setup setups[] = {{"ILU", 3, "1E-10"},   {"ILU", 6, "1E-10"},   {"ILU", 40, "1E-10"}, {"ILU", 40, "1E-3"},
                            {"ILU", 64, "1E-30"},  {"ILU", 65, "1E-30"},  {"LU_SGS", 12, "1E-6"},
                            {"JACOBI", 30, "1E-8"}, {"JACOBI", 7, "1E-30"}};
    for (const auto& su : setups) {
      INFO("preconditioner " << su.prec << ", iterations " << su.iterations << ", error " << su.error);
      const std::string solver = "LINEAR_SOLVER= FGMRES";
      const std::string prec = std::string("LINEAR_SOLVER_PREC= ") + su.prec;
      const std::string error = std::string("LINEAR_SOLVER_ERROR= ") + su.error;
      const std::string iter = "LINEAR_SOLVER_ITER= " + std::to_string(su.iterations);
      const std::string sweeps = "LINEAR_SOLVER_ILU_GPU_SWEEPS= " + std::to_string(kIluSweeps);
      auto config = MakeConfig({"ENABLE_CUDA= YES", solver, prec, error, iter, sweeps});
      auto mat = MakeMatrix(geo, config.get(), nVar);
      FillDiagonallyDominant(*mat, geo, nVar, 5005);

      const unsigned long nPoint = geo->GetnPoint();
      const unsigned long nPointDomain = geo->GetnPointDomain();
      const unsigned long nElm = nPoint * nVar;
      TestVec rhs(nPoint, nPointDomain, nVar, 0.0);
      const auto hr = RandomHost(nElm, 6007);
      for (unsigned long i = 0; i < nElm; ++i) rhs[i] = hr[i];

      struct Result {
        std::vector<double> x;
        unsigned long iterations;
        double residual;
      };
      auto run = [&](bool device, int speculate) {
        FgmresGPU::SetEnabled(device);
        FgmresGPU::SetSpeculate(speculate);
        TestVec x(nPoint, nPointDomain, nVar, 0.0);
        CSysSolve<TestScalar> solver;
        Result r;
        r.iterations = solver.Solve(*mat, rhs, x, geo, config.get());
        r.residual = SU2_TYPE::GetValue(solver.GetResidual());
        for (unsigned long i = 0; i < nElm; ++i) r.x.push_back(SU2_TYPE::GetValue(x[i]));
        FgmresGPU::SetEnabled(true);
        FgmresGPU::SetSpeculate(1);
        return r;
      };

      const auto ref = run(false, 0);
      for (const int speculate : {2, 1, 0}) {
        const auto r = run(true, speculate);
        CHECK(r.iterations == ref.iterations);
        CHECK(SameBits(r.residual, ref.residual));
        unsigned long bad = 0;
        for (size_t i = 0; i < ref.x.size(); ++i) bad += !SameBits(r.x[i], ref.x[i]);
        CHECK(bad == 0);
      }
      /*--- Run to run. ---*/
      const auto r2 = run(true, 2), r3 = run(true, 1);
      unsigned long bad = 0;
      for (size_t i = 0; i < r2.x.size(); ++i) bad += !SameBits(r2.x[i], r3.x[i]);
      CHECK(bad == 0);
    }
  } else {
    SUCCEED("The device control is double only.");
  }
}

/*--- Exact factorization and reordering of the GPU ILU (LINEAR_SOLVER_ILU_GPU_FACTOR= EXACT, _ORDER= RCM). ---*/

/*!
 * @brief Access to the factors of the ILU, on the host (CPU build) and on the device, and to the ordering of the
 * reordered ILU. The class is a friend of CSysMatrix.
 */
struct CSysMatrixILUTestAccess {
  struct Factors {
    std::vector<double> d, l, u;
    std::vector<su2uint> ptrL, colL, ptrU, colU, perm;
    unsigned long nLevels = 0;
  };

  template <class M>
  static Factors Host(const M& m, unsigned long nVar, unsigned long n) {
    Factors f;
    const auto bs = nVar * nVar;
    f.d.assign(m.ilu.d, m.ilu.d + n * bs);
    f.l.assign(m.ilu.l, m.ilu.l + m.ilu.nnz_l * bs);
    f.u.assign(m.ilu.u, m.ilu.u + m.ilu.nnz_u * bs);
    f.ptrL.assign(m.ilu.row_ptr_l, m.ilu.row_ptr_l + n + 1);
    f.colL.assign(m.ilu.col_ind_l, m.ilu.col_ind_l + m.ilu.nnz_l);
    f.ptrU.assign(m.ilu.row_ptr_u, m.ilu.row_ptr_u + n + 1);
    f.colU.assign(m.ilu.col_ind_u, m.ilu.col_ind_u + m.ilu.nnz_u);
    return f;
  }

  template <class M>
  static Factors Device(const M& m, unsigned long nVar, unsigned long n) {
    Factors f = Host(m, nVar, n);
    const auto bs = nVar * nVar;
    auto get = [](std::vector<double>& v, const double* p) {
      REQUIRE(cudaMemcpy(v.data(), p, v.size() * sizeof(double), cudaMemcpyDeviceToHost) == cudaSuccess);
    };
    get(f.d, m.gpu_ilu.d);
    get(f.l, m.gpu_ilu.l);
    get(f.u, m.gpu_ilu.u);
    (void)bs;
    f.perm = m.ilu_perm;
    f.nLevels = m.precond_level_ptr.size() - 1;
    return f;
  }

  /*! \brief The matrix itself (host copy): diagonal, lower and upper blocks with their pattern. */
  template <class M>
  static Factors Matrix(const M& m, unsigned long nVar, unsigned long n) {
    Factors f;
    const auto bs = nVar * nVar;
    f.d.assign(m.mat.d, m.mat.d + n * bs);
    f.l.assign(m.mat.l, m.mat.l + m.mat.nnz_l * bs);
    f.u.assign(m.mat.u, m.mat.u + m.mat.nnz_u * bs);
    f.ptrL.assign(m.mat.row_ptr_l, m.mat.row_ptr_l + n + 1);
    f.colL.assign(m.mat.col_ind_l, m.mat.col_ind_l + m.mat.nnz_l);
    f.ptrU.assign(m.mat.row_ptr_u, m.mat.row_ptr_u + n + 1);
    f.colU.assign(m.mat.col_ind_u, m.mat.col_ind_u + m.mat.nnz_u);
    return f;
  }
};

namespace {

/*! @brief Same pattern in the (domain) rows. */
bool SamePattern(const CSysMatrixILUTestAccess::Factors& a, const CSysMatrixILUTestAccess::Factors& b) {
  return a.ptrL == b.ptrL && a.colL == b.colL && a.ptrU == b.ptrU && a.colU == b.colU;
}

/*! @brief Number of values that differ in any bit, and the worst relative difference (absolute below 1). */
struct FactorDiff {
  unsigned long nBits = 0, n = 0;
  double worstRel = 0.0;
};
FactorDiff CompareFactors(const CSysMatrixILUTestAccess::Factors& a, const CSysMatrixILUTestAccess::Factors& b) {
  FactorDiff r;
  for (const auto& pair : {std::make_pair(&a.d, &b.d), std::make_pair(&a.l, &b.l), std::make_pair(&a.u, &b.u)}) {
    REQUIRE(pair.first->size() == pair.second->size());
    for (size_t i = 0; i < pair.first->size(); ++i) {
      const double x = (*pair.first)[i], y = (*pair.second)[i];
      ++r.n;
      if (std::memcmp(&x, &y, sizeof(double)) != 0) ++r.nBits;
      r.worstRel = std::max(r.worstRel, std::fabs(x - y) / std::max(1.0, std::fabs(x)));
    }
  }
  return r;
}

/*! @brief ILU(0) of the matrix A with its points in the order perm (perm[new] = old, identity if empty), in plain
 * double arithmetic, with the pattern of the factors of the reordered ILU (A is given in its own pattern). The
 * algorithm is the row oriented one of CSysMatrix::BuildILUPreconditioner. */
CSysMatrixILUTestAccess::Factors ReferenceIlu(const CSysMatrixILUTestAccess::Factors& A,
                                              const CSysMatrixILUTestAccess::Factors& pat, unsigned long nVar,
                                              unsigned long n, const std::vector<su2uint>& perm) {
  using Blk = std::vector<double>;
  const auto bs = nVar * nVar;
  auto old = [&](unsigned long i) { return perm.empty() ? i : static_cast<unsigned long>(perm[i]); };
  std::vector<su2uint> iperm(n);
  for (unsigned long i = 0; i < n; ++i) iperm[old(i)] = static_cast<su2uint>(i);

  /*--- Block (i,j) of A in the old numbering, zero if it is not in the pattern. ---*/
  auto blockA = [&](unsigned long i, unsigned long j) {
    Blk b(bs, 0.0);
    if (i == j) {
      std::copy(A.d.begin() + i * bs, A.d.begin() + (i + 1) * bs, b.begin());
      return b;
    }
    const bool lower = j < i;
    const auto& ptr = lower ? A.ptrL : A.ptrU;
    const auto& col = lower ? A.colL : A.colU;
    const auto& val = lower ? A.l : A.u;
    for (auto k = ptr[i]; k < ptr[i + 1]; ++k) {
      if (col[k] == j) std::copy(val.begin() + k * bs, val.begin() + (k + 1) * bs, b.begin());
    }
    return b;
  };
  auto mul = [&](const Blk& a, const Blk& b) {
    Blk c(bs, 0.0);
    for (unsigned long i = 0; i < nVar; ++i)
      for (unsigned long k = 0; k < nVar; ++k)
        for (unsigned long j = 0; j < nVar; ++j) c[i * nVar + j] += a[i * nVar + k] * b[k * nVar + j];
    return c;
  };
  auto inverse = [&](Blk a) {
    Blk inv(bs, 0.0);
    for (unsigned long i = 0; i < nVar; ++i) inv[i * nVar + i] = 1.0;
    for (unsigned long k = 0; k < nVar; ++k) {
      const double p = a[k * nVar + k];
      for (unsigned long j = 0; j < nVar; ++j) {
        a[k * nVar + j] /= p;
        inv[k * nVar + j] /= p;
      }
      for (unsigned long i = 0; i < nVar; ++i) {
        if (i == k) continue;
        const double f = a[i * nVar + k];
        for (unsigned long j = 0; j < nVar; ++j) {
          a[i * nVar + j] -= f * a[k * nVar + j];
          inv[i * nVar + j] -= f * inv[k * nVar + j];
        }
      }
    }
    return inv;
  };

  CSysMatrixILUTestAccess::Factors F = pat;
  F.d.assign(n * bs, 0.0);
  F.l.assign(pat.colL.size() * bs, 0.0);
  F.u.assign(pat.colU.size() * bs, 0.0);
  auto at = [&](std::vector<double>& v, unsigned long k) { return v.begin() + k * bs; };
  for (unsigned long i = 0; i < n; ++i) {
    const auto diag = blockA(old(i), old(i));
    std::copy(diag.begin(), diag.end(), at(F.d, i));
    for (auto k = pat.ptrL[i]; k < pat.ptrL[i + 1]; ++k) {
      const auto b = blockA(old(i), old(pat.colL[k]));
      std::copy(b.begin(), b.end(), at(F.l, k));
    }
    for (auto k = pat.ptrU[i]; k < pat.ptrU[i + 1]; ++k) {
      const auto b = blockA(old(i), pat.colU[k] < n ? old(pat.colU[k]) : pat.colU[k]);
      std::copy(b.begin(), b.end(), at(F.u, k));
    }
  }
  for (unsigned long i = 0; i < n; ++i) {
    for (auto kl = pat.ptrL[i]; kl < pat.ptrL[i + 1]; ++kl) {
      const auto j = pat.colL[kl];
      const Blk Lij = mul(Blk(at(F.l, kl), at(F.l, kl) + bs), Blk(at(F.d, j), at(F.d, j) + bs));
      for (auto ku = pat.ptrU[j]; ku < pat.ptrU[j + 1]; ++ku) {
        const auto k = pat.colU[ku];
        if (k >= n) break;
        const Blk prod = mul(Lij, Blk(at(F.u, ku), at(F.u, ku) + bs));
        double* target = nullptr;
        if (k == i) {
          target = &*at(F.d, i);
        } else if (k < i) {
          for (auto q = pat.ptrL[i]; q < pat.ptrL[i + 1]; ++q)
            if (pat.colL[q] == k) target = &*at(F.l, q);
        } else {
          for (auto q = pat.ptrU[i]; q < pat.ptrU[i + 1]; ++q)
            if (pat.colU[q] == k) target = &*at(F.u, q);
        }
        if (target == nullptr) continue;
        for (unsigned long e = 0; e < bs; ++e) target[e] -= prod[e];
      }
      std::copy(Lij.begin(), Lij.end(), at(F.l, kl));
    }
    const auto inv = inverse(Blk(at(F.d, i), at(F.d, i) + bs));
    std::copy(inv.begin(), inv.end(), at(F.d, i));
  }
  return F;
}

/*! @brief The ILU apply of the factors F (in their numbering, perm[new] = old or empty): y = U^-1 L^-1 x. */
std::vector<double> ReferenceApply(const CSysMatrixILUTestAccess::Factors& F, unsigned long nVar, unsigned long n,
                                   const std::vector<su2uint>& perm, const std::vector<double>& x) {
  const auto bs = nVar * nVar;
  auto old = [&](unsigned long i) { return perm.empty() ? i : static_cast<unsigned long>(perm[i]); };
  std::vector<double> t(n * nVar), z(n * nVar), y(n * nVar, 0.0);
  for (unsigned long i = 0; i < n; ++i) {
    for (unsigned long a = 0; a < nVar; ++a) {
      double s = x[old(i) * nVar + a];
      for (auto k = F.ptrL[i]; k < F.ptrL[i + 1]; ++k)
        for (unsigned long b = 0; b < nVar; ++b) s -= F.l[k * bs + a * nVar + b] * t[F.colL[k] * nVar + b];
      t[i * nVar + a] = s;
    }
  }
  for (unsigned long i = n; i-- > 0;) {
    std::vector<double> aux(nVar);
    for (unsigned long a = 0; a < nVar; ++a) {
      double s = t[i * nVar + a];
      for (auto k = F.ptrU[i]; k < F.ptrU[i + 1]; ++k) {
        if (F.colU[k] >= n) break;
        for (unsigned long b = 0; b < nVar; ++b) s -= F.u[k * bs + a * nVar + b] * z[F.colU[k] * nVar + b];
      }
      aux[a] = s;
    }
    for (unsigned long a = 0; a < nVar; ++a) {
      double s = 0.0;
      for (unsigned long b = 0; b < nVar; ++b) s += F.d[i * bs + a * nVar + b] * aux[b];
      z[i * nVar + a] = s;
    }
  }
  for (unsigned long i = 0; i < n; ++i)
    for (unsigned long a = 0; a < nVar; ++a) y[old(i) * nVar + a] = z[i * nVar + a];
  return y;
}

}  // namespace

TEST_CASE("Exact GPU ILU factorization equals the CPU ILU(0)", "[LinearAlgebra][CUDA]") {
  if constexpr (std::is_same<TestScalar, double>::value) {
    for (const unsigned short nVar : {1, 2, 3, 4, 5}) {
      INFO("nVar " << nVar);
      Mesh mesh;
      CGeometry* geo = mesh.geo();
      auto cpuConfig = MakeConfig({"ENABLE_CUDA= NO", "LINEAR_SOLVER_PREC= ILU"});
      auto gpuConfig = MakeConfig({"ENABLE_CUDA= YES", "LINEAR_SOLVER_PREC= ILU", "LINEAR_SOLVER_ILU_GPU_FACTOR= EXACT"});
      auto matCpu = MakeMatrix(geo, cpuConfig.get(), nVar);
      auto matGpu = MakeMatrix(geo, gpuConfig.get(), nVar);
      const unsigned long n = geo->GetnPointDomain();
      const auto kind = static_cast<ENUM_LINEAR_SOLVER_PREC>(cpuConfig->GetKind_Linear_Solver_Prec());
      auto precCpu = std::unique_ptr<CPreconditioner<TestScalar>>(
          CPreconditioner<TestScalar>::Create(kind, *matCpu, geo, cpuConfig.get()));
      auto precGpu = std::unique_ptr<CPreconditioner<TestScalar>>(
          CPreconditioner<TestScalar>::Create(kind, *matGpu, geo, gpuConfig.get()));

      /*--- Two builds with different matrices: the exact factorization does not depend on the previous one. ---*/
      for (unsigned pass = 0; pass < 2; ++pass) {
        FillDiagonallyDominant(*matCpu, geo, nVar, 5005 + 17 * pass);
        FillDiagonallyDominant(*matGpu, geo, nVar, 5005 + 17 * pass);
        precCpu->Build();
        matGpu->HtDTransfer();
        precGpu->Build();

        const auto cpu = CSysMatrixILUTestAccess::Host(*matCpu, nVar, n);
        const auto gpu = CSysMatrixILUTestAccess::Device(*matGpu, nVar, n);
        REQUIRE(SamePattern(cpu, gpu));
        const auto diff = CompareFactors(cpu, gpu);
        std::cout << "exact GPU ILU(0) vs CPU, nVar " << nVar << ", pass " << pass << ": " << diff.nBits << " of "
                  << diff.n << " values differ in some bit, worst relative difference " << diff.worstRel << std::endl;
        CHECK(diff.worstRel <= 1e-13);
      }
    }
  } else {
    SUCCEED("Double only.");
  }
}

TEST_CASE("Reordered GPU ILU equals the host ILU(0) of the reordered matrix", "[LinearAlgebra][CUDA]") {
  if constexpr (std::is_same<TestScalar, double>::value) {
    for (const unsigned short nVar : {1, 3, 5}) {
      for (const bool exact : {true, false}) {
        INFO("nVar " << nVar << ", exact " << exact);
        Mesh mesh;
        CGeometry* geo = mesh.geo();
        auto config = MakeConfig({"ENABLE_CUDA= YES", "LINEAR_SOLVER_PREC= ILU", "LINEAR_SOLVER_ILU_GPU_ORDER= RCM",
                                  exact ? "LINEAR_SOLVER_ILU_GPU_FACTOR= EXACT" : "LINEAR_SOLVER_ILU_GPU_SWEEPS= 60"});
        auto mat = MakeMatrix(geo, config.get(), nVar);
        const unsigned long n = geo->GetnPointDomain(), nPoint = geo->GetnPoint();
        const auto kind = static_cast<ENUM_LINEAR_SOLVER_PREC>(config->GetKind_Linear_Solver_Prec());
        auto prec = std::unique_ptr<CPreconditioner<TestScalar>>(
            CPreconditioner<TestScalar>::Create(kind, *mat, geo, config.get()));

        FillDiagonallyDominant(*mat, geo, nVar, 6006);
        mat->HtDTransfer();
        prec->Build();

        const auto gpu = CSysMatrixILUTestAccess::Device(*mat, nVar, n);
        const auto A = CSysMatrixILUTestAccess::Matrix(*mat, nVar, n);

        /*--- It is a permutation of the domain points, and the factors keep the pattern of the matrix. ---*/
        REQUIRE(gpu.perm.size() == n);
        auto sorted = gpu.perm;
        std::sort(sorted.begin(), sorted.end());
        for (unsigned long i = 0; i < n; ++i) REQUIRE(sorted[i] == i);
        CHECK(gpu.colL.size() == A.colL.size());
        CHECK(gpu.colU.size() == A.colU.size());
        for (unsigned long i = 0; i < n; ++i) {
          for (auto k = gpu.ptrL[i]; k < gpu.ptrL[i + 1]; ++k) CHECK(gpu.colL[k] < i);
          for (auto k = gpu.ptrU[i]; k < gpu.ptrU[i + 1]; ++k) CHECK(gpu.colU[k] > i);
          for (auto k = gpu.ptrL[i] + 1; k < gpu.ptrL[i + 1]; ++k) CHECK(gpu.colL[k - 1] < gpu.colL[k]);
        }

        const auto ref = ReferenceIlu(A, gpu, nVar, n, gpu.perm);
        const auto diff = CompareFactors(ref, gpu);
        std::cout << "reordered GPU ILU(0) vs host reference, nVar " << nVar << (exact ? ", exact" : ", sweeps")
                  << ": worst relative difference " << diff.worstRel << ", levels " << gpu.nLevels << std::endl;
        CHECK(diff.worstRel <= (exact ? 1e-12 : 1e-9));

        /*--- The apply gathers and scatters: compare with the host apply of the reference factors. ---*/
        TestVec x(nPoint, n, nVar, 0.0), y(nPoint, n, nVar, 0.0);
        const auto hx = RandomHost(nPoint * nVar, 9009);
        for (unsigned long i = 0; i < nPoint * nVar; ++i) x[i] = hx[i];
        x.HtDTransfer();
        {
          DeviceExpressions on(true);
          (*prec)(x, y);
        }
        y.DtHTransfer();
        const auto yref = ReferenceApply(ref, nVar, n, gpu.perm, hx);
        double worst = 0.0;
        for (unsigned long i = 0; i < n * nVar; ++i)
          worst = std::max(worst, std::fabs(yref[i] - SU2_TYPE::GetValue(y[i])) / std::max(1.0, std::fabs(yref[i])));
        INFO("apply: worst relative difference " << worst);
        CHECK(worst <= (exact ? 1e-11 : 1e-8));
      }
    }
  } else {
    SUCCEED("Double only.");
  }
}

TEST_CASE("Config error: GPU ILU factorization option without the GPU ILU", "[.config-error]") {
  /*--- "are variants of the GPU ILU preconditioner" ---*/
  auto config = MakeConfig({"ENABLE_CUDA= YES", "LINEAR_SOLVER_PREC= LU_SGS", "LINEAR_SOLVER_ILU_GPU_FACTOR= EXACT"});
}

TEST_CASE("Config error: GPU ILU ordering option without the GPU", "[.config-error]") {
  auto config = MakeConfig({"ENABLE_CUDA= NO", "LINEAR_SOLVER_PREC= ILU", "LINEAR_SOLVER_ILU_GPU_ORDER= RCM"});
}

TEST_CASE("Config error: build sweeps with the exact GPU ILU factorization", "[.config-error]") {
  /*--- "does not apply with LINEAR_SOLVER_ILU_GPU_FACTOR= EXACT" ---*/
  auto config = MakeConfig({"ENABLE_CUDA= YES", "LINEAR_SOLVER_PREC= ILU", "LINEAR_SOLVER_ILU_GPU_FACTOR= EXACT",
                            "LINEAR_SOLVER_ILU_GPU_SWEEPS= 4"});
}

#endif  // SU2_ENABLE_CUDA_KERNELS
