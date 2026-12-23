/*!
 * \file mg_device_gpu.cpp
 * \brief Unit tests of the device multigrid transfer operators against the CPU functions.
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

#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "catch.hpp"
#include "../UnitQuadTestCase.hpp"
#include "../../Common/include/geometry/CMultiGridGeometry.hpp"
#include "../../SU2_CFD/include/integration/CMultiGridIntegration.hpp"
#include "../../SU2_CFD/include/solvers/CMultigridDevice.hpp"
#include "../../Common/include/containers/CDeviceMirror.hpp"

/*============================================================================================================
 * The device kernels of the multigrid transfer operators (CMultigridDevice.cu) against the CPU functions of
 * CMultiGridIntegration, on the 5 x 5 x 5 box mesh agglomerated once (MGLEVEL= 1), with no-slip walls (heat flux
 * markers) and Euler walls. The kernels use the same operations in the same order (explicit fused multiply-adds
 * where gcc contracts), the results are expected to be identical bit for bit, a difference in the sign of a zero
 * is accepted.
 *============================================================================================================*/

/*--- The CPU functions are private, the friend of CMultiGridIntegration gives the test access to them. ---*/
struct CMultiGridIntegrationTestAccess {
  static void ResidualTerm(CMultiGridIntegration& mg, CGeometry* g, CSolver* s) { mg.SetResidual_Term(g, s); }
  static void Restrict(CMultiGridIntegration& mg, CSolver* sf, CSolver* sc, CGeometry* gf, CGeometry* gc,
                       CConfig* c) {
    mg.SetRestricted_Solution(RUNTIME_FLOW_SYS, sf, sc, gf, gc, c);
  }
  static void Forcing(CMultiGridIntegration& mg, CSolver* sf, CSolver* sc, CGeometry* gf, CGeometry* gc, CConfig* c) {
    mg.SetForcing_Term(sf, sc, gf, gc, c, 1);
  }
  static void Prolong(CMultiGridIntegration& mg, CSolver* sf, CSolver* sc, CGeometry* gf, CGeometry* gc, CConfig* c) {
    mg.GetProlongated_Correction(RUNTIME_FLOW_SYS, sf, sc, gf, gc, c);
  }
  static void Smooth(CMultiGridIntegration& mg, CSolver* s, CGeometry* g, unsigned short n, su2double coeff,
                     CConfig* c) {
    mg.SmoothProlongated_Correction(RUNTIME_FLOW_SYS, s, g, n, coeff, c, 0);
  }
  static void SetCorrection(CMultiGridIntegration& mg, CSolver* s, CGeometry* g, CConfig* c) {
    mg.SetProlongated_Correction(s, g, c, 0);
  }
};

namespace {

/*--- Difference between the CPU and the device result, bit for bit. ---*/
struct DiffStats {
  size_t n = 0;          /*!< \brief Number of values compared. */
  size_t nBitwise = 0;   /*!< \brief Number of values that are not identical bit for bit (a sign of zero counts). */
  size_t nSignZero = 0;  /*!< \brief Of those, the ones that are +0 versus -0 (equal as numbers). */
  size_t nNonFinite = 0; /*!< \brief Values that are NaN or infinite on either side. */
  double maxAbs = 0.0;   /*!< \brief Largest absolute difference. */
  double maxRel = 0.0;   /*!< \brief Largest |a - b| / max(|a|, |b|). */
  size_t worst = 0;      /*!< \brief Index of the largest relative difference. */

  /*! \brief Number of bitwise mismatches, not counting the sign of zero. */
  size_t NumMismatch() const { return nBitwise - nSignZero; }
};

/*--- Compare two flat arrays of n values. ---*/
DiffStats Compare(const double* cpu, const double* dev, size_t n) {
  DiffStats s;
  s.n = n;
  for (size_t i = 0; i < n; ++i) {
    uint64_t a, b;
    std::memcpy(&a, &cpu[i], sizeof(a));
    std::memcpy(&b, &dev[i], sizeof(b));
    if (a == b) continue;
    ++s.nBitwise;
    if (cpu[i] == dev[i]) {
      ++s.nSignZero;  // +0 versus -0
      continue;
    }
    if (!std::isfinite(cpu[i]) || !std::isfinite(dev[i])) {
      ++s.nNonFinite;
      s.maxAbs = HUGE_VAL;
      s.maxRel = HUGE_VAL;
      s.worst = i;
      continue;
    }
    const double d = std::fabs(cpu[i] - dev[i]);
    const double m = std::max(std::fabs(cpu[i]), std::fabs(dev[i]));
    s.maxAbs = std::max(s.maxAbs, d);
    const double rel = d / m;
    if (rel > s.maxRel) {
      s.maxRel = rel;
      s.worst = i;
    }
  }
  return s;
}

/*--- Device copy of host values, for the operators of CTransitionDevice (they work on device arrays). ---*/
class DeviceCopy {
  std::vector<double> host;
  CDeviceMirror<double> mirror;

 public:
  explicit DeviceCopy(std::vector<double> values) : host(std::move(values)), mirror(host.data(), host.size()) {
    mirror.ToDevice();
  }
  /*! \brief Device array, which an operator may read and write. */
  double* Data() { return mirror.DeviceWrite(); }
  /*! \brief The values of the device array. */
  const std::vector<double>& Download() {
    mirror.ToHost();
    return host;
  }
};

struct MGCase {
  UnitQuadTestCase tc;
  std::unique_ptr<CMultiGridGeometry> coarse;
  CSolver** solFine = nullptr;
  CSolver** solCoarse = nullptr;
  std::unique_ptr<mg_gpu::CTransitionDevice> device;
  CMultiGridIntegration mg;
  size_t nVar = 0, nF = 0, nC = 0;
  std::mt19937 gen{12345};

  MGCase() {
    /*--- Euler walls on x, no-slip walls on y (the default markers), custom on z. ---*/
    auto& o = tc.config_options;
    const std::string custom = "MARKER_CUSTOM= ( x_minus, x_plus, z_plus, z_minus)\n";
    const auto pos = o.find(custom);
    REQUIRE(pos != std::string::npos);
    o.replace(pos, custom.size(), "MARKER_EULER= ( x_minus, x_plus )\nMARKER_CUSTOM= ( z_plus, z_minus)\n");
    tc.AddOption("MGLEVEL= 1");
    tc.AddOption("MG_MIN_MESHSIZE= 1");
    tc.AddOption("MG_CORRECTION_SMOOTH= (1, 1)");
    tc.InitConfig();
    tc.InitGeometry();
    auto* config = tc.config.get();
    auto* fine = tc.geometry.get();

    std::streambuf* orig = std::cout.rdbuf();
    std::cout.rdbuf(nullptr);
    coarse.reset(new CMultiGridGeometry(fine, config, 1));
    REQUIRE(config->GetnMGLevels() == 1);
    coarse->SetPoint_Connectivity(fine);
    coarse->SetEdges();
    coarse->SetVertex(fine, config);
    coarse->SetControlVolume(fine, ALLOCATE);
    coarse->SetBoundControlVolume(fine, config, ALLOCATE);
    coarse->SetCoord(fine);
    coarse->FindNormal_Neighbor(config);
    coarse->SetMGLevel(1);
    coarse->PreprocessP2PComms(coarse.get(), config);
    solFine = CSolverFactory::CreateSolverContainer(config->GetKind_Solver(), config, fine, 0);
    solCoarse = CSolverFactory::CreateSolverContainer(config->GetKind_Solver(), config, coarse.get(), 1);
    std::cout.rdbuf(orig);

    nVar = solFine[FLOW_SOL]->GetnVar();
    nF = fine->GetnPoint();
    nC = coarse->GetnPoint();
    REQUIRE(nC < nF);
    device = mg_gpu::MakeTransition(*fine, *coarse, *config);
  }

  ~MGCase() {
    delete solFine[FLOW_SOL];
    delete[] solFine;
    delete solCoarse[FLOW_SOL];
    delete[] solCoarse;
  }

  CSolver* F() { return solFine[FLOW_SOL]; }
  CSolver* C() { return solCoarse[FLOW_SOL]; }
  CGeometry* GF() { return tc.geometry.get(); }
  CGeometry* GC() { return coarse.get(); }
  CConfig* Cfg() { return tc.config.get(); }

  double Rand() { return std::uniform_real_distribution<double>(-2.0, 3.0)(gen); }

  /*--- Dense copy of a per-point array given its row accessor. ---*/
  template <class Fn>
  std::vector<double> Get(size_t rows, Fn row) const {
    std::vector<double> out(rows * nVar);
    for (size_t i = 0; i < rows; ++i)
      for (size_t v = 0; v < nVar; ++v) out[i * nVar + v] = row(i)[v];
    return out;
  }
  auto FineSol() { return Get(nF, [&](size_t i) { return F()->GetNodes()->GetSolution(i); }); }
  auto CoarseSol() { return Get(nC, [&](size_t i) { return C()->GetNodes()->GetSolution(i); }); }
  auto CoarseSolOld() { return Get(nC, [&](size_t i) { return C()->GetNodes()->GetSolution_Old(i); }); }
  auto FineRes() { return Get(nF, [&](size_t i) { return F()->LinSysRes.GetBlock(i); }); }
  auto CoarseRes() { return Get(nC, [&](size_t i) { return C()->LinSysRes.GetBlock(i); }); }
  auto FineTrunc() { return Get(nF, [&](size_t i) { return F()->GetNodes()->GetResTruncError(i); }); }
  auto CoarseTrunc() { return Get(nC, [&](size_t i) { return C()->GetNodes()->GetResTruncError(i); }); }

  void Randomize() {
    for (size_t i = 0; i < nF; ++i)
      for (size_t v = 0; v < nVar; ++v) {
        F()->GetNodes()->SetSolution(i, v, Rand());
        F()->LinSysRes(i, v) = Rand();
        F()->GetNodes()->GetResTruncError(i)[v] = Rand();
      }
    for (size_t i = 0; i < nC; ++i) {
      for (size_t v = 0; v < nVar; ++v) {
        C()->GetNodes()->SetSolution(i, v, Rand());
        C()->GetNodes()->SetSolution_Old(i, v, Rand());
        C()->LinSysRes(i, v) = Rand();
        C()->GetNodes()->GetResTruncError(i)[v] = Rand();
      }
      C()->GetNodes()->SetDensity(i, 0.5 + std::fabs(Rand()));
    }
  }

  static void Same(const std::vector<double>& cpu, const std::vector<double>& dev, const std::string& what) {
    REQUIRE(cpu.size() == dev.size());
    const auto d = Compare(cpu.data(), dev.data(), cpu.size());
    INFO(what << ": max abs " << d.maxAbs << ", max rel " << d.maxRel << ", " << d.NumMismatch() << " of " << d.n
              << " differ, worst index " << d.worst);
    CHECK(d.NumMismatch() == 0);
    CHECK(d.nNonFinite == 0);
    CHECK(d.n > 0);
  }
};

}  // namespace

TEST_CASE("Device multigrid transfer operators", "[CUDA]") {
  MGCase t;
  using Acc = CMultiGridIntegrationTestAccess;
  t.Randomize();

  SECTION("Agglomeration") {
    CHECK(t.device->GetnPointFine() == t.nF);
    CHECK(t.device->GetnPointCoarse() == t.nC);
    CHECK(t.device->GetnVar() == t.nVar);
    CHECK(t.device->HaloComplete());
    CHECK(t.device->GetBytes() > 0);

    /*--- The coarse grid has both kinds of walls, otherwise the sections below would not test them. ---*/
    size_t nEuler = 0, nViscous = 0;
    for (unsigned short m = 0; m < t.Cfg()->GetnMarker_All(); ++m) {
      if (t.Cfg()->GetMarker_All_KindBC(m) == EULER_WALL) nEuler += t.GC()->nVertex[m];
      if (t.Cfg()->GetViscous_Wall(m)) nViscous += t.GC()->nVertex[m];
    }
    CHECK(nEuler > 0);
    CHECK(nViscous > 0);
  }

  SECTION("Residual term") {
    auto trunc = t.FineTrunc();
    auto res = t.FineRes();
    DeviceCopy dTrunc(trunc), dRes(res);
    t.device->AddResidualTerm(dTrunc.Data(), dRes.Data());
    res = dRes.Download();
    Acc::ResidualTerm(t.mg, t.GF(), t.F());
    MGCase::Same(t.FineRes(), res, "fine residual");
  }

  SECTION("Restriction of the solution, no-slip wall and Euler wall") {
    const auto fineSol = t.FineSol();
    std::vector<double> rho(t.nC);
    for (size_t i = 0; i < t.nC; ++i) rho[i] = t.C()->GetNodes()->GetDensity(i);
    auto coarseSol = t.CoarseSol();
    DeviceCopy dFine(fineSol), dRho(rho), dCoarse(coarseSol);
    t.device->RestrictSolution(dFine.Data(), dRho.Data(), dCoarse.Data());
    coarseSol = dCoarse.Download();
    Acc::Restrict(t.mg, t.F(), t.C(), t.GF(), t.GC(), t.Cfg());
    MGCase::Same(t.CoarseSol(), coarseSol, "coarse solution");
  }

  SECTION("Forcing term") {
    const auto fineRes = t.FineRes();
    const auto coarseRes = t.CoarseRes();
    auto trunc = t.CoarseTrunc();
    DeviceCopy dFine(fineRes), dCoarse(coarseRes), dTrunc(trunc);
    t.device->ForcingTerm(SU2_TYPE::GetValue(t.Cfg()->GetDamp_Res_Restric()), dFine.Data(), dCoarse.Data(), dTrunc.Data());
    trunc = dTrunc.Download();
    Acc::Forcing(t.mg, t.F(), t.C(), t.GF(), t.GC(), t.Cfg());
    MGCase::Same(t.CoarseTrunc(), trunc, "coarse truncation error");
  }

  SECTION("Prolongation of the correction") {
    const auto fineSol = t.FineSol();
    const auto coarseSol = t.CoarseSol();
    auto old = t.CoarseSolOld();
    auto fineRes = t.FineRes();
    DeviceCopy dFine(fineSol), dCoarse(coarseSol), dOld(old), dRes(fineRes);
    t.device->ProlongCorrection(dFine.Data(), dCoarse.Data(), dOld.Data(), dRes.Data());
    old = dOld.Download();
    fineRes = dRes.Download();
    Acc::Prolong(t.mg, t.F(), t.C(), t.GF(), t.GC(), t.Cfg());
    MGCase::Same(t.CoarseSolOld(), old, "coarse correction");
    MGCase::Same(t.FineRes(), fineRes, "fine correction");
  }

  SECTION("Smoothing of the correction") {
    for (unsigned n : {1u, 3u}) {
      auto res = t.FineRes();
      DeviceCopy dRes(res);
      t.device->SmoothCorrection(n, 1.25, dRes.Data());
      res = dRes.Download();
      Acc::Smooth(t.mg, t.F(), t.GF(), n, 1.25, t.Cfg());
      MGCase::Same(t.FineRes(), res, "smoothed correction, passes " + std::to_string(n));
    }
  }

  SECTION("Update of the fine solution, with a NaN in the correction") {
    t.F()->LinSysRes(7, 1) = std::numeric_limits<double>::quiet_NaN();
    auto res = t.FineRes();
    auto sol = t.FineSol();
    DeviceCopy dRes(res), dSol(sol);
    t.device->SetCorrection(SU2_TYPE::GetValue(t.Cfg()->GetDamp_Correc_Prolong()), dRes.Data(), dSol.Data());
    res = dRes.Download();
    sol = dSol.Download();
    Acc::SetCorrection(t.mg, t.F(), t.GF(), t.Cfg());
    MGCase::Same(t.FineRes(), res, "correction after the NaN removal");
    MGCase::Same(t.FineSol(), sol, "fine solution");
  }
}

#endif  // SU2_ENABLE_GEOMETRY_DEVICE
