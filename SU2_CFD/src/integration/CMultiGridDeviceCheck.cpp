/*!
 * \file CMultiGridDeviceCheck.cpp
 * \brief Debug check of the device multigrid transfer kernels against the CPU functions (SU2_GPU_CHECK_MG).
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

#include "../../include/integration/CMultiGridDeviceCheck.hpp"

#ifdef SU2_ENABLE_GEOMETRY_DEVICE

#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "../../../Common/include/geometry/CGeometry.hpp"
#include "../../../Common/include/parallelization/omp_structure.hpp"
#include "../../include/solvers/CMultigridDevice.hpp"
#include "../../include/solvers/CSolver.hpp"

namespace mgcheck {
namespace {

int ReadMode() {
  const char* e = std::getenv("SU2_GPU_CHECK_MG");
  if (e == nullptr || *e == '\0') return 0;
  const int m = std::atoi(e);
  return m > 0 ? m : 0;
}

const char* Name(Op op) {
  switch (op) {
    case Op::RESIDUAL_TERM: return "residual term";
    case Op::RESTRICT: return "restrict solution";
    case Op::FORCING: return "forcing term";
    case Op::PROLONG: return "prolong correction";
    case Op::SMOOTH: return "smooth correction";
    case Op::SETCORR: return "set correction";
  }
  return "?";
}

struct Entry {
  mg_gpu::DiffStats stats;
  size_t calls = 0;
};

using TableType = std::map<std::pair<int, int>, Entry>;  // (level of the fine grid, operator)

TableType& Table() {
  static TableType table;
  return table;
}

int& RankOf() {
  static int rank = 0;
  return rank;
}

void Report() {
  const auto& table = Table();
  if (table.empty()) return;
  std::ostringstream os;
  os << "\nSU2_GPU_CHECK_MG: device transfer kernels against the CPU functions (rank " << RankOf() << ")\n"
     << std::left << std::setw(20) << "operator" << std::right << std::setw(6) << "level" << std::setw(8) << "calls"
     << std::setw(14) << "values" << std::setw(12) << "max abs" << std::setw(12) << "max rel" << std::setw(11)
     << "mismatch" << std::setw(10) << "+0/-0" << '\n';
  for (const auto& kv : table) {
    const auto& s = kv.second.stats;
    os << std::left << std::setw(20) << Name(static_cast<Op>(kv.first.second)) << std::right << std::setw(6)
       << kv.first.first << std::setw(8) << kv.second.calls << std::setw(14) << s.n << std::setw(12)
       << std::scientific << std::setprecision(2) << s.maxAbs << std::setw(12) << s.maxRel << std::defaultfloat
       << std::setw(11) << s.NumMismatch() << std::setw(10) << s.nSignZero << '\n';
  }
  std::cout << os.str() << std::flush;
}

struct Shared {
  std::unique_ptr<mg_gpu::CTransitionDevice> device;
  std::vector<double> before, before2;
};

std::map<const CGeometry*, Shared>& States() {
  static std::map<const CGeometry*, Shared> states;
  return states;
}

template <class F>
void Gather(std::vector<double>& out, size_t nRows, size_t nVar, F row) {
  out.resize(nRows * nVar);
  for (size_t i = 0; i < nRows; ++i) {
    const double* r = row(i);
    for (size_t v = 0; v < nVar; ++v) out[i * nVar + v] = r[v];
  }
}

bool Supported(CSolver* fine, CGeometry* geo, CConfig* config, std::string& why) {
  const auto kind = config->GetKind_Solver();
  if (kind != MAIN_SOLVER::EULER && kind != MAIN_SOLVER::NAVIER_STOKES && kind != MAIN_SOLVER::RANS) {
    why = "only the compressible Euler, Navier-Stokes and RANS solvers are implemented";
  } else if (config->GetKind_Regime() != ENUM_REGIME::COMPRESSIBLE) {
    why = "only compressible flow is implemented";
  } else if (config->GetGrid_Movement() || config->GetDynamic_Grid()) {
    why = "grid movement is not implemented";
  } else if (fine->GetnVar() != geo->GetnDim() + 2u || fine->GetnVar() > 8) {
    why = "unexpected number of variables";
  } else {
    return true;
  }
  return false;
}

}  // namespace

bool Enabled() {
  static const int mode = ReadMode();
  return mode > 0;
}

Checker::Checker(bool isFlow, CSolver* solFine, CSolver* solCoarse, CGeometry* gFine, CGeometry* gCoarse,
                 CConfig* cfg, unsigned short iMesh)
    : fine(solFine), coarse(solCoarse), geoFine(gFine), geoCoarse(gCoarse), config(cfg), level(iMesh) {
  if (!Enabled() || !isFlow) return;
  std::string why;
  if (!Supported(fine, geoFine, config, why)) {
    static bool said = false;
    if (!said && SU2_MPI::GetRank() == MASTER_NODE) {
      said = true;
      std::cout << "SU2_GPU_CHECK_MG: not checked, " << why << "." << std::endl;
    }
    return;
  }
  active = true;
}

void Checker::Pre(Op op) {
  if (!active) return;
  BEGIN_SU2_OMP_SAFE_GLOBAL_ACCESS {
    static bool first = true;
    if (first) {
      first = false;
      RankOf() = SU2_MPI::GetRank();
      /*--- The table has to be built before Report is registered: handlers and destructors of statics run in the
       *    reverse order of their registration. ---*/
      Table();
      std::atexit(Report);
    }
    auto& st = States()[geoCoarse];
    if (!st.device) st.device = mg_gpu::MakeTransition(*geoFine, *geoCoarse, *config);
    const size_t nVar = st.device->GetnVar();
    const size_t nF = geoFine->GetnPoint(), nC = geoCoarse->GetnPoint();
    st.before.clear();
    st.before2.clear();
    switch (op) {
      case Op::RESIDUAL_TERM:
      case Op::SMOOTH:
        Gather(st.before, nF, nVar, [&](size_t i) { return fine->LinSysRes.GetBlock(i); });
        break;
      case Op::RESTRICT:
        Gather(st.before, nC, nVar, [&](size_t i) { return coarse->GetNodes()->GetSolution(i); });
        break;
      case Op::FORCING:
        Gather(st.before, nC, nVar, [&](size_t i) { return coarse->GetNodes()->GetResTruncError(i); });
        break;
      case Op::PROLONG:
        Gather(st.before, nC, nVar, [&](size_t i) { return coarse->GetNodes()->GetSolution_Old(i); });
        Gather(st.before2, nF, nVar, [&](size_t i) { return fine->LinSysRes.GetBlock(i); });
        break;
      case Op::SETCORR:
        Gather(st.before, nF, nVar, [&](size_t i) { return fine->LinSysRes.GetBlock(i); });
        Gather(st.before2, nF, nVar, [&](size_t i) { return fine->GetNodes()->GetSolution(i); });
        break;
    }
  }
  END_SU2_OMP_SAFE_GLOBAL_ACCESS
}

void Checker::Post(Op op, double param, unsigned nSmooth) {
  if (!active) return;
  BEGIN_SU2_OMP_SAFE_GLOBAL_ACCESS {
    auto& st = States()[geoCoarse];
    auto& dev = *st.device;
    const size_t nVar = dev.GetnVar();
    const size_t nF = geoFine->GetnPoint(), nC = geoCoarse->GetnPoint();
    /*--- Halo rows are compared only if the device exchange can fill them. ---*/
    const size_t rowsF = dev.HaloComplete() ? nF : geoFine->GetnPointDomain();
    const size_t rowsC = dev.HaloComplete() ? nC : geoCoarse->GetnPointDomain();

    std::vector<double> cpu, cpu2, inA, inB, inC;
    mg_gpu::DiffStats stats;
    auto finRes = [&](size_t i) { return fine->LinSysRes.GetBlock(i); };
    auto finSol = [&](size_t i) { return fine->GetNodes()->GetSolution(i); };
    auto coaSol = [&](size_t i) { return coarse->GetNodes()->GetSolution(i); };
    auto coaRes = [&](size_t i) { return coarse->LinSysRes.GetBlock(i); };

    switch (op) {
      case Op::RESIDUAL_TERM: {
        Gather(inA, nF, nVar, [&](size_t i) { return fine->GetNodes()->GetResTruncError(i); });
        auto out = st.before;
        dev.AddResidualTermHost(inA.data(), out.data());
        Gather(cpu, nF, nVar, finRes);
        stats = mg_gpu::Compare(cpu.data(), out.data(), nF * nVar);
        break;
      }
      case Op::RESTRICT: {
        Gather(inA, nF, nVar, finSol);
        inB.resize(nC);
        for (size_t i = 0; i < nC; ++i) inB[i] = coarse->GetNodes()->GetDensity(i);
        auto out = st.before;
        dev.RestrictSolutionHost(inA.data(), inB.data(), out.data());
        Gather(cpu, nC, nVar, coaSol);
        stats = mg_gpu::Compare(cpu.data(), out.data(), rowsC * nVar);
        break;
      }
      case Op::FORCING: {
        Gather(inA, nF, nVar, finRes);
        Gather(inB, nC, nVar, coaRes);
        auto out = st.before;
        dev.ForcingTermHost(param, inA.data(), inB.data(), out.data());
        Gather(cpu, nC, nVar, [&](size_t i) { return coarse->GetNodes()->GetResTruncError(i); });
        stats = mg_gpu::Compare(cpu.data(), out.data(), nC * nVar);
        break;
      }
      case Op::PROLONG: {
        Gather(inA, nF, nVar, finSol);
        Gather(inB, nC, nVar, coaSol);
        auto outOld = st.before;
        auto outRes = st.before2;
        dev.ProlongCorrectionHost(inA.data(), inB.data(), outOld.data(), outRes.data());
        Gather(cpu, nC, nVar, [&](size_t i) { return coarse->GetNodes()->GetSolution_Old(i); });
        Gather(cpu2, nF, nVar, finRes);
        stats = mg_gpu::Compare(cpu.data(), outOld.data(), rowsC * nVar);
        stats.Merge(mg_gpu::Compare(cpu2.data(), outRes.data(), rowsF * nVar));
        break;
      }
      case Op::SMOOTH: {
        auto out = st.before;
        dev.SmoothCorrectionHost(nSmooth, param, out.data());
        Gather(cpu, nF, nVar, finRes);
        stats = mg_gpu::Compare(cpu.data(), out.data(), rowsF * nVar);
        break;
      }
      case Op::SETCORR: {
        auto outRes = st.before;
        auto outSol = st.before2;
        dev.SetCorrectionHost(param, outRes.data(), outSol.data());
        Gather(cpu, nF, nVar, finRes);
        Gather(cpu2, nF, nVar, finSol);
        stats = mg_gpu::Compare(cpu.data(), outRes.data(), nF * nVar);
        stats.Merge(mg_gpu::Compare(cpu2.data(), outSol.data(), rowsF * nVar));
        break;
      }
    }

    auto& entry = Table()[{static_cast<int>(level), static_cast<int>(op)}];
    entry.calls++;
    entry.stats.Merge(stats);

    static const int mode = ReadMode();
    if (mode == 1 && (stats.NumMismatch() > 0 || stats.nNonFinite > 0)) {
      std::ostringstream os;
      os << "SU2_GPU_CHECK_MG: the device kernel of \"" << Name(op) << "\" at level " << level
         << " differs from the CPU function: " << stats.NumMismatch() << " of " << stats.n
         << " values differ bitwise, max abs " << stats.maxAbs << ", max rel " << stats.maxRel
         << ", worst value index " << stats.worst << " (row " << stats.worst / nVar << ", column "
         << stats.worst % nVar << ").";
      SU2_MPI::Error(os.str(), CURRENT_FUNCTION);
    }
  }
  END_SU2_OMP_SAFE_GLOBAL_ACCESS
}

}  // namespace mgcheck

#endif  // SU2_ENABLE_GEOMETRY_DEVICE
