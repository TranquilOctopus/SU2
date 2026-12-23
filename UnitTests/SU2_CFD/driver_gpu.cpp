/*!
 * \file driver_gpu.cpp
 * \brief Unit tests of GPU runs through the drivers: what the drivers, the output and the Python interface see on the
 *        host, against the CPU runs.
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
#include <cstdio>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "catch.hpp"
#include "../../SU2_CFD/include/drivers/CMultizoneDriver.hpp"
#include "../../SU2_CFD/include/drivers/CSinglezoneDriver.hpp"
#include "../../SU2_CFD/include/solvers/CSolver.hpp"

/*============================================================================================================
 * Each case runs a driver in this process on a config and a small mesh written to temporary files, once with
 * ENABLE_CUDA= NO and once on the GPU (CUDA_OFFLOAD), one driver at a time, and compares what the host sees.
 * The linear systems are solved to 1e-13, so the two runs differ by round-off only.
 *============================================================================================================*/

namespace {

/*--- Names of the temporary files, in the working directory. ---*/
const std::string kMeshFile = "driver_gpu_tmp.su2";
const std::string kConfigFile = "driver_gpu_tmp.cfg";
const std::string kHistoryFile = "driver_gpu_tmp_history";

/*--- Tolerance of the comparisons of the GPU with the CPU, relative to the largest value of each variable. ---*/
constexpr double kTol = 1e-8;

struct Silence {
  std::streambuf* orig;
  Silence() : orig(std::cout.rdbuf(nullptr)) {}
  ~Silence() { std::cout.rdbuf(orig); }
};

struct MeshSize {
  unsigned nx, ny;
};

/*--- A channel of (nx-1) x (ny-1) quads over [0, 3] x [0, 1] with a bump on the lower side and the rows of points
 *    closer together near it. The marker "internal" is the line of interior edges at the middle column, away from
 *    the other markers and their normal neighbors. ---*/
void WriteMesh(const MeshSize size) {
  if (SU2_MPI::GetRank() != MASTER_NODE) return;
  const unsigned nx = size.nx, ny = size.ny;
  std::ofstream file(kMeshFile);
  file.precision(17);
  const auto point = [nx](unsigned i, unsigned j) { return j * nx + i; };

  file << "NDIME= 2\nNELEM= " << (nx - 1) * (ny - 1) << "\n";
  for (unsigned j = 0; j + 1 < ny; ++j) {
    for (unsigned i = 0; i + 1 < nx; ++i) {
      file << "9 " << point(i, j) << " " << point(i + 1, j) << " " << point(i + 1, j + 1) << " " << point(i, j + 1)
           << "\n";
    }
  }
  file << "NPOIN= " << nx * ny << "\n";
  for (unsigned j = 0; j < ny; ++j) {
    for (unsigned i = 0; i < nx; ++i) {
      const double x = 3.0 * i / (nx - 1);
      const double s = static_cast<double>(j) / (ny - 1);
      const double y = s * (0.3 + 0.7 * s);
      const double bump = (x > 1.0 && x < 2.0) ? 0.1 * std::pow(std::sin(3.14159265358979323846 * (x - 1.0)), 2) : 0.0;
      file << x << " " << bump + (1.0 - bump) * y << "\n";
    }
  }

  using Edges = std::vector<std::pair<unsigned, unsigned>>;
  Edges lower, upper, inlet, outlet, internal;
  for (unsigned i = 0; i + 1 < nx; ++i) {
    lower.emplace_back(point(i, 0), point(i + 1, 0));
    upper.emplace_back(point(i + 1, ny - 1), point(i, ny - 1));
  }
  for (unsigned j = 0; j + 1 < ny; ++j) {
    inlet.emplace_back(point(0, j + 1), point(0, j));
    outlet.emplace_back(point(nx - 1, j), point(nx - 1, j + 1));
  }
  for (unsigned j = 2; j + 3 < ny; ++j) internal.emplace_back(point(nx / 2, j), point(nx / 2, j + 1));

  file << "NMARK= 5\n";
  const std::pair<const char*, const Edges*> markers[] = {
      {"lower", &lower}, {"upper", &upper}, {"inlet", &inlet}, {"outlet", &outlet}, {"internal", &internal}};
  for (const auto& marker : markers) {
    file << "MARKER_TAG= " << marker.first << "\nMARKER_ELEMS= " << marker.second->size() << "\n";
    for (const auto& edge : *marker.second) file << "3 " << edge.first << " " << edge.second << "\n";
  }
}

enum class Model { EULER, SA, SST };

/*--- The options of a case. "offload" is empty for the CPU run. ---*/
std::string Options(Model model, bool gpu, const std::string& extra = "") {
  std::string opt =
      "MACH_NUMBER= 0.5\n"
      "AOA= 0.0\n"
      "INIT_OPTION= TD_CONDITIONS\n"
      "FREESTREAM_PRESSURE= 101325.0\n"
      "FREESTREAM_TEMPERATURE= 288.15\n"
      "MARKER_FAR= (inlet, upper)\n"
      "MARKER_OUTLET= (outlet, 101325.0)\n"
      "MARKER_INTERNAL= (internal)\n"
      "MARKER_ANALYZE= (outlet, internal)\n"
      "MARKER_PLOTTING= (lower)\n"
      "MARKER_MONITORING= (lower)\n"
      "NUM_METHOD_GRAD= WEIGHTED_LEAST_SQUARES\n"
      "CONV_NUM_METHOD_FLOW= ROE\n"
      "MUSCL_FLOW= YES\n"
      "SLOPE_LIMITER_FLOW= VENKATAKRISHNAN\n"
      "VENKAT_LIMITER_COEFF= 0.05\n"
      "TIME_DISCRE_FLOW= EULER_IMPLICIT\n"
      "CFL_NUMBER= 5.0\n"
      "CFL_ADAPT= NO\n"
      "LINEAR_SOLVER= FGMRES\n"
      "LINEAR_SOLVER_PREC= JACOBI\n"
      "LINEAR_SOLVER_ERROR= 1E-13\n"
      "LINEAR_SOLVER_ITER= 900\n"
      /*--- Coloured edge loops on the CPU too: the GPU has no reducer strategy, whose turbulence diagonal differs. ---*/
      "EDGE_COLORING_GROUP_SIZE= 1\n"
      "OUTPUT_FILES= NONE\n"
      "HISTORY_OUTPUT= (ITER, RMS_RES)\n"
      "SCREEN_OUTPUT= (INNER_ITER)\n";

  if (model == Model::EULER) {
    opt +=
        "SOLVER= EULER\n"
        "MARKER_EULER= (lower)\n";
  } else {
    opt +=
        "SOLVER= RANS\n"
        "MARKER_HEATFLUX= (lower, 0.0)\n"
        "CONV_NUM_METHOD_TURB= SCALAR_UPWIND\n"
        "MUSCL_TURB= YES\n"
        "SLOPE_LIMITER_TURB= VENKATAKRISHNAN\n"
        "TIME_DISCRE_TURB= EULER_IMPLICIT\n"
        "CFL_REDUCTION_TURB= 1.0\n";
    opt += (model == Model::SA) ? "KIND_TURB_MODEL= SA\n" : "KIND_TURB_MODEL= SST\n";
  }

  if (gpu) {
    opt += "ENABLE_CUDA= YES\n";
    opt += (model == Model::EULER) ? "CUDA_OFFLOAD= (GRADIENTS, LIMITERS, FLUXES)\n"
                                   : "CUDA_OFFLOAD= (GRADIENTS, LIMITERS, FLUXES, TURBULENCE)\n";
  } else {
    opt += "ENABLE_CUDA= NO\n";
  }
  return opt + extra;
}

/*--- A driver with access to its solvers. ---*/
template <class Base>
class CTestDriver : public Base {
 public:
  using Base::Base;
  CSolver* Solver(unsigned short iSol) { return this->solver_container[ZONE_0][INST_0][MESH_0][iSol]; }
  CConfig* Config() { return this->config_container[ZONE_0]; }
};

/*--- The files, the driver and, on destruction, the removal of both. ---*/
template <class Base>
class CTestRun {
  std::vector<char> configName;
  std::unique_ptr<CTestDriver<Base>> ptr;
  unsigned long timeIter = 0;

 public:
  CTestRun(const std::string& options, const MeshSize size = {17, 13}) {
    WriteMesh(size);
    if (SU2_MPI::GetRank() == MASTER_NODE) {
      std::ofstream(kConfigFile) << options << "MESH_FORMAT= SU2\nMESH_FILENAME= " << kMeshFile
                                 << "\nCONV_FILENAME= " << kHistoryFile << "\n";
    }
    SU2_MPI::Barrier(SU2_MPI::GetComm());
    configName.assign(kConfigFile.begin(), kConfigFile.end());
    configName.push_back('\0');
    Silence silence;
    ptr.reset(new CTestDriver<Base>(configName.data(), 1, SU2_MPI::GetComm()));
  }

  ~CTestRun() {
    Silence silence;
    ptr->Finalize();
    ptr.reset();
    SU2_MPI::Barrier(SU2_MPI::GetComm());
    /*--- The multizone driver writes the outer history under the name of its config file. ---*/
    for (const auto& name : {kMeshFile, kConfigFile, std::string("driver_gpu_tmp.csv"), kHistoryFile + ".csv",
                             kHistoryFile + "_0.csv"}) {
      std::remove(name.c_str());
    }
  }

  CTestDriver<Base>& driver() { return *ptr; }

  /*--- One time iteration, or with INNER_ITER= 1 one iteration of a steady problem, as the Python wrapper runs it. ---*/
  void Iterate(unsigned n = 1) {
    Silence silence;
    for (unsigned i = 0; i < n; ++i, ++timeIter) {
      ptr->Preprocess(timeIter);
      ptr->Run();
      ptr->Postprocess();
      ptr->Update();
      ptr->Monitor(timeIter);
      ptr->Output(timeIter);
    }
  }
};

using CSingleRun = CTestRun<CSinglezoneDriver>;

/*--- Tables read through the views of the Python interface, or from host containers. ---*/
struct Table {
  std::vector<double> data;
  size_t cols = 0;
};

template <class View>
Table Read(const View& view) {
  Table t;
  const auto shape = view.Shape();
  t.cols = shape.second;
  for (unsigned long i = 0; i < shape.first; ++i)
    for (unsigned long j = 0; j < shape.second; ++j) t.data.push_back(view.Get(i, j));
  return t;
}

Table Read(const CPyWrapper3DMatrixView& view) {
  Table t;
  const auto shape = view.Shape();
  t.cols = shape[1] * shape[2];
  for (unsigned long i = 0; i < shape[0]; ++i)
    for (unsigned long j = 0; j < shape[1]; ++j)
      for (unsigned long k = 0; k < shape[2]; ++k) t.data.push_back(view.Get(i, j, k));
  return t;
}

/*--- The largest difference of two tables, relative to the largest magnitude of the column in the first one. ---*/
double Difference(const Table& a, const Table& b) {
  const double inf = std::numeric_limits<double>::infinity();
  if (a.cols != b.cols || a.data.size() != b.data.size() || a.data.empty()) return inf;
  double worst = 0.0;
  for (size_t col = 0; col < a.cols; ++col) {
    double scale = 0.0, diff = 0.0;
    for (size_t i = col; i < a.data.size(); i += a.cols) {
      if (!std::isfinite(a.data[i]) || !std::isfinite(b.data[i])) return inf;
      scale = std::max(scale, std::abs(a.data[i]));
      diff = std::max(diff, std::abs(a.data[i] - b.data[i]));
    }
    worst = std::max(worst, scale > 0.0 ? diff / scale : diff);
  }
  return worst;
}

using Snapshot = std::vector<std::pair<std::string, Table>>;

void CheckClose(const Snapshot& cpu, const Snapshot& gpu, double tol = kTol) {
  REQUIRE(cpu.size() == gpu.size());
  for (size_t i = 0; i < cpu.size(); ++i) {
    INFO(cpu[i].first);
    CHECK(Difference(cpu[i].second, gpu[i].second) <= tol);
  }
}

void CheckSameBits(const Snapshot& a, const Snapshot& b) {
  REQUIRE(a.size() == b.size());
  for (size_t i = 0; i < a.size(); ++i) {
    INFO(a[i].first);
    CHECK(a[i].second.data == b[i].second.data);
  }
}

/*--- Everything the Python accessors of the flow and of the turbulence model give. ---*/
Snapshot ReadViews(CSingleRun& run, bool turbulent, const std::string& when) {
  auto& driver = run.driver();
  const auto markers = driver.GetMarkerIndices();
  const auto outlet = markers.at("outlet"), lower = markers.at("lower");
  Snapshot s;
  s.emplace_back(when + " flow Solution", Read(driver.Solution(FLOW_SOL)));
  s.emplace_back(when + " flow MarkerSolution", Read(driver.MarkerSolution(FLOW_SOL, outlet)));
  s.emplace_back(when + " Primitives", Read(driver.Primitives()));
  s.emplace_back(when + " MarkerPrimitives", Read(driver.MarkerPrimitives(lower)));
  if (turbulent) {
    s.emplace_back(when + " turbulence Solution", Read(driver.Solution(TURB_SOL)));
    s.emplace_back(when + " turbulence MarkerSolution", Read(driver.MarkerSolution(TURB_SOL, outlet)));
    s.emplace_back(when + " turbulence Gradient", Read(driver.Gradient(TURB_SOL)));
  }
  return s;
}

/*--- Raises the density, momentum and energy of some points (same velocity and temperature) and the turbulence
 *    variables, through the views of the whole field or of the markers. ---*/
template <class View>
void Scale(View view, unsigned long first, unsigned long step, double factor) {
  const auto shape = view.Shape();
  for (unsigned long i = first; i < shape.first; i += step)
    for (unsigned long j = 0; j < shape.second; ++j) view.Set(i, j, view.Get(i, j) * factor);
}

enum class Write { NONE, FIELD, MARKER };

void Modify(CSingleRun& run, Write kind, bool turbulent) {
  auto& driver = run.driver();
  if (kind == Write::FIELD) {
    Scale(driver.Solution(FLOW_SOL), 3, 7, 1.02);
    if (turbulent) Scale(driver.Solution(TURB_SOL), 5, 4, 1.4);
  } else if (kind == Write::MARKER) {
    const auto markers = driver.GetMarkerIndices();
    Scale(driver.MarkerSolution(FLOW_SOL, markers.at("internal")), 0, 1, 1.02);
    if (turbulent) Scale(driver.MarkerSolution(TURB_SOL, markers.at("outlet")), 0, 1, 1.4);
  }
}

/*--- Runs "before" iterations, writes, runs two more, and returns the solutions. ---*/
Snapshot RunWithWrite(Model model, bool gpu, Write kind, unsigned before) {
  const bool turbulent = model != Model::EULER;
  CSingleRun run(Options(model, gpu, "INNER_ITER= 1\n"));
  run.Iterate(before);
  Modify(run, kind, turbulent);
  run.Iterate(2);
  Snapshot s;
  s.emplace_back("flow Solution", Read(run.driver().Solution(FLOW_SOL)));
  if (turbulent) s.emplace_back("turbulence Solution", Read(run.driver().Solution(TURB_SOL)));
  return s;
}

const std::string kDualTime =
    "TIME_DOMAIN= YES\n"
    "TIME_MARCHING= DUAL_TIME_STEPPING-2ND_ORDER\n"
    "TIME_STEP= 5E-4\n"
    "TIME_ITER= 100\n"
    "MAX_TIME= 1E10\n"
    "INNER_ITER= 2\n";

enum class TimeLevels { IGNORE, READ, WRITE };

/*--- Three time steps of SA. Between the inner iterations of the second and third one the time levels are read, or
 *    written, through the views. ---*/
Snapshot RunUnsteady(bool gpu, TimeLevels kind) {
  CSingleRun run(Options(Model::SA, gpu, kDualTime));
  auto& driver = run.driver();
  const auto markers = driver.GetMarkerIndices();
  Snapshot s;
  run.Iterate();
  for (unsigned long iTime = 1; iTime < 3; ++iTime) {
    {
      Silence silence;
      driver.Preprocess(iTime);
      driver.Run();
    }
    if (kind == TimeLevels::WRITE && iTime == 1) {
      Scale(driver.SolutionTimeN(FLOW_SOL), 3, 7, 1.02);
      Scale(driver.SolutionTimeN1(FLOW_SOL), 4, 9, 0.99);
      Scale(driver.SolutionTimeN(TURB_SOL), 5, 4, 1.4);
      Scale(driver.SolutionTimeN1(TURB_SOL), 6, 5, 0.7);
    } else if (kind == TimeLevels::WRITE) {
      Scale(driver.MarkerSolutionTimeN(FLOW_SOL, markers.at("internal")), 0, 1, 1.02);
      Scale(driver.MarkerSolutionTimeN1(FLOW_SOL, markers.at("internal")), 0, 1, 0.99);
      Scale(driver.MarkerSolutionTimeN(TURB_SOL, markers.at("outlet")), 0, 1, 1.4);
      Scale(driver.MarkerSolutionTimeN1(TURB_SOL, markers.at("outlet")), 0, 1, 0.7);
    } else if (kind == TimeLevels::READ) {
      for (const auto iSol : {FLOW_SOL, TURB_SOL}) {
        Read(driver.SolutionTimeN(iSol));
        Read(driver.SolutionTimeN1(iSol));
        Read(driver.MarkerSolutionTimeN(iSol, markers.at("outlet")));
        Read(driver.MarkerSolutionTimeN1(iSol, markers.at("outlet")));
      }
    }
    {
      Silence silence;
      driver.Run();
      driver.Postprocess();
      driver.Update();
      driver.Monitor(iTime);
      driver.Output(iTime);
    }
  }
  s.emplace_back("flow Solution", Read(driver.Solution(FLOW_SOL)));
  s.emplace_back("turbulence Solution", Read(driver.Solution(TURB_SOL)));
  return s;
}

}  // namespace

TEST_CASE("The multizone outer residuals of a GPU run are those of the CPU", "[CUDA][Driver]") {
  for (const auto model : {Model::EULER, Model::SA}) {
    std::vector<std::string> fields = {"BGS_DENSITY", "BGS_ENERGY"};
    if (model == Model::SA) fields.emplace_back("BGS_NU_TILDE");
    INFO("model " << static_cast<int>(model));

    auto residuals = [&](bool gpu) {
      CTestRun<CMultizoneDriver> run(Options(model, gpu, "MULTIZONE= YES\nOUTER_ITER= 4\nINNER_ITER= 1\n"));
      Silence silence;
      run.driver().StartSolver();
      std::vector<double> values;
      for (const auto& field : fields) values.push_back(run.driver().GetOutputValue(field));
      return values;
    };
    const auto cpu = residuals(false), gpu = residuals(true);
    for (size_t i = 0; i < fields.size(); ++i) {
      INFO(fields[i]);
      /*--- Base 10 logarithms: the residuals are not the zeros of an unchanged solution. ---*/
      CHECK(cpu[i] > -10.0);
      CHECK(gpu[i] == Approx(cpu[i]).margin(1e-6).epsilon(0));
    }
  }
}

TEST_CASE("The Python accessors give the values of a GPU run", "[CUDA][Driver]") {
  for (const auto model : {Model::SA, Model::SST}) {
    INFO("model " << static_cast<int>(model));
    auto values = [&](bool gpu) {
      CSingleRun run(Options(model, gpu, "INNER_ITER= 1\n"));
      Snapshot all;
      for (int iter = 1; iter <= 3; ++iter) {
        run.Iterate();
        const auto s = ReadViews(run, true, "iteration " + std::to_string(iter));
        all.insert(all.end(), s.begin(), s.end());
      }
      return all;
    };
    CheckClose(values(false), values(true));
  }
}

TEST_CASE("Values written through the Python accessors reach the GPU", "[CUDA][Driver]") {
  for (const auto model : {Model::SA, Model::SST}) {
    const auto unmodified = RunWithWrite(model, false, Write::NONE, 2);
    for (const auto kind : {Write::FIELD, Write::MARKER}) {
      INFO("model " << static_cast<int>(model) << ", write " << static_cast<int>(kind));
      const auto cpu = RunWithWrite(model, false, kind, 2);
      /*--- The modification matters. ---*/
      for (size_t i = 0; i < cpu.size(); ++i) CHECK(Difference(unmodified[i].second, cpu[i].second) > 1e-5);
      CheckClose(cpu, RunWithWrite(model, true, kind, 2));
    }
  }
}

TEST_CASE("An initial condition written through the Python accessors is used on the GPU", "[CUDA][Driver]") {
  const auto unmodified = RunWithWrite(Model::SA, false, Write::NONE, 0);
  const auto cpu = RunWithWrite(Model::SA, false, Write::FIELD, 0);
  for (size_t i = 0; i < cpu.size(); ++i) CHECK(Difference(unmodified[i].second, cpu[i].second) > 1e-5);
  CheckClose(cpu, RunWithWrite(Model::SA, true, Write::FIELD, 0));
}

TEST_CASE("Reading through the Python accessors does not change a GPU run", "[CUDA][Driver]") {
  for (const auto model : {Model::SA, Model::SST}) {
    INFO("model " << static_cast<int>(model));
    auto solutions = [&](bool read) {
      CSingleRun run(Options(model, true, "INNER_ITER= 1\n"));
      for (int iter = 0; iter < 4; ++iter) {
        run.Iterate();
        if (read) ReadViews(run, true, "");
      }
      Snapshot s;
      s.emplace_back("flow Solution", Read(run.driver().Solution(FLOW_SOL)));
      s.emplace_back("turbulence Solution", Read(run.driver().Solution(TURB_SOL)));
      return s;
    };
    const auto plain = solutions(false);
    CheckSameBits(plain, solutions(false));
    CheckSameBits(plain, solutions(true));
  }
}

TEST_CASE("The time levels of the Python accessors and a GPU run", "[CUDA][Driver]") {
  const auto unmodified = RunUnsteady(false, TimeLevels::IGNORE);
  const auto cpu = RunUnsteady(false, TimeLevels::WRITE);
  for (size_t i = 0; i < cpu.size(); ++i) CHECK(Difference(unmodified[i].second, cpu[i].second) > 1e-5);
  CheckClose(cpu, RunUnsteady(true, TimeLevels::WRITE));

  const auto plain = RunUnsteady(true, TimeLevels::IGNORE);
  CheckClose(unmodified, plain);
  CheckSameBits(plain, RunUnsteady(true, TimeLevels::READ));
}

TEST_CASE("Custom outputs of the turbulence variables of a GPU run", "[CUDA][Driver]") {
  auto history = [](bool gpu) {
    CSingleRun run(Options(Model::SA, gpu, "INNER_ITER= 1\nCUSTOM_OUTPUTS= 'turb_outlet : AreaAvg{TURB[0]}[outlet]'\n"));
    std::vector<double> values;
    for (int iter = 0; iter < 3; ++iter) {
      run.Iterate();
      values.push_back(run.driver().GetOutputValue("turb_outlet"));
    }
    return values;
  };
  const auto cpu = history(false), gpu = history(true);
  for (size_t i = 0; i < cpu.size(); ++i) {
    INFO("iteration " << i + 1);
    CHECK(gpu[i] == Approx(cpu[i]).epsilon(kTol));
  }
}

TEST_CASE("Surface averages on an internal marker in a GPU run", "[CUDA][Driver]") {
  const std::vector<std::string> fields = {"SURFACE_STATIC_PRESSURE", "AVG_DENSITY", "SURFACE_MASSFLOW"};
  for (const auto model : {Model::EULER, Model::SA}) {
    auto history = [&](bool gpu) {
      CSingleRun run(Options(model, gpu, "INNER_ITER= 1\n"));
      std::vector<double> values;
      for (int iter = 0; iter < 3; ++iter) {
        run.Iterate();
        for (const auto& field : fields)
          values.push_back(run.driver().GetMarkerAnalyzeOutputValue(field, "internal"));
      }
      return values;
    };
    const auto cpu = history(false), gpu = history(true);
    for (size_t i = 0; i < cpu.size(); ++i) {
      INFO("model " << static_cast<int>(model) << ", iteration " << i / fields.size() + 1 << ", "
                    << fields[i % fields.size()]);
      CHECK(gpu[i] == Approx(cpu[i]).epsilon(kTol));
    }
  }
}

TEST_CASE("The turbulence limiter of a GPU run reaches the host", "[CUDA][Driver]") {
  for (const auto model : {Model::SA, Model::SST}) {
    INFO("model " << static_cast<int>(model));
    auto limiter = [&](bool gpu) {
      CSingleRun run(Options(model, gpu, "INNER_ITER= 1\n"));
      run.Iterate(3);
      auto* solver = run.driver().Solver(TURB_SOL);
      /*--- What the volume output does before it reads the host arrays. ---*/
      solver->SyncHostFlowState(run.driver().Config());
      const auto& lim = solver->GetNodes()->GetLimiter();
      Table t;
      t.cols = lim.cols();
      for (size_t i = 0; i < lim.rows(); ++i)
        for (size_t j = 0; j < lim.cols(); ++j) t.data.push_back(SU2_TYPE::GetValue(lim(i, j)));
      return t;
    };
    const auto cpu = limiter(false), gpu = limiter(true);
    CHECK(std::count(cpu.data.begin(), cpu.data.end(), 0.0) < static_cast<long>(cpu.data.size()));
    CHECK(std::count(gpu.data.begin(), gpu.data.end(), 0.0) < static_cast<long>(gpu.data.size()));
    CHECK(Difference(cpu, gpu) <= kTol);
  }
}

TEST_CASE("A second multigrid driver in the process", "[CUDA][Driver]") {
  const std::string multigrid =
      "INNER_ITER= 1\n"
      "MGLEVEL= 1\n"
      "MGCYCLE= V_CYCLE\n"
      "MG_PRE_SMOOTH= (1, 1)\n"
      "MG_POST_SMOOTH= (0, 0)\n"
      "MG_CORRECTION_SMOOTH= (1, 1)\n"
      "MG_MIN_MESHSIZE= 1\n";
  auto solution = [&](bool gpu, const MeshSize size) {
    CSingleRun run(Options(Model::EULER, gpu, multigrid), size);
    REQUIRE(run.driver().Config()->GetnMGLevels() == 1);
    run.Iterate(4);
    /*--- Only the tables of the geometry and of the linear solver are tested here, not the accessors. ---*/
    run.driver().Solver(FLOW_SOL)->SyncHostSolution();
    Snapshot s;
    s.emplace_back("flow Solution", Read(run.driver().Solution(FLOW_SOL)));
    return s;
  };
  const MeshSize first = {17, 13}, second = {21, 11};
  const auto cpuFirst = solution(false, first);
  const auto cpuSecond = solution(false, second);
  /*--- The geometry of one run often gets the address of that of the run before. ---*/
  for (int repeat = 0; repeat < 2; ++repeat) {
    CheckClose(cpuFirst, solution(true, first));
    CheckClose(cpuSecond, solution(true, second));
  }
}

#endif  // SU2_ENABLE_GEOMETRY_DEVICE
