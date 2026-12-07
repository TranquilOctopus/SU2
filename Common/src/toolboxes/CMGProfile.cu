/*!
 * \file CMGProfile.cu
 * \brief Optional profile of the multigrid cycle (time per level and phase), for the GPU port. Off by default.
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

#include "../../include/toolboxes/CMGProfile.hpp"

#ifdef SU2_ENABLE_GEOMETRY_DEVICE

#include <cuda_runtime.h>
#include <nvtx3/nvToolsExt.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace mgprof {
namespace {

constexpr int MAX_LEVEL = 8;  /*!< Rows 0..MAX_LEVEL-1 are levels, the last one is "no level" (-1). */
constexpr int NUM_ROWS = MAX_LEVEL + 1;

const char* const NAMES[NUM_PHASES] = {"preproc",    "residual",  "bcs",        "preproc_F", "residual_F",
                                        "bcs_F",      "timestep",  "impl_prep",  "ls_upload", "ls_prec",
                                        "linsolve",   "update",    "postproc",   "sync",      "restrict",
                                        "forcing",    "prolong",   "smooth_cor", "setcorr",   "smooth_oth",
                                        "cycle_oth",  "outer"};

using Clock = std::chrono::steady_clock;
using Table = std::array<std::array<double, NUM_PHASES>, NUM_ROWS>;

struct Frame {
  int phase, row;
  Clock::time_point start;
  double childSeconds;
};

struct State {
  int flags = 0;
  int level = -1;
  bool forcing = false;
  int skip = 3;
  std::vector<Frame> stack;
  Table current{};                  /*!< Seconds of the running iteration. */
  Clock::time_point iterationStart;
  bool haveIteration = false;
  std::vector<Table> tables;        /*!< Finished iterations. */
  std::vector<double> iterationSeconds;
  bool registered = false;
};

State& S() {
  static State state;
  return state;
}

int Row(int level) { return (level < 0 || level >= MAX_LEVEL) ? MAX_LEVEL : level; }

void Report();

void FinishIteration(State& s) {
  if (!s.haveIteration) return;
  const double total = std::chrono::duration<double>(Clock::now() - s.iterationStart).count();
  s.tables.push_back(s.current);
  s.iterationSeconds.push_back(total);
  s.current = Table{};
}

void Report() {
  auto& s = S();
  if (s.flags == 0) return;
  FinishIteration(s);
  s.haveIteration = false;
  /*--- The last entry is the time after the last NewIteration to the exit of the program, it is not an iteration. ---*/
  if (!s.tables.empty()) {
    s.tables.pop_back();
    s.iterationSeconds.pop_back();
  }
  const int n = static_cast<int>(s.tables.size());
  const int first = std::min(s.skip, std::max(0, n - 1));
  if (n == 0) return;
  Table avg{};
  double wall = 0.0;
  for (int i = first; i < n; ++i) {
    for (int r = 0; r < NUM_ROWS; ++r)
      for (int p = 0; p < NUM_PHASES; ++p) avg[r][p] += s.tables[i][r][p];
    wall += s.iterationSeconds[i];
  }
  const double count = n - first;
  std::printf("MGPROF mode %d: %d iterations, the average is over iterations %d to %d (%d). ms per iteration, exclusive "
              "times%s\n",
              s.flags, n, first, n - 1, static_cast<int>(count),
              (s.flags & 1) ? ", device synchronized at scope boundaries" : " (timers off)");
  if (s.flags & 1) {
    /*--- Only the rows that were used. ---*/
    bool used[NUM_ROWS] = {};
    for (int r = 0; r < NUM_ROWS; ++r)
      for (int p = 0; p < NUM_PHASES; ++p) used[r] = used[r] || (avg[r][p] != 0.0);
    std::printf("MGPROF phase      ");
    for (int r = 0; r < NUM_ROWS; ++r) {
      if (!used[r]) continue;
      if (r == MAX_LEVEL) std::printf(" %9s", "nolevel");
      else std::printf(" %9s", ("L" + std::to_string(r)).c_str());
    }
    std::printf(" %9s\n", "sum");
    double grand = 0.0;
    for (int p = 0; p < NUM_PHASES; ++p) {
      double sum = 0.0;
      for (int r = 0; r < NUM_ROWS; ++r) sum += avg[r][p];
      if (sum == 0.0) continue;
      std::printf("MGPROF %-11s", NAMES[p]);
      for (int r = 0; r < NUM_ROWS; ++r)
        if (used[r]) std::printf(" %9.3f", 1e3 * avg[r][p] / count);
      std::printf(" %9.3f\n", 1e3 * sum / count);
      grand += sum;
    }
    std::printf("MGPROF %-11s", "sum");
    for (int r = 0; r < NUM_ROWS; ++r) {
      if (!used[r]) continue;
      double sum = 0.0;
      for (int p = 0; p < NUM_PHASES; ++p) sum += avg[r][p];
      std::printf(" %9.3f", 1e3 * sum / count);
    }
    std::printf(" %9.3f\n", 1e3 * grand / count);
    std::printf("MGPROF iteration wall %.3f ms, in scopes %.3f ms, not in a scope %.3f ms\n", 1e3 * wall / count,
                1e3 * grand / count, 1e3 * (wall - grand) / count);
  }
  std::fflush(stdout);
}

}  // namespace

int ReadFlags() {
  auto& s = S();
  const char* e = std::getenv("SU2_GPU_MG_PROF");
  s.flags = (e != nullptr) ? std::atoi(e) : 0;
  const char* k = std::getenv("SU2_GPU_MG_PROF_SKIP");
  if (k != nullptr) s.skip = std::atoi(k);
  if (s.flags != 0 && !s.registered) {
    s.registered = true;
    std::atexit(Report);
  }
  return s.flags;
}

void SetLevelValue(int level) { S().level = level; }
int LevelValue() { return S().level; }
void SetForcingContext(bool on) { S().forcing = on; }

void BeginScope(int phase, int level) {
  auto& s = S();
  if (level == -2) level = s.level;
  if (s.forcing && (phase == PREPROC || phase == RESIDUAL || phase == BCS)) phase += (PREPROC_F - PREPROC);
  if (s.flags & 2) {
    const std::string name = "L" + std::to_string(level) + " " + NAMES[phase];
    nvtxRangePushA(name.c_str());
  }
  if (s.flags & 1) {
    cudaDeviceSynchronize();
    s.stack.push_back({phase, Row(level), Clock::now(), 0.0});
  }
}

void EndScope() {
  auto& s = S();
  if (s.flags & 1) {
    cudaDeviceSynchronize();
    if (!s.stack.empty()) {
      const auto frame = s.stack.back();
      s.stack.pop_back();
      const double elapsed = std::chrono::duration<double>(Clock::now() - frame.start).count();
      s.current[frame.row][frame.phase] += elapsed - frame.childSeconds;
      if (!s.stack.empty()) s.stack.back().childSeconds += elapsed;
    }
  }
  if (s.flags & 2) nvtxRangePop();
}

void NewIteration() {
  auto& s = S();
  if (s.flags & 2) {
    nvtxMarkA("MG iteration");
  }
  if (s.flags & 1) {
    FinishIteration(s);
    s.iterationStart = Clock::now();
    s.haveIteration = true;
  }
}

}  // namespace mgprof

#endif  // SU2_ENABLE_GEOMETRY_DEVICE
