/*!
 * \file CStartupProfile.hpp
 * \brief Optional wall-clock profile of the start-up of the GPU path (before and during the first iteration).
 * \note  Switched on with the environment variable SU2_GPU_STARTUP_PROF (any value). When it is not set, every
 *        function here is one load of a static flag and a branch. The profile only reads clocks, it never
 *        changes what is computed. Output goes to the master rank:
 *        - Mark("label") prints the time since the first mark, the time since the previous mark and the CUDA
 *          allocation and transfer calls made in between (count, ms, MB),
 *        - Region r("label") prints its own duration when it goes out of scope.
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

#pragma once

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <iostream>

namespace StartupProfile {

enum Category { MALLOC, MALLOC_HOST, HOST_REGISTER, MEMCPY, FREE, HOST_VECTOR, N_CATEGORY };

struct State {
  using Clock = std::chrono::steady_clock;
  bool on = std::getenv("SU2_GPU_STARTUP_PROF") != nullptr;
  Clock::time_point first = Clock::now(), last = first;
  double ms[N_CATEGORY] = {}, msMark[N_CATEGORY] = {};
  unsigned long n[N_CATEGORY] = {}, nMark[N_CATEGORY] = {};
  double mb[N_CATEGORY] = {}, mbMark[N_CATEGORY] = {};
};

inline State& GetState() {
  static State state;
  return state;
}

inline bool Enabled() { return GetState().on; }

/*! \brief Rank 0, as far as the launcher environment says (no MPI call, so this header has no dependencies). */
inline bool IsMasterRank() {
  static const bool master = [] {
    for (const char* name : {"OMPI_COMM_WORLD_RANK", "PMI_RANK", "PMIX_RANK", "SLURM_PROCID", "MV2_COMM_WORLD_RANK"}) {
      const char* val = std::getenv(name);
      if (val != nullptr && *val != 0) return std::atoi(val) == 0;
    }
    return true;
  }();
  return master;
}

inline double Seconds(State::Clock::time_point a, State::Clock::time_point b) {
  return std::chrono::duration<double>(b - a).count();
}

/*! \brief Times one CUDA call of a category (host wall clock of the call, which is what the caller waits for). */
class Call {
 public:
  Call(Category cat, size_t bytes) : cat_(cat), bytes_(bytes), on_(Enabled()) {
    if (on_) t0_ = State::Clock::now();
  }
  ~Call() {
    if (!on_) return;
    auto& s = GetState();
    s.ms[cat_] += 1e3 * Seconds(t0_, State::Clock::now());
    s.n[cat_] += 1;
    s.mb[cat_] += static_cast<double>(bytes_) / 1048576.0;
  }
  Call(const Call&) = delete;
  Call& operator=(const Call&) = delete;

 private:
  Category cat_;
  size_t bytes_;
  bool on_;
  State::Clock::time_point t0_;
};

/*! \brief Prints the time since the first mark and since the previous one, and the calls made in between. */
inline void Mark(const char* label) {
  auto& s = GetState();
  if (!s.on) return;
  const auto now = State::Clock::now();
  if (IsMasterRank()) {
    static const char* const names[N_CATEGORY] = {"cudaMalloc", "cudaMallocHost", "hostRegister", "memcpy", "cudaFree", "hostVector"};
    std::printf("STARTUP_PROF t=%8.3f s  dt=%8.1f ms  %s", Seconds(s.first, now), 1e3 * Seconds(s.last, now), label);
    for (int c = 0; c < N_CATEGORY; ++c) {
      const auto dn = s.n[c] - s.nMark[c];
      if (dn == 0) continue;
      std::printf("  [%s n=%lu %.1f ms %.1f MB]", names[c], dn, s.ms[c] - s.msMark[c], s.mb[c] - s.mbMark[c]);
    }
    std::printf("\n");
    std::fflush(stdout);
  }
  for (int c = 0; c < N_CATEGORY; ++c) {
    s.msMark[c] = s.ms[c];
    s.nMark[c] = s.n[c];
    s.mbMark[c] = s.mb[c];
  }
  s.last = now;
}

/*! \brief Prints its own duration when it ends, the marks are not touched. */
class Region {
 public:
  explicit Region(const char* label) : label_(label), on_(Enabled()) {
    if (on_) t0_ = State::Clock::now();
  }
  ~Region() {
    if (!on_) return;
    const auto now = State::Clock::now();
    if (IsMasterRank()) {
      std::printf("STARTUP_PROF t=%8.3f s  region %8.1f ms  %s\n", Seconds(GetState().first, now),
                  1e3 * Seconds(t0_, now), label_);
      std::fflush(stdout);
    }
  }
  Region(const Region&) = delete;
  Region& operator=(const Region&) = delete;

 private:
  const char* label_;
  bool on_;
  State::Clock::time_point t0_;
};

}  // namespace StartupProfile
