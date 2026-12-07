/*!
 * \file CMGProfile.hpp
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

#pragma once

#include "../code_config.hpp"
#include "../parallelization/omp_structure.hpp"

/*!
 * \namespace mgprof
 * \brief SU2_GPU_MG_PROF is a bit mask, unset or 0 switches everything off (one load of a static integer per scope):
 *        1 = wall-clock timers per (level, phase) with a device synchronization at the start and end of every scope,
 *            a table of the average per iteration is printed at exit;
 *        2 = NVTX ranges "L<level> <phase>" for Nsight Systems, without synchronizations.
 *        SU2_GPU_MG_PROF_SKIP (default 3) is the number of leading iterations left out of the average.
 *        Times are exclusive: the time of a scope without the scopes nested in it. Only the master thread counts.
 *        Builds without the device (AD builds) get empty functions.
 */
namespace mgprof {

/*! \brief Phases of the multigrid cycle. The three *_F variants are the same work done to evaluate the forcing term. */
enum Phase : int {
  PREPROC = 0,  /*!< Preprocessing of the solver (primitives, gradients, limiters, BC exchange). */
  RESIDUAL,     /*!< Convective, viscous and source residual. */
  BCS,          /*!< Boundary conditions of the Space_Integration. */
  PREPROC_F,    /*!< The same, to evaluate the forcing term. */
  RESIDUAL_F,
  BCS_F,
  TIMESTEP,     /*!< Set_OldSolution, time step. */
  IMPL_PREP,    /*!< Implicit system set-up (Vol/dt, right hand side). */
  LS_UPLOAD,    /*!< Linear solver: matrix and vectors to the device, building the matrix-vector product. */
  LS_PREC,      /*!< Linear solver: building the preconditioner. */
  LINSOLVE,     /*!< Linear solver: the Krylov iterations (and the host-side rest of the solve). */
  UPDATE,       /*!< Solution update after the solve (and the explicit update). */
  POSTPROC,     /*!< Postprocessing of the solver. */
  SYNC,         /*!< Host-device synchronization of the fine grid for the transfer operators. */
  T_RESTRICT,   /*!< Restriction of the solution (SetRestricted_Solution). */
  T_FORCING,    /*!< Forcing term and residual term (SetForcing_Term, SetResidual_Term). */
  T_PROLONG,    /*!< Prolongation of the correction (GetProlongated_Correction). */
  T_SMOOTH,     /*!< Smoothing of the correction. */
  T_SETCORR,    /*!< Adding the correction to the solution (SetProlongated_Correction). */
  SM_OTHER,     /*!< Rest of the pre- and post-smoothing (residual norms, exit tests). */
  CYCLE,        /*!< Rest of MultiGrid_Cycle. */
  OUTER,        /*!< Parts of MultiGrid_Iteration outside the cycle (CFL, forces, final preprocessing). */
  NUM_PHASES
};

#ifdef SU2_ENABLE_GEOMETRY_DEVICE

/*! \brief Defined in CMGProfile.cu. */
int ReadFlags();
void BeginScope(int phase, int level);
void EndScope();
void NewIteration();
void SetLevelValue(int level);
int LevelValue();
void SetForcingContext(bool on);

/*! \brief The bit mask of SU2_GPU_MG_PROF, read once. */
inline int Flags() {
  static const int flags = ReadFlags();
  return flags;
}

/*! \brief Whether this thread records: the master thread of a run with the profile on. */
inline bool Recording() { return Flags() != 0 && omp_get_thread_num() == 0; }

/*! \brief Level the scopes without an explicit level are charged to (-1 outside of the multigrid cycle). */
class LevelGuard {
  int previous = -1;
  bool active = false;

 public:
  explicit LevelGuard(int level) {
    if (!Recording()) return;
    active = true;
    previous = LevelValue();
    SetLevelValue(level);
  }
  ~LevelGuard() {
    if (active) SetLevelValue(previous);
  }
  LevelGuard(const LevelGuard&) = delete;
  LevelGuard& operator=(const LevelGuard&) = delete;
};

/*! \brief While alive, PREPROC, RESIDUAL and BCS scopes count as their *_F variants. */
class ForcingGuard {
  bool active = false;

 public:
  ForcingGuard() {
    if (!Recording()) return;
    active = true;
    SetForcingContext(true);
  }
  ~ForcingGuard() {
    if (active) SetForcingContext(false);
  }
  ForcingGuard(const ForcingGuard&) = delete;
  ForcingGuard& operator=(const ForcingGuard&) = delete;
};

/*! \brief Times the code between construction and destruction (or End) as phase, at level (-2: the current level). */
class Scope {
  bool open = false;

 public:
  explicit Scope(Phase phase, int level = -2) {
    if (!Recording()) return;
    open = true;
    BeginScope(phase, level);
  }
  void End() {
    if (open) EndScope();
    open = false;
  }
  ~Scope() { End(); }
  Scope(const Scope&) = delete;
  Scope& operator=(const Scope&) = delete;
};

/*! \brief Start of an iteration of the flow multigrid. */
inline void Iteration() {
  if (Recording()) NewIteration();
}

#else

struct LevelGuard {
  explicit LevelGuard(int) {}
};
struct ForcingGuard {};
struct Scope {
  explicit Scope(Phase, int = -2) {}
  void End() {}
};
inline void Iteration() {}

#endif

}  // namespace mgprof
