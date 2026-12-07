/*!
 * \file CMultiGridDeviceCheck.hpp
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

#pragma once

#include "../../../Common/include/code_config.hpp"

class CSolver;
class CGeometry;
class CConfig;

namespace mgcheck {

/*! \brief The transfer operators of CMultiGridIntegration that the check covers. */
enum class Op { RESIDUAL_TERM, RESTRICT, FORCING, PROLONG, SMOOTH, SETCORR };

#ifdef SU2_ENABLE_GEOMETRY_DEVICE

/*! \brief True if SU2_GPU_CHECK_MG is set (to 1: stop at the first difference, to 2: continue and report). Read once. */
bool Enabled();

/*!
 * \class Checker
 * \brief Debug check of the device transfer kernels (SU2_GPU_CHECK_MG): around each CPU transfer function of the
 *        multigrid cycle, Pre captures what the function overwrites and Post runs the device kernel on a device copy of
 *        the same inputs and compares it with the CPU result. The CPU result is the one that is used. Nothing is
 *        built or called if the variable is not set. Every thread of the parallel region calls Pre and Post (they
 *        contain barriers), only the master thread works.
 */
class Checker {
  bool active = false;
  CSolver *fine = nullptr, *coarse = nullptr;
  CGeometry *geoFine = nullptr, *geoCoarse = nullptr;
  CConfig* config = nullptr;
  unsigned short level = 0;

 public:
  /*! \param[in] isFlow - Whether the solver is the flow solver (the others are not checked). */
  Checker(bool isFlow, CSolver* solFine, CSolver* solCoarse, CGeometry* gFine, CGeometry* gCoarse, CConfig* cfg,
          unsigned short iMesh);
  void Pre(Op op);
  void Post(Op op, double param = 0.0, unsigned nSmooth = 0);
};

#else

inline bool Enabled() { return false; }

class Checker {
 public:
  Checker(bool, CSolver*, CSolver*, CGeometry*, CGeometry*, CConfig*, unsigned short) {}
  void Pre(Op) {}
  void Post(Op, double = 0.0, unsigned = 0) {}
};

#endif

}  // namespace mgcheck
