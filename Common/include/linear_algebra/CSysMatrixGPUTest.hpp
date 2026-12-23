/*!
 * \file CSysMatrixGPUTest.hpp
 * \brief Test hook of the GPU ILU triangular solves: runs the sync-free solve and the level-scheduled solve on
 *        an arbitrary block pattern, see CSysMatrixGPU.cu.
 * \author P. Gomes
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

#include <cstdint>
#include <vector>

namespace SU2_GPU_TEST {

/*! \brief Block sparse pattern of the strictly lower (L) and strictly upper (U) parts, CSR over block rows.
 *         U must be the transpose pattern of L. */
struct IluPattern {
  std::vector<uint32_t> ptrL, colL, ptrU, colU;
};

struct IluTriSolveResult {
  std::vector<double> reference; /*!< \brief Output of the level-scheduled solve. */
  unsigned nLevels = 0;
  unsigned nChunks = 0;
  unsigned nRuns = 0;     /*!< \brief Sync-free runs done. */
  unsigned nMismatch = 0; /*!< \brief Runs whose output differs in any bit from the level-scheduled one. */
  double msLevels = 0;    /*!< \brief Time of one level-scheduled apply, only with timing. */
  double msSyncFree = 0;  /*!< \brief Time of one sync-free apply, idem. */
};

/*!
 * \brief Solves (L+I) y = rhs, then the backward pass of the ILU apply, as the ILU apply does (blocks of nVar*nVar
 *        values, valD holds the factor of each diagonal block), once level scheduled and \p reps times sync-free
 *        (in a replayed CUDA graph, the output is poisoned before every run).
 * \param[in] warps - number of persistent warps of the sync-free launch (0: fill the GPU).
 * \param[in] timing - also measure both solves (msLevels, msSyncFree).
 * \note Returns an empty result (nRuns == 0) if nVar > 5 or the device does not support the sync-free kernels.
 */
template <class T>
IluTriSolveResult RunIluTriSolve(unsigned nVar, unsigned long nRows, const IluPattern& pattern,
                                 const std::vector<T>& valL, const std::vector<T>& valU, const std::vector<T>& valD,
                                 const std::vector<T>& rhs, unsigned reps, unsigned warps,
                                 bool timing = false);

/*! \brief The ILU of nVar <= 5 uses the one-block-per-row kernels, the reference of the packed ones. Affects the
 *         factorizations and the solve graphs that are made while it is on. */
void SetIluLegacyKernels(bool on);

struct IluJacobiResult {
  std::vector<double> exact;  /*!< \brief Output of the exact (level-scheduled) solve. */
  std::vector<double> jacobi; /*!< \brief Output of the Jacobi-iterated solve (first run). */
  unsigned nLevels = 0;       /*!< \brief Levels of the lower pattern: the sweeps are exact from this count on. */
  unsigned nRuns = 0;         /*!< \brief Jacobi runs done. */
  unsigned nMismatch = 0;     /*!< \brief Runs whose output differs in any bit from the first run. */
};

/*!
 * \brief The same solve as RunIluTriSolve with \p sweeps Jacobi sweeps per direction (LINEAR_SOLVER_ILU_GPU_TRISOLVE=
 *        JACOBI), run \p reps times in a replayed CUDA graph (output and work vectors poisoned before every run), and
 *        once exactly for comparison.
 * \note Returns an empty result (nRuns == 0) if nVar > 5 or sweeps is 0.
 */
template <class T>
IluJacobiResult RunIluJacobi(unsigned nVar, unsigned long nRows, const IluPattern& pattern, const std::vector<T>& valL,
                             const std::vector<T>& valU, const std::vector<T>& valD, const std::vector<T>& rhs,
                             unsigned sweeps, unsigned reps);

}  // namespace SU2_GPU_TEST
