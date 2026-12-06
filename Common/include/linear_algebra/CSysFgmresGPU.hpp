/*!
 * \file CSysFgmresGPU.hpp
 * \brief Device side control of FGMRES: the dense work of an iteration (Hessenberg column, Givens rotations, residual
 *        estimate, back substitution) in double on the GPU, so that the host does not round trip every iteration.
 * \author A. Raj, D. Di giusto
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

#include "CSysVector.hpp"

#ifdef SU2_ENABLE_CUDA_KERNELS

#include <cstddef>
#include <vector>

/*!
 * \brief Device buffers, events and graphs of the device FGMRES control of one solver (defined in CSysVectorGPU.cu).
 */
struct FgmresGPUState;

/*!
 * \brief Device side control of FGMRES (double only, one rank, one thread, at most FUSED_MAX_VECTORS basis vectors).
 *
 * The iteration of CSysSolve::FGMRES_LinSolver is the same sequence of operations as on the host (every number is
 * bit for bit the host's, see FgmresControlKernels in CSysVectorGPU.cu), but only the vector kernels need the host to
 * launch them: the dot products stay on the device, the weights of the updates are read by the kernels from device
 * memory, the norm, its test, the scale, the Hessenberg column, the Givens rotations and the residual estimate are
 * computed by a one thread kernel. The host only reads, per iteration, the residual estimate and a flag, to decide
 * whether to continue (the convergence test is unchanged and done on the host with the same values).
 */
namespace FgmresGPU {

/*! \brief What the host reads back of one iteration. */
struct Status {
  double beta; /*!< \brief Residual estimate |g[i+1]| (the host's beta). */
  bool ok;     /*!< \brief False if the norm of the orthogonalized vector was 0 or NaN (the host's orthog_ok). */
};

/*! \brief Whether the device control is switched on (SU2_GPU_FGMRES_DEVICE=0 selects the host control). */
bool Enabled();
void SetEnabled(bool on);

/*!
 * \brief Whether the next iteration is launched before the result of the current one is known
 *        (SU2_GPU_FGMRES_SPECULATE): 0 never, 1 unless the residual is expected to be close to the tolerance (default),
 *        2 always (the iteration launched ahead of a converging solve is discarded, used by the tests).
 */
int Speculate();
void SetSpeculate(int mode);

/*! \brief The state of the solver identified by key (created at the first call). */
FgmresGPUState& GetState(const void* key);

/*! \brief Starts a solve: g = (beta, 0, ...). Asynchronous. */
void Begin(FgmresGPUState& s, double beta);

/*!
 * \brief Enqueues the orthogonalization and the control of iteration i for the vector w[i+1] = A w[i] (or A Z[i]),
 *        without any synchronization: the dot products against w[0..i], the update, the second orthogonalization
 *        (i >= 5), the norm, the Hessenberg column, the Givens rotations, the scale w[i+1] /= norm. Done as a graph
 *        per i (captured at first use, again if the vectors change) launched into the default stream.
 */
void Iteration(FgmresGPUState& s, size_t i, std::vector<CSysVector<double>>& w);

/*! \brief Waits for iteration i and returns its status. */
Status Wait(FgmresGPUState& s, size_t i);

/*!
 * \brief Solves the reduced system for the first n columns and adds the update to x: x += sum y[k] basis[k], on the
 *        device, asynchronous.
 */
void Finish(FgmresGPUState& s, size_t n, const std::vector<CSysVector<double>>& basis, CSysVector<double>& x);

/*! \brief Statistics (printed at exit if SU2_GPU_FGMRES_STATS=1): launches of iterations that were speculative and
 *         of those that were discarded (the solve converged before them). */
void NoteSolveEnd(size_t speculativeLaunches, size_t discarded);

/*! \brief Entry points of the unit test: the control arithmetic alone, on given inputs. */
namespace Testing {

struct ControlResult {
  double column[66]; /*!< \brief H(0:i+2, i) after the rotations. */
  double g[66];      /*!< \brief g(0:i+2) after the rotation of iteration i. */
  double sn, cs, norm, beta;
  bool ok, scale;
};

/*! \brief Runs the control kernel of iteration i on the dot products h (and dh, i >= 5) and the squared norm norm2. */
void RunControl(FgmresGPUState& s, size_t i, const double* h, const double* dh, double norm2, ControlResult& out);

/*! \brief Back substitution of the first n columns on the device, y = H \ g, after iterations 0..n-1. */
void RunSolve(FgmresGPUState& s, size_t n, double* y);

}  // namespace Testing

}  // namespace FgmresGPU

#endif  // SU2_ENABLE_CUDA_KERNELS
