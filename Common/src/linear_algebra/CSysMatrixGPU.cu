/*!
 * \file CSysMatrixGPU.cu
 * \brief Implementations of Kernels and Functions for Matrix Operations on the GPU
 * \author A. Raj, Jesse Li, P. Gomes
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

/*--- Must come first, see the file for why. ---*/
#include "../../include/basic_types/codi_host_only.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <type_traits>
#include <vector>

#include "../../include/linear_algebra/CMatrixInverse.hpp"
#include "../../include/linear_algebra/CSysMatrix.inl"
#include "../../include/linear_algebra/CSysMatrixGPUTest.hpp"
#include "../../include/linear_algebra/GPUComms.cuh"

namespace {

/*!
 * \brief Apply the Jacobi preconditioner: prod = invM * vec (block-diagonal). Points are batched
 *        into blocks of ~128 threads (see ComputeJacobiPreconditionerGPU), threadIdx.x mapping
 *        to (point-within-block, output variable) via divmod by nVar - the same layout as
 *        BlockLDU_SpMV_kernel. Occupancy was already fine here (one thread per point, full
 *        warps), but consecutive threads used to land nVar^2 elements apart in invM (one point's
 *        whole dense block per thread); with this mapping they land nVar elements apart instead,
 *        a real (if partial, since it is still not stride-1) coalescing win that needs no shared
 *        memory or synchronization, unlike a fully-coalesced one-thread-per-block-entry version
 *        would.
 */
template <class ScalarType>
__global__ void ApplyJacobiPreconditionerKernel(const ScalarType* __restrict__ invM,
                                                const ScalarType* __restrict__ vec, ScalarType* __restrict__ prod,
                                                unsigned long nPointDomain, unsigned long nVar) {
  const unsigned long rowsPerBlock = blockDim.x / nVar;
  const unsigned long iVar = threadIdx.x % nVar;
  const unsigned long iPoint = static_cast<unsigned long>(blockIdx.x) * rowsPerBlock + threadIdx.x / nVar;
  if (iPoint >= nPointDomain) return;

  const auto* block = &invM[iPoint * nVar * nVar + iVar * nVar];
  const auto* rhs = &vec[iPoint * nVar];

  auto sum = ScalarType(0);
  for (unsigned long jVar = 0; jVar < nVar; ++jVar) sum += block[jVar] * rhs[jVar];
  prod[iPoint * nVar + iVar] = sum;
}

/*--- ILU. The factorization is scheduled by coloring: colors are true independent sets of the
 * ILU dependency graph (no two same-colored rows depend on each other in either direction), so a
 * color's rows can be processed with zero races in one kernel launch, but since a color is wider
 * and less ordered than a level, one pass over all colors is only an approximation, not an exact
 * result — several sweeps (repeated passes) are needed to converge. The triangular solves are
 * scheduled by level instead: a level's rows only depend on earlier levels (already finalized),
 * so one pass over the levels, in order, is exact — no sweeping needed there. Both the color and
 * level rows are scattered through the matrix, hence the indirection through their tables.
 * Throughout, one CUDA block works on one row. ---*/

/*!
 * \brief The pointers of an LDU-partitioned matrix, all in device memory. This mirrors the
 *        private CSysMatrix::LDU, which the kernels cannot name.
 */
template <class ScalarType>
struct DeviceLDU {
  ScalarType* d;
  ScalarType* l;
  ScalarType* u;
  const su2uint* row_ptr_l;
  const su2uint* col_ind_l;
  const su2uint* row_ptr_u;
  const su2uint* col_ind_u;
};

/*!
 * \brief Where the values of the factors of a reordered ILU come from (LINEAR_SOLVER_ILU_GPU_ORDER= RCM, see
 *        CSysMatrix::ilu_rcm). map_l[k] and map_u[k] hold the position in the L and U of the matrix of the value of
 *        entry k of the factors (position << 1, with bit 0 set for U), kNoSource if the matrix has no such entry; the
 *        diagonal of row i comes from row perm[i]. Unused (null) with the natural order.
 */
struct IluPermMaps {
  const su2uint* map_l = nullptr;
  const su2uint* map_u = nullptr;
  const su2uint* perm = nullptr;
};
constexpr su2uint kNoSource = ~su2uint(0);

/*!
 * \brief Start of block (i,j), or nullptr if it is not a nonzero of the pattern.
 */
template <class ScalarType>
__device__ FORCEINLINE ScalarType* GetBlockILU(const DeviceLDU<ScalarType>& M, unsigned long nVar,
                                               unsigned long block_i, unsigned long block_j) {
  const auto blockSize = nVar * nVar;
  if (block_i == block_j) return M.d + block_i * blockSize;

  const bool lower = block_j < block_i;
  const auto* row_ptr = lower ? M.row_ptr_l : M.row_ptr_u;
  const auto* col_ind = lower ? M.col_ind_l : M.col_ind_u;
  auto* vals = lower ? M.l : M.u;

  for (auto k = row_ptr[block_i]; k < row_ptr[block_i + 1]; ++k) {
    if (col_ind[k] == block_j) return vals + k * blockSize;
  }
  return nullptr;
}

/*!
 * \brief Parallel Gauss-Jordan matrix inversion, shared by InvertDiagonalBlocksKernel and
 *        IluFactorColorKernel's diagonal-inversion step below - both already have nVar*nVar
 *        threads and two blockSize-sized shared buffers on hand at the point they need a diagonal
 *        block inverted. SU2_LinAlg::MatrixInverse would have to run on a single thread.
 * \param i,j Row/column of the block entry this thread owns, in 0..nVar-1 (i.e. threadIdx.x's
 *            divmod by nVar, same mapping the caller already uses for everything else).
 * \param A Destroyed. \param Inv Must be pre-loaded with the identity, must not alias \p A;
 *          holds the inverse on return.
 * \note __syncthreads() (not __syncwarp()) is used so this stays correct even when nVar*nVar
 *       exceeds one warp (nVar > ~5), at the cost of a full block-wide barrier even for the
 *       common case where the whole block already fits in one warp. Every thread of the block
 *       must call this (no divergent early return before it), since every __syncthreads() here
 *       is a whole-block barrier.
 */
template <class ScalarType>
__device__ FORCEINLINE void ParallelMatrixInverse(unsigned long nVar, unsigned long i, unsigned long j,
                                                   ScalarType* __restrict__ A, ScalarType* __restrict__ Inv) {
  for (auto k = 0ul; k < nVar; ++k) {
    /*--- Regularize the pivot (shared with the host path, same clamp value). ---*/
    if (i == k && j == k) SU2_LinAlg::RegularizePivot(A[k * nVar + k]);
    __syncthreads();

    /*--- Normalize the pivot row. ---*/
    const ScalarType pivot = A[k * nVar + k];
    if (i == k) {
      A[i * nVar + j] /= pivot;
      Inv[i * nVar + j] /= pivot;
    }
    __syncthreads();

    /*--- Eliminate column k from every other row; A(k,*) and Inv(k,*) are already finalized for
     * this step (previous barrier), and each thread only ever writes its own (i,j), so this
     * needs no further synchronization until the next pivot's regularization reads A(k+1,k+1). ---*/
    if (i != k) {
      const ScalarType factor = A[i * nVar + k];
      A[i * nVar + j] -= factor * A[k * nVar + j];
      Inv[i * nVar + j] -= factor * Inv[k * nVar + j];
    }
    __syncthreads();
  }
}

/*!
 * \brief Invert the diagonal blocks of the matrix, device version of InverseDiagonalBlock, via
 *        ParallelMatrixInverse (see its comment for why this beats a single serial thread).
 * \note Grid: one block per row, blockDim.x == nVar*nVar. Dynamic shared memory: 2*nVar*nVar
 *       scalars (the working copy of the block, and the inverse being accumulated in place of
 *       the old identity-then-eliminate scheme).
 */
template <class ScalarType>
__global__ void InvertDiagonalBlocksKernel(unsigned long nRows, unsigned long nVar,
                                           const ScalarType* __restrict__ mat_d, ScalarType* __restrict__ invM) {
  const unsigned long iRow = blockIdx.x;
  if (iRow >= nRows) return;

  const auto blockSize = nVar * nVar;
  const unsigned long tid = threadIdx.x;
  const unsigned long i = tid / nVar;
  const unsigned long j = tid % nVar;

  /*--- The inversion destroys its input, so it cannot work on the matrix itself. ---*/
  extern __shared__ __align__(sizeof(double)) char smem[];
  auto* A = reinterpret_cast<ScalarType*>(smem);
  auto* Inv = A + blockSize;

  A[tid] = mat_d[iRow * blockSize + tid];
  Inv[tid] = ScalarType(i == j);
  __syncthreads();

  ParallelMatrixInverse(nVar, i, j, A, Inv);

  invM[iRow * blockSize + tid] = Inv[tid];
}

/*!
 * \brief Quantize the diagonal blocks straight from the device diagonal (gpu.d), device
 *        counterpart of CSysMatrix::QuantizeBlock (CSysMatrix.cpp). Calls the exact same
 *        EncodeQuantRow encoding function. One thread per (point, row) - each block-row's
 *        scale and quantization are independent of every other row.
 */
template <class ScalarType>
__global__ void QuantizeDiagonalBlocksKernel(unsigned long nRows, unsigned long nVar,
                                             const ScalarType* __restrict__ mat_d, uint8_t* __restrict__ q_scale_d,
                                             int8_t* __restrict__ q_blocks_d) {
  const unsigned long rowsPerBlock = blockDim.x / nVar;
  const unsigned long iVar = threadIdx.x % nVar;
  const unsigned long iPoint = static_cast<unsigned long>(blockIdx.x) * rowsPerBlock + threadIdx.x / nVar;
  if (iPoint >= nRows) return;

  const auto* blk = mat_d + iPoint * nVar * nVar;
  EncodeQuantRow([&](unsigned long r, unsigned long c) { return blk[r * nVar + c]; }, q_scale_d[iPoint * nVar + iVar],
                q_blocks_d + iPoint * nVar * nVar + iVar * nVar, nVar, iVar);
}

/*!
 * \brief Factorize the rows of one color, one sweep of an iterative (colored Gauss-Seidel)
 *        ILU factorization: same order/pattern as the exact level-scheduled algorithm (this
 *        does not change L/U membership, so it converges to the exact same fixed point), but
 *        colors are true independent sets (zero dependency between same-colored rows in either
 *        direction), so a color can be processed with zero races in far fewer, wider launches
 *        than the number of levels — at the cost of needing several sweeps (repeated passes
 *        over all colors) instead of one exact pass, because for a fixed order the level count
 *        is already the minimum number of race-free single-pass groups (Mirsky's theorem).
 * \note Every visit of a row (there is one per sweep) resets it from the original matrix first
 *       (folding in the device version of the InitIluRow helper of BuildILUPreconditioner),
 *       because the elimination below is a re-evaluation of the row's defining equation using
 *       the current (possibly stale) values of other rows, not an incremental accumulation.
 *       Grid: one block per row of the color, blockDim.x == nVar*nVar (one thread per block
 *       entry, so that the small matrix products are one dot product per thread). Dynamic
 *       shared memory: 2*nVar*nVar scalars.
 */
template <class ScalarType, bool PERM = false>
__global__ void IluFactorColorKernel(const su2uint* __restrict__ color_idx, unsigned long color_begin,
                                     unsigned long color_size, unsigned long nRows, unsigned long nVar,
                                     DeviceLDU<ScalarType> A, DeviceLDU<ScalarType> M, IluPermMaps P = IluPermMaps()) {
  if (blockIdx.x >= color_size) return;

  const unsigned long iRow = color_idx[color_begin + blockIdx.x];
  const auto blockSize = nVar * nVar;
  const unsigned long tid = threadIdx.x;
  const auto iVar = tid / nVar, jVar = tid % nVar;

  extern __shared__ __align__(sizeof(double)) char smem[];
  auto* Lij = reinterpret_cast<ScalarType*>(smem);
  auto* work = Lij + blockSize;

  /*--- Reset this row to the raw matrix entries (device version of InitIluRow, but for one
   * row instead of the whole matrix, since here it runs once per row per sweep). ---*/
  if constexpr (PERM) {
    M.d[iRow * blockSize + tid] = A.d[static_cast<unsigned long>(P.perm[iRow]) * blockSize + tid];
    auto scatterMapped = [&](const su2uint* m_row_ptr, const su2uint* map, ScalarType* m_vals) {
      for (auto k = m_row_ptr[iRow]; k < m_row_ptr[iRow + 1]; ++k) {
        const auto code = map[k];
        m_vals[k * blockSize + tid] =
            code == kNoSource ? ScalarType(0)
                              : ((code & 1u) ? A.u : A.l)[static_cast<unsigned long>(code >> 1) * blockSize + tid];
      }
    };
    scatterMapped(M.row_ptr_l, P.map_l, M.l);
    scatterMapped(M.row_ptr_u, P.map_u, M.u);
  } else {
    M.d[iRow * blockSize + tid] = A.d[iRow * blockSize + tid];
    auto scatter = [&](const su2uint* a_row_ptr, const su2uint* a_col_ind, const ScalarType* a_vals,
                       const su2uint* m_row_ptr, const su2uint* m_col_ind, ScalarType* m_vals) {
      auto ka = a_row_ptr[iRow];
      const auto ka_end = a_row_ptr[iRow + 1];
      for (auto k = m_row_ptr[iRow]; k < m_row_ptr[iRow + 1]; ++k) {
        const auto jPoint = m_col_ind[k];
        while (ka < ka_end && a_col_ind[ka] < jPoint) ++ka;
        if (ka < ka_end && a_col_ind[ka] == jPoint) {
          m_vals[k * blockSize + tid] = a_vals[ka * blockSize + tid];
        } else {
          m_vals[k * blockSize + tid] = ScalarType(0);
        }
      }
    };
    scatter(A.row_ptr_l, A.col_ind_l, A.l, M.row_ptr_l, M.col_ind_l, M.l);
    scatter(A.row_ptr_u, A.col_ind_u, A.u, M.row_ptr_u, M.col_ind_u, M.u);
  }
  __syncthreads();

  /*--- For this row (unknown), loop over its lower diagonal entries. ---*/
  for (auto kl = M.row_ptr_l[iRow]; kl < M.row_ptr_l[iRow + 1]; ++kl) {
    /*--- All threads must be done with the previous entry: Lij is about to be overwritten,
     * and the blocks of this row updated below are read here across threads. ---*/
    __syncthreads();

    /*--- jPoint is the column index (jPoint < iRow). ---*/
    const unsigned long jPoint = M.col_ind_l[kl];

    /*--- Multiply the block by the inverse of the corresponding diagonal block. ---*/
    auto* Block_ij = M.l + kl * blockSize;
    const auto* invUjj = M.d + jPoint * blockSize;

    ScalarType sum = 0;
    for (auto k = 0ul; k < nVar; ++k) sum += Block_ij[iVar * nVar + k] * invUjj[k * nVar + jVar];
    Lij[tid] = sum;
    __syncthreads();

    /*--- Lij holds Aij*inv(Ujj). Jump to the upper part of the jPoint row. ---*/
    for (auto ku = M.row_ptr_u[jPoint]; ku < M.row_ptr_u[jPoint + 1]; ++ku) {
      /*--- Get the column index (kPoint > jPoint), halo columns are not factorized. ---*/
      const unsigned long kPoint = M.col_ind_u[ku];
      if (kPoint >= nRows) break;

      /*--- If Aik exists, update it: Aik -= Lij * Ujk ---*/
      auto* Block_ik = GetBlockILU(M, nVar, iRow, kPoint);
      if (Block_ik == nullptr) continue;

      /*--- Block_ik cannot alias Block_ij because kPoint > jPoint. ---*/
      const auto* Ujk = M.u + ku * blockSize;
      ScalarType prod = 0;
      for (auto k = 0ul; k < nVar; ++k) prod += Lij[iVar * nVar + k] * Ujk[k * nVar + jVar];
      Block_ik[tid] -= prod;
    }

    /*--- Store Lij in the lower triangular part, each thread only writes its own entry. ---*/
    Block_ij[tid] = Lij[tid];
  }

  /*--- Invert the diagonal entry, Uii, for the rows that depend on it. The loop above may have
   * updated it (when kPoint == iRow), so the whole block has to be done first. Lij is free again
   * here (its last use, storing it into Block_ij, is done) - reuse it as the identity/inverse
   * buffer ParallelMatrixInverse needs, instead of a separate shared allocation. ---*/
  __syncthreads();
  work[tid] = M.d[iRow * blockSize + tid];
  Lij[tid] = ScalarType(iVar == jVar);
  __syncthreads();

  ParallelMatrixInverse(nVar, iVar, jVar, work, Lij);

  M.d[iRow * blockSize + tid] = Lij[tid];
}

/*!
 * \brief Compute blk[iVar,jVar].x[col,jVar] and sum over neighbor rows on device
 * \note used for L.x* and U.x* in ILU and LU-SGS preconditioners
 */
template <class ScalarType>
__device__ FORCEINLINE ScalarType DeviceSparseBlockMatVec(unsigned long iRow, unsigned long iVar, unsigned long jVar, unsigned long nVar,
                                                          const su2uint* __restrict__ row_ptr, const su2uint* __restrict__ col_ind,
                                                          const ScalarType* __restrict__ blk, const ScalarType* __restrict__ x,
                                                          unsigned long nRows= ~0ul) {

  const auto blockSize = nVar * nVar;
  // compute blk[iVar,jVar].x[col,jVar] and sum over row
  ScalarType acc = 0;
  for (auto k = row_ptr[iRow]; k < row_ptr[iRow + 1]; ++k) {
    const unsigned long jPoint = col_ind[k];
    if (jPoint >= nRows) break; //default is largest possible value thus skipped by default
    acc += blk[k * blockSize + iVar * nVar + jVar] * x[jPoint * nVar + jVar];
  }
  return acc;
}

/*!
 * \brief Compute Quantized blk[iVar,jVar].x[col,jVar] and sum over neighbor rows on device
 */
template <class ScalarType, class QuantType, class QuantScaleType>
__device__ FORCEINLINE ScalarType QuantizedDeviceSparseBlockMatVec(unsigned long iRow, unsigned long iVar, unsigned long jVar, unsigned long nVar,
                                                                   const su2uint* __restrict__ row_ptr, const su2uint* __restrict__ col_ind,
                                                                   const QuantType* __restrict__ q_blk, const QuantScaleType* __restrict__ q_scale,
                                                                   const ScalarType* __restrict__ x, unsigned long nRows= ~0ul) {

  const auto blockSize = nVar * nVar;
  ScalarType acc = 0;

  for (auto k = row_ptr[iRow]; k < row_ptr[iRow + 1]; ++k) {
    const unsigned long jPoint = col_ind[k];
    if (jPoint >= nRows) break; //default is largest possible value thus skipped by default
    const float scale = DecodeQuantScale(q_scale[k * nVar + iVar]);
    ScalarType q_val = static_cast<ScalarType>(q_blk[k * blockSize + iVar * nVar + jVar]); // directly cast to ScalarType
    acc +=  scale * q_val * x[jPoint * nVar + jVar];
  }
  return acc;
}


/*!
 * \brief Compute the partial sum across a row on device
 * \note used after DeviceSparseBlockMatVec, it completes the dot product for a given iVar
 */
template <class ScalarType>
__device__ FORCEINLINE ScalarType DeviceReduceBlockRow(const ScalarType* __restrict__ x, unsigned long iVar, unsigned long nVar) {
  ScalarType sum = 0;
  for (auto j = 0ul; j < nVar; ++j) sum += x[iVar * nVar + j];
  return sum;
}

/*!
 * \brief Compute the block by vector multiplication
 */
template <class ScalarType>
 __device__ FORCEINLINE ScalarType DeviceDenseBlockMatVec(const ScalarType* __restrict__ blk, const ScalarType* __restrict__ x,
                                                          ScalarType* __restrict__ partial, unsigned long tid,
                                                          unsigned long iVar, unsigned long jVar, unsigned long nVar) {

  // Compute blk.x
  partial[tid] = blk[iVar * nVar + jVar] * x[jVar];
  __syncthreads();
  return DeviceReduceBlockRow(partial, iVar, nVar);
}

/*!
 * \brief Exact forward substitution for the rows of one level, (L+I).prod = vec.
 * \note Every row in a level only depends on rows in earlier levels, which are already
 *       finalized (see CSysMatrix::levels_ilu), so one pass over the levels in increasing order
 *       gives the exact result, unlike the colored factorization above. One thread per block
 *       entry, so the inner dot product over a neighbor block is spread across nVar threads
 *       instead of done serially by one; each thread accumulates its own (iVar,jVar) partial
 *       product across every neighbor with no synchronization at all, and only the final
 *       nVar-way reduction (summing over jVar for each iVar) needs one __syncthreads(). Grid:
 *       one block per row of the level, blockDim.x == nVar*nVar. Dynamic shared memory:
 *       nVar*nVar scalars.
 */
template <class ScalarType>
__global__ void IluForwardKernel(const su2uint* __restrict__ level_idx, unsigned long level_begin,
                                 unsigned long level_size, unsigned long nVar, DeviceLDU<ScalarType> M,
                                 ScalarType* const* io) {
  if (blockIdx.x >= level_size) return;

  /*--- Vectors are read through a device-side slot, io = {vec, prod}, refreshed before every
   * launch of the graph, so the graph does not depend on which vectors it is applied to. ---*/
  const ScalarType* __restrict__ vec = io[0];
  ScalarType* __restrict__ prod = io[1];

  const unsigned long iRow = level_idx[level_begin + blockIdx.x];
  const unsigned long tid = threadIdx.x;
  const auto iVar = tid / nVar, jVar = tid % nVar;

  extern __shared__ __align__(sizeof(double)) char smem[];
  auto* partial = reinterpret_cast<ScalarType*>(smem);

  partial[tid] = DeviceSparseBlockMatVec(iRow, iVar, jVar, nVar, M.row_ptr_l, M.col_ind_l, M.l, prod);
  __syncthreads();

  if (jVar == 0) prod[iRow * nVar + iVar] = vec[iRow * nVar + iVar] - DeviceReduceBlockRow(partial, iVar, nVar);
}

/*!
 * \brief Exact backward substitution for the rows of one level, U.prod = prod.
 * \note The right-hand side is read directly from \p prod: a level is visited exactly once, so
 *       prod[iRow] is still the untouched forward-solve result when its row is processed (unlike
 *       a colored sweep, which revisits every row and would need a separate fixed buffer to tell
 *       the right-hand side apart from a solution estimate). Levels are processed in decreasing
 *       order so every U-neighbor (a higher row index) is already finalized. Same thread layout
 *       as IluForwardKernel, plus one extra __syncthreads() before the diagonal multiply (which
 *       needs every iVar's reduced sum). Grid: one block per row of the level,
 *       blockDim.x == nVar*nVar. Dynamic shared memory: nVar*nVar + nVar scalars.
 */
template <class ScalarType>
__global__ void IluBackwardKernel(const su2uint* __restrict__ level_idx, unsigned long level_begin,
                                  unsigned long level_size, unsigned long nRows, unsigned long nVar,
                                  DeviceLDU<ScalarType> M, ScalarType* const* io) {
  if (blockIdx.x >= level_size) return;

  ScalarType* __restrict__ prod = io[0];  // device-side slot, see IluForwardKernel

  const unsigned long iRow = level_idx[level_begin + blockIdx.x];
  const auto blockSize = nVar * nVar;
  const unsigned long tid = threadIdx.x;
  const auto iVar = tid / nVar, jVar = tid % nVar;

  extern __shared__ __align__(sizeof(double)) char smem[];
  auto* partial = reinterpret_cast<ScalarType*>(smem);
  auto* aux = partial + blockSize;

  partial[tid] = DeviceSparseBlockMatVec(iRow, iVar, jVar, nVar, M.row_ptr_u, M.col_ind_u, M.u, prod, nRows);
  __syncthreads();

  if (jVar == 0) aux[iVar] = prod[iRow * nVar + iVar] - DeviceReduceBlockRow(partial, iVar, nVar);
  __syncthreads();

  ScalarType out = DeviceDenseBlockMatVec(M.d + iRow * blockSize, aux, partial, tid, iVar, jVar, nVar);
  if (jVar == 0) prod[iRow * nVar + iVar] = out;
}

/*--- Packed ILU kernels. Same arithmetic as IluFactorColorKernel / IluForwardKernel /
 * IluBackwardKernel above (same operations per matrix entry, same summation order per row, same
 * fused multiply-adds), but a row is worked on by a group of nVar*nVar lanes of one warp instead of
 * a whole CUDA block, so one warp holds 32 / (nVar*nVar) rows (32 for nVar=1, 8 for 2, 3 for 3, 2
 * for 4, 1 for 5) and a block holds several warps. The cross-lane exchanges that used shared
 * memory and __syncthreads go through __shfl_sync restricted to the lanes of the row's group, in
 * the same order as the old reductions, so no result changes. Each lane only ever reads and writes
 * its own entry of a block in global memory. nVar > 5 (more than 32 lanes per row) keeps the
 * old kernels. The old kernels also stay for SU2_GPU_ILU_LEGACY=1 and as the reference of the
 * unit tests. ---*/

/*! \brief Product that the compiler may not fuse with a following add, to keep an intermediate
 *         that the old kernels stored to memory before summing it rounded. */
__device__ FORCEINLINE double MulNoFma(double a, double b) { return __dmul_rn(a, b); }
__device__ FORCEINLINE float MulNoFma(float a, float b) { return __fmul_rn(a, b); }

/*! \brief Value of the lane \p src (absolute lane in the warp) among the lanes of \p mask. A group
 *         of one lane (nVar = 1) needs no exchange. */
template <int NVAR, class T>
__device__ FORCEINLINE T GroupShfl(unsigned mask, T v, unsigned src) {
  if constexpr (NVAR == 1) {
    return v;
  } else {
    return __shfl_sync(mask, v, src);
  }
}

/*! \brief Where a thread sits in the packed layout of a kernel with NVAR*NVAR lanes per row, of which the
 *         warp uses rowsPerWarp (at most 32 / (NVAR*NVAR), fewer for narrow launches, see PackedRowsPerWarp). */
template <int NVAR>
struct PackedRowLane {
  static constexpr unsigned G = NVAR * NVAR;
  static constexpr unsigned maxRowsPerWarp = 32 / G;
  bool active;       /*!< \brief false for the lanes of a warp that do not fit a whole row. */
  unsigned long row; /*!< \brief Index of the row within the launch (level or color). */
  unsigned base;     /*!< \brief First lane of this row's group within the warp. */
  unsigned mask;     /*!< \brief Lane mask of this row's group. */
  unsigned entry;    /*!< \brief Block entry owned by the lane, iVar * NVAR + jVar. */

  __device__ FORCEINLINE PackedRowLane(unsigned rowsPerWarp) {
    const unsigned lane = threadIdx.x & 31u;
    const unsigned warp = threadIdx.x >> 5;
    const unsigned slot = lane / G;  // < maxRowsPerWarp, only the first rowsPerWarp slots work
    base = slot * G;
    entry = lane - base;
    mask = (G == 32u) ? 0xffffffffu : (((1u << G) - 1u) << base);
    row = (static_cast<unsigned long>(blockIdx.x) * (blockDim.x >> 5) + warp) * rowsPerWarp + slot;
    active = slot < rowsPerWarp && slot < maxRowsPerWarp;
  }
};

/*!
 * \brief Packed version of IluFactorColorKernel, see the comments there for the algorithm.
 * \note Grid: blockDim.x a multiple of 32, ceil(color_size / rowsPerWarp / warpsPerBlock) blocks.
 *       No shared memory. The 2 * nVar*nVar scalars of shared memory of the old kernel (Lij and
 *       the inversion buffer) live in registers, a lane holds its own entry and reads the entries
 *       of the other lanes of its row through shuffles.
 */
template <class ScalarType, int NVAR, bool PERM = false>
__global__ void IluFactorColorPackedKernel(const su2uint* __restrict__ color_idx, unsigned long color_begin,
                                           unsigned long color_size, unsigned long nRows, DeviceLDU<ScalarType> A,
                                           DeviceLDU<ScalarType> M, unsigned rowsPerWarp,
                                           IluPermMaps P = IluPermMaps()) {
  const PackedRowLane<NVAR> L(rowsPerWarp);
  if (!L.active || L.row >= color_size) return;

  constexpr unsigned long blockSize = NVAR * NVAR;
  const unsigned long iRow = __ldg(color_idx + color_begin + L.row);
  const unsigned long tid = L.entry;
  const unsigned iVar = L.entry / NVAR, jVar = L.entry % NVAR;

  /*--- Reset this row to the raw matrix entries, see IluFactorColorKernel. ---*/
  if constexpr (PERM) {
    M.d[iRow * blockSize + tid] = A.d[static_cast<unsigned long>(__ldg(P.perm + iRow)) * blockSize + tid];
    auto scatterMapped = [&](const su2uint* m_row_ptr, const su2uint* map, ScalarType* m_vals) {
      for (auto k = __ldg(m_row_ptr + iRow); k < __ldg(m_row_ptr + iRow + 1); ++k) {
        const auto code = __ldg(map + k);
        m_vals[k * blockSize + tid] =
            code == kNoSource ? ScalarType(0)
                              : ((code & 1u) ? A.u : A.l)[static_cast<unsigned long>(code >> 1) * blockSize + tid];
      }
    };
    scatterMapped(M.row_ptr_l, P.map_l, M.l);
    scatterMapped(M.row_ptr_u, P.map_u, M.u);
  } else {
    M.d[iRow * blockSize + tid] = A.d[iRow * blockSize + tid];
    auto scatter = [&](const su2uint* a_row_ptr, const su2uint* a_col_ind, const ScalarType* a_vals,
                       const su2uint* m_row_ptr, const su2uint* m_col_ind, ScalarType* m_vals) {
      auto ka = __ldg(a_row_ptr + iRow);
      const auto ka_end = __ldg(a_row_ptr + iRow + 1);
      for (auto k = __ldg(m_row_ptr + iRow); k < __ldg(m_row_ptr + iRow + 1); ++k) {
        const auto jPoint = __ldg(m_col_ind + k);
        while (ka < ka_end && __ldg(a_col_ind + ka) < jPoint) ++ka;
        if (ka < ka_end && __ldg(a_col_ind + ka) == jPoint) {
          m_vals[k * blockSize + tid] = __ldg(a_vals + ka * blockSize + tid);
        } else {
          m_vals[k * blockSize + tid] = ScalarType(0);
        }
      }
    };
    scatter(A.row_ptr_l, A.col_ind_l, A.l, M.row_ptr_l, M.col_ind_l, M.l);
    scatter(A.row_ptr_u, A.col_ind_u, A.u, M.row_ptr_u, M.col_ind_u, M.u);
  }

  /*--- For this row (unknown), loop over its lower diagonal entries. ---*/
  for (auto kl = __ldg(M.row_ptr_l + iRow); kl < __ldg(M.row_ptr_l + iRow + 1); ++kl) {
    const unsigned long jPoint = __ldg(M.col_ind_l + kl);

    /*--- Lij = Block_ij * inv(Ujj): lane (iVar,jVar) sums over k Block_ij(iVar,k) * invUjj(k,jVar). ---*/
    const ScalarType bij = M.l[kl * blockSize + tid];
    const ScalarType djj = M.d[jPoint * blockSize + tid];
    ScalarType Lij = 0;
    for (auto k = 0u; k < NVAR; ++k) {
      Lij += GroupShfl<NVAR>(L.mask, bij, L.base + iVar * NVAR + k) *
             GroupShfl<NVAR>(L.mask, djj, L.base + k * NVAR + jVar);
    }

    /*--- Lij holds Aij*inv(Ujj). Jump to the upper part of the jPoint row. ---*/
    for (auto ku = __ldg(M.row_ptr_u + jPoint); ku < __ldg(M.row_ptr_u + jPoint + 1); ++ku) {
      const unsigned long kPoint = __ldg(M.col_ind_u + ku);
      if (kPoint >= nRows) break;

      /*--- If Aik exists, update it: Aik -= Lij * Ujk ---*/
      auto* Block_ik = GetBlockILU(M, NVAR, iRow, kPoint);
      if (Block_ik == nullptr) continue;

      const ScalarType ujk = M.u[ku * blockSize + tid];
      ScalarType prod = 0;
      for (auto k = 0u; k < NVAR; ++k) {
        prod += GroupShfl<NVAR>(L.mask, Lij, L.base + iVar * NVAR + k) *
                GroupShfl<NVAR>(L.mask, ujk, L.base + k * NVAR + jVar);
      }
      Block_ik[tid] -= prod;
    }

    /*--- Store Lij in the lower triangular part. ---*/
    M.l[kl * blockSize + tid] = Lij;
  }

  /*--- Invert the diagonal entry, Uii, for the rows that depend on it (ParallelMatrixInverse in
   * registers: a = block, inv = identity, then Gauss-Jordan with the same operations and order). ---*/
  ScalarType a = M.d[iRow * blockSize + tid];
  ScalarType inv = ScalarType(iVar == jVar);
  for (auto k = 0u; k < NVAR; ++k) {
    if (iVar == k && jVar == k) SU2_LinAlg::RegularizePivot(a);
    const ScalarType pivot = GroupShfl<NVAR>(L.mask, a, L.base + k * NVAR + k);
    if (iVar == k) {
      a /= pivot;
      inv /= pivot;
    }
    const ScalarType factor = GroupShfl<NVAR>(L.mask, a, L.base + iVar * NVAR + k);
    const ScalarType akj = GroupShfl<NVAR>(L.mask, a, L.base + k * NVAR + jVar);
    const ScalarType ikj = GroupShfl<NVAR>(L.mask, inv, L.base + k * NVAR + jVar);
    if (iVar != k) {
      a -= factor * akj;
      inv -= factor * ikj;
    }
  }
  M.d[iRow * blockSize + tid] = inv;
}

/*!
 * \brief Reordered ILU apply, gather: out[i] = in[perm[i]] for the n rows (nVar values each), the input is the vector
 *        behind the device-side slot (slots[0] = the vector of the apply).
 */
template <class ScalarType>
__global__ void IluGatherKernel(unsigned long n, unsigned nVar, const su2uint* __restrict__ perm,
                                ScalarType* const* slots, ScalarType* __restrict__ out) {
  const ScalarType* __restrict__ in = slots[0];
  const unsigned long m = n * nVar;
  for (unsigned long e = static_cast<unsigned long>(blockIdx.x) * blockDim.x + threadIdx.x; e < m;
       e += static_cast<unsigned long>(gridDim.x) * blockDim.x) {
    const unsigned long i = e / nVar, v = e % nVar;
    out[e] = in[static_cast<unsigned long>(perm[i]) * nVar + v];
  }
}

/*!
 * \brief Reordered ILU apply, scatter: out[perm[i]] = in[i], the output is the vector behind the slot (slots[1]).
 */
template <class ScalarType>
__global__ void IluScatterKernel(unsigned long n, unsigned nVar, const su2uint* __restrict__ perm,
                                 const ScalarType* __restrict__ in, ScalarType* const* slots) {
  ScalarType* __restrict__ out = slots[1];
  const unsigned long m = n * nVar;
  for (unsigned long e = static_cast<unsigned long>(blockIdx.x) * blockDim.x + threadIdx.x; e < m;
       e += static_cast<unsigned long>(gridDim.x) * blockDim.x) {
    const unsigned long i = e / nVar, v = e % nVar;
    out[static_cast<unsigned long>(perm[i]) * nVar + v] = in[e];
  }
}

/*! \brief rec[pos] = {row, first, end, 0} of the row at position pos of the level table, with the range in
 *         the given row pointer array, see CSysMatrix::d_precond_rec_l. */
__global__ void BuildLevelRecordsKernel(const su2uint* __restrict__ level_idx, unsigned long n,
                                        const su2uint* __restrict__ row_ptr, uint4* __restrict__ rec) {
  const unsigned long pos = static_cast<unsigned long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (pos >= n) return;
  const su2uint iRow = level_idx[pos];
  rec[pos] = make_uint4(iRow, row_ptr[iRow], row_ptr[iRow + 1], 0u);
}

/*!
 * \brief Packed version of IluForwardKernel, (L+I).prod = vec for the rows of one level.
 * \note The loads that do not depend on each other are issued together: the factor blocks of a
 *       chunk of neighbors are read while the column indices are, not after them, and the right
 *       hand side is read at the start. The sums keep the order of the old kernel (neighbors in
 *       increasing k, then j = 0..nVar-1 across the group).
 */
template <class ScalarType, int NVAR>
__global__ void IluForwardPackedKernel(const uint4* __restrict__ rec, unsigned long level_begin,
                                       unsigned long level_size, DeviceLDU<ScalarType> M, ScalarType* const* io,
                                       unsigned rowsPerWarp) {
  const PackedRowLane<NVAR> L(rowsPerWarp);
  if (!L.active || L.row >= level_size) return;

  constexpr unsigned long blockSize = NVAR * NVAR;
  const ScalarType* __restrict__ vec = io[0];
  ScalarType* __restrict__ prod = io[1];

  const uint4 rr = __ldg(rec + level_begin + L.row);
  const unsigned long iRow = rr.x;
  const unsigned iVar = L.entry / NVAR, jVar = L.entry % NVAR;
  const auto kb = rr.y;
  const auto ke = rr.z;
  const ScalarType rhs = vec[iRow * NVAR + iVar];

  ScalarType acc = 0;
  for (auto k0 = kb; k0 < ke; k0 += 4) {
    su2uint col[4] = {0, 0, 0, 0};
    ScalarType blk[4];
    ScalarType xv[4];
#pragma unroll
    for (unsigned u = 0; u < 4; ++u) {
      if (k0 + u < ke) {
        col[u] = __ldg(M.col_ind_l + k0 + u);
        blk[u] = __ldg(M.l + (k0 + u) * blockSize + L.entry);
      }
    }
#pragma unroll
    for (unsigned u = 0; u < 4; ++u) {
      if (k0 + u < ke) xv[u] = prod[static_cast<unsigned long>(col[u]) * NVAR + jVar];
    }
#pragma unroll
    for (unsigned u = 0; u < 4; ++u) {
      if (k0 + u < ke) acc += blk[u] * xv[u];
    }
  }

  ScalarType sum = 0;
  for (auto j = 0u; j < NVAR; ++j) sum += GroupShfl<NVAR>(L.mask, acc, L.base + iVar * NVAR + j);

  if (jVar == 0) prod[iRow * NVAR + iVar] = rhs - sum;
}

/*!
 * \brief Packed version of IluBackwardKernel, U.prod = prod for the rows of one level.
 * \note Columns at or beyond nRows (halos) end the row's sum, as the break of the old kernel does.
 */
template <class ScalarType, int NVAR>
__global__ void IluBackwardPackedKernel(const uint4* __restrict__ rec, unsigned long level_begin,
                                        unsigned long level_size, unsigned long nRows, DeviceLDU<ScalarType> M,
                                        ScalarType* const* io, unsigned rowsPerWarp) {
  const PackedRowLane<NVAR> L(rowsPerWarp);
  if (!L.active || L.row >= level_size) return;

  constexpr unsigned long blockSize = NVAR * NVAR;
  ScalarType* __restrict__ prod = io[0];

  const uint4 rr = __ldg(rec + level_begin + L.row);
  const unsigned long iRow = rr.x;
  const unsigned iVar = L.entry / NVAR, jVar = L.entry % NVAR;
  const auto kb = rr.y;
  const auto ke = rr.z;
  const ScalarType dblk = __ldg(M.d + iRow * blockSize + L.entry);
  const ScalarType rhs = prod[iRow * NVAR + iVar];

  ScalarType acc = 0;
  bool alive = true;
  for (auto k0 = kb; alive && k0 < ke; k0 += 4) {
    su2uint col[4] = {0, 0, 0, 0};
    ScalarType blk[4];
    ScalarType xv[4];
    bool ok[4];
#pragma unroll
    for (unsigned u = 0; u < 4; ++u) {
      ok[u] = k0 + u < ke;
      if (ok[u]) {
        col[u] = __ldg(M.col_ind_u + k0 + u);
        blk[u] = __ldg(M.u + (k0 + u) * blockSize + L.entry);
        ok[u] = col[u] < nRows;
      }
    }
#pragma unroll
    for (unsigned u = 0; u < 4; ++u) {
      if (ok[u]) xv[u] = prod[static_cast<unsigned long>(col[u]) * NVAR + jVar];
    }
#pragma unroll
    for (unsigned u = 0; u < 4; ++u) {
      alive = alive && ok[u];
      if (alive) acc += blk[u] * xv[u];
    }
  }

  ScalarType sum = 0;
  for (auto j = 0u; j < NVAR; ++j) sum += GroupShfl<NVAR>(L.mask, acc, L.base + iVar * NVAR + j);

  /*--- aux(iVar) = prod(iRow,iVar) - sum, then out(iVar) = sum over j of D(iVar,j) * aux(j). ---*/
  const ScalarType aux = rhs - sum;
  const ScalarType auxj = GroupShfl<NVAR>(L.mask, aux, L.base + jVar * NVAR);
  const ScalarType part = MulNoFma(dblk, auxj);
  ScalarType out = 0;
  for (auto j = 0u; j < NVAR; ++j) out += GroupShfl<NVAR>(L.mask, part, L.base + iVar * NVAR + j);

  if (jVar == 0) prod[iRow * NVAR + iVar] = out;
}

/*--- Sync-free triangular solves (step 4.2). Same arithmetic as IluForwardPackedKernel and
 * IluBackwardPackedKernel, but one launch per direction instead of one per level. A warp claims chunks
 * of the level-ordered row table through a global ticket counter (a chunk holds up to 32 / (nVar*nVar)
 * rows of a single level, so rows of one chunk never depend on each other). Each lane then waits for the
 * words of the neighbour rows it needs, computes the row exactly as the level kernels do and stores its
 * results.
 *
 * No flags: the result vectors are the flags. Before a solve the vector it writes is filled with a signalling
 * NaN (IluSyncFreeFillKernel), a word that still holds it is not computed yet. Arithmetic never produces
 * a signalling NaN (results are quiet NaNs), so a computed value cannot be mistaken for it. A lane waits only
 * for the single word of every neighbour that it multiplies, so no ordering between different words is
 * needed: one relaxed device-scope store of a word is all a producer does, and a relaxed device-scope load
 * (never served from the L1 cache) of that word is all a consumer does. This is the shortest possible
 * hand-over (no fence, no second flag round trip), the latency of a row chain is what limits a triangular
 * solve.
 *
 * Buffers: the forward solve reads vec and writes tmp, the backward solve reads tmp and writes prod (each
 * filled with the sentinel by its own fill kernel before the solve). The level kernels solve in place in prod, the
 * values are the same, only the place differs. The tickets are zeroed by the first fill kernel of the apply, so
 * nothing is reset between replays of the graph except what those two kernels do.
 *
 * Deadlock freedom: chunks are claimed in level order (forward: increasing level, backward: decreasing
 * level), and a row only depends on rows of earlier levels (the pattern of U is the transpose of that of
 * L, see CSysMatrix::levels_ilu), i.e. on chunks claimed before its own. A claimed chunk belongs to a
 * warp that is resident and runs until it finishes the chunk, so the chunk a warp waits for is always
 * held by a running warp (or done). A warp never waits for work it has not claimed. ---*/

/*! \brief The word that marks a value that is not computed yet: a signalling NaN. */
__device__ FORCEINLINE unsigned long long SentinelBits(double) { return 0x7FF0000000000001ull; }
__device__ FORCEINLINE unsigned SentinelBits(float) { return 0x7F800001u; }

__device__ FORCEINLINE double BitsToValue(unsigned long long b) { return __longlong_as_double(static_cast<long long>(b)); }
__device__ FORCEINLINE float BitsToValue(unsigned b) { return __uint_as_float(b); }

/*! \brief Load of a value with the strong (relaxed, device scope) semantic: reads the coherent L2, never the L1. */
__device__ FORCEINLINE unsigned long long LoadBitsGpu(const double* p) {
  unsigned long long v;
  asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
  return v;
}
__device__ FORCEINLINE unsigned LoadBitsGpu(const float* p) {
  unsigned v;
  asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}

/*! \brief Store of a value with the strong (relaxed, device scope) semantic. */
__device__ FORCEINLINE void StoreValueGpu(double* p, double v) {
  asm volatile("st.relaxed.gpu.global.u64 [%0], %1;" ::"l"(p), "l"(__double_as_longlong(v)) : "memory");
}
__device__ FORCEINLINE void StoreValueGpu(float* p, float v) {
  asm volatile("st.relaxed.gpu.global.u32 [%0], %1;" ::"l"(p), "r"(__float_as_uint(v)) : "memory");
}

/*! \brief Fills n values with the sentinel, those of \p direct or else those of slots[slot]; with \p tickets also zeroes
 *         the two ticket counters. */
template <class ScalarType>
__global__ void IluSyncFreeFillKernel(ScalarType* const* slots, int slot, ScalarType* direct, unsigned long n,
                                      unsigned* tickets) {
  ScalarType* p = direct != nullptr ? direct : slots[slot];
  if (tickets != nullptr && blockIdx.x == 0 && threadIdx.x == 0) {
    tickets[0] = 0u;
    tickets[1] = 0u;
  }
  const ScalarType s = BitsToValue(SentinelBits(ScalarType(0)));
  const unsigned long stride = static_cast<unsigned long>(gridDim.x) * blockDim.x;
  for (unsigned long i = static_cast<unsigned long>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) p[i] = s;
}

/*! \brief Spins until every used word has been written, returns the values. The words are polled together so
 *         that the latencies overlap. */
template <class ScalarType, int N>
__device__ FORCEINLINE void WaitValues(const ScalarType* base, const su2uint (&col)[N], const bool (&use)[N],
                                       unsigned long stride, unsigned jVar, ScalarType (&xv)[N]) {
  const auto sentinel = SentinelBits(ScalarType(0));
  bool pending;
  do {
    pending = false;
#pragma unroll
    for (int u = 0; u < N; ++u) {
      if (use[u]) {
        const auto bits = LoadBitsGpu(base + static_cast<unsigned long>(col[u]) * stride + jVar);
        xv[u] = BitsToValue(bits);
        pending |= (bits == sentinel);
      }
    }
  } while (pending);
}

/*!
 * \brief Sync-free version of IluForwardPackedKernel: (L+I).tmp = vec for all rows, one launch.
 * \note Grid: any number of blocks of 128 threads (persistent warps), see SyncFreeBlocks.
 */
template <class ScalarType, int NVAR>
__global__ void __launch_bounds__(128)
    IluForwardSyncFreeKernel(const uint4* __restrict__ rec, const uint2* __restrict__ chunks, unsigned nChunks,
                             DeviceLDU<ScalarType> M, ScalarType* const* io, ScalarType* tmp, unsigned* tickets) {
  constexpr unsigned G = NVAR * NVAR;
  constexpr unsigned maxRowsPerWarp = 32 / G;
  constexpr unsigned long blockSize = G;

  const unsigned lane = threadIdx.x & 31u;
  const unsigned slot = lane / G;
  const unsigned base = slot * G;
  const unsigned entry = lane - base;
  const unsigned mask = (G == 32u) ? 0xffffffffu : (((1u << G) - 1u) << base);
  const unsigned iVar = entry / NVAR, jVar = entry % NVAR;

  const ScalarType* __restrict__ vec = io[0];

  for (;;) {
    unsigned ticket = 0;
    if (lane == 0) ticket = atomicAdd(tickets, 1u);
    ticket = __shfl_sync(0xffffffffu, ticket, 0);
    if (ticket >= nChunks) return;

    const uint2 ch = __ldg(chunks + ticket);
    if (slot < ch.y && slot < maxRowsPerWarp) {
      const uint4 rr = __ldg(rec + ch.x + slot);
      const unsigned long iRow = rr.x;
      const auto kb = rr.y;
      const auto ke = rr.z;
      const ScalarType rhs = vec[iRow * NVAR + iVar];

      ScalarType acc = 0;
      for (auto k0 = kb; k0 < ke; k0 += 4) {
        su2uint col[4] = {0, 0, 0, 0};
        ScalarType blk[4];
        ScalarType xv[4];
        bool use[4];
#pragma unroll
        for (unsigned u = 0; u < 4; ++u) {
          use[u] = k0 + u < ke;
          if (use[u]) {
            col[u] = __ldg(M.col_ind_l + k0 + u);
            blk[u] = __ldg(M.l + (k0 + u) * blockSize + entry);
          }
        }
        WaitValues<ScalarType, 4>(tmp, col, use, NVAR, jVar, xv);
#pragma unroll
        for (unsigned u = 0; u < 4; ++u) {
          if (use[u]) acc += blk[u] * xv[u];
        }
      }

      ScalarType sum = 0;
      for (auto j = 0u; j < NVAR; ++j) sum += GroupShfl<NVAR>(mask, acc, base + iVar * NVAR + j);

      if (jVar == 0) StoreValueGpu(tmp + iRow * NVAR + iVar, rhs - sum);
    }
  }
}

/*!
 * \brief Sync-free version of IluBackwardPackedKernel: U.prod = tmp for all rows, one launch. Chunks are
 *        claimed from the last level to the first.
 */
template <class ScalarType, int NVAR>
__global__ void __launch_bounds__(128)
    IluBackwardSyncFreeKernel(const uint4* __restrict__ rec, const uint2* __restrict__ chunks, unsigned nChunks,
                              unsigned long nRows, DeviceLDU<ScalarType> M, ScalarType* const* io,
                              const ScalarType* __restrict__ tmp, unsigned* tickets) {
  constexpr unsigned G = NVAR * NVAR;
  constexpr unsigned maxRowsPerWarp = 32 / G;
  constexpr unsigned long blockSize = G;

  const unsigned lane = threadIdx.x & 31u;
  const unsigned slot = lane / G;
  const unsigned base = slot * G;
  const unsigned entry = lane - base;
  const unsigned mask = (G == 32u) ? 0xffffffffu : (((1u << G) - 1u) << base);
  const unsigned iVar = entry / NVAR, jVar = entry % NVAR;

  ScalarType* prod = io[1];

  for (;;) {
    unsigned ticket = 0;
    if (lane == 0) ticket = atomicAdd(tickets + 1, 1u);
    ticket = __shfl_sync(0xffffffffu, ticket, 0);
    if (ticket >= nChunks) return;

    const uint2 ch = __ldg(chunks + (nChunks - 1u - ticket));
    if (slot < ch.y && slot < maxRowsPerWarp) {
      const uint4 rr = __ldg(rec + ch.x + slot);
      const unsigned long iRow = rr.x;
      const auto kb = rr.y;
      const auto ke = rr.z;
      const ScalarType dblk = __ldg(M.d + iRow * blockSize + entry);
      const ScalarType rhs = tmp[iRow * NVAR + iVar];

      ScalarType acc = 0;
      bool alive = true;
      for (auto k0 = kb; alive && k0 < ke; k0 += 4) {
        su2uint col[4] = {0, 0, 0, 0};
        ScalarType blk[4];
        ScalarType xv[4];
        bool ok[4];
        bool use[4];
#pragma unroll
        for (unsigned u = 0; u < 4; ++u) {
          ok[u] = k0 + u < ke;
          if (ok[u]) {
            col[u] = __ldg(M.col_ind_u + k0 + u);
            blk[u] = __ldg(M.u + (k0 + u) * blockSize + entry);
            ok[u] = col[u] < nRows;
          }
        }
        /*--- use[u]: this neighbour counts in the sum (everything from the first halo column on is skipped). ---*/
        bool a = true;
#pragma unroll
        for (unsigned u = 0; u < 4; ++u) {
          a = a && ok[u];
          use[u] = a;
        }
        WaitValues<ScalarType, 4>(prod, col, use, NVAR, jVar, xv);
#pragma unroll
        for (unsigned u = 0; u < 4; ++u) {
          if (use[u]) acc += blk[u] * xv[u];
        }
        alive = a;
      }

      ScalarType sum = 0;
      for (auto j = 0u; j < NVAR; ++j) sum += GroupShfl<NVAR>(mask, acc, base + iVar * NVAR + j);

      const ScalarType aux = rhs - sum;
      const ScalarType auxj = GroupShfl<NVAR>(mask, aux, base + jVar * NVAR);
      const ScalarType part = MulNoFma(dblk, auxj);
      ScalarType out = 0;
      for (auto j = 0u; j < NVAR; ++j) out += GroupShfl<NVAR>(mask, part, base + iVar * NVAR + j);

      if (jVar == 0) StoreValueGpu(prod + iRow * NVAR + iVar, out);
    }
  }
}

/*--- Jacobi-iterated triangular solves (step 4.3, LINEAR_SOLVER_ILU_GPU_TRISOLVE= JACOBI). The exact solves are a
 * chain of dependent rows; these replace them by a fixed number n of fully parallel sweeps, one launch each, over all
 * rows at once (no level table, no waiting):
 *   forward  (L+I) y = b:   y0 = b,        y(k+1) = b - L y(k)
 *   backward  U x = y:      x0 = D^-1 y,   x(k+1) = D^-1 (y - Uoff x(k))
 * with Uoff the strictly upper blocks and D^-1 the inverted diagonal blocks of U that the build stores in M.d (the
 * exact backward kernel multiplies by the same blocks, out(iVar) = sum over j of D(iVar,j) * aux(j)). The iteration
 * matrices are strictly triangular, so the sweeps are exact once n reaches the number of levels, and an approximation
 * (a truncated Neumann series) before. A sweep reads the vector of the previous sweep and writes another one
 * (double buffering), so the result does not depend on the order of the rows or on the scheduling: it is
 * deterministic, and a fixed linear operator for a given n.
 *
 * Buffers: vec and prod are read through the device slots of the apply (io = {vec, prod}), the two work vectors A and B
 * are fixed. The forward sweeps ping-pong between A and B, leaving y in A (n odd) or B (n even). The backward pass
 * (n + 1 steps: the diagonal step, then n sweeps) ping-pongs between prod and the work vector that does not hold y, and
 * ends in prod. Same lane layout and per-row summation order as the packed level kernels (neighbours in increasing k,
 * then j = 0..nVar-1 across the group), the row order only differs. ---*/

enum IluJacobiBuffer : int { kJacobiVec = 0, kJacobiProd = 1, kJacobiA = 2, kJacobiB = 3 };

template <class ScalarType>
__device__ FORCEINLINE ScalarType* JacobiBuffer(int sel, ScalarType* const* io, ScalarType* a, ScalarType* b) {
  return sel == kJacobiVec ? io[0] : (sel == kJacobiProd ? io[1] : (sel == kJacobiA ? a : b));
}

/*!
 * \brief One Jacobi sweep, out = rhs - Loff in (forward) or out = D^-1 (rhs - Uoff in) (backward); with \p diagOnly the
 *        off-diagonal term is left out (out = rhs, resp. out = D^-1 rhs, the start of the backward pass).
 * \note Grid: blockDim.x == 128, rows packed 32 / (nVar*nVar) per warp. The columns at or beyond nRows (halos) end the
 *       row's sum in the backward sweep, as in the exact kernel. out must differ from rhs and in.
 */
template <class ScalarType, int NVAR, bool BACKWARD>
__global__ void __launch_bounds__(128)
IluJacobiSweepKernel(unsigned long nRows, DeviceLDU<ScalarType> M, ScalarType* const* io, ScalarType* bufA,
                     ScalarType* bufB, int rhsSel, int inSel, int outSel, bool diagOnly) {
  const PackedRowLane<NVAR> L(PackedRowLane<NVAR>::maxRowsPerWarp);
  if (!L.active || L.row >= nRows) return;

  constexpr unsigned long blockSize = NVAR * NVAR;
  const ScalarType* __restrict__ rhsv = JacobiBuffer<ScalarType>(rhsSel, io, bufA, bufB);
  const ScalarType* __restrict__ inv = JacobiBuffer<ScalarType>(inSel, io, bufA, bufB);
  ScalarType* __restrict__ outv = JacobiBuffer<ScalarType>(outSel, io, bufA, bufB);
  const auto* row_ptr = BACKWARD ? M.row_ptr_u : M.row_ptr_l;
  const auto* col_ind = BACKWARD ? M.col_ind_u : M.col_ind_l;
  const ScalarType* vals = BACKWARD ? M.u : M.l;

  const unsigned long iRow = L.row;
  const unsigned iVar = L.entry / NVAR, jVar = L.entry % NVAR;
  const auto kb = __ldg(row_ptr + iRow);
  const auto ke = diagOnly ? kb : __ldg(row_ptr + iRow + 1);
  const ScalarType rhs = rhsv[iRow * NVAR + iVar];

  ScalarType acc = 0;
  bool alive = true;
  for (auto k0 = kb; alive && k0 < ke; k0 += 4) {
    su2uint col[4] = {0, 0, 0, 0};
    ScalarType blk[4];
    ScalarType xv[4];
    bool ok[4];
#pragma unroll
    for (unsigned u = 0; u < 4; ++u) {
      ok[u] = k0 + u < ke;
      if (ok[u]) {
        col[u] = __ldg(col_ind + k0 + u);
        blk[u] = __ldg(vals + (k0 + u) * blockSize + L.entry);
        if (BACKWARD) ok[u] = col[u] < nRows;
      }
    }
#pragma unroll
    for (unsigned u = 0; u < 4; ++u) {
      if (ok[u]) xv[u] = inv[static_cast<unsigned long>(col[u]) * NVAR + jVar];
    }
#pragma unroll
    for (unsigned u = 0; u < 4; ++u) {
      alive = alive && ok[u];
      if (alive) acc += blk[u] * xv[u];
    }
  }

  ScalarType sum = 0;
  for (auto j = 0u; j < NVAR; ++j) sum += GroupShfl<NVAR>(L.mask, acc, L.base + iVar * NVAR + j);

  if constexpr (!BACKWARD) {
    if (jVar == 0) outv[iRow * NVAR + iVar] = rhs - sum;
  } else {
    const ScalarType dblk = __ldg(M.d + iRow * blockSize + L.entry);
    const ScalarType aux = rhs - sum;
    const ScalarType auxj = GroupShfl<NVAR>(L.mask, aux, L.base + jVar * NVAR);
    const ScalarType part = MulNoFma(dblk, auxj);
    ScalarType out = 0;
    for (auto j = 0u; j < NVAR; ++j) out += GroupShfl<NVAR>(L.mask, part, L.base + iVar * NVAR + j);
    if (jVar == 0) outv[iRow * NVAR + iVar] = out;
  }
}

/*!
 * \brief Block-LDU SpMV kernel: y[iRow] = (L + D + U) * x per block-row. Several rows are
 *        batched into one CUDA block (blockDim.x / nVar of them, see MatrixVectorProductGPU)
 *        instead of one row per block: nVar is typically ~4-6, so one-row-per-block leaves most
 *        of a warp's lanes permanently idle and caps occupancy at a few resident (mostly-empty)
 *        warps per SM, well before DRAM bandwidth is the limit. threadIdx.x indexes
 *        (row-within-block, output variable) as (threadIdx.x / nVar, threadIdx.x % nVar).
 */
template <class ScalarType>
__global__ void BlockLDU_SpMV_kernel(unsigned long nRows, unsigned long nVar,
                                     const su2uint* __restrict__ row_ptr_l,
                                     const su2uint* __restrict__ col_ind_l,
                                     const ScalarType* __restrict__ mat_l,
                                     const ScalarType* __restrict__ mat_d,
                                     const su2uint* __restrict__ row_ptr_u,
                                     const su2uint* __restrict__ col_ind_u,
                                     const ScalarType* __restrict__ mat_u,
                                     const ScalarType* __restrict__ x, ScalarType* __restrict__ y) {
  const unsigned long rowsPerBlock = blockDim.x / nVar;
  const unsigned long iVar = threadIdx.x % nVar;
  const unsigned long iRow = static_cast<unsigned long>(blockIdx.x) * rowsPerBlock + threadIdx.x / nVar;
  if (iRow >= nRows) return;

  ScalarType sum = 0;
  /* Lower */
  for (auto k = row_ptr_l[iRow]; k < row_ptr_l[iRow + 1]; ++k) {
    const auto col = col_ind_l[k];
    const ScalarType* blk = mat_l + k * nVar * nVar + iVar * nVar;
    for (unsigned long jVar = 0; jVar < nVar; ++jVar) sum += blk[jVar] * x[col * nVar + jVar];
  }
  /* Diagonal */
  {
    const ScalarType* blk = mat_d + iRow * nVar * nVar + iVar * nVar;
    for (unsigned long jVar = 0; jVar < nVar; ++jVar) sum += blk[jVar] * x[iRow * nVar + jVar];
  }
  /* Upper */
  for (auto k = row_ptr_u[iRow]; k < row_ptr_u[iRow + 1]; ++k) {
    const auto col = col_ind_u[k];
    const ScalarType* blk = mat_u + k * nVar * nVar + iVar * nVar;
    for (unsigned long jVar = 0; jVar < nVar; ++jVar) sum += blk[jVar] * x[col * nVar + jVar];
  }
  y[iRow * nVar + iVar] = sum;
}

/*!
 * \brief Device version of QuantizedRowProduct/QuantizedMatVecAdd (CSysMatrix.inl). Rows are
 * batched per block the same way as BlockLDU_SpMV_kernel.
 */
template <class ScalarType>
__global__ void QuantizedBlockLDU_SpMV_kernel(
    unsigned long nRows, unsigned long nVar, const su2uint* __restrict__ row_ptr_l,
    const su2uint* __restrict__ col_ind_l, const uint8_t* __restrict__ q_scale_l,
    const int8_t* __restrict__ q_blocks_l, const uint8_t* __restrict__ q_scale_d,
    const int8_t* __restrict__ q_blocks_d, const su2uint* __restrict__ row_ptr_u,
    const su2uint* __restrict__ col_ind_u, const uint8_t* __restrict__ q_scale_u,
    const int8_t* __restrict__ q_blocks_u, const ScalarType* __restrict__ x, ScalarType* __restrict__ y) {
  const unsigned long rowsPerBlock = blockDim.x / nVar;
  const unsigned long iVar = threadIdx.x % nVar;
  const unsigned long iRow = static_cast<unsigned long>(blockIdx.x) * rowsPerBlock + threadIdx.x / nVar;
  if (iRow >= nRows) return;

  auto addBlock = [&](const uint8_t* __restrict__ qs, const int8_t* __restrict__ qv,
                      const ScalarType* __restrict__ xk) {
    const float row_scale = DecodeQuantScale(qs[iVar]);
    const int8_t* __restrict__ row = qv + iVar * nVar;
    ScalarType partial = 0;
    unsigned long jVar = 0;
    for (; jVar + 4 <= nVar; jVar += 4) {
      /*--- Row bytes are not generally 4-byte aligned (nVar*nVar need not be a multiple of 4),
       * so this must go through memcpy rather than a reinterpret_cast<const uint32_t*> deref. ---*/
      uint32_t packed;
      memcpy(&packed, row + jVar, sizeof(packed));
      partial += static_cast<int8_t>(packed) * xk[jVar];
      partial += static_cast<int8_t>(packed >> 8) * xk[jVar + 1];
      partial += static_cast<int8_t>(packed >> 16) * xk[jVar + 2];
      partial += static_cast<int8_t>(packed >> 24) * xk[jVar + 3];
    }
    for (; jVar < nVar; ++jVar) partial += row[jVar] * xk[jVar];
    return static_cast<ScalarType>(row_scale) * partial;
  };

  ScalarType sum = 0;
  /* Lower */
  for (auto k = row_ptr_l[iRow]; k < row_ptr_l[iRow + 1]; ++k) {
    const auto col = col_ind_l[k];
    sum += addBlock(q_scale_l + k * nVar, q_blocks_l + k * nVar * nVar, x + col * nVar);
  }
  /* Diagonal */
  sum += addBlock(q_scale_d + iRow * nVar, q_blocks_d + iRow * nVar * nVar, x + iRow * nVar);
  /* Upper */
  for (auto k = row_ptr_u[iRow]; k < row_ptr_u[iRow + 1]; ++k) {
    const auto col = col_ind_u[k];
    sum += addBlock(q_scale_u + k * nVar, q_blocks_u + k * nVar * nVar, x + col * nVar);
  }
  y[iRow * nVar + iVar] = sum;
}

/*! \brief SU2_GPU_ILU_LEGACY=1 selects the one-block-per-row ILU kernels (reference for the unit tests). */
inline bool IluLegacyKernels() {
  const char* e = std::getenv("SU2_GPU_ILU_LEGACY");
  return e != nullptr && e[0] == '1';
}

/*!
 * \brief Warps per block of a packed ILU launch over \p rows rows. About two warps per SM or more
 *        are wanted so that narrow levels still spread over the whole GPU (a level is latency bound,
 *        its duration is the dependent-load chain of one row), wide ones use up to 4 warps per block
 *        to limit the number of blocks to dispatch.
 */
inline unsigned PackedWarpsPerBlock(unsigned long rows, unsigned rowsPerWarp) {
  static const int nSM = [] {
    int dev = 0, n = 1;
    if (cudaGetDevice(&dev) == cudaSuccess) cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev);
    return std::max(n, 1);
  }();
  const unsigned long warps = (rows + rowsPerWarp - 1) / rowsPerWarp;
  const unsigned long perSM = 2ul * static_cast<unsigned long>(nSM);
  return static_cast<unsigned>(std::min(4ul, std::max(1ul, (warps + perSM - 1) / perSM)));
}

/*!
 * \brief Rows per warp of a packed launch over \p rows rows, at most \p maxRowsPerWarp. Rows packed into one
 *        warp advance together (a warp waits for its slowest row and diverges where rows differ in length),
 *        so a launch that does not have enough rows to give every SM warpsPerSM warps gets fewer rows per warp
 *        instead, down to one row per warp (the old one-row-per-block behaviour).
 */
inline unsigned PackedRowsPerWarp(unsigned long rows, unsigned maxRowsPerWarp, unsigned warpsPerSM) {
  static const int nSM = [] {
    int dev = 0, n = 1;
    if (cudaGetDevice(&dev) == cudaSuccess) cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev);
    return std::max(n, 1);
  }();
  const unsigned long target = static_cast<unsigned long>(warpsPerSM) * static_cast<unsigned long>(nSM);
  const unsigned long rpw = (rows + target - 1) / target;
  return static_cast<unsigned>(std::min<unsigned long>(maxRowsPerWarp, std::max(1ul, rpw)));
}

/*! \brief Calls f(std::integral_constant<int, nVar>) for the nVar that have a packed ILU layout
 *         (nVar*nVar lanes fit a warp), returns false for the others. */
template <class F>
inline bool DispatchPackedNVar(unsigned long nVar, F&& f) {
  switch (nVar) {
    case 1: f(std::integral_constant<int, 1>{}); return true;
    case 2: f(std::integral_constant<int, 2>{}); return true;
    case 3: f(std::integral_constant<int, 3>{}); return true;
    case 4: f(std::integral_constant<int, 4>{}); return true;
    case 5: f(std::integral_constant<int, 5>{}); return true;
    default: return false;
  }
}

/*!
 * \brief Make sure the device-side pointer slots (and their pinned host staging copy) exist.
 */
template <class T>
inline void AllocatePointerSlots(T**& d_slots, T**& h_slots, int n) {
  if (d_slots == nullptr) gpuErrChk(cudaMalloc(reinterpret_cast<void**>(&d_slots), n * sizeof(T*)));
  if (h_slots == nullptr) gpuErrChk(cudaMallocHost(reinterpret_cast<void**>(&h_slots), n * sizeof(T*)));
}

/*! \brief SU2_GPU_ILU_LEVELS=1 selects the level-scheduled triangular solves (one launch per level) instead of
 *         the sync-free ones. */
inline bool IluLevelsOnly() {
  const char* e = std::getenv("SU2_GPU_ILU_LEVELS");
  return e != nullptr && e[0] == '1';
}

/*! \brief Threads per block of the sync-free kernels. */
constexpr unsigned kSyncFreeThreads = 128;

/*! \brief The sync-free kernels need independent thread scheduling and the acquire/release loads (cc >= 7.0). */
inline bool DeviceSupportsSyncFree() {
  static const bool ok = [] {
    int dev = 0, major = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) return false;
    return major >= 7;
  }();
  return ok;
}

/*!
 * \brief Chunks of the level-ordered row table for the sync-free kernels: {first position, rows}, at most
 *        \p maxRows rows each, never spanning two levels.
 */
inline std::vector<uint2> BuildSyncFreeChunks(const std::vector<su2uint>& level_ptr, unsigned maxRows) {
  std::vector<uint2> chunks;
  for (size_t level = 0; level + 1 < level_ptr.size(); ++level) {
    for (auto pos = level_ptr[level]; pos < level_ptr[level + 1]; pos += maxRows) {
      chunks.push_back(make_uint2(pos, std::min<unsigned>(maxRows, level_ptr[level + 1] - pos)));
    }
  }
  return chunks;
}

/*!
 * \brief Blocks of a persistent sync-free launch. A warp that has claimed a chunk but waits for its neighbours
 *        occupies the GPU and polls memory, and polling hurts the warps that can work, so the launch has about
 *        kWarpsPerLevelChunk warps per chunk of an average level (the parallelism the dependencies offer), at least
 *        kMinWarps and at most what fits the GPU. SU2_GPU_ILU_SF_WARPS=n overrides the number of warps (tuning).
 */
template <int N, class K>
inline unsigned SyncFreeBlocks(K kernel, unsigned long nChunks, unsigned long nLevels) {
  /*--- Measured: the best is about 16 for nVar = 1 (32 rows per chunk) and 4 to 8 for the others. ---*/
  constexpr unsigned long kWarpsPerLevelChunk = N == 1 ? 16 : 6, kMinWarps = 32;
  int dev = 0, nSM = 1, perSM = 1;
  gpuErrChk(cudaGetDevice(&dev));
  gpuErrChk(cudaDeviceGetAttribute(&nSM, cudaDevAttrMultiProcessorCount, dev));
  gpuErrChk(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&perSM, kernel, kSyncFreeThreads, 0));
  const unsigned long maxBlocks = static_cast<unsigned long>(std::max(nSM, 1)) * std::max(perSM, 1);
  const unsigned wpb = kSyncFreeThreads / 32;
  const unsigned long perLevel = (nChunks + std::max(nLevels, 1ul) - 1) / std::max(nLevels, 1ul);
  unsigned long factor = kWarpsPerLevelChunk;
  if (const char* e = std::getenv("SU2_GPU_ILU_SF_FACTOR")) factor = std::max(1l, std::atol(e));
  unsigned long warps = std::max(kMinWarps, factor * perLevel);
  if (const char* e = std::getenv("SU2_GPU_ILU_SF_WARPS")) warps = std::max(1l, std::atol(e));
  warps = std::min<unsigned long>(warps, nChunks);
  return static_cast<unsigned>(std::min<unsigned long>(maxBlocks, std::max<unsigned long>(1, (warps + wpb - 1) / wpb)));
}

/*!
 * \brief Launches the packed level-scheduled forward and backward solve (one launch per level, increasing and
 *        decreasing), the reference of the sync-free solve. \p slots = {vec, prod}, see ComputeILUPreconditionerGPU.
 */
template <class ScalarType, int N>
void LaunchIluLevelsPacked(cudaStream_t stream, const std::vector<su2uint>& level_ptr, const uint4* rec_l,
                           const uint4* rec_u, DeviceLDU<ScalarType> M, ScalarType* const* slots,
                           unsigned long nRows) {
  const auto nLevels = level_ptr.size() - 1;
  for (auto level = 0ul; level < nLevels; ++level) {
    const auto begin = level_ptr[level];
    const auto size = level_ptr[level + 1] - begin;
    if (size == 0) continue;
    const unsigned rowsPerWarp = PackedRowsPerWarp(size, 32 / (N * N), 1);
    const unsigned wpb = PackedWarpsPerBlock(size, rowsPerWarp);
    const unsigned long warps = (size + rowsPerWarp - 1) / rowsPerWarp;
    IluForwardPackedKernel<ScalarType, N><<<static_cast<unsigned>((warps + wpb - 1) / wpb), 32 * wpb, 0, stream>>>(
        rec_l, begin, size, M, slots, rowsPerWarp);
  }
  for (auto level = nLevels; level > 0;) {
    --level;
    const auto begin = level_ptr[level];
    const auto size = level_ptr[level + 1] - begin;
    if (size == 0) continue;
    const unsigned rowsPerWarp = PackedRowsPerWarp(size, 32 / (N * N), 1);
    const unsigned wpb = PackedWarpsPerBlock(size, rowsPerWarp);
    const unsigned long warps = (size + rowsPerWarp - 1) / rowsPerWarp;
    IluBackwardPackedKernel<ScalarType, N><<<static_cast<unsigned>((warps + wpb - 1) / wpb), 32 * wpb, 0, stream>>>(
        rec_u, begin, size, nRows, M, slots + 1, rowsPerWarp);
  }
}

/*!
 * \brief Launches the sync-free forward and backward solve: fill of tmp (and the tickets), forward solve vec -> tmp,
 *        fill of prod, backward solve tmp -> prod; one persistent launch per direction. \p slots = {vec, prod}.
 */
template <class ScalarType, int N>
void LaunchIluSyncFree(cudaStream_t stream, const uint4* rec_l, const uint4* rec_u, const uint2* chunks,
                       unsigned nChunks, unsigned nLevels, DeviceLDU<ScalarType> M, ScalarType* const* slots,
                       unsigned long nRows, ScalarType* tmp, unsigned* tickets) {
  int dev = 0, nSM = 1;
  gpuErrChk(cudaGetDevice(&dev));
  gpuErrChk(cudaDeviceGetAttribute(&nSM, cudaDevAttrMultiProcessorCount, dev));
  const unsigned long n = nRows * N;
  const unsigned fillBlocks = static_cast<unsigned>(std::min<unsigned long>((n + 255) / 256, 16ul * std::max(nSM, 1)));

  /*--- The two fills (tmp, then prod behind the device-side slot) are the same kernel, prod is found through the slots. ---*/
  IluSyncFreeFillKernel<ScalarType><<<fillBlocks, 256, 0, stream>>>(nullptr, 0, tmp, n, tickets);
  const auto fwd = IluForwardSyncFreeKernel<ScalarType, N>;
  const auto bwd = IluBackwardSyncFreeKernel<ScalarType, N>;
  fwd<<<SyncFreeBlocks<N>(fwd, nChunks, nLevels), kSyncFreeThreads, 0, stream>>>(rec_l, chunks, nChunks, M, slots, tmp, tickets);
  IluSyncFreeFillKernel<ScalarType><<<fillBlocks, 256, 0, stream>>>(slots, 1, nullptr, n, nullptr);
  bwd<<<SyncFreeBlocks<N>(bwd, nChunks, nLevels), kSyncFreeThreads, 0, stream>>>(rec_u, chunks, nChunks, nRows, M, slots, tmp,
                                                                     tickets);
}

/*!
 * \brief Launches the Jacobi-iterated forward and backward solve, \p sweeps sweeps of each (2*sweeps + 1 launches, see
 *        IluJacobiSweepKernel for the buffer scheme). \p slots = {vec, prod}; \p bufA and \p bufB are two work vectors
 *        of nRows * nVar values.
 */
template <class ScalarType, int N>
void LaunchIluJacobi(cudaStream_t stream, DeviceLDU<ScalarType> M, ScalarType* const* slots, ScalarType* bufA,
                     ScalarType* bufB, unsigned long nRows, unsigned sweeps) {
  constexpr unsigned rowsPerWarp = 32 / (N * N), warpsPerBlock = 4;
  const unsigned long warps = (nRows + rowsPerWarp - 1) / rowsPerWarp;
  const unsigned blocks = static_cast<unsigned>((warps + warpsPerBlock - 1) / warpsPerBlock);
  if (blocks == 0) return;

  /*--- Forward: y(1) = b - L b in A, then A <-> B; y ends in A for odd, in B for even sweeps. ---*/
  for (unsigned s = 1; s <= sweeps; ++s) {
    const int in = s == 1 ? kJacobiVec : (s % 2 == 0 ? kJacobiA : kJacobiB);
    const int out = s % 2 == 1 ? kJacobiA : kJacobiB;
    IluJacobiSweepKernel<ScalarType, N, false><<<blocks, 32 * warpsPerBlock, 0, stream>>>(
        nRows, M, slots, bufA, bufB, kJacobiVec, in, out, false);
  }

  /*--- Backward: x(0) = D^-1 y, then the sweeps; step t writes prod when sweeps - t is even, else the free work vector. ---*/
  const int y = sweeps % 2 == 1 ? kJacobiA : kJacobiB;
  const int w = sweeps % 2 == 1 ? kJacobiB : kJacobiA;
  for (unsigned t = 0; t <= sweeps; ++t) {
    const int out = (sweeps - t) % 2 == 0 ? kJacobiProd : w;
    const int in = (sweeps - t) % 2 == 0 ? w : kJacobiProd;  // the destination of step t - 1 (unused at t = 0)
    IluJacobiSweepKernel<ScalarType, N, true><<<blocks, 32 * warpsPerBlock, 0, stream>>>(
        nRows, M, slots, bufA, bufB, y, in, out, t == 0);
  }
}

}  // namespace

template <class ScalarType>
void CSysMatrix<ScalarType>::ComputeJacobiPreconditionerGPU(const CSysVector<ScalarType>& vec,
                                                            CSysVector<ScalarType>& prod, CGeometry* geometry,
                                                            const CConfig* config) const {
  SU2_ZONE_SCOPED

  if (d_invM == nullptr) {
    SU2_MPI::Error("CUDA Jacobi preconditioner used before BuildJacobiPreconditionerGPU.", CURRENT_FUNCTION);
  }

  constexpr unsigned long targetThreadsPerBlock = 128;
  const auto rowsPerBlock = std::max<unsigned long>(1, targetThreadsPerBlock / nVar);
  const auto threadsPerBlock = static_cast<unsigned>(rowsPerBlock * nVar);
  const auto blocks = static_cast<unsigned>((nPointDomain + rowsPerBlock - 1) / rowsPerBlock);
  ApplyJacobiPreconditionerKernel<<<blocks, threadsPerBlock>>>(d_invM, vec.GetDevicePointer(), prod.GetDevicePointer(),
                                                               nPointDomain, nVar);
  gpuErrChk(cudaGetLastError());
  if (CSysMatrixComms::ExchangesGPU(geometry)) gpuErrChk(cudaStreamSynchronize(nullptr));

  /*--- MPI Parallelization, device-side halo exchange (no-op without neighbours). ---*/
  CSysMatrixComms::InitiateGPU(prod, geometry, config);
  CSysMatrixComms::CompleteGPU(prod, geometry, config);
}

template <class ScalarType>
void CSysMatrix<ScalarType>::QuantizeDiagonalBlocksGPU() {
  SU2_ZONE_SCOPED

  if (nPointDomain == 0) return;

  /*--- The matrix is expected to be on the device already, it is uploaded once per solve by
   * CSysMatrixVectorProduct, which is created before the preconditioner is built. ---*/
  constexpr unsigned long targetThreadsPerBlock = 128;
  const auto rowsPerBlock = std::max<unsigned long>(1, targetThreadsPerBlock / nVar);
  const auto threadsPerBlock = static_cast<unsigned>(rowsPerBlock * nVar);
  const auto blocks = static_cast<unsigned>((nPointDomain + rowsPerBlock - 1) / rowsPerBlock);
  QuantizeDiagonalBlocksKernel<ScalarType>
      <<<blocks, threadsPerBlock>>>(nPointDomain, nVar, gpu.d, d_q_scale.d, d_q_blocks.d);
  /*--- Sync so the zone above actually times the kernel, not just the (async) launch call. ---*/
  gpuErrChk(cudaStreamSynchronize(nullptr));
  gpuErrChk(cudaGetLastError());
}

template <class ScalarType>
void CSysMatrix<ScalarType>::BuildJacobiPreconditionerGPU() {
  SU2_ZONE_SCOPED

  if (d_invM == nullptr) {
    SU2_MPI::Error("CUDA Jacobi preconditioner used without device storage.", CURRENT_FUNCTION);
  }
  if (nPointDomain == 0) return;

  /*--- The matrix is expected to be on the device already, it is uploaded once per solve by
   * CSysMatrixVectorProduct, which is created before the preconditioner is built. ---*/
  const auto blockSize = static_cast<unsigned>(nVar * nVar);
  InvertDiagonalBlocksKernel<ScalarType><<<static_cast<unsigned>(nPointDomain), blockSize,
                                           2 * blockSize * sizeof(ScalarType)>>>(nPointDomain, nVar, gpu.d, d_invM);
  /*--- Sync so the zone above actually times the kernel, not just the (async) launch call. ---*/
  gpuErrChk(cudaStreamSynchronize(nullptr));
  gpuErrChk(cudaGetLastError());
}

template <class ScalarType>
void CSysMatrix<ScalarType>::BuildILUPreconditionerGPU() {
  SU2_ZONE_SCOPED

  if (gpu_ilu.d == nullptr) {
    SU2_MPI::Error("CUDA ILU preconditioner used without device storage.", CURRENT_FUNCTION);
  }
  if (nPointDomain == 0) return;

  /*--- The matrix is expected to be on the device already, it is uploaded once per solve by
   * CSysMatrixVectorProduct, which is created before the preconditioner is built. ---*/
  const DeviceLDU<ScalarType> A{gpu.d,         gpu.l,         gpu.u,        gpu.row_ptr_l,
                                gpu.col_ind_l, gpu.row_ptr_u, gpu.col_ind_u};
  const DeviceLDU<ScalarType> M{gpu_ilu.d,         gpu_ilu.l,         gpu_ilu.u,        gpu_ilu.row_ptr_l,
                                gpu_ilu.col_ind_l, gpu_ilu.row_ptr_u, gpu_ilu.col_ind_u};

  const auto blockSize = static_cast<unsigned>(nVar * nVar);
  const auto shared = 2 * blockSize * sizeof(ScalarType);

  /*--- The legacy default stream cannot be captured, so the graph lives on its own stream,
   * created once. Every launch below is followed by a sync back to the host, so this does not
   * change execution order relative to the rest of the (single-stream) solver. ---*/
  if (aux_stream == nullptr) gpuErrChk(cudaStreamCreate(&aux_stream));

  /*--- Launch the factorization of rows[begin, begin+size) of an index table: the packed kernel (a
   * group of nVar*nVar lanes per row, several rows per block) where nVar allows it, otherwise or with
   * SU2_GPU_ILU_LEGACY=1 the old one-block-per-row kernel. Both do the same arithmetic. ---*/
  const bool legacy = IluLegacyKernels();
  const IluPermMaps maps{d_ilu_map_l, d_ilu_map_u, d_ilu_perm};
  auto launchFactor = [&](const su2uint* idx, unsigned long begin, unsigned long size) {
    if (!legacy && DispatchPackedNVar(nVar, [&](auto nv) {
          constexpr int N = decltype(nv)::value;
          const unsigned rowsPerWarp = PackedRowsPerWarp(size, 32 / (N * N), 4);
          const unsigned wpb = PackedWarpsPerBlock(size, rowsPerWarp);
          const unsigned long warps = (size + rowsPerWarp - 1) / rowsPerWarp;
          const unsigned blocks = static_cast<unsigned>((warps + wpb - 1) / wpb);
          if (ilu_rcm) {
            IluFactorColorPackedKernel<ScalarType, N, true>
                <<<blocks, 32 * wpb, 0, aux_stream>>>(idx, begin, size, nPointDomain, A, M, rowsPerWarp, maps);
          } else {
            IluFactorColorPackedKernel<ScalarType, N, false>
                <<<blocks, 32 * wpb, 0, aux_stream>>>(idx, begin, size, nPointDomain, A, M, rowsPerWarp, maps);
          }
        })) {
      return;
    }
    if (ilu_rcm) {
      IluFactorColorKernel<ScalarType, true>
          <<<size, blockSize, shared, aux_stream>>>(idx, begin, size, nPointDomain, nVar, A, M, maps);
    } else {
      IluFactorColorKernel<ScalarType, false>
          <<<size, blockSize, shared, aux_stream>>>(idx, begin, size, nPointDomain, nVar, A, M, maps);
    }
  };

  /*--- LINEAR_SOLVER_ILU_GPU_FACTOR= EXACT: one pass over the levels of the dependency graph, in a graph that is
   * captured once. A row is factorized after the rows it depends on, exactly as the CPU does, so the result does not
   * depend on the previous factors. ---*/
  if (ilu_exact && ilu_can_refine) {
    if (ilu_build_graph_exec == nullptr) {
      cudaGraph_t graph;
      gpuErrChk(cudaStreamBeginCapture(aux_stream, cudaStreamCaptureModeThreadLocal));
      for (auto level = 0ul; level + 1 < precond_level_ptr.size(); ++level) {
        const auto begin = precond_level_ptr[level];
        const auto size = precond_level_ptr[level + 1] - begin;
        if (size == 0) continue;
        launchFactor(d_precond_level_idx, begin, size);
      }
      gpuErrChk(cudaStreamEndCapture(aux_stream, &graph));
      gpuErrChk(cudaGraphInstantiate(&ilu_build_graph_exec, graph, nullptr, nullptr, 0));
      gpuErrChk(cudaGraphDestroy(graph));
    }
    gpuErrChk(cudaGraphLaunch(ilu_build_graph_exec, aux_stream));
    gpuErrChk(cudaStreamSynchronize(aux_stream));
    gpuErrChk(cudaGetLastError());
    return;
  }

  /*--- Once the matrix is transposed the factors cannot be refined, see ilu_can_refine, so
   * launch by levels instead of colors to eliminate the dependence on previous factors. ---*/
  if (!ilu_can_refine) {
    for (auto level = 0ul; level + 1 < precond_level_ptr.size(); ++level) {
      const auto begin = precond_level_ptr[level];
      const auto size = precond_level_ptr[level + 1] - begin;
      if (size == 0) continue;
      launchFactor(d_precond_level_idx, begin, size);
    }
    gpuErrChk(cudaStreamSynchronize(aux_stream));
    gpuErrChk(cudaGetLastError());
    return;
  }

  /*--- The launch sequence (ilu_gpu_sweeps passes over all colors) is identical on every call:
   * the grid and block sizes only depend on the (fixed) sparsity pattern/coloring and the device
   * pointers are fixed members, allocated once. Capture it into a CUDA graph the first time and
   * replay that from then on, which removes the per-launch host-side overhead without touching
   * the parallelization of any individual kernel (unlike a persistent cooperative-groups kernel,
   * this does not cap per-color parallelism to an occupancy-resident block count). See
   * IluFactorColorKernel for why several sweeps over the colors are needed. Note that factors
   * are not reset between calls to BuildILUPreconditionerGPU, so with LINEAR_SOLVER_ILU_GPU_SWEEPS
   * set low (even 1), each call refines the previous one's result rather than reconverging from
   * scratch, relying on the matrix changing little between outer/pseudo-time iterations. ---*/
  if (ilu_build_graph_exec == nullptr) {
    cudaGraph_t graph;
    gpuErrChk(cudaStreamBeginCapture(aux_stream, cudaStreamCaptureModeThreadLocal));

    for (unsigned short sweep = 0; sweep < ilu_gpu_sweeps; ++sweep) {
      for (auto color = 0ul; color + 1 < ilu_color_ptr.size(); ++color) {
        const auto begin = ilu_color_ptr[color];
        const auto size = ilu_color_ptr[color + 1] - begin;
        if (size == 0) continue;
        launchFactor(d_ilu_color_idx, begin, size);
      }
    }

    gpuErrChk(cudaStreamEndCapture(aux_stream, &graph));
    gpuErrChk(cudaGraphInstantiate(&ilu_build_graph_exec, graph, nullptr, nullptr, 0));
    gpuErrChk(cudaGraphDestroy(graph));
  }

  gpuErrChk(cudaGraphLaunch(ilu_build_graph_exec, aux_stream));
  gpuErrChk(cudaStreamSynchronize(aux_stream));
  gpuErrChk(cudaGetLastError());
}

template <class ScalarType>
void CSysMatrix<ScalarType>::ComputeILUPreconditionerGPU(const CSysVector<ScalarType>& vec,
                                                         CSysVector<ScalarType>& prod, CGeometry* geometry,
                                                         const CConfig* config) const {
  SU2_ZONE_SCOPED

  if (gpu_ilu.d == nullptr) {
    SU2_MPI::Error("CUDA ILU preconditioner used before BuildILUPreconditionerGPU.", CURRENT_FUNCTION);
  }
  if (nPointDomain == 0) return;

  const DeviceLDU<ScalarType> M{gpu_ilu.d,         gpu_ilu.l,         gpu_ilu.u,        gpu_ilu.row_ptr_l,
                                gpu_ilu.col_ind_l, gpu_ilu.row_ptr_u, gpu_ilu.col_ind_u};

  auto* d_vec = vec.GetDevicePointer();
  auto* d_prod = prod.GetDevicePointer();

  const auto nLevels = precond_level_ptr.size() - 1;

  /*--- One thread per block entry, like the factorization kernel: spreads each row's neighbor
   * dot products over nVar*nVar threads instead of doing them serially in nVar threads, without
   * changing the number of blocks (still one per row), so this does not trade away SM coverage
   * the way batching several rows into a block did. ---*/
  const auto threads = static_cast<unsigned>(nVar * nVar);
  const auto sharedForward = threads * sizeof(ScalarType);
  const auto sharedBackward = (threads + nVar) * sizeof(ScalarType);

  if (aux_stream == nullptr) gpuErrChk(cudaStreamCreate(&aux_stream));
  AllocatePointerSlots(d_precond_ptrs, h_precond_ptrs, 3);

  /*--- With the reordered ILU the solves work on two vectors of their own (in the new order), behind a fixed slot. ---*/
  ScalarType** solveSlots = d_precond_ptrs;
  if (ilu_rcm) {
    if (d_ilu_pvec == nullptr) {
      d_ilu_pvec = GPUMemoryAllocation::gpu_alloc<ScalarType>(2 * nPointDomain * nVar * sizeof(ScalarType));
      gpuErrChk(cudaMalloc(reinterpret_cast<void**>(&d_ilu_pslots), 2 * sizeof(ScalarType*)));
      ScalarType* ptrs[2] = {d_ilu_pvec, d_ilu_pvec + nPointDomain * nVar};
      gpuErrChk(cudaMemcpy(d_ilu_pslots, ptrs, sizeof(ptrs), cudaMemcpyHostToDevice));
    }
    solveSlots = d_ilu_pslots;
  }

  /*--- Same idea as BuildILUPreconditionerGPU: the launch sequence only depends on the (fixed)
   * level structure, plus the vec/prod device pointers. Unlike the build graph those pointers do
   * change: flexible FGMRES applies the preconditioner as precond(V[i], Z[i]), so they walk the
   * Krylov basis and differ on every call. Re-capturing on every change costs far more than the
   * graph saves (thousands of kernel launches per capture), so the graph is captured once and the
   * kernels read the vectors through a small device-side slot (d_precond_ptrs[0:2] = {vec, prod}),
   * which is rewritten on the stream right before each launch. ---*/
  if (precond_fwd_graph_exec == nullptr) {
    SU2_ZONE_SCOPED_N("ILU graph capture")

    const bool legacy = IluLegacyKernels();
    const bool jacobi = config->GetIluOptions().GPUTrisolve == ILU_GPU_TRISOLVE::JACOBI;
    const unsigned jacobiSweeps = config->GetIluOptions().GPUTrisolveSweeps;
    if (jacobi && (legacy || nVar > 5)) {
      SU2_MPI::Error("LINEAR_SOLVER_ILU_GPU_TRISOLVE= JACOBI needs the packed ILU kernels (at most 5 variables per point,\n"
                     "SU2_GPU_ILU_LEGACY unset).", CURRENT_FUNCTION);
    }
    if (!legacy && !jacobi && d_precond_rec_l == nullptr) {
      const size_t n = precond_level_ptr.back();
      d_precond_rec_l = GPUMemoryAllocation::gpu_alloc<su2uint>(4 * n * sizeof(su2uint));
      d_precond_rec_u = GPUMemoryAllocation::gpu_alloc<su2uint>(4 * n * sizeof(su2uint));
      const unsigned blocks = static_cast<unsigned>((n + 127) / 128);
      if (n > 0) {
        BuildLevelRecordsKernel<<<blocks, 128, 0, aux_stream>>>(d_precond_level_idx, n, M.row_ptr_l,
                                                                 reinterpret_cast<uint4*>(d_precond_rec_l));
        BuildLevelRecordsKernel<<<blocks, 128, 0, aux_stream>>>(d_precond_level_idx, n, M.row_ptr_u,
                                                                 reinterpret_cast<uint4*>(d_precond_rec_u));
      }
      gpuErrChk(cudaStreamSynchronize(aux_stream));
    }
    /*--- Device buffers of the sync-free solve, allocated outside of the capture. ---*/
    const bool syncFree = !legacy && !jacobi && !IluLevelsOnly() && nVar <= 5 && DeviceSupportsSyncFree();
    /*--- The Jacobi sweeps need the two work vectors, in one buffer (d_ilu_tmp is not used otherwise in this mode). ---*/
    if (jacobi && d_ilu_tmp == nullptr) {
      d_ilu_tmp = GPUMemoryAllocation::gpu_alloc<ScalarType>(2 * nPointDomain * nVar * sizeof(ScalarType));
    }
    if (syncFree && d_ilu_tickets == nullptr) {
      const auto chunks = BuildSyncFreeChunks(precond_level_ptr, static_cast<unsigned>(32 / (nVar * nVar)));
      ilu_n_chunks = chunks.size();
      d_ilu_chunks = GPUMemoryAllocation::gpu_alloc_cpy<su2uint>(reinterpret_cast<const su2uint*>(chunks.data()),
                                                                 chunks.size() * sizeof(uint2));
      d_ilu_tickets = GPUMemoryAllocation::gpu_alloc<unsigned, true>(4 * sizeof(unsigned));
      d_ilu_tmp = GPUMemoryAllocation::gpu_alloc<ScalarType>(nPointDomain * nVar * sizeof(ScalarType));
    }
    cudaGraph_t graph;
    gpuErrChk(cudaStreamBeginCapture(aux_stream, cudaStreamCaptureModeThreadLocal));

    const unsigned permBlocks = static_cast<unsigned>(std::min<unsigned long>((nPointDomain * nVar + 255) / 256, 65535ul));
    if (ilu_rcm) {
      IluGatherKernel<ScalarType><<<permBlocks, 256, 0, aux_stream>>>(nPointDomain, static_cast<unsigned>(nVar),
                                                                      d_ilu_perm, d_precond_ptrs, d_ilu_pvec);
    }

    /*--- Triangular solves, (L+I).prod = vec then U.prod = prod. The packed kernels do the same
     * arithmetic as the old ones (IluForwardKernel / IluBackwardKernel), which are used for nVar > 5 and
     * with SU2_GPU_ILU_LEGACY=1. Of the packed ones the default is the sync-free pair (one launch per
     * direction, see IluForwardSyncFreeKernel), SU2_GPU_ILU_LEVELS=1 selects the level-scheduled pair (one
     * exact pass over the levels in each direction, see IluForwardPackedKernel). ---*/
    const bool packed = !legacy && DispatchPackedNVar(nVar, [&](auto nv) {
      constexpr int N = decltype(nv)::value;
      if (jacobi) {
        LaunchIluJacobi<ScalarType, N>(aux_stream, M, solveSlots, d_ilu_tmp, d_ilu_tmp + nPointDomain * nVar,
                                       nPointDomain, jacobiSweeps);
      } else if (syncFree) {
        LaunchIluSyncFree<ScalarType, N>(aux_stream, reinterpret_cast<const uint4*>(d_precond_rec_l),
                                         reinterpret_cast<const uint4*>(d_precond_rec_u),
                                         reinterpret_cast<const uint2*>(d_ilu_chunks),
                                         static_cast<unsigned>(ilu_n_chunks), static_cast<unsigned>(nLevels), M,
                                         solveSlots, nPointDomain,
                                         d_ilu_tmp, d_ilu_tickets);
      } else {
        LaunchIluLevelsPacked<ScalarType, N>(aux_stream, precond_level_ptr,
                                             reinterpret_cast<const uint4*>(d_precond_rec_l),
                                             reinterpret_cast<const uint4*>(d_precond_rec_u), M, solveSlots,
                                             nPointDomain);
      }
    });

    if (!packed) {
      for (auto level = 0ul; level < nLevels; ++level) {
        const auto begin = precond_level_ptr[level];
        const auto size = precond_level_ptr[level + 1] - begin;
        if (size == 0) continue;
        IluForwardKernel<ScalarType>
            <<<size, threads, sharedForward, aux_stream>>>(d_precond_level_idx, begin, size, nVar, M, solveSlots);
      }
      for (auto level = nLevels; level > 0;) {
        --level;
        const auto begin = precond_level_ptr[level];
        const auto size = precond_level_ptr[level + 1] - begin;
        if (size == 0) continue;
        IluBackwardKernel<ScalarType><<<size, threads, sharedBackward, aux_stream>>>(
            d_precond_level_idx, begin, size, nPointDomain, nVar, M, solveSlots + 1);
      }
    }

    if (ilu_rcm) {
      IluScatterKernel<ScalarType><<<permBlocks, 256, 0, aux_stream>>>(
          nPointDomain, static_cast<unsigned>(nVar), d_ilu_perm, d_ilu_pvec + nPointDomain * nVar, d_precond_ptrs);
    }

    gpuErrChk(cudaStreamEndCapture(aux_stream, &graph));
    gpuErrChk(cudaGraphInstantiate(&precond_fwd_graph_exec, graph, nullptr, nullptr, 0));
    gpuErrChk(cudaGraphDestroy(graph));
  }

  /*--- Point the graph at the current vectors, ordered before it on the same stream. The source of the copy is
   * pageable host memory (a local), which the driver stages before the call returns, so nothing of the host is
   * referenced after it and the stream does not have to be synchronized. The graph is launched into the default
   * stream, where the vector kernels and the matrix-vector product are: the work of the solver is then ordered
   * without any dependency between two streams (which costs about 25 us each time on the device). ---*/
  ScalarType* ptrs[2] = {const_cast<ScalarType*>(d_vec), d_prod};
  gpuErrChk(cudaMemcpyAsync(d_precond_ptrs, ptrs, sizeof(ptrs), cudaMemcpyHostToDevice, nullptr));
  gpuErrChk(cudaGraphLaunch(precond_fwd_graph_exec, nullptr));
  gpuErrChk(cudaGetLastError());
  /*--- Nobody on the host consumes the result: later device work is ordered after it. Only the exchange of the
   * halo below (with neighbours) needs it to be complete on the host side. ---*/
  if (CSysMatrixComms::ExchangesGPU(geometry)) gpuErrChk(cudaStreamSynchronize(nullptr));

  /*--- MPI Parallelization, the work on aux_stream is complete (synchronized above). ---*/
  CSysMatrixComms::InitiateGPU(prod, geometry, config);
  CSysMatrixComms::CompleteGPU(prod, geometry, config);
}

/*!
 * \brief Exact forward substitution for the rows of one level, x* = D^{-1}.(b-Lx*)
 * \note See notes in IluForwardKernel for more details.
 */
template <class ScalarType, class QuantType, class QuantScaleType, bool Quantized>
__global__ void LU_SGS_ForwardKernel(const su2uint* __restrict__ level_idx, unsigned long level_begin,
                                     unsigned long level_size, unsigned long nVar, DeviceLDU<ScalarType> M,
                                     const QuantType* __restrict__ q_l, const QuantScaleType* __restrict__ q_scale_l,
                                     const ScalarType* __restrict__ invD, ScalarType* const* io) {
  if (blockIdx.x >= level_size) return;

  const ScalarType* __restrict__ vec = io[0];  // io = {vec, prod}, see IluForwardKernel
  ScalarType* __restrict__ prod = io[1];

  const unsigned long iRow = level_idx[level_begin + blockIdx.x];
  const auto blockSize = nVar * nVar;
  const unsigned long tid = threadIdx.x;
  const auto iVar = tid / nVar, jVar = tid % nVar;

  extern __shared__ __align__(sizeof(double)) char smem[];
  auto* partial = reinterpret_cast<ScalarType*>(smem); // serves nVar * nVar threads
  auto* aux = partial + blockSize; // skip nVar * nVar threads, serves nVar threads

  // Compute L.x*
  if constexpr (Quantized) {
    partial[tid] = QuantizedDeviceSparseBlockMatVec(iRow, iVar, jVar, nVar, M.row_ptr_l, M.col_ind_l, q_l, q_scale_l, prod);
  } else {
    partial[tid] = DeviceSparseBlockMatVec(iRow, iVar, jVar, nVar, M.row_ptr_l, M.col_ind_l, M.l, prod);
  }
  __syncthreads();

  // Compute y = b - L.x*
  if (jVar == 0) aux[iVar] = vec[iRow * nVar + iVar] - DeviceReduceBlockRow(partial, iVar, nVar);
  __syncthreads();

  // Compute x* - D^{-1}.y
  ScalarType out = DeviceDenseBlockMatVec(invD + iRow * blockSize, aux, partial, tid, iVar, jVar, nVar);
  if (jVar == 0) prod[iRow * nVar + iVar] = out;
}


/*!
 * \brief Exact backward substitution for the rows of one level, x* = D^{-1}.(D.x* - U.x) = x* - D^{-1}.U.x
 * \note See notes in IluBackwardKernel for more details
 */
template <class ScalarType, class QuantType, class QuantScaleType, bool Quantized>
__global__ void LU_SGS_BackwardKernel(const su2uint* __restrict__ level_idx, unsigned long level_begin,
                                     unsigned long level_size, unsigned long nRows, unsigned long nVar,
                                     DeviceLDU<ScalarType> M, const QuantType* __restrict__ q_u,
                                     const QuantScaleType* __restrict__ q_scale_u, const ScalarType* __restrict__ invD,
                                     ScalarType* const* io) {
  if (blockIdx.x >= level_size) return;

  ScalarType* __restrict__ prod = io[0];  // device-side slot, see IluForwardKernel

  const unsigned long iRow = level_idx[level_begin + blockIdx.x];
  const auto blockSize = nVar * nVar;
  const unsigned long tid = threadIdx.x;
  const auto iVar = tid / nVar, jVar = tid % nVar;

  extern __shared__ __align__(sizeof(double)) char smem[];
  auto* partial = reinterpret_cast<ScalarType*>(smem); // serves nVar * nVar threads
  auto* aux = partial + blockSize; // skip nVar * nVar threads, serves nVar threads

  // Compute U.x, over all columns (halos included, no nRows cutoff) like the host UpperProduct, which
  // reads the halo values received in the forward sweep exchange.
  if constexpr (Quantized) {
    partial[tid] = QuantizedDeviceSparseBlockMatVec(iRow, iVar, jVar, nVar, M.row_ptr_u, M.col_ind_u, q_u, q_scale_u, prod);
  } else {
    partial[tid] = DeviceSparseBlockMatVec(iRow, iVar, jVar, nVar, M.row_ptr_u, M.col_ind_u, M.u, prod);
  }
  __syncthreads();


  if (jVar == 0) aux[iVar] = DeviceReduceBlockRow(partial, iVar, nVar);
  __syncthreads();

  // Compute x* - D^{-1}.(U.x)
  ScalarType correction = DeviceDenseBlockMatVec(invD + iRow * blockSize, aux, partial, tid, iVar, jVar, nVar);
  if (jVar == 0) prod[iRow * nVar + iVar] -= correction;

}

/*!
 * \brief Pre-calculates the inverse of the diagonal matrix D, same as for the Jacobi preconditioner
 */
template <class ScalarType>
void CSysMatrix<ScalarType>::BuildLU_SGSPreconditionerGPU() {
  SU2_ZONE_SCOPED
  if (d_invM == nullptr) {
    SU2_MPI::Error("CUDA LU-SGS preconditioner used without device storage.", CURRENT_FUNCTION);
  }
  if (nPointDomain == 0) return;

  /*--- The matrix is expected to be on the device already, it is uploaded once per solve by
   * CSysMatrixVectorProduct, which is created before the preconditioner is built. ---*/
  const auto blockSize = static_cast<unsigned>(nVar * nVar);
  InvertDiagonalBlocksKernel<ScalarType><<<static_cast<unsigned>(nPointDomain), blockSize,
                                           2 * blockSize * sizeof(ScalarType)>>>(nPointDomain, nVar, gpu.d, d_invM);
  /*--- Sync so the zone above actually times the kernel, not just the (async) launch call. ---*/
  gpuErrChk(cudaStreamSynchronize(nullptr));
  gpuErrChk(cudaGetLastError());
}

/*!
 * \brief Compute the LU-SGS preconditioner forward pass
 */
template <class ScalarType>
void CSysMatrix<ScalarType>::ComputeLU_SGSForwardGPU(const CSysVector<ScalarType>& vec,
                                                     CSysVector<ScalarType>& prod, CGeometry* geometry,
                                                     const CConfig* config) const {
  SU2_ZONE_SCOPED

  if (d_invM == nullptr) {
    SU2_MPI::Error("CUDA LU-SGS preconditioner used without device storage.", CURRENT_FUNCTION);
  }
  if (nPointDomain == 0) return;

  const DeviceLDU<ScalarType> M{gpu.d,         gpu.l,         gpu.u,        gpu.row_ptr_l,
                                gpu.col_ind_l, gpu.row_ptr_u, gpu.col_ind_u};

  auto* d_vec = vec.GetDevicePointer();
  auto* d_prod = prod.GetDevicePointer();

  /*--- One thread per block entry, as done in ILU preconditioner ---*/
  const auto threads = static_cast<unsigned>(nVar * nVar);
  const auto sharedForward = (threads + nVar) * sizeof(ScalarType);

  if (aux_stream == nullptr) gpuErrChk(cudaStreamCreate(&aux_stream));
  AllocatePointerSlots(d_precond_ptrs, h_precond_ptrs, 3);

  /*--- First part of the symmetric iteration: (D+L).x* = b. Captured once, the vectors are read
   * through the device-side slot d_precond_ptrs[0:2] = {vec, prod}, see ComputeILUPreconditionerGPU. ---*/
  if (precond_fwd_graph_exec == nullptr) {
    SU2_ZONE_SCOPED_N("LU-SGS fwd graph capture")

    cudaGraph_t graph;
    gpuErrChk(cudaStreamBeginCapture(aux_stream, cudaStreamCaptureModeThreadLocal));

    const auto nLevels = precond_level_ptr.size() - 1;
    /*--- Forward substitution: compute x* = D^{-1}.(vec - L.x*). Whether the off-diagonal blocks
     * are quantized is fixed for the lifetime of the matrix (Initialize decides it from the
     * preconditioner type), so it selects the kernel instantiation here rather than being tested
     * by every thread: inside the kernel it is a compile-time constant and the unused branch is
     * not compiled at all. ---*/
    auto RecordSweep = [&](auto quantized) {
      for (auto level = 0ul; level < nLevels; ++level) {
        const auto begin = precond_level_ptr[level];
        const auto size = precond_level_ptr[level + 1] - begin;
        if (size == 0) continue;
        LU_SGS_ForwardKernel<ScalarType, QuantType, QuantScaleType, decltype(quantized)::value>
            <<<size, threads, sharedForward, aux_stream>>>(d_precond_level_idx, begin, size, nVar, M, d_q_blocks.l,
                                                           d_q_scale.l, d_invM, d_precond_ptrs);
      }
    };
    if (quantized_mode) {
      RecordSweep(std::true_type{});
    } else {
      RecordSweep(std::false_type{});
    }

    gpuErrChk(cudaStreamEndCapture(aux_stream, &graph));
    gpuErrChk(cudaGraphInstantiate(&precond_fwd_graph_exec, graph, nullptr, nullptr, 0));
    gpuErrChk(cudaGraphDestroy(graph));
  }

  ScalarType* ptrs[2] = {const_cast<ScalarType*>(d_vec), d_prod};
  gpuErrChk(cudaMemcpyAsync(d_precond_ptrs, ptrs, sizeof(ptrs), cudaMemcpyHostToDevice, nullptr));
  gpuErrChk(cudaGraphLaunch(precond_fwd_graph_exec, nullptr));
  gpuErrChk(cudaGetLastError());
  if (CSysMatrixComms::ExchangesGPU(geometry)) gpuErrChk(cudaStreamSynchronize(nullptr));

  /*--- MPI Parallelization, as in the host version the halo exchange follows the forward sweep. ---*/
  CSysMatrixComms::InitiateGPU(prod, geometry, config);
  CSysMatrixComms::CompleteGPU(prod, geometry, config);
}

/*!
 * \brief Compute the LU-SGS preconditioner forward pass
 */
template <class ScalarType>
void CSysMatrix<ScalarType>::ComputeLU_SGSBackwardGPU(CSysVector<ScalarType>& prod, CGeometry* geometry,
                                                      const CConfig* config) const {
  SU2_ZONE_SCOPED

  if (d_invM == nullptr) {
    SU2_MPI::Error("CUDA LU-SGS preconditioner used without device storage.", CURRENT_FUNCTION);
  }
  if (nPointDomain == 0) return;

  const DeviceLDU<ScalarType> M{gpu.d,         gpu.l,         gpu.u,        gpu.row_ptr_l,
                                gpu.col_ind_l, gpu.row_ptr_u, gpu.col_ind_u};

  auto* d_prod = prod.GetDevicePointer();

  /*--- One thread per block entry, as done in ILU preconditioner ---*/
  const auto threads = static_cast<unsigned>(nVar * nVar);
  const auto sharedBackward = (threads + nVar) * sizeof(ScalarType);

  if (aux_stream == nullptr) gpuErrChk(cudaStreamCreate(&aux_stream));
  AllocatePointerSlots(d_precond_ptrs, h_precond_ptrs, 3);

  /*--- Second part of the symmetric iteration: (D+U).x_(1) = D.x*. Captured once, prod is read
   * through the device-side slot d_precond_ptrs[2], see ComputeILUPreconditionerGPU. ---*/
  if (precond_bwd_graph_exec == nullptr) {
    SU2_ZONE_SCOPED_N("LU-SGS bwd graph capture")

    cudaGraph_t graph;
    gpuErrChk(cudaStreamBeginCapture(aux_stream, cudaStreamCaptureModeThreadLocal));

    const auto nLevels = precond_level_ptr.size() - 1;
    /*--- Backward substitution: compute x* = D^{-1}.(D.x* - U.x) = x* - D^{-1}.U.x. Quantization
     * selects the kernel instantiation, see the forward sweep. ---*/
    auto RecordSweep = [&](auto quantized) {
      for (auto level = nLevels; level > 0;) {
        --level;
        const auto begin = precond_level_ptr[level];
        const auto size = precond_level_ptr[level + 1] - begin;
        if (size == 0) continue;
        LU_SGS_BackwardKernel<ScalarType, QuantType, QuantScaleType, decltype(quantized)::value>
            <<<size, threads, sharedBackward, aux_stream>>>(d_precond_level_idx, begin, size, nPointDomain, nVar, M,
                                                            d_q_blocks.u, d_q_scale.u, d_invM, d_precond_ptrs + 2);
      }
    };
    if (quantized_mode) {
      RecordSweep(std::true_type{});
    } else {
      RecordSweep(std::false_type{});
    }

    gpuErrChk(cudaStreamEndCapture(aux_stream, &graph));
    gpuErrChk(cudaGraphInstantiate(&precond_bwd_graph_exec, graph, nullptr, nullptr, 0));
    gpuErrChk(cudaGraphDestroy(graph));
  }

  ScalarType* ptr = d_prod;
  gpuErrChk(cudaMemcpyAsync(d_precond_ptrs + 2, &ptr, sizeof(ptr), cudaMemcpyHostToDevice, nullptr));
  gpuErrChk(cudaGraphLaunch(precond_bwd_graph_exec, nullptr));
  gpuErrChk(cudaGetLastError());
  if (CSysMatrixComms::ExchangesGPU(geometry)) gpuErrChk(cudaStreamSynchronize(nullptr));

  /*--- MPI Parallelization, as in the host version the halo exchange follows the backward sweep. ---*/
  CSysMatrixComms::InitiateGPU(prod, geometry, config);
  CSysMatrixComms::CompleteGPU(prod, geometry, config);
}

template <class ScalarType>
void CSysMatrix<ScalarType>::HtDTransfer(bool trigger) const {
  SU2_ZONE_SCOPED
  if (!trigger) return;
  /*--- A matrix that was assembled on the device (and joined with the host contributions) is complete there. ---*/
  if (device_assembled) return;
  PinOffDiagonalHost();
  transfer_stats.upDiagonal += sizeof(ScalarType) * nPoint * nVar * nEqn;
  if (quantized_mode) {
    transfer_stats.upOffDiagonal += (sizeof(QuantScaleType) * nVar + sizeof(QuantType) * nVar * nEqn) *
                                    (mat.nnz_l + mat.nnz_u);
  } else {
    transfer_stats.upOffDiagonal += sizeof(ScalarType) * (mat.nnz_l + mat.nnz_u) * nVar * nEqn;
  }
  gpuErrChk(cudaMemcpy(gpu.d, mat.d, sizeof(ScalarType) * nPoint * nVar * nEqn, cudaMemcpyHostToDevice));
  if (quantized_mode) {
    /*--- No gpu.l/gpu.u to transfer (never allocated); mirror the host quantized off-diagonal
     * storage instead (the diagonal mirrors, d_q_scale.d/d_q_blocks.d, are not touched here at
     * all - QuantizeDiagonalBlocksGPU() populates them straight from gpu.d, just uploaded above,
     * with no host round trip). Issued as async copies on a dedicated stream so this transfer can
     * run concurrently with whatever the preconditioner's Build() launches next on the default
     * stream. ---*/
    if (aux_stream == nullptr) gpuErrChk(cudaStreamCreate(&aux_stream));
    if (htd_event == nullptr) gpuErrChk(cudaEventCreateWithFlags(&htd_event, cudaEventDisableTiming));
    gpuErrChk(cudaMemcpyAsync(d_q_scale.l, q_scale.l, sizeof(QuantScaleType) * mat.nnz_l * nVar, cudaMemcpyHostToDevice,
                              aux_stream));
    gpuErrChk(cudaMemcpyAsync(d_q_blocks.l, q_blocks.l, sizeof(QuantType) * mat.nnz_l * nVar * nEqn,
                              cudaMemcpyHostToDevice, aux_stream));
    gpuErrChk(cudaMemcpyAsync(d_q_scale.u, q_scale.u, sizeof(QuantScaleType) * mat.nnz_u * nVar, cudaMemcpyHostToDevice,
                              aux_stream));
    gpuErrChk(cudaMemcpyAsync(d_q_blocks.u, q_blocks.u, sizeof(QuantType) * mat.nnz_u * nVar * nEqn,
                              cudaMemcpyHostToDevice, aux_stream));
    gpuErrChk(cudaEventRecord(htd_event, aux_stream));
  } else {
    gpuErrChk(cudaMemcpy(gpu.l, mat.l, sizeof(ScalarType) * mat.nnz_l * nVar * nEqn, cudaMemcpyHostToDevice));
    gpuErrChk(cudaMemcpy(gpu.u, mat.u, sizeof(ScalarType) * mat.nnz_u * nVar * nEqn, cudaMemcpyHostToDevice));
  }
}

template <class ScalarType>
void CSysMatrix<ScalarType>::MatrixVectorProductGPU(const CSysVector<ScalarType>& vec, CSysVector<ScalarType>& prod,
                                                    CGeometry* geometry, const CConfig* config) const {
  SU2_ZONE_SCOPED

  ScalarType* d_vec = vec.GetDevicePointer();
  ScalarType* d_prod = prod.GetDevicePointer();

  /*--- Batch several rows per block (see BlockLDU_SpMV_kernel's comment): nVar is small
   * (typically ~4-6), so one row per block would leave most of a warp idle. Aim for ~128
   * threads/block, the largest whole number of rows that fits. ---*/
  constexpr unsigned long targetThreadsPerBlock = 128;
  const auto rowsPerBlock = std::max<unsigned long>(1, targetThreadsPerBlock / nVar);
  dim3 blockDim(static_cast<unsigned>(rowsPerBlock * nVar), 1, 1);
  dim3 gridDim(static_cast<unsigned>((nPointDomain + rowsPerBlock - 1) / rowsPerBlock), 1, 1);
  if (quantized_mode) {
    /*--- Wait (on the device, no host block) for HtDTransfer's async L/U copy on its own stream
     * to finish before this default-stream kernel reads d_q_scale.l/.u/d_q_blocks.l/.u. ---*/
    gpuErrChk(cudaStreamWaitEvent(nullptr, htd_event, 0));
    QuantizedBlockLDU_SpMV_kernel<ScalarType><<<gridDim, blockDim>>>(
        nPointDomain, nVar, gpu.row_ptr_l, gpu.col_ind_l, d_q_scale.l, d_q_blocks.l, d_q_scale.d, d_q_blocks.d,
        gpu.row_ptr_u, gpu.col_ind_u, d_q_scale.u, d_q_blocks.u, d_vec, d_prod);
  } else {
    BlockLDU_SpMV_kernel<ScalarType><<<gridDim, blockDim>>>(
        nPointDomain, nVar, gpu.row_ptr_l, gpu.col_ind_l, gpu.l, gpu.d,
        gpu.row_ptr_u, gpu.col_ind_u, gpu.u, d_vec, d_prod);
  }
  gpuErrChk(cudaGetLastError());
  /*--- No synchronization: the result is only consumed by later device work on the same stream. The halo exchange
   * below (with neighbours) is the exception. ---*/
  if (CSysMatrixComms::ExchangesGPU(geometry)) gpuErrChk(cudaStreamSynchronize(nullptr));

  /*--- MPI Parallelization, device-side halo exchange (no-op without neighbours). ---*/
  CSysMatrixComms::InitiateGPU(prod, geometry, config);
  CSysMatrixComms::CompleteGPU(prod, geometry, config);
}

namespace {

/*--- Copies blocks of "blkSz" values from src[idx[b] * blkSz...] to pack[b * blkSz...] and back. ---*/
template <class T>
__global__ void GatherBlocksKernel(const T* __restrict__ src, const unsigned long* __restrict__ idx,
                                   unsigned long nBlocks, unsigned long blkSz, T* __restrict__ pack) {
  const unsigned long i = static_cast<unsigned long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= nBlocks * blkSz) return;
  pack[i] = src[idx[i / blkSz] * blkSz + i % blkSz];
}

template <class T>
__global__ void ScatterBlocksKernel(T* __restrict__ dst, const unsigned long* __restrict__ idx,
                                    unsigned long nBlocks, unsigned long blkSz, const T* __restrict__ pack) {
  const unsigned long i = static_cast<unsigned long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= nBlocks * blkSz) return;
  dst[idx[i / blkSz] * blkSz + i % blkSz] = pack[i];
}

template <class T>
__global__ void AddArrayKernel(T* __restrict__ dst, const T* __restrict__ src, unsigned long n) {
  const unsigned long i = static_cast<unsigned long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) dst[i] += src[i];
}

/*--- dst[idx[b] * blkSz + k] += pack[b * blkSz + k]. The indices are unique. ---*/
template <class T>
__global__ void AddBlocksKernel(T* __restrict__ dst, const unsigned long* __restrict__ idx, unsigned long nBlocks,
                                unsigned long blkSz, const T* __restrict__ pack) {
  const unsigned long i = static_cast<unsigned long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= nBlocks * blkSz) return;
  dst[idx[i / blkSz] * blkSz + i % blkSz] += pack[i];
}

/*--- CSysMatrix::DeleteValsRowi on the device, for the recorded (block row, row) pairs. One thread per pair. ---*/
template <class T>
__global__ void DeleteRowsKernel(T* __restrict__ d, T* __restrict__ l, T* __restrict__ u,
                                 const su2uint* __restrict__ rowPtrL, const su2uint* __restrict__ rowPtrU,
                                 unsigned long nVar, unsigned long nEqn, const unsigned long* __restrict__ points,
                                 const unsigned long* __restrict__ rows, unsigned long n) {
  const unsigned long i = static_cast<unsigned long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const unsigned long blkSz = nVar * nEqn, p = points[i], row = rows[i];
  T* dd = d + p * blkSz;
  for (unsigned long c = 0; c < nEqn; ++c) dd[row * nEqn + c] = 0.0;
  dd[row * nEqn + row] = 1.0;
  for (auto k = rowPtrL[p]; k < rowPtrL[p + 1]; ++k)
    for (unsigned long c = 0; c < nEqn; ++c) l[k * blkSz + row * nEqn + c] = 0;
  for (auto k = rowPtrU[p]; k < rowPtrU[p + 1]; ++k)
    for (unsigned long c = 0; c < nEqn; ++c) u[k * blkSz + row * nEqn + c] = 0;
}

constexpr unsigned kJoinThreads = 256;

inline unsigned JoinBlocks(unsigned long n) { return static_cast<unsigned>((n + kJoinThreads - 1) / kJoinThreads); }

}  // namespace

/*--- The rows of the points that the host rewrites (indices of their D, L and U blocks, in the layout of a pack made
 * of the D blocks, then the L blocks, then the U blocks), and the buffers of the join. ---*/
template <class ScalarType>
struct CSysMatrix<ScalarType>::DeviceJoin {
  std::vector<unsigned long> points, lIdx, uIdx;
  unsigned long *dPoints = nullptr, *dL = nullptr, *dU = nullptr;
  ScalarType* dPack = nullptr;  /*!< \brief Device pack of the rows. */
  ScalarType* hPack = nullptr;  /*!< \brief Host (page-locked) pack of the rows. */
  ScalarType* dHostD = nullptr; /*!< \brief Device copy of the host diagonal blocks. */
  size_t hostDElems = 0;
  unsigned long* dExtra = nullptr;
  ScalarType* dExtraPack = nullptr;
  size_t extraCapacity = 0;  /*!< \brief Blocks that the extra buffers can hold. */

  /*--- Boundary join (SetBoundaryJoin): the points whose host diagonal block is added, the delete-only points
   *    and the rows deleted there. ---*/
  std::vector<unsigned long> addPoints;
  unsigned long* dAddPoints = nullptr;
  ScalarType* dAddPack = nullptr;  /*!< \brief Device pack of the host diagonal blocks of the added points. */
  ScalarType* hAddPack = nullptr;  /*!< \brief Host (page-locked) pack of the same. */
  std::vector<uint8_t> deleteOnly; /*!< \brief One flag per domain point. */
  std::vector<unsigned long> recPoints, recRows;
  std::mutex recMutex;
  su2uint* dRowPtrL = nullptr;
  su2uint* dRowPtrU = nullptr;
  unsigned long* dRecPoints = nullptr;
  unsigned long* dRecRows = nullptr;
  size_t recCapacity = 0;

  size_t PackBlocks() const { return points.size() + lIdx.size() + uIdx.size(); }

  ~DeviceJoin() {
    cudaFree(dPoints);
    cudaFree(dL);
    cudaFree(dU);
    cudaFree(dPack);
    cudaFree(dHostD);
    cudaFree(dExtra);
    cudaFree(dExtraPack);
    cudaFree(dAddPoints);
    cudaFree(dAddPack);
    cudaFree(dRowPtrL);
    cudaFree(dRowPtrU);
    cudaFree(dRecPoints);
    cudaFree(dRecRows);
    if (hPack != nullptr) cudaFreeHost(hPack);
    if (hAddPack != nullptr) cudaFreeHost(hAddPack);
  }
};

template <class ScalarType>
void CSysMatrix<ScalarType>::ReleaseDeviceJoin() {
  delete join;
  join = nullptr;
}

template <class ScalarType>
void CSysMatrix<ScalarType>::SetRewrittenRows(const std::vector<unsigned long>& points) {
  SU2_ZONE_SCOPED
  ReleaseDeviceJoin();
  join = new DeviceJoin;
  auto& j = *join;

  j.points = points;
  std::sort(j.points.begin(), j.points.end());
  j.points.erase(std::unique(j.points.begin(), j.points.end()), j.points.end());
  while (!j.points.empty() && j.points.back() >= nPointDomain) j.points.pop_back();

  for (const auto p : j.points) {
    for (auto k = mat.row_ptr_l[p]; k < mat.row_ptr_l[p + 1]; ++k) j.lIdx.push_back(k);
    for (auto k = mat.row_ptr_u[p]; k < mat.row_ptr_u[p + 1]; ++k) j.uIdx.push_back(k);
  }

  auto upload = [](unsigned long*& dst, const std::vector<unsigned long>& src) {
    gpuErrChk(cudaMalloc(&dst, std::max<size_t>(src.size(), 1) * sizeof(unsigned long)));
    if (!src.empty()) gpuErrChk(cudaMemcpy(dst, src.data(), src.size() * sizeof(unsigned long), cudaMemcpyHostToDevice));
  };
  upload(j.dPoints, j.points);
  upload(j.dL, j.lIdx);
  upload(j.dU, j.uIdx);

  const size_t packBytes = std::max<size_t>(j.PackBlocks(), 1) * nVar * nEqn * sizeof(ScalarType);
  gpuErrChk(cudaMalloc(&j.dPack, packBytes));
  gpuErrChk(cudaMallocHost(&j.hPack, packBytes));
}

template <class ScalarType>
void CSysMatrix<ScalarType>::DownloadRewrittenRows() {
  SU2_ZONE_SCOPED
  if (join == nullptr || join->PackBlocks() == 0) return;
  auto& j = *join;
  const size_t blk = nVar * nEqn;
  const auto nD = j.points.size(), nL = j.lIdx.size(), nU = j.uIdx.size();

  /*--- Gather on the device, one copy to the host. ---*/
  if (nD) GatherBlocksKernel<<<JoinBlocks(nD * blk), kJoinThreads>>>(gpu.d, j.dPoints, nD, blk, j.dPack);
  if (nL) GatherBlocksKernel<<<JoinBlocks(nL * blk), kJoinThreads>>>(gpu.l, j.dL, nL, blk, j.dPack + nD * blk);
  if (nU) GatherBlocksKernel<<<JoinBlocks(nU * blk), kJoinThreads>>>(gpu.u, j.dU, nU, blk, j.dPack + (nD + nL) * blk);
  gpuErrChk(cudaGetLastError());
  const size_t bytes = j.PackBlocks() * blk * sizeof(ScalarType);
  gpuErrChk(cudaMemcpy(j.hPack, j.dPack, bytes, cudaMemcpyDeviceToHost));
  transfer_stats.downRows += bytes;

  /*--- The host diagonal block adds up (the host contributions of the boundary conditions come after, as the edge
   * loop of the CPU does), the off-diagonal blocks are set. ---*/
  const ScalarType* pack = j.hPack;
  for (size_t i = 0; i < nD; ++i) {
    ScalarType* d = &mat.d[j.points[i] * blk];
    for (size_t k = 0; k < blk; ++k) d[k] += pack[i * blk + k];
  }
  pack += nD * blk;
  for (size_t i = 0; i < nL; ++i) std::memcpy(&mat.l[j.lIdx[i] * blk], pack + i * blk, blk * sizeof(ScalarType));
  pack += nL * blk;
  for (size_t i = 0; i < nU; ++i) std::memcpy(&mat.u[j.uIdx[i] * blk], pack + i * blk, blk * sizeof(ScalarType));
}

template <class ScalarType>
void CSysMatrix<ScalarType>::JoinHostWithDevice(const std::vector<unsigned long>& overwriteDiagonal) {
  SU2_ZONE_SCOPED
  if (join == nullptr) SetRewrittenRows({});
  auto& j = *join;
  const size_t blk = nVar * nEqn;
  const size_t nElem = nPointDomain * blk;

  /*--- The host diagonal blocks (what the host added besides the edges) are added to the device ones. ---*/
  if (j.hostDElems < nElem) {
    cudaFree(j.dHostD);
    gpuErrChk(cudaMalloc(&j.dHostD, nElem * sizeof(ScalarType)));
    j.hostDElems = nElem;
  }
  gpuErrChk(cudaMemcpy(j.dHostD, mat.d, nElem * sizeof(ScalarType), cudaMemcpyHostToDevice));
  transfer_stats.joinDiagonal += nElem * sizeof(ScalarType);
  AddArrayKernel<<<JoinBlocks(nElem), kJoinThreads>>>(gpu.d, j.dHostD, nElem);

  /*--- The rows that the host rewrote replace the ones of the device. ---*/
  const auto nD = j.points.size(), nL = j.lIdx.size(), nU = j.uIdx.size();
  if (j.PackBlocks() > 0) {
    ScalarType* pack = j.hPack;
    for (size_t i = 0; i < nD; ++i) std::memcpy(pack + i * blk, &mat.d[j.points[i] * blk], blk * sizeof(ScalarType));
    pack += nD * blk;
    for (size_t i = 0; i < nL; ++i) std::memcpy(pack + i * blk, &mat.l[j.lIdx[i] * blk], blk * sizeof(ScalarType));
    pack += nL * blk;
    for (size_t i = 0; i < nU; ++i) std::memcpy(pack + i * blk, &mat.u[j.uIdx[i] * blk], blk * sizeof(ScalarType));

    const size_t bytes = j.PackBlocks() * blk * sizeof(ScalarType);
    gpuErrChk(cudaMemcpy(j.dPack, j.hPack, bytes, cudaMemcpyHostToDevice));
    transfer_stats.joinRows += bytes;
    if (nD) ScatterBlocksKernel<<<JoinBlocks(nD * blk), kJoinThreads>>>(gpu.d, j.dPoints, nD, blk, j.dPack);
    if (nL) ScatterBlocksKernel<<<JoinBlocks(nL * blk), kJoinThreads>>>(gpu.l, j.dL, nL, blk, j.dPack + nD * blk);
    if (nU) {
      ScatterBlocksKernel<<<JoinBlocks(nU * blk), kJoinThreads>>>(gpu.u, j.dU, nU, blk, j.dPack + (nD + nL) * blk);
    }
  }

  /*--- Diagonal blocks that the host set (not added to). ---*/
  if (!overwriteDiagonal.empty()) {
    const size_t n = overwriteDiagonal.size();
    if (j.extraCapacity < n) {
      cudaFree(j.dExtra);
      cudaFree(j.dExtraPack);
      gpuErrChk(cudaMalloc(&j.dExtra, n * sizeof(unsigned long)));
      gpuErrChk(cudaMalloc(&j.dExtraPack, n * blk * sizeof(ScalarType)));
      j.extraCapacity = n;
    }
    std::vector<ScalarType> hostPack(n * blk);
    for (size_t i = 0; i < n; ++i) {
      std::memcpy(&hostPack[i * blk], &mat.d[overwriteDiagonal[i] * blk], blk * sizeof(ScalarType));
    }
    gpuErrChk(cudaMemcpy(j.dExtra, overwriteDiagonal.data(), n * sizeof(unsigned long), cudaMemcpyHostToDevice));
    gpuErrChk(cudaMemcpy(j.dExtraPack, hostPack.data(), n * blk * sizeof(ScalarType), cudaMemcpyHostToDevice));
    transfer_stats.joinRows += n * (blk * sizeof(ScalarType) + sizeof(unsigned long));
    ScatterBlocksKernel<<<JoinBlocks(n * blk), kJoinThreads>>>(gpu.d, j.dExtra, n, blk, j.dExtraPack);
  }

  gpuErrChk(cudaGetLastError());
  gpuErrChk(cudaDeviceSynchronize());
  device_assembled = true;
}

template <class ScalarType>
void CSysMatrix<ScalarType>::SetBoundaryJoin(const std::vector<unsigned long>& projected,
                                             const std::vector<unsigned long>& deleted,
                                             const std::vector<unsigned long>& added) {
  SU2_ZONE_SCOPED
  SetRewrittenRows(projected);
  auto& j = *join;
  const size_t blk = nVar * nEqn;

  std::vector<char> isProjected(nPointDomain, 0);
  for (const auto p : j.points) isProjected[p] = 1;

  j.deleteOnly.assign(nPointDomain, 0);
  for (const auto p : deleted) {
    if (p < nPointDomain && !isProjected[p]) j.deleteOnly[p] = 1;
  }

  j.addPoints.clear();
  for (const auto p : added) {
    if (p < nPointDomain && !isProjected[p]) j.addPoints.push_back(p);
  }
  std::sort(j.addPoints.begin(), j.addPoints.end());
  j.addPoints.erase(std::unique(j.addPoints.begin(), j.addPoints.end()), j.addPoints.end());

  const size_t nAdd = j.addPoints.size();
  gpuErrChk(cudaMalloc(&j.dAddPoints, std::max<size_t>(nAdd, 1) * sizeof(unsigned long)));
  if (nAdd > 0) {
    gpuErrChk(cudaMemcpy(j.dAddPoints, j.addPoints.data(), nAdd * sizeof(unsigned long), cudaMemcpyHostToDevice));
  }
  gpuErrChk(cudaMalloc(&j.dAddPack, std::max<size_t>(nAdd, 1) * blk * sizeof(ScalarType)));
  gpuErrChk(cudaMallocHost(&j.hAddPack, std::max<size_t>(nAdd, 1) * blk * sizeof(ScalarType)));

  /*--- Row pointers of L and U, to delete rows. ---*/
  gpuErrChk(cudaMalloc(&j.dRowPtrL, (nPointDomain + 1) * sizeof(su2uint)));
  gpuErrChk(cudaMalloc(&j.dRowPtrU, (nPointDomain + 1) * sizeof(su2uint)));
  gpuErrChk(cudaMemcpy(j.dRowPtrL, mat.row_ptr_l, (nPointDomain + 1) * sizeof(su2uint), cudaMemcpyHostToDevice));
  gpuErrChk(cudaMemcpy(j.dRowPtrU, mat.row_ptr_u, (nPointDomain + 1) * sizeof(su2uint), cudaMemcpyHostToDevice));
}

template <class ScalarType>
void CSysMatrix<ScalarType>::RecordRowDelete(unsigned long block_i, unsigned long row) {
  if (join == nullptr || block_i >= join->deleteOnly.size() || !join->deleteOnly[block_i]) return;
  std::lock_guard<std::mutex> lock(join->recMutex);
  join->recPoints.push_back(block_i);
  join->recRows.push_back(row);
}

template <class ScalarType>
void CSysMatrix<ScalarType>::JoinBoundaryWithDevice() {
  SU2_ZONE_SCOPED
  if (join == nullptr) SetBoundaryJoin({}, {}, {});
  auto& j = *join;
  const size_t blk = nVar * nEqn;

  /*--- The host diagonal blocks of the points where the host added to them are added to the device ones. ---*/
  const auto nAdd = j.addPoints.size();
  if (nAdd > 0) {
    for (size_t i = 0; i < nAdd; ++i) std::memcpy(j.hAddPack + i * blk, &mat.d[j.addPoints[i] * blk], blk * sizeof(ScalarType));
    gpuErrChk(cudaMemcpy(j.dAddPack, j.hAddPack, nAdd * blk * sizeof(ScalarType), cudaMemcpyHostToDevice));
    transfer_stats.joinDiagonal += nAdd * blk * sizeof(ScalarType);
    AddBlocksKernel<<<JoinBlocks(nAdd * blk), kJoinThreads>>>(gpu.d, j.dAddPoints, nAdd, blk, j.dAddPack);
  }

  /*--- The rows that the host rewrote replace the ones of the device. ---*/
  const auto nD = j.points.size(), nL = j.lIdx.size(), nU = j.uIdx.size();
  if (j.PackBlocks() > 0) {
    ScalarType* pack = j.hPack;
    for (size_t i = 0; i < nD; ++i) std::memcpy(pack + i * blk, &mat.d[j.points[i] * blk], blk * sizeof(ScalarType));
    pack += nD * blk;
    for (size_t i = 0; i < nL; ++i) std::memcpy(pack + i * blk, &mat.l[j.lIdx[i] * blk], blk * sizeof(ScalarType));
    pack += nL * blk;
    for (size_t i = 0; i < nU; ++i) std::memcpy(pack + i * blk, &mat.u[j.uIdx[i] * blk], blk * sizeof(ScalarType));

    const size_t bytes = j.PackBlocks() * blk * sizeof(ScalarType);
    gpuErrChk(cudaMemcpy(j.dPack, j.hPack, bytes, cudaMemcpyHostToDevice));
    transfer_stats.joinRows += bytes;
    if (nD) ScatterBlocksKernel<<<JoinBlocks(nD * blk), kJoinThreads>>>(gpu.d, j.dPoints, nD, blk, j.dPack);
    if (nL) ScatterBlocksKernel<<<JoinBlocks(nL * blk), kJoinThreads>>>(gpu.l, j.dL, nL, blk, j.dPack + nD * blk);
    if (nU) {
      ScatterBlocksKernel<<<JoinBlocks(nU * blk), kJoinThreads>>>(gpu.u, j.dU, nU, blk, j.dPack + (nD + nL) * blk);
    }
  }

  /*--- The rows that the no-slip walls deleted, on the device (the rows of the points that the host rewrote were
   *    deleted on the host, and are not recorded). ---*/
  const size_t nRec = j.recPoints.size();
  if (nRec > 0) {
    if (j.recCapacity < nRec) {
      cudaFree(j.dRecPoints);
      cudaFree(j.dRecRows);
      gpuErrChk(cudaMalloc(&j.dRecPoints, nRec * sizeof(unsigned long)));
      gpuErrChk(cudaMalloc(&j.dRecRows, nRec * sizeof(unsigned long)));
      j.recCapacity = nRec;
    }
    gpuErrChk(cudaMemcpy(j.dRecPoints, j.recPoints.data(), nRec * sizeof(unsigned long), cudaMemcpyHostToDevice));
    gpuErrChk(cudaMemcpy(j.dRecRows, j.recRows.data(), nRec * sizeof(unsigned long), cudaMemcpyHostToDevice));
    transfer_stats.joinRows += 2 * nRec * sizeof(unsigned long);
    DeleteRowsKernel<<<JoinBlocks(nRec), kJoinThreads>>>(gpu.d, gpu.l, gpu.u, j.dRowPtrL, j.dRowPtrU, nVar, nEqn,
                                                         j.dRecPoints, j.dRecRows, nRec);
    j.recPoints.clear();
    j.recRows.clear();
  }

  gpuErrChk(cudaGetLastError());
  gpuErrChk(cudaDeviceSynchronize());
  device_assembled = true;
}

namespace SU2_GPU_TEST {

template <class T>
IluTriSolveResult RunIluTriSolve(unsigned nVar, unsigned long nRows, const IluPattern& pattern,
                                 const std::vector<T>& valL, const std::vector<T>& valU, const std::vector<T>& valD,
                                 const std::vector<T>& rhs, unsigned reps, unsigned warps) {
  IluTriSolveResult res;
  if (nVar < 1 || nVar > 5 || nRows == 0 || !DeviceSupportsSyncFree()) return res;

  /*--- Levels of the L pattern, rows in increasing order within a level. ---*/
  std::vector<su2uint> level(nRows, 0), level_ptr(1, 0), level_idx;
  su2uint nLevels = 0;
  for (unsigned long i = 0; i < nRows; ++i) {
    su2uint lv = 0;
    for (auto k = pattern.ptrL[i]; k < pattern.ptrL[i + 1]; ++k) lv = std::max<su2uint>(lv, level[pattern.colL[k]] + 1);
    level[i] = lv;
    nLevels = std::max<su2uint>(nLevels, lv + 1);
  }
  level_ptr.assign(nLevels + 1, 0);
  for (unsigned long i = 0; i < nRows; ++i) ++level_ptr[level[i] + 1];
  for (su2uint l = 0; l < nLevels; ++l) level_ptr[l + 1] += level_ptr[l];
  level_idx.resize(nRows);
  {
    std::vector<su2uint> fill(level_ptr.begin(), level_ptr.end() - 1);
    for (unsigned long i = 0; i < nRows; ++i) level_idx[fill[level[i]]++] = static_cast<su2uint>(i);
  }
  const unsigned maxRows = 32 / (nVar * nVar);
  const auto chunks = BuildSyncFreeChunks(level_ptr, maxRows);
  res.nLevels = nLevels;
  res.nChunks = static_cast<unsigned>(chunks.size());

  auto up = [](const auto& v) {
    using E = typename std::decay_t<decltype(v)>::value_type;
    E* d = nullptr;
    gpuErrChk(cudaMalloc(reinterpret_cast<void**>(&d), std::max<size_t>(1, v.size()) * sizeof(E)));
    gpuErrChk(cudaMemcpy(d, v.data(), v.size() * sizeof(E), cudaMemcpyHostToDevice));
    return d;
  };
  su2uint* dPtrL = up(pattern.ptrL);
  su2uint* dColL = up(pattern.colL);
  su2uint* dPtrU = up(pattern.ptrU);
  su2uint* dColU = up(pattern.colU);
  T* dL = up(valL);
  T* dU = up(valU);
  T* dD = up(valD);
  T* dVec = up(rhs);
  su2uint* dLevelIdx = up(level_idx);
  uint2* dChunks = up(chunks);
  T* dProd = nullptr;
  gpuErrChk(cudaMalloc(reinterpret_cast<void**>(&dProd), nRows * nVar * sizeof(T)));
  unsigned* dTickets = nullptr;
  gpuErrChk(cudaMalloc(reinterpret_cast<void**>(&dTickets), 4 * sizeof(unsigned)));
  gpuErrChk(cudaMemset(dTickets, 0, 4 * sizeof(unsigned)));
  T* dTmp = nullptr;
  gpuErrChk(cudaMalloc(reinterpret_cast<void**>(&dTmp), nRows * nVar * sizeof(T)));
  uint4 *dRecL = nullptr, *dRecU = nullptr;
  gpuErrChk(cudaMalloc(reinterpret_cast<void**>(&dRecL), nRows * sizeof(uint4)));
  gpuErrChk(cudaMalloc(reinterpret_cast<void**>(&dRecU), nRows * sizeof(uint4)));
  T** dSlots = nullptr;
  gpuErrChk(cudaMalloc(reinterpret_cast<void**>(&dSlots), 2 * sizeof(T*)));
  T* hSlots[2] = {dVec, dProd};
  gpuErrChk(cudaMemcpy(dSlots, hSlots, sizeof(hSlots), cudaMemcpyHostToDevice));

  cudaStream_t stream;
  gpuErrChk(cudaStreamCreate(&stream));
  const unsigned blocks = static_cast<unsigned>((nRows + 127) / 128);
  BuildLevelRecordsKernel<<<blocks, 128, 0, stream>>>(dLevelIdx, nRows, dPtrL, dRecL);
  BuildLevelRecordsKernel<<<blocks, 128, 0, stream>>>(dLevelIdx, nRows, dPtrU, dRecU);

  const DeviceLDU<T> M{dD, dL, dU, dPtrL, dColL, dPtrU, dColU};
  const std::vector<su2uint>& lp = level_ptr;

  auto fetch = [&](std::vector<T>& out) {
    out.resize(nRows * nVar);
    gpuErrChk(cudaMemcpy(out.data(), dProd, out.size() * sizeof(T), cudaMemcpyDeviceToHost));
  };

  /*--- Reference: level-scheduled solve. ---*/
  DispatchPackedNVar(nVar, [&](auto nv) {
    constexpr int N = decltype(nv)::value;
    LaunchIluLevelsPacked<T, N>(stream, lp, dRecL, dRecU, M, dSlots, nRows);
  });
  gpuErrChk(cudaStreamSynchronize(stream));
  gpuErrChk(cudaGetLastError());
  std::vector<T> ref, got;
  fetch(ref);

  /*--- Sync-free solve in a graph, replayed. The output is filled with NaN bytes before every replay, so a row
   * that reads a neighbour before it is done produces NaN. ---*/
  if (warps > 0) setenv("SU2_GPU_ILU_SF_WARPS", std::to_string(warps).c_str(), 1);
  cudaGraph_t graph;
  cudaGraphExec_t exec;
  gpuErrChk(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
  DispatchPackedNVar(nVar, [&](auto nv) {
    constexpr int N = decltype(nv)::value;
    LaunchIluSyncFree<T, N>(stream, dRecL, dRecU, dChunks, res.nChunks, res.nLevels, M, dSlots, nRows, dTmp, dTickets);
  });
  gpuErrChk(cudaStreamEndCapture(stream, &graph));
  gpuErrChk(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
  gpuErrChk(cudaGraphDestroy(graph));
  if (warps > 0) unsetenv("SU2_GPU_ILU_SF_WARPS");

  for (unsigned r = 0; r < reps; ++r) {
    gpuErrChk(cudaMemsetAsync(dProd, 0xff, nRows * nVar * sizeof(T), stream));
    gpuErrChk(cudaGraphLaunch(exec, stream));
    gpuErrChk(cudaStreamSynchronize(stream));
    gpuErrChk(cudaGetLastError());
    fetch(got);
    ++res.nRuns;
    if (std::memcmp(ref.data(), got.data(), ref.size() * sizeof(T)) != 0) ++res.nMismatch;
  }

  /*--- Optional timing of the two solves, per apply, as replayed graphs (SU2_GPU_ILU_TEST_TIMING=1). ---*/
  if (const char* e = std::getenv("SU2_GPU_ILU_TEST_TIMING"); e != nullptr && e[0] == '1') {
    cudaGraph_t graphL;
    cudaGraphExec_t execL;
    gpuErrChk(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    DispatchPackedNVar(nVar, [&](auto nv) {
      constexpr int N = decltype(nv)::value;
      LaunchIluLevelsPacked<T, N>(stream, lp, dRecL, dRecU, M, dSlots, nRows);
    });
    gpuErrChk(cudaStreamEndCapture(stream, &graphL));
    gpuErrChk(cudaGraphInstantiate(&execL, graphL, nullptr, nullptr, 0));
    gpuErrChk(cudaGraphDestroy(graphL));
    cudaEvent_t e0, e1;
    gpuErrChk(cudaEventCreate(&e0));
    gpuErrChk(cudaEventCreate(&e1));
    constexpr int nTime = 50;
    for (int pass = 0; pass < 2; ++pass) {
      cudaGraphExec_t ex = pass == 0 ? execL : exec;
      for (int w = 0; w < 5; ++w) gpuErrChk(cudaGraphLaunch(ex, stream));
      gpuErrChk(cudaEventRecord(e0, stream));
      for (int w = 0; w < nTime; ++w) gpuErrChk(cudaGraphLaunch(ex, stream));
      gpuErrChk(cudaEventRecord(e1, stream));
      gpuErrChk(cudaEventSynchronize(e1));
      float ms = 0;
      gpuErrChk(cudaEventElapsedTime(&ms, e0, e1));
      (pass == 0 ? res.msLevels : res.msSyncFree) = ms / nTime;
    }
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    cudaGraphExecDestroy(execL);
  }

  res.reference.assign(ref.begin(), ref.end());
  cudaGraphExecDestroy(exec);
  cudaStreamDestroy(stream);
  for (void* p : {static_cast<void*>(dPtrL), static_cast<void*>(dColL), static_cast<void*>(dPtrU),
                  static_cast<void*>(dColU), static_cast<void*>(dL), static_cast<void*>(dU), static_cast<void*>(dD),
                  static_cast<void*>(dVec), static_cast<void*>(dLevelIdx), static_cast<void*>(dChunks),
                  static_cast<void*>(dProd), static_cast<void*>(dTickets), static_cast<void*>(dTmp), static_cast<void*>(dRecL),
                  static_cast<void*>(dRecU), static_cast<void*>(dSlots)})
    cudaFree(p);
  return res;
}

template IluTriSolveResult RunIluTriSolve<su2mixedfloat>(unsigned, unsigned long, const IluPattern&,
                                                         const std::vector<su2mixedfloat>&,
                                                         const std::vector<su2mixedfloat>&,
                                                         const std::vector<su2mixedfloat>&,
                                                         const std::vector<su2mixedfloat>&, unsigned, unsigned);
#if defined(USE_MIXED_PRECISION) && !defined(USE_SINGLE_PRECISION)
template IluTriSolveResult RunIluTriSolve<passivedouble>(unsigned, unsigned long, const IluPattern&,
                                                         const std::vector<passivedouble>&,
                                                         const std::vector<passivedouble>&,
                                                         const std::vector<passivedouble>&,
                                                         const std::vector<passivedouble>&, unsigned, unsigned);
#endif

template <class T>
IluJacobiResult RunIluJacobi(unsigned nVar, unsigned long nRows, const IluPattern& pattern, const std::vector<T>& valL,
                             const std::vector<T>& valU, const std::vector<T>& valD, const std::vector<T>& rhs,
                             unsigned sweeps, unsigned reps) {
  IluJacobiResult res;
  if (nVar < 1 || nVar > 5 || nRows == 0 || sweeps == 0) return res;

  /*--- Levels of the L pattern for the exact reference (level scheduled solve). ---*/
  std::vector<su2uint> level(nRows, 0), level_ptr, level_idx(nRows);
  su2uint nLevels = 0;
  for (unsigned long i = 0; i < nRows; ++i) {
    su2uint lv = 0;
    for (auto k = pattern.ptrL[i]; k < pattern.ptrL[i + 1]; ++k) lv = std::max<su2uint>(lv, level[pattern.colL[k]] + 1);
    level[i] = lv;
    nLevels = std::max<su2uint>(nLevels, lv + 1);
  }
  level_ptr.assign(nLevels + 1, 0);
  for (unsigned long i = 0; i < nRows; ++i) ++level_ptr[level[i] + 1];
  for (su2uint l = 0; l < nLevels; ++l) level_ptr[l + 1] += level_ptr[l];
  {
    std::vector<su2uint> fill(level_ptr.begin(), level_ptr.end() - 1);
    for (unsigned long i = 0; i < nRows; ++i) level_idx[fill[level[i]]++] = static_cast<su2uint>(i);
  }
  res.nLevels = nLevels;

  auto up = [](const auto& v) {
    using E = typename std::decay_t<decltype(v)>::value_type;
    E* d = nullptr;
    gpuErrChk(cudaMalloc(reinterpret_cast<void**>(&d), std::max<size_t>(1, v.size()) * sizeof(E)));
    gpuErrChk(cudaMemcpy(d, v.data(), v.size() * sizeof(E), cudaMemcpyHostToDevice));
    return d;
  };
  su2uint* dPtrL = up(pattern.ptrL);
  su2uint* dColL = up(pattern.colL);
  su2uint* dPtrU = up(pattern.ptrU);
  su2uint* dColU = up(pattern.colU);
  T* dL = up(valL);
  T* dU = up(valU);
  T* dD = up(valD);
  T* dVec = up(rhs);
  su2uint* dLevelIdx = up(level_idx);
  const size_t nVal = nRows * nVar;
  T *dProd = nullptr, *dWork = nullptr;
  gpuErrChk(cudaMalloc(reinterpret_cast<void**>(&dProd), nVal * sizeof(T)));
  gpuErrChk(cudaMalloc(reinterpret_cast<void**>(&dWork), 2 * nVal * sizeof(T)));
  uint4 *dRecL = nullptr, *dRecU = nullptr;
  gpuErrChk(cudaMalloc(reinterpret_cast<void**>(&dRecL), nRows * sizeof(uint4)));
  gpuErrChk(cudaMalloc(reinterpret_cast<void**>(&dRecU), nRows * sizeof(uint4)));
  T** dSlots = nullptr;
  gpuErrChk(cudaMalloc(reinterpret_cast<void**>(&dSlots), 2 * sizeof(T*)));
  T* hSlots[2] = {dVec, dProd};
  gpuErrChk(cudaMemcpy(dSlots, hSlots, sizeof(hSlots), cudaMemcpyHostToDevice));

  cudaStream_t stream;
  gpuErrChk(cudaStreamCreate(&stream));
  const unsigned blocks = static_cast<unsigned>((nRows + 127) / 128);
  BuildLevelRecordsKernel<<<blocks, 128, 0, stream>>>(dLevelIdx, nRows, dPtrL, dRecL);
  BuildLevelRecordsKernel<<<blocks, 128, 0, stream>>>(dLevelIdx, nRows, dPtrU, dRecU);

  const DeviceLDU<T> M{dD, dL, dU, dPtrL, dColL, dPtrU, dColU};
  auto fetch = [&](std::vector<T>& out) {
    out.resize(nVal);
    gpuErrChk(cudaMemcpy(out.data(), dProd, nVal * sizeof(T), cudaMemcpyDeviceToHost));
  };

  /*--- Exact solve, level scheduled. ---*/
  DispatchPackedNVar(nVar, [&](auto nv) {
    constexpr int N = decltype(nv)::value;
    LaunchIluLevelsPacked<T, N>(stream, level_ptr, dRecL, dRecU, M, dSlots, nRows);
  });
  gpuErrChk(cudaStreamSynchronize(stream));
  gpuErrChk(cudaGetLastError());
  std::vector<T> exact, first, got;
  fetch(exact);

  /*--- Jacobi solve in a graph, replayed, with prod and the work vectors poisoned before every replay. ---*/
  cudaGraph_t graph;
  cudaGraphExec_t exec;
  gpuErrChk(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
  DispatchPackedNVar(nVar, [&](auto nv) {
    constexpr int N = decltype(nv)::value;
    LaunchIluJacobi<T, N>(stream, M, dSlots, dWork, dWork + nVal, nRows, sweeps);
  });
  gpuErrChk(cudaStreamEndCapture(stream, &graph));
  gpuErrChk(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
  gpuErrChk(cudaGraphDestroy(graph));

  for (unsigned r = 0; r < std::max(reps, 1u); ++r) {
    gpuErrChk(cudaMemsetAsync(dProd, 0xff, nVal * sizeof(T), stream));
    gpuErrChk(cudaMemsetAsync(dWork, 0xff, 2 * nVal * sizeof(T), stream));
    gpuErrChk(cudaGraphLaunch(exec, stream));
    gpuErrChk(cudaStreamSynchronize(stream));
    gpuErrChk(cudaGetLastError());
    fetch(got);
    ++res.nRuns;
    if (r == 0) {
      first = got;
    } else if (std::memcmp(first.data(), got.data(), nVal * sizeof(T)) != 0) {
      ++res.nMismatch;
    }
  }

  res.exact.assign(exact.begin(), exact.end());
  res.jacobi.assign(first.begin(), first.end());
  cudaGraphExecDestroy(exec);
  cudaStreamDestroy(stream);
  for (void* p : {static_cast<void*>(dPtrL), static_cast<void*>(dColL), static_cast<void*>(dPtrU),
                  static_cast<void*>(dColU), static_cast<void*>(dL), static_cast<void*>(dU), static_cast<void*>(dD),
                  static_cast<void*>(dVec), static_cast<void*>(dLevelIdx), static_cast<void*>(dProd),
                  static_cast<void*>(dWork), static_cast<void*>(dRecL), static_cast<void*>(dRecU),
                  static_cast<void*>(dSlots)})
    cudaFree(p);
  return res;
}

template IluJacobiResult RunIluJacobi<su2mixedfloat>(unsigned, unsigned long, const IluPattern&,
                                                     const std::vector<su2mixedfloat>&,
                                                     const std::vector<su2mixedfloat>&,
                                                     const std::vector<su2mixedfloat>&,
                                                     const std::vector<su2mixedfloat>&, unsigned, unsigned);

}  // namespace SU2_GPU_TEST

#define INSTANTIATE_MATRIX(TYPE)                                                            \
template void CSysMatrix<TYPE>::SetBoundaryJoin(const std::vector<unsigned long>&,          \
                                                const std::vector<unsigned long>&,          \
                                                const std::vector<unsigned long>&);         \
template void CSysMatrix<TYPE>::RecordRowDelete(unsigned long, unsigned long);              \
template void CSysMatrix<TYPE>::JoinBoundaryWithDevice();                                   \
template void CSysMatrix<TYPE>::SetRewrittenRows(const std::vector<unsigned long>&);        \
template void CSysMatrix<TYPE>::DownloadRewrittenRows();                                    \
template void CSysMatrix<TYPE>::JoinHostWithDevice(const std::vector<unsigned long>&);      \
template void CSysMatrix<TYPE>::ReleaseDeviceJoin();                                        \
template void CSysMatrix<TYPE>::HtDTransfer(bool trigger) const;                            \
template void CSysMatrix<TYPE>::MatrixVectorProductGPU(const CSysVector<TYPE>& vec,         \
                                                       CSysVector<TYPE>& prod,              \
                                                       CGeometry* geometry,                 \
                                                       const CConfig* config) const;        \
template void CSysMatrix<TYPE>::QuantizeDiagonalBlocksGPU();                                \
template void CSysMatrix<TYPE>::BuildJacobiPreconditionerGPU();                             \
template void CSysMatrix<TYPE>::BuildILUPreconditionerGPU();                                \
template void CSysMatrix<TYPE>::BuildLU_SGSPreconditionerGPU();                             \
template void CSysMatrix<TYPE>::ComputeILUPreconditionerGPU(const CSysVector<TYPE>& vec,    \
                                                            CSysVector<TYPE>& prod,         \
                                                            CGeometry* geometry,            \
                                                            const CConfig* config) const;   \
template void CSysMatrix<TYPE>::ComputeJacobiPreconditionerGPU(const CSysVector<TYPE>& vec, \
                                                               CSysVector<TYPE>& prod,      \
                                                               CGeometry* geometry,         \
                                                               const CConfig* config) const;\
template void CSysMatrix<TYPE>::ComputeLU_SGSForwardGPU(const CSysVector<TYPE>& vec,        \
                                                        CSysVector<TYPE>& prod,             \
                                                        CGeometry* geometry,                \
                                                        const CConfig* config) const;       \
template void CSysMatrix<TYPE>::ComputeLU_SGSBackwardGPU(CSysVector<TYPE>& prod,            \
                                                         CGeometry* geometry,               \
                                                         const CConfig* config) const;
INSTANTIATE_MATRIX(su2mixedfloat)

#if defined(USE_MIXED_PRECISION) && !defined(USE_SINGLE_PRECISION)
INSTANTIATE_MATRIX(passivedouble)
#endif
