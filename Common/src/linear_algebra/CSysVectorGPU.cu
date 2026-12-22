/*!
 * \file CSysVectorGPU.cu
 * \brief Implementations of Kernels and Functions for Vector Operations on the GPU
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

/*--- Must come first, see the file for why. ---*/
#include "../../include/basic_types/codi_host_only.hpp"

#include "../../include/linear_algebra/CSysVector.hpp"
#include "../../include/linear_algebra/CSysFgmresGPU.hpp"
#include "../../include/linear_algebra/GPUComms.cuh"
#include <algorithm>
#include <cstdlib>
#include "../../include/toolboxes/CStartupProfile.hpp"
#include <iostream>
#include <chrono>
#include <memory>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace {

/*!
 * \brief Fixed launch shape for DotKernel, so the number of warps per block (and thus the static
 *        shared-memory reduction buffer's size) is a compile-time constant - no dynamic shared
 *        memory needed for a single running sum, unlike MultiDotKernel's per-(i,j) buffer.
 */
constexpr unsigned int DOT_THREADS_PER_BLOCK = 256;
constexpr unsigned int DOT_WARPS_PER_BLOCK = DOT_THREADS_PER_BLOCK / 32u;
/*! \brief Upper bound of the grid of the reductions (the grid is a function of the vector size only). */
constexpr unsigned long DOT_MAX_BLOCKS = 1024;

/*!
 * \brief Retirement protocol shared by the reductions: every block publishes its partial results to global memory,
 *        and the block that retires last (the counter says so) combines them. The counter is an integer, so
 *        the atomic does not influence the numbers, it only decides which block does the final pass, and that
 *        pass reads the partials in a fixed order. The counter wraps to zero by itself (atomicInc), so the
 *        next launch finds it ready and no memset is needed in front of the kernels.
 * \note Must be called by every thread of the block after it wrote its partial results.
 */
__device__ __forceinline__ bool LastBlockToFinish(unsigned int* counter) {
  __shared__ bool isLast;
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) isLast = (atomicInc(counter, gridDim.x - 1) == gridDim.x - 1);
  __syncthreads();
  if (isLast) __threadfence();
  return isLast;
}

/*!
 * \brief Single dot product result[0] = <x, y>. Deterministic: every thread sums a fixed set of elements in a fixed
 *        order (grid-stride loop), the warps combine by a fixed shuffle tree, the warps of a block by a fixed
 *        loop, and the per-block partial sums are added in the order of the blocks by the last block. For a given
 *        size (and so grid) the result does not depend on the scheduling. No floating point atomics.
 */
template <class ScalarType>
__global__ void DotKernel(const ScalarType* __restrict__ x, const ScalarType* __restrict__ y, unsigned long size,
                          ScalarType* __restrict__ partial, unsigned int* __restrict__ counter,
                          ScalarType* __restrict__ result) {
  __shared__ ScalarType warpSums[DOT_WARPS_PER_BLOCK];
  const unsigned int lane = threadIdx.x % 32u;
  const unsigned int warpId = threadIdx.x / 32u;

  ScalarType sum = 0;
  const auto stride = static_cast<unsigned long>(blockDim.x) * gridDim.x;
  for (auto k = static_cast<unsigned long>(blockIdx.x) * blockDim.x + threadIdx.x; k < size; k += stride) {
    sum += x[k] * y[k];
  }

  /*--- Warp-level reduction: after this, lane 0 of every warp holds that warp's sum. ---*/
  for (int offset = 16; offset > 0; offset >>= 1) sum += __shfl_down_sync(0xFFFFFFFFu, sum, offset);

  if (lane == 0) warpSums[warpId] = sum;
  __syncthreads();

  if (threadIdx.x == 0) {
    ScalarType blockSum = 0;
    for (unsigned int w = 0; w < DOT_WARPS_PER_BLOCK; ++w) blockSum += warpSums[w];
    partial[blockIdx.x] = blockSum;
  }

  if (!LastBlockToFinish(counter)) return;

  /*--- Last block: thread t adds the partials t, t + blockDim, ... (in that order), then the same tree as above. ---*/
  sum = 0;
  for (unsigned int b = threadIdx.x; b < gridDim.x; b += blockDim.x) sum += __ldcg(&partial[b]);
  for (int offset = 16; offset > 0; offset >>= 1) sum += __shfl_down_sync(0xFFFFFFFFu, sum, offset);
  if (lane == 0) warpSums[warpId] = sum;
  __syncthreads();
  if (threadIdx.x == 0) {
    ScalarType total = 0;
    for (unsigned int w = 0; w < DOT_WARPS_PER_BLOCK; ++w) total += warpSums[w];
    result[0] = total;
  }
}

/*!
 * \brief Cap on n*m (the number of dot products one MultiDotKernel launch computes), sizing the
 *        per-thread accumulator array below and the block's shared-memory reduction buffer -
 *        both compile-time sized, since CUDA has no runtime-sized register/local arrays.
 *        FGCRODR's Ritz-value path (CSysSolve.cpp) can reach n = m+1 with m =
 *        LINEAR_SOLVER_RESTART_DEFLATION (user-configurable, default 4 but not uncommon to raise
 *        into the tens), so n*m grows quadratically with that setting - e.g. m=10 already needs
 *        110. Sized generously above realistic usage; multiDotGPU raises a clear SU2_MPI::Error
 *        rather than silently truncating if a caller ever needs more.
 */
constexpr unsigned int MULTIDOT_MAX_NM = 1024;
constexpr size_t MULTIDOT_MAX_BLOCKS = DOT_MAX_BLOCKS;

/*!
 * \brief Caps on the individual vector counts n and m, bounding the fixed-size pointer arrays
 *        passed into MultiDotKernel by value as ordinary launch parameters.
 *        Asymmetric because the two call sites in this codebase produce genuinely asymmetric
 *        shapes. multiDotGPU always puts whichever of n, m is larger into the "large" kernel
 *        argument (transposing the result back if needed).
 */
constexpr unsigned int MULTIDOT_MAX_VEC_LARGE = 256;
constexpr unsigned int MULTIDOT_MAX_VEC_SMALL = 64;

/*!
 * \brief Fixed-size array of device pointers, passed to MultiDotKernel by value (see
 *        MULTIDOT_MAX_VEC_LARGE/SMALL for why).
 */
template <class ScalarType, unsigned int MaxCount>
struct MultiDotPointers {
  const ScalarType* ptr[MaxCount];
};

/*!
 * \brief Register tile of MultiDotKernel: TA vectors of A times TB vectors of B, TA*TB running sums per thread.
 */
constexpr unsigned int MULTIDOT_TILE_A = 8;
constexpr unsigned int MULTIDOT_TILE_B = 2;
constexpr unsigned int MULTIDOT_TILE = MULTIDOT_TILE_A * MULTIDOT_TILE_B;
constexpr unsigned int MULTIDOT_THREADS = 256;

/*!
 * \brief Compute the aCount*bCount matrix of dot products D(a,b) = <A[a], B[b]> = sum_k A[a][k] * B[b][k].
 * \note The matrix is worked off in register tiles of MULTIDOT_TILE_A x MULTIDOT_TILE_B entries. For each tile
 *       every thread strides over k (grid-stride) and keeps the tile's running sums in registers, reading the
 *       tile's A and B vectors once, so for the usual shapes (many A vectors, one or two B vectors) the vectors
 *       are read about once in total and the kernel stays memory bound.
 * \note Deterministic, no floating point atomics. The sums of a thread are over a fixed set of k in increasing
 *       order, the threads of a warp combine by a fixed shuffle tree, the warps of a block are added in order
 *       into the block's row of partial sums, and the last block to finish adds the rows in the order of the
 *       blocks (see LastBlockToFinish). The result depends on the size (which fixes the grid) and not on the
 *       scheduling, and does not depend on the tiling of other entries.
 * \note A is the "large" argument (up to MULTIDOT_MAX_VEC_LARGE), B the "small" one (up to
 *       MULTIDOT_MAX_VEC_SMALL) - the caller (multiDotGPU) is responsible for putting the larger
 *       of its two vector counts into A, and transposing the result back if it had to swap.
 *       Launched with MULTIDOT_THREADS threads per block.
 */
template <class ScalarType>
__global__ void __launch_bounds__(MULTIDOT_THREADS)
    MultiDotKernel(MultiDotPointers<ScalarType, MULTIDOT_MAX_VEC_LARGE> A, unsigned int aCount,
                   MultiDotPointers<ScalarType, MULTIDOT_MAX_VEC_SMALL> B, unsigned int bCount, unsigned long size,
                   ScalarType* __restrict__ partial, unsigned int* __restrict__ counter,
                   ScalarType* __restrict__ D) {
  constexpr unsigned int kWarps = MULTIDOT_THREADS / 32u;
  __shared__ ScalarType warpPartials[kWarps][MULTIDOT_TILE];

  const unsigned int nm = aCount * bCount;
  const unsigned int lane = threadIdx.x % 32u;
  const unsigned int warpId = threadIdx.x / 32u;
  const auto stride = static_cast<unsigned long>(blockDim.x) * gridDim.x;
  const auto first = static_cast<unsigned long>(blockIdx.x) * blockDim.x + threadIdx.x;

  for (unsigned int a0 = 0; a0 < aCount; a0 += MULTIDOT_TILE_A) {
    for (unsigned int b0 = 0; b0 < bCount; b0 += MULTIDOT_TILE_B) {
      const unsigned int na = min(MULTIDOT_TILE_A, aCount - a0);
      const unsigned int nb = min(MULTIDOT_TILE_B, bCount - b0);

      ScalarType acc[MULTIDOT_TILE];
#pragma unroll
      for (unsigned int t = 0; t < MULTIDOT_TILE; ++t) acc[t] = ScalarType(0);

      for (auto k = first; k < size; k += stride) {
        ScalarType bv[MULTIDOT_TILE_B];
#pragma unroll
        for (unsigned int j = 0; j < MULTIDOT_TILE_B; ++j) bv[j] = (j < nb) ? B.ptr[b0 + j][k] : ScalarType(0);
#pragma unroll
        for (unsigned int i = 0; i < MULTIDOT_TILE_A; ++i) {
          if (i < na) {
            const ScalarType v = A.ptr[a0 + i][k];
#pragma unroll
            for (unsigned int j = 0; j < MULTIDOT_TILE_B; ++j) acc[i * MULTIDOT_TILE_B + j] += v * bv[j];
          }
        }
      }

      /*--- Warp-level reduction: after this, lane 0 of every warp holds that warp's sum. ---*/
#pragma unroll
      for (unsigned int t = 0; t < MULTIDOT_TILE; ++t) {
        ScalarType val = acc[t];
        for (int offset = 16; offset > 0; offset >>= 1) val += __shfl_down_sync(0xFFFFFFFFu, val, offset);
        acc[t] = val;
      }
      if (lane == 0) {
#pragma unroll
        for (unsigned int t = 0; t < MULTIDOT_TILE; ++t) warpPartials[warpId][t] = acc[t];
      }
      __syncthreads();

      /*--- Block-level combine: the warps are added in order into this block's row of the partial sums. ---*/
      if (threadIdx.x < MULTIDOT_TILE) {
        const unsigned int i = threadIdx.x / MULTIDOT_TILE_B, j = threadIdx.x % MULTIDOT_TILE_B;
        if (i < na && j < nb) {
          ScalarType sum = 0;
          for (unsigned int w = 0; w < kWarps; ++w) sum += warpPartials[w][threadIdx.x];
          partial[static_cast<unsigned long>(blockIdx.x) * nm + (a0 + i) * bCount + b0 + j] = sum;
        }
      }
      __syncthreads();
    }
  }

  if (!LastBlockToFinish(counter)) return;

  /*--- Last block: one warp per entry, lane l adds the rows l, l + 32, ... in order, then the shuffle tree. ---*/
  for (unsigned int t = warpId; t < nm; t += kWarps) {
    ScalarType sum = 0;
    for (unsigned int blk = lane; blk < gridDim.x; blk += 32u) {
      sum += __ldcg(&partial[static_cast<unsigned long>(blk) * nm + t]);
    }
    for (int offset = 16; offset > 0; offset >>= 1) sum += __shfl_down_sync(0xFFFFFFFFu, sum, offset);
    if (lane == 0) D[t] = sum;
  }
}


/*!
 * \brief Largest number of basis vectors of the fused linear combination kernels. Equal to
 *        CSysVector::FUSED_MAX_VECTORS (checked by the host function), it sizes the by-value launch parameters
 *        (a pointer and a weight per vector, 1 KiB) and the accumulator arrays.
 */
constexpr unsigned int FUSED_MAX = 64;

/*!
 * \brief The basis vectors (device pointers) and weights of a fused linear combination, a launch parameter.
 * \note The weights are the host values w, or, for the kernels instantiated with DevW (the device FGMRES control),
 *       wdev[k] (negated if wneg), read by the kernel when it starts. The latter makes the kernels independent of
 *       any host value, so that they can be captured in a graph and replayed.
 */
template <class ScalarType>
struct FusedLinCombArgs {
  const ScalarType* ptr[FUSED_MAX];
  ScalarType w[FUSED_MAX];
  const ScalarType* wdev;
  int wneg;
};

/*! \brief Weight c of a fused linear combination: the launch parameter, or (DevW) the copy in shared memory. */
template <bool DevW, class ScalarType>
__device__ __forceinline__ ScalarType FusedWeight(const FusedLinCombArgs<ScalarType>& a, const ScalarType* sw,
                                                  unsigned int c) {
  if constexpr (DevW) {
    return sw[c];
  } else {
    return a.w[c];
  }
}

/*! \brief DevW only: copies the nu weights from device memory to shared memory (negating them if asked, exact), must be
 *         called by all threads of the block before the first use. */
template <bool DevW, class ScalarType>
__device__ __forceinline__ void FusedStageWeights(const FusedLinCombArgs<ScalarType>& a, unsigned int nu,
                                                  ScalarType* sw) {
  if constexpr (DevW) {
    for (unsigned int c = threadIdx.x; c < nu; c += blockDim.x) {
      const ScalarType wv = a.wdev[c];
      sw[c] = a.wneg ? -wv : wv;
    }
    __syncthreads();
  }
}

/*--- Correctly rounded single operations that the compiler may not contract or reassociate, in both precisions. ---*/
__device__ __forceinline__ double MulRN(double a, double b) { return __dmul_rn(a, b); }
__device__ __forceinline__ float MulRN(float a, float b) { return __fmul_rn(a, b); }
__device__ __forceinline__ double AddRN(double a, double b) { return __dadd_rn(a, b); }
__device__ __forceinline__ float AddRN(float a, float b) { return __fadd_rn(a, b); }
__device__ __forceinline__ double FmaRN(double a, double b, double c) { return __fma_rn(a, b, c); }
__device__ __forceinline__ float FmaRN(float a, float b, float c) { return __fmaf_rn(a, b, c); }

/*!
 * \brief The linear combination update of one element, in exactly the order and with exactly the roundings of the
 *        unrolled linear combination of CSysSolve (LinearCombinationImpl, "v += " four terms at a time, then the
 *        remainder of one to three terms) as the device vector expression kernels compile it: for a group
 *        t = p1 * w1 (rounded), t = fma(p0, w0, t), t = fma(p2, w2, t), t = fma(p3, w3, t), and v = v + t, while a
 *        single term is v = fma(p0, w0, v). That is the contraction nvcc applies to those expression kernels
 *        (data[i] += x0 * w0 + x1 * w1 + ...); the operations are spelled out here with intrinsics so that the
 *        fused kernel does not depend on how the compiler contracts a loop over a switch, which differs
 *        (a lone final term was compiled as a multiply and an add). The unit test compares the result bit for
 *        bit with the vector expressions for every group size, the intermediate values just stay in a register
 *        instead of going through memory.
 * \param[in] nu - Number of terms to apply, from 0.
 */
template <bool DevW, class ScalarType>
__device__ __forceinline__ ScalarType FusedLinCombElement(const FusedLinCombArgs<ScalarType>& a, const ScalarType* sw,
                                                          unsigned int nu, ScalarType v, unsigned long k) {
  for (unsigned int c = 0; c < nu; c += 4) {
    const unsigned int rem = nu - c;
    if (rem == 1) {
      v = FmaRN(a.ptr[c][k], FusedWeight<DevW>(a, sw, c), v);
    } else {
      ScalarType t = MulRN(a.ptr[c + 1][k], FusedWeight<DevW>(a, sw, c + 1));
      t = FmaRN(a.ptr[c][k], FusedWeight<DevW>(a, sw, c), t);
      if (rem >= 3) t = FmaRN(a.ptr[c + 2][k], FusedWeight<DevW>(a, sw, c + 2), t);
      if (rem >= 4) t = FmaRN(a.ptr[c + 3][k], FusedWeight<DevW>(a, sw, c + 3), t);
      v = AddRN(v, t);
    }
  }
  return v;
}

/*!
 * \brief v += V[0] * w[0] + ... (see FusedLinCombElement), over all nSize elements.
 */
template <class ScalarType, bool DevW>
__global__ void FusedLinCombKernel(FusedLinCombArgs<ScalarType> args, unsigned int nu, ScalarType* v,
                                   unsigned long nSize) {
  __shared__ ScalarType sw[DevW ? FUSED_MAX : 1];
  FusedStageWeights<DevW>(args, nu, sw);
  const unsigned long k = static_cast<unsigned long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (k >= nSize) return;
  v[k] = FusedLinCombElement<DevW>(args, sw, nu, v[k], k);
}

/*!
 * \brief The update of FusedLinCombKernel and the sum of squares of the updated vector in one pass. The reduction is
 *        DotKernel's with x = y = the updated vector: the same grid (a function of the domain size), the same
 *        per-thread order of the elements (grid-stride, increasing k, halo elements only updated), the same shuffle
 *        tree, warp order, block order and retirement protocol, so result[0] is bit for bit what DotKernel gives
 *        for the stored updated vector.
 */
template <class ScalarType, bool DevW>
__global__ void __launch_bounds__(DOT_THREADS_PER_BLOCK)
    FusedLinCombNormKernel(FusedLinCombArgs<ScalarType> args, unsigned int nu, ScalarType* v, unsigned long nSize,
                           unsigned long nDomain, ScalarType* __restrict__ partial,
                           unsigned int* __restrict__ counter, ScalarType* __restrict__ result) {
  __shared__ ScalarType warpSums[DOT_WARPS_PER_BLOCK];
  __shared__ ScalarType sw[DevW ? FUSED_MAX : 1];
  const unsigned int lane = threadIdx.x % 32u;
  const unsigned int warpId = threadIdx.x / 32u;
  FusedStageWeights<DevW>(args, nu, sw);

  ScalarType sum = 0;
  const auto stride = static_cast<unsigned long>(blockDim.x) * gridDim.x;
  for (auto k = static_cast<unsigned long>(blockIdx.x) * blockDim.x + threadIdx.x; k < nSize; k += stride) {
    const ScalarType val = FusedLinCombElement<DevW>(args, sw, nu, v[k], k);
    v[k] = val;
    if (k < nDomain) sum = FmaRN(val, val, sum);
  }

  /*--- The rest is DotKernel. ---*/
  for (int offset = 16; offset > 0; offset >>= 1) sum += __shfl_down_sync(0xFFFFFFFFu, sum, offset);

  if (lane == 0) warpSums[warpId] = sum;
  __syncthreads();

  if (threadIdx.x == 0) {
    ScalarType blockSum = 0;
    for (unsigned int w = 0; w < DOT_WARPS_PER_BLOCK; ++w) blockSum += warpSums[w];
    partial[blockIdx.x] = blockSum;
  }

  if (!LastBlockToFinish(counter)) return;

  sum = 0;
  for (unsigned int b = threadIdx.x; b < gridDim.x; b += blockDim.x) sum += __ldcg(&partial[b]);
  for (int offset = 16; offset > 0; offset >>= 1) sum += __shfl_down_sync(0xFFFFFFFFu, sum, offset);
  if (lane == 0) warpSums[warpId] = sum;
  __syncthreads();
  if (threadIdx.x == 0) {
    ScalarType total = 0;
    for (unsigned int w = 0; w < DOT_WARPS_PER_BLOCK; ++w) total += warpSums[w];
    result[0] = total;
  }
}

/*!
 * \brief The update of FusedLinCombKernel (nu terms, nu may be 0 for no update) and the dot products of nd vectors
 *        V[a] with the updated vector in one pass, all accumulators of a thread in registers (NA >= nd of them).
 *        Every entry is MultiDotKernel's entry for that pair: the sum of a thread runs over the same elements in
 *        the same increasing order starting at zero (acc += V[a][k] * v[k], a product commutes), the threads of a
 *        warp are combined by the same shuffle tree, the warps in order, and the blocks by the last block in the
 *        same order (lane l adds rows l, l + 32, ..., then the shuffle tree). The grid is the same function of the
 *        domain size. Hence D[a] is bit for bit what MultiDotKernel gives for the stored updated vector, whatever
 *        its tiling. The difference is only that the vectors are read once, in one launch.
 */
template <class ScalarType, unsigned int NA, bool DevW>
__global__ void __launch_bounds__(MULTIDOT_THREADS)
    FusedLinCombMultiDotKernel(FusedLinCombArgs<ScalarType> args, unsigned int nu, unsigned int nd, ScalarType* v,
                               unsigned long nSize, unsigned long nDomain, ScalarType* __restrict__ partial,
                               unsigned int* __restrict__ counter, ScalarType* __restrict__ D) {
  constexpr unsigned int kWarps = MULTIDOT_THREADS / 32u;
  __shared__ ScalarType warpPartials[kWarps][NA];
  __shared__ ScalarType sw[DevW ? FUSED_MAX : 1];
  FusedStageWeights<DevW>(args, nu, sw);

  const unsigned int lane = threadIdx.x % 32u;
  const unsigned int warpId = threadIdx.x / 32u;
  const auto stride = static_cast<unsigned long>(blockDim.x) * gridDim.x;

  ScalarType acc[NA];
#pragma unroll
  for (unsigned int a = 0; a < NA; ++a) acc[a] = ScalarType(0);

  for (auto k = static_cast<unsigned long>(blockIdx.x) * blockDim.x + threadIdx.x; k < nSize; k += stride) {
    ScalarType val = v[k];
    if (nu > 0) {
      val = FusedLinCombElement<DevW>(args, sw, nu, val, k);
      v[k] = val;
    }
    if (k < nDomain) {
#pragma unroll
      for (unsigned int a = 0; a < NA; ++a) {
        if (a < nd) acc[a] = FmaRN(args.ptr[a][k], val, acc[a]);
      }
    }
  }

  /*--- Warp-level reduction: after this, lane 0 of every warp holds that warp's sum. ---*/
#pragma unroll
  for (unsigned int a = 0; a < NA; ++a) {
    ScalarType x = acc[a];
    for (int offset = 16; offset > 0; offset >>= 1) x += __shfl_down_sync(0xFFFFFFFFu, x, offset);
    acc[a] = x;
  }
  if (lane == 0) {
#pragma unroll
    for (unsigned int a = 0; a < NA; ++a) warpPartials[warpId][a] = acc[a];
  }
  __syncthreads();

  /*--- Block-level combine: the warps are added in order into this block's row of the partial sums. ---*/
  if (threadIdx.x < nd) {
    ScalarType sum = 0;
    for (unsigned int w = 0; w < kWarps; ++w) sum += warpPartials[w][threadIdx.x];
    partial[static_cast<unsigned long>(blockIdx.x) * nd + threadIdx.x] = sum;
  }

  if (!LastBlockToFinish(counter)) return;

  /*--- Last block: one warp per entry, lane l adds the rows l, l + 32, ... in order, then the shuffle tree. ---*/
  for (unsigned int t = warpId; t < nd; t += kWarps) {
    ScalarType sum = 0;
    for (unsigned int blk = lane; blk < gridDim.x; blk += 32u) {
      sum += __ldcg(&partial[static_cast<unsigned long>(blk) * nd + t]);
    }
    for (int offset = 16; offset > 0; offset >>= 1) sum += __shfl_down_sync(0xFFFFFFFFu, sum, offset);
    if (lane == 0) D[t] = sum;
  }
}


/*!
 * \brief Launches one of the fused kernels on a stream: mode 0 the update, mode 1 the update and the squared norm
 *        (out[0]), mode 2 the update and the nd dot products of args.ptr[k] with the updated vector (out[k]). The
 *        grid is the one of the host function fusedLinCombGPU (and of DotKernel, MultiDotKernel).
 */
template <class ScalarType, bool DevW>
void LaunchFused(int mode, const FusedLinCombArgs<ScalarType>& args, unsigned int nu, unsigned int nd, ScalarType* v,
                 unsigned long nElm, unsigned long nElmDomain, ScalarType* partial, unsigned int* counter,
                 ScalarType* out, cudaStream_t stream) {
  if (mode == 0) {
    constexpr unsigned int blockSize = 256;
    const auto grid = static_cast<unsigned int>((nElm + blockSize - 1) / blockSize);
    FusedLinCombKernel<ScalarType, DevW><<<grid, blockSize, 0, stream>>>(args, nu, v, nElm);
    return;
  }
  const auto blocks = static_cast<unsigned int>(std::max<unsigned long>(
      1, std::min<unsigned long>((nElmDomain + DOT_THREADS_PER_BLOCK - 1) / DOT_THREADS_PER_BLOCK, DOT_MAX_BLOCKS)));
  if (mode == 1) {
    FusedLinCombNormKernel<ScalarType, DevW><<<blocks, DOT_THREADS_PER_BLOCK, 0, stream>>>(
        args, nu, v, nElm, nElmDomain, partial, counter, out);
    return;
  }
  static_assert(MULTIDOT_THREADS == DOT_THREADS_PER_BLOCK, "The reductions share the grid.");
#define SU2_FUSED_MULTIDOT_STREAM(NA)                                                                      \
  FusedLinCombMultiDotKernel<ScalarType, NA, DevW><<<blocks, MULTIDOT_THREADS, 0, stream>>>(               \
      args, nu, nd, v, nElm, nElmDomain, partial, counter, out)
  if (nd <= 8) {
    SU2_FUSED_MULTIDOT_STREAM(8);
  } else if (nd <= 16) {
    SU2_FUSED_MULTIDOT_STREAM(16);
  } else if (nd <= 32) {
    SU2_FUSED_MULTIDOT_STREAM(32);
  } else {
    SU2_FUSED_MULTIDOT_STREAM(64);
  }
#undef SU2_FUSED_MULTIDOT_STREAM
}

/*!
 * \defgroup FgmresControlKernels Device side control of FGMRES.
 * The small dense part of one FGMRES iteration, in double, on the device. Every operation is the one the host
 * performs (CSysSolve::ModGramSchmidt, ApplyGivens, GenerateGivens, SolveReduced), spelled with correctly rounded
 * intrinsics because that is what the host compiler (-O3 -march=native, FMA contraction on) makes of them: the
 * disassembly of the host functions shows (c = cosine, s = sine)
 *   ApplyGivens:    h1' = fma(c, h1, RN(s * h2)),  h2' = fma(h2, c, -RN(s * h1))
 *   GenerateGivens: tmp = RN(dx / dy), dx = sqrt(fma(tmp, tmp, 1)), s = sign * |RN(1 / dx)|, c = RN(tmp * s),
 *                   and the same with the roles exchanged, finally dx = |RN(dx * dy)|
 *   SolveReduced:   x[i] = RN(x[i] / H(i,i)), x[j] = fma(-H(j,i), x[i], x[j])
 * No libm function that is not correctly rounded is involved (no hypot, only sqrt, division, fabs).
 * The unit test compares all of it bit for bit with the host functions.
 * @{
 */

/*! \brief Leading dimension of the column major Hessenberg matrix on the device, H(r, c) = H[c * FG_LDH + r]. */
constexpr unsigned int FG_LDH = FUSED_MAX + 1;

/*! \brief What the host reads back of an iteration: the residual estimate (|g[i+1]|) and whether the
 *         orthogonalization succeeded (1) or the norm was 0 or NaN (0). */
struct FgmresStatus {
  double beta;
  double ok;
};

__device__ __forceinline__ double GivensSign(double x, double y) {
  if (y == 0.0) return 0.0;
  return __dmul_rn(fabs(x), (y < 0.0 ? -1.0 : 1.0));
}

__device__ __forceinline__ void GivensApply(double s, double c, double& h1, double& h2) {
  const double t = __fma_rn(c, h1, __dmul_rn(s, h2));
  h2 = __fma_rn(h2, c, -__dmul_rn(s, h1));
  h1 = t;
}

__device__ __forceinline__ void GivensGenerate(double& dx, double& dy, double& s, double& c) {
  if ((dx == 0.0) && (dy == 0.0)) {
    c = 1.0;
    s = 0.0;
  } else if (fabs(dy) > fabs(dx)) {
    const double tmp = __ddiv_rn(dx, dy);
    dx = __dsqrt_rn(__fma_rn(tmp, tmp, 1.0));
    s = GivensSign(__ddiv_rn(1.0, dx), dy);
    c = __dmul_rn(tmp, s);
  } else if (fabs(dy) <= fabs(dx)) {
    const double tmp = __ddiv_rn(dy, dx);
    dy = __dsqrt_rn(__fma_rn(tmp, tmp, 1.0));
    c = GivensSign(__ddiv_rn(1.0, dy), dx);
    s = __dmul_rn(tmp, c);
  } else {
    dx = 0.0;
    dy = 0.0;
    c = 1.0;
    s = 0.0;
  }
  dx = fabs(__dmul_rn(dx, dy));
  dy = 0.0;
}

/*!
 * \brief g[0] = beta, the rest of g zero, count entries (the host zero-initializes g and writes g[0] = beta).
 */
__global__ void FgmresInitKernel(double* g, double beta, unsigned int count) {
  for (unsigned int t = threadIdx.x; t < count; t += blockDim.x) g[t] = (t == 0) ? beta : 0.0;
}

/*!
 * \brief One thread. Everything of iteration i that follows the reductions: the Hessenberg column (h, or h + dh with
 *        two orthogonalizations, i >= 5), the norm of the orthogonalized vector and its test for 0 or NaN, the Givens
 *        rotations (old ones on the new column, the new one, applied to g), the residual estimate. Writes the status
 *        of the iteration and, for FgmresScaleKernel, the norm and whether to scale.
 */
__global__ void FgmresControlKernel(unsigned int i, const double* __restrict__ h, const double* __restrict__ dh,
                                    const double* __restrict__ norm2, double* __restrict__ H, double* __restrict__ g,
                                    double* __restrict__ sn, double* __restrict__ cs, double* __restrict__ scal,
                                    FgmresStatus* __restrict__ status) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  const unsigned int n = i + 1;
  double col[FG_LDH];
  for (unsigned int k = 0; k < n; ++k) col[k] = (i < 5) ? h[k] : __dadd_rn(h[k], dh[k]);

  const double nrm = __dsqrt_rn(norm2[0]);
  if (nrm <= 0.0 || nrm != nrm) {
    col[i + 1] = 0.0;
    for (unsigned int k = 0; k <= i + 1; ++k) H[i * FG_LDH + k] = col[k];
    scal[0] = nrm;
    scal[1] = 0.0;
    status[i].beta = 0.0;
    status[i].ok = 0.0;
    return;
  }
  col[i + 1] = nrm;

  for (unsigned int k = 0; k < i; ++k) GivensApply(sn[k], cs[k], col[k], col[k + 1]);
  double s = 0.0, c = 0.0;
  GivensGenerate(col[i], col[i + 1], s, c);
  sn[i] = s;
  cs[i] = c;
  double g0 = g[i], g1 = g[i + 1];
  GivensApply(s, c, g0, g1);
  g[i] = g0;
  g[i + 1] = g1;

  for (unsigned int k = 0; k <= i + 1; ++k) H[i * FG_LDH + k] = col[k];
  scal[0] = nrm;
  scal[1] = 1.0;
  status[i].beta = fabs(g1);
  status[i].ok = 1.0;
}

/*! \brief v /= norm (correctly rounded division, as the device vector expression), unless the orthogonalization failed. */
__global__ void FgmresScaleKernel(double* v, unsigned long nSize, const double* __restrict__ scal) {
  if (scal[1] == 0.0) return;
  const unsigned long k = static_cast<unsigned long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (k >= nSize) return;
  v[k] = __ddiv_rn(v[k], scal[0]);
}

/*! \brief One thread. y = H(0:n,0:n) \ g(0:n), upper triangular back substitution of CSysSolve::SolveReduced. */
__global__ void FgmresSolveKernel(unsigned int n, const double* __restrict__ H, const double* __restrict__ g,
                                  double* __restrict__ y) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  for (unsigned int i = 0; i < n; ++i) y[i] = g[i];
  for (int i = static_cast<int>(n) - 1; i >= 0; --i) {
    y[i] = __ddiv_rn(y[i], H[i * FG_LDH + i]);
    const double yi = y[i];
    for (int j = i - 1; j >= 0; --j) y[j] = __fma_rn(-H[i * FG_LDH + j], yi, y[j]);
  }
}
/*! @} */

}  // namespace

namespace VecExpr {

namespace {
/*--- Deliberately not thread local: every thread of an OpenMP team has to agree on this,
 * otherwise the team splits over the worksharing constructs in CSysVector. It is only
 * written by CSysSolve, outside any parallel region over the linear system. ---*/
bool use_device_expressions = false;
}  // namespace

bool UseDeviceExpressions() { return use_device_expressions; }

void SetUseDeviceExpressions(bool use) { use_device_expressions = use; }

}  // namespace VecExpr

/*--- Device side control of FGMRES: state and functions, see CSysFgmresGPU.hpp. ---*/

/*!
 * \brief The device buffers, events and graphs of the device FGMRES control of one solver. The buffers are sized
 *        for the largest basis the fused kernels take (FUSED_MAX vectors) and live as long as the process.
 */
struct FgmresGPUState {
  /*--- Device buffers: dot products of the first and the second orthogonalization, squared norm, column major
   * Hessenberg matrix, rotated right hand side, sines, cosines, solution of the reduced system, [norm, ok]. ---*/
  double *d_h = nullptr, *d_dh = nullptr, *d_norm2 = nullptr, *d_H = nullptr, *d_g = nullptr, *d_sn = nullptr,
         *d_cs = nullptr, *d_y = nullptr, *d_scal = nullptr, *d_partial = nullptr;
  unsigned int* d_counter = nullptr;

  /*--- Status of the iterations (one slot each, so that speculative iterations do not overwrite what the host still
   * has to read). Mapped host memory that the control kernel writes directly if the device supports it, otherwise a
   * device array that is copied to pinned memory at the end of every iteration. ---*/
  FgmresStatus* h_status = nullptr;
  FgmresStatus* d_status = nullptr;
  bool mapped = true;

  cudaEvent_t events[FUSED_MAX + 1] = {};
  cudaStream_t captureStream = nullptr;

  /*--- One graph per iteration, valid for the vectors it was captured with. ---*/
  struct IterationGraph {
    cudaGraphExec_t exec = nullptr;
    std::vector<const double*> key;
    unsigned long nElm = 0, nDomain = 0;
  };
  std::vector<IterationGraph> graphs = std::vector<IterationGraph>(FUSED_MAX + 1);

  FgmresGPUState() {
    gpuErrChk(cudaMalloc(&d_h, FUSED_MAX * sizeof(double)));
    gpuErrChk(cudaMalloc(&d_dh, FUSED_MAX * sizeof(double)));
    gpuErrChk(cudaMalloc(&d_norm2, sizeof(double)));
    gpuErrChk(cudaMalloc(&d_H, FG_LDH * FUSED_MAX * sizeof(double)));
    gpuErrChk(cudaMalloc(&d_g, FG_LDH * sizeof(double)));
    gpuErrChk(cudaMalloc(&d_sn, FG_LDH * sizeof(double)));
    gpuErrChk(cudaMalloc(&d_cs, FG_LDH * sizeof(double)));
    gpuErrChk(cudaMalloc(&d_y, FUSED_MAX * sizeof(double)));
    gpuErrChk(cudaMalloc(&d_scal, 2 * sizeof(double)));
    gpuErrChk(cudaMalloc(&d_partial, DOT_MAX_BLOCKS * FUSED_MAX * sizeof(double)));
    gpuErrChk(cudaMalloc(&d_counter, sizeof(unsigned int)));
    gpuErrChk(cudaMemset(d_counter, 0, sizeof(unsigned int)));
    gpuErrChk(cudaMemset(d_H, 0, FG_LDH * FUSED_MAX * sizeof(double)));

    const size_t bytes = FG_LDH * sizeof(FgmresStatus);
    if (cudaHostAlloc(reinterpret_cast<void**>(&h_status), bytes, cudaHostAllocMapped) == cudaSuccess &&
        cudaHostGetDevicePointer(reinterpret_cast<void**>(&d_status), h_status, 0) == cudaSuccess) {
      mapped = true;
    } else {
      (void)cudaGetLastError();
      if (h_status == nullptr) gpuErrChk(cudaHostAlloc(reinterpret_cast<void**>(&h_status), bytes, cudaHostAllocDefault));
      gpuErrChk(cudaMalloc(&d_status, bytes));
      mapped = false;
    }
    for (auto& e : events) gpuErrChk(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
    gpuErrChk(cudaStreamCreateWithFlags(&captureStream, cudaStreamNonBlocking));
  }
};

namespace FgmresGPU {

namespace {

bool EnvFlag(const char* name, bool defaultValue) {
  const char* e = std::getenv(name);
  return (e == nullptr || e[0] == '\0') ? defaultValue : (e[0] != '0');
}

bool enabled = EnvFlag("SU2_GPU_FGMRES_DEVICE", true);
bool useGraph = EnvFlag("SU2_GPU_FGMRES_GRAPH", true);
int speculate = [] {
  const char* e = std::getenv("SU2_GPU_FGMRES_SPECULATE");
  return (e == nullptr || e[0] < '0' || e[0] > '2') ? 1 : e[0] - '0';
}();

struct StatsCounters {
  unsigned long solves = 0, iterations = 0, speculative = 0, wasted = 0;
  ~StatsCounters() {
    if (EnvFlag("SU2_GPU_FGMRES_STATS", false)) {
      std::cerr << "FGMRES device control: " << solves << " solves, " << iterations << " iterations, " << speculative
                << " speculative launches, " << wasted << " discarded." << std::endl;
    }
  }
};
StatsCounters stats;

/*! \brief The launch sequence of iteration i on a stream, w = the basis (pointers set in base.ptr[0..i+1)). */
void EnqueueIteration(FgmresGPUState& s, size_t i, FusedLinCombArgs<double> a, double* v, unsigned long nElm,
                      unsigned long nDomain, cudaStream_t st) {
  const auto n = static_cast<unsigned int>(i + 1);
  /*--- Dot products h = <w[k], v>, k <= i (no update). ---*/
  a.wdev = nullptr;
  a.wneg = 0;
  LaunchFused<double, false>(2, a, 0, n, v, nElm, nDomain, s.d_partial, s.d_counter, s.d_h, st);
  /*--- v -= sum h[k] w[k] fused with the second dot products (i >= 5) or the squared norm (i < 5). ---*/
  a.wdev = s.d_h;
  a.wneg = 1;
  if (i < 5) {
    LaunchFused<double, true>(1, a, n, n, v, nElm, nDomain, s.d_partial, s.d_counter, s.d_norm2, st);
  } else {
    LaunchFused<double, true>(2, a, n, n, v, nElm, nDomain, s.d_partial, s.d_counter, s.d_dh, st);
    a.wdev = s.d_dh;
    LaunchFused<double, true>(1, a, n, n, v, nElm, nDomain, s.d_partial, s.d_counter, s.d_norm2, st);
  }
  FgmresControlKernel<<<1, 1, 0, st>>>(static_cast<unsigned int>(i), s.d_h, s.d_dh, s.d_norm2, s.d_H, s.d_g, s.d_sn,
                                       s.d_cs, s.d_scal, s.d_status);
  FgmresScaleKernel<<<static_cast<unsigned int>((nElm + 255) / 256), 256, 0, st>>>(v, nElm, s.d_scal);
  if (!s.mapped) {
    gpuErrChk(cudaMemcpyAsync(&s.h_status[i], &s.d_status[i], sizeof(FgmresStatus), cudaMemcpyDeviceToHost, st));
  }
  /*--- In a capture the record must be an external node, or the host could not wait for the event. ---*/
  gpuErrChk(cudaEventRecordWithFlags(s.events[i], st, (st == nullptr) ? cudaEventRecordDefault : cudaEventRecordExternal));
}

}  // namespace

bool Enabled() { return enabled; }
void SetEnabled(bool on) { enabled = on; }
int Speculate() { return speculate; }
void SetSpeculate(int mode) { speculate = mode; }

FgmresGPUState& GetState(const void* key) {
  static std::unordered_map<const void*, std::unique_ptr<FgmresGPUState>> states;
  auto& p = states[key];
  if (!p) p = std::make_unique<FgmresGPUState>();
  return *p;
}

void Begin(FgmresGPUState& s, double beta) {
  FgmresInitKernel<<<1, 64>>>(s.d_g, beta, FG_LDH);
  gpuErrChk(cudaPeekAtLastError());
  ++stats.solves;
}

void Iteration(FgmresGPUState& s, size_t i, std::vector<CSysVector<double>>& w) {
  SU2_ZONE_SCOPED
  if (i + 1 > FUSED_MAX) SU2_MPI::Error("FgmresGPU::Iteration: more vectors than FUSED_MAX_VECTORS.", CURRENT_FUNCTION);
  FusedLinCombArgs<double> base{};
  for (size_t k = 0; k <= i; ++k) base.ptr[k] = w[k].GetDevicePointer();
  auto& vec = w[i + 1];
  double* v = vec.GetDevicePointer();
  const unsigned long nElm = vec.GetNBlk() * vec.GetNVar(), nDomain = vec.GetNElmDomain();
  ++stats.iterations;

  if (!useGraph) {
    EnqueueIteration(s, i, base, v, nElm, nDomain, nullptr);
    gpuErrChk(cudaPeekAtLastError());
    return;
  }

  auto& g = s.graphs[i];
  bool valid = g.exec != nullptr && g.nElm == nElm && g.nDomain == nDomain && g.key.size() == i + 2;
  if (valid) {
    for (size_t k = 0; k <= i; ++k) valid = valid && (g.key[k] == base.ptr[k]);
    valid = valid && (g.key[i + 1] == v);
  }
  if (!valid) {
    SU2_ZONE_SCOPED_N("FGMRES iteration graph capture")
    if (g.exec != nullptr) gpuErrChk(cudaGraphExecDestroy(g.exec));
    cudaGraph_t graph;
    gpuErrChk(cudaStreamBeginCapture(s.captureStream, cudaStreamCaptureModeThreadLocal));
    EnqueueIteration(s, i, base, v, nElm, nDomain, s.captureStream);
    gpuErrChk(cudaStreamEndCapture(s.captureStream, &graph));
    gpuErrChk(cudaGraphInstantiate(&g.exec, graph, nullptr, nullptr, 0));
    gpuErrChk(cudaGraphDestroy(graph));
    g.key.assign(base.ptr, base.ptr + i + 1);
    g.key.push_back(v);
    g.nElm = nElm;
    g.nDomain = nDomain;
  }
  /*--- Launched into the default stream, where the SpMV before it and the rest of the solver are. ---*/
  gpuErrChk(cudaGraphLaunch(g.exec, nullptr));
}

Status Wait(FgmresGPUState& s, size_t i) {
  SU2_ZONE_SCOPED
  gpuErrChk(cudaEventSynchronize(s.events[i]));
  gpuErrChk(cudaGetLastError());
  const volatile FgmresStatus* st = &s.h_status[i];
  Status out;
  out.beta = st->beta;
  out.ok = st->ok != 0.0;
  return out;
}

void Finish(FgmresGPUState& s, size_t n, const std::vector<CSysVector<double>>& basis, CSysVector<double>& x) {
  SU2_ZONE_SCOPED
  if (n == 0) return;
  if (n > FUSED_MAX) SU2_MPI::Error("FgmresGPU::Finish: more vectors than FUSED_MAX_VECTORS.", CURRENT_FUNCTION);
  FgmresSolveKernel<<<1, 1>>>(static_cast<unsigned int>(n), s.d_H, s.d_g, s.d_y);
  FusedLinCombArgs<double> a{};
  for (size_t k = 0; k < n; ++k) a.ptr[k] = basis[k].GetDevicePointer();
  a.wdev = s.d_y;
  a.wneg = 0;
  const unsigned long nElm = x.GetNBlk() * x.GetNVar();
  LaunchFused<double, true>(0, a, static_cast<unsigned int>(n), 0, x.GetDevicePointer(), nElm, x.GetNElmDomain(),
                            nullptr, nullptr, nullptr, nullptr);
  gpuErrChk(cudaPeekAtLastError());
}

void NoteSolveEnd(size_t speculativeLaunches, size_t discarded) {
  stats.speculative += speculativeLaunches;
  stats.wasted += discarded;
}

namespace Testing {

void RunControl(FgmresGPUState& s, size_t i, const double* h, const double* dh, double norm2, ControlResult& out) {
  const size_t n = i + 1;
  gpuErrChk(cudaMemcpy(s.d_h, h, n * sizeof(double), cudaMemcpyHostToDevice));
  if (dh != nullptr) gpuErrChk(cudaMemcpy(s.d_dh, dh, n * sizeof(double), cudaMemcpyHostToDevice));
  gpuErrChk(cudaMemcpy(s.d_norm2, &norm2, sizeof(double), cudaMemcpyHostToDevice));
  FgmresControlKernel<<<1, 1>>>(static_cast<unsigned int>(i), s.d_h, s.d_dh, s.d_norm2, s.d_H, s.d_g, s.d_sn, s.d_cs,
                                s.d_scal, s.d_status);
  gpuErrChk(cudaDeviceSynchronize());
  gpuErrChk(cudaMemcpy(out.column, s.d_H + i * FG_LDH, (i + 2) * sizeof(double), cudaMemcpyDeviceToHost));
  gpuErrChk(cudaMemcpy(out.g, s.d_g, (i + 2) * sizeof(double), cudaMemcpyDeviceToHost));
  gpuErrChk(cudaMemcpy(&out.sn, s.d_sn + i, sizeof(double), cudaMemcpyDeviceToHost));
  gpuErrChk(cudaMemcpy(&out.cs, s.d_cs + i, sizeof(double), cudaMemcpyDeviceToHost));
  double scal[2];
  gpuErrChk(cudaMemcpy(scal, s.d_scal, sizeof(scal), cudaMemcpyDeviceToHost));
  out.norm = scal[0];
  out.scale = scal[1] != 0.0;
  FgmresStatus st;
  gpuErrChk(cudaMemcpy(&st, s.d_status + i, sizeof(st), cudaMemcpyDeviceToHost));
  out.beta = st.beta;
  out.ok = st.ok != 0.0;
}

void RunSolve(FgmresGPUState& s, size_t n, double* y) {
  FgmresSolveKernel<<<1, 1>>>(static_cast<unsigned int>(n), s.d_H, s.d_g, s.d_y);
  gpuErrChk(cudaDeviceSynchronize());
  gpuErrChk(cudaMemcpy(y, s.d_y, n * sizeof(double), cudaMemcpyDeviceToHost));
}

}  // namespace Testing

}  // namespace FgmresGPU

namespace {
/*!
 * \brief Creates the CUDA context of device 0 in a helper thread while the host reads the mesh.
 * \note The context takes 0.25 s to create (WSL2, RTX 3080 Ti) and nothing needs it before the solvers are built.
 *       The first CUDA call of the main thread waits for it if it is not ready (the driver serializes the
 *       creation of the primary context), so this changes when the work is done, not what is done.
 *       SU2_GPU_CONTEXT_THREAD=0 creates it in the calling thread, as before.
 */
struct CudaContextThread {
  std::thread thread;
  double ms = 0.0;
  void Start() {
    thread = std::thread([this] {
      const auto t0 = std::chrono::steady_clock::now();
      /*--- Errors are not handled here: they come back to the main thread at its first CUDA call. ---*/
      (void)cudaSetDevice(0);
      (void)cudaFree(nullptr);
      ms = 1e3 * std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    });
  }
  void Join() {
    if (!thread.joinable()) return;
    thread.join();
    if (StartupProfile::Enabled()) {
      std::cout << "STARTUP_PROF CUDA context created in the helper thread: " << ms << " ms" << std::endl;
    }
  }
  ~CudaContextThread() { Join(); }
};

CudaContextThread& GetCudaContextThread() {
  static CudaContextThread contextThread;
  return contextThread;
}
}  // namespace

void SelectCudaDeviceForRank(bool allowCollectives) {
  /*--- The node-local rank is taken from the launcher's environment when available, which needs no
   * communication. Otherwise, if allowed, from a node-local communicator (collective call), else
   * device 0 is used. Each rank takes the matching device modulo the number of visible devices, so
   * CUDA_VISIBLE_DEVICES is respected. Done once, before any CUDA allocation. ---*/
  static bool done = false;
  if (done) {
    /*--- The helper thread that creates the context, if there is one, is done before any other CUDA call. ---*/
    GetCudaContextThread().Join();
    return;
  }
  done = true;

  StartupProfile::Mark("SelectCudaDeviceForRank: begin");
  int deviceCount = 0;
  const auto err = cudaGetDeviceCount(&deviceCount);
  StartupProfile::Mark("SelectCudaDeviceForRank: cudaGetDeviceCount");
  if (err != cudaSuccess || deviceCount == 0) {
    SU2_MPI::Error(std::string("ENABLE_CUDA= YES (or a CUDA build) but no CUDA device is visible to this rank (") +
                       cudaGetErrorString(err) + "). Check CUDA_VISIBLE_DEVICES and the job's GPU allocation.",
                   CURRENT_FUNCTION);
  }

  int localRank = 0;
  const char* method = "none (single device 0)";
  bool found = false;

  static const char* const envVars[] = {"OMPI_COMM_WORLD_LOCAL_RANK", "MV2_COMM_WORLD_LOCAL_RANK", "MPI_LOCALRANKID",
                                        "PMI_LOCAL_RANK",             "PALS_LOCAL_RANKID",        "SLURM_LOCALID"};
  for (const char* name : envVars) {
    const char* val = std::getenv(name);
    if (val == nullptr || *val == '\0') continue;
    char* end = nullptr;
    const long v = std::strtol(val, &end, 10);
    if (end != val && *end == '\0' && v >= 0) {
      localRank = static_cast<int>(v);
      method = name;
      found = true;
      break;
    }
  }

#ifdef HAVE_MPI
  if (!found && allowCollectives) {
    MPI_Comm localComm;
    MPI_Comm_split_type(SU2_MPI::GetComm(), MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &localComm);
    MPI_Comm_rank(localComm, &localRank);
    MPI_Comm_free(&localComm);
    method = "MPI_Comm_split_type";
  }
#endif

  StartupProfile::Mark("SelectCudaDeviceForRank: local rank");
  const char* contextThreadEnv = std::getenv("SU2_GPU_CONTEXT_THREAD");
  const bool contextThread = allowCollectives && localRank % deviceCount == 0 &&
                             (contextThreadEnv == nullptr || contextThreadEnv[0] != '0');
  if (contextThread) {
    /*--- Device 0 is also what a thread that never selected a device uses. ---*/
    GetCudaContextThread().Start();
  } else {
    gpuErrChk(cudaSetDevice(localRank % deviceCount));
  }
  StartupProfile::Mark("SelectCudaDeviceForRank: device selected");

  /*--- Summary, needs collectives so it is only done when they are allowed. ---*/
  if (allowCollectives) {
    int worldRank = 0, worldSize = 1, maxDevice = localRank % deviceCount, minDevices = deviceCount;
#ifdef HAVE_MPI
    MPI_Comm_rank(SU2_MPI::GetComm(), &worldRank);
    MPI_Comm_size(SU2_MPI::GetComm(), &worldSize);
    MPI_Allreduce(MPI_IN_PLACE, &minDevices, 1, MPI_INT, MPI_MIN, SU2_MPI::GetComm());
    MPI_Allreduce(MPI_IN_PLACE, &maxDevice, 1, MPI_INT, MPI_MAX, SU2_MPI::GetComm());
#endif
    if (worldRank == 0) {
      std::cout << "CUDA: " << worldSize << " rank(s), at least " << minDevices
                << " GPU(s) visible per rank, highest GPU index used " << maxDevice
                << "; local rank from " << method << "; each rank uses GPU (local rank % #GPUs)." << std::endl;
    }
  }
}

/*!
 * \brief out = in, converting the precision, see CSysVector::DeviceConvertFrom.
 */
template <class OutType, class InType>
__global__ void ConvertKernel(OutType* __restrict__ out, const InType* __restrict__ in, unsigned long size) {
  const auto stride = static_cast<unsigned long>(blockDim.x) * gridDim.x;
  for (auto i = static_cast<unsigned long>(blockIdx.x) * blockDim.x + threadIdx.x; i < size; i += stride) {
    out[i] = static_cast<OutType>(in[i]);
  }
}

template <class ScalarType>
template <class OtherType>
void CSysVector<ScalarType>::DeviceConvertFrom(const CSysVector<OtherType>& other) {
  SU2_ZONE_SCOPED
  if (nElm != other.GetLocSize() || nElmDomain != other.GetNElmDomain()) {
    Initialize(other.GetNBlk(), other.GetNBlkDomain(), other.GetNVar(), nullptr, true, false);
  }
  if (nElm == 0) return;
  constexpr unsigned int blockSize = 256;
  const auto blocks = static_cast<unsigned int>(std::min<unsigned long>((nElm + blockSize - 1) / blockSize, 1024));
  ConvertKernel<ScalarType, OtherType><<<blocks, blockSize>>>(d_vec_val, other.GetDevicePointer(), nElm);
  gpuErrChk(cudaGetLastError());
}

template <class ScalarType>
void CSysVector<ScalarType>::HtDTransfer(bool trigger) const {
  SU2_ZONE_SCOPED
  /*--- Page-lock the host storage on first use (once, see host_pin_state): copies from pinned memory are DMA'd
   * directly instead of being staged through a driver bounce buffer. Falls back to pageable on failure. ---*/
  if (trigger && host_pin_state == 0) {
    host_pin_state = GPUMemoryAllocation::pinned_register(vec_val, sizeof(ScalarType) * nElm) ? 1 : 2;
  }
  if (trigger)
    gpuErrChk(cudaMemcpy((void*)(d_vec_val), (void*)&vec_val[0], (sizeof(ScalarType) * nElm), cudaMemcpyHostToDevice));
}

template <class ScalarType>
void CSysVector<ScalarType>::DtHTransfer(bool trigger) const {
  SU2_ZONE_SCOPED
  if (trigger && host_pin_state == 0) {
    host_pin_state = GPUMemoryAllocation::pinned_register(vec_val, sizeof(ScalarType) * nElm) ? 1 : 2;
  }
  if (trigger)
    gpuErrChk(cudaMemcpy((void*)(&vec_val[0]), (void*)d_vec_val, (sizeof(ScalarType) * nElm), cudaMemcpyDeviceToHost));
}

template <class ScalarType>
ScalarType CSysVector<ScalarType>::dotGPU(const CSysVector& other) const {
  SU2_ZONE_SCOPED
  /*--- Both operands are already on the device, the caller owns the transfers. This reduces over
   * MPI, so it must be called by a single thread (see SU2_DEVICE_REGION). ---*/
  /*--- The per-block partial sums, the counter of the blocks that finished (zero between launches, see
   * LastBlockToFinish, so no memset is needed) and the result, all allocated once. ---*/
  static ScalarType* d_result = nullptr;
  static ScalarType* d_partial = nullptr;
  static unsigned int* d_counter = nullptr;
  if (d_result == nullptr) {
    gpuErrChk(cudaMalloc(&d_result, sizeof(ScalarType)));
    gpuErrChk(cudaMalloc(&d_partial, DOT_MAX_BLOCKS * sizeof(ScalarType)));
    gpuErrChk(cudaMalloc(&d_counter, sizeof(unsigned int)));
    gpuErrChk(cudaMemset(d_counter, 0, sizeof(unsigned int)));
  }

  const auto blocks = static_cast<unsigned int>(std::max<unsigned long>(
      1, std::min<unsigned long>((nElmDomain + DOT_THREADS_PER_BLOCK - 1) / DOT_THREADS_PER_BLOCK, DOT_MAX_BLOCKS)));
  DotKernel<ScalarType><<<blocks, DOT_THREADS_PER_BLOCK>>>(GetDevicePointer(), other.GetDevicePointer(), nElmDomain,
                                                           d_partial, d_counter, d_result);

  ScalarType local_dot = ScalarType(0);
  gpuErrChk(cudaMemcpyAsync(&local_dot, d_result, sizeof(ScalarType), cudaMemcpyDeviceToHost));
  gpuErrChk(cudaStreamSynchronize(nullptr));
  gpuErrChk(cudaGetLastError());

  ScalarType global_dot = ScalarType(0);
  const auto mpi_type = (sizeof(ScalarType) < sizeof(double)) ? MPI_FLOAT : MPI_DOUBLE;
  SelectMPIWrapper<ScalarType>::W::Allreduce(&local_dot, &global_dot, 1, mpi_type, MPI_SUM, SU2_MPI::GetComm());

  return global_dot;
}

/*!
 * \brief Multi vector dot product, local(i,j) = <V[i0+i], W[j]>, via MultiDotKernel.
 * \note Whichever of n, m is larger is passed as MultiDotKernel's "A" (large-capacity) argument
 *       and the other as "B" (small-capacity) - see MULTIDOT_MAX_VEC_LARGE/SMALL for why - so if
 *       m > n, V and W (and their counts) are swapped for the call, and the resulting m*n matrix
 *       is transposed back into the n*m shape the caller expects (cheap: this matrix is at most
 *       MULTIDOT_MAX_NM elements, nowhere near the size of the reduction itself).
 */
template <class ScalarType>
su2matrix<ScalarType> CSysVector<ScalarType>::multiDotGPU(const std::vector<CSysVector<ScalarType>>& V, const size_t i0,
                                                          const size_t n, const std::vector<CSysVector<ScalarType>>& W,
                                                          const size_t m) {
  const size_t nm = n * m;
  if (nm > MULTIDOT_MAX_NM) {
    SU2_MPI::Error("CSysVector::multiDotGPU: n*m exceeds MULTIDOT_MAX_NM, raise that constant in "
                   "CSysVectorGPU.cu.",
                   CURRENT_FUNCTION);
  }

  su2matrix<ScalarType> local;
  local.resize(n, m);
  if (nm == 0) return local;

  const bool swap = m > n;
  const size_t aCount = swap ? m : n;
  const size_t bCount = swap ? n : m;
  if (aCount > MULTIDOT_MAX_VEC_LARGE || bCount > MULTIDOT_MAX_VEC_SMALL) {
    SU2_MPI::Error("CSysVector::multiDotGPU: n or m exceeds MULTIDOT_MAX_VEC_LARGE/SMALL, raise "
                   "those constants in CSysVectorGPU.cu.",
                   CURRENT_FUNCTION);
  }

  const size_t size = V[0].nElmDomain;

  /*--- Persistent device workspace for the output only, cached across calls and freed
   * automatically when the program exits (static local destruction), instead of leaking. The
   * V/W pointers themselves need no device buffer at all: they go to MultiDotKernel as ordinary
   * by-value launch parameters (see MultiDotPointers/MULTIDOT_MAX_VEC_LARGE/SMALL). ---*/
  struct Workspace {
    ScalarType* d_D = nullptr;
    ScalarType* d_partial = nullptr;  /*!< One row of nm partial sums per block. */
    unsigned int* d_counter = nullptr;
    size_t capacity = 0;

    void EnsureCapacity(size_t nm) {
      if (d_counter == nullptr) {
        gpuErrChk(cudaMalloc(&d_counter, sizeof(unsigned int)));
        gpuErrChk(cudaMemset(d_counter, 0, sizeof(unsigned int)));
      }
      if (nm > capacity) {
        cudaFree(d_D);
        cudaFree(d_partial);
        gpuErrChk(cudaMalloc(&d_D, nm * sizeof(ScalarType)));
        gpuErrChk(cudaMalloc(&d_partial, nm * MULTIDOT_MAX_BLOCKS * sizeof(ScalarType)));
        capacity = nm;
      }
    }

    ~Workspace() {
      cudaFree(d_D);
      cudaFree(d_partial);
      cudaFree(d_counter);
    }
  };
  static Workspace ws;
  ws.EnsureCapacity(nm);

  MultiDotPointers<ScalarType, MULTIDOT_MAX_VEC_LARGE> aPtrs{};
  MultiDotPointers<ScalarType, MULTIDOT_MAX_VEC_SMALL> bPtrs{};
  if (!swap) {
    for (size_t i = 0; i < n; ++i) aPtrs.ptr[i] = V[i0 + i].GetDevicePointer();
    for (size_t j = 0; j < m; ++j) bPtrs.ptr[j] = W[j].GetDevicePointer();
  } else {
    for (size_t i = 0; i < m; ++i) aPtrs.ptr[i] = W[i].GetDevicePointer();
    for (size_t j = 0; j < n; ++j) bPtrs.ptr[j] = V[i0 + j].GetDevicePointer();
  }

  constexpr unsigned int threadsPerBlock = MULTIDOT_THREADS;
  const auto blocks = static_cast<unsigned int>(
      std::max<size_t>(1, std::min<size_t>((size + threadsPerBlock - 1) / threadsPerBlock, MULTIDOT_MAX_BLOCKS)));
  MultiDotKernel<ScalarType><<<blocks, threadsPerBlock>>>(
      aPtrs, static_cast<unsigned int>(aCount), bPtrs, static_cast<unsigned int>(bCount), size, ws.d_partial,
      ws.d_counter, ws.d_D);

  if (!swap) {
    gpuErrChk(cudaMemcpyAsync(local.data(), ws.d_D, nm * sizeof(ScalarType), cudaMemcpyDeviceToHost));
    gpuErrChk(cudaStreamSynchronize(nullptr));
  } else {
    /*--- D is aCount*bCount = m*n row-major (D(a,b) = <W[a],V[b]>); local is n*m with
     * local(i,j) = <V[i],W[j]> = D(j,i), i.e. local is D transposed. ---*/
    static std::vector<ScalarType> D;
    D.resize(nm);
    gpuErrChk(cudaMemcpyAsync(D.data(), ws.d_D, nm * sizeof(ScalarType), cudaMemcpyDeviceToHost));
    gpuErrChk(cudaStreamSynchronize(nullptr));
    for (size_t i = 0; i < n; ++i)
      for (size_t j = 0; j < m; ++j) local(i, j) = D[j * n + i];
  }
  gpuErrChk(cudaGetLastError());

  return local;
}

/*!
 * \brief The fused linear combination with an optional reduction, see CSysVector::FusedLinComb and the kernels above.
 * \note Mode 0 is a single launch like a vector expression (no synchronization). The reductions copy their local
 *       result to the host and synchronize, like dotGPU and multiDotGPU, the caller does the MPI reduction.
 *       The reductions use the same grid as DotKernel and MultiDotKernel (a function of the domain size only).
 */
template <class ScalarType>
void CSysVector<ScalarType>::fusedLinCombGPU(const std::vector<CSysVector<ScalarType>>& V, const size_t n,
                                             const ScalarType* w, CSysVector<ScalarType>& v, const int mode,
                                             ScalarType* out) {
  SU2_ZONE_SCOPED
  static_assert(FUSED_MAX_VECTORS == FUSED_MAX, "Keep the two limits in step.");
  if (n > FUSED_MAX_VECTORS) {
    SU2_MPI::Error("CSysVector::fusedLinCombGPU: more vectors than FUSED_MAX_VECTORS.", CURRENT_FUNCTION);
  }

  FusedLinCombArgs<ScalarType> args{};
  for (size_t k = 0; k < n; ++k) {
    args.ptr[k] = V[k].GetDevicePointer();
    args.w[k] = (w != nullptr) ? w[k] : ScalarType(0);
  }
  const unsigned int nu = (w != nullptr) ? static_cast<unsigned int>(n) : 0u;

  if (mode == 0) {
    if (v.nElm == 0 || nu == 0) return;
    constexpr unsigned int blockSize = 256;
    const auto grid = static_cast<unsigned int>((v.nElm + blockSize - 1) / blockSize);
    FusedLinCombKernel<ScalarType, false><<<grid, blockSize>>>(args, nu, v.GetDevicePointer(), v.nElm);
    gpuErrChk(cudaPeekAtLastError());
    return;
  }

  /*--- Persistent workspace of the reductions, allocated once (the counter wraps to zero by itself, see
   * LastBlockToFinish). ---*/
  struct Workspace {
    ScalarType* d_out = nullptr;
    ScalarType* d_partial = nullptr;  /*!< One row of n partial sums per block. */
    unsigned int* d_counter = nullptr;

    Workspace() {
      gpuErrChk(cudaMalloc(&d_out, FUSED_MAX * sizeof(ScalarType)));
      gpuErrChk(cudaMalloc(&d_partial, DOT_MAX_BLOCKS * FUSED_MAX * sizeof(ScalarType)));
      gpuErrChk(cudaMalloc(&d_counter, sizeof(unsigned int)));
      gpuErrChk(cudaMemset(d_counter, 0, sizeof(unsigned int)));
    }
    ~Workspace() {
      cudaFree(d_out);
      cudaFree(d_partial);
      cudaFree(d_counter);
    }
  };
  static Workspace ws;

  const auto blocks = static_cast<unsigned int>(std::max<unsigned long>(
      1, std::min<unsigned long>((v.nElmDomain + DOT_THREADS_PER_BLOCK - 1) / DOT_THREADS_PER_BLOCK, DOT_MAX_BLOCKS)));
  size_t nOut = 0;

  if (mode == 1) {
    FusedLinCombNormKernel<ScalarType, false><<<blocks, DOT_THREADS_PER_BLOCK>>>(
        args, nu, v.GetDevicePointer(), v.nElm, v.nElmDomain, ws.d_partial, ws.d_counter, ws.d_out);
    nOut = 1;
  } else {
    const auto nd = static_cast<unsigned int>(n);
    static_assert(MULTIDOT_THREADS == DOT_THREADS_PER_BLOCK, "The reductions share the grid.");
#define SU2_FUSED_MULTIDOT(NA)                                                                                  \
  FusedLinCombMultiDotKernel<ScalarType, NA, false><<<blocks, MULTIDOT_THREADS>>>(                            \
      args, nu, nd, v.GetDevicePointer(), v.nElm, v.nElmDomain, ws.d_partial, ws.d_counter, ws.d_out)
    if (n <= 8) {
      SU2_FUSED_MULTIDOT(8);
    } else if (n <= 16) {
      SU2_FUSED_MULTIDOT(16);
    } else if (n <= 32) {
      SU2_FUSED_MULTIDOT(32);
    } else {
      SU2_FUSED_MULTIDOT(64);
    }
#undef SU2_FUSED_MULTIDOT
    nOut = n;
  }

  gpuErrChk(cudaMemcpyAsync(out, ws.d_out, nOut * sizeof(ScalarType), cudaMemcpyDeviceToHost));
  gpuErrChk(cudaStreamSynchronize(nullptr));
  gpuErrChk(cudaGetLastError());
}

/*--- Every expression the solvers assign to a CSysVector needs its assignment kernel
 * instantiated here; the host compiler cannot emit one. A shape that is missing shows up
 * as an undefined reference to VecExpr::AssignDeviceExpression at link time, and is fixed
 * by adding a line to DEVICE_EXPRESSION_SHAPES below. The aliases use CSysVector (not
 * CVectorView) because that is how the operator overloads name their operands; store_t
 * turns it into a view when the node is built. ---*/
namespace {

template <class S>
using Vec = CSysVector<S>;
template <class S>
using Sca = VecExpr::Bcast<S>;

/*--- Leaves and the shapes of the FGMRES/GMRES basis updates. ---*/
template <class S>
using DeviceBcast = Sca<S>;
template <class S>
using DeviceView = VecExpr::CVectorView<S>;
template <class S>
using DeviceNeg = VecExpr::minus_<Vec<S>, S>;

/*--- vector * scalar and scalar * vector are distinct types, both are used. ---*/
template <class S>
using DeviceScale = VecExpr::mul_<Vec<S>, Sca<S>, S>;
template <class S>
using DeviceLScale = VecExpr::mul_<Sca<S>, Vec<S>, S>;
template <class S>
using DeviceDivScale = VecExpr::div_<Vec<S>, Sca<S>, S>;

/*--- Linear combinations, CSysSolve unrolls them up to four terms. ---*/
template <class S>
using DeviceScale2 = VecExpr::add_<DeviceScale<S>, DeviceScale<S>, S>;
template <class S>
using DeviceScale3 = VecExpr::add_<DeviceScale2<S>, DeviceScale<S>, S>;
template <class S>
using DeviceScale4 = VecExpr::add_<DeviceScale3<S>, DeviceScale<S>, S>;

/*--- r = b - A_x, in CG, BCGSTAB, Smoother and FGCRODR. ---*/
template <class S>
using DeviceSub = VecExpr::sub_<Vec<S>, Vec<S>, S>;

/*--- p = beta * p + z, in CG. ---*/
template <class S>
using DeviceLScalePlus = VecExpr::add_<DeviceLScale<S>, Vec<S>, S>;

/*--- p = beta * (p - omega * v) + r, in BCGSTAB. ---*/
template <class S>
using DeviceSubLScale = VecExpr::sub_<Vec<S>, DeviceLScale<S>, S>;
template <class S>
using DeviceLScaleSub = VecExpr::mul_<Sca<S>, DeviceSubLScale<S>, S>;
template <class S>
using DeviceBcgsDir = VecExpr::add_<DeviceLScaleSub<S>, Vec<S>, S>;

}  // namespace

#define DEVICE_EXPRESSION_SHAPES(SCALAR)                  \
  INSTANTIATE_DEVICE_ASSIGN_EXPR(SCALAR, DeviceBcast);    \
  INSTANTIATE_DEVICE_ASSIGN_EXPR(SCALAR, DeviceView);     \
  INSTANTIATE_DEVICE_ASSIGN_EXPR(SCALAR, DeviceNeg);      \
  INSTANTIATE_DEVICE_ASSIGN_EXPR(SCALAR, DeviceScale);    \
  INSTANTIATE_DEVICE_ASSIGN_EXPR(SCALAR, DeviceLScale);   \
  INSTANTIATE_DEVICE_ASSIGN_EXPR(SCALAR, DeviceDivScale); \
  INSTANTIATE_DEVICE_ASSIGN_EXPR(SCALAR, DeviceScale2);   \
  INSTANTIATE_DEVICE_ASSIGN_EXPR(SCALAR, DeviceScale3);   \
  INSTANTIATE_DEVICE_ASSIGN_EXPR(SCALAR, DeviceScale4);   \
  INSTANTIATE_DEVICE_ASSIGN_EXPR(SCALAR, DeviceSub);      \
  INSTANTIATE_DEVICE_ASSIGN_EXPR(SCALAR, DeviceLScalePlus); \
  INSTANTIATE_DEVICE_ASSIGN_EXPR(SCALAR, DeviceSubLScale);  \
  INSTANTIATE_DEVICE_ASSIGN_EXPR(SCALAR, DeviceLScaleSub);  \
  INSTANTIATE_DEVICE_ASSIGN_EXPR(SCALAR, DeviceBcgsDir)

#define INSTANTIATE_DEVICE_ASSIGN(SCALAR, OP, EXPR)                                          \
  template void VecExpr::AssignDeviceExpression<VecExpr::DeviceAssignOp::OP, SCALAR, EXPR<SCALAR>>( \
      SCALAR*, unsigned long, const VecExpr::CVecExpr<EXPR<SCALAR>, SCALAR>&)

#define INSTANTIATE_DEVICE_ASSIGN_EXPR(SCALAR, EXPR) \
  INSTANTIATE_DEVICE_ASSIGN(SCALAR, Assign, EXPR);   \
  INSTANTIATE_DEVICE_ASSIGN(SCALAR, Add, EXPR);      \
  INSTANTIATE_DEVICE_ASSIGN(SCALAR, Subtract, EXPR); \
  INSTANTIATE_DEVICE_ASSIGN(SCALAR, Multiply, EXPR); \
  INSTANTIATE_DEVICE_ASSIGN(SCALAR, Divide, EXPR)

DEVICE_EXPRESSION_SHAPES(su2mixedfloat);

#if defined(USE_MIXED_PRECISION) && !defined(USE_SINGLE_PRECISION)
DEVICE_EXPRESSION_SHAPES(passivedouble);
#endif

#if defined(USE_MIXED_PRECISION) && !defined(USE_SINGLE_PRECISION)
template void CSysVector<su2mixedfloat>::DeviceConvertFrom(const CSysVector<passivedouble>& other);
template void CSysVector<passivedouble>::DeviceConvertFrom(const CSysVector<su2mixedfloat>& other);
#endif

#undef DEVICE_EXPRESSION_SHAPES
#undef INSTANTIATE_DEVICE_ASSIGN_EXPR
#undef INSTANTIATE_DEVICE_ASSIGN


template void CSysVector<su2mixedfloat>::HtDTransfer(bool trigger) const;
template void CSysVector<su2mixedfloat>::DtHTransfer(bool trigger) const;
template su2mixedfloat CSysVector<su2mixedfloat>::dotGPU(const CSysVector<su2mixedfloat>& other) const;
template void CSysVector<su2mixedfloat>::fusedLinCombGPU(const std::vector<CSysVector<su2mixedfloat>>& V,
                                                           size_t n, const su2mixedfloat* w,
                                                           CSysVector<su2mixedfloat>& v, int mode, su2mixedfloat* out);
template su2matrix<su2mixedfloat> CSysVector<su2mixedfloat>::multiDotGPU(
    const std::vector<CSysVector<su2mixedfloat>>& V, size_t i0, size_t n,
    const std::vector<CSysVector<su2mixedfloat>>& W, size_t m);

#if defined(USE_MIXED_PRECISION) && !defined(USE_SINGLE_PRECISION)
template void CSysVector<passivedouble>::HtDTransfer(bool trigger) const;
template void CSysVector<passivedouble>::DtHTransfer(bool trigger) const;
template passivedouble CSysVector<passivedouble>::dotGPU(const CSysVector<passivedouble>& other) const;
template void CSysVector<passivedouble>::fusedLinCombGPU(const std::vector<CSysVector<passivedouble>>& V,
                                                           size_t n, const passivedouble* w,
                                                           CSysVector<passivedouble>& v, int mode, passivedouble* out);
template su2matrix<passivedouble> CSysVector<passivedouble>::multiDotGPU(
    const std::vector<CSysVector<passivedouble>>& V, size_t i0, size_t n,
    const std::vector<CSysVector<passivedouble>>& W, size_t m);
#endif
