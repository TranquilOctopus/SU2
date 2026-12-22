/*!
 * \file CSysMatrix.cpp
 * \brief Implementation of the sparse matrix class.
 * \author F. Palacios, A. Bueno, T. Economon, P. Gomes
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

#include "../../include/linear_algebra/CSysMatrix.inl"

#include "../../include/geometry/CGeometry.hpp"
#include "../../include/linear_algebra/CMatrixInverse.hpp"
#ifdef SU2_ENABLE_CUDA_KERNELS
#include "../../include/linear_algebra/CSysMatrixCommsGPU.hpp"
#endif
#include "../../include/toolboxes/allocation_toolbox.hpp"

#include <cmath>
#include <cstdlib>
#include <sstream>
#include <string>
#include <algorithm>
#include <limits>
#include <memory>
#include <type_traits>
#include <unordered_map>
#include <vector>

namespace {
/*--- Helper function to regularize small pivots ---*/
template <class ScalarType>
FORCEINLINE void RegularizePivot(ScalarType& pivot, unsigned long row, unsigned long col, const char* context) {
  const float eps = 1e-12;
  if (std::abs(pivot) < eps) {
    pivot = std::copysign(eps, SU2_TYPE::GetValue(pivot));
#ifndef NDEBUG
    std::cout << context << ": Regularized small pivot A(" << row << "," << col << ") to " << pivot << std::endl;
#endif
  }
}

/*--- Common failure path for a device dispatch that is not available in this build/scalar type
 * combination, called with CURRENT_FUNCTION so the error names the right caller. ---*/
void GPUNotAvailable(const char* caller) {
#if defined(SU2_ENABLE_CUDA_KERNELS)
  SU2_MPI::Error("GPU acceleration is not supported for AD scalar types.", caller);
#elif defined(HAVE_CUDA)
  /*--- AD build, the kernels are compiled out; normally rejected by CConfig::SetPostprocessing. ---*/
  SU2_MPI::Error("GPU acceleration is not available in the AD and direct differentiation solvers.", caller);
#else
  SU2_MPI::Error(
      "ENABLE_CUDA is set to YES but SU2 was not compiled with CUDA support; "
      "recompile with CUDA enabled in Meson to use GPU functions.",
      caller);
#endif
}

/*!
 * \brief Reverse Cuthill-McKee ordering of an undirected graph (CSR, no self loops, symmetric).
 * \note Each connected component starts from a pseudo-peripheral node (George and Liu: repeat a breadth first search
 *       from the last level's node of least degree while the number of levels grows), starting with the node of
 *       least degree not visited yet. The search visits the unvisited neighbours of a node by increasing degree.
 *       Ties are broken by the node index, so the result is deterministic. The order of the whole search is reversed.
 * \return perm, perm[new index] = old index.
 */
std::vector<su2uint> ReverseCuthillMcKee(const std::vector<su2uint>& ptr, const std::vector<su2uint>& adj) {
  const std::size_t n = ptr.size() - 1;
  auto degree = [&](su2uint i) { return ptr[i + 1] - ptr[i]; };
  auto before = [&](su2uint a, su2uint b) {
    const auto da = degree(a), db = degree(b);
    return da != db ? da < db : a < b;
  };

  std::vector<su2uint> starts(n);
  for (std::size_t i = 0; i < n; ++i) starts[i] = static_cast<su2uint>(i);
  std::sort(starts.begin(), starts.end(), before);

  std::vector<su2uint> order;
  order.reserve(n);
  std::vector<char> done(n, 0);
  /*--- Scratch of the level structure search: level of a node, valid if stamp[node] == current stamp. ---*/
  std::vector<su2uint> stamp(n, 0), level(n, 0);
  su2uint curStamp = 0;
  std::vector<su2uint> queue;
  queue.reserve(n);

  /*--- Breadth first search from root, over the nodes not done. Returns the number of levels, and the node of
   * least degree of the last level in last. ---*/
  auto bfs = [&](su2uint root, su2uint& last) {
    ++curStamp;
    queue.clear();
    queue.push_back(root);
    stamp[root] = curStamp;
    level[root] = 0;
    std::size_t head = 0;
    su2uint nLevels = 1;
    while (head < queue.size()) {
      const auto i = queue[head++];
      for (auto k = ptr[i]; k < ptr[i + 1]; ++k) {
        const auto j = adj[k];
        if (done[j] || stamp[j] == curStamp) continue;
        stamp[j] = curStamp;
        level[j] = level[i] + 1;
        nLevels = std::max(nLevels, level[j] + 1);
        queue.push_back(j);
      }
    }
    last = root;
    bool first = true;
    for (const auto i : queue) {
      if (level[i] + 1 != nLevels) continue;
      if (first || before(i, last)) last = i;
      first = false;
    }
    return nLevels;
  };

  std::vector<su2uint> nbrs;
  for (const auto s : starts) {
    if (done[s]) continue;

    su2uint root = s, last = s;
    su2uint nLevels = bfs(root, last);
    for (int it = 0; it < 20; ++it) {
      su2uint lastOfLast;
      const auto nLevelsLast = bfs(last, lastOfLast);
      if (nLevelsLast <= nLevels) break;
      root = last;
      nLevels = nLevelsLast;
      last = lastOfLast;
    }

    /*--- Cuthill-McKee from the root. ---*/
    const auto begin = order.size();
    order.push_back(root);
    done[root] = 1;
    for (auto head = begin; head < order.size(); ++head) {
      const auto i = order[head];
      nbrs.clear();
      for (auto k = ptr[i]; k < ptr[i + 1]; ++k) {
        if (!done[adj[k]]) nbrs.push_back(adj[k]);
      }
      std::sort(nbrs.begin(), nbrs.end(), before);
      for (const auto j : nbrs) {
        if (done[j]) continue;  // (a duplicate entry)
        done[j] = 1;
        order.push_back(j);
      }
    }
  }
  std::reverse(order.begin(), order.end());
  return order;
}

/*! \brief Number of levels of the dependency graph of a strictly lower pattern over n rows. */
unsigned long CountLevels(const su2uint* ptr, const su2uint* col, unsigned long n) {
  std::vector<unsigned long> level(n, 0);
  unsigned long nLevels = n > 0 ? 1 : 0;
  for (unsigned long i = 0; i < n; ++i) {
    for (auto k = ptr[i]; k < ptr[i + 1]; ++k) {
      if (col[k] < i) level[i] = std::max(level[i], level[col[k]] + 1);
    }
    nLevels = std::max(nLevels, level[i] + 1);
  }
  return nLevels;
}
}  // namespace

template <class ScalarType>
CSysMatrix<ScalarType>::CSysMatrix() : rank(SU2_MPI::GetRank()), size(SU2_MPI::GetSize()) {
  SU2_ZONE_SCOPED

  nPoint = nPointDomain = nVar = nEqn = 0;
  mat.nnz_l = mat.nnz_u = 0;
  gpu.nnz_l = gpu.nnz_u = 0;
  ilu.nnz_l = ilu.nnz_u = 0;
  ilu_fill_in = 0;

  omp_partitions = nullptr;

  mat.row_ptr_l = nullptr;
  mat.col_ind_l = nullptr;
  mat.row_ptr_u = nullptr;
  mat.col_ind_u = nullptr;
  l_to_u_transp = nullptr;
  u_to_l_transp = nullptr;
  edge_ptr_l = nullptr;

  mat.d = nullptr;
  mat.l = nullptr;
  mat.u = nullptr;

  gpu.d = nullptr;
  gpu.l = nullptr;
  gpu.u = nullptr;
  gpu.row_ptr_l = nullptr;
  gpu.col_ind_l = nullptr;
  gpu.row_ptr_u = nullptr;
  gpu.col_ind_u = nullptr;

  ilu.l = nullptr;
  ilu.d = nullptr;
  ilu.u = nullptr;

  q_scale = {};
  q_blocks = {};

  invM = nullptr;
  d_invM = nullptr;

#ifdef USE_MKL
  MatrixMatrixProductJitter = nullptr;
  MatrixVectorProductJitterBetaOne = nullptr;
  MatrixVectorProductJitterBetaZero = nullptr;
  MatrixVectorProductJitterAlphaMinusOne = nullptr;
#endif
}

template <class ScalarType>
void CSysMatrix<ScalarType>::PinOffDiagonalHost() const {
  if (host_pin_lu_tried || !useCuda || quantized_mode) return;
  host_pin_lu_tried = true;
  const auto bytes = sizeof(ScalarType) * nVar * nEqn;
  const bool okL = GPUMemoryAllocation::pinned_register(mat.l, mat.nnz_l * bytes);
  const bool okU = GPUMemoryAllocation::pinned_register(mat.u, mat.nnz_u * bytes);
  host_pinned_lu = okL && okU;
  if (!host_pinned_lu) {
    if (okL) GPUMemoryAllocation::pinned_unregister(mat.l);
    if (okU) GPUMemoryAllocation::pinned_unregister(mat.u);
  }
}

template <class ScalarType>
CSysMatrix<ScalarType>::~CSysMatrix() {
  SU2_ZONE_SCOPED

  delete[] omp_partitions;
  if (host_pinned) GPUMemoryAllocation::pinned_unregister(mat.d);
  if (host_pinned_lu) {
    GPUMemoryAllocation::pinned_unregister(mat.l);
    GPUMemoryAllocation::pinned_unregister(mat.u);
  }
  auto freeHostLDU = [](auto& m) {
    MemoryAllocation::aligned_free(m.d);
    MemoryAllocation::aligned_free(m.l);
    MemoryAllocation::aligned_free(m.u);
  };
  freeHostLDU(mat);
  freeHostLDU(ilu);
  MemoryAllocation::aligned_free(invM);

  /*--- q_scale/q_blocks' .l/.u are pinned (cudaMallocHost) rather than aligned_alloc when
   * useCuda, .d never is; see the comment in Initialize(). Free each with its matching
   * deallocator. ---*/
  auto freeQuantLDU = [this](auto& m) {
    MemoryAllocation::aligned_free(m.d);
    if (useCuda) {
      GPUMemoryAllocation::pinned_free(m.l);
      GPUMemoryAllocation::pinned_free(m.u);
    } else {
      MemoryAllocation::aligned_free(m.l);
      MemoryAllocation::aligned_free(m.u);
    }
  };
  freeQuantLDU(q_scale);
  freeQuantLDU(q_blocks);

  if (useCuda) {
    auto freeLDU = [](auto& m) {
      GPUMemoryAllocation::gpu_free(m.d);
      GPUMemoryAllocation::gpu_free(m.l);
      GPUMemoryAllocation::gpu_free(m.u);
      GPUMemoryAllocation::gpu_free(m.row_ptr_l);
      GPUMemoryAllocation::gpu_free(m.col_ind_l);
      GPUMemoryAllocation::gpu_free(m.row_ptr_u);
      GPUMemoryAllocation::gpu_free(m.col_ind_u);
    };
    freeLDU(gpu);
    freeLDU(gpu_ilu);
    freeLDU(d_q_scale);
    freeLDU(d_q_blocks);
    GPUMemoryAllocation::gpu_free(d_invM);
    GPUMemoryAllocation::gpu_free(d_ilu_color_idx);
    GPUMemoryAllocation::gpu_free(d_precond_level_idx);
    GPUMemoryAllocation::gpu_free(d_precond_rec_l);
    GPUMemoryAllocation::gpu_free(d_precond_rec_u);
    GPUMemoryAllocation::gpu_free(d_ilu_chunks);
    GPUMemoryAllocation::gpu_free(d_ilu_tickets);
    GPUMemoryAllocation::gpu_free(d_ilu_tmp);
    GPUMemoryAllocation::gpu_free(d_ilu_perm);
    GPUMemoryAllocation::gpu_free(d_ilu_map_l);
    GPUMemoryAllocation::gpu_free(d_ilu_map_u);
    GPUMemoryAllocation::gpu_free(d_ilu_pvec);
#ifdef SU2_ENABLE_CUDA_KERNELS
    if constexpr (su2_gpu_capable_v<ScalarType>) {
      if (join != nullptr) ReleaseDeviceJoin();
    }
    if (ilu_build_graph_exec != nullptr) cudaGraphExecDestroy(ilu_build_graph_exec);
    if (precond_fwd_graph_exec != nullptr) cudaGraphExecDestroy(precond_fwd_graph_exec);
    if (precond_bwd_graph_exec != nullptr) cudaGraphExecDestroy(precond_bwd_graph_exec);
    if (d_precond_ptrs != nullptr) cudaFree(d_precond_ptrs);
    if (d_ilu_pslots != nullptr) cudaFree(d_ilu_pslots);
    if (h_precond_ptrs != nullptr) cudaFreeHost(h_precond_ptrs);
    if (aux_stream != nullptr) cudaStreamDestroy(aux_stream);
    if (htd_event != nullptr) cudaEventDestroy(htd_event);
#endif
  }

#ifdef USE_MKL
  mkl_jit_destroy(MatrixMatrixProductJitter);
  mkl_jit_destroy(MatrixVectorProductJitterBetaZero);
  mkl_jit_destroy(MatrixVectorProductJitterBetaOne);
  mkl_jit_destroy(MatrixVectorProductJitterAlphaMinusOne);
#endif
}

template <class ScalarType>
void CSysMatrix<ScalarType>::Initialize(unsigned long npoint, unsigned long npointdomain, unsigned short nvar,
                                        unsigned short neqn, bool EdgeConnect, CGeometry* geometry,
                                        const CConfig* config, bool needTranspPtr, bool allow_quant,
                                        std::optional<unsigned short> override_prec) {
  SU2_ZONE_SCOPED
  assert(omp_get_thread_num() == 0 && "Only the master thread is allowed to initialize the matrix.");

  if (npoint == 0) return;

  if (mat.d != nullptr) {
    SU2_MPI::Error("CSysMatrix can only be initialized once.", CURRENT_FUNCTION);
  }

  if (nvar > MAXNVAR) {
    SU2_MPI::Error("nVar larger than expected, increase MAXNVAR.", CURRENT_FUNCTION);
  }

  /*--- Application of this matrix, FVM or FEM. ---*/
  const auto type = EdgeConnect ? ConnectivityType::FiniteVolume : ConnectivityType::FiniteElement;

  /*--- Type of preconditioner the matrix will be asked to build. ---*/
  auto prec = config->GetKind_Linear_Solver_Prec();

  if ((!EdgeConnect && !config->GetStructuralProblem()) || (config->GetKind_SU2() == SU2_COMPONENT::SU2_DEF) ||
      (config->GetKind_SU2() == SU2_COMPONENT::SU2_DOT)) {
    /*--- FEM-type connectivity in non-structural context implies mesh deformation. ---*/
    prec = config->GetKind_Deform_Linear_Solver_Prec();
  } else if (config->GetDiscrete_Adjoint() && (prec != ILU)) {
    /*--- Else "upgrade" primal solver settings. ---*/
    prec = config->GetKind_DiscAdj_Linear_Prec();
  }

  /*--- No else if, but separate if case! ---*/
  if (override_prec) {
    prec = *override_prec;
  }

  StartupProfile::Mark("CSysMatrix::Initialize begin");
  useCuda = config->GetCUDA();
#ifdef SU2_ENABLE_CUDA_KERNELS
  /*--- Bind this rank to its GPU before any device allocation (once, idempotent). ---*/
  if (useCuda) SelectCudaDeviceForRank(false);
#endif

  const bool ilu_needed = (prec == ILU);
  const bool diag_needed = (prec == JACOBI) || (prec == Q_JACOBI) || (prec == LINELET);
  const bool lu_sgs_on_device = useCuda && (prec == LU_SGS || prec == Q_LU_SGS);

  /*--- Linelet also builds the Jacobi preconditioner but reads the inverse diagonal blocks on
   * the host, so only plain (or quantized) Jacobi can keep them exclusively on the device. ---*/
  jacobi_on_device = useCuda && (prec == JACOBI || prec == Q_JACOBI);
#ifndef CODI_REVERSE_TYPE
  const bool quantized_offdiag_needed = allow_quant && (prec == Q_JACOBI || prec == Q_IDENTITY || prec == Q_LU_SGS);
#else
  /*--- No quantization in adjoint mode for now because TransposeInPlace would get complicated. ---*/
  const bool quantized_offdiag_needed = false;
#endif

  /*--- Basic dimensions. ---*/
  nVar = nvar;
  nEqn = neqn;
  nPoint = npoint;
  nPointDomain = npointdomain;

  /*--- Allocate host data. ---*/
  auto allocAndInit = [](ScalarType*& ptr, unsigned long num) {
    ptr = MemoryAllocation::aligned_alloc<ScalarType, true>(64, num * sizeof(ScalarType));
  };

  /*--- L/D/U index structures and value arrays. ---*/
  {
    const auto& pat = geometry->GetSparsePattern(type, 0);
    mat.row_ptr_l = pat.l.outerPtr();
    mat.col_ind_l = pat.l.innerIdx();
    mat.nnz_l = pat.l.getNumNonZeros();
    mat.row_ptr_u = pat.u.outerPtr();
    mat.col_ind_u = pat.u.innerIdx();
    mat.nnz_u = pat.u.getNumNonZeros();
  }
  allocAndInit(mat.d, nPoint * nVar * nEqn);

  if (quantized_offdiag_needed) {
    /*--- Q_LU_SGS / Q_JACOBI / Q_IDENTITY: no full-precision L/U; off-diagonal blocks live in quantized storage.
     *    L/U are quantized on-the-fly during assembly; diagonal is quantized in the Build step. ---*/
#ifndef CODI_REVERSE_TYPE
    quantized_mode = true;
#endif
    /*--- .l/.u are pinned (page-locked) when useCuda because HtDTransfer() uploads them with
     * cudaMemcpyAsync, which is only genuinely asynchronous from pinned host memory. ---*/
    auto allocQ = [](auto*& ptr, unsigned long n) {
      using T = std::remove_reference_t<decltype(*ptr)>;
      ptr = MemoryAllocation::aligned_alloc<T, true>(64, n * sizeof(T));
    };
    auto allocPinnedIfCuda = [useCuda = this->useCuda](auto*& ptr, unsigned long n) {
      using T = std::remove_reference_t<decltype(*ptr)>;
      if (useCuda) {
        ptr = GPUMemoryAllocation::pinned_alloc<T, true>(n * sizeof(T));
      } else {
        ptr = MemoryAllocation::aligned_alloc<T, true>(64, n * sizeof(T));
      }
    };
    allocPinnedIfCuda(q_scale.l, mat.nnz_l * nVar);
    allocPinnedIfCuda(q_blocks.l, mat.nnz_l * nVar * nEqn);
    allocPinnedIfCuda(q_scale.u, mat.nnz_u * nVar);
    allocPinnedIfCuda(q_blocks.u, mat.nnz_u * nVar * nEqn);
    allocQ(q_scale.d, nPoint * nVar);
    allocQ(q_blocks.d, nPoint * nVar * nEqn);
  } else {
    allocAndInit(mat.l, mat.nnz_l * nVar * nEqn);
    allocAndInit(mat.u, mat.nnz_u * nVar * nEqn);
  }

  /*--- Page-lock the host diagonal blocks, they are uploaded every linear solve (see HtDTransfer and
   * JoinHostWithDevice). The off-diagonal blocks are page-locked when they are first uploaded, see
   * PinOffDiagonalHost. With the quantized storage mat.l/.u do not exist and the pinned q_* arrays are used
   * instead. On failure the array simply stays pageable. ---*/
  if (useCuda && !quantized_mode) {
    host_pinned = GPUMemoryAllocation::pinned_register(mat.d, nPoint * sizeof(ScalarType) * nVar * nEqn);
  }

  StartupProfile::Mark("CSysMatrix: host arrays and page-locking");

  auto GPUAllocAndInit = [](ScalarType*& ptr, unsigned long num) {
    ptr = GPUMemoryAllocation::gpu_alloc<ScalarType, true>(num * sizeof(ScalarType));
  };
  auto GPUAllocAndCopy = [](const su2uint*& ptr, const su2uint* src_ptr, unsigned long num) {
    ptr = GPUMemoryAllocation::gpu_alloc_cpy<su2uint>(src_ptr, num * sizeof(su2uint));
  };

  if (useCuda) {
    if (nVar != nEqn) {
      SU2_MPI::Error("CUDA CSysMatrix block-LDU SpMV requires square blocks.", CURRENT_FUNCTION);
    }
    GPUAllocAndInit(gpu.d, nPoint * nVar * nEqn);
    GPUAllocAndCopy(gpu.row_ptr_l, mat.row_ptr_l, nPointDomain + 1);
    GPUAllocAndCopy(gpu.col_ind_l, mat.col_ind_l, mat.nnz_l);
    GPUAllocAndCopy(gpu.row_ptr_u, mat.row_ptr_u, nPointDomain + 1);
    GPUAllocAndCopy(gpu.col_ind_u, mat.col_ind_u, mat.nnz_u);

    if (quantized_mode) {
      /*--- Device mirrors of the host quantized storage; gpu.l/gpu.u are not allocated (nothing
       * would ever read them). d_q_scale.d/d_q_blocks.d are uploaded from the host result once
       * QuantizeDiagonalBlocks() has computed it, see the comment on those members. ---*/
      auto GPUAllocQ = [](auto*& ptr, unsigned long n) {
        using T = std::remove_reference_t<decltype(*ptr)>;
        ptr = GPUMemoryAllocation::gpu_alloc<T, true>(n * sizeof(T));
      };
      GPUAllocQ(d_q_scale.l, mat.nnz_l * nVar);
      GPUAllocQ(d_q_blocks.l, mat.nnz_l * nVar * nEqn);
      GPUAllocQ(d_q_scale.u, mat.nnz_u * nVar);
      GPUAllocQ(d_q_blocks.u, mat.nnz_u * nVar * nEqn);
      GPUAllocQ(d_q_scale.d, nPoint * nVar);
      GPUAllocQ(d_q_blocks.d, nPoint * nVar * nEqn);
    } else {
      GPUAllocAndInit(gpu.l, mat.nnz_l * nVar * nEqn);
      GPUAllocAndInit(gpu.u, mat.nnz_u * nVar * nEqn);
    }
  }

  StartupProfile::Mark("CSysMatrix: device matrix arrays");

  if (type == ConnectivityType::FiniteVolume) {
    edge_ptr_l = geometry->GetUToLTransposeSparsePatternMap(type).data();
  }
  if (needTranspPtr) {
    l_to_u_transp = geometry->GetLToUTransposeSparsePatternMap(type).data();
    u_to_l_transp = geometry->GetUToLTransposeSparsePatternMap(type).data();
  }

  /*--- Get ILU sparse pattern, if fill is 0 no new data is allocated. --*/

  if (ilu_needed) {
    ilu_fill_in = config->GetIluOptions().FillIn;
    ilu_gpu_sweeps = config->GetIluOptions().GPUSweeps;
    ilu_exact = useCuda && config->GetIluOptions().GPUFactor == ILU_GPU_FACTOR::EXACT;
    ilu_rcm = useCuda && config->GetIluOptions().GPUOrder == ILU_GPU_ORDER::RCM;

    const auto& pat_ilu = geometry->GetSparsePattern(type, ilu_fill_in);
    ilu.row_ptr_l = pat_ilu.l.outerPtr();
    ilu.col_ind_l = pat_ilu.l.innerIdx();
    ilu.nnz_l = pat_ilu.l.getNumNonZeros();
    ilu.row_ptr_u = pat_ilu.u.outerPtr();
    ilu.col_ind_u = pat_ilu.u.innerIdx();
    ilu.nnz_u = pat_ilu.u.getNumNonZeros();

    StartupProfile::Mark("CSysMatrix: ILU pattern");

    /*--- Reverse Cuthill-McKee ordering of the domain points for the GPU ILU. The factors get the pattern of the
     * matrix with its points renumbered, the halo columns (at the end of the U rows) keep their numbers. For
     * each factor entry the position of the original value is kept (see ilu_rcm). ---*/
    if (ilu_rcm) {
      const unsigned long n = nPointDomain;

      /*--- Undirected graph of the domain points, from L and U together. ---*/
      std::vector<su2uint> adjPtr(n + 1, 0), adjIdx;
      {
        std::vector<su2uint> count(n + 1, 0);
        auto forEachEdge = [&](auto&& f) {
          for (unsigned long i = 0; i < n; ++i) {
            for (auto k = ilu.row_ptr_l[i]; k < ilu.row_ptr_l[i + 1]; ++k) f(i, ilu.col_ind_l[k]);
            for (auto k = ilu.row_ptr_u[i]; k < ilu.row_ptr_u[i + 1]; ++k) {
              if (ilu.col_ind_u[k] < n) f(i, ilu.col_ind_u[k]);
            }
          }
        };
        forEachEdge([&](unsigned long i, unsigned long j) {
          ++count[i];
          ++count[j];
        });
        for (unsigned long i = 0; i < n; ++i) adjPtr[i + 1] = adjPtr[i] + count[i];
        adjIdx.resize(adjPtr[n]);
        std::vector<su2uint> fill(adjPtr.begin(), adjPtr.end() - 1);
        forEachEdge([&](unsigned long i, unsigned long j) {
          adjIdx[fill[i]++] = static_cast<su2uint>(j);
          adjIdx[fill[j]++] = static_cast<su2uint>(i);
        });
        /*--- Remove duplicates (L and U may both hold an edge). ---*/
        std::vector<su2uint> ptr2(n + 1, 0), idx2;
        idx2.reserve(adjIdx.size());
        for (unsigned long i = 0; i < n; ++i) {
          auto b = adjIdx.begin() + adjPtr[i], e = adjIdx.begin() + adjPtr[i + 1];
          std::sort(b, e);
          e = std::unique(b, e);
          idx2.insert(idx2.end(), b, e);
          ptr2[i + 1] = static_cast<su2uint>(idx2.size());
        }
        adjPtr.swap(ptr2);
        adjIdx.swap(idx2);
      }

      ilu_perm = ReverseCuthillMcKee(adjPtr, adjIdx);
      std::vector<su2uint> iperm(n);
      for (unsigned long i = 0; i < n; ++i) iperm[ilu_perm[i]] = static_cast<su2uint>(i);

      /*--- The factor pattern in the new numbering, and the source of each entry in the matrix (the pattern of
       * the matrix is the one of ILU(0), the factors may have more entries, for those the source is "none"). ---*/
      ilu_levels_natural = CountLevels(ilu.row_ptr_l, ilu.col_ind_l, n);
      std::vector<std::vector<std::pair<su2uint, su2uint>>> rowsL(n), rowsU(n);  // (new col, source code)
      constexpr su2uint none = ~su2uint(0);
      auto findSource = [&](unsigned long i, unsigned long j) -> su2uint {
        if (j == i) return none;
        const bool lower = j < i;
        const auto* ptr = lower ? mat.row_ptr_l : mat.row_ptr_u;
        const auto* col = lower ? mat.col_ind_l : mat.col_ind_u;
        const auto* e = std::lower_bound(col + ptr[i], col + ptr[i + 1], static_cast<su2uint>(j));
        if (e == col + ptr[i + 1] || *e != j) return none;
        return static_cast<su2uint>(((e - col) << 1) | (lower ? 0 : 1));
      };
      auto addEntry = [&](unsigned long iOld, unsigned long jOld) {
        const unsigned long iNew = iperm[iOld];
        const unsigned long jNew = jOld < n ? iperm[jOld] : jOld;
        auto& row = jNew < iNew ? rowsL[iNew] : rowsU[iNew];
        row.emplace_back(static_cast<su2uint>(jNew), findSource(iOld, jOld));
      };
      for (unsigned long iOld = 0; iOld < n; ++iOld) {
        for (auto k = ilu.row_ptr_l[iOld]; k < ilu.row_ptr_l[iOld + 1]; ++k) addEntry(iOld, ilu.col_ind_l[k]);
        for (auto k = ilu.row_ptr_u[iOld]; k < ilu.row_ptr_u[iOld + 1]; ++k) addEntry(iOld, ilu.col_ind_u[k]);
      }

      std::vector<su2uint> mapL, mapU;
      ilu_pat_ptr_l.assign(1, 0);
      ilu_pat_ptr_u.assign(1, 0);
      ilu_pat_col_l.clear();
      ilu_pat_col_u.clear();
      for (unsigned long i = 0; i < n; ++i) {
        for (auto* rows : {&rowsL[i], &rowsU[i]}) std::sort(rows->begin(), rows->end());
        for (const auto& e : rowsL[i]) {
          ilu_pat_col_l.push_back(e.first);
          mapL.push_back(e.second);
        }
        for (const auto& e : rowsU[i]) {
          ilu_pat_col_u.push_back(e.first);
          mapU.push_back(e.second);
        }
        ilu_pat_ptr_l.push_back(static_cast<su2uint>(ilu_pat_col_l.size()));
        ilu_pat_ptr_u.push_back(static_cast<su2uint>(ilu_pat_col_u.size()));
      }
      ilu_map_l_host = std::move(mapL);
      ilu_map_u_host = std::move(mapU);
      ilu.row_ptr_l = ilu_pat_ptr_l.data();
      ilu.col_ind_l = ilu_pat_col_l.data();
      ilu.row_ptr_u = ilu_pat_ptr_u.data();
      ilu.col_ind_u = ilu_pat_col_u.data();
      /*--- nnz_l and nnz_u are unchanged. ---*/
    }

    /*--- The GPU triangular solves are level-scheduled (exact, one pass per level), so they need
     * levels_ilu unconditionally; the host/OMP path only needs it when both multi-threaded and
     * requested via config. ---*/
    if (ilu_rcm) {
      levels_ilu = computeLevels(CCompressedSparsePatternUL(ilu_pat_ptr_l, ilu_pat_col_l));
      ilu_levels_used = levels_ilu.getOuterSize();
    } else if (useCuda || (omp_get_max_threads() > 1 && config->GetIluOptions().LevelScheduling)) {
      levels_ilu = computeLevels(pat_ilu.l);
    }

    StartupProfile::Mark("CSysMatrix: ILU levels");

    /*--- Coloring for the GPU iterative factorization, see IluFactorColorKernel. Colors are
     * true independent sets of the (domain-only, symmetric) dependency graph, computed the same
     * way SU2 already colors edges/elements for OMP loops, just applied to the ILU pattern
     * instead. This does not change the elimination order/pattern (nothing here affects L/U
     * membership), only how the build is scheduled on the device. ---*/
    if (useCuda) {
      std::vector<su2uint> adjPtr(nPointDomain + 1, 0);
      std::vector<su2uint> adjIdx;
      adjIdx.reserve(ilu.nnz_l + ilu.nnz_u);
      for (auto i = 0ul; i < nPointDomain; ++i) {
        adjPtr[i] = static_cast<su2uint>(adjIdx.size());
        for (auto k = ilu.row_ptr_l[i]; k < ilu.row_ptr_l[i + 1]; ++k) adjIdx.push_back(ilu.col_ind_l[k]);
        for (auto k = ilu.row_ptr_u[i]; k < ilu.row_ptr_u[i + 1]; ++k) {
          const auto j = ilu.col_ind_u[k];
          if (j < nPointDomain) adjIdx.push_back(static_cast<su2uint>(j));
        }
      }
      adjPtr[nPointDomain] = static_cast<su2uint>(adjIdx.size());
      color_ilu = colorSparsePattern(CCompressedSparsePatternUL(adjPtr, adjIdx), 1, true, false);
      StartupProfile::Mark("CSysMatrix: ILU colouring");

      /*--- Report, across ranks, how many colors/levels the GPU ILU ends up scheduled over and how
       * wide those groups are on average. Few, wide colors/levels use the GPU efficiently; many
       * narrow ones (small average size) serialize into many small kernel launches instead. ---*/
      const auto nColorsLocal = static_cast<unsigned long>(color_ilu.getOuterSize());
      const auto nLevelsLocal = static_cast<unsigned long>(levels_ilu.getOuterSize());
      unsigned long nColorsMax = 0, nLevelsMax = 0;
      SU2_MPI::Reduce(&nColorsLocal, &nColorsMax, 1, MPI_UNSIGNED_LONG, MPI_MAX, MASTER_NODE, SU2_MPI::GetComm());
      SU2_MPI::Reduce(&nLevelsLocal, &nLevelsMax, 1, MPI_UNSIGNED_LONG, MPI_MAX, MASTER_NODE, SU2_MPI::GetComm());

      const auto avgColorSizeLocal = static_cast<unsigned long>(std::lround(double(nPointDomain) / nColorsLocal));
      const auto avgLevelSizeLocal = static_cast<unsigned long>(std::lround(double(nPointDomain) / nLevelsLocal));
      unsigned long minAvgColorSize = 0, minAvgLevelSize = 0;
      SU2_MPI::Reduce(&avgColorSizeLocal, &minAvgColorSize, 1, MPI_UNSIGNED_LONG, MPI_MIN, MASTER_NODE,
                      SU2_MPI::GetComm());
      SU2_MPI::Reduce(&avgLevelSizeLocal, &minAvgLevelSize, 1, MPI_UNSIGNED_LONG, MPI_MIN, MASTER_NODE,
                      SU2_MPI::GetComm());

      unsigned long natMax = 0, usedMax = 0;
      SU2_MPI::Reduce(&ilu_levels_natural, &natMax, 1, MPI_UNSIGNED_LONG, MPI_MAX, MASTER_NODE, SU2_MPI::GetComm());
      SU2_MPI::Reduce(&ilu_levels_used, &usedMax, 1, MPI_UNSIGNED_LONG, MPI_MAX, MASTER_NODE, SU2_MPI::GetComm());

      static bool printed = false;
      if (rank == MASTER_NODE && ilu_rcm) {
        cout << "GPU ILU ordering RCM (nVar " << nVar << ", worst rank): " << natMax
             << " levels in the natural order, " << usedMax << " levels after reordering." << endl;
      }
      if (rank == MASTER_NODE && !printed) {
        cout << "GPU ILU scheduling (worst rank):\n      " << nColorsMax << " colors for the factorization (~"
             << minAvgColorSize << " points/color on average),\n"
             << "      " << nLevelsMax << " levels for the triangular solves (~" << minAvgLevelSize
             << " points/level on average)." << endl;
        printed = true;
      }
    }
  }

  /*--- Preconditioners. ---*/

  if (ilu_needed) {
    allocAndInit(ilu.l, ilu.nnz_l * nVar * nEqn);
    allocAndInit(ilu.d, nPointDomain * nVar * nEqn);
    allocAndInit(ilu.u, ilu.nnz_u * nVar * nEqn);
  }

  if (diag_needed) allocAndInit(invM, nPointDomain * nVar * nEqn);

  const bool any_precond_on_device = useCuda && (jacobi_on_device || lu_sgs_on_device || ilu_needed);

  if (any_precond_on_device) {
    if (nVar != nEqn) {
      SU2_MPI::Error("CUDA preconditioners require square blocks.", CURRENT_FUNCTION);
    }
    if (nVar * nVar > 1024) {
      SU2_MPI::Error("CUDA preconditioners use one thread per block entry, nVar is too large.", CURRENT_FUNCTION);
    }

    if (jacobi_on_device || lu_sgs_on_device) {
      d_invM = GPUMemoryAllocation::gpu_alloc<ScalarType, true>(nPointDomain * nVar * nEqn * sizeof(ScalarType));
    }

    /*--- Flattens a grouped sparse pattern (levels, colors) into a host ptr and device index arrays.
     * Used in ILU levels and colors, and LU-SGS levels---*/
    auto FlattenGroupToDevice = [](const auto& grouped, std::vector<su2uint>& group_ptr, unsigned long reserveHint,
                                   unsigned long bound = ~0ul) {
      std::vector<su2uint> flat_idx;
      flat_idx.reserve(reserveHint);
      group_ptr.clear();
      group_ptr.push_back(0);
      for (auto group = 0ul; group < grouped.getOuterSize(); ++group) {
        for (auto k = 0ul; k < grouped.getNumNonZeros(group); ++k) {
          auto idx = grouped.getInnerIdx(group, k);
          if (static_cast<unsigned long>(idx) >= bound)
            continue;  // prevent out of bounds in LU-SGS kernels if more than 1 mpi task
          flat_idx.push_back(static_cast<su2uint>(idx));
        }
        group_ptr.push_back(static_cast<su2uint>(flat_idx.size()));
      }
      return GPUMemoryAllocation::gpu_alloc_cpy(flat_idx.data(), flat_idx.size() * sizeof(su2uint));
    };

    if (lu_sgs_on_device) {
      // get the zero-filled sparse pattern for the LU-SGS
      const auto& pat_lusgs = geometry->GetSparsePattern(type, 0);

      /*--- Compute the levels using the lower pattern for the forward pass and
       * reverse the levels for the backward pass. This works if L and U are symmetric, to be verified ---*/
      auto levels_lusgs = computeLevels(pat_lusgs.l);

      /*--- Flatten levels_lusgs. It drives both triangular solves on the device. ---*/
      d_precond_level_idx = FlattenGroupToDevice(levels_lusgs, precond_level_ptr, nPointDomain, nPointDomain);
    }

    if (ilu_needed) {
      /*--- The factors are built and used on the device, only the pattern and the level table
       * are uploaded (once, here) because they do not change. ---*/
      gpu_ilu.nnz_l = ilu.nnz_l;
      gpu_ilu.nnz_u = ilu.nnz_u;
      GPUAllocAndInit(gpu_ilu.d, nPointDomain * nVar * nEqn);
      GPUAllocAndInit(gpu_ilu.l, ilu.nnz_l * nVar * nEqn);
      GPUAllocAndInit(gpu_ilu.u, ilu.nnz_u * nVar * nEqn);
      GPUAllocAndCopy(gpu_ilu.row_ptr_l, ilu.row_ptr_l, nPointDomain + 1);
      GPUAllocAndCopy(gpu_ilu.col_ind_l, ilu.col_ind_l, ilu.nnz_l);
      GPUAllocAndCopy(gpu_ilu.row_ptr_u, ilu.row_ptr_u, nPointDomain + 1);
      GPUAllocAndCopy(gpu_ilu.col_ind_u, ilu.col_ind_u, ilu.nnz_u);

      /*--- Flatten the coloring, the index type differs from the one of the pattern. It drives
       * the factorization on the device. ---*/
      d_ilu_color_idx = FlattenGroupToDevice(color_ilu, ilu_color_ptr, nPointDomain);

      if (ilu_rcm) {
        d_ilu_perm = GPUMemoryAllocation::gpu_alloc_cpy<su2uint>(ilu_perm.data(), ilu_perm.size() * sizeof(su2uint));
        d_ilu_map_l = GPUMemoryAllocation::gpu_alloc_cpy<su2uint>(ilu_map_l_host.data(),
                                                                  ilu_map_l_host.size() * sizeof(su2uint));
        d_ilu_map_u = GPUMemoryAllocation::gpu_alloc_cpy<su2uint>(ilu_map_u_host.data(),
                                                                  ilu_map_u_host.size() * sizeof(su2uint));
      }

      /*--- Flatten levels_ilu the same way. It drives both triangular solves on the device. The
       * levels span all points (halos too) but the device ILU arrays are domain-only, so halo rows
       * must be dropped, as for LU-SGS above. ---*/
      d_precond_level_idx = FlattenGroupToDevice(levels_ilu, precond_level_ptr, nPointDomain, nPointDomain);

      /*--- Optional diagnostics (SU2_GPU_ILU_STATS=1), printed once per matrix by the master rank.
       * Read-only: it only looks at the host-side level and color tables. ---*/
      if (rank == MASTER_NODE && std::getenv("SU2_GPU_ILU_STATS") != nullptr) {
        auto describe = [](const std::vector<su2uint>& ptr, const char* what) {
          std::vector<unsigned long> w;
          for (size_t i = 0; i + 1 < ptr.size(); ++i) w.push_back(ptr[i + 1] - ptr[i]);
          if (w.empty()) return;
          auto sorted = w;
          std::sort(sorted.begin(), sorted.end());
          std::ostringstream os;
          os << "GPU ILU STATS " << what << ": count=" << w.size() << " min=" << sorted.front()
             << " median=" << sorted[sorted.size() / 2] << " max=" << sorted.back();
          /*--- Number of groups narrower than 80 SMs x {1,16,32,64} rows. ---*/
          for (unsigned long t : {80ul, 1280ul, 2560ul, 5120ul}) {
            os << " n(<" << t << ")=" << std::count_if(w.begin(), w.end(), [t](unsigned long x) { return x < t; });
          }
          /*--- log2 histogram: bin k holds widths in [2^k, 2^(k+1)). ---*/
          std::vector<unsigned long> bins(32, 0);
          for (auto x : w) {
            unsigned k = 0;
            while ((x >> (k + 1)) != 0) ++k;
            ++bins[k];
          }
          os << " log2hist=";
          for (unsigned k = 0; k < 32; ++k)
            if (bins[k]) os << "[" << (1ul << k) << ":" << bins[k] << "]";
          cout << os.str() << endl;
          if (std::string(what) == "colors") {
            std::ostringstream oc;
            oc << "GPU ILU STATS color widths:";
            for (auto x : w) oc << " " << x;
            cout << oc.str() << endl;
          }
        };
        cout << "GPU ILU STATS matrix: nVar=" << nVar << " nPointDomain=" << nPointDomain
             << " nnzL/row=" << double(ilu.nnz_l) / nPointDomain << " nnzU/row=" << double(ilu.nnz_u) / nPointDomain
             << " nnzL=" << ilu.nnz_l << " nnzU=" << ilu.nnz_u << " fill=" << ilu_fill_in
             << " sweeps=" << ilu_gpu_sweeps << endl;
        describe(precond_level_ptr, "levels");
        describe(ilu_color_ptr, "colors");
      }
    }
  }

  StartupProfile::Mark("CSysMatrix: device preconditioner tables");

  /*--- Thread parallel initialization. ---*/

  int num_threads = omp_get_max_threads();

  /*--- Set suitable chunk sizes for light static for loops, and heavy
   dynamic ones, such that threads are approximately evenly loaded. ---*/
  omp_light_size = computeStaticChunkSize(nPoint * nVar * nEqn, num_threads, OMP_MAX_SIZE_L);
  omp_heavy_size = computeStaticChunkSize(nPointDomain, num_threads, OMP_MAX_SIZE_H);

  omp_num_parts = config->GetLinear_Solver_Prec_Threads();
  if (omp_num_parts == 0) omp_num_parts = num_threads;

  /*--- This is akin to the row_ptr. ---*/
  omp_partitions = new unsigned long[omp_num_parts + 1];
  for (unsigned long i = 0; i <= omp_num_parts; ++i) omp_partitions[i] = nPointDomain;

  /*--- Work estimate based on non-zeros to produce balanced partitions. ---*/

  /*--- Cumulative nnz up to row iPoint for the preconditioner's LDU pattern. ---*/
  auto nnz_up_to = [&](unsigned long iPoint) -> unsigned long {
    if (ilu_needed) return ilu.row_ptr_l[iPoint] + iPoint + ilu.row_ptr_u[iPoint];
    return mat.row_ptr_l[iPoint] + iPoint + mat.row_ptr_u[iPoint];
  };
  const auto nnz_prec = nnz_up_to(nPointDomain);
  const auto nnz_per_part = roundUpDiv(nnz_prec, omp_num_parts);

  for (auto iPoint = 0ul, part = 0ul; iPoint < nPointDomain; ++iPoint) {
    if (nnz_up_to(iPoint) >= part * nnz_per_part) omp_partitions[part++] = iPoint;
  }

  for (unsigned long thread = 0; thread < omp_num_parts; ++thread) {
    const auto begin = omp_partitions[thread];
    const auto end = omp_partitions[thread + 1];
    if (begin == end) {
      cout << "WARNING: Redundant thread has been detected. Performance could be impacted due to low number of nodes "
              "per thread."
           << endl;
      break;
    }
  }

  /*--- Generate MKL Kernels ---*/

#ifdef USE_MKL
  using mkl = mkl_jit_wrapper<ScalarType>;
  mkl::create_gemm(&MatrixMatrixProductJitter, MKL_ROW_MAJOR, MKL_NOTRANS, MKL_NOTRANS, nVar, nVar, nVar, 1.0, nVar,
                   nVar, 0.0, nVar);
  MatrixMatrixProductKernel = mkl::get_gemm(MatrixMatrixProductJitter);

  mkl::create_gemm(&MatrixVectorProductJitterBetaZero, MKL_COL_MAJOR, MKL_NOTRANS, MKL_NOTRANS, 1, nVar, nEqn, 1.0, 1,
                   nEqn, 0.0, 1);
  MatrixVectorProductKernelBetaZero = mkl::get_gemm(MatrixVectorProductJitterBetaZero);

  mkl::create_gemm(&MatrixVectorProductJitterBetaOne, MKL_COL_MAJOR, MKL_NOTRANS, MKL_NOTRANS, 1, nVar, nEqn, 1.0, 1,
                   nEqn, 1.0, 1);
  MatrixVectorProductKernelBetaOne = mkl::get_gemm(MatrixVectorProductJitterBetaOne);

  mkl::create_gemm(&MatrixVectorProductJitterAlphaMinusOne, MKL_COL_MAJOR, MKL_NOTRANS, MKL_NOTRANS, 1, nVar, nEqn,
                   -1.0, 1, nEqn, 1.0, 1);
  MatrixVectorProductKernelAlphaMinusOne = mkl::get_gemm(MatrixVectorProductJitterAlphaMinusOne);
#endif
}

template <class T>
void CSysMatrixComms::Initiate(const CSysVector<T>& x, CGeometry* geometry, const CConfig* config,
                               MPI_QUANTITIES commType) {
  SU2_ZONE_SCOPED
  if (geometry->nP2PSend == 0) return;

  /*--- Local variables ---*/

  const unsigned short COUNT_PER_POINT = x.GetNVar();
  const auto MPI_TYPE = geometry->GetCommType<T>();

  /*--- Create a boolean for reversing the order of comms. ---*/

  const bool reverse = (commType == MPI_QUANTITIES::SOLUTION_MATRIXTRANS);

  /*--- Set the size of the data packet and type depending on quantity. ---*/

  switch (commType) {
    case MPI_QUANTITIES::SOLUTION_MATRIX:
    case MPI_QUANTITIES::SOLUTION_MATRIXTRANS:
      break;
    default:
      SU2_MPI::Error("Unrecognized quantity for point-to-point MPI comms.", CURRENT_FUNCTION);
      break;
  }

  /*--- Check to make sure we have created a large enough buffer
   for these comms during preprocessing. This is only for the su2double
   buffer. It will be reallocated whenever we find a larger count
   per point. After the first cycle of comms, this should be inactive. ---*/

  geometry->AllocateP2PComms(COUNT_PER_POINT);

  /*--- Load the specified quantity from the solver into the generic
   communication buffer in the geometry class. ---*/

  /*--- Post all non-blocking recvs first before sends. ---*/

  geometry->PostP2PRecvs(geometry, config, MPI_TYPE, COUNT_PER_POINT, reverse);

  for (auto iMessage = 0; iMessage < geometry->nP2PSend; iMessage++) {
    switch (commType) {
      case MPI_QUANTITIES::SOLUTION_MATRIX: {
        auto* bufDSend = geometry->GetP2PSendBuf<T>();

        /*--- Get the offset for the start of this message. ---*/

        const auto msg_offset = geometry->nPoint_P2PSend[iMessage];

        /*--- Total count can include multiple pieces of data per point. ---*/

        const auto nSend = (geometry->nPoint_P2PSend[iMessage + 1] - geometry->nPoint_P2PSend[iMessage]);

        SU2_OMP_FOR_STAT(CSysMatrix<T>::OMP_MIN_SIZE)
        for (auto iSend = 0; iSend < nSend; iSend++) {
          /*--- Get the local index for this communicated data. ---*/

          const auto iPoint = geometry->Local_Point_P2PSend[msg_offset + iSend];

          /*--- Compute the offset in the recv buffer for this point. ---*/

          const auto buf_offset = (msg_offset + iSend) * COUNT_PER_POINT;

          /*--- Load the buffer with the data to be sent. ---*/

          for (auto iVar = 0ul; iVar < x.GetNVar(); iVar++) bufDSend[buf_offset + iVar] = x(iPoint, iVar);
        }
        END_SU2_OMP_FOR
        break;
      }

      case MPI_QUANTITIES::SOLUTION_MATRIXTRANS: {
        /*--- We are going to communicate in reverse, so we use the
         recv buffer for the send instead. Also, all of the offsets
         and counts are derived from the recv data structures. ---*/
        auto* bufDSend = geometry->GetP2PRecvBuf<T>();

        /*--- Get the offset for the start of this message. ---*/

        const auto msg_offset = geometry->nPoint_P2PRecv[iMessage];

        /*--- Total count can include multiple pieces of data per point. ---*/

        const auto nSend = (geometry->nPoint_P2PRecv[iMessage + 1] - geometry->nPoint_P2PRecv[iMessage]);

        SU2_OMP_FOR_STAT(CSysMatrix<T>::OMP_MIN_SIZE)
        for (auto iSend = 0; iSend < nSend; iSend++) {
          /*--- Get the local index for this communicated data. Here we
           again use the recv structure to find the send point, since
           the usual recv points are now the senders in reverse mode. ---*/

          const auto iPoint = geometry->Local_Point_P2PRecv[msg_offset + iSend];

          /*--- Compute the offset in the recv buffer for this point. ---*/

          const auto buf_offset = (msg_offset + iSend) * COUNT_PER_POINT;

          /*--- Load the buffer with the data to be sent. ---*/

          for (auto iVar = 0ul; iVar < x.GetNVar(); iVar++) bufDSend[buf_offset + iVar] = x(iPoint, iVar);
        }
        END_SU2_OMP_FOR
        break;
      }

      default:
        SU2_MPI::Error("Unrecognized quantity for point-to-point MPI comms.", CURRENT_FUNCTION);
        break;
    }

    /*--- Launch the point-to-point MPI send for this message. ---*/

    geometry->PostP2PSends(geometry, config, MPI_TYPE, COUNT_PER_POINT, iMessage, reverse);
  }
}

template <class T>
void CSysMatrixComms::Complete(CSysVector<T>& x, CGeometry* geometry, const CConfig* config, MPI_QUANTITIES commType) {
  SU2_ZONE_SCOPED
  if (geometry->nP2PRecv == 0) return;

  /*--- Local variables ---*/

  const unsigned short COUNT_PER_POINT = x.GetNVar();

  /*--- Global status so all threads can see the result of Waitany. ---*/
  static typename SelectMPIWrapper<T>::W::Status status;
  int ind;

  /*--- Store the data that was communicated into the appropriate
   location within the local class data structures. ---*/

  for (auto iMessage = 0; iMessage < geometry->nP2PRecv; iMessage++) {
    /*--- For efficiency, recv the messages dynamically based on
     the order they arrive. ---*/

    SU2_OMP_SAFE_GLOBAL_ACCESS(
        SelectMPIWrapper<T>::W::Waitany(geometry->nP2PRecv, geometry->GetP2PRecvReq<T>(), &ind, &status);)

    /*--- Once we have recv'd a message, get the source rank. ---*/

    const auto source = status.MPI_SOURCE;

    switch (commType) {
      case MPI_QUANTITIES::SOLUTION_MATRIX: {
        const auto* bufDRecv = geometry->GetP2PRecvBuf<T>();

        /*--- We know the offsets based on the source rank. ---*/

        const auto jRecv = geometry->P2PRecv2Neighbor[source];

        /*--- Get the offset for the start of this message. ---*/

        const auto msg_offset = geometry->nPoint_P2PRecv[jRecv];

        /*--- Get the number of packets to be received in this message. ---*/

        const auto nRecv = (geometry->nPoint_P2PRecv[jRecv + 1] - geometry->nPoint_P2PRecv[jRecv]);

        SU2_OMP_FOR_STAT(CSysMatrix<T>::OMP_MIN_SIZE)
        for (auto iRecv = 0; iRecv < nRecv; iRecv++) {
          /*--- Get the local index for this communicated data. ---*/

          const auto iPoint = geometry->Local_Point_P2PRecv[msg_offset + iRecv];

          /*--- Compute the offset in the recv buffer for this point. ---*/

          const auto buf_offset = (msg_offset + iRecv) * COUNT_PER_POINT;

          /*--- Store the data correctly depending on the quantity. ---*/

          for (auto iVar = 0ul; iVar < x.GetNVar(); iVar++)
            x(iPoint, iVar) = CSysMatrix<T>::template ActiveAssign<T>(bufDRecv[buf_offset + iVar]);
        }
        END_SU2_OMP_FOR
        break;
      }

      case MPI_QUANTITIES::SOLUTION_MATRIXTRANS: {
        /*--- We are going to communicate in reverse, so we use the
         send buffer for the recv instead. Also, all of the offsets
         and counts are derived from the send data structures. ---*/

        const auto* bufDRecv = geometry->GetP2PSendBuf<T>();

        /*--- We know the offsets based on the source rank. ---*/

        const auto jRecv = geometry->P2PSend2Neighbor[source];

        /*--- Get the offset for the start of this message. ---*/

        const auto msg_offset = geometry->nPoint_P2PSend[jRecv];

        /*--- Get the number of packets to be received in this message. ---*/

        const auto nRecv = (geometry->nPoint_P2PSend[jRecv + 1] - geometry->nPoint_P2PSend[jRecv]);

        SU2_OMP_FOR_STAT(CSysMatrix<T>::OMP_MIN_SIZE)
        for (auto iRecv = 0; iRecv < nRecv; iRecv++) {
          /*--- Get the local index for this communicated data. ---*/

          const auto iPoint = geometry->Local_Point_P2PSend[msg_offset + iRecv];

          /*--- Compute the offset in the recv buffer for this point. ---*/

          const auto buf_offset = (msg_offset + iRecv) * COUNT_PER_POINT;

          /*--- Update receiving point. ---*/

          for (auto iVar = 0ul; iVar < x.GetNVar(); iVar++)
            x(iPoint, iVar) += CSysMatrix<T>::template ActiveAssign<T>(bufDRecv[buf_offset + iVar]);
        }
        END_SU2_OMP_FOR
        break;
      }

      default:
        SU2_MPI::Error("Unrecognized quantity for point-to-point MPI comms.", CURRENT_FUNCTION);
        break;
    }
  }

  /*--- Verify that all non-blocking point-to-point sends have finished.
   Note that this should be satisfied, as we have received all of the
   data in the loop above at this point. ---*/

#ifdef HAVE_MPI
  SU2_OMP_SAFE_GLOBAL_ACCESS(
      SelectMPIWrapper<T>::W::Waitall(geometry->nP2PSend, geometry->GetP2PSendReq<T>(), MPI_STATUS_IGNORE);)
#endif
}

template <class ScalarType>
void CSysMatrix<ScalarType>::QuantizeDiagonalBlocks() {
  SU2_ZONE_SCOPED

  if (!quantized_mode) return;

  if (useCuda) {
#ifdef SU2_ENABLE_CUDA_KERNELS
    if constexpr (su2_gpu_capable_v<ScalarType>) {
      /*--- gpu.d is already on the device - HtDTransfer() uploads it unconditionally, since
       * Jacobi's own build needs the full precision diagonal regardless of quantization - so
       * quantize straight from it here instead of quantizing on the host and uploading the
       * result. ---*/
      SU2_DEVICE_REGION(QuantizeDiagonalBlocksGPU();)
      return;
    } else {
      GPUNotAvailable(CURRENT_FUNCTION);
    }
#else
    GPUNotAvailable(CURRENT_FUNCTION);
#endif
  }

  /*--- Q_LU_SGS / Q_JACOBI / Q_IDENTITY: L/U were quantized during assembly; only the diagonal needs quantization
   * now. ---*/
  SU2_OMP_FOR_DYN(omp_heavy_size)
  for (auto i = 0ul; i < nPointDomain; ++i)
    QuantizeBlock(&mat.d[i * nVar * nVar], &q_scale.d[i * nVar], &q_blocks.d[i * nVar * nVar]);
  END_SU2_OMP_FOR
}

template <class ScalarType>
void CSysMatrix<ScalarType>::SetValZero() {
  SU2_ZONE_SCOPED
  const auto nThreads = static_cast<unsigned long>(omp_get_num_threads());
  const auto iThread = static_cast<unsigned long>(omp_get_thread_num());

  auto zeroChunk = [&](auto* arr, unsigned long n) {
    if (n == 0) return;
    const auto chunk = roundUpDiv(n, nThreads);
    const auto begin = min<size_t>(chunk * iThread, n);
    const auto mySize = min<size_t>(chunk, n - begin) * sizeof(std::remove_pointer_t<decltype(arr)>);
    if (mySize) memset(&arr[begin], 0, mySize);
  };
  zeroChunk(mat.d, nPoint * nVar * nEqn);
  if (!quantized_mode) {
    zeroChunk(mat.l, mat.nnz_l * nVar * nEqn);
    zeroChunk(mat.u, mat.nnz_u * nVar * nEqn);
  } else {
    zeroChunk(q_scale.l, mat.nnz_l * nVar);
    zeroChunk(q_scale.u, mat.nnz_l * nVar);
    zeroChunk(q_blocks.l, mat.nnz_l * nVar * nEqn);
    zeroChunk(q_blocks.u, mat.nnz_u * nVar * nEqn);
  }
  SU2_OMP_BARRIER
}

template <class ScalarType>
void CSysMatrix<ScalarType>::SetValDiagonalZero() {
  SU2_ZONE_SCOPED
  SU2_OMP_FOR_STAT(omp_heavy_size)
  for (auto iVar = 0ul; iVar < nPointDomain * nVar * nEqn; ++iVar) mat.d[iVar] = 0;
  END_SU2_OMP_FOR
}

template <class ScalarType>
void CSysMatrix<ScalarType>::GaussElimination(ScalarType* matrix, ScalarType* vec) const {
#ifdef USE_MKL_LAPACK
  // With MKL_DIRECT_CALL enabled, this is significantly faster than native code on Intel Architectures.
  lapack_int ipiv[MAXNVAR];
  if constexpr (std::is_same_v<ScalarType, double>) {
    LAPACKE_dgetrf(LAPACK_ROW_MAJOR, nVar, nVar, matrix, nVar, ipiv);
    LAPACKE_dgetrs(LAPACK_ROW_MAJOR, 'N', nVar, 1, matrix, nVar, ipiv, vec, 1);
  } else {
    static_assert(std::is_same_v<ScalarType, float>, "ScalarType not handled");
    LAPACKE_sgetrf(LAPACK_ROW_MAJOR, nVar, nVar, matrix, nVar, ipiv);
    LAPACKE_sgetrs(LAPACK_ROW_MAJOR, 'N', nVar, 1, matrix, nVar, ipiv, vec, 1);
  }
#else
#define A(I, J) matrix[(I)*nVar + (J)]

  /*--- Transform system in Upper Matrix ---*/

  for (auto iVar = 1ul; iVar < nVar; iVar++) {
    for (auto jVar = 0ul; jVar < iVar; jVar++) {
      /*--- Regularize pivot if too small to prevent divide-by-zero ---*/
      RegularizePivot(A(jVar, jVar), jVar, jVar, "DEBUG GaussElimination");

      ScalarType weight = A(iVar, jVar) / A(jVar, jVar);

      for (auto kVar = jVar; kVar < nVar; kVar++) A(iVar, kVar) -= weight * A(jVar, kVar);
      vec[iVar] -= weight * vec[jVar];
    }
  }

  /*--- Backwards substitution ---*/
  for (auto iVar = nVar; iVar > 0ul;) {
    iVar--;  // unsigned type
    for (auto jVar = iVar + 1; jVar < nVar; jVar++) vec[iVar] -= A(iVar, jVar) * vec[jVar];

    /*--- Regularize diagonal if too small ---*/
    RegularizePivot(A(iVar, iVar), iVar, iVar, "DEBUG GaussElimination backsubst");

    vec[iVar] /= A(iVar, iVar);
  }
#undef A
#endif
}

template <class ScalarType>
void CSysMatrix<ScalarType>::MatrixInverse(ScalarType* matrix, ScalarType* inverse) const {
  /*--- This is a generalization of Gaussian elimination for multiple rhs' (the basis vectors).
   We could call "GaussElimination" multiple times or fully generalize it for multiple rhs,
   the performance of both routines would suffer in both cases without the use of exotic templating.
   And so it feels reasonable to have some duplication here. ---*/

  assert((matrix != inverse) && "Output cannot be the same as the input.");

  /*--- Inversion ---*/
#ifdef USE_MKL_LAPACK
  // With MKL_DIRECT_CALL enabled, this is significantly faster than native code on Intel Architectures.
#define M(I, J) inverse[(I)*nVar + (J)]

  /*--- Initialize the inverse with the identity, LAPACKE_?getrs solves for it as the rhs. ---*/
  for (auto iVar = 0ul; iVar < nVar; iVar++)
    for (auto jVar = 0ul; jVar < nVar; jVar++) M(iVar, jVar) = ScalarType(iVar == jVar);
#undef M

  lapack_int ipiv[MAXNVAR];
  if constexpr (std::is_same_v<ScalarType, double>) {
    LAPACKE_dgetrf(LAPACK_ROW_MAJOR, nVar, nVar, matrix, nVar, ipiv);
    LAPACKE_dgetrs(LAPACK_ROW_MAJOR, 'N', nVar, nVar, matrix, nVar, ipiv, inverse, nVar);
  } else {
    static_assert(std::is_same_v<ScalarType, float>, "ScalarType not handled");
    LAPACKE_sgetrf(LAPACK_ROW_MAJOR, nVar, nVar, matrix, nVar, ipiv);
    LAPACKE_sgetrs(LAPACK_ROW_MAJOR, 'N', nVar, nVar, matrix, nVar, ipiv, inverse, nVar);
  }
#else
  /*--- Shared with the device implementation, see CMatrixInverse.hpp. ---*/
  SU2_LinAlg::MatrixInverse(nVar, matrix, inverse);
#endif
}

template <class ScalarType>
void CSysMatrix<ScalarType>::DeleteValsRowi(unsigned long block_i, unsigned long row) {
  SU2_ZONE_SCOPED
  const auto blkSz = nVar * nEqn;

#ifdef SU2_ENABLE_CUDA_KERNELS
  if constexpr (su2_gpu_capable_v<ScalarType>) {
    if (record_deletes) RecordRowDelete(block_i, row);
  }
#endif

  auto* d = &mat.d[block_i * blkSz];
  for (auto iVar = 0u; iVar < nEqn; iVar++) d[row * nEqn + iVar] = 0.0;
  d[row * nEqn + row] = 1.0;

  if (quantized_mode) {
    for (auto k = mat.row_ptr_l[block_i]; k < mat.row_ptr_l[block_i + 1]; ++k) {
      for (auto iVar = 0u; iVar < nEqn; iVar++) q_blocks.l[k * blkSz + row * nEqn + iVar] = 0;
    }
    for (auto k = mat.row_ptr_u[block_i]; k < mat.row_ptr_u[block_i + 1]; ++k) {
      for (auto iVar = 0u; iVar < nEqn; iVar++) q_blocks.u[k * blkSz + row * nEqn + iVar] = 0;
    }
  } else {
    for (auto k = mat.row_ptr_l[block_i]; k < mat.row_ptr_l[block_i + 1]; ++k) {
      for (auto iVar = 0u; iVar < nEqn; iVar++) mat.l[k * blkSz + row * nEqn + iVar] = 0;
    }
    for (auto k = mat.row_ptr_u[block_i]; k < mat.row_ptr_u[block_i + 1]; ++k) {
      for (auto iVar = 0u; iVar < nEqn; iVar++) mat.u[k * blkSz + row * nEqn + iVar] = 0;
    }
  }
}

template <class ScalarType>
void CSysMatrix<ScalarType>::MatrixVectorProduct(const CSysVector<ScalarType>& vec, CSysVector<ScalarType>& prod,
                                                 CGeometry* geometry, const CConfig* config) const {
  SU2_ZONE_SCOPED

  if (useCuda) {
#ifdef SU2_ENABLE_CUDA_KERNELS
    if constexpr (su2_gpu_capable_v<ScalarType>) {
      BEGIN_SU2_DEVICE_REGION
      MatrixVectorProductGPU(vec, prod, geometry, config);
      END_SU2_DEVICE_REGION
      return;
    } else {
      GPUNotAvailable(CURRENT_FUNCTION);
    }
#else
    GPUNotAvailable(CURRENT_FUNCTION);
#endif
  }

  /*--- Some checks for consistency between CSysMatrix and the CSysVector<ScalarType>s ---*/
#ifndef NDEBUG
  if ((nEqn != vec.GetNVar()) || (nVar != prod.GetNVar())) {
    SU2_MPI::Error("nVar values incompatible.", CURRENT_FUNCTION);
  }
  if (nPoint != prod.GetNBlk()) {
    SU2_MPI::Error("nPoint and nBlk values incompatible.", CURRENT_FUNCTION);
  }
#endif

  /*--- OpenMP parallelization. First need to make view of vectors
   *    consistent, a barrier is implicit at the end of FOR section
   *    (and it is required before master thread communicates). ---*/

  SU2_OMP_BARRIER

  if (quantized_mode) {
    SU2_OMP_FOR_DYN(omp_heavy_size)
    for (auto row_i = 0ul; row_i < nPointDomain; row_i++) {
      QuantizedRowProduct(vec, row_i, &prod[row_i * nVar]);
    }
    END_SU2_OMP_FOR
  } else {
    SU2_OMP_FOR_DYN(omp_heavy_size)
    for (auto row_i = 0ul; row_i < nPointDomain; row_i++) {
      RowProduct(vec, row_i, &prod[row_i * nVar]);
    }
    END_SU2_OMP_FOR
  }

  /*--- MPI Parallelization. ---*/

  CSysMatrixComms::Initiate(prod, geometry, config);
  CSysMatrixComms::Complete(prod, geometry, config);
}

template <class ScalarType>
void CSysMatrix<ScalarType>::BuildJacobiPreconditioner() {
  SU2_ZONE_SCOPED

  /*--- Independent of invM (reads/quantizes mat.d, a no-op unless quantized_mode); done first,
   * unconditionally, so it runs whichever branch below builds invM (in particular the
   * jacobi_on_device one, which returns early). ---*/
  QuantizeDiagonalBlocks();

  if (jacobi_on_device) {
#ifdef SU2_ENABLE_CUDA_KERNELS
    if constexpr (su2_gpu_capable_v<ScalarType>) {
      SU2_DEVICE_REGION(BuildJacobiPreconditionerGPU();)
      return;
    } else {
      GPUNotAvailable(CURRENT_FUNCTION);
    }
#else
    GPUNotAvailable(CURRENT_FUNCTION);
#endif
  }

  /*--- Build Jacobi preconditioner (M = D), compute and store the inverses of the diagonal blocks. ---*/
  SU2_OMP_FOR_DYN(omp_heavy_size)
  for (unsigned long iPoint = 0; iPoint < nPointDomain; iPoint++)
    InverseDiagonalBlock(iPoint, &(invM[iPoint * nVar * nVar]));
  END_SU2_OMP_FOR
}

template <class ScalarType>
void CSysMatrix<ScalarType>::ComputeJacobiPreconditioner(const CSysVector<ScalarType>& vec,
                                                         CSysVector<ScalarType>& prod, CGeometry* geometry,
                                                         const CConfig* config) const {
  SU2_ZONE_SCOPED

  if (useCuda) {
#ifdef SU2_ENABLE_CUDA_KERNELS
    if constexpr (su2_gpu_capable_v<ScalarType>) {
      SU2_DEVICE_REGION(ComputeJacobiPreconditionerGPU(vec, prod, geometry, config);)
      return;
    } else {
      GPUNotAvailable(CURRENT_FUNCTION);
    }
#else
    GPUNotAvailable(CURRENT_FUNCTION);
#endif
  }

  /*--- Apply Jacobi preconditioner, y = D^{-1} * x, the inverse of the diagonal is already known. ---*/
  SU2_OMP_BARRIER
  SU2_OMP_FOR_DYN(omp_heavy_size)
  for (unsigned long iPoint = 0; iPoint < nPointDomain; iPoint++)
    MatrixVectorProduct(&(invM[iPoint * nVar * nVar]), &vec[iPoint * nVar], &prod[iPoint * nVar]);
  END_SU2_OMP_FOR

  /*--- MPI Parallelization ---*/
  CSysMatrixComms::Initiate(prod, geometry, config);
  CSysMatrixComms::Complete(prod, geometry, config);
}

template <class ScalarType>
void CSysMatrix<ScalarType>::BuildILUPreconditioner() {
  SU2_ZONE_SCOPED

  if (useCuda) {
#ifdef SU2_ENABLE_CUDA_KERNELS
    if constexpr (su2_gpu_capable_v<ScalarType>) {
      SU2_DEVICE_REGION(BuildILUPreconditionerGPU();)
      return;
    } else {
      GPUNotAvailable(CURRENT_FUNCTION);
    }
#else
    GPUNotAvailable(CURRENT_FUNCTION);
#endif
  }

  const auto blockSize = nVar * nVar;
  ScalarType Lij[MAXNVAR * MAXNVAR], Lij_Ujk[MAXNVAR * MAXNVAR];

  /*--- Helper to copy block matrix to compute factorization in-place. ---*/
  auto InitIluRow = [&](const auto iPoint) {
    MatrixCopy(&mat.d[iPoint * blockSize], &ilu.d[iPoint * blockSize]);

    if (ilu_fill_in == 0) {
      /*--- ILU0: Same sparse pattern, copy L and U blocks directly. ---*/
      auto copy = [&](const su2uint* row_ptr, const ScalarType* mat, ScalarType* ilu) {
        const unsigned long begin = row_ptr[iPoint] * blockSize;
        const unsigned long end = row_ptr[iPoint + 1] * blockSize;
        SU2_OMP_SIMD
        for (auto k = begin; k < end; ++k) ilu[k] = mat[k];
      };
      copy(ilu.row_ptr_l, mat.l, ilu.l);
      copy(ilu.row_ptr_u, mat.u, ilu.u);
      return;
    }
    /*--- ILUn: Merge-scan L and U via shared lambda. ---*/
    auto scatterPart = [&](const su2uint* mat_row_ptr, const su2uint* mat_col_ind, const ScalarType* mat_vals,
                           const su2uint* ilu_row_ptr, const su2uint* ilu_col_ind, ScalarType* ilu_vals) {
      auto km = mat_row_ptr[iPoint], km_end = mat_row_ptr[iPoint + 1];
      for (auto k = ilu_row_ptr[iPoint]; k < ilu_row_ptr[iPoint + 1]; ++k) {
        const auto jPoint = ilu_col_ind[k];
        while (km < km_end && mat_col_ind[km] < jPoint) ++km;
        if (km < km_end && mat_col_ind[km] == jPoint) {
          MatrixCopy(&mat_vals[km * blockSize], &ilu_vals[k * blockSize]);
        } else {
          ZeroMatrix(&ilu_vals[k * blockSize]);
        }
      }
    };
    scatterPart(mat.row_ptr_l, mat.col_ind_l, mat.l, ilu.row_ptr_l, ilu.col_ind_l, ilu.l);
    scatterPart(mat.row_ptr_u, mat.col_ind_u, mat.u, ilu.row_ptr_u, ilu.col_ind_u, ilu.u);
  };

  /*--- Update one row of the LU matrix. ---*/
  auto BuildIluRow = [&](const auto iPoint, const auto begin, const auto end) {
    /*--- For this row (unknown), loop over its lower diagonal entries. ---*/

    for (auto kl = ilu.row_ptr_l[iPoint]; kl < ilu.row_ptr_l[iPoint + 1]; ++kl) {
      /*--- jPoint is the column index (jPoint < iPoint). ---*/

      const auto jPoint = ilu.col_ind_l[kl];

      /*--- We only care about the sub matrix within "begin" and "end-1". ---*/

      if (jPoint < begin) continue;

      /*--- Multiply the block by the inverse of the corresponding diagonal block. ---*/

      auto* Block_ij = &ilu.l[kl * blockSize];
      const auto* invUjj = &ilu.d[jPoint * blockSize];
      MatrixMatrixProduct(Block_ij, invUjj, Lij);

      /*--- Lij holds Aij*inv(Ujj). Jump to the upper part of the jPoint row. ---*/

      for (auto ku = ilu.row_ptr_u[jPoint]; ku < ilu.row_ptr_u[jPoint + 1]; ++ku) {
        /*--- Get the column index (kPoint > jPoint). ---*/

        const auto kPoint = ilu.col_ind_u[ku];
        if (kPoint >= end) break;

        /*--- If Aik exists, update it: Aik -= Lij * Ujk ---*/

        auto* Block_ik = GetBlock_ILUMatrix(iPoint, kPoint);
        if (Block_ik == nullptr) continue;

        const auto* Ujk = &ilu.u[ku * blockSize];
        MatrixMatrixProduct(Lij, Ujk, Lij_Ujk);
        MatrixSubtraction(Block_ik, Lij_Ujk, Block_ik);
      }

      /*--- Store Lij in the lower triangular part. ---*/
      MatrixCopy(Lij, Block_ij);
    }

    /*--- Invert the diagonal entry, Uii, for the next rows. ---*/
    InvertDiagonalBlockILUMatrix(iPoint);
  };

  if (levels_ilu.empty()) {
    /*--- Each OMP thread will work on the submatrix defined from
     * row/col "begin" to row/col "end-1" (i.e. the range [begin,end[).
     * Which is exactly what the MPI-only implementation does. ---*/
    SU2_OMP_FOR_STAT(1)
    for (unsigned long thread = 0; thread < omp_num_parts; ++thread) {
      const auto begin = omp_partitions[thread];
      const auto end = omp_partitions[thread + 1];
      if (begin == end) continue;

      InitIluRow(begin);
      InvertDiagonalBlockILUMatrix(begin);

      for (auto iPoint = begin + 1; iPoint < end; iPoint++) {
        InitIluRow(iPoint);
        BuildIluRow(iPoint, begin, end);
      }
    }
    END_SU2_OMP_FOR
  } else {
    /*--- OMP threads work on each level together before moving to the next.
     * Levels are determined such that rows in a level only depend on rows
     * from previous levels. ---*/

    SU2_OMP_FOR_(schedule(static))
    for (auto k = 0ul; k < levels_ilu.getNumNonZeros(0); ++k) {
      const auto iPoint = levels_ilu.getInnerIdx(0, k);
      InitIluRow(iPoint);
      InvertDiagonalBlockILUMatrix(iPoint);
    }
    END_SU2_OMP_FOR

    for (auto level = 1ul; level < levels_ilu.getOuterSize(); ++level) {
      SU2_OMP_FOR_(schedule(static))
      for (auto k = 0ul; k < levels_ilu.getNumNonZeros(level); ++k) {
        const auto iPoint = levels_ilu.getInnerIdx(level, k);
        InitIluRow(iPoint);
        BuildIluRow(iPoint, 0ul, nPointDomain);
      }
      END_SU2_OMP_FOR
    }
  }
}

template <class ScalarType>
void CSysMatrix<ScalarType>::ComputeILUPreconditioner(const CSysVector<ScalarType>& vec, CSysVector<ScalarType>& prod,
                                                      CGeometry* geometry, const CConfig* config) const {
  SU2_ZONE_SCOPED

  if (useCuda) {
#ifdef SU2_ENABLE_CUDA_KERNELS
    if constexpr (su2_gpu_capable_v<ScalarType>) {
      SU2_DEVICE_REGION(ComputeILUPreconditionerGPU(vec, prod, geometry, config);)
      return;
    } else {
      GPUNotAvailable(CURRENT_FUNCTION);
    }
#else
    GPUNotAvailable(CURRENT_FUNCTION);
#endif
  }

  /*--- Coherent view of vectors. ---*/
  SU2_OMP_BARRIER

  const auto blockSize = nVar * nVar;

  /*--- Forward solve the system using the lower matrix entries
   * that were computed and stored during the ILU preprocessing.
   * Note that we are overwriting the prod vector as we go. ---*/

  auto ForwardSolve = [&](const auto iPoint, const auto begin) {
    for (auto iVar = 0ul; iVar < nVar; ++iVar) prod(iPoint, iVar) = vec(iPoint, iVar);

    for (auto kl = ilu.row_ptr_l[iPoint]; kl < ilu.row_ptr_l[iPoint + 1]; ++kl) {
      const auto jPoint = ilu.col_ind_l[kl];
      if (jPoint < begin) continue;
      MatrixVectorProductSub(&ilu.l[kl * blockSize], &prod[jPoint * nVar], &prod[iPoint * nVar]);
    }
  };

  auto BackwardSolve = [&](const auto iPoint, const auto end) {
    ScalarType aux_vec[MAXNVAR];
    for (auto iVar = 0ul; iVar < nVar; ++iVar) aux_vec[iVar] = prod(iPoint, iVar);

    const auto* invUii = &ilu.d[iPoint * blockSize];

    for (auto ku = ilu.row_ptr_u[iPoint]; ku < ilu.row_ptr_u[iPoint + 1]; ++ku) {
      const auto jPoint = ilu.col_ind_u[ku];
      if (jPoint >= end) break;
      const auto* Block_ij = &ilu.u[ku * blockSize];
      MatrixVectorProductSub(Block_ij, &prod[jPoint * nVar], aux_vec);
    }

    MatrixVectorProduct(invUii, aux_vec, &prod[iPoint * nVar]);
  };

  if (levels_ilu.empty()) {
    SU2_OMP_FOR_STAT(1)
    for (unsigned long thread = 0; thread < omp_num_parts; ++thread) {
      const auto begin = omp_partitions[thread];
      const auto end = omp_partitions[thread + 1];
      if (begin == end) continue;

      for (auto iPoint = begin; iPoint < end; ++iPoint) {
        ForwardSolve(iPoint, begin);
      }
      for (auto iPoint = end; iPoint > begin;) {
        --iPoint;  // unsigned type
        BackwardSolve(iPoint, end);
      }
    }
    END_SU2_OMP_FOR
  } else {
    for (auto level = 0ul; level < levels_ilu.getOuterSize(); ++level) {
      SU2_OMP_FOR_(schedule(static))
      for (auto k = 0ul; k < levels_ilu.getNumNonZeros(level); ++k) {
        const auto iPoint = levels_ilu.getInnerIdx(level, k);
        ForwardSolve(iPoint, 0ul);
      }
      END_SU2_OMP_FOR
    }
    for (auto level = levels_ilu.getOuterSize(); level > 0;) {
      --level;  // unsigned type
      SU2_OMP_FOR_(schedule(static))
      for (auto k = 0ul; k < levels_ilu.getNumNonZeros(level); ++k) {
        const auto iPoint = levels_ilu.getInnerIdx(level, k);
        BackwardSolve(iPoint, nPointDomain);
      }
      END_SU2_OMP_FOR
    }
  }

  /*--- MPI Parallelization ---*/

  CSysMatrixComms::Initiate(prod, geometry, config);
  CSysMatrixComms::Complete(prod, geometry, config);
}

template <class ScalarType>
void CSysMatrix<ScalarType>::BuildLU_SGSPreconditioner() {
  SU2_ZONE_SCOPED

  /*--- Quantize diagonal blocks if mode is active ---*/
  QuantizeDiagonalBlocks();

  /*--- if on GPU, precompute the inverse of the diagonal D. Otherwise, this is a no-op ---*/
  if (useCuda) {
#ifdef SU2_ENABLE_CUDA_KERNELS
    if constexpr (su2_gpu_capable_v<ScalarType>) {
      SU2_DEVICE_REGION(BuildLU_SGSPreconditionerGPU();)
      return;
    } else {
      GPUNotAvailable(CURRENT_FUNCTION);
    }
#else
    GPUNotAvailable(CURRENT_FUNCTION);
#endif
  }
}

template <class ScalarType>
void CSysMatrix<ScalarType>::ComputeLU_SGSPreconditioner(const CSysVector<ScalarType>& vec,
                                                         CSysVector<ScalarType>& prod, CGeometry* geometry,
                                                         const CConfig* config) const {
  SU2_ZONE_SCOPED

  if (useCuda) {
#ifdef SU2_ENABLE_CUDA_KERNELS
    if constexpr (su2_gpu_capable_v<ScalarType>) {
      /*--- Same sequence as below, but every sweep ends with the device halo exchange of prod. ---*/
      /*--- The braces are needed, without them only the first sweep is restricted to the master thread. ---*/
      BEGIN_SU2_DEVICE_REGION {
        ComputeLU_SGSForwardGPU(vec, prod, geometry, config);
        ComputeLU_SGSBackwardGPU(prod, geometry, config);
      }
      END_SU2_DEVICE_REGION
      return;
    } else {
      GPUNotAvailable(CURRENT_FUNCTION);
    }
#else
    GPUNotAvailable(CURRENT_FUNCTION);
#endif
  }

  /*--- First part of the symmetric iteration: (D+L).x* = b ---*/
  ComputeLU_SGSPreconditionerForward(vec, prod);

  /*--- MPI Parallelization ---*/

  CSysMatrixComms::Initiate(prod, geometry, config);
  CSysMatrixComms::Complete(prod, geometry, config);

  /*--- Second part of the symmetric iteration: (D+U).x_(1) = D.x* ---*/
  ComputeLU_SGSPreconditionerBackward(prod);

  /*--- MPI Parallelization ---*/

  CSysMatrixComms::Initiate(prod, geometry, config);
  CSysMatrixComms::Complete(prod, geometry, config);
}

template <class ScalarType>
void CSysMatrix<ScalarType>::ComputeLU_SGSPreconditionerForward(const CSysVector<ScalarType>& vec,
                                                                CSysVector<ScalarType>& prod) const {
  SU2_ZONE_SCOPED

  /*--- The device version (with its halo exchange) is dispatched by ComputeLU_SGSPreconditioner. ---*/
  assert(!useCuda);

  /*--- First part of the symmetric iteration: (D+L).x* = b ---*/

  /*--- Coherent view of vectors. ---*/
  SU2_OMP_BARRIER

  /*--- OpenMP Parallelization ---*/
  SU2_OMP_FOR_STAT(1)
  for (unsigned long thread = 0; thread < omp_num_parts; ++thread) {
    const auto begin = omp_partitions[thread];
    const auto end = omp_partitions[thread + 1];
    if (begin == end) continue;

    /*--- Each thread will work on the submatrix defined from row/col "begin"
     *    to row/col "end-1", except the last thread that also considers halos.
     *    This is NOT exactly equivalent to the MPI implementation on the same
     *    number of domains, for that we would need to define "thread-halos". ---*/

    ScalarType low_prod[MAXNVAR];

    if (quantized_mode) {
      for (auto iPoint = begin; iPoint < end; ++iPoint) {
        auto idx = iPoint * nVar;
        QuantizedLowerProduct(prod, iPoint, begin, low_prod);
        VectorSubtraction(&vec[idx], low_prod, &prod[idx]);
        QuantizedGaussElimination(iPoint, &prod[idx]);
      }
    } else {
      for (auto iPoint = begin; iPoint < end; ++iPoint) {
        auto idx = iPoint * nVar;
        LowerProduct(prod, iPoint, begin, low_prod);         // Compute L.x*
        VectorSubtraction(&vec[idx], low_prod, &prod[idx]);  // Compute y = b - L.x*
        GaussElimination(iPoint, &prod[idx]);                // Solve D.x* = y
      }
    }
  }
  END_SU2_OMP_FOR
}

template <class ScalarType>
void CSysMatrix<ScalarType>::ComputeLU_SGSPreconditionerBackward(CSysVector<ScalarType>& prod) const {
  SU2_ZONE_SCOPED

  /*--- Second part of the symmetric iteration: (D+U).x_(1) = D.x* ---*/

  /*--- The device version (with its halo exchange) is dispatched by ComputeLU_SGSPreconditioner. ---*/
  assert(!useCuda);

  /*--- OpenMP Parallelization ---*/
  SU2_OMP_FOR_STAT(1)
  for (unsigned long thread = 0; thread < omp_num_parts; ++thread) {
    const auto begin = omp_partitions[thread];
    const auto row_end = omp_partitions[thread + 1];
    if (begin == row_end) continue;

    ScalarType up_prod[MAXNVAR], dia_prod[MAXNVAR];

    if (quantized_mode) {
      for (auto iPoint = row_end; iPoint > begin;) {
        iPoint--;
        auto idx = iPoint * nVar;
        QuantizedDiagonalProduct(prod, iPoint, dia_prod);
        QuantizedUpperProduct(prod, iPoint, row_end, up_prod);
        VectorSubtraction(dia_prod, up_prod, &prod[idx]);
        QuantizedGaussElimination(iPoint, &prod[idx]);
      }
    } else {
      for (auto iPoint = row_end; iPoint > begin;) {
        iPoint--;  // because of unsigned type
        auto idx = iPoint * nVar;
        DiagonalProduct(prod, iPoint, dia_prod);           // Compute D.x*
        UpperProduct(prod, iPoint, row_end, up_prod);      // Compute U.x_(n+1)
        VectorSubtraction(dia_prod, up_prod, &prod[idx]);  // Compute y = D.x*-U.x_(n+1)
        GaussElimination(iPoint, &prod[idx]);              // Solve D.x* = y
      }
    }
  }
  END_SU2_OMP_FOR
}

template <class ScalarType>
void CSysMatrix<ScalarType>::BuildLineletPreconditioner(const CGeometry* geometry, const CConfig* config) {
  SU2_ZONE_SCOPED
  BuildJacobiPreconditioner();

  /*--- Allocate working vectors if not done yet. ---*/
  if (!LineletUpper.empty()) return;

  const auto nThreads = omp_get_max_threads();

  /*--- The linelet info must be computed on all ranks (it is collective), and the working vectors
   * must be allocated even if this rank has no linelets (e.g. partitions away from walls). ---*/
  BEGIN_SU2_OMP_SAFE_GLOBAL_ACCESS {
    geometry->GetLineletInfo(config);
    LineletUpper.resize(nThreads);
    LineletVector.resize(nThreads);
    LineletInvDiag.resize(nThreads);
  }
  END_SU2_OMP_SAFE_GLOBAL_ACCESS

  SU2_OMP_FOR_STAT(1)
  for (int iThread = 0; iThread < nThreads; ++iThread) {
    const auto size = CGeometry::CLineletInfo::MAX_LINELET_POINTS;
    LineletUpper[iThread].resize(size, nullptr);
    LineletVector[iThread].resize(size * nVar, 0.0);
    LineletInvDiag[iThread].resize(size * nVar * nVar, 0.0);
  }
  END_SU2_OMP_FOR
}

template <class ScalarType>
void CSysMatrix<ScalarType>::ComputeLineletPreconditioner(const CSysVector<ScalarType>& vec,
                                                          CSysVector<ScalarType>& prod, CGeometry* geometry,
                                                          const CConfig* config) const {
  SU2_ZONE_SCOPED
  /*--- Coherent view of vectors. ---*/
  SU2_OMP_BARRIER

  const auto& li = geometry->GetLineletInfo(config);

  /*--- Jacobi preconditioning where there are no linelets. ---*/

  SU2_OMP_FOR_(schedule(dynamic, omp_heavy_size) SU2_NOWAIT)
  for (auto iPoint = 0ul; iPoint < nPointDomain; iPoint++)
    if (li.lineletIdx[iPoint] == CGeometry::CLineletInfo::NO_LINELET)
      MatrixVectorProduct(&(invM[iPoint * nVar * nVar]), &vec[iPoint * nVar], &prod[iPoint * nVar]);
  END_SU2_OMP_FOR

  /*--- Solve the tridiagonal systems for the linelets. ---*/

  SU2_OMP_FOR_DYN(1)
  for (auto iLinelet = 0ul; iLinelet < li.linelets.size(); iLinelet++) {
    /*--- Get references to the working vectors allocated for this thread. ---*/

    const int thread = omp_get_thread_num();
    auto& lineletUpper = LineletUpper[thread];
    auto& lineletInvDiag = LineletInvDiag[thread];
    auto& lineletVector = LineletVector[thread];

    /*--- Initialize the solution vector with the rhs ---*/

    const auto nElem = li.linelets[iLinelet].size();

    for (auto iElem = 0ul; iElem < nElem; iElem++) {
      const auto iPoint = li.linelets[iLinelet][iElem];
      for (auto iVar = 0ul; iVar < nVar; iVar++) lineletVector[iElem * nVar + iVar] = vec[iPoint * nVar + iVar];
    }

    /*--- Forward pass, eliminate lower entries, modify diagonal and rhs. ---*/

    /*--- Small temporaries. ---*/
    ScalarType aux_block[MAXNVAR * MAXNVAR], aux_vector[MAXNVAR];

    /*--- Copy diagonal block for first point in this linelet. ---*/
    MatrixCopy(&mat.d[li.linelets[iLinelet][0] * nVar * nEqn], lineletInvDiag.data());

    for (auto iElem = 1ul; iElem < nElem; iElem++) {
      /*--- Setup pointers to required matrices and vectors ---*/
      const auto im1Point = li.linelets[iLinelet][iElem - 1];
      const auto iPoint = li.linelets[iLinelet][iElem];

      const auto* d = GetBlock(iPoint, iPoint);
      const auto* l = GetBlock(iPoint, im1Point);
      const auto* u = GetBlock(im1Point, iPoint);

      auto* inv_dm1 = &lineletInvDiag[(iElem - 1) * nVar * nVar];
      auto* d_prime = &lineletInvDiag[iElem * nVar * nVar];
      auto* b_prime = &lineletVector[iElem * nVar];

      /*--- Invert previous modified diagonal ---*/
      MatrixCopy(inv_dm1, aux_block);
      MatrixInverse(aux_block, inv_dm1);

      /*--- Left-multiply by lower block to obtain the weight ---*/
      MatrixMatrixProduct(l, inv_dm1, aux_block);

      /*--- Multiply weight by upper block to modify current diagonal ---*/
      MatrixMatrixProduct(aux_block, u, d_prime);
      MatrixSubtraction(d, d_prime, d_prime);

      /*--- Update the rhs ---*/
      MatrixVectorProduct(aux_block, &lineletVector[(iElem - 1) * nVar], aux_vector);
      VectorSubtraction(b_prime, aux_vector, b_prime);

      /*--- Cache upper block pointer for the backward substitution phase ---*/
      lineletUpper[iElem - 1] = u;
    }

    /*--- Backwards substitution, LineletVector becomes the solution ---*/

    /*--- x_n = d_n^{-1} * b_n ---*/
    GaussElimination(&lineletInvDiag[(nElem - 1) * nVar * nVar], &lineletVector[(nElem - 1) * nVar]);

    /*--- x_i = d_i^{-1}*(b_i - u_i*x_{i+1}) ---*/
    for (auto iElem = nElem - 1; iElem > 0; --iElem) {
      const auto* inv_dm1 = &lineletInvDiag[(iElem - 1) * nVar * nVar];
      MatrixVectorProduct(lineletUpper[iElem - 1], &lineletVector[iElem * nVar], aux_vector);
      VectorSubtraction(&lineletVector[(iElem - 1) * nVar], aux_vector, aux_vector);
      MatrixVectorProduct(inv_dm1, aux_vector, &lineletVector[(iElem - 1) * nVar]);
    }

    /*--- Copy results to product vector ---*/

    for (auto iElem = 0ul; iElem < nElem; iElem++) {
      const auto iPoint = li.linelets[iLinelet][iElem];
      for (auto iVar = 0ul; iVar < nVar; iVar++) prod[iPoint * nVar + iVar] = lineletVector[iElem * nVar + iVar];
    }
  }
  END_SU2_OMP_FOR

  /*--- MPI Parallelization ---*/

  CSysMatrixComms::Initiate(prod, geometry, config);
  CSysMatrixComms::Complete(prod, geometry, config);
}

template <class ScalarType>
void CSysMatrix<ScalarType>::ComputeResidual(const CSysVector<ScalarType>& sol, const CSysVector<ScalarType>& f,
                                             CSysVector<ScalarType>& res) const {
  SU2_ZONE_SCOPED
  SU2_OMP_BARRIER
  SU2_OMP_FOR_DYN(omp_heavy_size)
  for (unsigned long iPoint = 0; iPoint < nPointDomain; iPoint++) {
    ScalarType aux_vec[MAXNVAR];
    RowProduct(sol, iPoint, aux_vec);
    VectorSubtraction(aux_vec, &f[iPoint * nVar], &res[iPoint * nVar]);
  }
  END_SU2_OMP_FOR
}

template <class ScalarType>
template <class OtherType>
void CSysMatrix<ScalarType>::EnforceSolutionAtNode(const unsigned long node_i, const OtherType* x_i,
                                                   CSysVector<OtherType>& b) {
  SU2_ZONE_SCOPED
  /*--- Eliminate the row associated with node i (Block_ii = I and all other Block_ij = 0).
   *    To preserve eventual symmetry, also attempt to eliminate the column, if the sparse pattern is not
   *    symmetric the entire column may not be eliminated, the result (matrix and vector) is still correct.
   *    The vector is updated with the product of column i by the known (enforced) solution at node i. ---*/

  /*--- Visit off-diagonal columns (L then U; diagonal is handled by SetVal2Diag outside). ---*/
  auto processOffDiag = [&](unsigned long node_j) {
    auto bij = GetBlock(node_i, node_j);
    auto bji = GetBlock(node_j, node_i);
    if (bji == nullptr) {
      node_j = node_i;
      bji = bij;
    }
    for (auto iVar = 0ul; iVar < nVar; ++iVar) {
      for (auto jVar = 0ul; jVar < nVar; ++jVar) {
        b[node_j * nVar + iVar] -= bji[iVar * nVar + jVar] * x_i[jVar];
        bij[iVar * nVar + jVar] = bji[iVar * nVar + jVar] = 0.0;
      }
    }
  };
  for (auto k = mat.row_ptr_l[node_i]; k < mat.row_ptr_l[node_i + 1]; ++k) processOffDiag(mat.col_ind_l[k]);
  for (auto k = mat.row_ptr_u[node_i]; k < mat.row_ptr_u[node_i + 1]; ++k) processOffDiag(mat.col_ind_u[k]);

  /*--- Set the diagonal block to the identity. ---*/
  SetVal2Diag(node_i, 1.0);

  /*--- Set known solution in rhs vector. ---*/
  b.SetBlock(node_i, x_i);
}

template <class ScalarType>
template <class OtherType>
void CSysMatrix<ScalarType>::EnforceZeroProjection(unsigned long node_i, const OtherType* n, CSysVector<OtherType>& b) {
  SU2_ZONE_SCOPED

  /*--- Visit all columns (L, diagonal, U) of row node_i. ---*/
  auto processCol = [&](unsigned long node_j, bool isDiag) {
    auto bij = GetBlock(node_i, node_j);
    auto bji = GetBlock(node_j, node_i);
    ScalarType nbn{};
    if (bji != nullptr) {
      for (auto iVar = 0ul; iVar < nVar; ++iVar) {
        ScalarType proj{};
        for (auto jVar = 0ul; jVar < nVar; ++jVar) proj += bji[iVar * nVar + jVar] * PassiveAssign(n[jVar]);
        for (auto jVar = 0ul; jVar < nVar; ++jVar) bji[iVar * nVar + jVar] -= proj * PassiveAssign(n[jVar]);
        nbn += proj * PassiveAssign(n[iVar]);
      }
    }
    for (auto jVar = 0ul; jVar < nVar; ++jVar) {
      ScalarType proj{};
      for (auto iVar = 0ul; iVar < nVar; ++iVar) proj += bij[iVar * nVar + jVar] * PassiveAssign(n[iVar]);
      for (auto iVar = 0ul; iVar < nVar; ++iVar) bij[iVar * nVar + jVar] -= proj * PassiveAssign(n[iVar]);
    }
    if (isDiag) {
      for (auto iVar = 0ul; iVar < nVar; ++iVar)
        for (auto jVar = 0ul; jVar < nVar; ++jVar)
          bij[iVar * nVar + jVar] += PassiveAssign(n[iVar]) * nbn * PassiveAssign(n[jVar]);
    }
  };
  for (auto k = mat.row_ptr_l[node_i]; k < mat.row_ptr_l[node_i + 1]; ++k) processCol(mat.col_ind_l[k], false);
  processCol(node_i, true);
  for (auto k = mat.row_ptr_u[node_i]; k < mat.row_ptr_u[node_i + 1]; ++k) processCol(mat.col_ind_u[k], false);

  OtherType proj{};
  for (auto iVar = 0ul; iVar < nVar; ++iVar) proj += b(node_i, iVar) * n[iVar];
  for (auto iVar = 0ul; iVar < nVar; ++iVar) b(node_i, iVar) -= proj * n[iVar];
}

template <class ScalarType>
void CSysMatrix<ScalarType>::SetDiagonalAsColumnSum() {
  SU2_ZONE_SCOPED
  const auto blkSz = nVar * nEqn;

  SU2_OMP_FOR_DYN(omp_heavy_size)
  for (auto iPoint = 0ul; iPoint < nPoint; ++iPoint) {
    auto* d_i = &mat.d[iPoint * blkSz];
    for (auto k = 0ul; k < blkSz; ++k) d_i[k] = 0.0;

    if (!quantized_mode) {
      /*--- For each L entry (iPoint, j): subtract its U-transpose (j, iPoint). ---*/
      for (auto k_l = mat.row_ptr_l[iPoint]; k_l < mat.row_ptr_l[iPoint + 1]; ++k_l)
        MatrixSubtraction(d_i, &mat.u[l_to_u_transp[k_l] * blkSz], d_i);

      /*--- For each U entry (iPoint, j): subtract its L-transpose (j, iPoint). ---*/
      for (auto k_u = mat.row_ptr_u[iPoint]; k_u < mat.row_ptr_u[iPoint + 1]; ++k_u)
        MatrixSubtraction(d_i, &mat.l[u_to_l_transp[k_u] * blkSz], d_i);
    } else {
      auto subtractTransp = [&](su2uint k_transp, const QuantScaleType* qs, const QuantType* qv) {
        const CBlockView<const ScalarType> view{nullptr, &qs[k_transp * nVar], &qv[k_transp * blkSz], nVar};
        for (auto i = 0ul; i < nVar; ++i)
          for (auto j = 0ul; j < nEqn; ++j) d_i[i * nEqn + j] -= view(i, j);
      };
      for (auto k_l = mat.row_ptr_l[iPoint]; k_l < mat.row_ptr_l[iPoint + 1]; ++k_l)
        subtractTransp(l_to_u_transp[k_l], q_scale.u, q_blocks.u);
      for (auto k_u = mat.row_ptr_u[iPoint]; k_u < mat.row_ptr_u[iPoint + 1]; ++k_u)
        subtractTransp(u_to_l_transp[k_u], q_scale.l, q_blocks.l);
    }
  }
  END_SU2_OMP_FOR
}

template <class ScalarType>
void CSysMatrix<ScalarType>::TransposeInPlace() {
  SU2_ZONE_SCOPED
  assert(nVar == nEqn && "Cannot transpose with nVar != nEqn.");

  auto swapAndTransp = [](unsigned long n, ScalarType* a, ScalarType* b) {
    assert(a != b);
    /*--- a=b', b=a' ---*/
    for (auto i = 0ul; i < n; ++i) {
      for (auto j = 0ul; j < i; ++j) {
        const auto lo = i * n + j;
        const auto up = j * n + i;
        std::swap(a[lo], b[up]);
        std::swap(a[up], b[lo]);
      }
      std::swap(a[i * n + i], b[i * n + i]);
    }
  };

  /*--- Swap ij with ji and transpose them. ---*/

  if (edge_ptr_l) {
    /*--- FV path: each edge maps to one U and one L block. ---*/
    SU2_OMP_FOR_DYN(omp_heavy_size * 2)
    for (auto iEdge = 0ul; iEdge < mat.nnz_l; ++iEdge) {
      auto* bij_u = &mat.u[iEdge * nVar * nVar];
      auto* bji_l = &mat.l[edge_ptr_l[iEdge] * nVar * nVar];
      swapAndTransp(nVar, bij_u, bji_l);
    }
    END_SU2_OMP_FOR
  } else if (l_to_u_transp) {
    /*--- FEM/general path: use the L→U transpose map (one L entry per pair). ---*/
    SU2_OMP_FOR_DYN(omp_heavy_size)
    for (auto iPoint = 0ul; iPoint < nPoint; ++iPoint) {
      for (auto k_l = mat.row_ptr_l[iPoint]; k_l < mat.row_ptr_l[iPoint + 1]; ++k_l) {
        const auto k_u = l_to_u_transp[k_l];
        swapAndTransp(nVar, &mat.u[k_u * nVar * nVar], &mat.l[k_l * nVar * nVar]);
      }
    }
    END_SU2_OMP_FOR
  } else {
    /*--- Slow fallback: search for each U entry's L partner via GetBlock. ---*/
    SU2_OMP_FOR_DYN(omp_heavy_size)
    for (auto iPoint = 0ul; iPoint < nPoint; ++iPoint) {
      for (auto k_u = mat.row_ptr_u[iPoint]; k_u < mat.row_ptr_u[iPoint + 1]; ++k_u) {
        const auto jPoint = mat.col_ind_u[k_u];
        auto* bij = &mat.u[k_u * nVar * nVar];
        auto* bji = GetBlock(jPoint, iPoint);
        assert(bji && "Pattern is not symmetric.");
        swapAndTransp(nVar, bij, bji);
      }
    }
    END_SU2_OMP_FOR
  }

  /*--- Transpose the diagonal blocks. ---*/

  SU2_OMP_FOR_STAT(omp_heavy_size)
  for (auto iPoint = 0ul; iPoint < nPoint; ++iPoint) {
    auto bii = &mat.d[iPoint * nVar * nVar];
    for (auto i = 0ul; i < nVar; ++i)
      for (auto j = 0ul; j < i; ++j) std::swap(bii[i * nVar + j], bii[j * nVar + i]);
  }
  END_SU2_OMP_FOR

#ifdef HAVE_PASTIX
  SU2_OMP_MASTER
  pastix_wrapper.SetTransposedSolve();
  END_SU2_OMP_MASTER
#endif

#ifdef SU2_ENABLE_CUDA_KERNELS
  if constexpr (su2_gpu_capable_v<ScalarType>) {
    if (useCuda) {
      BEGIN_SU2_DEVICE_REGION {
        HtDTransfer();
        /*--- The factors of one orientation are not a starting point for the other. ---*/
        ilu_can_refine = false;
      }
      END_SU2_DEVICE_REGION
    }
  }
#endif
}

template <class ScalarType>
void CSysMatrix<ScalarType>::MatrixMatrixAddition(ScalarType alpha, const CSysMatrix<ScalarType>& B) {
  SU2_ZONE_SCOPED
  /*--- Check that the LDU structure is shared (pointer equality since both come from CGeometry). ---*/
  const bool ok = (mat.row_ptr_l == B.mat.row_ptr_l) && (mat.col_ind_l == B.mat.col_ind_l) &&
                  (mat.row_ptr_u == B.mat.row_ptr_u) && (mat.col_ind_u == B.mat.col_ind_u) && (nVar == B.nVar) &&
                  (nEqn == B.nEqn) && (nPoint == B.nPoint) && (mat.nnz_l == B.mat.nnz_l) && (mat.nnz_u == B.mat.nnz_u);
  if (!ok) SU2_MPI::Error("Matrices do not have compatible sparsity.", CURRENT_FUNCTION);

  SU2_OMP_FOR_STAT(omp_light_size)
  for (auto i = 0ul; i < nPoint * nVar * nEqn; ++i) mat.d[i] += alpha * B.mat.d[i];
  END_SU2_OMP_FOR
  SU2_OMP_FOR_STAT(omp_light_size)
  for (auto i = 0ul; i < mat.nnz_l * nVar * nEqn; ++i) mat.l[i] += alpha * B.mat.l[i];
  END_SU2_OMP_FOR
  SU2_OMP_FOR_STAT(omp_light_size)
  for (auto i = 0ul; i < mat.nnz_u * nVar * nEqn; ++i) mat.u[i] += alpha * B.mat.u[i];
  END_SU2_OMP_FOR
}

template <class ScalarType>
void CSysMatrix<ScalarType>::BuildPastixPreconditioner(CGeometry* geometry, const CConfig* config,
                                                       unsigned short kind_fact) {
  SU2_ZONE_SCOPED
#ifdef HAVE_PASTIX
  BEGIN_SU2_OMP_SAFE_GLOBAL_ACCESS {
    pastix_wrapper.SetLDU(nVar, nPoint, nPointDomain, mat.row_ptr_l, mat.col_ind_l, mat.row_ptr_u, mat.col_ind_u, mat.d,
                          mat.l, mat.u);
    pastix_wrapper.Factorize(geometry, config, kind_fact);
  }
  END_SU2_OMP_SAFE_GLOBAL_ACCESS
#else
  SU2_MPI::Error("SU2 was not compiled with -DHAVE_PASTIX", CURRENT_FUNCTION);
#endif
}

template <class ScalarType>
void CSysMatrix<ScalarType>::ComputePastixPreconditioner(const CSysVector<ScalarType>& vec,
                                                         CSysVector<ScalarType>& prod, CGeometry* geometry,
                                                         const CConfig* config) const {
  SU2_ZONE_SCOPED
#ifdef HAVE_PASTIX
  SU2_OMP_SAFE_GLOBAL_ACCESS(pastix_wrapper.Solve(vec, prod);)

  CSysMatrixComms::Initiate(prod, geometry, config);
  CSysMatrixComms::Complete(prod, geometry, config);
#else
  SU2_MPI::Error("SU2 was not compiled with -DHAVE_PASTIX", CURRENT_FUNCTION);
#endif
}

#ifdef SU2_ENABLE_CUDA_KERNELS

namespace {

/*!
 * \brief Device-side state for the halo exchange of one geometry (grid level): the index lists uploaded once and
 *        the pack/unpack buffers (and, with CUDA-aware MPI, the MPI requests) for scalar type T.
 *        Rebuilt if the geometry changes (compared by the host index arrays), buffers grow on demand.
 */
template <class T>
struct DeviceHaloState {
  using Request = typename SelectMPIWrapper<T>::W::Request;

  const unsigned long* hostSendIdx{nullptr};
  const unsigned long* hostRecvIdx{nullptr};
  size_t nSend{0}, nRecv{0};
  unsigned long* sendIdx{nullptr};  /*!< \brief Device copy of Local_Point_P2PSend. */
  unsigned long* recvIdx{nullptr};  /*!< \brief Device copy of Local_Point_P2PRecv. */
  T* packBuf{nullptr};              /*!< \brief Device buffer where the data to send is packed. */
  T* unpackBuf{nullptr};            /*!< \brief Device buffer where the received data lands. */
  size_t capacity{0};               /*!< \brief Size of the buffers in number of entries of T. */
  std::vector<Request> reqSend, reqRecv; /*!< \brief Requests, used only with CUDA-aware MPI. */

  DeviceHaloState() = default;
  DeviceHaloState(const DeviceHaloState&) = delete;
  DeviceHaloState& operator=(const DeviceHaloState&) = delete;
  ~DeviceHaloState() { Release(); }

  void ReleaseIndices() {
    CSysMatrixCommsGPU::Free(sendIdx);
    CSysMatrixCommsGPU::Free(recvIdx);
    sendIdx = recvIdx = nullptr;
  }
  void ReleaseBuffers() {
    CSysMatrixCommsGPU::Free(packBuf);
    CSysMatrixCommsGPU::Free(unpackBuf);
    packBuf = unpackBuf = nullptr;
    capacity = 0;
  }
  void Release() {
    ReleaseIndices();
    ReleaseBuffers();
  }

  /*--- Make sure the state is valid for this geometry and nVar. ---*/
  void Prepare(const CGeometry* geometry, size_t nVar) {
    const size_t newSend = geometry->nPoint_P2PSend[geometry->nP2PSend];
    const size_t newRecv = geometry->nPoint_P2PRecv[geometry->nP2PRecv];

    /*--- Upload the index lists once, and again if the geometry (or the address it lives at) changed. ---*/
    if (!sendIdx || hostSendIdx != geometry->Local_Point_P2PSend || hostRecvIdx != geometry->Local_Point_P2PRecv ||
        nSend != newSend || nRecv != newRecv) {
      ReleaseIndices();
      nSend = newSend;
      nRecv = newRecv;
      hostSendIdx = geometry->Local_Point_P2PSend;
      hostRecvIdx = geometry->Local_Point_P2PRecv;
      sendIdx =
          static_cast<unsigned long*>(CSysMatrixCommsGPU::Malloc(std::max<size_t>(nSend, 1) * sizeof(unsigned long)));
      recvIdx =
          static_cast<unsigned long*>(CSysMatrixCommsGPU::Malloc(std::max<size_t>(nRecv, 1) * sizeof(unsigned long)));
      if (nSend) CSysMatrixCommsGPU::CopyToDevice(sendIdx, hostSendIdx, nSend * sizeof(unsigned long));
      if (nRecv) CSysMatrixCommsGPU::CopyToDevice(recvIdx, hostRecvIdx, nRecv * sizeof(unsigned long));
    }

    /*--- Buffers are used for both directions, so size them for the largest. ---*/
    const size_t needed = std::max(nSend, nRecv) * nVar;
    if (needed > capacity) {
      ReleaseBuffers();
      packBuf = static_cast<T*>(CSysMatrixCommsGPU::Malloc(needed * sizeof(T)));
      unpackBuf = static_cast<T*>(CSysMatrixCommsGPU::Malloc(needed * sizeof(T)));
      capacity = needed;
    }

    reqSend.resize(geometry->nP2PSend);
    reqRecv.resize(geometry->nP2PRecv);
  }
};

/*--- One state per geometry. Only the thread executing the (master-only) device region touches this. ---*/
template <class T>
DeviceHaloState<T>& GetDeviceHaloState(const CGeometry* geometry) {
  static std::unordered_map<const CGeometry*, std::unique_ptr<DeviceHaloState<T>>> states;
  auto& ptr = states[geometry];
  if (!ptr) ptr = std::make_unique<DeviceHaloState<T>>();
  return *ptr;
}

}  // namespace

bool CSysMatrixComms::ExchangesGPU(const CGeometry* geometry) { return geometry->nP2PSend != 0; }

template <class T>
void CSysMatrixComms::InitiateGPU(const CSysVector<T>& x, CGeometry* geometry, const CConfig* config,
                                  MPI_QUANTITIES commType) {
  if (geometry->nP2PSend == 0) return;

  const size_t nVar = x.GetNVar();
  [[maybe_unused]] const auto MPI_TYPE = geometry->GetCommType<T>();
  const bool reverse = (commType == MPI_QUANTITIES::SOLUTION_MATRIXTRANS);

  switch (commType) {
    case MPI_QUANTITIES::SOLUTION_MATRIX:
    case MPI_QUANTITIES::SOLUTION_MATRIXTRANS:
      break;
    default:
      SU2_MPI::Error("Unrecognized quantity for point-to-point MPI comms.", CURRENT_FUNCTION);
      break;
  }

  auto& state = GetDeviceHaloState<T>(geometry);
  state.Prepare(geometry, nVar);

  /*--- As in the host version, in reverse mode everything is derived from the recv structures. ---*/
  const auto* nPoint = reverse ? geometry->nPoint_P2PRecv : geometry->nPoint_P2PSend;
  const auto nPack = static_cast<size_t>(nPoint[geometry->nP2PSend]);
  const auto* packIdx = reverse ? state.recvIdx : state.sendIdx;

#if defined(HAVE_CUDA_AWARE_MPI) && defined(HAVE_MPI)
  /*--- CUDA-aware MPI: the device buffers are handed to MPI directly. ---*/

  CSysMatrixCommsGPU::Pack(x.GetDevicePointer(), packIdx, state.packBuf, nPack, nVar);

  /*--- The pack kernel must be done before MPI reads the buffer. This also guarantees that any unpack kernel of a
   previous exchange, which reads unpackBuf, is done before MPI writes to it again. ---*/
  CSysMatrixCommsGPU::Synchronize();

  /*--- Same neighbors, counts and tags as CGeometry::PostP2PRecvs and PostP2PSends. ---*/
  const auto mpiType = (sizeof(T) == sizeof(float)) ? MPI_FLOAT : MPI_DOUBLE;
  using W = typename SelectMPIWrapper<T>::W;

  for (int iRecv = 0; iRecv < geometry->nP2PRecv; iRecv++) {
    const auto* nPointRecv = reverse ? geometry->nPoint_P2PSend : geometry->nPoint_P2PRecv;
    const auto source = reverse ? geometry->Neighbors_P2PSend[iRecv] : geometry->Neighbors_P2PRecv[iRecv];
    const auto offset = nVar * nPointRecv[iRecv];
    const auto count = nVar * (nPointRecv[iRecv + 1] - nPointRecv[iRecv]);
    W::Irecv(state.unpackBuf + offset, count, mpiType, source, source + 1, SU2_MPI::GetComm(), &state.reqRecv[iRecv]);
  }

  for (int iSend = 0; iSend < geometry->nP2PSend; iSend++) {
    const auto dest = reverse ? geometry->Neighbors_P2PRecv[iSend] : geometry->Neighbors_P2PSend[iSend];
    const auto offset = nVar * nPoint[iSend];
    const auto count = nVar * (nPoint[iSend + 1] - nPoint[iSend]);
    W::Isend(state.packBuf + offset, count, mpiType, dest, SU2_MPI::GetRank() + 1, SU2_MPI::GetComm(),
             &state.reqSend[iSend]);
  }
#else
  /*--- Staged mode: device -> host buffer of the geometry -> regular MPI. The host buffers are reallocated by
   AllocateP2PComms whenever nVar grows, which would invalidate a cudaHostRegister, so they are left pageable. ---*/

  geometry->AllocateP2PComms(nVar);

  geometry->PostP2PRecvs(geometry, config, MPI_TYPE, nVar, reverse);

  CSysMatrixCommsGPU::Pack(x.GetDevicePointer(), packIdx, state.packBuf, nPack, nVar);

  /*--- One blocking transfer for all messages, same layout as the host buffer. ---*/
  auto* hostBuf = reverse ? geometry->GetP2PRecvBuf<T>() : geometry->GetP2PSendBuf<T>();
  CSysMatrixCommsGPU::CopyToHost(hostBuf, state.packBuf, nPack * nVar * sizeof(T));

  for (int iMessage = 0; iMessage < geometry->nP2PSend; iMessage++) {
    geometry->PostP2PSends(geometry, config, MPI_TYPE, nVar, iMessage, reverse);
  }
#endif
}

template <class T>
void CSysMatrixComms::CompleteGPU(CSysVector<T>& x, CGeometry* geometry, const CConfig* config,
                                  MPI_QUANTITIES commType) {
  if (geometry->nP2PRecv == 0) return;

  const size_t nVar = x.GetNVar();
  const bool reverse = (commType == MPI_QUANTITIES::SOLUTION_MATRIXTRANS);

  switch (commType) {
    case MPI_QUANTITIES::SOLUTION_MATRIX:
    case MPI_QUANTITIES::SOLUTION_MATRIXTRANS:
      break;
    default:
      SU2_MPI::Error("Unrecognized quantity for point-to-point MPI comms.", CURRENT_FUNCTION);
      break;
  }

  auto& state = GetDeviceHaloState<T>(geometry);

  /*--- In reverse mode the received data goes to the "send" points and is accumulated. The accumulation is done
   message by message (kernels serialized on the stream), a point can be in more than one message. ---*/
  const auto* nPoint = reverse ? geometry->nPoint_P2PSend : geometry->nPoint_P2PRecv;
  const auto* idx = reverse ? state.sendIdx : state.recvIdx;

  typename SelectMPIWrapper<T>::W::Status status;
  int ind;

  for (int iMessage = 0; iMessage < geometry->nP2PRecv; iMessage++) {
    /*--- Receive the messages in the order they arrive. ind is the index in the structure used to post the recvs
     (the send structure in reverse mode), the host version finds the same via the source rank. ---*/
#if defined(HAVE_CUDA_AWARE_MPI) && defined(HAVE_MPI)
    SelectMPIWrapper<T>::W::Waitany(geometry->nP2PRecv, state.reqRecv.data(), &ind, &status);
#else
    SelectMPIWrapper<T>::W::Waitany(geometry->nP2PRecv, geometry->GetP2PRecvReq<T>(), &ind, &status);

    /*--- Move this message to the device, it lands at the same offset as in the host buffer. ---*/
    const auto* hostBuf = reverse ? geometry->GetP2PSendBuf<T>() : geometry->GetP2PRecvBuf<T>();
    CSysMatrixCommsGPU::CopyToDevice(state.unpackBuf + size_t(nPoint[ind]) * nVar,
                                     hostBuf + size_t(nPoint[ind]) * nVar,
                                     size_t(nPoint[ind + 1] - nPoint[ind]) * nVar * sizeof(T));
#endif

    const size_t offset = nPoint[ind];
    const size_t nRecv = nPoint[ind + 1] - nPoint[ind];
    CSysMatrixCommsGPU::Unpack(x.GetDevicePointer(), idx + offset, state.unpackBuf + offset * nVar, nRecv, nVar,
                               reverse);
  }

  /*--- Verify that all non-blocking sends have finished, they read the host send buffer or the pack buffer. ---*/
#ifdef HAVE_MPI
#if defined(HAVE_CUDA_AWARE_MPI)
  SelectMPIWrapper<T>::W::Waitall(geometry->nP2PSend, state.reqSend.data(), MPI_STATUSES_IGNORE);
#else
  SelectMPIWrapper<T>::W::Waitall(geometry->nP2PSend, geometry->GetP2PSendReq<T>(), MPI_STATUSES_IGNORE);
#endif
#endif
}

#endif  // SU2_ENABLE_CUDA_KERNELS

/*--- Explicit instantiations ---*/

#define INSTANTIATE_COMMS(TYPE)                                                                                       \
  template void CSysMatrixComms::Initiate<TYPE>(const CSysVector<TYPE>&, CGeometry*, const CConfig*, MPI_QUANTITIES); \
  template void CSysMatrixComms::Complete<TYPE>(CSysVector<TYPE>&, CGeometry*, const CConfig*, MPI_QUANTITIES);

#define INSTANTIATE_MATRIX(TYPE)                                                                                  \
  template class CSysMatrix<TYPE>;                                                                                \
  template void CSysMatrix<TYPE>::EnforceSolutionAtNode(unsigned long, const su2double*, CSysVector<su2double>&); \
  template void CSysMatrix<TYPE>::EnforceZeroProjection(unsigned long, const su2double*, CSysVector<su2double>&); \
  INSTANTIATE_COMMS(TYPE)

INSTANTIATE_MATRIX(su2mixedfloat)

#if defined(USE_MIXED_PRECISION) && !defined(USE_SINGLE_PRECISION)
INSTANTIATE_MATRIX(passivedouble)
#endif
#ifdef CODI_REVERSE_TYPE
INSTANTIATE_COMMS(su2double)
#endif

#ifdef SU2_ENABLE_CUDA_KERNELS
#define INSTANTIATE_COMMS_GPU(TYPE)                                                                    \
  template void CSysMatrixComms::InitiateGPU<TYPE>(const CSysVector<TYPE>&, CGeometry*, const CConfig*, \
                                                   MPI_QUANTITIES);                                    \
  template void CSysMatrixComms::CompleteGPU<TYPE>(CSysVector<TYPE>&, CGeometry*, const CConfig*, MPI_QUANTITIES);

INSTANTIATE_COMMS_GPU(su2mixedfloat)
#if defined(USE_MIXED_PRECISION) && !defined(USE_SINGLE_PRECISION)
INSTANTIATE_COMMS_GPU(passivedouble)
#endif
#undef INSTANTIATE_COMMS_GPU
#endif
