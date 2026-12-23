/*!
 * \file computeEdgeFluxesGPU.hpp
 * \brief Device edge kernels of the flow: CEdgeFluxDevice::Compute (compressible) computes the fluxes and Jacobians
 *        of the edges, one thread per edge, with the code that the SIMD numerics run on the host
 *        (ef::upwindEdgeFlux, ef::centeredEdgeFlux) or, for SLAU and SLAU2, a kernel that reproduces the scalar edge
 *        loop of the host (ef::scalarUpwindEdgeFlux), and assembles them into the residual vector and the blocks of
 *        the Jacobian that live on the device.
 *        CEdgeFluxDevice::ComputeInc (computeIncEdgeFluxesGPU.cu) does the same for the density-based incompressible
 *        solver.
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

#include "../../../../Common/include/code_config.hpp"

/*--- Only exists in builds with CUDA that are not AD builds, the header is empty otherwise. ---*/
#ifdef SU2_ENABLE_GEOMETRY_DEVICE

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

#include "edge_data.hpp"
#include "inc_edge_data.hpp"

namespace ef_device {

/*!
 * \brief One colour of edges, on the host: no two edges of a colour share a point (see CGeometry::GetEdgeColoring).
 */
struct EdgeColor {
  const uint32_t* edges = nullptr; /*!< \brief Indices of the edges. */
  size_t size = 0;                 /*!< \brief Number of edges. */
};

/*!
 * \brief The colouring that the device kernels of the edge loops (flow, scalar) use, edges of all the colours one after
 *        the other.
 */
struct EdgeColoringData {
  std::vector<uint32_t> edges; /*!< \brief Edges of all the colours, colour by colour. */
  std::vector<size_t> begin;   /*!< \brief Offset of the first edge of every colour, one more than colours. */
  bool rebuilt = false;        /*!< \brief True if the given colouring was not usable and a first fit one was made. */
};

/*!
 * \brief Colouring of the edges for the device: the one given if it colours every edge exactly once and no two edges
 *        of a colour share a point (it is not one if made for the host reducer strategy), else a first fit colouring in
 *        the order of the edges (4 colours on the flat plates, 24 on ONERA M6). Shared by the flow and scalar kernels.
 */
EdgeColoringData BuildEdgeColoring(size_t nPoint, size_t nEdge, const unsigned long* node0, const unsigned long* node1,
                                   const std::vector<EdgeColor>& colors);

/*!
 * \brief Device arrays that the kernel assembles into. The layout is that of CSysVector (residual, one row of nVar
 *        per point) and of CSysMatrix with the FVM pattern (see CSysMatrix::BlockArrays): the diagonal block of a
 *        point, the U block of an edge (index = edge) and the L block of an edge (index = EdgeToLowerMap()[edge]).
 */
struct AssemblyTargets {
  double* residual = nullptr;  /*!< \brief nPoint * nVar values. */
  su2mixedfloat* diagonal = nullptr;  /*!< \brief nPoint * nVar^2 values. */
  su2mixedfloat* lower = nullptr;     /*!< \brief nnzLower * nVar^2 values. */
  su2mixedfloat* upper = nullptr;     /*!< \brief nnzUpper * nVar^2 values. */
  size_t nnzLower = 0, nnzUpper = 0;
};

/*!
 * \brief What to set to zero before the edges are added.
 */
enum class ClearMode {
  NONE,
  DIAGONAL,  /*!< \brief The residual and the diagonal blocks, which the edges add to. */
  ALL        /*!< \brief Also the off-diagonal blocks, which the edges overwrite (all of them are edge entries). */
};

/*!
 * \brief Timings of the kernels of a call (CUDA events).
 */
struct EdgeFluxTiming {
  float total = 0.0f;                 /*!< \brief Milliseconds from the first to the last launch. */
  std::vector<float> perColor;        /*!< \brief Milliseconds of each colour. */
};

/*!
 * \class CEdgeFluxDevice
 * \brief Device state of the edge kernel for the finest grid of one rank: the edge to point and edge to L block maps
 *        (built once), the colours, and the staging buffers of the data that is not (yet) on the device.
 * \details The kernel is launched once per colour, so that each point is updated by one edge at a time: no atomics,
 *          and the order in which the edges add to a point is that of the colours, the same as the CPU loop (which
 *          also adds colour by colour), so the sums are the same for the same fluxes. Roe (+MUSCL), MSW (+MUSCL), JST,
 *          JST_KE, JST_MAT, LAX, SLAU (+MUSCL) and SLAU2 (+MUSCL), 2D and 3D, with and without the compressible viscous
 *          terms of an ideal gas are implemented (every scheme of ef::FluxScheme); a scheme that is not one of them
 *          returns false. Not thread safe, one thread drives the object.
 */
class CEdgeFluxDevice {
 public:
  /*!
   * \param[in] nPoint, nEdge - Number of points (with halos) and edges.
   * \param[in] node0, node1 - Points of the edges (host, nEdge values each).
   * \param[in] edgeToLower - Index of the L block of each edge (host, nEdge values), see CSysMatrix::EdgeToLowerMap.
   * \param[in] colors - Colouring of the edges. It is checked, and replaced by a greedy colouring if it does not
   *            colour every edge exactly once, or has edges that share a point in the same colour (e.g. a colouring
   *            made for the host reducer strategy).
   */
  CEdgeFluxDevice(size_t nPoint, size_t nEdge, const unsigned long* node0, const unsigned long* node1,
                  const uint32_t* edgeToLower, const std::vector<EdgeColor>& colors);
  ~CEdgeFluxDevice();
  CEdgeFluxDevice(const CEdgeFluxDevice&) = delete;
  CEdgeFluxDevice& operator=(const CEdgeFluxDevice&) = delete;

  /*! \brief Number of kernel launches per call. */
  size_t NumColors() const;

  /*! \brief Whether the colouring given to the constructor was not usable and was rebuilt. */
  bool ColoringRebuilt() const;

  /*!
   * \brief Resident mode (CUDA_OFFLOAD= FLUXES): the memory of the non-physical reconstructions, the number of
   *        neighbors and the outlier flags are copied to the device by the first call and live there (they are not
   *        copied again, the host copy of the counters is not updated), and the density flux of the edges stays on
   *        the device (DownloadMassFlux). The caller guarantees that the neighbors and outliers do not change.
   */
  void SetResident(bool resident);

  /*! \brief Resident mode: number of edges whose counter of non-physical reconstructions is positive. */
  unsigned long CountNonPhysicalEdges();

  /*! \brief Resident mode: the density flux of the edges of the last call that asked for it, to the host. */
  void DownloadMassFlux(double* host);

  /*! \brief Resident mode: the device array of the density flux of the edges (null before the first call that asked
   *         for it). The scalar solvers that run on the device read it there. */
  const double* MassFluxDevice() const;

  /*! \brief Bytes copied host to device and device to host by the object since its creation (the maps and the colours
   *         at the construction, and what the calls upload to the staging buffers or bring back). */
  size_t BytesUploaded() const;
  size_t BytesDownloaded() const;

  /*!
   * \brief Computes the flux and Jacobians of every edge and adds them to the residual and the matrix. The
   *        convention is that of CNumericsSIMD::ComputeFlux with UpdateType::COLORING: residual(i) += flux,
   *        residual(j) -= flux, D(i) += jac_i, D(j) -= jac_j, U(edge) = jac_j, L(edge) = -jac_i.
   * \param[in] setup - Scheme, constants (setup.supported must be true).
   * \param[in] implicit - Whether to compute and assemble the Jacobians (the matrix is not touched otherwise).
   * \param[in] umusclRamp - Ramp of the U-MUSCL reconstruction times the Newton-Krylov relaxation.
   * \param[in] deviceView - View whose pointers are device pointers, for the data that is already on the device.
   * \param[in] hostView - View whose pointers are host pointers: the data that is not on the device, which is
   *            copied to a staging buffer. A field that is set in both views is taken from the host one. The
   *            counters of the non-physical reconstructions (nonPhysCounter) must come from here, are updated by the
   *            kernel and copied back to the host. The edge nodes of the views are not used (see the constructor).
   * \param[in] targets - Where to assemble to. The matrix arrays are needed only if implicit.
   * \param[in] clear - What to set to zero first.
   * \param[out] edgeMassFlux - Optional, host array of nEdge values that receives the density flux of every edge.
   * \param[out] timing - Optional, kernel timings (adds synchronizations between the launches).
   * \return False, without doing anything, for what has no kernel.
   */
  bool Compute(const ef::EdgeKernelSetup& setup, bool implicit, double umusclRamp, const ef::FlowView& deviceView,
               const ef::FlowView& hostView, const AssemblyTargets& targets, ClearMode clear,
               double* edgeMassFlux = nullptr, EdgeFluxTiming* timing = nullptr);

  /*!
   * \brief The edges of the density-based incompressible solver (CIncEulerSolver::Upwind_Residual and
   *        Centered_Residual): FDS (CUpwFDSInc_Flow) with MUSCL reconstruction and the point limiters or
   *        VAN_ALBADA_EDGE and the fall back to first order of non-physical reconstructions (with the energy equation),
   *        or JST, LD2 and Lax-Friedrich (CCentJSTInc_Flow, CCentLaxInc_Flow), and the viscous terms of
   *        CAvgGradInc_Flow. The views hold nDim + 10 primitives and nDim + 4 rows of gradients and limiters (nDim + 2
   *        rows of gradients with a centered scheme, which also reads lambda, sensor, undivLaplacian and nNeighbor).
   *        The other arguments and the sign convention of the assembly are those of Compute, the density flux is the
   *        convective one. The object (colouring, maps, resident data, counters) is the same for both.
   * \return False, without doing anything, if the setup is not 2D or 3D.
   */
  bool ComputeInc(const ef::IncEdgeSetup& setup, bool implicit, double umusclRamp, const ef::FlowView& deviceView,
                  const ef::FlowView& hostView, const AssemblyTargets& targets, ClearMode clear,
                  double* edgeMassFlux = nullptr, EdgeFluxTiming* timing = nullptr);

  /*! \brief Whether the combination of scheme and viscous terms has a kernel. */
  static bool HasKernel(const ef::EdgeKernelSetup& setup);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl;
};

/*!
 * \brief Copy of device memory to the host (synchronous), for the code that is not compiled by nvcc.
 */
void DeviceToHost(void* host, const void* device, size_t bytes);

/*!
 * \brief Whether the comparison of the device edge loop with the CPU one is requested (environment variable
 *        SU2_GPU_CHECK_FLUXES set to something other than empty or 0, read once). With the check on, the edge loop of
 *        the CPU runs as usual, and then the device kernel assembles the same residual and matrix into the device
 *        arrays of the linear solver, which are downloaded and compared with the host ones. The run continues with
 *        the CPU result.
 */
inline bool CheckFluxesRequested() {
  static const bool requested = [] {
    const char* env = std::getenv("SU2_GPU_CHECK_FLUXES");
    return env != nullptr && *env != '\0' && std::strcmp(env, "0") != 0;
  }();
  return requested;
}

/*!
 * \brief Whether the coarse multigrid levels keep running on the host (environment variable SU2_GPU_MG_HOST set to
 *        something other than empty or 0, read once): the behaviour before the coarse levels were put on the device,
 *        the finest grid exchanges its solution and residual with the host in every cycle. SU2_GPU_CHECK_MG (the check
 *        of the transfer kernels against the host functions) and SU2_GPU_CHECK_FLUXES imply it.
 */
inline bool MultigridHostRequested() {
  static const bool requested = [] {
    auto set = [](const char* name) {
      const char* env = std::getenv(name);
      return env != nullptr && *env != '\0' && std::strcmp(env, "0") != 0;
    };
    return set("SU2_GPU_MG_HOST") || set("SU2_GPU_CHECK_MG") || set("SU2_GPU_CHECK_FLUXES");
  }();
  return requested;
}

/*!
 * \brief Whether the kernels of the check are also timed (environment variable SU2_GPU_EDGE_TIMING, as above).
 */
inline bool EdgeTimingRequested() {
  static const bool requested = [] {
    const char* env = std::getenv("SU2_GPU_EDGE_TIMING");
    return env != nullptr && *env != '\0' && std::strcmp(env, "0") != 0;
  }();
  return requested;
}

/*!
 * \brief Difference between two arrays made of blocks (the rows of the residual, the blocks of the matrix).
 */
struct BlockDiff {
  double maxRelBlock = 0.0;   /*!< \brief Largest difference of a block relative to the largest entry of the block. */
  double maxRelGlobal = 0.0;  /*!< \brief Largest difference relative to the largest entry of the whole array. */
  double maxAbs = 0.0;        /*!< \brief Largest absolute difference. */
  size_t nBitwise = 0;        /*!< \brief Number of entries that are identical bit by bit. */
  size_t nTotal = 0;
  size_t nNonFinite = 0;      /*!< \brief Entries that are not finite in either array. */
};

inline BlockDiff CompareBlocks(const double* a, const double* b, size_t nBlocks, size_t blockSize) {
  BlockDiff d;
  double globalMax = 0.0;
  for (size_t k = 0; k < nBlocks * blockSize; ++k) globalMax = std::max(globalMax, std::max(std::abs(a[k]), std::abs(b[k])));
  for (size_t iBlock = 0; iBlock < nBlocks; ++iBlock) {
    double scale = 0.0, diff = 0.0;
    for (size_t k = 0; k < blockSize; ++k) {
      const double x = a[iBlock * blockSize + k], y = b[iBlock * blockSize + k];
      if (!std::isfinite(x) || !std::isfinite(y)) ++d.nNonFinite;
      scale = std::max(scale, std::max(std::abs(x), std::abs(y)));
      diff = std::max(diff, std::abs(x - y));
      d.nBitwise += (std::memcmp(&x, &y, sizeof(double)) == 0);
      ++d.nTotal;
    }
    d.maxAbs = std::max(d.maxAbs, diff);
    if (scale > 0.0) d.maxRelBlock = std::max(d.maxRelBlock, diff / scale);
  }
  if (globalMax > 0.0) d.maxRelGlobal = d.maxAbs / globalMax;
  return d;
}

}  // namespace ef_device

#endif
