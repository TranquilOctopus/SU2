/*!
 * \file edge_data.hpp
 * \brief Plain data (views and parameters) read by the compressible flow edge kernels.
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

#include <cstddef>
#include <cstdint>

#include "../../../../Common/include/code_config.hpp"
#include "../../../../Common/include/option_structure.hpp"
#include "../../../../Common/include/parallelization/omp_structure.hpp"
#include "../../../../Common/include/parallelization/vectorization.hpp"
#include "../../numerics/util.hpp"

/*!
 * \note The edge kernels (convection/*.hpp, diffusion/*.hpp) read the mesh and the solution only through the
 * types of this file, so that the same source runs on the host, on SIMD packs of edges (the host containers
 * are wrapped by the views built in edge_view_host.hpp), and on the device, one edge per thread, where the views
 * point to device memory and nothing else (no CConfig, CGeometry, CVariable...) is reachable.
 * The views mimic the accessors of the host containers that the helpers of numerics/util.hpp (gatherVariables,
 * distanceVector, reconstruct...) use, to make them interchangeable. The gathers are those of C2DContainer::get.
 * All data is row-major, with the (leading) row length given by "ld".
 */
namespace ef {

/*!
 * \brief View of a vector (one value per point), interchangeable with a column vector container.
 */
template <class T>
struct VectorView {
  const T* ptr = nullptr;

  SU2_HOST_DEVICE FORCEINLINE const T& operator()(unsigned long i) const { return ptr[i]; }

  /*--- Gather of the single value of a row, as C2DContainer::get does for a vector. ---*/
  template <class StaticContainer>
  SU2_HOST_DEVICE FORCEINLINE StaticContainer get(unsigned long row, unsigned long = 0) const {
    static_assert(StaticContainer::StaticSize == 1, "A vector holds one value per row.");
    StaticContainer ret;
    ret.data()[0] = ptr[row];
    return ret;
  }

  /*--- SIMD version, one row per lane. ---*/
  template <class StaticContainer, class U, size_t N>
  FORCEINLINE StaticContainer get(simd::Array<U, N> row, unsigned long = 0) const {
    static_assert(StaticContainer::StaticSize == 1, "A vector holds one value per row.");
    StaticContainer ret;
    for (size_t k = 0; k < N; ++k) {
      ret.data()[0][k] = ptr[row[k]];
    }
    return ret;
  }
};

/*!
 * \brief View of a row-major matrix (one row per point), interchangeable with su2matrix.
 */
template <class T>
struct MatrixView {
  const T* ptr = nullptr;
  size_t ld = 0; /*!< \brief Row length. */

  SU2_HOST_DEVICE FORCEINLINE const T& operator()(unsigned long i, unsigned long j) const { return ptr[i * ld + j]; }

  /*--- Copy of a static container of data starting at column "start" of a row, see C2DContainer::get. ---*/
  template <class StaticContainer>
  SU2_HOST_DEVICE FORCEINLINE StaticContainer get(unsigned long row, unsigned long start = 0) const {
    constexpr size_t Size = StaticContainer::StaticSize;
    static_assert(Size, "This method requires a static output type.");
    StaticContainer ret;
    SU2_OMP_SIMD
    for (size_t i = 0; i < Size; ++i) ret.data()[i] = ptr[row * ld + i + start];
    return ret;
  }

  /*--- SIMD version, one row per lane. ---*/
  template <class StaticContainer, class U, size_t N>
  FORCEINLINE StaticContainer get(simd::Array<U, N> row, unsigned long start = 0) const {
    constexpr size_t Size = StaticContainer::StaticSize;
    static_assert(Size, "This method requires a static output type.");
    StaticContainer ret;
    for (size_t k = 0; k < N; ++k) {
      SU2_OMP_SIMD_IF_NOT_AD
      for (size_t i = 0; i < Size; ++i) ret.data()[i][k] = ptr[row[k] * ld + i + start];
    }
    return ret;
  }
};

/*!
 * \brief View of a (point, variable, dimension) array, interchangeable with CVectorOfMatrix.
 */
template <class T>
struct Matrix3View {
  const T* ptr = nullptr;
  size_t ld = 0;    /*!< \brief Row length of one point (variables times inner). */
  size_t inner = 0; /*!< \brief Innermost size, the number of dimensions. */

  SU2_HOST_DEVICE FORCEINLINE const T& operator()(unsigned long i, unsigned long j, unsigned long k) const {
    return ptr[i * ld + j * inner + k];
  }

  /*--- Copy of a static container of data starting at row "j" of the matrix of point "i", see C3DContainerDecorator. */
  template <class StaticContainer, class Int>
  SU2_HOST_DEVICE FORCEINLINE StaticContainer get(Int i, unsigned long j = 0) const {
    return MatrixView<T>{ptr, ld}.template get<StaticContainer>(i, j * inner);
  }
};

/*!
 * \brief Constants of the flow edge kernels (a union of what the schemes and the viscous terms need).
 * \note Filled by the host (CConfig). su2double is double in builds with device kernels. Each scheme reads
 * only its own fields, the others keep their defaults.
 */
struct FlowParams {
  /*--- Fluid. ---*/
  su2double gamma = 1.4;
  su2double gasConst = 1.0;
  /*--- Discretization, what changes during the run (whether to compute the Jacobians, the ramp of the
   *    U-MUSCL reconstruction) is given separately to the kernels. ---*/
  bool dynamicGrid = false; /*!< \brief Whether to account for the grid velocity. */
  /*--- Upwind schemes (reconstruction). ---*/
  bool muscl = false;
  su2double umusclKappa = 0.0;
  LIMITER limiterType = LIMITER::NONE;
  /*--- Roe. ---*/
  su2double roeKappa = 0.0;
  su2double entropyFix = 0.0; /*!< \brief Also used by JST_MAT. */
  ENUM_ROELOWDISS roeLowDiss = NO_ROELOWDISS;
  /*--- MSW. ---*/
  su2double mswAlpha = 0.0;
  /*--- SLAU and SLAU2. ---*/
  bool accurateJacobian = false; /*!< \brief USE_ACCURATE_FLUX_JACOBIANS. */
  /*--- Centered schemes. ---*/
  su2double fixFactor = 0.0;
  su2double stretchParam = 0.3;
  su2double kappa0 = 0.0; /*!< \brief 1st order dissipation. */
  su2double kappa2 = 0.0; /*!< \brief 2nd order dissipation. */
  su2double kappa4 = 0.0; /*!< \brief 4th order dissipation. */
  /*--- Viscous fluxes. ---*/
  su2double prandtlTurb = 0.9;
  bool correct = false; /*!< \brief Correct the average gradient (finest grid only). */
  bool useSA_QCR = false;
  bool wallFun = false;
  bool uq = false;
  bool uq_permute = false;
  size_t uq_eigval_comp = 0;
  su2double uq_delta_b = 0.0;
  su2double uq_urlx = 0.0;
};

/*!
 * \brief The schemes of the flow edge kernels (the "Flux" types of convection/*_flux.hpp).
 * \note SLAU and SLAU2 have no vectorized CPU numerics, their kernel (scalar_upwind_flux.hpp) reproduces the scalar
 *       edge loop of CEulerSolver::Upwind_Residual.
 */
enum class FluxScheme { ROE, MSW, JST, JST_KE, JST_MAT, LAX, SLAU, SLAU2 };

/*!
 * \brief What the numerics object of the host (see CNumericsSIMD) tells to the device about the kernel that
 *        reproduces it.
 */
struct EdgeKernelSetup {
  unsigned nDim = 0;
  FluxScheme scheme = FluxScheme::ROE;
  bool viscous = false;      /*!< \brief Whether the viscous terms are added. */
  bool supported = false;    /*!< \brief False for what the device does not implement (e.g. real gas viscous terms). */
  FlowParams params;
};

/*!
 * \brief Pointers to the mesh and solution data read by the flow edge kernels (those that a scheme
 *        does not read may be left empty).
 */
struct FlowView {
  /*--- Edges. The nodes of contiguous edges are contiguous, one array per position (left/right). ---*/
  const unsigned long* edgeNodes[2] = {nullptr, nullptr};
  MatrixView<su2double> normal;
  /*--- Points. ---*/
  MatrixView<su2double> coord;
  MatrixView<su2double> primitives;
  Matrix3View<su2double> gradRecon;    /*!< \brief Gradient used for reconstruction. */
  Matrix3View<su2double> gradPrim;     /*!< \brief Gradient of the primitives (viscous fluxes). */
  MatrixView<su2double> limiter;
  VectorView<su2double> lambda;        /*!< \brief Spectral radius. */
  VectorView<su2double> sensor;
  MatrixView<su2double> undivLaplacian;
  VectorView<su2double> roeDissip;
  MatrixView<su2double> gridVel;
  VectorView<su2double> tauWall;
  MatrixView<su2double> turbSolution;  /*!< \brief Turbulence variables (UQ), the first is the kinetic energy. */
  MatrixView<su2double> secondary;     /*!< \brief Secondary variables of a general fluid model. */
  const unsigned short* nNeighbor = nullptr;
  /*--- Mitigation of outliers and the memory of non-physical reconstructions, the latter is updated. ---*/
  const uint8_t* outlier = nullptr;
  int8_t* nonPhysCounter = nullptr;
};

/*!
 * \brief Nodes of a (pack of) edge(s), position iNode (0 for i, 1 for j).
 */
SU2_HOST_DEVICE FORCEINLINE unsigned long edgeNode(const FlowView& v, unsigned long iEdge, unsigned long iNode) {
  return v.edgeNodes[iNode][iEdge];
}
template <class T, size_t N>
FORCEINLINE simd::Array<T, N> edgeNode(const FlowView& v, simd::Array<T, N> iEdge, unsigned long iNode) {
  /*--- SIMD edges are contiguous. ---*/
  return simd::Array<T, N>(&v.edgeNodes[iNode][iEdge[0]]);
}

/*!
 * \brief Number of neighbors of a (pack of) point(s).
 */
SU2_HOST_DEVICE FORCEINLINE su2double numNeighbor(const FlowView& v, unsigned long idx) { return v.nNeighbor[idx]; }
template <class T, size_t N>
FORCEINLINE simd::Array<su2double, N> numNeighbor(const FlowView& v, const simd::Array<T, N>& idx) {
  simd::Array<su2double, N> n;
  for (size_t k = 0; k < N; ++k) n[k] = v.nNeighbor[idx[k]];
  return n;
}

}  // namespace ef
