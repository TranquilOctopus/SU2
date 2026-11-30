/*!
 * \file edge_view_host.hpp
 * \brief Builds the views of the flow edge kernels from the host containers.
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

#include "edge_data.hpp"
#include "convection/common.hpp"
#include "../../variables/CEulerVariable.hpp"
#include "../../../../Common/include/geometry/CGeometry.hpp"

namespace ef {

static_assert(MAX_OUTLIER_MITIGATION == CEulerVariable::MAX_OUTLIER_MITIGATION,
              "The outlier mitigation of the kernels differs from that of the solver.");

/*!
 * \brief View of a host matrix.
 */
inline MatrixView<su2double> makeMatrixView(const su2activematrix& matrix) {
  MatrixView<su2double> view;
  view.ptr = matrix.data();
  view.ld = matrix.cols();
  return view;
}

/*!
 * \brief View of a host vector.
 */
inline VectorView<su2double> makeVectorView(const su2activevector& vector) {
  VectorView<su2double> view;
  view.ptr = vector.data();
  return view;
}

/*!
 * \brief View of a host (point, variable, dimension) array.
 */
inline Matrix3View<su2double> makeMatrix3View(const CVectorOfMatrix& array) {
  Matrix3View<su2double> view;
  view.ptr = array.data();
  view.ld = array.outerStride();
  view.inner = array.cols();
  return view;
}

/*!
 * \brief View of the data of the mesh and solution that the flow edge kernels read, which does not depend on
 *        the scheme (see also the "completeView" of the numerics classes).
 */
inline FlowView makeFlowView(const CGeometry& geometry, const CEulerVariable& solution) {
  FlowView view;
  view.edgeNodes[0] = geometry.edges->GetNodePtr(0);
  view.edgeNodes[1] = geometry.edges->GetNodePtr(1);
  view.normal = makeMatrixView(geometry.edges->GetNormal());
  view.coord = makeMatrixView(geometry.nodes->GetCoord());
  view.primitives = makeMatrixView(solution.GetPrimitive());
  view.gradRecon = makeMatrix3View(solution.GetGradient_Reconstruction());
  view.limiter = makeMatrixView(solution.GetLimiter_Primitive());
  view.lambda = makeVectorView(solution.GetLambda());
  view.sensor = makeVectorView(solution.GetSensor());
  view.undivLaplacian = makeMatrixView(solution.GetUndivided_Laplacian());
  view.gridVel = makeMatrixView(geometry.nodes->GetGridVel());
  view.nNeighbor = geometry.nodes->GetnNeighbor().data();
  view.outlier = solution.OutlierMitigation.data();
  view.nonPhysCounter = solution.NonPhysicalEdgeCounter.data();
  return view;
}

/*!
 * \brief Makes the compiler treat the view as memory that any store may modify.
 * \note The data that the view replaces was reached through the geometry and solution objects, and the compiler
 * has to assume that the stores of the counters of non-physical reconstructions (bytes) may modify those objects,
 * so it reads the pointers again after them. A view that lives in registers is not subject to that, which changes
 * the structure of the code generated for the flux (the control flow, and the order in which the compiler
 * reassociates sums). The host is compiled with -ffast-math, therefore that changes the last digits of the
 * results, this keeps them as they were before the view.
 */
FORCEINLINE void keepInMemory(FlowView& view) {
#if defined(__GNUC__) || defined(__clang__)
  asm volatile("" : : "r"(&view) : "memory");
#endif
}

}  // namespace ef
