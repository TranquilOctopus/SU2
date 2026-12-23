/*!
 * \file edgeFluxDeviceCheck.hpp
 * \brief Computes the compressible flow edge fluxes and Jacobians on the device, one thread per edge, with
 *        the code that the SIMD numerics run on the host (see edgeFluxDeviceCheck.cu).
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

#include "../../../Common/include/code_config.hpp"

/*--- Only exists in builds with CUDA that are not AD builds, the header is empty otherwise. ---*/
#ifdef SU2_ENABLE_GEOMETRY_DEVICE

#include <cstddef>
#include <cstdint>
#include <vector>

#include "../../../SU2_CFD/include/numerics_simd/device/edge_data.hpp"

namespace ef_device {

/*!
 * \brief Schemes that have a kernel in edgeFluxDeviceCheck.cu.
 */
using Scheme = ef::FluxScheme;

/*!
 * \brief Computes the flux and Jacobians of every edge on the device (the viscous terms are available for
 *        ROE and JST only). All the arrays that the view points to are copied to the device, and the
 *        counters of non-physical reconstructions are copied back.
 * \param[in] nDim - 2 or 3.
 * \param[in] scheme - Scheme to use.
 * \param[in] viscous - Whether to add the viscous terms.
 * \param[in] params - Constants of the scheme.
 * \param[in] implicit - Whether to compute the Jacobians (only then jac_i and jac_j are written).
 * \param[in] umusclRamp - Ramp of the U-MUSCL reconstruction.
 * \param[in] view - Data of the edges and points, on the host. The length of the arrays follows from nEdge,
 *            nPoint and the leading dimensions of the view.
 * \param[in] nEdge, nPoint - Number of edges and points.
 * \param[out] flux - Flux, one row of nDim+2 values per edge.
 * \param[out] jac_i, jac_j - Jacobians (row-major), (nDim+2)^2 values per edge. Written only if implicit.
 * \return False if the combination of arguments does not have a kernel.
 */
bool ComputeEdgeFluxes(unsigned nDim, Scheme scheme, bool viscous, const ef::FlowParams& params, bool implicit,
                       double umusclRamp, const ef::FlowView& view, size_t nEdge, size_t nPoint,
                       std::vector<double>& flux, std::vector<double>& jac_i, std::vector<double>& jac_j);

}  // namespace ef_device

#endif
