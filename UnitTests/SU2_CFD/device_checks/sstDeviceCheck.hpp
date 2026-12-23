/*!
 * \file sstDeviceCheck.hpp
 * \brief Interface of the kernels that run the Menter SST numerics (edge flux, blending functions, eddy viscosity and
 *        source) on the device, one thread per edge or per point (sstDeviceCheck.cu).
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
#include <vector>

#include "../../../SU2_CFD/include/numerics/scalar/scalar_edge_data.hpp"
#include "../../../SU2_CFD/include/numerics/scalar/scalar_edge_flux_gpu.hpp"
#include "saDeviceCheck.hpp"
#include "../../../SU2_CFD/include/numerics/turbulent/turb_sst_edge_flux_gpu.hpp"
#include "../../../SU2_CFD/include/numerics/turbulent/turb_sst_functions.hpp"

namespace sst_device {

/*!
 * \brief Data read by the SST edge flux, on the host (same layout as that of the SA edge flux, with the first
 *        blending function in sa_device::EdgeFluxData::scalar.f1).
 */
using EdgeFluxData = sa_device::EdgeFluxData;

/*!
 * \brief Computes the flux and Jacobians of the two SST equations of every edge on the device (CScalarFlux_SST, the
 *        interior edge: both rows are computed).
 * \param[in] nDim - 2 or 3.
 * \param[in] incompressible - Layout of the flow primitives (compressible or incompressible).
 * \param[in] opt - Flags of the flux.
 * \param[in] params - Discretization of the scalars and of the velocity reconstruction.
 * \param[in] data - The data on the host (all the arrays are copied to the device by the function).
 * \param[in] nEdge, nPoint - Number of edges and points.
 * \param[out] out - 20 values per edge: flux_i (2), flux_j (2), jac_ii (2x2), jac_ij, jac_ji, jac_jj (the Jacobians
 *             are written only if opt.implicit).
 * \return False if the combination of arguments has no kernel.
 */
bool ComputeSSTEdgeFluxes(unsigned nDim, bool incompressible, const ScalarFluxOptions& opt,
                          const sf::ScalarFluxParams& params, const EdgeFluxData& data, size_t nEdge, size_t nPoint,
                          std::vector<double>& out);

/*!
 * \brief Data read by the blending functions, the eddy viscosity and the source of every point, on the host.
 */
struct PointData {
  const double* k = nullptr;
  const double* omega = nullptr;
  const double* density = nullptr;
  const double* laminarViscosity = nullptr;
  const double* eddyViscosity = nullptr;
  const double* dist = nullptr;
  const double* strainMag = nullptr;
  const double* volume = nullptr;
  const double* vorticity = nullptr;  /*!< \brief 3 values per point. */
  const double* gradient = nullptr;   /*!< \brief Gradient of k then of omega, 2 x nDim per point. */
  const double* F1 = nullptr;
  const double* F2 = nullptr;
};

/*!
 * \brief Computes the cross diffusion and the blending functions of every point on the device.
 * \param[out] out - Three values per point: F1, F2, CDkw.
 */
bool ComputeSSTBlending(unsigned nDim, double sigma_om2, double beta_star, double prod_lim_const, const PointData& data,
                        size_t nPoint, std::vector<double>& out);

/*!
 * \brief Computes the eddy viscosity of every point on the device (needs the vorticity, the strain rate, k, omega,
 *        the density and F2 of data).
 */
bool ComputeSSTEddyViscosity(bool v1994, double a1, const PointData& data, size_t nPoint, std::vector<double>& muT);

/*!
 * \brief Computes the source (residual and Jacobian) of every point on the device.
 * \param[out] residual - 2 values per point.
 * \param[out] jacobian - 4 values per point, row major.
 */
bool ComputeSSTSource(const SSTSourceConstants& constants, bool v1994, bool sust, const PointData& data, size_t nPoint,
                      std::vector<double>& residual, std::vector<double>& jacobian);

}  // namespace sst_device

#endif
