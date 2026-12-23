/*!
 * \file saDeviceCheck.hpp
 * \brief Interface of the kernels that run the Spalart-Allmaras numerics (edge flux, source, eddy viscosity, vorticity
 *        and strain rate) on the device, one thread per edge or per point (saDeviceCheck.cu).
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
#include "../../../SU2_CFD/include/numerics/turbulent/turb_sa_edge_flux_gpu.hpp"

namespace sa_device {

/*!
 * \brief Row-major matrix of one point (e.g. the gradient of the velocity) with the two ways of indexing that the
 *        point functions of the numerics use: [i][j] and (i, j).
 */
struct RowView {
  const double* ptr = nullptr;
  size_t ld = 0;

  SU2_HOST_DEVICE const double* operator[](size_t i) const { return ptr + i * ld; }
  SU2_HOST_DEVICE const double& operator()(size_t i, size_t j) const { return ptr[i * ld + j]; }
};

/*!
 * \brief Data read by the SA edge flux, on the host (all the arrays are copied to the device by the function below).
 * \note The length of the arrays follows from nEdge, nPoint and the leading dimensions of the views.
 */
struct EdgeFluxData {
  const unsigned long* edgeNodes[2] = {nullptr, nullptr};
  ef::MatrixView<su2double> normal;  /*!< \brief Normals of the edges, one row per edge. */
  const double* massFlux = nullptr;  /*!< \brief Mass flux of the edges, only for a bounded scalar. */
  ef::MatrixView<su2double> coord, gridVel;
  sf::ScalarNodesView scalar;
  sf::FlowNodesView flow;
};

/*!
 * \brief Computes the flux and Jacobians of the SA equation of every edge on the device (CScalarFlux_SA with one
 *        equation, the interior edge: both rows are computed).
 * \param[in] nDim - 2 or 3.
 * \param[in] incompressible - Layout of the flow primitives (compressible or incompressible).
 * \param[in] opt - Flags of the flux (the interior ones are those that the solver passes, see ScalarFluxOptions).
 * \param[in] params - Discretization of the scalar and of the velocity reconstruction.
 * \param[in] sa - Constants of the model.
 * \param[in] data - The data on the host.
 * \param[in] nEdge, nPoint - Number of edges and points.
 * \param[out] out - Six values per edge: flux_i, flux_j, jac_ii, jac_ij, jac_ji, jac_jj (the Jacobians are written
 *             only if opt.implicit).
 * \return False if the combination of arguments has no kernel.
 */
bool ComputeSAEdgeFluxes(unsigned nDim, bool incompressible, const ScalarFluxOptions& opt,
                         const sf::ScalarFluxParams& params, const sgpu::SAEdgeParams& sa, const EdgeFluxData& data,
                         size_t nEdge, size_t nPoint, std::vector<double>& out);

/*!
 * \brief The variants of the SA source that have a kernel (the policies of CSourceBase_TurbSA).
 */
enum class SAVariant { BASELINE, NEGATIVE, EDWARDS };

/*!
 * \brief Data read by the SA source of every point, on the host.
 */
struct SourceData {
  const double* nue = nullptr;
  const double* density = nullptr;
  const double* laminarViscosity = nullptr;
  const double* dist = nullptr;
  const double* roughness = nullptr;
  const double* strainMag = nullptr;
  const double* volume = nullptr;
  const double* vorticity = nullptr;    /*!< \brief 3 values per point. */
  const double* velGrad = nullptr;      /*!< \brief nDim x nDim per point (row-major, dv_i/dx_j). */
  const double* gradNue = nullptr;      /*!< \brief nDim per point. */
};

/*!
 * \brief Computes the SA source (residual and diagonal Jacobian) of every point on the device.
 * \param[in] nDim - 2 or 3.
 * \param[in] variant - Baseline, negative or Edwards SA.
 * \param[in] ft2 - Whether the ft2 term is used.
 * \param[in] rotation - Whether the rotation correction is used.
 * \param[in] data - The data on the host.
 * \param[in] nPoint - Number of points.
 * \param[out] residual, jacobian - One value per point.
 */
bool ComputeSASource(unsigned nDim, SAVariant variant, bool ft2, bool rotation, const SourceData& data, size_t nPoint,
                     std::vector<double>& residual, std::vector<double>& jacobian);

/*!
 * \brief Computes the SA eddy viscosity of every point on the device.
 */
bool ComputeSAEddyViscosity(bool negativeSA, size_t nPoint, const double* rho, const double* mu, const double* nuHat,
                            const double* roughness, const double* wallDistance, std::vector<double>& muT);

/*!
 * \brief Computes the vorticity (3 values per point) and the strain rate magnitude of every point on the device.
 * \param[in] velGrad - nDim x nDim per point.
 * \param[in] vy, y - Second velocity component and second coordinate (for the axisymmetric strain).
 */
bool ComputeVorticityStrain(unsigned nDim, bool axisymmetric, size_t nPoint, const double* velGrad, const double* vy,
                            const double* y, std::vector<double>& vorticity, std::vector<double>& strainMag);

}  // namespace sa_device

#endif
