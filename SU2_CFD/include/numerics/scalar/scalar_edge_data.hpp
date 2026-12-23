/*!
 * \file scalar_edge_data.hpp
 * \brief Plain data (views and parameters) read by the scalar edge flux kernels, on the host and on the device.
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
#include "../../../../Common/include/option_structure.hpp"
#include "../../numerics_simd/device/edge_data.hpp"

/*!
 * \note The scalar edge flux of numerics/scalar/scalar_edge_flux.hpp reads the solution through "sides" (EdgeSide)
 * that offer the accessors of the host variable classes (GetSolution, GetGradient, GetPrimitive...). The types of
 * this file offer the same accessors on top of flat arrays, so that the same flux code runs on the device, one edge
 * per thread, where the arrays are in device memory and nothing else (no CConfig, CVariable...) is reachable. The
 * flat views are those of the flow edge kernels (see ef::MatrixView), the gathers are those of C2DContainer::get.
 */
namespace sf {

/*!
 * \brief Constants of the discretization of a scalar edge flux that are read from the configuration.
 * \note Filled by the host, once per nonlinear iteration (see CUpwScalarBase). The limiter of the scalar is
 * already resolved: it is NONE once its freezing iteration (LIMITER_ITER) has passed.
 */
struct ScalarFluxParams {
  su2double kappa = 0.0;       /*!< \brief U-MUSCL kappa of the scalar. */
  su2double umusclRamp = 1.0;  /*!< \brief Ramp of the U-MUSCL reconstruction. */
  su2double kappaFlow = 0.0;   /*!< \brief U-MUSCL kappa of the flow, for the velocity (and density). */
  LIMITER limiterType = LIMITER::NONE;      /*!< \brief Limiter of the scalar. */
  LIMITER limiterTypeFlow = LIMITER::NONE;  /*!< \brief Limiter of the flow. */
  bool musclFlow = false;      /*!< \brief Whether the velocity is reconstructed along with the scalar. */
};

/*!
 * \brief Data of the scalar solver at the points, with the accessors of CScalarVariable.
 */
struct ScalarNodesView {
  ef::MatrixView<su2double> solution;
  ef::Matrix3View<su2double> gradient;       /*!< \brief Gradient (diffusion). */
  ef::Matrix3View<su2double> gradRecon;      /*!< \brief Gradient used for reconstruction. */
  ef::MatrixView<su2double> limiter;
  ef::VectorView<su2double> f1;              /*!< \brief First blending function (SST). */

  SU2_HOST_DEVICE const ef::MatrixView<su2double>& GetSolution() const { return solution; }
  SU2_HOST_DEVICE const ef::Matrix3View<su2double>& GetGradient() const { return gradient; }
  SU2_HOST_DEVICE const ef::Matrix3View<su2double>& GetGradient_Reconstruction() const { return gradRecon; }
  SU2_HOST_DEVICE const ef::MatrixView<su2double>& GetLimiter() const { return limiter; }
  SU2_HOST_DEVICE const ef::VectorView<su2double>& GetF1blending() const { return f1; }
};

/*!
 * \brief Data of the flow solver at the points, with the accessors of CFlowVariable that the scalar fluxes use.
 */
struct FlowNodesView {
  ef::MatrixView<su2double> primitives;
  ef::Matrix3View<su2double> gradRecon;      /*!< \brief Gradient of the primitives used for reconstruction. */
  ef::MatrixView<su2double> limiter;         /*!< \brief Limiter of the primitives. */
  unsigned short nPrimVarGrad = 0;           /*!< \brief Number of primitives that have a gradient. */

  SU2_HOST_DEVICE const ef::MatrixView<su2double>& GetPrimitive() const { return primitives; }
  SU2_HOST_DEVICE const ef::Matrix3View<su2double>& GetGradient_Reconstruction() const { return gradRecon; }
  SU2_HOST_DEVICE const ef::MatrixView<su2double>& GetLimiter_Primitive() const { return limiter; }
  SU2_HOST_DEVICE unsigned short GetnPrimVarGrad() const { return nPrimVarGrad; }
};

}  // namespace sf
