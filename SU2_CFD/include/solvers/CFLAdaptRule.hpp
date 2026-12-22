/*!
 * \file CFLAdaptRule.hpp
 * \brief The rule that adapts the local CFL number of one point (CFL_ADAPT= YES), used by the CPU loop of
 *        CSolver::AdaptCFLNumber and by the device kernel of CFlowStateDevice.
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

/*!
 * \brief Data of the CFL adaption that are the same for all the points of a grid level, and the rule of one point.
 */
template <class T>
struct CFLAdaptRule {
  T factorDecrease, factorIncrease; /*!< \brief CFL_ADAPT_PARAM. */
  T cflMin, cflMax;                 /*!< \brief CFL_ADAPT_PARAM. */
  T mgFactor;                       /*!< \brief Reduction factor of the CFL of the grid level. */
  bool reduceCFL, canIncrease, resetCFL; /*!< \brief Decisions from the linear and nonlinear residuals. */

  /*!
   * \brief New CFL number of a point.
   * \param[in] CFL - Current local CFL number.
   * \param[in] underRelaxation - Smallest under-relaxation factor of the last nonlinear update of the point.
   */
  SU2_HOST_DEVICE T operator()(T CFL, T underRelaxation) const {
    /*--- If we apply a small under-relaxation parameter for stability,
     then we should reduce the CFL before the next iteration. If we
     are able to add the entire nonlinear update (under-relaxation = 1)
     then we schedule an increase the CFL number for the next iteration. ---*/

    T CFLFactor = 1.0;
    if (underRelaxation < 0.1 || reduceCFL) {
      CFLFactor = factorDecrease;
    } else if ((underRelaxation >= 0.1 && underRelaxation < 1.0) || !canIncrease) {
      CFLFactor = 1.0;
    } else {
      CFLFactor = factorIncrease;
    }

    /*--- Check if we are hitting the min or max and adjust. ---*/

    if (CFL * CFLFactor <= cflMin) {
      CFL = cflMin;
      CFLFactor = mgFactor;
    } else if (CFL * CFLFactor >= cflMax) {
      CFL = cflMax;
      CFLFactor = mgFactor;
    }

    /*--- If we detect a stalled nonlinear residual, then force the CFL
     for all points to the minimum temporarily to restart the ramp. ---*/

    if (resetCFL) {
      CFL = cflMin;
      CFLFactor = mgFactor;
    }

    CFL *= CFLFactor;
    return CFL;
  }
};
