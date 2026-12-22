/*!
 * \file inc_edge_data.hpp
 * \brief Parameters of the device edge kernel of the density-based incompressible flow.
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

namespace ef {

/*!
 * \brief Convective scheme of the incompressible edge kernel.
 */
enum class IncFluxScheme { FDS, JST, LAX };

/*!
 * \brief What the incompressible edge kernel needs to know of the problem. Whether to compute the Jacobians and the
 *        ramp of the reconstruction change during the run, they are given to each call.
 */
struct IncEdgeSetup {
  unsigned nDim = 0;
  bool energy = false;          /*!< \brief CConfig::GetEnergy_Equation. */
  bool variableDensity = false; /*!< \brief CConfig::GetVariable_Density_Model. */
  bool viscous = false;         /*!< \brief Whether the viscous terms are added. */
  bool correct = false;         /*!< \brief Correct the average gradient (finest grid only). */
  bool muscl = false;
  su2double umusclKappa = 0.0;
  LIMITER limiterType = LIMITER::NONE;
  /*--- Centered schemes (CCentJSTInc_Flow, CCentLaxInc_Flow). ---*/
  IncFluxScheme scheme = IncFluxScheme::FDS;
  bool ld2 = false;        /*!< \brief LD2 correction of the mean velocity and pressure (needs the gradients). */
  su2double kappa0 = 0.0;  /*!< \brief Lax-Friedrich dissipation (CConfig::GetKappa_1st_Flow). */
  su2double kappa2 = 0.0;  /*!< \brief JST second order dissipation. */
  su2double kappa4 = 0.0;  /*!< \brief JST fourth order dissipation. */
  su2double fixFactor = 1.0; /*!< \brief CConfig::GetCent_Inc_Jac_Fix_Factor. */
};

}  // namespace ef
