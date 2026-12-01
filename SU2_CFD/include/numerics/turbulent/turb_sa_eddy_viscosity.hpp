/*!
 * \file turb_sa_eddy_viscosity.hpp
 * \brief Eddy viscosity of the Spalart-Allmaras model at a point.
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

/*!
 * \brief Eddy viscosity of the SA model at a point (the formula of CTurbSASolver::Postprocessing).
 * \note Plain data only, so that the host solver and the kernels of the device share it.
 * \param[in] negativeSA - Whether nu tilde may be negative (SA_OPTIONS= NEGATIVE), which makes the viscosity zero.
 * \param[in] rho - Density.
 * \param[in] mu - Laminar dynamic viscosity.
 * \param[in] nuHat - The SA variable.
 * \param[in] roughness - Roughness height of the nearest wall (0 for smooth walls).
 * \param[in] wallDistance - Distance to the wall.
 * \return Dynamic eddy viscosity.
 */
SU2_HOST_DEVICE FORCEINLINE su2double SAEddyViscosity(bool negativeSA, const su2double& rho, const su2double& mu,
                                                      const su2double& nuHat, const su2double& roughness,
                                                      const su2double& wallDistance) {
  const su2double cv1_3 = 7.1 * 7.1 * 7.1, cR1 = 0.5, rough_const = 0.03;

  const su2double nu = mu / rho;
  const su2double dist = wallDistance + rough_const * roughness;

  su2double Ji = nuHat / nu;
  if (roughness > 1.0e-10) Ji += cR1 * roughness / (dist + EPS);

  const su2double Ji_3 = Ji * Ji * Ji;
  const su2double fv1 = Ji_3 / (Ji_3 + cv1_3);

  su2double muT = rho * fv1 * nuHat;

  if (negativeSA && nuHat < 0) muT = 0.0;

  return muT;
}
