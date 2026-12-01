/*!
 * \file vorticity_strain.hpp
 * \brief Vorticity and strain rate magnitude at a point, from the gradient of the velocity.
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
 * \note The functions take plain data only and are called by the flow solvers on the host
 * (CFVMFlowSolverBase::ComputeVorticityAndStrainMag) and by the kernels of the device, where the gradient is
 * a view of the device arrays.
 */

/*!
 * \brief Vorticity at a point.
 * \tparam MatrixType - Gradient of the velocity, indexed (iDim, jDim).
 * \param[in] nDim - Number of dimensions.
 * \param[in] velocityGradient - Gradient of the velocity, dv_i/dx_j.
 * \param[out] vorticity - The three components, the first two are zero in 2D.
 */
template <class MatrixType>
SU2_HOST_DEVICE FORCEINLINE void ComputeVorticityAtPoint(unsigned short nDim, const MatrixType& velocityGradient,
                                                         su2double* vorticity) {
  vorticity[0] = 0.0;
  vorticity[1] = 0.0;
  vorticity[2] = velocityGradient(1, 0) - velocityGradient(0, 1);

  if (nDim == 3) {
    vorticity[0] = velocityGradient(2, 1) - velocityGradient(1, 2);
    vorticity[1] = -(velocityGradient(2, 0) - velocityGradient(0, 2));
  }
}

/*!
 * \brief Magnitude of the strain rate tensor at a point.
 * \tparam MatrixType - Gradient of the velocity, indexed (iDim, jDim).
 * \param[in] nDim - Number of dimensions.
 * \param[in] axisymmetric - Whether the flow is axisymmetric, which adds the hoop strain.
 * \param[in] velocityGradient - Gradient of the velocity, dv_i/dx_j.
 * \param[in] vy - Second component of the velocity.
 * \param[in] y - Second coordinate of the point.
 * \param[out] strainMag - The magnitude, accumulated in place (the argument may refer to the storage of the result).
 */
template <class MatrixType>
SU2_HOST_DEVICE FORCEINLINE void ComputeStrainMagAtPoint(unsigned short nDim, bool axisymmetric,
                                                         const MatrixType& velocityGradient, const su2double& vy,
                                                         const su2double& y, su2double& strainMag) {
  strainMag = 0.0;

  /*--- Add diagonal part ---*/

  for (unsigned long iDim = 0; iDim < nDim; iDim++) {
    strainMag += pow(velocityGradient(iDim, iDim), 2);
  }
  if (axisymmetric && y > EPS) {
    strainMag += pow(vy / y, 2);
  }

  /*--- Add off diagonals ---*/

  strainMag += 2.0 * pow(0.5 * (velocityGradient(0, 1) + velocityGradient(1, 0)), 2);

  if (nDim == 3) {
    strainMag += 2.0 * pow(0.5 * (velocityGradient(0, 2) + velocityGradient(2, 0)), 2);
    strainMag += 2.0 * pow(0.5 * (velocityGradient(1, 2) + velocityGradient(2, 1)), 2);
  }

  strainMag = sqrt(2.0 * strainMag);
}
