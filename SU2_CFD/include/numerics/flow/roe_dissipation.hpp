/*!
 * \file roe_dissipation.hpp
 * \brief Coefficient of the low dissipation Roe schemes (ROE_LOW_DISSIPATION= FD, NTS) and the Ducros shock sensor, at
 *        one point, for the kernels of the device.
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

#include <cmath>

#include "../../../../Common/include/code_config.hpp"

/*!
 * \note The operations and their order are those of CNSVariable::SetRoe_Dissipation_FD and _NTS and of
 * CEulerSolver::SetUpwind_Ducros_Sensor, which keep their own code (the host results must not change).
 * The maxima are written as std::max ((a < b) ? b : a), so that a NaN is kept or dropped as on the host.
 */
namespace roe_dissipation {

SU2_HOST_DEVICE inline double Max(double a, double b) { return (a < b) ? b : a; }

/*!
 * \brief The blending function of DDES (FD).
 * \param[in] nDim - 2 or 3.
 * \param[in] velGrad - Gradient of the velocity, (i, j).
 * \param[in] density, laminarViscosity, eddyViscosity, wallDistance - Of the point.
 */
template <class Gradient>
SU2_HOST_DEVICE inline double FD_Coefficient(unsigned nDim, const Gradient& velGrad, double density,
                                             double laminarViscosity, double eddyViscosity, double wallDistance) {
  const double k2 = pow(0.41, 2.0);

  double uijuij = 0.0;
  for (unsigned iDim = 0; iDim < nDim; ++iDim)
    for (unsigned jDim = 0; jDim < nDim; ++jDim) uijuij += pow(velGrad(iDim, jDim), 2);

  uijuij = Max(sqrt(uijuij), 1e-10);

  const double nu = laminarViscosity / density;
  const double nu_t = eddyViscosity / density;
  const double r_d = (nu + nu_t) / (uijuij * k2 * pow(wallDistance, 2));

  return 1.0 - tanh(pow(8.0 * r_d, 3.0));
}

/*!
 * \brief The function of Travin and Shur (NTS).
 * \param[in] vorticity - Three components.
 * \param[in] strainMag, density, laminarViscosity, eddyViscosity - Of the point.
 * \param[in] delta - Maximum edge length of the point (zero on the coarse multigrid levels, as on the host).
 * \param[in] constDES - DES_CONST.
 * \param[in] invTimeScale - Freestream velocity over the reference length.
 */
SU2_HOST_DEVICE inline double NTS_Coefficient(const double* vorticity, double strainMag, double density,
                                              double laminarViscosity, double eddyViscosity, double delta,
                                              double constDES, double invTimeScale) {
  const double cnu = pow(0.09, 1.5), ch1 = 3.0, ch2 = 1.0, ch3 = 2.0, sigma_max = 1.0;

  double Omega_2 = 0.0;
  for (unsigned iDim = 0; iDim < 3; iDim++) Omega_2 += pow(vorticity[iDim], 2);
  const double Omega = sqrt(Omega_2);

  const double Baux = (ch3 * Omega * Max(strainMag, Omega)) / Max((pow(strainMag, 2) + Omega_2) * 0.5, 1E-20);
  const double Gaux = tanh(pow(Baux, 4.0));

  const double Kaux = Max(sqrt((Omega_2 + pow(strainMag, 2)) * 0.5), 0.1 * invTimeScale);

  const double nu = laminarViscosity / density;
  const double nu_t = eddyViscosity / density;
  const double Lturb = sqrt((nu + nu_t) / (cnu * Kaux));

  const double Aaux = ch2 * Max((constDES * delta / Lturb) / Gaux - 0.5, 0.0);

  return sigma_max * tanh(pow(Aaux, ch1));
}

/*!
 * \brief The Ducros sensor of one point of the neighborhood, FD_DUCROS (nts false) or NTS_DUCROS (nts true).
 * \param[in] velGrad - Gradient of the velocity of the point, (i, j).
 * \param[in] vorticity - Only the first nDim components are read, as on the host.
 */
template <class Gradient>
SU2_HOST_DEVICE inline double Ducros(unsigned nDim, const Gradient& velGrad, const double* vorticity, bool nts) {
  double uixi = 0.0;
  for (unsigned iDim = 0; iDim < nDim; iDim++) uixi += velGrad(iDim, iDim);

  double Omega = 0.0;
  for (unsigned iDim = 0; iDim < nDim; iDim++) Omega += pow(vorticity[iDim], 2);
  Omega = sqrt(Omega);

  if (!nts) return -uixi / (fabs(uixi) + Omega + 1e-20);
  return pow(uixi, 2.0) / (pow(uixi, 2.0) + pow(Omega, 2.0) + 1e-20);
}

}  // namespace roe_dissipation
