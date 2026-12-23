/*!
 * \file turb_sa_des.hpp
 * \brief Length scale and LES mode of the hybrid RANS/LES models of SA (DES, DDES, ZDES, EDDES) and the vortex tilting
 *        measure of EDDES, at one point, for the kernels of the device.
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
#include "../../../../Common/include/option_structure.hpp"

/*!
 * \note The operations and their order are those of CTurbSASolver::SetDES_LengthScale and
 * CTurbSAVariable::SetVortex_Tilting, which keep their own code (the host results must not change).
 * Where the vorticity is zero the measures are 0/0: the maxima and minima are written as std::max and std::min
 * ((a < b) ? b : a and (b < a) ? b : a), so that a NaN is kept or dropped as on the host.
 */
namespace sa_des {

SU2_HOST_DEVICE inline double Max(double a, double b) { return (a < b) ? b : a; }
SU2_HOST_DEVICE inline double Min(double a, double b) { return (b < a) ? b : a; }

/*! \brief The settings of the models. */
struct Params {
  int kind = NO_HYBRIDRANSLES; /*!< \brief ENUM_HYBRIDRANSLES. */
  double constDES = 0.65;      /*!< \brief DES_CONST. */
  double filterWidth = -1.0;   /*!< \brief LES_FILTER_WIDTH, used if positive. */
  bool enforceLES = false;     /*!< \brief ENFORCE_LES. */
};

/*!
 * \brief Vortex tilting measure of a point (EDDES).
 * \param[in] nDim - 2 or 3.
 * \param[in] velGrad - Gradient of the velocity, (i, j).
 * \param[in] vorticity - Three components.
 * \param[in] muT - Eddy viscosity of the turbulence model.
 * \param[in] laminarViscosity - Laminar viscosity.
 */
template <class Gradient>
SU2_HOST_DEVICE inline double VortexTilting(unsigned nDim, const Gradient& velGrad, const double* vorticity, double muT,
                                            double laminarViscosity) {
  double Strain[3][3] = {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}}, StrainDotVort[3], numVecVort[3];

  Strain[0][0] = velGrad(0, 0);
  Strain[1][0] = 0.5 * (velGrad(1, 0) + velGrad(0, 1));
  Strain[0][1] = 0.5 * (velGrad(0, 1) + velGrad(1, 0));
  Strain[1][1] = velGrad(1, 1);
  if (nDim == 3) {
    Strain[0][2] = 0.5 * (velGrad(2, 0) + velGrad(0, 2));
    Strain[1][2] = 0.5 * (velGrad(2, 1) + velGrad(1, 2));
    Strain[2][0] = 0.5 * (velGrad(0, 2) + velGrad(2, 0));
    Strain[2][1] = 0.5 * (velGrad(1, 2) + velGrad(2, 1));
    Strain[2][2] = velGrad(2, 2);
  }

  const double Omega =
      sqrt(vorticity[0] * vorticity[0] + vorticity[1] * vorticity[1] + vorticity[2] * vorticity[2]);

  StrainDotVort[0] = Strain[0][0] * vorticity[0] + Strain[0][1] * vorticity[1] + Strain[0][2] * vorticity[2];
  StrainDotVort[1] = Strain[1][0] * vorticity[0] + Strain[1][1] * vorticity[1] + Strain[1][2] * vorticity[2];
  StrainDotVort[2] = Strain[2][0] * vorticity[0] + Strain[2][1] * vorticity[1] + Strain[2][2] * vorticity[2];

  numVecVort[0] = StrainDotVort[1] * vorticity[2] - StrainDotVort[2] * vorticity[1];
  numVecVort[1] = StrainDotVort[2] * vorticity[0] - StrainDotVort[0] * vorticity[2];
  numVecVort[2] = StrainDotVort[0] * vorticity[1] - StrainDotVort[1] * vorticity[0];

  const double numerator = sqrt(6.0) * sqrt(numVecVort[0] * numVecVort[0] + numVecVort[1] * numVecVort[1] +
                                            numVecVort[2] * numVecVort[2]);
  const double trace0 = 3.0 * (pow(Strain[0][0], 2.0) + pow(Strain[1][1], 2.0) + pow(Strain[2][2], 2.0));
  const double trace1 = pow(Strain[0][0] + Strain[1][1] + Strain[2][2], 2.0);
  const double denominator = pow(Omega, 2.0) * sqrt(trace0 - trace1);

  return (numerator / denominator) * Max(1.0, 0.2 * laminarViscosity / muT);
}

/*! \brief The flow data of a point that the length scale needs (the vorticity has three components). */
struct PointData {
  unsigned long iPoint = 0;
  unsigned nDim = 3;
  double wallDistance = 0.0, maxLength = 0.0, density = 0.0, laminarViscosity = 0.0, eddyViscosity = 0.0;
  const double* vorticity = nullptr;
};

/*!
 * \brief Length scale and LES mode of a point.
 * \param[in] par - Model and its settings.
 * \param[in] p - Data of the point.
 * \param[in] velGrad - Gradient of the velocity of the point, (i, j).
 * \param[in] neighbors, nNeigh - Points connected to this one by an edge (ZDES, EDDES).
 * \param[in] coord, coordLd - Coordinates of all the points, row major.
 * \param[in] vortexTilting - Vortex tilting of all the points (EDDES only).
 * \param[out] lengthScale, lesSensor - Results.
 */
template <class Gradient, class Index>
SU2_HOST_DEVICE inline void LengthScale(const Params& par, const PointData& p, const Gradient& velGrad,
                                        const Index* neighbors, unsigned long nNeigh, const double* coord,
                                        size_t coordLd, const double* vortexTilting, double& lengthScale,
                                        double& lesSensor) {
  const unsigned nDim = p.nDim;
  const double k2 = pow(0.41, 2);
  const double f_max = 1.0, f_min = 0.1, a1 = 0.15, a2 = 0.3;
  const double wallDistance = p.wallDistance, constDES = par.constDES;
  const double kinematicViscosity = p.laminarViscosity / p.density;
  const double kinematicViscosityTurb = p.eddyViscosity / p.density;
  const double* coord_i = coord + p.iPoint * coordLd;

  double uijuij = 0.0;
  for (unsigned iDim = 0; iDim < nDim; iDim++) {
    for (unsigned jDim = 0; jDim < nDim; jDim++) uijuij += pow(velGrad(iDim, jDim), 2);
  }
  uijuij = sqrt(fabs(uijuij));
  uijuij = Max(uijuij, 1e-10);

  lengthScale = 0.0;
  lesSensor = 0.0;

  /*--- The part that DDES, ZDES and EDDES share: the shielding function, and the length scale from distDES. ---*/
  auto shield = [&]() {
    const double r_d = (kinematicViscosityTurb + kinematicViscosity) / (uijuij * k2 * pow(wallDistance, 2.0));
    return 1.0 - tanh(pow(8.0 * r_d, 3.0));
  };
  auto finish = [&](double f_d, double maxDelta) {
    const double distDES = constDES * maxDelta;
    lengthScale = wallDistance - f_d * Max(0.0, (wallDistance - distDES));
    lesSensor = (wallDistance <= distDES) ? 0.0 : f_d;
    if (par.enforceLES) {
      lengthScale = distDES;
      lesSensor = 1.0;
    }
  };

  switch (par.kind) {
    case SA_DES: {
      double maxDelta = p.maxLength;
      if (par.filterWidth > 0.0) maxDelta = par.filterWidth;
      const double distDES = constDES * maxDelta;
      lengthScale = Min(distDES, wallDistance);
      lesSensor = (wallDistance <= distDES) ? 0.0 : 1.0;
      if (par.enforceLES) {
        lengthScale = distDES;
        lesSensor = 1.0;
      }
      break;
    }
    case SA_DDES: {
      double maxDelta = p.maxLength;
      if (par.filterWidth > 0.0) maxDelta = par.filterWidth;
      finish(shield(), maxDelta);
      break;
    }
    case SA_ZDES: {
      const double deltaDDES = p.maxLength;
      double delta[3] = {}, ratioOmega[3] = {};

      for (unsigned long k = 0; k < nNeigh; ++k) {
        const double* coord_j = coord + static_cast<size_t>(neighbors[k]) * coordLd;
        for (unsigned iDim = 0; iDim < nDim; iDim++) {
          const double deltaAux = fabs(coord_j[iDim] - coord_i[iDim]);
          delta[iDim] = Max(delta[iDim], deltaAux);
        }
      }

      const double omega = sqrt(p.vorticity[0] * p.vorticity[0] + p.vorticity[1] * p.vorticity[1] +
                                p.vorticity[2] * p.vorticity[2]);
      for (unsigned iDim = 0; iDim < 3; iDim++) ratioOmega[iDim] = p.vorticity[iDim] / omega;

      double maxDelta = sqrt(pow(ratioOmega[0], 2) * delta[1] * delta[2] + pow(ratioOmega[1], 2) * delta[0] * delta[2] +
                             pow(ratioOmega[2], 2) * delta[0] * delta[1]);

      const double f_d = shield();
      if (f_d < 0.99) maxDelta = deltaDDES;
      if (par.filterWidth > 0.0) maxDelta = par.filterWidth;
      finish(f_d, maxDelta);
      break;
    }
    case SA_EDDES: {
      double vortexTiltingMeasure = vortexTilting[p.iPoint];

      const double omega = sqrt(p.vorticity[0] * p.vorticity[0] + p.vorticity[1] * p.vorticity[1] +
                                p.vorticity[2] * p.vorticity[2]);
      double ratioOmega[3] = {};
      for (unsigned iDim = 0; iDim < 3; iDim++) ratioOmega[iDim] = p.vorticity[iDim] / omega;

      const double deltaDDES = p.maxLength;

      double ln_max = 0.0;
      for (unsigned long k = 0; k < nNeigh; ++k) {
        const unsigned long jPoint = neighbors[k];
        const double* coord_j = coord + jPoint * coordLd;
        double delta[3] = {};
        for (unsigned iDim = 0; iDim < nDim; iDim++) delta[iDim] = fabs(coord_j[iDim] - coord_i[iDim]);
        double ln[3];
        ln[0] = delta[1] * ratioOmega[2] - delta[2] * ratioOmega[1];
        ln[1] = delta[2] * ratioOmega[0] - delta[0] * ratioOmega[2];
        ln[2] = delta[0] * ratioOmega[1] - delta[1] * ratioOmega[0];
        const double aux_ln = sqrt(ln[0] * ln[0] + ln[1] * ln[1] + ln[2] * ln[2]);
        ln_max = Max(ln_max, aux_ln);
        vortexTiltingMeasure += vortexTilting[jPoint];
      }
      vortexTiltingMeasure /= (nNeigh + 1);

      const double f_kh =
          Max(f_min, Min(f_max, f_min + ((f_max - f_min) / (a2 - a1)) * (vortexTiltingMeasure - a1)));

      const double f_d = shield();

      double maxDelta = (ln_max / sqrt(3.0)) * f_kh;
      if (f_d < 0.999) maxDelta = deltaDDES;
      if (par.filterWidth > 0.0) maxDelta = par.filterWidth;
      finish(f_d, maxDelta);
      break;
    }
  }
}

}  // namespace sa_des
