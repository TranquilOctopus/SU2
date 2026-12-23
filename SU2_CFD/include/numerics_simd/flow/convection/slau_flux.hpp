/*!
 * \file slau_flux.hpp
 * \brief SLAU and SLAU2 schemes (compressible flow, ideal gas), the fluxes of the edge kernel of the schemes without
 *        vectorized CPU numerics (scalar_upwind_flux.hpp).
 * \author P. Gomes, E. Molina, A. Bueno, F. Palacios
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

#include "../../util.hpp"
#include "../variables.hpp"
#include "../edge_data.hpp"
#include "common.hpp"

namespace ef {

/*!
 * \brief SLAU and SLAU2 schemes, the computations of CUpwSLAU_Flow (and CUpwSLAU2_Flow) and of their base class
 *        CUpwAUSMPLUS_SLAU_Base_Flow, which must be changed together with this.
 * \tparam SLAU2 - The only difference is the dissipation of the pressure flux.
 */
template <size_t NDIM, bool SLAU2>
struct SLAUFlux {
  static constexpr size_t nDim = NDIM;
  static constexpr FluxScheme kScheme = SLAU2 ? FluxScheme::SLAU2 : FluxScheme::SLAU;
  static constexpr size_t nVar = nDim + 2;
  /*! \brief Variables of one side of the face: velocities, pressure, density and enthalpy, in the order of the
   *         derivatives of the accurate Jacobians. */
  static constexpr size_t nSide = nDim + 3;
  using Side = Vector<double, nSide>;

  /*!
   * \brief Mass flux (per unit area) and pressure of the face.
   */
  SU2_HOST_DEVICE FORCEINLINE static void massAndPressure(const double gamma, const Vector<double, nDim>& unitNormal,
                                                          const Side& Vi, const Side& Vj, const double dissipation,
                                                          double& mdot, double& pressure) {
    const double p_i = Vi(nDim), p_j = Vj(nDim);
    const double rho_i = Vi(nDim + 1), rho_j = Vj(nDim + 1);

    double projVel_i = 0.0, projVel_j = 0.0, sqVel_i = 0.0, sqVel_j = 0.0;
    for (size_t iDim = 0; iDim < nDim; ++iDim) {
      projVel_i += Vi(iDim) * unitNormal(iDim);
      projVel_j += Vj(iDim) * unitNormal(iDim);
      sqVel_i += Vi(iDim) * Vi(iDim);
      sqVel_j += Vj(iDim) * Vj(iDim);
    }

    const double energy_i = Vi(nDim + 2) - p_i / rho_i;
    const double soundSpeed_i = sqrt(fabs(gamma * (gamma - 1) * (energy_i - 0.5 * sqVel_i)));
    const double energy_j = Vj(nDim + 2) - p_j / rho_j;
    const double soundSpeed_j = sqrt(fabs(gamma * (gamma - 1) * (energy_j - 0.5 * sqVel_j)));

    /*--- Interface speed of sound and left/right Mach numbers. ---*/
    const double aF = 0.5 * (soundSpeed_i + soundSpeed_j);
    const double mL = projVel_i / aF;
    const double mR = projVel_j / aF;

    /*--- Smooth function of the local Mach number. ---*/
    const double machTilde = fmin(1.0, (1.0 / aF) * sqrt(0.5 * (sqVel_i + sqVel_j)));
    const double chi = (1.0 - machTilde) * (1.0 - machTilde);
    const double fRho = -fmax(fmin(mL, 0.0), -1.0) * fmin(fmax(mR, 0.0), 1.0);

    /*--- Mean normal velocity with density weighting. ---*/
    const double vnMag = (rho_i * fabs(projVel_i) + rho_j * fabs(projVel_j)) / (rho_i + rho_j);
    const double vnMagL = (1.0 - fRho) * vnMag + fRho * fabs(projVel_i);
    const double vnMagR = (1.0 - fRho) * vnMag + fRho * fabs(projVel_j);

    mdot = 0.5 * (rho_i * (projVel_i + vnMagL) + rho_j * (projVel_j - vnMagR) - (chi / aF) * (p_j - p_i));

    /*--- Pressure function. ---*/
    double betaL, betaR;

    if (fabs(mL) < 1.0) {
      betaL = 0.25 * (2.0 - mL) * ((mL + 1.0) * (mL + 1.0));
    } else {
      betaL = (mL >= 0) ? 1.0 : 0.0;
    }
    if (fabs(mR) < 1.0) {
      betaR = 0.25 * (2.0 + mR) * ((mR - 1.0) * (mR - 1.0));
    } else {
      betaR = (mR >= 0) ? 0.0 : 1.0;
    }

    pressure = 0.5 * (p_i + p_j) + 0.5 * (betaL - betaR) * (p_i - p_j);

    if (!SLAU2) {
      pressure += dissipation * (1.0 - chi) * (betaL + betaR - 1.0) * 0.5 * (p_i + p_j);
    } else {
      pressure += dissipation * sqrt(0.5 * (sqVel_i + sqVel_j)) * (betaL + betaR - 1.0) * aF * 0.5 * (rho_i + rho_j);
    }
  }

  /*!
   * \brief Flux and Jacobians of an edge (the signature of the fluxes of scalarUpwindEdgeFlux).
   */
  template <class PrimVarType>
  SU2_HOST_DEVICE FORCEINLINE static void finalizeFlux(Vector<double, nVar>& flux, Matrix<double, nVar, nVar>& jac_i,
                                                       Matrix<double, nVar, nVar>& jac_j, const bool implicit,
                                                       const FlowParams& p, const double area,
                                                       const Vector<double, nDim>& unitNormal,
                                                       const Vector<double, nDim>& normal, const CPair<PrimVarType>& V,
                                                       const unsigned long iPoint, const unsigned long jPoint,
                                                       const FlowView& view) {
    Side Vi, Vj;
    Vector<double, nVar> psi_i, psi_j;
    psi_i(0) = 1.0;
    psi_j(0) = 1.0;
    for (size_t iDim = 0; iDim < nDim; ++iDim) {
      Vi(iDim) = psi_i(iDim + 1) = V.i.velocity(iDim);
      Vj(iDim) = psi_j(iDim + 1) = V.j.velocity(iDim);
    }
    Vi(nDim) = V.i.pressure();
    Vj(nDim) = V.j.pressure();
    Vi(nDim + 1) = V.i.density();
    Vj(nDim + 1) = V.j.density();
    Vi(nDim + 2) = psi_i(nDim + 1) = V.i.enthalpy();
    Vj(nDim + 2) = psi_j(nDim + 1) = V.j.enthalpy();

    /*--- 1 without ROE_LOW_DISSIPATION. ---*/
    const double dissipation = roeDissipation(iPoint, jPoint, p.roeLowDiss, view);

    double mdot, pressure;
    massAndPressure(p.gamma, unitNormal, Vi, Vj, dissipation, mdot, pressure);
    const double dissFlux = fabs(mdot);

    flux(0) = mdot;
    for (size_t iDim = 0; iDim < nDim; ++iDim) {
      flux(iDim + 1) = 0.5 * mdot * (psi_i(iDim + 1) + psi_j(iDim + 1)) +
                       0.5 * dissFlux * (psi_i(iDim + 1) - psi_j(iDim + 1)) + unitNormal(iDim) * pressure;
    }
    flux(nDim + 1) =
        0.5 * mdot * (psi_i(nDim + 1) + psi_j(nDim + 1)) + 0.5 * dissFlux * (psi_i(nDim + 1) - psi_j(nDim + 1));
    for (size_t iVar = 0; iVar < nVar; ++iVar) flux(iVar) *= area;

    if (!implicit) return;

    if (p.accurateJacobian) {
      accurateJacobian(p.gamma, area, unitNormal, normal, psi_i, psi_j, dissipation, mdot, pressure, Vi, Vj, jac_i,
                       jac_j);
    } else {
      approximateJacobian(p.gamma, area, unitNormal, normal, Vi, Vj, jac_i, jac_j);
    }
  }

  /*!
   * \brief Jacobians of the Roe scheme without entropy fix, CUpwAUSMPLUS_SLAU_Base_Flow::ApproximateJacobian.
   */
  SU2_HOST_DEVICE FORCEINLINE static void approximateJacobian(const double gamma, const double area,
                                                              const Vector<double, nDim>& unitNormal,
                                                              const Vector<double, nDim>& normal, const Side& Vi,
                                                              const Side& Vj, Matrix<double, nVar, nVar>& jac_i,
                                                              Matrix<double, nVar, nVar>& jac_j) {
    /*--- Roe average, not roeAveragedVariables which does not take absolute values under the square roots. ---*/
    const double R = sqrt(fabs(Vj(nDim + 1) / Vi(nDim + 1)));
    const double density = R * Vi(nDim + 1);
    Vector<double, nDim> velocity;
    double projVel = 0.0, sqVel = 0.0;
    for (size_t iDim = 0; iDim < nDim; ++iDim) {
      velocity(iDim) = (R * Vj(iDim) + Vi(iDim)) / (R + 1);
      projVel += velocity(iDim) * unitNormal(iDim);
      sqVel += velocity(iDim) * velocity(iDim);
    }
    const double enthalpy = (R * Vj(nDim + 2) + Vi(nDim + 2)) / (R + 1);
    const double soundSpeed = sqrt(fabs((gamma - 1) * (enthalpy - 0.5 * sqVel)));

    Vector<double, nVar> lambda;
    for (size_t iDim = 0; iDim < nDim; ++iDim) lambda(iDim) = fabs(projVel);
    lambda(nDim) = fabs(projVel + soundSpeed);
    lambda(nDim + 1) = fabs(projVel - soundSpeed);

    const auto pMat = pMatrix(gamma, density, velocity, projVel, soundSpeed, unitNormal);
    const auto pMatInv = pMatrixInv(gamma, density, velocity, projVel, soundSpeed, unitNormal);

    /*--- Scale 0.5 because the flux is ~ 0.5*(fc_i+fc_j)*Normal. ---*/
    jac_i = inviscidProjJac(gamma, &Vi(0), Vi(nDim + 2) - Vi(nDim) / Vi(nDim + 1), normal, 0.5);
    jac_j = inviscidProjJac(gamma, &Vj(0), Vj(nDim + 2) - Vj(nDim) / Vj(nDim + 1), normal, 0.5);

    for (size_t iVar = 0; iVar < nVar; ++iVar) {
      for (size_t jVar = 0; jVar < nVar; ++jVar) {
        double projModJacTensor = 0.0;
        for (size_t kVar = 0; kVar < nVar; ++kVar) {
          projModJacTensor += pMat(iVar, kVar) * lambda(kVar) * pMatInv(kVar, jVar);
        }
        jac_i(iVar, jVar) += 0.5 * projModJacTensor * area;
        jac_j(iVar, jVar) -= 0.5 * projModJacTensor * area;
      }
    }
  }

  /*!
   * \brief Jacobians with finite differences of the mass flux and pressure wrt the primitives,
   *        CUpwAUSMPLUS_SLAU_Base_Flow::AccurateJacobian (USE_ACCURATE_FLUX_JACOBIANS).
   * \note As there, the sides are perturbed and restored in place, and the sign of the upwinding and the factor of
   *       the last terms are those of the mass flux of the last perturbation.
   */
  SU2_HOST_DEVICE FORCEINLINE static void accurateJacobian(
      const double gamma, const double area, const Vector<double, nDim>& unitNormal, const Vector<double, nDim>& normal,
      const Vector<double, nVar>& psi_i, const Vector<double, nVar>& psi_j, const double dissipation, double mdot,
      double pressure, Side Vi, Side Vj, Matrix<double, nVar, nVar>& jac_i, Matrix<double, nVar, nVar>& jac_j) {
    constexpr double finDiffStep = 1e-4;
    Side dmdot_dVi, dpres_dVi, dmdot_dVj, dpres_dVj;

    for (size_t iVar = 0; iVar < nSide; ++iVar) {
      dmdot_dVi(iVar) = -mdot;
      dpres_dVi(iVar) = -pressure;
      dmdot_dVj(iVar) = -mdot;
      dpres_dVj(iVar) = -pressure;
    }

    for (size_t iVar = 0; iVar < nSide; ++iVar) {
      /*--- Perturb side i. ---*/
      double epsilon = finDiffStep * fmax(1.0, fabs(Vi(iVar)));
      Vi(iVar) += epsilon;
      massAndPressure(gamma, unitNormal, Vi, Vj, dissipation, mdot, pressure);
      dmdot_dVi(iVar) += mdot;
      dpres_dVi(iVar) += pressure;
      dmdot_dVi(iVar) /= epsilon;
      dpres_dVi(iVar) /= epsilon;
      Vi(iVar) -= epsilon;

      /*--- Perturb side j. ---*/
      epsilon = finDiffStep * fmax(1.0, fabs(Vj(iVar)));
      Vj(iVar) += epsilon;
      massAndPressure(gamma, unitNormal, Vi, Vj, dissipation, mdot, pressure);
      dmdot_dVj(iVar) += mdot;
      dpres_dVj(iVar) += pressure;
      dmdot_dVj(iVar) /= epsilon;
      dpres_dVj(iVar) /= epsilon;
      Vj(iVar) -= epsilon;
    }

    /*--- Chain rule to the conservatives (ideal gas). ---*/
    Vector<double, nVar> dmdot_dUi, dmdot_dUj, dpres_dUi, dpres_dUj;
    double sqVel_i = 0.0, sqVel_j = 0.0, dHi_drhoi = 0.0, dHj_drhoj = 0.0;
    const double oneOnRho_i = 1.0 / Vi(nDim + 1), oneOnRho_j = 1.0 / Vj(nDim + 1);

    for (size_t jVar = 0; jVar < nVar; ++jVar) {
      /*--- Derivatives of the primitives wrt conservative "jVar". ---*/
      Side dVi_dUi, dVj_dUj;
      for (size_t iVar = 0; iVar < nSide; ++iVar) {
        dVi_dUi(iVar) = 0.0;
        dVj_dUj(iVar) = 0.0;
      }

      if (jVar == 0) {  // Density
        for (size_t iDim = 0; iDim < nDim; ++iDim) {
          dVi_dUi(iDim) = -Vi(iDim) * oneOnRho_i;
          dVj_dUj(iDim) = -Vj(iDim) * oneOnRho_j;
          sqVel_i += Vi(iDim) * Vi(iDim);
          sqVel_j += Vj(iDim) * Vj(iDim);
        }
        dVi_dUi(nDim) = 0.5 * (gamma - 1) * sqVel_i;
        dVj_dUj(nDim) = 0.5 * (gamma - 1) * sqVel_j;
        dVi_dUi(nDim + 1) = dVj_dUj(nDim + 1) = 1.0;
        dHi_drhoi = 0.5 * (gamma - 2.0) * sqVel_i - gamma * Vi(nDim) / ((gamma - 1.0) * Vi(nDim + 1));
        dHj_drhoj = 0.5 * (gamma - 2.0) * sqVel_j - gamma * Vj(nDim) / ((gamma - 1.0) * Vj(nDim + 1));
        dVi_dUi(nDim + 2) = dHi_drhoi * oneOnRho_i;
        dVj_dUj(nDim + 2) = dHj_drhoj * oneOnRho_j;
      } else if (jVar == nVar - 1) {  // rho*Energy
        dVi_dUi(nDim) = dVj_dUj(nDim) = gamma - 1;
        dVi_dUi(nDim + 2) = gamma * oneOnRho_i;
        dVj_dUj(nDim + 2) = gamma * oneOnRho_j;
      } else {  // Momentum
        dVi_dUi(jVar - 1) = oneOnRho_i;
        dVj_dUj(jVar - 1) = oneOnRho_j;
        dVi_dUi(nDim) = -(gamma - 1) * Vi(jVar - 1);
        dVj_dUj(nDim) = -(gamma - 1) * Vj(jVar - 1);
        dVi_dUi(nDim + 2) = dVi_dUi(nDim) * oneOnRho_i;
        dVj_dUj(nDim + 2) = dVj_dUj(nDim) * oneOnRho_j;
      }

      dmdot_dUi(jVar) = 0.0;
      dpres_dUi(jVar) = 0.0;
      dmdot_dUj(jVar) = 0.0;
      dpres_dUj(jVar) = 0.0;
      for (size_t iVar = 0; iVar < nSide; ++iVar) {
        dmdot_dUi(jVar) += dmdot_dVi(iVar) * dVi_dUi(iVar);
        dpres_dUi(jVar) += dpres_dVi(iVar) * dVi_dUi(iVar);
        dmdot_dUj(jVar) += dmdot_dVj(iVar) * dVj_dUj(iVar);
        dpres_dUj(jVar) += dpres_dVj(iVar) * dVj_dUj(iVar);
      }
    }

    /*--- Assemble, assuming phi = |mdot|. ---*/
    const bool fromI = mdot > 0.0;
    const double mdotHat = area * mdot * (fromI ? oneOnRho_i : oneOnRho_j);

    for (size_t iVar = 0; iVar < nVar; ++iVar) {
      const double psiHat = area * (fromI ? psi_i(iVar) : psi_j(iVar));
      for (size_t jVar = 0; jVar < nVar; ++jVar) {
        jac_i(iVar, jVar) = psiHat * dmdot_dUi(jVar);
        jac_j(iVar, jVar) = psiHat * dmdot_dUj(jVar);
      }
    }

    for (size_t iDim = 0; iDim < nDim; ++iDim) {
      for (size_t jVar = 0; jVar < nVar; ++jVar) {
        jac_i(iDim + 1, jVar) += normal(iDim) * dpres_dUi(jVar);
        jac_j(iDim + 1, jVar) += normal(iDim) * dpres_dUj(jVar);
      }
    }

    /*--- Derivatives of psi wrt the conservatives, of the upwind side. ---*/
    auto& jac = fromI ? jac_i : jac_j;
    const Side& V = fromI ? Vi : Vj;
    for (size_t iDim = 0; iDim < nDim; ++iDim) {
      jac(iDim + 1, 0) -= mdotHat * V(iDim);
      jac(iDim + 1, iDim + 1) += mdotHat;
      jac(nVar - 1, iDim + 1) -= mdotHat * (gamma - 1) * V(iDim);
    }
    jac(nVar - 1, 0) += mdotHat * (fromI ? dHi_drhoi : dHj_drhoj);
    jac(nVar - 1, nVar - 1) += mdotHat * gamma;
  }
};

}  // namespace ef
