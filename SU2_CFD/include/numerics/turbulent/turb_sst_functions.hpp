/*!
 * \file turb_sst_functions.hpp
 * \brief Functions of the Menter SST model at a point (blending, eddy viscosity, source), shared by the host and the device.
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
#include "../../../../Common/include/toolboxes/geometry_toolbox.hpp"

/*!
 * \brief Cross diffusion and blending functions of the SST model at a point (the formulas of
 *        CTurbSSTVariable::SetBlendingFunc, without the transition model, which only the host has).
 * \note Plain data only, so that the host variable class and the kernels of the device share it. The operations are in
 *       the order of the host code.
 * \param[in] nDim - Number of dimensions.
 * \param[in] gradK - Gradient of the turbulent kinetic energy (nDim contiguous values).
 * \param[in] gradW - Gradient of the specific dissipation (nDim contiguous values).
 * \param[in] k - Turbulent kinetic energy.
 * \param[in] omega - Specific dissipation rate.
 * \param[in] mu - Laminar dynamic viscosity.
 * \param[in] dist - Distance to the wall.
 * \param[in] rho - Density.
 * \param[in] sigma_om2 - Model constant.
 * \param[in] beta_star - Model constant.
 * \param[in] prod_lim_const - Constant of the production limiter (it sets the lower limit of the cross diffusion).
 * \param[out] F1 - First blending function.
 * \param[out] F2 - Second blending function.
 * \param[out] CDkw - Cross diffusion.
 */
SU2_HOST_DEVICE FORCEINLINE void SSTBlendingFunctions(unsigned short nDim, const su2double* gradK,
                                                      const su2double* gradW, const su2double& k,
                                                      const su2double& omega, const su2double& mu,
                                                      const su2double& dist, const su2double& rho,
                                                      const su2double& sigma_om2, const su2double& beta_star,
                                                      const su2double& prod_lim_const, su2double& F1, su2double& F2,
                                                      su2double& CDkw) {
  /*--- Cross diffusion ---*/

  CDkw = 0.0;
  for (unsigned short iDim = 0; iDim < nDim; iDim++) CDkw += gradK[iDim] * gradW[iDim];
  CDkw *= 2.0 * rho * sigma_om2 / omega;
  CDkw = max(CDkw, pow(10.0, -prod_lim_const));

  /*--- F1 ---*/

  su2double arg2A = sqrt(k) / (beta_star * omega * dist + EPS * EPS);
  su2double arg2B = 500.0 * mu / (rho * dist * dist * omega + EPS * EPS);
  su2double arg2 = max(arg2A, arg2B);
  su2double arg1 = min(arg2, 4.0 * rho * sigma_om2 * k / (CDkw * dist * dist + EPS * EPS));
  F1 = tanh(pow(arg1, 4.0));

  /*--- F2 ---*/

  arg2 = max(2.0 * arg2A, arg2B);
  F2 = tanh(pow(arg2, 2.0));
}

/*!
 * \brief Eddy viscosity of the SST model at a point (the formula of CTurbSSTSolver::Postprocessing).
 * \param[in] v1994 - Whether the vorticity is used instead of the strain rate (version 1994 of the model).
 * \param[in] rho - Density.
 * \param[in] a1 - Model constant.
 * \param[in] k - Turbulent kinetic energy.
 * \param[in] omega - Specific dissipation rate.
 * \param[in] vorticity - Vorticity (3 components).
 * \param[in] strainMag - Magnitude of the strain rate.
 * \param[in] F2 - Second blending function.
 * \return Dynamic eddy viscosity.
 */
SU2_HOST_DEVICE FORCEINLINE su2double SSTEddyViscosity(bool v1994, const su2double& rho, const su2double& a1,
                                                       const su2double& k, const su2double& omega,
                                                       const su2double* vorticity, const su2double& strainMag,
                                                       const su2double& F2) {
  const su2double VorticityMag = max(GeometryToolbox::Norm(3, vorticity), 1e-12);
  const su2double StrainMag = max(strainMag, 1e-12);

  const auto& eddy_visc_var = v1994 ? VorticityMag : StrainMag;
  return max(0.0, rho * a1 * k / max(a1 * omega, eddy_visc_var * F2));
}

/*!
 * \brief Constants of the SST source (see CTurbSSTSolver, the array of the closure constants).
 */
struct SSTSourceConstants {
  su2double beta_1 = 0.0, beta_2 = 0.0, beta_star = 0.0, a1 = 0.0, alfa_1 = 0.0, alfa_2 = 0.0;
  su2double prod_lim_const = 0.0;
  su2double kAmb = 0.0, omegaAmb = 0.0; /*!< \brief Ambient values of the sustaining terms. */
};

/*!
 * \brief Residual and Jacobian of the SST source at a point, for the base model: production from the strain rate,
 *        with the production limiter, version 1994 or 2003, with or without the sustaining terms.
 * \note This is what CSourcePieceWise_TurbSST does for that set of options (the CPU source calls this function, so
 *       does the device). The production variants (vorticity, Kato-Launder, compressibility, UQ), the transition
 *       model and the axisymmetric terms are only on the host.
 * \param[in] c - Constants.
 * \param[in] v1994 - Version 1994 (the production of omega is not limited).
 * \param[in] sust - Sustaining terms.
 * \param[in] rho - Density.
 * \param[in] muT - Eddy viscosity.
 * \param[in] k - Turbulent kinetic energy.
 * \param[in] w - Specific dissipation rate.
 * \param[in] F1 - First blending function.
 * \param[in] strainMag - Magnitude of the strain rate.
 * \param[in] dist - Distance to the wall (the source is zero for points closer than 1e-10).
 * \param[in] volume - Volume of the control volume.
 * \param[out] residual - Source of k and omega, times the volume (2 values).
 * \param[out] jacobian - Derivatives of the residual w.r.t. the conservative variables, row major (4 values).
 */
SU2_HOST_DEVICE FORCEINLINE void SSTSourceResidual(const SSTSourceConstants& c, bool v1994, bool sust,
                                                   const su2double& rho, const su2double& muT, const su2double& k,
                                                   const su2double& w, const su2double& F1,
                                                   const su2double& strainMag, const su2double& dist,
                                                   const su2double& volume, su2double* residual,
                                                   su2double* jacobian) {
  residual[0] = 0.0;
  residual[1] = 0.0;
  jacobian[0] = 0.0;
  jacobian[1] = 0.0;
  jacobian[2] = 0.0;
  jacobian[3] = 0.0;

  /*--- Computation of blended constants for the source terms ---*/

  const su2double alfa_blended = F1 * c.alfa_1 + (1.0 - F1) * c.alfa_2;
  const su2double beta_blended = F1 * c.beta_1 + (1.0 - F1) * c.beta_2;

  if (dist > 1e-10) {
    /*--- Production limiter. ---*/
    const su2double prod_limit = c.prod_lim_const * c.beta_star * rho * w * k;

    const su2double P = muT * pow(strainMag, 2);
    su2double pk = max(0.0, min(P, prod_limit));

    /*--- Production limiter only for V2003, recompute for V1994. ---*/
    su2double pw;
    if (v1994) {
      pw = alfa_blended * rho * pow(strainMag, 2);
    } else {
      pw = (alfa_blended * rho / muT) * pk;
    }

    /*--- Sustaining terms, if desired. Note that if the production terms are
          larger equal than the sustaining terms, the original formulation is
          obtained again. ---*/
    if (sust) {
      const su2double sust_k = c.beta_star * rho * c.kAmb * c.omegaAmb;
      const su2double sust_w = beta_blended * rho * c.omegaAmb * c.omegaAmb;
      pk = max(pk, sust_k);
      pw = max(pw, sust_w);
    }

    /*--- Dissipation ---*/

    const su2double dk = c.beta_star * rho * w * k;
    const su2double dw = beta_blended * rho * w * w;

    /*--- Add the production and dissipation terms to the residuals. ---*/

    residual[0] += pk * volume;
    residual[1] += pw * volume;

    residual[0] -= dk * volume;
    residual[1] -= dw * volume;

    /*--- Cross diffusion is included in the viscous fluxes, not this source term. ---*/

    /*--- Implicit part ---*/

    jacobian[0] = -c.beta_star * w * volume;
    jacobian[1] = -c.beta_star * k * volume;
    jacobian[2] = 0.0;
    jacobian[3] = -2.0 * beta_blended * w * volume;
  }
}
