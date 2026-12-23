/*!
 * \file common.hpp
 * \brief Common diffusion-related methods.
 * \author P. Gomes, F. Palacios, T. Economon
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

#include "../../CNumericsSIMD.hpp"
#include "../../util.hpp"
#include "../variables.hpp"
#include "../edge_data.hpp"

namespace ef {

/*!
 * \note As in convection/common.hpp, these are templates on the type of the values, Real, a SIMD array
 * or a scalar, that can be called from the host and the device.
 */

/*!
 * \brief Average gradients at i/j points.
 */
template<size_t nVar, size_t nDim, class Int, class GradientType>
SU2_HOST_DEVICE FORCEINLINE Matrix<typename CValueTraits<Int>::Double,nVar,nDim> averageGradient(
    const Int& iPoint, const Int& jPoint, const GradientType& gradient) {
  auto avgGrad = gatherVariables<nVar,nDim>(iPoint, gradient);
  auto grad_j = gatherVariables<nVar,nDim>(jPoint, gradient);
  for (size_t iVar = 0; iVar < nVar; ++iVar) {
    for (size_t iDim = 0; iDim < nDim; ++iDim) {
      avgGrad(iVar,iDim) *= 0.5;
      avgGrad(iVar,iDim) += 0.5 * grad_j(iVar,iDim);
    }
  }
  return avgGrad;
}

/*!
 * \brief Correct average gradient with the directional derivative to avoid decoupling.
 */
template<size_t nVar, size_t nDim, class PrimitiveType, class Real>
SU2_HOST_DEVICE FORCEINLINE void correctGradient(const PrimitiveType& V,
                                                 const Vector<Real,nDim>& vector_ij,
                                                 const Real& dist2_ij,
                                                 Matrix<Real,nVar,nDim>& avgGrad) {
  for (size_t iVar = 0; iVar < nVar; ++iVar) {
    Real corr = (dot(avgGrad[iVar],vector_ij) - V.j.all(iVar) + V.i.all(iVar)) / dist2_ij;
    for (size_t iDim = 0; iDim < nDim; ++iDim) {
      avgGrad(iVar,iDim) -= corr * vector_ij(iDim);
    }
  }
}

/*!
 * \brief Compute the stress tensor.
 * \note Second viscosity term ignored.
 */
template<size_t nVar, size_t nDim, class Real>
SU2_HOST_DEVICE FORCEINLINE Matrix<Real,nDim,nDim> stressTensor(const CNonDeduced<Real>& viscosity,
                                                                const Matrix<Real,nVar,nDim>& grad) {
  /*--- Hydrostatic term. ---*/
  Real velDiv = 0.0;
  for (size_t iDim = 0; iDim < nDim; ++iDim) {
    velDiv += grad(iDim+1,iDim);
  }
  Real pTerm = 2.0/3.0 * viscosity * velDiv;

  Matrix<Real,nDim,nDim> tau;
  for (size_t iDim = 0; iDim < nDim; ++iDim) {
    /*--- Deviatoric term. ---*/
    for (size_t jDim = 0; jDim < nDim; ++jDim) {
      tau(iDim,jDim) = viscosity * (grad(jDim+1,iDim) + grad(iDim+1,jDim));
    }
    tau(iDim,iDim) -= pTerm;
  }
  return tau;
}

/*!
 * \brief SA-QCR2000 modification of the stress tensor.
 */
template<class MatrixType, size_t nDim, class Real>
SU2_HOST_DEVICE FORCEINLINE void addQCR(const MatrixType& grad, Matrix<Real,nDim,nDim>& tau,
                                        CNonDeduced<Real> turb_fraction) {
  constexpr passivedouble c_cr1 = 0.3;

  /*--- Denominator, antisymmetric normalized rotation tensor. ---*/
  Real denom = 0.0;
  for (size_t iDim = 0; iDim < nDim; ++iDim)
    for (size_t jDim = 0; jDim < nDim; ++jDim)
      denom += grad(iDim+1,jDim) * grad(iDim+1,jDim);

  const Real factor = 1 / sqrt(fmax(denom,1e-10));

  /*--- Compute the QCR term, and update the stress tensor. ---*/
  Matrix<Real,nDim,nDim> qcr;
  for (size_t iDim = 0; iDim < nDim; ++iDim) {
    for (size_t jDim = 0; jDim < nDim; ++jDim) {
      qcr(iDim,jDim) = 0.0;
      for (size_t kDim = 0; kDim < nDim; ++kDim) {
        Real O_ik = (grad(iDim+1,kDim) - grad(kDim+1,iDim)) * factor;
        Real O_jk = (grad(jDim+1,kDim) - grad(kDim+1,jDim)) * factor;
        qcr(iDim,jDim) += O_ik*tau(jDim,kDim) + O_jk*tau(iDim,kDim);
      }
    }
  }
  for (size_t iDim = 0; iDim < nDim; ++iDim)
    for (size_t jDim = 0; jDim < nDim; ++jDim)
      tau(iDim,jDim) -= turb_fraction * c_cr1 * qcr(iDim,jDim);
}

/*!
 * \brief Scale the stress tensor according to the target (from a
 *        wall function) magnitude in the tangential direction.
 */
template<class Int, class Container, size_t nDim, class Real>
SU2_HOST_DEVICE FORCEINLINE void addTauWall(const Int& iPoint, const Int& jPoint,
                                            const Container& tauWall,
                                            const Vector<Real,nDim>& unitNormal,
                                            Matrix<Real,nDim,nDim>& tau) {

  Real tauWall_i = fmax(gatherVariables(iPoint, tauWall), 0.0);
  Real tauWall_j = fmax(gatherVariables(jPoint, tauWall), 0.0);

  Real isWall_i = tauWall_i > 0.0;
  Real isWall_j = tauWall_j > 0.0;
  /*--- Arithmetic xor. ---*/
  Real isNormalEdge = isWall_i+isWall_j - 2*isWall_i*isWall_j;

  /*--- Tau wall is 0 for edges that are not normal to walls. ---*/
  Real tauWall_ij = (tauWall_i+tauWall_j) * isNormalEdge;

  /*--- Scale is 1 for those edges, i.e. tau is not changed. ---*/
  Real scale =
      tauWall_ij / fmax(norm(tangentProjection(tau,unitNormal)), EPS) + (1.0-isNormalEdge);

  for (size_t iDim = 0; iDim < nDim; ++iDim)
    for (size_t jDim = 0; jDim < nDim; ++jDim)
      tau(iDim,jDim) *= scale;
}

/*!
 * \brief Jacobian of the stress tensor (compressible flow).
 */
template<size_t nVar, size_t nDim, class PrimitiveType, class Real>
SU2_HOST_DEVICE FORCEINLINE Matrix<Real,nDim,nVar> stressTensorJacobian(const PrimitiveType& V,
                                                                        const Vector<Real,nDim>& normal,
                                                                        const Real& dist_ij) {
  Real viscosity = V.laminarVisc() + V.eddyVisc();
  Real xi = viscosity / (V.density() * dist_ij);
  Matrix<Real,nDim,nVar> jac;
  for (size_t iDim = 0; iDim < nDim; ++iDim) {
    /*--- Momentum. ---*/
    for (size_t jDim = 0; jDim < nDim; ++jDim) {
      jac(iDim,jDim+1) = (-1/3.0) * xi * normal(iDim) * normal(jDim);
    }
    jac(iDim,iDim+1) -= xi;
    /*--- Density. ---*/
    jac(iDim,0) = -dot<nDim>(&jac(iDim,1), V.velocity());
    /*--- Energy. ---*/
    jac(iDim,nDim+1) = 0.0;
  }
  return jac;
}

/*!
 * \brief Viscous flux for compressible flows.
 */
template<size_t nVar, size_t nDim, class PrimitiveType, class Real>
SU2_HOST_DEVICE FORCEINLINE Vector<Real,nVar> viscousFlux(const PrimitiveType& V,
                                                          const Matrix<Real,nDim,nDim>& tau,
                                                          const Vector<Real,nDim>& heatFlux,
                                                          const Vector<Real,nDim>& normal) {
  Vector<Real,nVar> flux;
  flux(0) = 0.0;
  for (size_t iDim = 0; iDim < nDim; ++iDim) {
    /*--- Using the symmetry of the tensor. ---*/
    flux(iDim+1) = dot(tau[iDim], normal);
  }
  flux(nDim+1) = 0.0;
  for (size_t iDim = 0; iDim < nDim; ++iDim) {
    auto viscWork = dot<nDim>(tau[iDim], V.velocity());
    flux(nDim+1) += normal(iDim) * (heatFlux(iDim) + viscWork);
  }
  return flux;
}

}  // namespace ef
