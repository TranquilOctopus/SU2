/*!
 * \file centered_flux.hpp
 * \brief Centered convective schemes (compressible flow), the part that runs on host and device.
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
#include "common.hpp"

namespace ef {

/*!
 * \brief Classical JST scheme with scalar dissipation.
 * \note The schemes of the centered family are stateless types with a static "finalizeFlux" that adds the
 * dissipation, their constants are in FlowParams, which allows using them from the host and the device.
 */
template<size_t NDIM>
struct JSTFlux {
  static constexpr size_t nDim = NDIM;
  static constexpr FluxScheme kScheme = FluxScheme::JST;
  static constexpr size_t nVar = nDim+2;

  /*!
   * \brief Updates flux and Jacobians with JST dissipation.
   */
  template<class Real, class PrimVarType>
  SU2_HOST_DEVICE FORCEINLINE static void finalizeFlux(Vector<Real,nVar>& flux,
                                                       Matrix<Real,nVar,nVar>& jac_i,
                                                       Matrix<Real,nVar,nVar>& jac_j,
                                                       const bool implicit,
                                                       const FlowParams& p,
                                                       const Real& area,
                                                       const Real& projVel,
                                                       const PrimVarType& avgV,
                                                       const CPair<PrimVarType>& V,
                                                       const Vector<Real,nVar>& diffU,
                                                       const typename CLaneTraits<Real>::Int& iPoint,
                                                       const typename CLaneTraits<Real>::Int& jPoint,
                                                       const FlowView& view,
                                                       const Vector<Real,nDim>&) {

    Real lambda = abs(projVel) + avgV.speedSound()*area;
    lambda = correctedSpectralRadius(iPoint, jPoint, lambda, p.stretchParam, view);

    /*--- Compute dissipation coefficients. ---*/

    const auto ni = numNeighbor(view, iPoint);
    const auto nj = numNeighbor(view, jPoint);
    const Real sc2 = 3 * (ni+nj) / (ni*nj);
    const Real sc4 = 0.25*pow(sc2, 2);

    const auto si = gatherVariables(iPoint, view.sensor);
    const auto sj = gatherVariables(jPoint, view.sensor);
    const Real eps2 = p.kappa2 * 0.5*(si+sj) * sc2;
    const Real eps4 = fmax(0.0, p.kappa4-eps2) * sc4;

    /*--- Update flux and Jacobians with dissipation terms. ---*/

    const auto lapl_i = gatherVariables<nVar>(iPoint, view.undivLaplacian);
    const auto lapl_j = gatherVariables<nVar>(jPoint, view.undivLaplacian);

    for (size_t iVar = 0; iVar < nVar; ++iVar) {
      flux(iVar) += (eps2*diffU(iVar) - eps4*(lapl_i(iVar)-lapl_j(iVar))) * lambda;
    }

    if (implicit) {
      const Real dissip_i = p.fixFactor * (eps2 + eps4*(ni+1)) * lambda;
      const Real dissip_j = -p.fixFactor * (eps2 + eps4*(nj+1)) * lambda;
      scalarDissipationJacobian(V.i, p.gamma, dissip_i, jac_i);
      scalarDissipationJacobian(V.j, p.gamma, dissip_j, jac_j);
    }
  }
};

/*!
 * \brief JST scheme with matrix dissipation.
 */
template<size_t NDIM>
struct JSTmatFlux {
  static constexpr size_t nDim = NDIM;
  static constexpr FluxScheme kScheme = FluxScheme::JST_MAT;
  static constexpr size_t nVar = nDim+2;

  /*!
   * \brief Updates flux and Jacobians.
   */
  template<class Real, class PrimVarType>
  SU2_HOST_DEVICE FORCEINLINE static void finalizeFlux(Vector<Real,nVar>& flux,
                                                       Matrix<Real,nVar,nVar>& jac_i,
                                                       Matrix<Real,nVar,nVar>& jac_j,
                                                       const bool implicit,
                                                       const FlowParams& p,
                                                       const Real& area,
                                                       const Real& projVel,
                                                       const PrimVarType& avgV,
                                                       const CPair<PrimVarType>&,
                                                       const Vector<Real,nVar>& diffU,
                                                       const typename CLaneTraits<Real>::Int& iPoint,
                                                       const typename CLaneTraits<Real>::Int& jPoint,
                                                       const FlowView& view,
                                                       const Vector<Real,nDim>& unitNormal) {
    /*--- Compute scalar dissipation. ---*/

    const auto ni = numNeighbor(view, iPoint);
    const auto nj = numNeighbor(view, jPoint);
    const Real sc2 = 3 * (ni+nj) / (ni*nj);
    const Real sc4 = 0.25*pow(sc2, 2);

    const auto si = gatherVariables(iPoint, view.sensor);
    const auto sj = gatherVariables(jPoint, view.sensor);
    const Real eps2 = p.kappa2 * 0.5*(si+sj) * sc2;
    const Real eps4 = fmax(0.0, p.kappa4-eps2) * sc4;

    const auto lapl_i = gatherVariables<nVar>(iPoint, view.undivLaplacian);
    const auto lapl_j = gatherVariables<nVar>(jPoint, view.undivLaplacian);

    Vector<Real,nVar> scalarDissip;
    for (size_t iVar = 0; iVar < nVar; ++iVar) {
      scalarDissip(iVar) = eps2*diffU(iVar) - eps4*(lapl_i(iVar)-lapl_j(iVar));
    }

    Matrix<Real,nVar,nVar> scalarJac;
    if (implicit) {
      scalarJac = Real(0.0);
      Real factor = p.fixFactor * (eps2 + 0.5*eps4*(ni+nj+2));
      scalarDissipationJacobian(avgV, p.gamma, factor, scalarJac);
    }

    /*--- Compute matrix dissipation terms. ---*/

    const auto unitProjVel = dot(avgV.velocity(), unitNormal);

    auto pMat = pMatrix(p.gamma, avgV.density(), avgV.velocity(),
                        unitProjVel, avgV.speedSound(), unitNormal);

    auto pMatInv = pMatrixInv(p.gamma, avgV.density(), avgV.velocity(),
                              unitProjVel, avgV.speedSound(), unitNormal);

    /*--- Compute limited absolute eigenvalues (times area). ---*/

    Vector<Real,nVar> lambda;
    for (size_t iDim = 0; iDim < nDim; ++iDim) {
      lambda(iDim) = projVel;
    }
    lambda(nDim) = projVel + avgV.speedSound()*area;
    lambda(nDim+1) = projVel - avgV.speedSound()*area;

    const Real maxLambda = fmax(lambda(nDim), -lambda(nDim+1));

    for (size_t iVar = 0; iVar < nVar; ++iVar) {
      lambda(iVar) = fmax(abs(lambda(iVar)), p.entropyFix*maxLambda);
    }

    /*--- Update flux and Jacobians with scaled dissipation terms. ---*/

    for (size_t iVar = 0; iVar < nVar; ++iVar) {
      for (size_t jVar = 0; jVar < nVar; ++jVar) {
        /*--- Matrix scaling, P x |S * Lambda| x P^-1. ---*/

        Real scale = 0.0;
        for (size_t kVar = 0; kVar < nVar; ++kVar) {
          scale += pMat(iVar,kVar) * lambda(kVar) * pMatInv(kVar,jVar);
        }

        /*--- Update flux and Jacobians. ---*/

        flux(iVar) += scale * scalarDissip(jVar);

        if (implicit) {
          for (size_t kVar = 0; kVar < nVar; ++kVar) {
            jac_i(iVar,kVar) += scale * scalarJac(jVar,kVar);
            jac_j(iVar,kVar) -= scale * scalarJac(jVar,kVar);
          }
        }
      }
    }
  }
};

/*!
 * \brief JST scheme without 4th order dissipation.
 */
template<size_t NDIM>
struct JSTkeFlux {
  static constexpr size_t nDim = NDIM;
  static constexpr FluxScheme kScheme = FluxScheme::JST_KE;
  static constexpr size_t nVar = nDim+2;

  /*!
   * \brief Updates flux and Jacobians with 2nd order dissipation.
   */
  template<class Real, class PrimVarType>
  SU2_HOST_DEVICE FORCEINLINE static void finalizeFlux(Vector<Real,nVar>& flux,
                                                       Matrix<Real,nVar,nVar>& jac_i,
                                                       Matrix<Real,nVar,nVar>& jac_j,
                                                       const bool implicit,
                                                       const FlowParams& p,
                                                       const Real& area,
                                                       const Real& projVel,
                                                       const PrimVarType& avgV,
                                                       const CPair<PrimVarType>& V,
                                                       const Vector<Real,nVar>& diffU,
                                                       const typename CLaneTraits<Real>::Int& iPoint,
                                                       const typename CLaneTraits<Real>::Int& jPoint,
                                                       const FlowView& view,
                                                       const Vector<Real,nDim>&) {

    Real lambda = abs(projVel) + avgV.speedSound()*area;
    lambda = correctedSpectralRadius(iPoint, jPoint, lambda, p.stretchParam, view);

    /*--- Compute dissipation coefficient. ---*/

    const auto ni = numNeighbor(view, iPoint);
    const auto nj = numNeighbor(view, jPoint);
    const Real sc2 = 3 * (ni+nj) / (ni*nj);

    const auto si = gatherVariables(iPoint, view.sensor);
    const auto sj = gatherVariables(jPoint, view.sensor);
    const Real dissip = p.kappa2 * 0.5*(si+sj) * sc2 * lambda;

    /*--- Update flux and Jacobians with dissipation term. ---*/

    for (size_t iVar = 0; iVar < nVar; ++iVar) {
      flux(iVar) += dissip * diffU(iVar);
    }

    if (implicit) {
      scalarDissipationJacobian(V.i, p.gamma, p.fixFactor*dissip, jac_i);
      scalarDissipationJacobian(V.j, p.gamma, -p.fixFactor*dissip, jac_j);
    }
  }
};

/*!
 * \brief Lax-Friedrichs 1st order scheme.
 */
template<size_t NDIM>
struct LaxFlux {
  static constexpr size_t nDim = NDIM;
  static constexpr FluxScheme kScheme = FluxScheme::LAX;
  static constexpr size_t nVar = nDim+2;

  /*!
   * \brief Updates flux and Jacobians with 1st order scalar dissipation.
   */
  template<class Real, class PrimVarType>
  SU2_HOST_DEVICE FORCEINLINE static void finalizeFlux(Vector<Real,nVar>& flux,
                                                       Matrix<Real,nVar,nVar>& jac_i,
                                                       Matrix<Real,nVar,nVar>& jac_j,
                                                       const bool implicit,
                                                       const FlowParams& p,
                                                       const Real& area,
                                                       const Real& projVel,
                                                       const PrimVarType& avgV,
                                                       const CPair<PrimVarType>& V,
                                                       const Vector<Real,nVar>& diffU,
                                                       const typename CLaneTraits<Real>::Int& iPoint,
                                                       const typename CLaneTraits<Real>::Int& jPoint,
                                                       const FlowView& view,
                                                       const Vector<Real,nDim>&) {

    Real lambda = abs(projVel) + avgV.speedSound()*area;
    lambda = correctedSpectralRadius(iPoint, jPoint, lambda, p.stretchParam, view);

    /*--- Compute dissipation coefficient. ---*/

    const auto ni = numNeighbor(view, iPoint);
    const auto nj = numNeighbor(view, jPoint);
    const Real dissip = p.kappa0 * nDim * (ni+nj) / (ni*nj) * lambda;

    /*--- Update flux and Jacobians with dissipation term. ---*/

    for (size_t iVar = 0; iVar < nVar; ++iVar) {
      flux(iVar) += dissip * diffU(iVar);
    }

    if (implicit) {
      scalarDissipationJacobian(V.i, p.gamma, p.fixFactor*dissip, jac_i);
      scalarDissipationJacobian(V.j, p.gamma, -p.fixFactor*dissip, jac_j);
    }
  }
};

/*!
 * \brief Centered convective flux, Jacobians and viscous terms of one edge (SIMD pack or scalar).
 * \details This is what the ComputeFlux of the centered schemes does before updating the linear system, see
 * upwindEdgeFlux for the template parameters and arguments. The CPU numerics do not call this function but include
 * the same code, see centered_edge_flux.inc.
 * \tparam Scheme - A type like JSTFlux, which adds the dissipation to the flux.
 */
template<class Real, size_t nDim, class Scheme, class Terms, class Preacc>
SU2_HOST_DEVICE FORCEINLINE void centeredEdgeFlux(const typename CLaneTraits<Real>::Int& iEdge,
                                                  const FlowParams& p,
                                                  const bool implicit,
                                                  const FlowView& view,
                                                  Vector<Real,nDim+2>& flux_out,
                                                  Matrix<Real,nDim+2,nDim+2>& jac_i_out,
                                                  Matrix<Real,nDim+2,nDim+2>& jac_j_out) {
#include "centered_edge_flux.inc"
  flux_out = flux;
  if (implicit) {
    jac_i_out = jac_i;
    jac_j_out = jac_j;
  }
}

}  // namespace ef
