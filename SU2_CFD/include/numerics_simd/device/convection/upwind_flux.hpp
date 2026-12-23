/*!
 * \file upwind_flux.hpp
 * \brief Upwind convective schemes (compressible flow, ideal gas), the part that runs on host and device.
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
 * \brief Sign of a scalar (1 for x >= 0), the SIMD version is in vector_expressions.hpp.
 */
SU2_HOST_DEVICE FORCEINLINE passivedouble sign(passivedouble x) { return 1.0 - 2 * (x < 0); }

/*!
 * \brief Classical Roe scheme, completes the flux and Jacobians of an edge with the Roe dissipation.
 * \note The schemes of the upwind family are stateless types with a static "finalizeFlux", their constants
 * are in FlowParams, which allows using them in the same way from the host and the device.
 */
template<size_t NDIM>
struct RoeFlux {
  static constexpr size_t nDim = NDIM;
  static constexpr FluxScheme kScheme = FluxScheme::ROE;
  static constexpr size_t nVar = nDim+2;

  /*!
   * \brief Updates flux and Jacobians with standard Roe dissipation.
   */
  template<class Real, class PrimVarType, class ConsVarType>
  SU2_HOST_DEVICE FORCEINLINE static void finalizeFlux(Vector<Real,nVar>& flux,
                                                       Matrix<Real,nVar,nVar>& jac_i,
                                                       Matrix<Real,nVar,nVar>& jac_j,
                                                       const bool implicit,
                                                       const FlowParams& p,
                                                       const Real& area,
                                                       const Vector<Real,nDim>& unitNormal,
                                                       const Vector<Real,nDim>& normal,
                                                       const CPair<PrimVarType>& V,
                                                       const CPair<ConsVarType>& U,
                                                       const typename CLaneTraits<Real>::Int& iPoint,
                                                       const typename CLaneTraits<Real>::Int& jPoint,
                                                       const Real& nonPhysical,
                                                       const FlowView& view) {
    /*--- Roe averaged variables. ---*/

    auto roeAvg = roeAveragedVariables(p.gamma, V, unitNormal);

    /*--- Grid motion. ---*/

    Real projGridVel = 0.0, projVel = roeAvg.projVel;
    if (p.dynamicGrid) {
      const auto& gridVel = view.gridVel;
      projGridVel = 0.5*(dot(gatherVariables<nDim>(iPoint,gridVel), unitNormal)+
                         dot(gatherVariables<nDim>(jPoint,gridVel), unitNormal));
      projVel -= projGridVel;
    }

    /*--- Convective eigenvalues. ---*/

    Vector<Real,nVar> lambda;
    for (size_t iDim = 0; iDim < nDim; ++iDim) {
      lambda(iDim) = projVel;
    }
    lambda(nDim) = projVel + roeAvg.speedSound;
    lambda(nDim+1) = projVel - roeAvg.speedSound;

    /*--- Apply Mavriplis' entropy correction to eigenvalues. ---*/

    Real lambdaMin = fmax(p.entropyFix, nonPhysical) * (abs(projVel) + roeAvg.speedSound);
    for (size_t iVar = 0; iVar < nVar; ++iVar) {
      lambda(iVar) = fmax(abs(lambda(iVar)), lambdaMin);
    }

    /*--- Inviscid fluxes and Jacobians. ---*/

    auto flux_i = inviscidProjFlux(V.i, U.i, normal);
    auto flux_j = inviscidProjFlux(V.j, U.j, normal);

    for (size_t iVar = 0; iVar < nVar; ++iVar) {
      flux(iVar) = 0.5 * (flux_i(iVar) + flux_j(iVar));
    }
    if (implicit) {
      jac_i = inviscidProjJac(p.gamma, V.i.velocity(), U.i.energy(), normal, p.roeKappa);
      jac_j = inviscidProjJac(p.gamma, V.j.velocity(), U.j.energy(), normal, p.roeKappa);
    }

    /*--- Correct for grid motion. ---*/

    if (p.dynamicGrid) {
      for (size_t iVar = 0; iVar < nVar; ++iVar) {
        Real dFdU = projGridVel * area * 0.5;
        flux(iVar) -= dFdU * (U.i.all(iVar) + U.j.all(iVar));

        if (implicit) {
          jac_i(iVar,iVar) -= dFdU;
          jac_j(iVar,iVar) -= dFdU;
        }
      }
    }

    /*--- P tensor. ---*/

    auto pMat = pMatrix(p.gamma, roeAvg.density, roeAvg.velocity,
                        roeAvg.projVel, roeAvg.speedSound, unitNormal);

    /*--- Inverse P tensor. ---*/

    auto pMatInv = pMatrixInv(p.gamma, roeAvg.density, roeAvg.velocity,
                              roeAvg.projVel, roeAvg.speedSound, unitNormal);

    /*--- Diference between conservative variables at jPoint and iPoint. ---*/

    Vector<Real,nVar> deltaU;
    for (size_t iVar = 0; iVar < nVar; ++iVar) {
      deltaU(iVar) = U.j.all(iVar) - U.i.all(iVar);
    }

    /*--- Dissipation terms. ---*/

    Real dissipation = roeDissipation(iPoint, jPoint, p.roeLowDiss, view);

    for (size_t iVar = 0; iVar < nVar; ++iVar) {
      for (size_t jVar = 0; jVar < nVar; ++jVar) {
        /*--- Compute |projModJacTensor| = P x |Lambda| x P^-1. ---*/

        Real projModJacTensor = 0.0;
        for (size_t kVar = 0; kVar < nVar; ++kVar) {
          projModJacTensor += pMat(iVar,kVar) * lambda(kVar) * pMatInv(kVar,jVar);
        }

        Real dDdU = projModJacTensor * (1-p.roeKappa) * area * dissipation;

        /*--- Update flux and Jacobians. ---*/

        flux(iVar) -= dDdU * deltaU(jVar);

        if (implicit) {
          jac_i(iVar,jVar) += dDdU;
          jac_j(iVar,jVar) -= dDdU;
        }
      }
    }
  }
};

/*!
 * \brief MSW scheme with switch to SW based on a pressure sensor.
 */
template<size_t NDIM>
struct MSWFlux {
  static constexpr size_t nDim = NDIM;
  static constexpr FluxScheme kScheme = FluxScheme::MSW;
  static constexpr size_t nVar = nDim+2;
  static constexpr size_t nPrimVarGrad = nDim+4;

  /*!
   * \brief Implementation of the flux.
   */
  template<class Real, class PrimVarType, class ConsVarType>
  SU2_HOST_DEVICE FORCEINLINE static void finalizeFlux(Vector<Real,nVar>& flux,
                                                       Matrix<Real,nVar,nVar>& jac_i,
                                                       Matrix<Real,nVar,nVar>& jac_j,
                                                       const bool implicit,
                                                       const FlowParams& p,
                                                       const Real& area,
                                                       const Vector<Real,nDim>& unitNormal,
                                                       const Vector<Real,nDim>& normal,
                                                       const CPair<PrimVarType>& V,
                                                       const CPair<ConsVarType>& U,
                                                       const typename CLaneTraits<Real>::Int& iPoint,
                                                       const typename CLaneTraits<Real>::Int& jPoint,
                                                       const Real& nonPhysical,
                                                       const FlowView& view) {

    /*--- Weighted states for flux-vector spliting (see the non-SIMD version in fvs.cpp for notes). ---*/

    const auto si = gatherVariables(iPoint, view.sensor);
    const auto sj = gatherVariables(jPoint, view.sensor);

    const Real dp = fmax(si, sj) - p.mswAlpha * 0.06;
    const Real w = 0.25 * (1 - sign(dp) * (1 - exp(-100 * abs(dp)))) * (1 - nonPhysical);
    const Real onemw = 1 - w;

    CPair<CCompressiblePrimitives<nDim, nPrimVarGrad, Real>> Vweighted;
    for (size_t iVar = 0; iVar < nPrimVarGrad; ++iVar) {
      Vweighted.i.all(iVar) = onemw * V.i.all(iVar) + w * V.j.all(iVar);
      Vweighted.j.all(iVar) = onemw * V.j.all(iVar) + w * V.i.all(iVar);
    }
    const Real soundSpeed_i = sqrt(p.gamma * p.gasConst * Vweighted.i.temperature());
    const Real soundSpeed_j = sqrt(p.gamma * p.gasConst * Vweighted.j.temperature());

    Real projGridVel_i = 0.0, projGridVel_j = 0.0;
    if (p.dynamicGrid) {
      const auto& gridVel = view.gridVel;
      const Real vn_i = dot(gatherVariables<nDim>(iPoint, gridVel), unitNormal);
      const Real vn_j = dot(gatherVariables<nDim>(jPoint, gridVel), unitNormal);
      projGridVel_i = onemw * vn_i + w * vn_j;
      projGridVel_j = onemw * vn_j + w * vn_i;
    }
    Real projVel_i = dot(Vweighted.i.velocity(), unitNormal) - projGridVel_i;
    Real projVel_j = dot(Vweighted.j.velocity(), unitNormal) - projGridVel_j;

    /*--- Lambda+ ---*/

    Vector<Real,nVar> lambda;
    for (size_t iDim = 0; iDim < nDim; ++iDim) {
      lambda(iDim) = fmax(projVel_i, 0.0);
    }
    lambda(nDim) = fmax(projVel_i + soundSpeed_i, 0.0);
    lambda(nDim+1) = fmax(projVel_i - soundSpeed_i, 0.0);

    auto pMat = pMatrix(p.gamma, Vweighted.i.density(), Vweighted.i.velocity(),
                        projVel_i, soundSpeed_i, unitNormal);
    auto pMatInv = pMatrixInv(p.gamma, Vweighted.i.density(), Vweighted.i.velocity(),
                              projVel_i, soundSpeed_i, unitNormal);

    auto updateFlux = [&](const auto& u, auto& jac) {
      for (size_t iVar = 0; iVar < nVar; ++iVar) {
        for (size_t jVar = 0; jVar < nVar; ++jVar) {
          /*--- Compute |projModJacTensor| = P x |Lambda| x P^-1. ---*/

          Real projModJacTensor = 0.0;
          for (size_t kVar = 0; kVar < nVar; ++kVar) {
            projModJacTensor += pMat(iVar,kVar) * lambda(kVar) * pMatInv(kVar,jVar);
          }
          Real dFdU = projModJacTensor * area;

          flux(iVar) += dFdU * u(jVar);
          jac(iVar, jVar) = dFdU;
        }
      }
    };
    updateFlux(U.i.all, jac_i);

    /*--- Lambda- ---*/

    for (size_t iDim = 0; iDim < nDim; ++iDim) {
      lambda(iDim) = fmin(projVel_j, 0.0);
    }
    lambda(nDim) = fmin(projVel_j + soundSpeed_j, 0.0);
    lambda(nDim+1) = fmin(projVel_j - soundSpeed_j, 0.0);

    pMat = pMatrix(p.gamma, Vweighted.j.density(), Vweighted.j.velocity(),
                   projVel_j, soundSpeed_j, unitNormal);
    pMatInv = pMatrixInv(p.gamma, Vweighted.j.density(), Vweighted.j.velocity(),
                         projVel_j, soundSpeed_j, unitNormal);
    updateFlux(U.j.all, jac_j);
  }
};

/*!
 * \brief Convective flux, Jacobians and viscous terms of one edge (SIMD pack or scalar) of an upwind scheme.
 * \details This is what the ComputeFlux of the upwind schemes does before updating the linear system. It
 * reconstructs the primitives (U-MUSCL), computes the conservatives and calls the scheme to complete the flux
 * and Jacobians, which then receive the viscous terms. The CPU numerics do not call this function but include
 * the same code, see upwind_edge_flux.inc for the reason.
 * \tparam Real - Value type, a SIMD array (the edges of a pack) or a scalar (a single edge).
 * \tparam nDim - Number of dimensions.
 * \tparam Scheme - A type like RoeFlux, which completes the flux.
 * \tparam Terms - A type with the viscous terms (see NoViscousTerms and CompressibleViscousTerms).
 * \tparam Preacc - Preaccumulation policy (see gg::NoPreacc and detail::AdPreacc). The registration of the inputs
 *         is done by gatherVariables, in AD builds only.
 * \param[in] iEdge - The edge(s).
 * \param[in] p - Constants (see FlowParams).
 * \param[in] implicit - Whether to compute the Jacobians.
 * \param[in] umusclRamp - MUSCL ramp times Newton-Krylov relaxation, scales the U-MUSCL reconstruction.
 * \param[in] view - Data of the mesh and solution.
 * \param[out] flux_out - The flux of the edge, from i to j.
 * \param[out] jac_i_out, jac_j_out - Jacobians of the flux, only set if implicit.
 */
template<class Real, size_t nDim, class Scheme, class Terms, class Preacc>
SU2_HOST_DEVICE FORCEINLINE void upwindEdgeFlux(const typename CLaneTraits<Real>::Int& iEdge,
                                                const FlowParams& p,
                                                const bool implicit,
                                                const su2double& umusclRamp,
                                                const FlowView& view,
                                                Vector<Real,nDim+2>& flux_out,
                                                Matrix<Real,nDim+2,nDim+2>& jac_i_out,
                                                Matrix<Real,nDim+2,nDim+2>& jac_j_out) {
#include "upwind_edge_flux.inc"
  flux_out = flux;
  if (implicit) {
    jac_i_out = jac_i;
    jac_j_out = jac_j;
  }
}

}  // namespace ef
