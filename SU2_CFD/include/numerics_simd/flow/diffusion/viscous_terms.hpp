/*!
 * \file viscous_terms.hpp
 * \brief Viscous terms of the compressible flow edge fluxes, the part that runs on host and device.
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
 * \brief Do-nothing viscous terms, for the schemes that are not decorated with the viscous fluxes.
 * \note The viscous terms are added to the flux and Jacobians of an edge just before they are written
 * to the linear system. The edge kernels (upwindEdgeFlux, centeredEdgeFlux) take them as a template
 * parameter, "upwind" and "centered" are the entry points for each family of schemes, which differ in what
 * they have computed already (the average of the primitives or the i-j vector), therefore each is a method
 * to avoid computing what the viscous terms do not need.
 */
template<size_t NDIM>
struct NoViscousTerms {
  static constexpr size_t nDim = NDIM;
  static constexpr size_t nPrimVar = 0;

  template<class... Ts>
  SU2_HOST_DEVICE FORCEINLINE static void upwind(Ts&&...) {}

  template<class... Ts>
  SU2_HOST_DEVICE FORCEINLINE static void centered(Ts&&...) {}
};

/*!
 * \brief Ideal gas thermal conductivity and energy flux Jacobian.
 */
template<size_t nDim>
struct IdealGasThermo {
  /*!
   * \brief Compute the thermal conductivity.
   */
  template<class PrimitiveType>
  SU2_HOST_DEVICE FORCEINLINE static typename PrimitiveType::Real thermalConductivity(const FlowParams& p,
                                                                                      const PrimitiveType& V) {
    return V.thermalCond() + V.cp() * V.eddyVisc() / p.prandtlTurb;
  }

  /*!
   * \brief Compute Jacobian of the energy flux, except the part due to the work of viscous forces.
   */
  template<size_t nVar, class Real, class PrimitiveType, class Int>
  SU2_HOST_DEVICE FORCEINLINE static Vector<Real,nVar> energyJacobian(const FlowParams& p,
                                                                      const PrimitiveType& V,
                                                                      const Matrix<Real,nDim,nVar>& dtau,
                                                                      const Real& thermalCond,
                                                                      const Real& area,
                                                                      const Real& dist_ij,
                                                                      const Int&, const Int&,
                                                                      const FlowView&) {
    Real vel2 = 0.5 * squaredNorm<nDim>(V.velocity());
    Real phi = (p.gamma-1) / V.density();
    Real RdTdrho = phi*vel2 - V.pressure() / pow(V.density(),2);
    Real condOnRd = thermalCond / (p.gasConst * dist_ij);
    Real contraction = 0.0;
    for (size_t iDim = 0; iDim < nDim; ++iDim) {
      contraction += dtau(iDim,0) * V.velocity(iDim);
    }
    Vector<Real,nVar> dEdU;
    dEdU(0) = area * (condOnRd * RdTdrho - contraction);
    for (size_t iDim = 0; iDim < nDim; ++iDim) {
      dEdU(iDim+1) = area * (dtau(iDim,0) - condOnRd*phi*V.velocity(iDim));
    }
    dEdU(nDim+1) = area * condOnRd * phi;

    return dEdU;
  }
};

/*!
 * \brief General fluid model thermal conductivity and energy flux Jacobian.
 */
template<size_t nDim>
struct GeneralGasThermo {
  static constexpr size_t nSecVar = 4;

  /*!
   * \brief Compute the thermal conductivity.
   */
  template<class PrimitiveType>
  SU2_HOST_DEVICE FORCEINLINE static typename PrimitiveType::Real thermalConductivity(const FlowParams& p,
                                                                                      const PrimitiveType& V) {
    return V.thermalCond() + V.cp()*V.eddyVisc()/p.prandtlTurb;
  }

  /*!
   * \brief Compute Jacobian of the energy flux, except the part due to the work of viscous forces.
   */
  template<size_t nVar, class Real, class PrimitiveType, class Int>
  SU2_HOST_DEVICE FORCEINLINE static Vector<Real,nVar> energyJacobian(const FlowParams&,
                                                                      const PrimitiveType& V,
                                                                      const Matrix<Real,nDim,nVar>& dtau,
                                                                      const Real& thermalCond,
                                                                      const Real& area,
                                                                      const Real& dist_ij,
                                                                      const Int& iPoint,
                                                                      const Int& jPoint,
                                                                      const FlowView& view) {
    Real vel2 = squaredNorm<nDim>(V.velocity());
    Real contraction = 0.0;
    for (size_t iDim = 0; iDim < nDim; ++iDim) {
      contraction += dtau(iDim,0) * V.velocity(iDim);
    }

    auto secVar_i = gatherVariables<nSecVar>(iPoint, view.secondary);
    auto secVar_j = gatherVariables<nSecVar>(jPoint, view.secondary);

    Real dTdrho_e = 0.5 * (secVar_i(2) + secVar_j(2));
    Real dTde_rho = 0.5 * (secVar_i(3) + secVar_j(3)) / V.density();

    Real condOnDist = thermalCond / dist_ij;
    Real dTdrho = dTdrho_e + dTde_rho*(vel2-V.enthalpy()+V.pressure()/V.density());

    Vector<Real,nVar> dEdU;
    dEdU(0) = area * (condOnDist * dTdrho - contraction);
    for (size_t iDim = 0; iDim < nDim; ++iDim) {
      dEdU(iDim+1) = area * (dtau(iDim,0) - condOnDist*dTde_rho*V.velocity(iDim));
    }
    dEdU(nDim+1) = area * condOnDist * dTde_rho;

    return dEdU;
  }
};

/*!
 * \brief Viscous terms (compressible flow), added to the flux and Jacobians of an edge.
 * \tparam NDIM - Number of dimensions.
 * \tparam Thermo - Thermal conductivity and energy Jacobian of the fluid model (see IdealGasThermo).
 * \tparam SupportUQ - If false the eigenvalue perturbation (UQ), which is host only, is not compiled and
 *         FlowParams::uq is ignored. This is the version for the device.
 */
template<size_t NDIM, template <size_t> class Thermo, bool SupportUQ = true>
struct CompressibleViscousTerms {
  static constexpr size_t nDim = NDIM;
  static constexpr size_t nPrimVarGrad = nDim+1;
  static constexpr size_t nPrimVar = NDIM+9;

  /*!
   * \brief Add viscous contributions to flux and jacobians.
   */
  template<class PrimVarType, class Real, size_t nVar>
  SU2_HOST_DEVICE FORCEINLINE static void apply(const typename CLaneTraits<Real>::Int& iPoint,
                                                const typename CLaneTraits<Real>::Int& jPoint,
                                                const PrimVarType& avgV,
                                                const CPair<PrimVarType>& V,
                                                const Vector<Real,nDim>& vector_ij,
                                                const FlowParams& p,
                                                const bool implicit,
                                                const FlowView& view,
                                                const Real& area,
                                                const Vector<Real,nDim>& unitNormal,
                                                Vector<Real,nVar>& flux,
                                                Matrix<Real,nVar,nVar>& jac_i,
                                                Matrix<Real,nVar,nVar>& jac_j) {

    static_assert(PrimVarType::nVar <= nPrimVar);

    const auto& gradient = view.gradPrim;

    /*--- Compute distance and handle zero without "ifs" by making it large. ---*/

    auto dist2_ij = squaredNorm(vector_ij);
    Real mask = dist2_ij < EPS*EPS;
    dist2_ij += mask / (EPS*EPS);

    /*--- Compute the corrected mean gradient. ---*/

    auto avgGrad = averageGradient<nPrimVarGrad,nDim>(iPoint, jPoint, gradient);
    if(p.correct) correctGradient(V, vector_ij, dist2_ij, avgGrad);

    /*--- Stress and heat flux tensors. ---*/

    const Real eddyVisc = p.uq? Real(0.0) : avgV.eddyVisc();
    auto tau = stressTensor(avgV.laminarVisc() + eddyVisc, avgGrad);
    if(p.useSA_QCR) addQCR(avgGrad, tau, eddyVisc / (avgV.laminarVisc() + eddyVisc));
    if constexpr (SupportUQ) {
      if(p.uq) {
        Real turb_ke = 0.5*(gatherVariables(iPoint, view.turbSolution) +
                            gatherVariables(jPoint, view.turbSolution));
        addPerturbedRSM(avgV, avgGrad, turb_ke, tau,
                        p.uq_eigval_comp, p.uq_permute, p.uq_delta_b, p.uq_urlx);
      }
    }

    if(p.wallFun) addTauWall(iPoint, jPoint, view.tauWall, unitNormal, tau);

    Real cond = Thermo<nDim>::thermalConductivity(p, avgV);
    Vector<Real,nDim> heatFlux;
    for (size_t iDim = 0; iDim < nDim; ++iDim) {
      heatFlux(iDim) = cond * avgGrad(0,iDim);
    }

    /*--- Projected flux. ---*/

    auto viscFlux = viscousFlux<nVar>(avgV, tau, heatFlux, unitNormal);
    for (size_t iVar = 0; iVar < nVar; ++iVar) {
      viscFlux(iVar) *= area;
      flux(iVar) -= viscFlux(iVar);
    }

    if (!implicit) return;

    /*--- Flux Jacobians. ---*/

    Real dist_ij = sqrt(dist2_ij);
    auto dtau = stressTensorJacobian<nVar>(avgV, unitNormal, dist_ij);

    /*--- Energy flux Jacobian. ---*/
    auto dEdU = Thermo<nDim>::template energyJacobian<nVar>(p, avgV, dtau, cond, area, dist_ij, iPoint, jPoint, view);

    /*--- Update momentum and energy terms ("symmetric" part). ---*/
    for (size_t iDim = 0; iDim < nDim; ++iDim) {
      for (size_t iVar = 0; iVar < nVar; ++iVar) {
        jac_i(iDim+1,iVar) -= area * dtau(iDim,iVar);
        jac_j(iDim+1,iVar) += area * dtau(iDim,iVar);
      }
    }
    for (size_t iVar = 0; iVar < nVar; ++iVar) {
      jac_i(nDim+1,iVar) += dEdU(iVar);
      jac_j(nDim+1,iVar) -= dEdU(iVar);
    }
    /*--- "Non-symmetric" energy terms. ---*/
    Real proj = dot<nDim>(&viscFlux(1), avgV.velocity());
    Real halfOnRho = 0.5/avgV.density();
    jac_i(nDim+1,0) += halfOnRho * proj;
    jac_j(nDim+1,0) += halfOnRho * proj;
    for (size_t iDim = 0; iDim < nDim; ++iDim) {
      jac_i(nDim+1,iDim+1) -= halfOnRho * viscFlux(iDim+1);
      jac_j(nDim+1,iDim+1) -= halfOnRho * viscFlux(iDim+1);
    }
  }

  /*!
   * \brief Entry point for the upwind schemes, which have the primitives of i,j and the i-j vector, but
   *        not the average of the primitives.
   */
  template<class PrimVarType, class Real, size_t nVar>
  SU2_HOST_DEVICE FORCEINLINE static void upwind(const typename CLaneTraits<Real>::Int& iPoint,
                                                 const typename CLaneTraits<Real>::Int& jPoint,
                                                 const CPair<PrimVarType>& V,
                                                 const Vector<Real,nDim>& vector_ij,
                                                 const FlowParams& p,
                                                 const bool implicit,
                                                 const FlowView& view,
                                                 const Real& area,
                                                 const Vector<Real,nDim>& unitNormal,
                                                 Vector<Real,nVar>& flux,
                                                 Matrix<Real,nVar,nVar>& jac_i,
                                                 Matrix<Real,nVar,nVar>& jac_j) {
    PrimVarType avgV;
    for (size_t iVar = 0; iVar < PrimVarType::nVar; ++iVar) {
      avgV.all(iVar) = 0.5 * (V.i.all(iVar) + V.j.all(iVar));
    }

    /*--- Continue calculation. ---*/
    apply(iPoint, jPoint, avgV, V, vector_ij, p, implicit, view, area, unitNormal, flux, jac_i, jac_j);
  }

  /*!
   * \brief Entry point for the centered schemes, which have the primitives of i,j and their average,
   *        but not the i-j vector.
   */
  template<class PrimVarType, class Real, size_t nVar>
  SU2_HOST_DEVICE FORCEINLINE static void centered(const typename CLaneTraits<Real>::Int& iPoint,
                                                   const typename CLaneTraits<Real>::Int& jPoint,
                                                   const PrimVarType& avgV,
                                                   const CPair<PrimVarType>& V,
                                                   const FlowParams& p,
                                                   const bool implicit,
                                                   const FlowView& view,
                                                   const Real& area,
                                                   const Vector<Real,nDim>& unitNormal,
                                                   Vector<Real,nVar>& flux,
                                                   Matrix<Real,nVar,nVar>& jac_i,
                                                   Matrix<Real,nVar,nVar>& jac_j) {

    const auto vector_ij = distanceVector<nDim>(iPoint, jPoint, view.coord);

    /*--- Continue calculation. ---*/
    apply(iPoint, jPoint, avgV, V, vector_ij, p, implicit, view, area, unitNormal, flux, jac_i, jac_j);
  }
};

}  // namespace ef
