/*!
 * \file common.hpp
 * \brief Common convection-related methods.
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

/*!
 * \note The functions of this file are templates on the type of the values, "Real", which is either a SIMD array
 * (the CPU path, a pack of edges, the aliases Double and Int) or a scalar (one edge, e.g. a thread of a kernel),
 * and are callable from the host and the device. The index type that goes with Real is CLaneTraits<Real>::Int.
 * They read the mesh and solution from a FlowView (see edge_data.hpp).
 */

namespace ef {

/*!
 * \brief Maximum value of the outlier mitigation of a point (see CEulerVariable::MAX_OUTLIER_MITIGATION).
 */
constexpr passivedouble MAX_OUTLIER_MITIGATION = 255;

/*!
 * \brief Updates the non-physical counter of an edge.
 * \param[in] view - View with the counter of every edge.
 * \param[in] iEdge - Edge index.
 * \param[in] isNonPhys - Should be 1 (true) if a non-physical reconstruction was occurred.
 * \return Whether the reconstruction should be limited to first order, based on the counter.
 * \note Same as CFlowVariable::UpdateNonPhysicalEdgeCounter. The counter is reached through the view in
 * every access, like the original did through the container, because the compiler treats the stores to the
 * counter (bytes) as possible modifications of the view, which affects the code that is generated.
 */
template <class T>
SU2_HOST_DEVICE inline T updateNonPhysicalEdgeCounter(const FlowView& view, unsigned long iEdge, const T& isNonPhys) {
  if (isNonPhys != 0) {
    /*--- Force 1st order for this edge for at least 20 iterations. ---*/
    view.nonPhysCounter[iEdge] = 21;
  }
#ifdef __CUDA_ARCH__
  /*--- Same as max(0, counter-1), std::max is not available to the device. ---*/
  const int8_t decremented = view.nonPhysCounter[iEdge] - 1;
  view.nonPhysCounter[iEdge] = (int8_t(0) < decremented) ? decremented : int8_t(0);
#else
  view.nonPhysCounter[iEdge] = std::max<int8_t>(0, view.nonPhysCounter[iEdge] - 1);
#endif
  return static_cast<T>(view.nonPhysCounter[iEdge] > 0);
}

/*!
 * \brief Applies the memory of non-physical reconstructions of an edge and the mitigation of the
 *        outliers at its points to the non-physical flag of the edge.
 */
SU2_HOST_DEVICE FORCEINLINE void edgeNonPhysical(const FlowView& view, unsigned long iEdge, unsigned long iPoint,
                                                 unsigned long jPoint, su2double& nonPhysical) {
  nonPhysical = updateNonPhysicalEdgeCounter(view, iEdge, nonPhysical);
  nonPhysical = fmax(nonPhysical, fmax(static_cast<passivedouble>(view.outlier[iPoint]),
                                       static_cast<passivedouble>(view.outlier[jPoint])) /
                                      MAX_OUTLIER_MITIGATION);
}

/*!
 * \brief SIMD version, handles the dimensions of the packs 1 by 1.
 */
template <class T, size_t N>
FORCEINLINE void edgeNonPhysical(const FlowView& view, const simd::Array<T, N>& iEdge,
                                 const simd::Array<T, N>& iPoint, const simd::Array<T, N>& jPoint,
                                 simd::Array<su2double, N>& nonPhysical) {
  for (size_t k = 0; k < N; ++k) {
    edgeNonPhysical(view, iEdge[k], iPoint[k], jPoint[k], nonPhysical[k]);
  }
}

/*!
 * \brief Retrieve primitive variables for points i/j, reconstructing them if needed.
 * \note Density and enthalpy are recomputed from ideal gas EOS.
 * \param[in] iEdge, iPoint, jPoint - Edge and its nodes.
 * \param[in] gamma - Heat capacity ratio.
 * \param[in] gasConst - Specific gas constant.
 * \param[in] muscl - If true, reconstruct, else simply fetch.
 * \param[in] kappa - Blending coefficient for MUSCL reconstruction.
 * \param[in] umusclRamp - MUSCL 1st-2nd order ramp times Newton-Krylov relaxation.
 * \param[in] limiterType - Type of flux limiter.
 * \param[in] V1st - Pair of compressible flow primitives for nodes i,j.
 * \param[in] vector_ij - Distance vector from i to j.
 * \param[in] view - Gradients, limiters, non-physical counters and outlier mitigation.
 * \param[out] nonPhysical - Signals that the edge is treated as non-physical.
 * \return Pair of primitive variables.
 */
template<class ReconVarType, class PrimVarType, size_t nDim, class Real>
SU2_HOST_DEVICE FORCEINLINE CPair<ReconVarType> reconstructPrimitives(const typename CLaneTraits<Real>::Int& iEdge,
                                                                      const typename CLaneTraits<Real>::Int& iPoint,
                                                                      const typename CLaneTraits<Real>::Int& jPoint,
                                                                      const su2double& gamma,
                                                                      const su2double& gasConst,
                                                                      const bool muscl,
                                                                      const su2double& kappa,
                                                                      const su2double& umusclRamp,
                                                                      const LIMITER limiterType,
                                                                      const CPair<PrimVarType>& V1st,
                                                                      const Vector<Real,nDim>& vector_ij,
                                                                      const FlowView& view,
                                                                      Real& nonPhysical) {
  static_assert(ReconVarType::nVar <= PrimVarType::nVar);

  const auto& gradients = view.gradRecon;
  const auto& limiters = view.limiter;

  CPair<ReconVarType> V;

  for (size_t iVar = 0; iVar < ReconVarType::nVar; ++iVar) {
    V.i.all(iVar) = V1st.i.all(iVar);
    V.j.all(iVar) = V1st.j.all(iVar);
  }

  if (muscl) {
    /*--- Reconstruct density and enthalpy without using their gradients. ---*/
    constexpr auto nVarGrad = ReconVarType::nVar - 2;
    reconstruct<nVarGrad>(iPoint, jPoint, vector_ij, gradients, limiters, limiterType, 0, V, kappa, umusclRamp);
    /*--- Recompute density using the reconstructed pressure and temperature. ---*/
    V.i.density() = V.i.pressure() / (gasConst * V.i.temperature());
    V.j.density() = V.j.pressure() / (gasConst * V.j.temperature());

    /*--- Reconstruct enthalpy using dH/dT = Cp and dH/dv = v. Recomputing enthalpy would cause
     * stability issues because we use rho E = rho H - P, which loses its relation to temperature
     * if both rho and H are recomputed. This only seems to be an issue for wall-function meshes.
     * NOTE: This "one-sided" reconstruction does not lose much of the U-MUSCL benefit, because
     * the static enthalpy is linear, and for the KE term we do the equivalent of using the
     * average dH/dv, which is exact for quadratic functions. ---*/
    const su2double cp = gasConst * gamma / (gamma - 1);
    V.i.enthalpy() += cp * (V.i.temperature() - V1st.i.temperature());
    V.j.enthalpy() += cp * (V.j.temperature() - V1st.j.temperature());
    for (size_t iDim = 0; iDim < nDim; ++iDim) {
      V.i.enthalpy() += 0.5 * (pow(V.i.velocity(iDim), 2) - pow(V1st.i.velocity(iDim), 2));
      V.j.enthalpy() += 0.5 * (pow(V.j.velocity(iDim), 2) - pow(V1st.j.velocity(iDim), 2));
    }

    /*--- Detect a non-physical reconstruction based on negative pressure or density. ---*/
    const Real neg_p_or_rho = fmax(Real(fmin(V.i.pressure(), V.j.pressure()) < 0.0),
                                   Real(fmin(V.i.density(), V.j.density()) < 0.0));
    /*--- Test the sign of the Roe-averaged speed of sound. ---*/
    const Real R = sqrt(abs(V.j.density() / V.i.density()));
    /*--- Delay dividing by R+1 until comparing enthalpy and velocity magnitude. ---*/
    const Real enthalpy = R*V.j.enthalpy() + V.i.enthalpy();
    Real v_squared = 0.0;
    for (size_t iDim = 0; iDim < nDim; ++iDim) {
      v_squared += pow(R*V.j.velocity(iDim) + V.i.velocity(iDim), 2);
    }
    /*--- Multiply enthalpy by R+1 since v^2 was not divided by (R+1)^2.
     * Note: a = sqrt((gamma-1) * (H - 0.5 * v^2)) ---*/
    const Real neg_sound_speed = Real(enthalpy * (R+1) < 0.5 * v_squared);

    /*--- Revert to first order if the state is non-physical. ---*/
    nonPhysical = fmax(neg_p_or_rho, neg_sound_speed);
    /*--- Handle SIMD dimensions 1 by 1. ---*/
    edgeNonPhysical(view, iEdge, iPoint, jPoint, nonPhysical);
    for (size_t iVar = 0; iVar < ReconVarType::nVar; ++iVar) {
      V.i.all(iVar) = nonPhysical * V1st.i.all(iVar) + (1-nonPhysical) * V.i.all(iVar);
      V.j.all(iVar) = nonPhysical * V1st.j.all(iVar) + (1-nonPhysical) * V.j.all(iVar);
    }
  } else {
    nonPhysical = 0;
  }
  return V;
}

/*!
 * \brief Compute and return the P tensor (compressible flow, ideal gas).
 */
template<size_t nDim, class Real, class RandomAccessIterator>
SU2_HOST_DEVICE FORCEINLINE Matrix<Real,nDim+2,nDim+2> pMatrix(const CNonDeduced<Real>& gamma,
                                                               const CNonDeduced<Real>& density,
                                                               const RandomAccessIterator& velocity,
                                                               const CNonDeduced<Real>& projVel,
                                                               const CNonDeduced<Real>& speedSound,
                                                               const Vector<Real,nDim>& normal) {
  Matrix<Real,nDim+2,nDim+2> pMat;
  const Real vel2 = 0.5*squaredNorm<nDim>(velocity);

  if (nDim == 2) {
    pMat(0,0) = 1.0;
    pMat(0,1) = 0.0;

    pMat(1,0) = velocity[0];
    pMat(1,1) = density*normal(1);

    pMat(2,0) = velocity[1];
    pMat(2,1) = -density*normal(0);

    pMat(3,0) = vel2;
    pMat(3,1) = density*(velocity[0]*normal(1) - velocity[1]*normal(0));
  }
  else {
    pMat(0,0) = normal(0);
    pMat(0,1) = normal(1);
    pMat(0,2) = normal(2);

    pMat(1,0) = velocity[0]*normal(0);
    pMat(1,1) = velocity[0]*normal(1) - density*normal(2);
    pMat(1,2) = velocity[0]*normal(2) + density*normal(1);

    pMat(2,0) = velocity[1]*normal(0) + density*normal(2);
    pMat(2,1) = velocity[1]*normal(1);
    pMat(2,2) = velocity[1]*normal(2) - density*normal(0);

    pMat(3,0) = velocity[2]*normal(0) - density*normal(1);
    pMat(3,1) = velocity[2]*normal(1) + density*normal(0);
    pMat(3,2) = velocity[2]*normal(2);

    pMat(4,0) = vel2*normal(0) + density*(velocity[1]*normal(2) - velocity[2]*normal(1));
    pMat(4,1) = vel2*normal(1) - density*(velocity[0]*normal(2) - velocity[2]*normal(0));
    pMat(4,2) = vel2*normal(2) + density*(velocity[0]*normal(1) - velocity[1]*normal(0));
  }

  /*--- Last two columns. ---*/

  const Real rhoOn2 = 0.5*density;
  const Real rhoOnTwoC = rhoOn2 / speedSound;
  pMat(0,nDim) = rhoOnTwoC;
  pMat(0,nDim+1) = rhoOnTwoC;

  for (size_t iDim = 0; iDim < nDim; ++iDim) {
    pMat(iDim+1,nDim) = rhoOnTwoC * velocity[iDim] + rhoOn2 * normal(iDim);
    pMat(iDim+1,nDim+1) = rhoOnTwoC * velocity[iDim] - rhoOn2 * normal(iDim);
  }

  pMat(nDim+1,nDim) = rhoOnTwoC * vel2 + rhoOn2 * (projVel + speedSound/(gamma-1));
  pMat(nDim+1,nDim+1) = rhoOnTwoC * vel2 - rhoOn2 * (projVel - speedSound/(gamma-1));

  return pMat;
}

/*!
 * \brief Compute and return the inverse P tensor (compressible flow, ideal gas).
 */
template<size_t nDim, class Real, class RandomAccessIterator>
SU2_HOST_DEVICE FORCEINLINE Matrix<Real,nDim+2,nDim+2> pMatrixInv(const CNonDeduced<Real>& gamma,
                                                                  const CNonDeduced<Real>& density,
                                                                  const RandomAccessIterator& velocity,
                                                                  const CNonDeduced<Real>& projVel,
                                                                  const CNonDeduced<Real>& speedSound,
                                                                  const Vector<Real,nDim>& normal) {
  Matrix<Real,nDim+2,nDim+2> pMatInv;

  const Real c2 = pow(speedSound,2);
  const Real vel2 = 0.5*squaredNorm<nDim>(velocity);
  const Real oneOnRho = 1 / density;

  if (nDim == 2) {
    Real tmp = (gamma-1)/c2;
    pMatInv(0,0) = 1.0 - tmp*vel2;
    pMatInv(0,1) = tmp*velocity[0];
    pMatInv(0,2) = tmp*velocity[1];
    pMatInv(0,3) = -tmp;

    pMatInv(1,0) = (normal(0)*velocity[1]-normal(1)*velocity[0])*oneOnRho;
    pMatInv(1,1) = normal(1)*oneOnRho;
    pMatInv(1,2) = -normal(0)*oneOnRho;
    pMatInv(1,3) = 0.0;
  }
  else {
    Real tmp = (gamma-1)/c2 * normal(0);
    pMatInv(0,0) = normal(0) - tmp*vel2 - (normal(2)*velocity[1]-normal(1)*velocity[2])*oneOnRho;
    pMatInv(0,1) = tmp*velocity[0];
    pMatInv(0,2) = tmp*velocity[1] + normal(2)*oneOnRho;
    pMatInv(0,3) = tmp*velocity[2] - normal(1)*oneOnRho;
    pMatInv(0,4) = -tmp;

    tmp = (gamma-1)/c2 * normal(1);
    pMatInv(1,0) = normal(1) - tmp*vel2 + (normal(2)*velocity[0]-normal(0)*velocity[2])*oneOnRho;
    pMatInv(1,1) = tmp*velocity[0] - normal(2)*oneOnRho;
    pMatInv(1,2) = tmp*velocity[1];
    pMatInv(1,3) = tmp*velocity[2] + normal(0)*oneOnRho;
    pMatInv(1,4) = -tmp;

    tmp = (gamma-1)/c2 * normal(2);
    pMatInv(2,0) = normal(2) - tmp*vel2 - (normal(1)*velocity[0]-normal(0)*velocity[1])*oneOnRho;
    pMatInv(2,1) = tmp*velocity[0] + normal(1)*oneOnRho;
    pMatInv(2,2) = tmp*velocity[1] - normal(0)*oneOnRho;
    pMatInv(2,3) = tmp*velocity[2];
    pMatInv(2,4) = -tmp;
  }

  /*--- Last two rows. ---*/

  const Real gamma_minus_1_on_rho_times_c = (gamma-1) / (density*speedSound);

  for (size_t iVar = nDim; iVar < nDim+2; ++iVar) {
    Real sign = (iVar==nDim)? 1 : -1;
    pMatInv(iVar,0) = -sign*projVel*oneOnRho + gamma_minus_1_on_rho_times_c * vel2;
    for (size_t iDim = 0; iDim < nDim; ++iDim) {
      pMatInv(iVar,iDim+1) = sign*normal(iDim)*oneOnRho - gamma_minus_1_on_rho_times_c * velocity[iDim];
    }
    pMatInv(iVar,nDim+1) = gamma_minus_1_on_rho_times_c;
  }

  return pMatInv;
}

/*!
 * \brief Convective projected (onto normal) flux (compressible flow).
 */
template<class PrimVarType, class ConsVarType, size_t nDim, class Real>
SU2_HOST_DEVICE FORCEINLINE Vector<Real,nDim+2> inviscidProjFlux(const PrimVarType& V,
                                                                 const ConsVarType& U,
                                                                 const Vector<Real,nDim>& normal) {
  static_assert(ConsVarType::nVar == nDim+2);
  Real mdot = dot(U.momentum(), normal);
  Vector<Real,nDim+2> flux;
  flux(0) = mdot;
  for (size_t iDim = 0; iDim < nDim; ++iDim) {
    flux(iDim+1) = mdot*V.velocity(iDim) + normal(iDim)*V.pressure();
  }
  flux(nDim+1) = mdot*V.enthalpy();
  return flux;
}

/*!
 * \brief Convective projected (onto normal) flux (compressible flow), in place.
 */
template<class PrimVarType, class ConsVarType, size_t nDim, class Real>
SU2_HOST_DEVICE FORCEINLINE void inviscidProjFlux(const PrimVarType& V,
                                                  const ConsVarType& U,
                                                  const Vector<Real,nDim>& normal,
                                                  Vector<Real,nDim+2>& flux) {
  static_assert(ConsVarType::nVar == nDim+2);
  Real mdot = dot(U.momentum(), normal);
  flux(0) = mdot;
  for (size_t iDim = 0; iDim < nDim; ++iDim) {
    flux(iDim+1) = mdot*V.velocity(iDim) + normal(iDim)*V.pressure();
  }
  flux(nDim+1) = mdot*V.enthalpy();
}

/*!
 * \brief Jacobian of the convective flux (compressible flow, ideal gas).
 */
template<size_t nDim, class Real, class RandomAccessIterator>
SU2_HOST_DEVICE FORCEINLINE Matrix<Real,nDim+2,nDim+2> inviscidProjJac(const CNonDeduced<Real>& gamma,
                                                                       RandomAccessIterator velocity,
                                                                       const CNonDeduced<Real>& energy,
                                                                       const Vector<Real,nDim>& normal,
                                                                       const CNonDeduced<Real>& scale) {
  Matrix<Real,nDim+2,nDim+2> jac;

  Real projVel = dot(velocity, normal);
  Real gamma_m_1 = gamma-1;
  Real phi = 0.5*gamma_m_1*squaredNorm<nDim>(velocity);
  Real a1 = gamma*energy - phi;

  jac(0,0) = 0.0;
  for (size_t iDim = 0; iDim < nDim; ++iDim) {
    jac(0,iDim+1) = scale * normal(iDim);
  }
  jac(0,nDim+1) = 0.0;

  for (size_t iDim = 0; iDim < nDim; ++iDim) {
    jac(iDim+1,0) = scale * (normal(iDim)*phi - velocity[iDim]*projVel);
    for (size_t jDim = 0; jDim < nDim; ++jDim) {
      jac(iDim+1,jDim+1) = scale * (normal(jDim)*velocity[iDim] - gamma_m_1*normal(iDim)*velocity[jDim]);
    }
    jac(iDim+1,iDim+1) += scale * projVel;
    jac(iDim+1,nDim+1) = scale * gamma_m_1 * normal(iDim);
  }

  jac(nDim+1,0) = scale * projVel * (phi-a1);
  for (size_t iDim = 0; iDim < nDim; ++iDim) {
    jac(nDim+1,iDim+1) = scale * (normal(iDim)*a1 - gamma_m_1*velocity[iDim]*projVel);
  }
  jac(nDim+1,nDim+1) = scale * gamma * projVel;

  return jac;
}

/*!
 * \brief (Low) Dissipation coefficient for Roe schemes.
 */
template<class Int>
SU2_HOST_DEVICE FORCEINLINE typename CValueTraits<Int>::Double roeDissipation(const Int& iPoint,
                                                                              const Int& jPoint,
                                                                              const ENUM_ROELOWDISS type,
                                                                              const FlowView& view) {
  using Real = typename CValueTraits<Int>::Double;

  if (type == NO_ROELOWDISS) {
    return 1.0;
  }

  const auto& sensor = view.sensor;
  const auto& dissip = view.roeDissip;

  const Real si = gatherVariables(iPoint, sensor);
  const Real sj = gatherVariables(jPoint, sensor);
  const Real avgSensor = 0.5 * (si + sj);

  const Real di = gatherVariables(iPoint, dissip);
  const Real dj = gatherVariables(jPoint, dissip);
  const Real avgDissip = 0.5 * (di + dj);

  /*--- A minimum level of upwinding is used to enhance stability. ---*/
  constexpr passivedouble minDissip = 0.05;

  switch (type) {
    case FD:
    case FD_DUCROS: {
      Real d = fmax(minDissip, 1.0 - avgDissip);

      if (type == FD_DUCROS) {
        /*--- See Jonhsen et al. JCP 229 (2010) pag. 1234 ---*/
        d = fmax(d, 0.05 + 0.95*(avgSensor > 0.65));
      }
      return d;
    }
    case NTS:
      return fmax(minDissip, avgDissip);

    case NTS_DUCROS:
      /*--- See Xiao et al. INT J HEAT FLUID FL 51 (2015) pag. 141
       * https://doi.org/10.1016/j.ijheatfluidflow.2014.10.007 ---*/
      return fmax(minDissip, avgSensor+avgDissip - avgSensor*avgDissip);

    default:
      assert(false);
      return 1.0;
  }
}

/*!
 * \brief Correct spectral radius (avgLambda) for stretching.
 */
template<class Int, class Real, class T>
SU2_HOST_DEVICE FORCEINLINE Real correctedSpectralRadius(const Int& iPoint,
                                                         const Int& jPoint,
                                                         const Real& avgLambda,
                                                         const T& stretchParam,
                                                         const FlowView& view) {

  const auto lambda_i = gatherVariables(iPoint, view.lambda);
  const Real phi_i = pow(0.25*lambda_i/avgLambda, stretchParam);

  const auto lambda_j = gatherVariables(jPoint, view.lambda);
  const Real phi_j = pow(0.25*lambda_j/avgLambda, stretchParam);

  return 4*phi_i*phi_j / (phi_i + phi_j) * avgLambda;
}

/*!
 * \brief Update of a flux Jacobian due to a scalar dissipation term.
 */
template<class VariableType, class Real, size_t nVar>
SU2_HOST_DEVICE FORCEINLINE void scalarDissipationJacobian(const VariableType& V,
                                                           const CNonDeduced<Real>& gamma,
                                                           CNonDeduced<Real> dissipConst,
                                                           Matrix<Real,nVar,nVar>& jac) {
  /*--- Diagonal entries. ---*/
  for (size_t iVar = 0; iVar < nVar-1; ++iVar) {
    jac(iVar,iVar) += dissipConst;
  }
  jac(nVar-1,nVar-1) += dissipConst * gamma;

  /*--- N-1 columns of last row. ---*/
  dissipConst *= gamma-1.0;
  for (size_t iDim = 0; iDim < VariableType::nDim; ++iDim) {
    jac(nVar-1,iDim+1) -= dissipConst * V.velocity(iDim);
    jac(nVar-1,0) += dissipConst * pow(V.velocity(iDim), 2);
  }
}

}  // namespace ef
