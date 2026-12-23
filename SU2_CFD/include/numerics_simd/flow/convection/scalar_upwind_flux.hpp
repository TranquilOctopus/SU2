/*!
 * \file scalar_upwind_flux.hpp
 * \brief Edge flux of the upwind schemes that have no vectorized CPU numerics (compressible flow, ideal gas).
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
 * \brief Flux, Jacobians and viscous terms of one edge, as the scalar edge loop of CEulerSolver::Upwind_Residual
 *        computes them (ideal gas, without low Mach correction), for the device. The reconstruction differs from that
 *        of upwindEdgeFlux (the vectorized schemes): all the variables, density and enthalpy included, are
 *        reconstructed with their own gradients and limiters, and a non-physical state reverts both sides to the
 *        first order values. Changes of that loop need to be made here too.
 * \tparam Scheme - A type like SLAUFlux, which computes the flux from the reconstructed primitives.
 * \tparam Terms - The viscous terms (see NoViscousTerms and CompressibleViscousTerms).
 * \note The arguments are those of upwindEdgeFlux. VAN_ALBADA_EDGE is not implemented (CConfig refuses it).
 */
template <size_t nDim, class Scheme, class Terms>
SU2_HOST_DEVICE FORCEINLINE void scalarUpwindEdgeFlux(const unsigned long iEdge, const FlowParams& p,
                                                      const bool implicit, const double umusclRamp,
                                                      const FlowView& view, Vector<double, nDim + 2>& flux,
                                                      Matrix<double, nDim + 2, nDim + 2>& jac_i,
                                                      Matrix<double, nDim + 2, nDim + 2>& jac_j) {
  constexpr size_t nPrimVarGrad = nDim + 4;
  constexpr size_t nPrimVar = Terms::nPrimVar > nPrimVarGrad ? Terms::nPrimVar : nPrimVarGrad;
  using Reconstructed = CCompressiblePrimitives<nDim, nPrimVarGrad, double>;

  const auto iPoint = edgeNode(view, iEdge, 0);
  const auto jPoint = edgeNode(view, iEdge, 1);

  const auto vector_ij = distanceVector<nDim>(iPoint, jPoint, view.coord);

  const auto normal = gatherVariables<nDim>(iEdge, view.normal);
  const auto area = norm(normal);
  Vector<double, nDim> unitNormal;
  for (size_t iDim = 0; iDim < nDim; ++iDim) unitNormal(iDim) = normal(iDim) / area;

  CPair<CCompressiblePrimitives<nDim, nPrimVar, double> > V1st;
  V1st.i.all = gatherVariables<nPrimVar>(iPoint, view.primitives);
  V1st.j.all = gatherVariables<nPrimVar>(jPoint, view.primitives);

  CPair<Reconstructed> V;
  for (size_t iVar = 0; iVar < nPrimVarGrad; ++iVar) {
    V.i.all(iVar) = V1st.i.all(iVar);
    V.j.all(iVar) = V1st.j.all(iVar);
  }

  if (p.muscl) {
    const double outlier_i = 1 - static_cast<double>(view.outlier[iPoint]) / MAX_OUTLIER_MITIGATION;
    const double outlier_j = 1 - static_cast<double>(view.outlier[jPoint]) / MAX_OUTLIER_MITIGATION;

    for (size_t iVar = 0; iVar < nPrimVarGrad; ++iVar) {
      const double delta = V1st.j.all(iVar) - V1st.i.all(iVar);

      double proj_i = 0.0, proj_j = 0.0;
      for (size_t iDim = 0; iDim < nDim; ++iDim) {
        proj_i += view.gradRecon(iPoint, iVar, iDim) * vector_ij(iDim);
        proj_j += view.gradRecon(jPoint, iVar, iDim) * vector_ij(iDim);
      }
      proj_i = umusclRamp * umusclProjection(proj_i, delta, p.umusclKappa);
      proj_j = umusclRamp * umusclProjection(proj_j, delta, p.umusclKappa);

      double lim_i = 1.0, lim_j = 1.0;
      if (p.limiterType != LIMITER::NONE) {
        lim_i = view.limiter(iPoint, iVar);
        lim_j = view.limiter(jPoint, iVar);
      }
      lim_i *= outlier_i;
      lim_j *= outlier_j;

      V.i.all(iVar) = V1st.i.all(iVar) + 0.5 * lim_i * proj_i;
      V.j.all(iVar) = V1st.j.all(iVar) - 0.5 * lim_j * proj_j;
    }

    /*--- Non-physical reconstruction: negative pressure or density, or negative Roe average sound speed squared. ---*/
    const bool negative_i = (V.i.pressure() < 0.0) || (V.i.density() < 0.0);
    const bool negative_j = (V.j.pressure() < 0.0) || (V.j.density() < 0.0);

    const double R = sqrt(fabs(V.j.density() / V.i.density()));
    double sqVel = 0.0;
    for (size_t iDim = 0; iDim < nDim; ++iDim) {
      const double roeVelocity = (R * V.j.velocity(iDim) + V.i.velocity(iDim)) / (R + 1);
      sqVel += roeVelocity * roeVelocity;
    }
    const double roeEnthalpy = (R * V.j.enthalpy() + V.i.enthalpy()) / (R + 1);
    const bool negativeSoundSpeed = (p.gamma - 1) * (roeEnthalpy - 0.5 * sqVel) < 0.0;

    bool badReconstruction = negativeSoundSpeed || negative_i || negative_j;
    badReconstruction = updateNonPhysicalEdgeCounter(view, iEdge, badReconstruction);

    if (badReconstruction) {
      for (size_t iVar = 0; iVar < nPrimVarGrad; ++iVar) {
        V.i.all(iVar) = V1st.i.all(iVar);
        V.j.all(iVar) = V1st.j.all(iVar);
      }
    }
  }

  Scheme::finalizeFlux(flux, jac_i, jac_j, implicit, p, area, unitNormal, normal, V, iPoint, jPoint, view);

  /*--- The viscous terms use the primitives without reconstruction, as CAvgGrad_Flow. ---*/
  Terms::upwind(iPoint, jPoint, V1st, vector_ij, p, implicit, view, area, unitNormal, flux, jac_i, jac_j);
}

}  // namespace ef
