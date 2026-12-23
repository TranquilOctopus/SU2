/*!
 * \file variables.hpp
 * \brief Collection of types to store physical variables.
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

#include "../CNumericsSIMD.hpp"
#include "../util.hpp"
#include "edge_data.hpp"

namespace ef {

/*!
 * \brief Type to store compressible primitive variables and access them by name.
 * \tparam Real_ - Type of the values: a SIMD array (pack of edges, default) or a scalar (one edge).
 */
template<size_t nDim_, size_t nVar_, class Real_ = Double>
struct CCompressiblePrimitives {
  using Real = Real_;
  static constexpr size_t nDim = nDim_;
  static constexpr size_t nVar = nVar_;
  Vector<Real, nVar> all;
  SU2_HOST_DEVICE FORCEINLINE Real& temperature() { return all(0); }
  SU2_HOST_DEVICE FORCEINLINE Real& pressure() { return all(nDim+1); }
  SU2_HOST_DEVICE FORCEINLINE Real& density() { return all(nDim+2); }
  SU2_HOST_DEVICE FORCEINLINE Real& enthalpy() { return all(nDim+3); }
  SU2_HOST_DEVICE FORCEINLINE Real& velocity(size_t iDim) { return all(iDim+1); }
  SU2_HOST_DEVICE FORCEINLINE const Real& temperature() const { return all(0); }
  SU2_HOST_DEVICE FORCEINLINE const Real& pressure() const { return all(nDim+1); }
  SU2_HOST_DEVICE FORCEINLINE const Real& density() const { return all(nDim+2); }
  SU2_HOST_DEVICE FORCEINLINE const Real& enthalpy() const { return all(nDim+3); }
  SU2_HOST_DEVICE FORCEINLINE const Real& velocity(size_t iDim) const { return all(iDim+1); }
  SU2_HOST_DEVICE FORCEINLINE const Real* velocity() const { return &velocity(0); }

  /*--- Un-reconstructed variables. ---*/
  SU2_HOST_DEVICE FORCEINLINE Real& speedSound() { return all(nDim+4); }
  SU2_HOST_DEVICE FORCEINLINE Real& laminarVisc() { return all(nDim+5); }
  SU2_HOST_DEVICE FORCEINLINE Real& eddyVisc() { return all(nDim+6); }
  SU2_HOST_DEVICE FORCEINLINE Real& thermalCond() { return all(nDim+7); }
  SU2_HOST_DEVICE FORCEINLINE Real& cp() { return all(nDim+8); }
  SU2_HOST_DEVICE FORCEINLINE const Real& speedSound() const { return all(nDim+4); }
  SU2_HOST_DEVICE FORCEINLINE const Real& laminarVisc() const { return all(nDim+5); }
  SU2_HOST_DEVICE FORCEINLINE const Real& eddyVisc() const { return all(nDim+6); }
  SU2_HOST_DEVICE FORCEINLINE const Real& thermalCond() const { return all(nDim+7); }
  SU2_HOST_DEVICE FORCEINLINE const Real& cp() const { return all(nDim+8); }
};

/*!
 * \brief Type to store compressible conservative (i.e. solution) variables.
 */
template<size_t nDim_, class Real_ = Double>
struct CCompressibleConservatives {
  using Real = Real_;
  static constexpr size_t nDim = nDim_;
  static constexpr size_t nVar = nDim+2;
  Vector<Real, nVar> all;

  SU2_HOST_DEVICE FORCEINLINE Real& density() { return all(0); }
  SU2_HOST_DEVICE FORCEINLINE Real& rhoEnergy() { return all(nDim+1); }
  SU2_HOST_DEVICE FORCEINLINE Real& momentum(size_t iDim) { return all(iDim+1); }
  SU2_HOST_DEVICE FORCEINLINE const Real& density() const { return all(0); }
  SU2_HOST_DEVICE FORCEINLINE const Real& rhoEnergy() const { return all(nDim+1); }
  SU2_HOST_DEVICE FORCEINLINE const Real& momentum(size_t iDim) const { return all(iDim+1); }

  SU2_HOST_DEVICE FORCEINLINE Real energy() const { return rhoEnergy() / density(); }
  SU2_HOST_DEVICE FORCEINLINE const Real* momentum() const { return &momentum(0); }
};

/*!
 * \brief Primitive to conservative conversion.
 */
template<size_t nDim, size_t N, class Real>
SU2_HOST_DEVICE FORCEINLINE CCompressibleConservatives<nDim,Real> compressibleConservatives(
    const CCompressiblePrimitives<nDim,N,Real>& V) {
  CCompressibleConservatives<nDim,Real> U;
  U.density() = V.density();
  for (size_t iDim = 0; iDim < nDim; ++iDim) {
    U.momentum(iDim) = V.density() * V.velocity(iDim);
  }
  U.rhoEnergy() = V.density() * V.enthalpy() - V.pressure();
  return U;
}

/*!
 * \brief Primitive to conservative conversion, in place (avoids the copy of the result of the above).
 */
template<size_t nDim, size_t N, class Real>
SU2_HOST_DEVICE FORCEINLINE void compressibleConservatives(const CCompressiblePrimitives<nDim,N,Real>& V,
                                                           CCompressibleConservatives<nDim,Real>& U) {
  U.density() = V.density();
  for (size_t iDim = 0; iDim < nDim; ++iDim) {
    U.momentum(iDim) = V.density() * V.velocity(iDim);
  }
  U.rhoEnergy() = V.density() * V.enthalpy() - V.pressure();
}

/*!
 * \brief Roe-averaged variables.
 */
template<size_t nDim, class Real = Double>
struct CRoeVariables {
  Real density;
  Vector<Real, nDim> velocity;
  Real enthalpy;
  Real speedSound;
  Real projVel;
};

/*!
 * \brief Compute Roe-averaged variables from pair of primitive variables.
 */
template<size_t nDim, class Real, class PrimVarType>
SU2_HOST_DEVICE FORCEINLINE CRoeVariables<nDim,Real> roeAveragedVariables(const CNonDeduced<Real>& gamma,
                                                                          const CPair<PrimVarType>& V,
                                                                          const Vector<Real,nDim>& normal) {
  CRoeVariables<nDim,Real> roeAvg;
  Real R = sqrt(V.j.density() / V.i.density());
  Real D = 1 / (R+1);
  roeAvg.density = R * V.i.density();
  for (size_t iDim = 0; iDim < nDim; ++iDim) {
    roeAvg.velocity(iDim) = (R*V.j.velocity(iDim) + V.i.velocity(iDim)) * D;
  }
  roeAvg.enthalpy = (R*V.j.enthalpy() + V.i.enthalpy()) * D;
  roeAvg.speedSound = sqrt((gamma-1) * (roeAvg.enthalpy - 0.5*squaredNorm(roeAvg.velocity)));
  roeAvg.projVel = dot(roeAvg.velocity, normal);
  return roeAvg;
}

}  // namespace ef
