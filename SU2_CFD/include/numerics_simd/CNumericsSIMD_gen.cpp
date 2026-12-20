/*!
 * \file CNumericsSIMD_gen.cpp
 * \brief The scalar-generic (host and device) implementation of the compressible edge flux numerics, see CNumericsSIMD.cpp.
 * \note This should be the only cpp for this family of classes
 * (which are all templates). All compilation takes place here.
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

#include "CNumericsSIMD.hpp"
#include "flow/convection/upwind.hpp"
#include "flow/convection/centered.hpp"
#include "flow/diffusion/viscous_fluxes.hpp"

/*--- This implementation is in its own translation unit so that the compiler rounds the upstream one (the one the
 * CPU runs, CNumericsSIMD.cpp) as it does in upstream SU2. ---*/

namespace gen_simd {
#include "CNumericsSIMD_factory.inc"
}  // namespace gen_simd

CNumericsSIMD* CNumericsSIMD::CreateGenericNumerics(const CConfig& config, int nDim, int iMesh,
                                                    const CVariable* turbVars) {
  if (nDim == 2) return gen_simd::createNumerics<2>(config, iMesh, turbVars);
  if (nDim == 3) return gen_simd::createNumerics<3>(config, iMesh, turbVars);
  return nullptr;
}
