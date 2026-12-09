/*!
 * \file CNumericsSIMD.hpp
 * \brief Vectorized (SIMD) numerics classes.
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
#include "flow/upstream/convection/upwind.hpp"
#include "flow/upstream/convection/centered.hpp"
#include "flow/upstream/diffusion/viscous_fluxes.hpp"

/*--- Two implementations of the compressible edge fluxes:
 *    - upstream_simd (flow/upstream): the upstream SU2 code, verbatim. It is what the CPU runs, so that the CPU
 *      results are bit-for-bit those of upstream SU2.
 *    - gen_simd (global classes of flow/convection, flow/diffusion): the scalar-generic code that the CPU and the
 *      device share (ef::upwindEdgeFlux...). It is what runs with CUDA_OFFLOAD= (FLUXES), it gives the data of the
 *      device kernel (GetEdgeKernelSetup). Its arithmetic is restructured with respect to upstream, and the
 *      compiler (-ffast-math) rounds it differently at the level of round-off. ---*/

namespace upstream_simd {
#include "CNumericsSIMD_factory.inc"
}  // namespace upstream_simd

namespace gen_simd {
#include "CNumericsSIMD_factory.inc"
}  // namespace gen_simd

/*!
 * \brief This function instantiates both 2D and 3D versions of the implementation in
 * createNumerics, which in turn instantiates the class templates of the different
 * numerical methods.
 */
CNumericsSIMD* CNumericsSIMD::CreateNumerics(const CConfig& config, int nDim, int iMesh, const CVariable* turbVars) {
#ifndef CODI_REVERSE_TYPE
  if ((Double::Size < 4) && (SU2_MPI::GetRank() == MASTER_NODE)) {
    cout << "WARNING: SU2 was not compiled for an AVX-capable architecture. Performance could be better,\n"
            "         see https://su2code.github.io/docs_v7/Build-SU2-Linux-MacOS/#compiler-optimizations" << endl;
  }
#endif
  const bool device = config.GetCUDA_Offload(CUDA_OFFLOAD::FLUXES);
  if (nDim == 2) return device ? gen_simd::createNumerics<2>(config, iMesh, turbVars)
                               : upstream_simd::createNumerics<2>(config, iMesh, turbVars);
  if (nDim == 3) return device ? gen_simd::createNumerics<3>(config, iMesh, turbVars)
                               : upstream_simd::createNumerics<3>(config, iMesh, turbVars);

  return nullptr;
}
