/*!
 * \file CMultigridDeviceBuild.cpp
 * \brief Host side construction of the device transition data of the multigrid, see CMultigridDevice.hpp.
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

#include "../../include/solvers/CMultigridDevice.hpp"

#ifdef SU2_ENABLE_GEOMETRY_DEVICE

#include <cmath>
#include <map>
#include <string>

#include "../../../Common/include/parallelization/omp_structure.hpp"

#include "../../../Common/include/geometry/CGeometry.hpp"

namespace mg_gpu {

std::unique_ptr<CTransitionDevice> MakeTransition(const CGeometry& fine, const CGeometry& coarse,
                                                  const CConfig& config) {
  if (config.GetGrid_Movement() || config.GetDynamic_Grid()) {
    SU2_MPI::Error("The multigrid transfer kernels of the device do not support grid movement.", CURRENT_FUNCTION);
  }

  TransitionHostData d;
  d.nDim = fine.GetnDim();
  d.nVar = d.nDim + 2;
  d.nFine = fine.GetnPoint();
  d.nCoarse = coarse.GetnPoint();
  d.nFineDomain = fine.GetnPointDomain();
  d.nCoarseDomain = coarse.GetnPointDomain();

  if (coarse.GetnDim() != d.nDim || fine.GetnMarker() != coarse.GetnMarker() ||
      fine.GetnMarker() != config.GetnMarker_All()) {
    SU2_MPI::Error("The fine and coarse grids of the multigrid transfer are inconsistent.", CURRENT_FUNCTION);
  }
  const unsigned short nMarker = config.GetnMarker_All();

  /*--- Agglomeration: children of the coarse points (first GetnChildren_CV entries), parents of the fine points. ---*/
  d.childOuter.assign(d.nCoarse + 1, 0);
  for (size_t c = 0; c < d.nCoarse; ++c) d.childOuter[c + 1] = d.childOuter[c] + coarse.nodes->GetnChildren_CV(c);
  d.childIdx.resize(d.childOuter[d.nCoarse]);
  d.parent.resize(d.nFine);
  for (size_t f = 0; f < d.nFine; ++f) d.parent[f] = fine.nodes->GetParent_CV(f);
  for (size_t c = 0; c < d.nCoarse; ++c) {
    for (size_t i = 0; i < coarse.nodes->GetnChildren_CV(c); ++i) {
      const auto f = coarse.nodes->GetChildren_CV(c, i);
      if (f >= d.nFine || d.parent[f] != c) {
        SU2_MPI::Error("The agglomeration of the multigrid is inconsistent: point " + std::to_string(f) +
                           " is a child of " + std::to_string(c) + " but its parent is not.",
                       CURRENT_FUNCTION);
      }
      d.childIdx[d.childOuter[c] + i] = f;
    }
  }

  /*--- No-slip walls and Euler walls of the coarse grid. ---*/
  d.wallFlag.assign(d.nCoarse, 0);
  for (unsigned short iMarker = 0; iMarker < nMarker; ++iMarker) {
    if (config.GetViscous_Wall(iMarker)) {
      for (unsigned long iVertex = 0; iVertex < coarse.nVertex[iMarker]; ++iVertex) {
        d.wallFlag[coarse.vertex[iMarker][iVertex]->GetNode()] = 1;
      }
    }
  }

  for (unsigned short iMarker = 0; iMarker < nMarker; ++iMarker) {
    if (config.GetMarker_All_KindBC(iMarker) != EULER_WALL) continue;
    TransitionHostData::EulerWall wall;
    for (unsigned long iVertex = 0; iVertex < coarse.nVertex[iMarker]; ++iVertex) {
      const auto iPoint = coarse.vertex[iMarker][iVertex]->GetNode();
      if (!coarse.nodes->GetDomain(iPoint)) continue;

      /*--- Same choice and same arithmetic as CFVMFlowSolverBase::MultigridProjectEulerWall (compiled with fused
       *    multiply-add in the sum of squares and the reciprocal of the area hoisted by -ffast-math). ---*/
      double un[3] = {0.0, 0.0, 0.0};
      const auto it = coarse.symmetryNormals[iMarker].find(iVertex);
      if (it != coarse.symmetryNormals[iMarker].end()) {
        for (size_t iDim = 0; iDim < d.nDim; ++iDim) un[iDim] = it->second[iDim];
      } else {
        double n[3] = {0.0, 0.0, 0.0};
        double s = 0.0;
        for (size_t iDim = 0; iDim < d.nDim; ++iDim) {
          n[iDim] = coarse.vertex[iMarker][iVertex]->GetNormal(iDim);
          s = std::fma(n[iDim], n[iDim], s);
        }
        const double area = std::sqrt(s);
        if (area < EPS) continue;
        const double r = 1.0 / area;
        for (size_t iDim = 0; iDim < d.nDim; ++iDim) un[iDim] = n[iDim] * r;
      }
      wall.node.push_back(iPoint);
      for (size_t iDim = 0; iDim < d.nDim; ++iDim) wall.unitNormal.push_back(un[iDim]);
    }
    d.eulerWalls.push_back(std::move(wall));
  }

  /*--- Fine boundary points restored by the smoother of the correction. ---*/
  for (unsigned short iMarker = 0; iMarker < nMarker; ++iMarker) {
    const auto kind = config.GetMarker_All_KindBC(iMarker);
    if (kind == INTERNAL_BOUNDARY || kind == NEARFIELD_BOUNDARY || kind == PERIODIC_BOUNDARY || kind == SEND_RECEIVE)
      continue;
    for (unsigned long iVertex = 0; iVertex < fine.GetnVertex(iMarker); ++iVertex) {
      d.fineBoundary.push_back(fine.vertex[iMarker][iVertex]->GetNode());
    }
  }

  return std::unique_ptr<CTransitionDevice>(
      new CTransitionDevice(d, fine.GetDevice(&config), coarse.GetDevice(&config)));
}

CTransitionDevice& SharedTransition(CGeometry* fine, CGeometry* coarse, CConfig* config) {
  /*--- Not destroyed at exit: the CUDA context goes away before the statics. ---*/
  static auto* transitions = new std::map<const CGeometry*, std::unique_ptr<CTransitionDevice>>();
  BEGIN_SU2_OMP_SAFE_GLOBAL_ACCESS {
    auto& tr = (*transitions)[coarse];
    if (!tr) {
      tr = MakeTransition(*fine, *coarse, *config);
      if (!tr->HaloComplete()) {
        SU2_MPI::Error("The multigrid on the device needs the device halo exchange of the fine and coarse grids, which "
                       "is not complete for this partition. Set the environment variable SU2_GPU_MG_HOST=1 to keep the "
                       "coarse levels on the CPU.", CURRENT_FUNCTION);
      }
    }
  }
  END_SU2_OMP_SAFE_GLOBAL_ACCESS
  return *(*transitions)[coarse];
}

}  // namespace mg_gpu

#endif  // SU2_ENABLE_GEOMETRY_DEVICE
