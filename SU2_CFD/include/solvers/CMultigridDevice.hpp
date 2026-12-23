/*!
 * \file CMultigridDevice.hpp
 * \brief Device copy of the agglomeration of a multigrid transition and the kernels of its transfer operators.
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

#include "../../../Common/include/code_config.hpp"

/*--- Only exists in builds with CUDA that are not AD builds, the header is empty otherwise. ---*/
#ifdef SU2_ENABLE_GEOMETRY_DEVICE

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "../../../Common/include/geometry/CGeometryDevice.hpp"

class CGeometry;
class CConfig;

namespace mg_gpu {

/*!
 * \brief Difference between two arrays of doubles (CPU result and device result).
 */
struct DiffStats {
  size_t n = 0;           /*!< \brief Number of values compared. */
  size_t nBitwise = 0;    /*!< \brief Number of values that are not identical bit for bit (a sign of zero counts). */
  size_t nSignZero = 0;   /*!< \brief Of those, the ones that are +0 versus -0 (equal as numbers). */
  size_t nNonFinite = 0;  /*!< \brief Values that are NaN or infinite on either side. */
  double maxAbs = 0.0;    /*!< \brief Largest absolute difference. */
  double maxRel = 0.0;    /*!< \brief Largest |a - b| / max(|a|, |b|). */
  size_t worst = 0;       /*!< \brief Index of the largest relative difference. */

  /*! \brief Number of bitwise mismatches, not counting the sign of zero. */
  size_t NumMismatch() const { return nBitwise - nSignZero; }
  void Merge(const DiffStats& other);
};

/*! \brief Compare two flat arrays of n values. */
DiffStats Compare(const double* cpu, const double* dev, size_t n);

/*!
 * \brief Host side description of a transition, filled from the two grids by MakeTransition (CMultigridDeviceBuild.cpp)
 *        so that the CUDA file does not need the geometry classes.
 */
struct TransitionHostData {
  size_t nDim = 0, nVar = 0;
  size_t nFine = 0, nCoarse = 0, nFineDomain = 0, nCoarseDomain = 0;
  std::vector<unsigned long> childOuter;  /*!< \brief CSR of the children of the coarse points (nCoarse + 1). */
  std::vector<unsigned long> childIdx;    /*!< \brief Fine points of the children, in the order of the host. */
  std::vector<unsigned long> parent;      /*!< \brief Coarse parent of each fine point (nFine). */
  std::vector<uint8_t> wallFlag;          /*!< \brief 1 for the coarse points on a no-slip wall (nCoarse). */
  /*! \brief One coarse Euler wall marker: its domain vertices with a usable normal, in the order of the host. */
  struct EulerWall {
    std::vector<unsigned long> node;
    std::vector<double> unitNormal;  /*!< \brief nDim values per vertex. */
  };
  std::vector<EulerWall> eulerWalls;        /*!< \brief In the order of the markers. */
  std::vector<unsigned long> fineBoundary;  /*!< \brief Fine vertices whose correction the smoother restores. */
};

/*!
 * \class CTransitionDevice
 * \brief Device copy of the agglomeration of one fine to coarse transition of the multigrid (compressible flow, static
 *        grid) and the kernels of the transfer operators of CMultiGridIntegration (restriction of the solution,
 *        forcing term, residual term, prolongation of the correction, smoothing of the correction and the
 *        update of the fine solution).
 * \details The data is uploaded once (parent of each fine point, children of each coarse point as a CSR pattern, wall
 * flags of the coarse points, unit normals of the coarse Euler wall vertices, boundary points of the fine grid). The
 * volumes, the point adjacency and the halo exchange of the two levels come from the CGeometryDevice of the two grids
 * (CGeometry::GetDevice). Arrays are row-major with nVar entries per point, one row per point (halos included).
 *
 * The arithmetic is that of the host code compiled with -O3 -march=native -ffast-math (fused multiply-add where gcc
 * contracts, the reciprocals that the compiler hoists), written with explicit intrinsics, and gives the same bits.
 * The operators with a name ending in Host copy host arrays to the device and back, they are for tests and for the
 * check of the multigrid (SU2_GPU_CHECK_MG).
 *
 * Only the compressible Euler / Navier-Stokes layout is implemented (nDim + 2 variables, momentum from column 1).
 * The device halo exchange is used only if it is complete for the coarse and fine grid (HaloComplete()), otherwise
 * the halo rows are not valid and have to be ignored.
 */
class CTransitionDevice {
  struct Impl;
  std::unique_ptr<Impl> impl;

 public:
  /*!
   * \param[in] data - Agglomeration data, see MakeTransition.
   * \param[in] fine - Device copy of the fine grid (it has to live while this object is used, not to destroy it).
   * \param[in] coarse - Device copy of the coarse grid (the same).
   */
  CTransitionDevice(const TransitionHostData& data, const CGeometryDevice& fine, const CGeometryDevice& coarse);
  ~CTransitionDevice();
  CTransitionDevice(const CTransitionDevice&) = delete;
  CTransitionDevice& operator=(const CTransitionDevice&) = delete;

  size_t GetnPointFine() const;
  size_t GetnPointCoarse() const;
  size_t GetnVar() const;
  /*! \brief Whether the device halo exchange can replace the host one on both grids. */
  bool HaloComplete() const;
  /*! \brief Size in bytes of the device data of this object (the geometry copies are not included). */
  size_t GetBytes() const;

  /*--- Operators on device arrays. ---*/

  /*! \brief Coarse solution from the fine solution (domain points), no-slip wall momentum set to
   *         density * 0, Euler wall projection, halo exchange. Mirrors SetRestricted_Solution.
   *  \param[in] coarseDensity - Primitive density of the coarse points (one every densityStride values). */
  void RestrictSolution(const double* fineSol, const double* coarseDensity, double* coarseSol,
                        size_t densityStride = 1);
  /*! \brief Coarse eddy viscosity from the fine one: area weighted sum of the children, zero at the coarse no-slip
   *         walls, halo exchange. Mirrors CSingleGridIntegration::SetRestricted_EddyVisc. */
  void RestrictEddyViscosity(const double* fineMuT, double* coarseMuT);
  /*! \brief Coarse turbulent kinetic energy (the first variable of the SST solution) from the fine one, which is
   *         every fineStride-th value of a device array: volume weighted sum of the children as
   *         CSolver::MultigridRestriction does it (no wall condition), halo exchange. */
  void RestrictKineticEnergy(const double* fineSolution, size_t fineStride, double* coarseKineticEnergy);
  /*! \brief fine LinSysRes += fine Res_TruncError at the domain points. Mirrors SetResidual_Term. */
  void AddResidualTerm(const double* fineTrunc, double* fineRes);
  /*! \brief Coarse Res_TruncError = factor * sum of the fine residuals of the children, momentum zeroed at the
   *         coarse no-slip walls, minus the coarse residual (domain points). Mirrors SetForcing_Term. */
  void ForcingTerm(double factor, const double* fineRes, const double* coarseRes, double* coarseTrunc);
  /*! \brief coarse Solution_Old = coarse solution - restricted fine solution, Euler wall projection, no-slip wall
   *         momentum correction zero, halo exchange, copied to the fine residual of the children (halos included).
   *         Mirrors GetProlongated_Correction. */
  void ProlongCorrection(const double* fineSol, const double* coarseSol, double* coarseSolOld, double* fineRes);
  /*! \brief Jacobi smoothing of the fine residual (the correction), with the boundary points restored and a halo
   *         exchange per pass. Mirrors SmoothProlongated_Correction (without the norm output). */
  void SmoothCorrection(unsigned nSmooth, double coeff, double* fineRes);
  /*! \brief NaN of the correction to zero and solution += factor * correction, domain points, halo exchange of the
   *         solution. Mirrors SetProlongated_Correction. */
  void SetCorrection(double factor, double* fineRes, double* fineSol);

  /*--- The same with host arrays (dense, row-major, nVar columns, nPoint rows). The arrays that are modified are
   *    inputs (what they hold before the call) and outputs. ---*/

  void RestrictSolutionHost(const double* fineSol, const double* coarseDensity, double* coarseSol);
  void AddResidualTermHost(const double* fineTrunc, double* fineRes);
  void ForcingTermHost(double factor, const double* fineRes, const double* coarseRes, double* coarseTrunc);
  void ProlongCorrectionHost(const double* fineSol, const double* coarseSol, double* coarseSolOld, double* fineRes);
  void SmoothCorrectionHost(unsigned nSmooth, double coeff, double* fineRes);
  void SetCorrectionHost(double factor, double* fineRes, double* fineSol);
};

/*!
 * \brief Build the transition from the fine grid to the coarse one: reads the agglomeration, the boundaries and the
 *        configuration of the host grids, makes the device copies of both grids (CGeometry::GetDevice, not thread safe,
 *        call it outside parallel regions) and uploads. Errors end the run (SU2_MPI::Error).
 */
std::unique_ptr<CTransitionDevice> MakeTransition(const CGeometry& fine, const CGeometry& coarse, const CConfig& config);

/*!
 * \brief The transition to the coarse grid, shared by the integrations of the multigrid (made once, owned by the
 *        coarse geometry). All the threads of a parallel region call it, one of them makes the transition. Ends the
 *        run if the device halo exchange of the two grids is not complete.
 */
CTransitionDevice& SharedTransition(CGeometry* fine, CGeometry* coarse, CConfig* config);

}  // namespace mg_gpu

#endif  // SU2_ENABLE_GEOMETRY_DEVICE
