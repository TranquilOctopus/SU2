/*!
 * \file CTurbSSTDevice.hpp
 * \brief Device kernels of the Menter SST turbulence model (two equations, k and omega) on the finest grid: the
 *        cross diffusion and blending functions, the edge flux (convection and diffusion, with the coupled 2 x 2
 *        diffusion matrix) and its 2 x 2 Jacobian blocks, the source terms and their 2 x 2 diagonal Jacobian, the eddy
 *        viscosity, and (from the base class) the vorticity and strain rate of the flow, the local time step and the
 *        Vol/dt diagonal.
 * \details Every kernel does what the CPU code of CTurbSSTVariable::SetBlendingFunc, CTurbSSTSolver::Postprocessing,
 *          CScalarSolver::EdgeFluxResidual (CScalarFlux_SST::ComputeFlux) and CTurbSSTSolver::Source_Residual do, with
 *          the same functions (turb_sst_functions.hpp, turb_sst_edge_flux.hpp), one edge (or point) per thread. The
 *          edges are assembled colour by colour into the device residual (nPoint x 2) and the device blocks (2 x 2, row
 *          major) of the matrix of the SST solver, with the convention of the CPU update (CSysMatrix::SetBlocks with
 *          four independent blocks): D(i) += jac_ii, D(j) += jac_jj, U(edge) = jac_ij, L(edge) = jac_ji. The
 *          gradients of k and omega and their limiter use the kernels of the flow (ls_gpu::ComputeFieldGradient,
 *          lim_gpu::ComputeFieldLimiter) with two variables. The model options that have a kernel are the base source
 *          (strain production) of version 1994 or 2003 of the model, with or without the sustaining terms
 *          (DIMENSIONLESS_LIMIT only changes the clipping limits of the update, see CScalarTurbDevice::UpdateSolution).
 *          The model independent part is turb_gpu::CScalarTurbDevice<2>.
 * \note In this step (6.2 of the GPU port) the class is used by the unit tests and by the SU2_GPU_CHECK_TURB debug
 *       comparison of CTurbSSTSolver; the solver does not run its iteration on the device yet.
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

#include "CScalarTurbDevice.hpp"
#include "../numerics/turbulent/turb_sst_edge_flux.hpp"
#include "../numerics/turbulent/turb_sst_functions.hpp"

namespace sst_gpu {

using turb_gpu::EdgeInputs;
using turb_gpu::FlowInputs;

/*! \brief What the kernels need to know of the model and the problem (the configuration, as data). */
struct Setup {
  unsigned nDim = 3;              /*!< \brief 2 or 3. */
  bool incompressible = false;    /*!< \brief Layout of the primitives of the flow (compressible or incompressible). */
  bool axisymmetric = false;      /*!< \brief Adds the hoop strain to the strain rate (the source has no kernel for it). */
  bool v1994 = false;             /*!< \brief SST_OPTIONS= V1994m (the vorticity in the eddy viscosity, no limit on the
                                   *   production of omega). */
  bool sustaining = false;        /*!< \brief SST_OPTIONS= SUSTAINING. */
  su2double sigma_om2 = 0.856;    /*!< \brief Constant of the cross diffusion and of the blending functions. */
  SSTSourceConstants source;      /*!< \brief Constants of the source (beta_star, a1 and the production limiter also
                                   *   enter the blending functions and the eddy viscosity). */
};

/*!
 * \class CTurbSSTDevice
 * \brief See the description of the file. One object per finest grid and rank. Not thread safe: call from one thread.
 */
class CTurbSSTDevice : public turb_gpu::CScalarTurbDevice<2> {
 public:
  using Base = turb_gpu::CScalarTurbDevice<2>;

  /*!
   * \param[in] geometry - Device copy of the finest grid (volumes, edge normals, coordinates).
   * \param[in] setup - Model and problem.
   * \param[in] nEdge - Number of edges.
   * \param[in] node0, node1 - Points of the edges (host, nEdge values each).
   * \param[in] edgeToLower - Index of the L block of every edge (host, nEdge values), CSysMatrix::EdgeToLowerMap.
   * \param[in] colors - Colouring of the edges (see ef_device::BuildEdgeColoring).
   * \param[in] wallDistance - Host array (nPoint values): the distance to the wall, uploaded once.
   * \param[in] separateReconGradient - Whether the reconstruction gradient of k and omega is a different array from the
   *            gradient.
   */
  CTurbSSTDevice(const CGeometryDevice& geometry, const Setup& setup, size_t nEdge, const unsigned long* node0,
                 const unsigned long* node1, const uint32_t* edgeToLower,
                 const std::vector<ef_device::EdgeColor>& colors, const double* wallDistance,
                 bool separateReconGradient);
  ~CTurbSSTDevice();

  const Setup& GetSetup() const;

  /*--- Results of ComputeBlending (nPoint values each, all the points). ---*/
  double* F1();
  const double* F2() const;
  const double* CrossDiffusion() const;

  /*! \brief Copy of nPoint values of the host first blending function to the device (the edge flux and the source of an
   *         iteration read the one that the host computed at the end of the previous iteration). */
  void UploadF1(const double* host);

  /*!
   * \brief Cross diffusion and first and second blending functions of all the points, from k, omega, their gradient
   *        (Gradient(), current) and the density and laminar viscosity of the flow (CTurbSSTVariable::SetBlendingFunc).
   */
  void ComputeBlending(const FlowInputs& flow);

  /*!
   * \brief Flux and 2 x 2 Jacobians of every edge, assembled into the residual and the matrix (see the description of the
   *        file). Reads F1 and the eddy viscosity of the primitives of the flow.
   * \param[in] flow - Flow data (device).
   * \param[in] edge - Flags and constants of the flux.
   * \param[in] targets - Device residual and blocks of the matrix (the matrix only if edge.opt.implicit).
   * \param[in] clear - NONE, or DIAGONAL: the residual and the diagonal are set to zero first (the off-diagonal blocks
   *            are overwritten by the edges), as CScalarSolver::CommonPreprocessing does.
   * \return False, without doing anything, for what has no kernel (dynamic grid).
   */
  bool ComputeEdgeResidual(const FlowInputs& flow, const EdgeInputs& edge, const ef_device::AssemblyTargets& targets,
                           ef_device::ClearMode clear);

  /*!
   * \brief Source terms of the domain points: residual -= source, diagonal -= d source / d (k, omega) (if implicit).
   *        Reads F1, the strain rate and the eddy viscosity of the primitives of the flow.
   */
  void ComputeSourceResidual(const FlowInputs& flow, bool implicit, const ef_device::AssemblyTargets& targets);

  /*!
   * \brief Source and its Jacobian of the domain points alone (zeroed temporaries), returned on the host with the sign
   *        of the source itself (used by the checks).
   */
  void ComputeSourceOnly(const FlowInputs& flow, std::vector<double>& residual, std::vector<double>& jacobian);

  /*!
   * \brief Eddy viscosity of all the points from k, omega, F2, the vorticity and the strain rate and the density of the
   *        flow (CTurbSSTSolver::Postprocessing).
   */
  void ComputeEddyViscosity(const FlowInputs& flow);

 private:
  struct SSTImpl;
  std::unique_ptr<SSTImpl> sst;
};

}  // namespace sst_gpu

#endif  // SU2_ENABLE_GEOMETRY_DEVICE
