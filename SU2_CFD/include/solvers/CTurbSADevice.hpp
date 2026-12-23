/*!
 * \file CTurbSADevice.hpp
 * \brief Device kernels of the Spalart-Allmaras turbulence model on the finest grid: vorticity and strain rate from the
 *        velocity gradient of the flow, the edge flux (convection and diffusion) with its Jacobians, the source term
 *        and its Jacobian, the eddy viscosity, the local time step and the Vol/dt diagonal of the implicit system.
 * \details Every kernel does what the CPU code of CFVMFlowSolverBase::ComputeVorticityAndStrainMag,
 *          CScalarSolver::EdgeFluxResidual (CScalarFlux_SA::ComputeFlux), CTurbSASolver::Source_Residual,
 *          CTurbSASolver::Postprocessing, CScalarSolver::SetTime_Step and CScalarSolver::PrepareImplicitIteration do, with
 *          the same functions (see numerics/scalar, numerics/turbulent), one edge (or point) per thread. The edges are
 *          assembled colour by colour (one launch per colour, no atomics) into the device residual and the device blocks
 *          (1 x 1) of the matrix of the SA solver: the diagonal of a point, the U block of an edge (index = edge) and
 *          the L block of an edge (index = CSysMatrix::EdgeToLowerMap()[edge]), with the convention of the CPU update
 *          (CSysMatrix::SetBlocks with four independent blocks): D(i) += jac_ii, D(j) += jac_jj, U(edge) = jac_ij,
 *          L(edge) = jac_ji. The gradient of nu tilde and its limiter use the kernels of the flow (ls_gpu::
 *          ComputeFieldGradient, lim_gpu::ComputeFieldLimiter, which work on any field), the arrays are owned here.
 *          With CUDA_OFFLOAD= (..., TURBULENCE) CTurbSASolver drives the whole iteration of the model through this class
 *          (device resident: the solution, the old solution, the boundary conditions, the right hand side and norms
 *          of the linear system, the clipped and under-relaxed update, the halo exchange and the eddy viscosity). It is
 *          also used by the unit tests and by the SU2_GPU_CHECK_TURB debug comparison of CTurbSASolver.
 *
 *          The model independent part (state, system, update, transfers) is turb_gpu::CScalarTurbDevice<1>, which the
 *          SST model (sst_gpu::CTurbSSTDevice, two equations) shares.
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
#include "../numerics/turbulent/turb_sa_des.hpp"
#include "../numerics/turbulent/turb_sa_edge_flux_gpu.hpp"

namespace sa_gpu {

/*--- The types that the model independent part defines (the names that the solver and the tests have always used). ---*/
using turb_gpu::CheckTurbRequested;
using turb_gpu::DownloadArray;
using turb_gpu::EdgeInputs;
using turb_gpu::FlowInputs;
using turb_gpu::GhostKind;
using turb_gpu::KernelTimes;
using turb_gpu::ResidualNorm;
using turb_gpu::Slot;
using turb_gpu::TransferCounters;
using turb_gpu::TurbTimingRequested;

/*! \brief Variants of the SA source that have a kernel (the policies of CSourceBase_TurbSA). */
enum class Variant { BASELINE, NEGATIVE, EDWARDS };

/*! \brief What the kernels need to know of the model and the problem (the configuration, as data). */
struct Setup {
  unsigned nDim = 3;              /*!< \brief 2 or 3. */
  bool incompressible = false;    /*!< \brief Layout of the primitives of the flow (compressible or incompressible). */
  bool axisymmetric = false;      /*!< \brief Adds the hoop strain to the strain rate (the source has no kernel for it). */
  Variant variant = Variant::BASELINE;
  bool ft2 = false;               /*!< \brief SA_OPTIONS= WITHFT2. */
  bool rotation = false;          /*!< \brief SA_OPTIONS= ROTATION. */
  sgpu::SAEdgeParams sa;                /*!< \brief Negative SA (also the eddy viscosity), accurate Jacobians. */
};

/*!
 * \class CTurbSADevice
 * \brief See the description of the file. One object per finest grid and rank. Not thread safe: call from one thread.
 */
class CTurbSADevice : public turb_gpu::CScalarTurbDevice<1> {
 public:
  using Base = turb_gpu::CScalarTurbDevice<1>;

  /*!
   * \param[in] geometry - Device copy of the finest grid (volumes, edge normals, coordinates).
   * \param[in] setup - Model and problem.
   * \param[in] nEdge - Number of edges.
   * \param[in] node0, node1 - Points of the edges (host, nEdge values each).
   * \param[in] edgeToLower - Index of the L block of every edge (host, nEdge values), CSysMatrix::EdgeToLowerMap.
   * \param[in] colors - Colouring of the edges (see ef_device::BuildEdgeColoring: it is replaced by a first fit one if
   *            it is not a colouring).
   * \param[in] wallDistance, roughness - Host arrays (nPoint values): the distance to the wall and the roughness of the
   *            nearest wall, uploaded once. The distance of the source is wallDistance + 0.03 * roughness.
   * \param[in] separateReconGradient - Whether the reconstruction gradient of nu tilde is a different array from the
   *            gradient (it is when its method differs, see CConfig::GetReconstructionGradientRequired).
   */
  CTurbSADevice(const CGeometryDevice& geometry, const Setup& setup, size_t nEdge, const unsigned long* node0,
                const unsigned long* node1, const uint32_t* edgeToLower, const std::vector<ef_device::EdgeColor>& colors,
                const double* wallDistance, const double* roughness, bool separateReconGradient);
  ~CTurbSADevice();

  const Setup& GetSetup() const;

  const double* SourceDistance() const; /*!< \brief Wall distance plus 0.03 times the roughness. */

  /*!
   * \brief Declares a boundary marker whose flux is evaluated against a ghost state (see GhostKind), once.
   * \param[in] constantSolution - nu tilde of the ghost state if it is the same for every vertex and every iteration
   *            (far field).
   * \return The index of the marker for the other calls. See CScalarTurbDevice::AddGhostMarker.
   */
  size_t AddGhostMarker(GhostKind kind, size_t nVertex, const unsigned long* point, const double* outwardNormal,
                        size_t nPrim, double constantSolution);

  /*!
   * \brief The flux of the vertices of a marker against the ghost state, added to the residual and to the diagonal of
   *        the interior points (CScalarSolver::BoundaryFluxResidual and CScalarFlux_SA with the convective, one sided
   *        options), and the bounded scalar correction of CScalarSolver::BoundedScalarBCFlux if the options ask for it.
   *        An outlet takes nu tilde of the interior point (Neumann).
   * \param[in] edge - Options and constants of the flux (ScalarFluxOptions::BoundaryConvective).
   */
  void ApplyGhostFlux(size_t marker, const FlowInputs& flow, const EdgeInputs& edge,
                      const ef_device::AssemblyTargets& targets);

  /*! \brief Residual norm of the right hand side of the system, see CScalarTurbDevice::PrepareImplicitSystem. */
  ResidualNorm PrepareImplicitSystem(su2mixedfloat* diagonal, double* residual, double* increment);

  /*!
   * \brief The update of the solution of the domain points (CScalarSolver::CompleteImplicitIteration with
   *        CTurbSASolver::ComputeUnderRelaxationFactor): the under-relaxation factor (if underRelaxation, the SA
   *        variants without negative values), solution = clip(old solution + factor * increment), then the halo exchange.
   * \param[in] allowableRatio - CConfig::GetMaxUpdateFractionSA.
   * \param[in] lower - Lower limit of nu tilde (EPS, or the lowest double for negative SA).
   */
  void UpdateSolution(const double* increment, bool underRelaxation, double allowableRatio, double lower);

  /*! \brief Bytes copied host to device since the creation. */
  size_t BytesUploaded() const;

  /*!
   * \brief Flux and Jacobians of every edge, assembled into the residual and the matrix (see the description of the file).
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
   * \brief Hybrid RANS/LES (HYBRID_RANSLES): from this call on the distance of the source is the length scale of
   *        ComputeDESLengthScale (zero until then) with zero roughness, as CTurbSASolver::Source_Residual does. The
   *        eddy viscosity keeps the wall distance.
   * \param[in] params - Model and settings.
   * \param[in] maxLength - Host array (nPoint values), CPoint::GetMaxLength, uploaded once.
   */
  void EnableDES(const sa_des::Params& params, const double* maxLength);

  /*!
   * \brief What CTurbSASolver::Preprocessing does after CommonPreprocessing: the vortex tilting of all the points
   *        (SA_EDDES), the length scale and LES mode of the domain points and the halo exchange of the length scale.
   *        The previous values are kept (DownloadPreviousDES). Reads the velocity gradient, density and laminar
   *        viscosity of the flow, the vorticity (ComputeVorticityStrain first) and the eddy viscosity of the device.
   */
  void ComputeDESLengthScale(const FlowInputs& flow);

  /*!
   * \brief The length scale and LES mode (nPoint values each) before the last ComputeDESLengthScale: those that the
   *        flow solver of the CPU holds after its last evaluation of the primitives.
   */
  void DownloadPreviousDES(double* lengthScale, double* lesMode);

  /*! \brief Length scale of the host to the device (SU2_GPU_CHECK_TURB). */
  void UploadLengthScale(const double* host);

  /*! \brief Eddy viscosity of the host to the device: the length scale of the first iteration reads it. */
  void UploadEddyViscosity(const double* host);

  const double* LengthScale() const;   /*!< \brief Device arrays (nPoint values), null without EnableDES. */
  const double* LESMode() const;
  const double* VortexTilting() const; /*!< \brief Null unless SA_EDDES. */

  /*! \brief Source term of the domain points: residual -= source, diagonal -= d source / d nu tilde (if implicit). */
  void ComputeSourceResidual(const FlowInputs& flow, bool implicit, const ef_device::AssemblyTargets& targets);

  /*! \brief Eddy viscosity of all the points from the solution and the density and laminar viscosity of the flow. */
  void ComputeEddyViscosity(const FlowInputs& flow);

 private:
  struct SAImpl;
  std::unique_ptr<SAImpl> sa;
};

}  // namespace sa_gpu

#endif  // SU2_ENABLE_GEOMETRY_DEVICE
