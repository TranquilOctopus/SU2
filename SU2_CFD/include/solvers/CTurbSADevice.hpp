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
 *          Nothing is wired into the iteration of the solver (CUDA_OFFLOAD= TURBULENCE is step 3.3), the class is used by
 *          the unit tests and the SU2_GPU_CHECK_TURB debug comparison of CTurbSASolver.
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
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

#include "../../../Common/include/geometry/CGeometryDevice.hpp"
#include "../numerics/scalar/scalar_edge_data.hpp"
#include "../numerics/scalar/scalar_edge_flux.hpp"
#include "../numerics/turbulent/turb_sa_edge_flux.hpp"
#include "../numerics_simd/flow/computeEdgeFluxesGPU.hpp"

namespace sa_gpu {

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
  SAEdgeParams sa;                /*!< \brief Negative SA (also the eddy viscosity), accurate Jacobians. */
};

/*!
 * \brief Data of the flow that the kernels read, views of DEVICE arrays (the layouts of the host containers: see
 *        ef::makeMatrixView and ef::makeMatrix3View).
 */
struct FlowInputs {
  ef::MatrixView<su2double> primitives;   /*!< \brief Primitive variables of all the points. */
  ef::Matrix3View<su2double> gradPrim;    /*!< \brief Gradient of the primitives (viscous): velocity gradient. */
  ef::Matrix3View<su2double> gradRecon;   /*!< \brief Reconstruction gradient (only if the velocity is reconstructed). */
  ef::MatrixView<su2double> limiter;      /*!< \brief Limiter of the primitives (only with a point limiter of the flow). */
  unsigned short nPrimVarGrad = 0;        /*!< \brief Number of primitives that have a gradient. */
  const double* edgeMassFlux = nullptr;   /*!< \brief Mass flux of the edges (only for the bounded scalar). */
  const double* deltaTime = nullptr;      /*!< \brief Time step of the flow (all points). */
};

/*! \brief Flags and constants of one evaluation of the edge flux (those of CTurbSASolver::Upwind_Residual). */
struct EdgeInputs {
  ScalarFluxOptions opt;           /*!< \brief Interior options, see ScalarFluxOptions::Interior. */
  sf::ScalarFluxParams params;     /*!< \brief Discretization (limiter of the scalar already resolved: NONE when frozen). */
};

/*! \brief Staging buffers of host data that is not on the device, see CTurbSADevice::Stage. */
enum class Slot { PRIMITIVES, GRAD_PRIM, GRAD_RECON, LIMITER, MASS_FLUX, DELTA_TIME, NUM_SLOTS };

/*! \brief Milliseconds of the kernels of the last calls (CUDA events), see CTurbSADevice::SetTiming. */
struct KernelTimes {
  float vorticityStrain = 0.0f, edge = 0.0f, source = 0.0f, eddyViscosity = 0.0f, timeStep = 0.0f, diagonal = 0.0f;
  std::vector<float> perColor;  /*!< \brief Milliseconds of each colour of the last edge sweep. */
};

/*!
 * \class CTurbSADevice
 * \brief See the description of the file. One object per finest grid and rank. Not thread safe: call from one thread.
 */
class CTurbSADevice {
 public:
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
  CTurbSADevice(const CTurbSADevice&) = delete;
  CTurbSADevice& operator=(const CTurbSADevice&) = delete;

  const Setup& GetSetup() const;
  size_t NumColors() const;
  bool ColoringRebuilt() const;

  /*--- Device arrays of the state (nPoint rows, all the points): the solution nu tilde, its gradient (point, variable,
   *    dimension: ld = nDim) and the one used for reconstruction (the same array unless it is separate), the limiter,
   *    and the results of the kernels. ---*/
  double* Solution();
  double* Gradient();
  double* GradRecon();
  double* Limiter();
  const double* Vorticity() const;      /*!< \brief 3 values per point. */
  const double* StrainMag() const;
  const double* EddyViscosity() const;
  const double* DeltaTime() const;      /*!< \brief Time step of the SA equation (domain points). */
  const double* SourceDistance() const; /*!< \brief Wall distance plus 0.03 times the roughness. */

  /*! \brief Copy of nPoint values of the host solution to the device. */
  void UploadSolution(const double* host);

  /*! \brief Local CFL numbers of the SA equation and of the flow (host, nPoint values each), copied to the device. */
  void SetLocalCFL(const double* turb, const double* flow);

  /*! \brief Copy of n values to the staging buffer of a slot (it grows when needed), returns the device pointer. */
  const double* Stage(Slot slot, const double* host, size_t n);

  /*! \brief Whether to time the kernels with CUDA events (adds synchronizations between the launches). */
  void SetTiming(bool on);
  const KernelTimes& Times() const;

  /*! \brief Bytes copied host to device and device to host since the creation. */
  size_t BytesUploaded() const;
  size_t BytesDownloaded() const;

  /*! \brief Vorticity (3 values) and strain rate magnitude of all the points from the velocity gradient of the flow. */
  void ComputeVorticityStrain(const FlowInputs& flow);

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

  /*! \brief Source term of the domain points: residual -= source, diagonal -= d source / d nu tilde (if implicit). */
  void ComputeSourceResidual(const FlowInputs& flow, bool implicit, const ef_device::AssemblyTargets& targets);

  /*! \brief Eddy viscosity of all the points from the solution and the density and laminar viscosity of the flow. */
  void ComputeEddyViscosity(const FlowInputs& flow);

  /*! \brief Local time step of the domain points: local CFL of the SA equation / that of the flow * flow time step. */
  void ComputeTimeStep(const FlowInputs& flow);

  /*!
   * \brief Adds Vol/dt to the diagonal of the domain points (CScalarSolver::PrepareImplicitIteration), where the time
   *        step is zero the diagonal is set to 1 and the residual to 0.
   */
  void AddVolumeOverTimeStep(double* diagonal, double* residual);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl;
};

/*! \brief Copy of device memory to the host (synchronous). */
void DownloadArray(void* host, const void* device, size_t bytes);

/*!
 * \brief Whether the comparison of the device kernels with the CPU solver is requested (environment variable
 *        SU2_GPU_CHECK_TURB set to something other than empty or 0, read once). With the check on, the CPU SA solver runs
 *        as usual, then the kernels run on the same state and the results are compared with the host ones. The run
 *        continues with the CPU result.
 */
inline bool CheckTurbRequested() {
  static const bool requested = [] {
    const char* env = std::getenv("SU2_GPU_CHECK_TURB");
    return env != nullptr && *env != '\0' && std::strcmp(env, "0") != 0;
  }();
  return requested;
}

/*! \brief Whether the kernels of the check are also timed (environment variable SU2_GPU_TURB_TIMING, as above). */
inline bool TurbTimingRequested() {
  static const bool requested = [] {
    const char* env = std::getenv("SU2_GPU_TURB_TIMING");
    return env != nullptr && *env != '\0' && std::strcmp(env, "0") != 0;
  }();
  return requested;
}

}  // namespace sa_gpu

#endif  // SU2_ENABLE_GEOMETRY_DEVICE
