/*!
 * \file CScalarTurbDevice.hpp
 * \brief Model independent part of the device state of the turbulence models on the finest grid: the solution and the
 *        old solution of nVar equations, the gradients and the limiter, the vorticity and strain rate of the flow, the
 *        eddy viscosity, the local time step, the ghost and wall markers, the linear system preparation (Vol/dt and the
 *        right hand side), the residual norms and the clipped, under-relaxed update and the transfers.
 * \details CTurbSADevice (nVar = 1, sa_gpu) and CTurbSSTDevice (nVar = 2, sst_gpu) derive from it and add the kernels
 *        of their model (source, blending functions, eddy viscosity, wall values). The edge and ghost boundary kernels
 *        are shared (CScalarTurbDeviceImpl.cuh), each model gives them its flux function. The data layout is the one of
 *        the host containers: the solution is nPoint x nVar, the gradient nPoint x nVar x nDim, the residual nPoint x
 *        nVar, and the blocks of the matrix are nVar x nVar row major (CSysMatrix::BlockArrays): the diagonal block of
 *        a point, the U block of an edge (index = edge) and the L block of an edge (index =
 *        CSysMatrix::EdgeToLowerMap()[edge]). The edges are assembled colour by colour (no atomics) with the convention
 *        of the CPU update (CSysMatrix::SetBlocks with four independent blocks).
 *
 *          The kernels of this class do what CScalarSolver::PrepareImplicitIteration, CScalarSolver::
 *          CompleteImplicitIteration, CTurbSolver::ComputeUnderRelaxationFactorHelper, CScalarSolver::SetTime_Step,
 *          CFVMFlowSolverBase::ComputeVorticityAndStrainMag and CSysMatrix::DeleteValsRowi do for the host.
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

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <vector>

#include "../../../Common/include/geometry/CGeometryDevice.hpp"
#include "../numerics/scalar/scalar_edge_data.hpp"
#include "../numerics/scalar/scalar_edge_flux_gpu.hpp"
#include "../numerics_simd/device/computeEdgeFluxesGPU.hpp"

namespace turb_gpu {

/*!
 * \brief Data of the flow that the kernels read, views of DEVICE arrays (the layouts of the host containers: see
 *        ef::makeMatrixView and ef::makeMatrix3View).
 */
struct FlowInputs {
  ef::MatrixView<su2double> primitives;   /*!< \brief Primitive variables of all the points. */
  ef::Matrix3View<su2double> gradPrim;    /*!< \brief Gradient of the primitives (viscous): velocity gradient. */
  ef::Matrix3View<su2double> gradRecon;   /*!< \brief Reconstruction gradient (only if the velocity is
                                           *  reconstructed). */
  ef::MatrixView<su2double> limiter;      /*!< \brief Limiter of the primitives (only with a point limiter of the
                                           *  flow). */
  unsigned short nPrimVarGrad = 0;        /*!< \brief Number of primitives that have a gradient. */
  const double* edgeMassFlux = nullptr;   /*!< \brief Mass flux of the edges (only for the bounded scalar). */
  const double* deltaTime = nullptr;      /*!< \brief Time step of the flow (all points). */
};

/*! \brief Flags and constants of one evaluation of the edge flux (those of the Upwind_Residual of the solvers). */
struct EdgeInputs {
  ScalarFluxOptions opt;           /*!< \brief Interior options, see ScalarFluxOptions::Interior. */
  sf::ScalarFluxParams params;     /*!< \brief Discretization (limiter of the scalar already resolved: NONE when
                                    *  frozen). */
};

/*! \brief Boundaries whose flux is that of the interior point against a ghost state (far field, inlet and outlet of the
 *         models): convective only, one sided. */
enum class GhostKind { FAR_FIELD, INLET, OUTLET };

/*! \brief Residual norm of one equation of the right hand side of the system: the sum of squares and the maximum of the
 *         absolute value over the domain points of this rank, and the first point where the maximum is. */
struct ResidualNorm {
  double sumSquares = 0.0, maximum = 0.0;
  unsigned long point = 0;
};

/*! \brief Bytes copied between the host and the device by the turbulence device classes, by kind. */
struct TransferCounters {
  size_t solutionUp = 0;       /*!< \brief Solution of the host (first iteration, restarts, checks). */
  size_t solutionDown = 0;     /*!< \brief Solution (multigrid restriction, output). */
  size_t eddyViscosityDown = 0;/*!< \brief Eddy viscosity (multigrid restriction, output). */
  size_t vorticityDown = 0;    /*!< \brief Vorticity and strain rate (output). */
  size_t boundaryUp = 0;       /*!< \brief Flow primitives and solution of the ghost states of the boundaries. */
  size_t cflUp = 0;            /*!< \brief Local CFL numbers (only when they changed). */
  size_t cflDown = 0;          /*!< \brief Local CFL numbers that the CFL adaption changed on the device. */
  size_t deltaTimeDown = 0;    /*!< \brief Local time step (output). */
  size_t scalarsDown = 0;      /*!< \brief Partial results of the residual norms. */
  size_t rowsDown = 0;         /*!< \brief Solution rows of the boundary points (host boundary conditions of the
                                *  flow). */
};

/*! \brief The dual time stepping term of the scalar equations on a static mesh, see AddDualTimeSource. */
struct DualTimeInputs {
  bool boundedScalar = false;      /*!< \brief Removes the part of the term that the change of the density causes. */
  double timeStep = 0.0;           /*!< \brief Physical time step. */
  /*! \brief Density of the current time level (device array), null for the variables that are not conservative. */
  const double* density = nullptr;
  size_t densityStride = 1;        /*!< \brief Distance between the densities of two points. */
  const double* densityN = nullptr;  /*!< \brief Density at time n. */
  const double* densityN1 = nullptr; /*!< \brief Density at time n-1 (2nd order). */
  size_t historyStride = 1;        /*!< \brief Distance between two points in densityN and densityN1. */
};

/*! \brief What the model independent kernels need to know of the problem. */
struct BaseParams {
  unsigned nDim = 3;              /*!< \brief 2 or 3. */
  bool incompressible = false;    /*!< \brief Layout of the primitives of the flow (compressible or incompressible). */
  bool axisymmetric = false;      /*!< \brief Adds the hoop strain to the strain rate. */
};

/*! \brief Options of the update of the solution (CScalarSolver::CompleteImplicitIteration). */
template <unsigned nVar>
struct UpdateOptions {
  bool underRelaxation = true;    /*!< \brief Under-relaxation factor from the ratio of the increment to the
                                   *  solution. */
  double allowableRatio = 1.0;    /*!< \brief CConfig::GetMaxUpdateFractionSA or ...SST. */
  std::array<double, nVar> lower, upper;  /*!< \brief Clipping limits (CScalarSolver::lowerlimit and upperlimit). */
  /*! \brief Density of the points (device array) for the conservative variables (SST: the transported variable is
   *         rho * solution), null for the others. */
  const double* density = nullptr;
  size_t densityStride = 1;       /*!< \brief Distance between the densities of two points (a column of the
                                   *  primitives). */

  UpdateOptions() {
    lower.fill(std::numeric_limits<double>::lowest());
    upper.fill(std::numeric_limits<double>::max());
  }
};

/*! \brief Copy of device memory to the host (synchronous). */
void DownloadArray(void* host, const void* device, size_t bytes);

/*!
 * \class CTurbDeviceInterface
 * \brief What the code that the turbulence solvers share (CTurbSolverDevice.cpp) calls on the device object of a model,
 *        without knowing its number of equations. See CScalarTurbDevice (and the classes of the models) for each
 *        method.
 */
class CTurbDeviceInterface {
 public:
  virtual ~CTurbDeviceInterface() = default;

  virtual size_t NumColors() const = 0;
  virtual bool ColoringRebuilt() const = 0;

  virtual double* Solution() = 0;
  virtual double* Gradient() = 0;
  virtual double* GradRecon() = 0;
  virtual double* Limiter() = 0;
  virtual double* EddyViscosityData() = 0;
  virtual const double* UnderRelaxation() const = 0;
  virtual double* LocalCFLData() = 0;
  virtual double* FlowLocalCFLData() = 0;

  virtual void UploadSolution(const double* host) = 0;
  virtual void DownloadSolution(double* host) = 0;
  virtual void DownloadEddyViscosity(double* host) = 0;
  virtual void DownloadVorticityStrain(double* vorticity, double* strain) = 0;
  virtual void DownloadLocalCFL(double* host) = 0;
  virtual void DownloadDeltaTime(double* host) = 0;
  virtual const TransferCounters& Transfers() const = 0;

  virtual void SetOldSolution() = 0;
  virtual void SetLocalCFL(const double* turb, const double* flow) = 0;
  virtual void LocalCFLModifiedOnHost() = 0;
  virtual void ComputeVorticityStrain(const FlowInputs& flow) = 0;
  virtual void ComputeTimeStep(const FlowInputs& flow) = 0;

  virtual void TimeLevelsModifiedOnHost() = 0;
  virtual void PreviousSolutionsModifiedOnHost() = 0;
  virtual bool TimeLevelsCurrent() const = 0;
  virtual void UploadTimeLevels(const double* solutionN, const double* solutionN1) = 0;
  virtual void AddDualTimeSource(const DualTimeInputs& inputs, const ef_device::AssemblyTargets& targets) = 0;

  virtual size_t AddGhostMarker(GhostKind kind, size_t nVertex, const unsigned long* point,
                                const double* outwardNormal, size_t nPrim, const double* constantSolution) = 0;
  virtual void SetGhostState(size_t marker, const double* primitives, const double* solution) = 0;
  virtual void ApplyGhostFlux(size_t marker, const FlowInputs& flow, const EdgeInputs& edge,
                              const ef_device::AssemblyTargets& targets) = 0;

  virtual bool ComputeEdgeResidual(const FlowInputs& flow, const EdgeInputs& edge,
                                   const ef_device::AssemblyTargets& targets, ef_device::ClearMode clear) = 0;
  virtual void ComputeSourceResidual(const FlowInputs& flow, bool implicit,
                                     const ef_device::AssemblyTargets& targets) = 0;
  virtual void ComputeEddyViscosity(const FlowInputs& flow) = 0;

  /*! \brief CScalarTurbDevice::PrepareImplicitSystem, the norms of the equations written to norms. */
  virtual void PrepareSystemAndNorms(su2mixedfloat* diagonal, double* residual, double* increment,
                                     ResidualNorm* norms) = 0;
};

/*!
 * \class CScalarTurbDevice
 * \brief See the description of the file. One object per finest grid and rank. Not thread safe: call from one thread.
 * \tparam nVar - Number of equations of the model (1 for SA, 2 for SST).
 */
template <unsigned nVar>
class CScalarTurbDevice : public CTurbDeviceInterface {
 public:
  /*! \brief Device state, defined in the sources of the device (CScalarTurbDeviceImpl.cuh). */
  struct Impl;

  /*!
   * \param[in] geometry - Device copy of the finest grid (volumes, edge normals, coordinates).
   * \param[in] params - Problem.
   * \param[in] nEdge - Number of edges.
   * \param[in] node0, node1 - Points of the edges (host, nEdge values each).
   * \param[in] edgeToLower - Index of the L block of every edge (host, nEdge values), CSysMatrix::EdgeToLowerMap.
   * \param[in] colors - Colouring of the edges (see ef_device::BuildEdgeColoring: it is replaced by a first fit one if
   *            it is not a colouring).
   * \param[in] wallDistance - Host array (nPoint values): the distance to the wall, uploaded once.
   * \param[in] separateReconGradient - Whether the reconstruction gradient of the solution is a different array from
   *        the gradient (it is when its method differs, see CConfig::GetReconstructionGradientRequired).
   */
  CScalarTurbDevice(const CGeometryDevice& geometry, const BaseParams& params, size_t nEdge, const unsigned long* node0,
                    const unsigned long* node1, const uint32_t* edgeToLower,
                    const std::vector<ef_device::EdgeColor>& colors, const double* wallDistance,
                    bool separateReconGradient);
  ~CScalarTurbDevice();
  CScalarTurbDevice(const CScalarTurbDevice&) = delete;
  CScalarTurbDevice& operator=(const CScalarTurbDevice&) = delete;

  size_t NumColors() const override;
  bool ColoringRebuilt() const override;

  /*--- Device arrays of the state (nPoint rows, all the points): the solution (point, variable), its gradient (point,
   *    variable, dimension) and the one used for reconstruction (the same array unless it is separate), the limiter
   *    (point, variable), and the results of the kernels. ---*/
  double* Solution() override;
  double* Gradient() override;
  double* GradRecon() override;
  double* Limiter() override;
  const double* Vorticity() const;      /*!< \brief 3 values per point. */
  const double* StrainMag() const;
  const double* EddyViscosity() const;
  const double* DeltaTime() const;      /*!< \brief Time step of the equations (domain points). */
  const double* WallDistance() const;

  /*! \brief Copy of nPoint rows of the host solution to the device. */
  void UploadSolution(const double* host) override;

  /*!
   * \brief Declares the points whose solution rows the host reads every iteration (the boundary points: the boundary
   *        conditions of the flow read the turbulent kinetic energy there), once.
   */
  void SetHostRows(size_t n, const unsigned long* points);

  /*! \brief The solution rows of the points of SetHostRows to the host, compact (n x nVar values). */
  void DownloadHostRows(double* compact);

  /*! \brief Copy of nPoint rows of the solution, of nPoint values of the eddy viscosity of the device, to the host. */
  void DownloadSolution(double* host) override;
  void DownloadEddyViscosity(double* host) override;

  /*! \brief Vorticity (3 values per point) and strain rate (1) of all the points to the host. */
  void DownloadVorticityStrain(double* vorticity, double* strain) override;

  /*! \brief Old solution (the one the update is relative to), device array of nPoint rows. */
  double* SolutionOld();

  /*! \brief The old solution is the current one (CVariable::Set_OldSolution). */
  void SetOldSolution() override;

  /*!
   * \brief Local CFL numbers of the turbulence equations and of the flow (host, nPoint values each), copied to the
   *        device (only if they differ from the ones copied before).
   */
  void SetLocalCFL(const double* turb, const double* flow) override;

  /*! \brief Device arrays of the local CFL numbers of the turbulence equations and of the flow (nPoint values), for
   *         the CFL adaption on the device, which writes them. */
  double* LocalCFLData() override;
  double* FlowLocalCFLData() override;

  /*! \brief Copy of the local CFL numbers of the turbulence equations (nPoint values) to the host. */
  void DownloadLocalCFL(double* host) override;

  /*! \brief Copy of the local time step of the domain points (see ComputeTimeStep) to the host. */
  void DownloadDeltaTime(double* host) override;

  /*!
   * \brief Declares a boundary marker whose flux is evaluated against a ghost state (see GhostKind), once.
   * \param[in] kind - Which boundary condition.
   * \param[in] nVertex - Number of vertices that contribute (the domain points of the marker).
   * \param[in] point - The point of every vertex.
   * \param[in] outwardNormal - Normal of every vertex pointing out of the domain (nVertex x nDim values).
   * \param[in] nPrim - Number of flow primitives per vertex of the ghost state (the row of the flow primitives).
   * \param[in] constantSolution - The nVar values of the solution of the ghost state if it is the same for every vertex
   *            and every iteration (far field).
   * \return The index of the marker for the other calls.
   */
  size_t AddGhostMarker(GhostKind kind, size_t nVertex, const unsigned long* point, const double* outwardNormal,
                        size_t nPrim, const double* constantSolution) override;

  /*!
   * \brief The ghost state of the vertices of a marker for this iteration: the flow primitives (nVertex x nPrim) and,
   *        for an inlet, the solution (nVertex x nVar, null otherwise). Copied only if they changed since the last
   *        call.
   */
  void SetGhostState(size_t marker, const double* primitives, const double* solution) override;

  /*! \brief Declares the domain points of a no-slip wall marker (isothermal or heat flux), returns its index. */
  size_t AddWallMarker(size_t nPoint, const unsigned long* point);

  /*!
   * \brief The strong boundary condition of a smooth wall (BC_HeatFlux_Wall): the residual of the points is zero, the
   *        old solution is zero if zeroOldSolution (SA; SST sets it to k = 0 and the wall value of omega), and, if
   *        implicit, the rows of the matrix are deleted (CSysMatrix::DeleteValsRowi of every variable: the diagonal
   *        block is the identity, the off-diagonal blocks of the row are zero).
   */
  void ApplyWall(size_t marker, const ef_device::AssemblyTargets& targets, bool implicit, bool zeroOldSolution = true);

  /*!
   * \brief Right hand side -(residual), zero initial guess, Vol/dt on the diagonal (where the time step is zero the
   *        diagonal block is the identity and the residual zero) and the norm of the right hand side of the domain
   *        points of every equation (CScalarSolver::PrepareImplicitIteration). The rows of the halo points are set to
   *        zero. The sum of squares is in a fixed order (the same for every run); the reduction over the ranks is up to
   *        the caller.
   */
  std::array<ResidualNorm, nVar> PrepareImplicitSystem(su2mixedfloat* diagonal, double* residual, double* increment);

  /*!
   * \brief The update of the solution of the domain points (CScalarSolver::CompleteImplicitIteration with
   *        CTurbSolver::ComputeUnderRelaxationFactorHelper): the under-relaxation factor over the equations (if
   *        options.underRelaxation), solution = clip((old solution * density + factor * increment) / density), then the
   *        halo exchange (the density is 1 for the variables that are not conservative).
   */
  void UpdateSolution(const double* increment, const UpdateOptions<nVar>& options);

  void PrepareSystemAndNorms(su2mixedfloat* diagonal, double* residual, double* increment,
                             ResidualNorm* norms) override {
    const auto result = PrepareImplicitSystem(diagonal, residual, increment);
    std::copy(result.begin(), result.end(), norms);
  }

  /*! \brief Under-relaxation factors of the last update (domain points). */
  const double* UnderRelaxation() const override;

  /*! \brief Eddy viscosity of all the points (device array), for the flow state to read. */
  double* EddyViscosityData() override;

  /*! \brief Bytes by kind, see TransferCounters. */
  const TransferCounters& Transfers() const override;

  /*! \brief Bytes copied host to device and device to host since the creation (of the state of this class). */
  size_t BytesUploaded() const;
  size_t BytesDownloaded() const;

  /*! \brief Vorticity (3 values) and strain rate magnitude of all the points from the velocity gradient of the flow. */
  void ComputeVorticityStrain(const FlowInputs& flow) override;

  /*! \brief Local time step of the domain points: local CFL of the model / that of the flow * flow time step. */
  void ComputeTimeStep(const FlowInputs& flow) override;

  /*!
   * \brief The host wrote the time levels of the dual time stepping: the device copies are stale, the under-relaxation
   *        is 1.
   */
  void TimeLevelsModifiedOnHost() override;

  /*! \brief The host wrote values of the time levels within a time step: only they are copied again. */
  void PreviousSolutionsModifiedOnHost() override;

  /*! \brief The host wrote all the local CFL numbers: the next SetLocalCFL copies them, whatever they are. */
  void LocalCFLModifiedOnHost() override;

  /*! \brief Whether the device copies of the time levels are the current ones. */
  bool TimeLevelsCurrent() const override;

  /*!
   * \brief Copy of the solution at the previous time levels (host, nPoint rows) to the device.
   * \param[in] solutionN - Time n.
   * \param[in] solutionN1 - Time n-1, nullptr for the 1st order scheme (the 2nd order one is used otherwise).
   */
  void UploadTimeLevels(const double* solutionN, const double* solutionN1) override;

  /*!
   * \brief The physical time derivative of the dual time stepping of the domain points
   *        (CScalarSolver::SetResidual_DualTime on a static mesh): residual and, unless the diagonal of the targets is
   *        null, the diagonal blocks.
   */
  void AddDualTimeSource(const DualTimeInputs& inputs, const ef_device::AssemblyTargets& targets) override;

 protected:
  /*! \brief The state, for the derived classes (they include CScalarTurbDeviceImpl.cuh). */
  std::unique_ptr<Impl> impl;
};

}  // namespace turb_gpu

#endif  // SU2_ENABLE_GEOMETRY_DEVICE
