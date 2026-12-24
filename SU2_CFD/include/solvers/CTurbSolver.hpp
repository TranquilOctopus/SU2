/*!
 * \file CTurbSolver.hpp
 * \brief Headers of the CTurbSolver class
 * \author A. Bueno.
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

#include <memory>
#include <string>
#include <vector>

#include "CScalarSolver.hpp"
#include "CScalarTurbDevice.hpp"
#include "../variables/CTurbVariable.hpp"
#include "../../../Common/include/parallelization/omp_structure.hpp"

/*!
 * \class CTurbSolver
 * \brief Main class for defining the turbulence model solver.
 * \ingroup Turbulence_Model
 * \author A. Bueno.
 */
class CTurbSolver : public CScalarSolver<CTurbVariable> {
protected:

  vector<su2activematrix> Inlet_TurbVars;  /*!< \brief Turbulence variables at inlet profiles */

#ifdef SU2_ENABLE_GEOMETRY_DEVICE
  /*--- CUDA_OFFLOAD= (..., TURBULENCE): the iteration of the model on the device (SA and SST, on the finest grid; a
   *    model without device kernels never calls DecideDeviceRun). The device holds the solution, the old solution, the
   *    residual and the matrix, the host copies of the solution and of the eddy viscosity are brought back only when
   *    something reads them (the multigrid restriction, the output). ---*/

  /*!< \brief Kernels and state of the model on the device, created by the first call of StartDeviceRun. The arrays of
   *         the host that it mirrors are not page-locked, so there is no order of destruction to keep. */
  std::unique_ptr<turb_gpu::CTurbDeviceInterface> turbDevice;
  bool deviceRun = false;              /*!< \brief Whether this solver runs its iteration on the device. */
  bool deviceRunInit = false;          /*!< \brief Whether the decision was taken (first Preprocessing). */
  bool hostSolutionStale = false;      /*!< \brief The device solution and eddy viscosity are newer than the host
                                        *  ones. */
  bool deviceMuTValid = false;         /*!< \brief The device eddy viscosity is the current one. */
  bool hostLimiterStale = false;       /*!< \brief The device limiter of the solution is newer than the host one. */
  bool hostGradientStale = false;      /*!< \brief The device gradient of the solution is newer than the host one. */
  /*! \brief The host wrote the solution (Python interface), the device has not read it yet. Mutable: the getter of
   *        the turbulent kinetic energy copies it. */
  mutable bool hostSolutionModified = false;
  bool hostResidualStale = false;      /*!< \brief The device residual (right hand side of the last system) is newer. */
  bool hostLocalCFLStale = false;      /*!< \brief The device local CFL numbers are newer (CFL adaption). */
  bool hostDeltaTimeStale = false;     /*!< \brief The device local time step is newer. */
  CSolver* deviceFlowSolver = nullptr; /*!< \brief The flow solver of the finest grid (for the output sync). */
  turb_gpu::FlowInputs deviceFlow;     /*!< \brief Flow data of the iteration that is running (device views). */
  turb_gpu::EdgeInputs deviceEdge;     /*!< \brief Constants of the interior edge flux of the iteration. */
  std::vector<long> deviceGhostSlot;   /*!< \brief Per marker: its ghost marker of the device (-1 if none). */
  std::vector<long> deviceWallSlot;    /*!< \brief Per marker: its wall marker of the device (-1 if none). */
  std::vector<std::vector<unsigned long>> deviceGhostVertex; /*!< \brief Per marker: the vertices that contribute. */
  std::vector<double> ghostPrimStage, ghostSolStage; /*!< \brief Host staging of the ghost states. */
  std::vector<size_t> reportedKindUp, reportedKindDown; /*!< \brief Totals at the last report, by kind. */

  /*--- What is particular to a model. ---*/

  /*! \brief What of the model the kernels of the device do not have, empty if they have everything. */
  virtual std::string DeviceUnsupportedByModel(const CConfig* config) const { return ""; }

  /*! \brief A new device object of the model (turbDevice), the arguments are those of CScalarTurbDevice. */
  virtual std::unique_ptr<turb_gpu::CTurbDeviceInterface> CreateDevice(
      const CGeometry* geometry, const CConfig* config, const std::vector<ef_device::EdgeColor>& colors,
      const uint32_t* edgeToLower, const std::vector<double>& wallDistance) { return nullptr; }

  /*! \brief What the model copies to a new device object besides the solution. */
  virtual void UploadInitialModelState(const CGeometry* geometry, const CConfig* config) {}

  /*! \brief The constants of the edge flux of the model. */
  virtual sf::ScalarFluxParams DeviceFluxParams(const CConfig* config) const { return {}; }

  /*! \brief The nVar turbulence variables of the ghost state of an inlet vertex, from its flow primitives. */
  virtual void DeviceInletValues(CFluidModel* fluidModel, const CConfig* config, unsigned short val_marker,
                                 unsigned long iVertex, const su2double* V_inlet, double* values) {}

  /*! \brief The clipped, under-relaxed update of the solution from the increment of the linear system. */
  virtual void DeviceUpdateSolution(const CConfig* config, const double* increment) {}

  /*--- What the models share. ---*/

  /*! \brief Decides, once, whether the iteration runs on the device (CUDA_OFFLOAD= TURBULENCE, finest grid), and
   *         ends the run if the problem is not one the device can solve. One thread. */
  void DecideDeviceRun(CGeometry* geometry, CConfig* config);

  /*! \brief Targets of the assembly: the device residual and matrix of the linear system. */
  ef_device::AssemblyTargets DeviceTargets();

  /*! \brief Creates the device state and uploads the host state (first time). One thread. */
  void StartDeviceRun(CGeometry* geometry, CSolver** solver_container, CConfig* config);

  /*! \brief Preprocessing on the device: gradients, limiter, flow data, local CFL, vorticity. */
  virtual void DevicePreprocessing(CGeometry* geometry, CSolver** solver_container, CConfig* config);

  /*! \brief The edge loop on the device. The residual and the diagonal are cleared there, the off-diagonal blocks are
   *         overwritten by the edges. One thread. */
  void DeviceUpwindResidual();

  /*! \brief The source term on the device. One thread. */
  void DeviceSourceResidual(const CConfig* config);

  /*! \brief Far field, inlet and outlet: the flux against the ghost state, as BoundaryFluxResidual does. */
  void DeviceGhostBoundary(CGeometry* geometry, CSolver** solver_container, CConfig* config, unsigned short val_marker,
                           turb_gpu::GhostKind kind);

  /*! \brief Copies to the device a solution that the host wrote since the device last read it. One thread when there
   *         is one to copy (only between iterations). */
  void UploadModifiedSolution() const {
    if (!hostSolutionModified) return;
    turbDevice->UploadSolution(nodes->GetSolution().data());
    hostSolutionModified = false;
  }

 private:
  /*! \brief Whether the kernels of the device can run this problem, and if not why (what the kernels do not have). */
  bool DeviceSupported(const CGeometry* geometry, const CConfig* config, std::string& why) const;

  /*! \brief CScalarSolver::ImplicitEuler_Iteration on the device: system, norms, linear solve, update. */
  void DeviceImplicitIteration(CGeometry* geometry, CSolver** solver_container, CConfig* config);
#endif

public:
#ifdef SU2_ENABLE_GEOMETRY_DEVICE
  void SetResidual_DualTime(CGeometry* geometry, CSolver** solver_container, CConfig* config, unsigned short iRKStep,
                            unsigned short iMesh, unsigned short RunTime_EqSystem) override;
  void TimeLevelsModifiedOnHost() override;
  void PreviousSolutionsModifiedOnHost() override;
  void SolutionModifiedOnHost() override;
  void Set_OldSolution() override;

  /*! \brief Brings the gradient of the solution to the host, if the one of the device is newer. */
  void SyncHostGradient() override;
  void LocalCFLModifiedOnHost() override;
  void SetTime_Step(CGeometry* geometry, CSolver** solver_container, CConfig* config, unsigned short iMesh,
                    unsigned long Iteration) override;
  void ImplicitEuler_Iteration(CGeometry* geometry, CSolver** solver_container, CConfig* config) override;

  /*! \brief Arrays of the CFL adaption on the device, see CSolver. */
  bool GetDeviceCFLArraysForWrite(DeviceCFLArrays& arrays) override;

  /*! \brief Brings what the output reads (solution, limiter, residual, ...) to the host, if it is stale. */
  void SyncHostFlowState(const CConfig* config) override;

  /*! \brief Brings the solution and the eddy viscosity to the host (the multigrid restriction), if they are stale. */
  void SyncHostSolution() override;

  const double* GetEddyViscosityDevice() const override {
    return (deviceRun && deviceMuTValid && turbDevice) ? turbDevice->EddyViscosityData() : nullptr;
  }

  /*! \brief CUDA_OFFLOAD_VERBOSE: the bytes of the model that crossed the bus, by kind. */
  void ReportDeviceTransfers(const CConfig* config, unsigned long iter) override;
#endif

  /*!
   * \brief Destructor of the class.
   */
  ~CTurbSolver() override;

  /*!
   * \brief Constructor of the class.
   * \param[in] geometry - Geometrical definition of the problem.
   * \param[in] config - Definition of the particular problem.
   * \param[in] flow_solver - Flow solver the boundary ghost states mirror.
   * \param[in] conservative - Whether the model solves for conservative variables.
   * \param[in] device_edge_loop - See CScalarSolver.
   */
  CTurbSolver(CGeometry* geometry, CConfig *config, const CSolver* flow_solver, bool conservative,
              bool device_edge_loop = false);


  /*!
   * \brief Impose via the residual the Euler wall boundary condition.
   * \param[in] geometry - Geometrical definition of the problem.
   * \param[in] solver_container - Container vector with all the solutions.
   * \param[in] numerics - Description of the numerical method.
   * \param[in] config - Definition of the particular problem.
   * \param[in] val_marker - Surface marker where the boundary condition is applied.
   */
  void BC_TurboRiemann(CGeometry *geometry,
                       CSolver **solver_container,
                       CNumerics *conv_numerics,
                       CNumerics *visc_numerics,
                       CConfig *config,
                       unsigned short val_marker) final;

  /*!
   * \brief Impose via the residual the Euler wall boundary condition.
   * \param[in] geometry - Geometrical definition of the problem.
   * \param[in] solver_container - Container vector with all the solutions.
   * \param[in] numerics - Description of the numerical method.
   * \param[in] config - Definition of the particular problem.
   * \param[in] val_marker - Surface marker where the boundary condition is applied.
   */
  void BC_Giles(CGeometry *geometry,
                CSolver **solver_container,
                CNumerics *conv_numerics,
                CNumerics *visc_numerics,
                CConfig *config,
                unsigned short val_marker) final;

  /*!
   * \brief Load a solution from a restart file.
   * \param[in] geometry - Geometrical definition of the problem.
   * \param[in] solver - Container vector with all of the solvers.
   * \param[in] config - Definition of the particular problem.
   * \param[in] val_iter - Current external iteration number.
   * \param[in] val_update_geo - Flag for updating coords and grid velocity.
   */
  void LoadRestart(CGeometry** geometry, CSolver*** solver, CConfig* config, int val_iter, bool val_update_geo) override;

  /*!
   * \brief Impose fixed values to turbulence quantities.
   * \details Turbulence quantities are set to far-field values in an upstream half-plane
   * in order to keep them from decaying.
   */
  void Impose_Fixed_Values(const CGeometry *geometry, const CConfig *config) final;

  /*!
   * \brief Set custom turbulence variables at the vertex of an inlet.
   * \param[in] iMarker - Marker identifier.
   * \param[in] iVertex - Vertex identifier.
   * \param[in] iDim - Index of the turbulence variable (i.e. k is 0 in SST)
   * \param[in] val_turb_var - Value of the turbulence variable to be used.
   */
  inline void SetInlet_TurbVar(unsigned short val_marker,
                               unsigned long val_vertex,
                               unsigned short val_dim,
                               su2double val_turb_var) final {
    /*--- Since this call can be accessed indirectly using python, do some error
     * checking to prevent segmentation faults ---*/
    if (val_marker >= nMarker)
      SU2_MPI::Error("Out-of-bounds marker index used on inlet.", CURRENT_FUNCTION);
    else if (val_vertex >= nVertex[val_marker])
      SU2_MPI::Error("Out-of-bounds vertex index used on inlet.", CURRENT_FUNCTION);
    else if (val_dim >= nVar)
      SU2_MPI::Error("Out-of-bounds index used for inlet turbulence variable.", CURRENT_FUNCTION);
    else
      Inlet_TurbVars[val_marker][val_vertex][val_dim] = val_turb_var;
  }

  /*!
   * \brief Register additional In- or Outputs for RANS.
   * \param[in] input - Boolean whether In- or Output should be registered.
   * \param[in] config - The particular config.
   * \returns The number of extra variables.
   */
  unsigned long RegisterSolutionExtra(bool input, const CConfig* config) final;

  /*!
   * \brief Compute a suitable under-relaxation parameter to limit the change in the solution variables over
   * a nonlinear iteration for stability.
   * \param[in] allowableRatio - Maximum percentage update in variable per iteration.
   */
  void ComputeUnderRelaxationFactorHelper(CSolver** solver_container, su2double allowableRatio);
};
