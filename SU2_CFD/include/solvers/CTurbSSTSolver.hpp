/*!
 * \file CTurbSSTSolver.hpp
 * \brief Headers of the CTurbSSTSolver class
 * \author A. Campos, F. Palacios, T. Economon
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

#include "CTurbSSTDevice.hpp"
#include "CTurbSolver.hpp"

/*!
 * \class CTurbSSTSolver
 * \brief Main class for defining the turbulence model solver.
 * \ingroup Turbulence_Model
 * \author A. Campos, F. Palacios, T. Economon
 */
class CTurbSSTSolver final : public CTurbSolver {
private:
  su2double constants[11] = {0.0}; /*!< \brief Constants for the model. */
  SST_ParsedOptions sstParsedOptions;

#ifdef SU2_ENABLE_GEOMETRY_DEVICE
  /*!< \brief Kernels and state of the SST model on the device (finest grid), created by the first call of
   * ResidualOnDevice (or of the SU2_GPU_CHECK_TURB check). */
  std::unique_ptr<sst_gpu::CTurbSSTDevice> deviceSST;

  /*!< \brief SU2_GPU_CHECK_TURB: number of checks made, and whether the reason for not checking was printed. */
  unsigned long turbChecks = 0;
  bool turbCheckReported = false;

  /*!
   * \brief Whether the kernels of the device can run this problem, and if not why (what the kernels do not have).
   */
  bool DeviceSupported(const CGeometry* geometry, const CConfig* config, std::string& why) const;

  /*! \brief Creates deviceSST (maps, colours, geometry arrays), once. */
  void InitDeviceSST(const CGeometry* geometry, const CConfig* config);

  /*!
   * \brief Gradients, limiter, vorticity, edge fluxes (and the source if withSource) and time step of the current host
   *        state, evaluated on the device into the device copies of the residual and the matrix.
   * \return False if the problem has no kernels.
   */
  bool ResidualOnDevice(CGeometry* geometry, CSolver** solver_container, CConfig* config, bool withSource);

  /*! \brief SU2_GPU_CHECK_TURB, after the edge loop: the gradients, the limiter, the vorticity, and the edge residual and
   *         matrix blocks of the device against the host ones. */
  void CheckEdgeResidualDevice(CGeometry* geometry, CSolver** solver_container, CConfig* config);

  /*! \brief SU2_GPU_CHECK_TURB, after the source: the residual and diagonal with the source, the source alone, the time
   *         step and Vol/dt. */
  void CheckResidualDevice(CGeometry* geometry, CSolver** solver_container, CConfig* config);

  /*! \brief SU2_GPU_CHECK_TURB, after Postprocessing: the gradient, the blending functions, the cross diffusion and the
   *         eddy viscosity of the device against the host ones. */
  void CheckPostprocessingDevice(CGeometry* geometry, CSolver** solver_container, CConfig* config);

  /*--- CUDA_OFFLOAD= (..., TURBULENCE): the iteration of the model on the device. The device holds the solution, the
   *    old solution, the residual and the matrix, the host copies of the solution and of the eddy viscosity are
   *    brought back only when something reads them (the multigrid restriction, the output), except the solution
   *    rows of the boundary points, which the boundary conditions of the flow read (turbulent kinetic energy). ---*/

  bool deviceRun = false;              /*!< \brief Whether this solver runs its iteration on the device. */
  bool deviceRunInit = false;          /*!< \brief Whether the decision was taken (first Preprocessing). */
  bool hostSolutionStale = false;      /*!< \brief The device solution and eddy viscosity are newer than the host ones. */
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
  std::vector<unsigned long> hostRowPoints; /*!< \brief The boundary points whose solution the host keeps current. */
  std::vector<double> hostRowStage;    /*!< \brief Host staging of their solution rows. */

  /*! \brief Decides, once, whether the iteration runs on the device (CUDA_OFFLOAD= TURBULENCE, finest grid), and
   *         ends the run if the problem is not one the device can solve. One thread. */
  void DecideDeviceRun(CGeometry* geometry, CConfig* config);

  /*! \brief Targets of the assembly: the device residual and matrix of the linear system. */
  ef_device::AssemblyTargets DeviceTargets();

  /*! \brief Creates the device state, uploads the host solution and blending function (first time). One thread. */
  void StartDeviceRun(CGeometry* geometry, CSolver** solver_container, CConfig* config);

  /*! \brief CTurbSSTSolver::Preprocessing on the device: gradients, limiter, flow data, local CFL, vorticity. */
  void DevicePreprocessing(CGeometry* geometry, CSolver** solver_container, CConfig* config);

  /*! \brief CTurbSSTSolver::Postprocessing on the device: gradient of the new solution, blending functions, eddy
   *         viscosity. */
  void DevicePostprocessing(CGeometry* geometry, CConfig* config);

  /*! \brief Far field, inlet and outlet: the flux against the ghost state, as BoundaryFluxResidual does. */
  void DeviceGhostBoundary(CGeometry* geometry, CSolver** solver_container, CConfig* config, unsigned short val_marker,
                           turb_gpu::GhostKind kind);

  /*! \brief The strong boundary condition of the smooth walls. */
  void DeviceWallBoundary(CGeometry* geometry, CSolver** solver_container, CConfig* config, unsigned short val_marker);

  /*! \brief CScalarSolver::ImplicitEuler_Iteration on the device: system, norms, linear solve, update. */
  void DeviceImplicitIteration(CGeometry* geometry, CSolver** solver_container, CConfig* config);

  /*! \brief The solution rows of the boundary points to the host (the boundary conditions of the flow read them). */
  void SyncHostBoundaryRows();

  /*! \brief Copies to the device a solution that the host wrote since the device last read it. One thread when there
   *         is one to copy (only between iterations). */
  void UploadModifiedSolution() const {
    if (!hostSolutionModified) return;
    deviceSST->UploadSolution(nodes->GetSolution().data());
    hostSolutionModified = false;
  }
#endif

  /*!
   * \brief Compute nu tilde from the wall functions.
   * \param[in] geometry - Geometrical definition of the problem.
   * \param[in] solver_container - Container vector with all the solutions.
   * \param[in] conv_numerics - Description of the numerical method.
   * \param[in] visc_numerics - Description of the numerical method.
   * \param[in] config - Definition of the particular problem.
   * \param[in] val_marker - Surface marker where the boundary condition is applied.
   */
  void SetTurbVars_WF(CGeometry *geometry,
                     CSolver **solver_container,
                     const CConfig *config,
                     unsigned short val_marker);

  /*!
   * \brief Compute a suitable under-relaxation parameter to limit the change in the solution variables over
   * a nonlinear iteration for stability.
   * \param[in] config - Definition of the particular problem.
   */
  void ComputeUnderRelaxationFactor(CSolver** solver_container, const CConfig *config) override;

  /*!
   * \brief Resolve the compile-time parameters of CScalarFlux_SST and run one of this solver's
   *        boundaries through the shared boundary flux pass.
   * \param[in] opt - Flags of the boundary, from one of ScalarFluxOptions' named constructors.
   */
  void BoundaryFlux(CGeometry* geometry, CSolver** solver_container, CConfig* config, const ScalarFluxOptions& opt,
                    unsigned short val_marker);

public:
  /*!
   * \brief Constructor.
   * \param[in] geometry - Geometrical definition of the problem.
   * \param[in] config - Definition of the particular problem.
   * \param[in] iMesh - Index of the mesh in multigrid computations.
   */
  CTurbSSTSolver(CGeometry *geometry, CConfig *config, const CSolver* flow_solver, unsigned short iMesh);

  /*!
   * \brief Destructor of the class.
   */
  ~CTurbSSTSolver() = default;

#ifdef SU2_ENABLE_GEOMETRY_DEVICE
  /*--- CUDA_OFFLOAD= (..., TURBULENCE): the steps of the iteration that differ from the CPU solver. ---*/
  void Set_OldSolution() override;
  void SetResidual_DualTime(CGeometry* geometry, CSolver** solver_container, CConfig* config, unsigned short iRKStep,
                            unsigned short iMesh, unsigned short RunTime_EqSystem) override;
  void TimeLevelsModifiedOnHost() override;
  void PreviousSolutionsModifiedOnHost() override;
  void SolutionModifiedOnHost() override;

  /*! \brief Brings the gradient of the solution to the host, if the one of the device is newer. */
  void SyncHostGradient() override;
  void LocalCFLModifiedOnHost() override;
  void SetTime_Step(CGeometry* geometry, CSolver** solver_container, CConfig* config, unsigned short iMesh,
                    unsigned long Iteration) override;
  void ImplicitEuler_Iteration(CGeometry* geometry, CSolver** solver_container, CConfig* config) override;

  /*! \brief Arrays of the CFL adaption on the device, see CSolver. */
  bool GetDeviceCFLArraysForWrite(DeviceCFLArrays& arrays) override;

  /*! \brief Brings the solution, the eddy viscosity (and the vorticity and strain rate of the flow) to the host. */
  void SyncHostFlowState(const CConfig* config) override;

  /*! \brief Brings the solution and the eddy viscosity to the host (the multigrid restriction), if they are stale. */
  void SyncHostSolution() override;

  const double* GetEddyViscosityDevice() const override {
    return (deviceRun && deviceMuTValid && deviceSST) ? deviceSST->EddyViscosityData() : nullptr;
  }

  /*! \brief The turbulent kinetic energy is the first of the two variables of the solution on the device. */
  const double* GetKineticEnergyDevice(size_t& stride) const override {
    stride = 2;
    if (!(deviceRun && deviceMuTValid && deviceSST)) return nullptr;
    /*--- The flow reads k before the preprocessing of this solver. ---*/
    UploadModifiedSolution();
    return deviceSST->Solution();
  }

  /*! \brief CUDA_OFFLOAD_VERBOSE: the bytes of the model that crossed the bus in this iteration, by kind. */
  void ReportDeviceTransfers(const CConfig* config, unsigned long iter) override;
#endif

  /*!
   * \brief Restart residual and compute gradients.
   * \param[in] geometry - Geometrical definition of the problem.
   * \param[in] solver_container - Container vector with all the solutions.
   * \param[in] config - Definition of the particular problem.
   * \param[in] iMesh - Index of the mesh in multigrid computations.
   * \param[in] iRKStep - Current step of the Runge-Kutta iteration.
   * \param[in] RunTime_EqSystem - System of equations which is going to be solved.
   * \param[in] Output - boolean to determine whether to print output.
   */
  void Preprocessing(CGeometry *geometry,
                     CSolver **solver_container,
                     CConfig *config,
                     unsigned short iMesh,
                     unsigned short iRKStep,
                     unsigned short RunTime_EqSystem,
                     bool Output) override;

  /*!
   * \brief Computes the eddy viscosity.
   * \param[in] geometry - Geometrical definition of the problem.
   * \param[in] solver_container - Container vector with all the solutions.
   * \param[in] config - Definition of the particular problem.
   * \param[in] iMesh - Index of the mesh in multigrid computations.
   */
  void Postprocessing(CGeometry *geometry,
                      CSolver **solver_container,
                      CConfig *config,
                      unsigned short iMesh) override;

  /*!
   * \brief Compute the spatial integration using the CScalarFlux_SST edge kernel, which computes
   *        and writes both the convective and the diffusive term of every edge.
   * \param[in] geometry - Geometrical definition of the problem.
   * \param[in] solver_container - Container vector with all the solutions.
   * \param[in] numerics_container - Unused, kept only for the boundary conditions.
   * \param[in] config - Definition of the particular problem.
   * \param[in] iMesh - Index of the mesh in multigrid computations.
   */
  void Upwind_Residual(CGeometry* geometry, CSolver** solver_container, CNumerics** numerics_container,
                       CConfig* config, unsigned short iMesh) override;

  /*!
   * \brief Source term computation.
   * \param[in] geometry - Geometrical definition of the problem.
   * \param[in] solver_container - Container vector with all the solutions.
   * \param[in] numerics_container - Description of the numerical method.
   * \param[in] config - Definition of the particular problem.
   * \param[in] iMesh - Index of the mesh in multigrid computations.
   */
  void Source_Residual(CGeometry *geometry,
                       CSolver **solver_container,
                       CNumerics **numerics_container,
                       CConfig *config,
                       unsigned short iMesh) override;

  /*!
   * \brief Source term computation.
   * \param[in] geometry - Geometrical definition of the problem.
   * \param[in] solver_container - Container vector with all the solutions.
   * \param[in] numerics - Description of the numerical method.
   * \param[in] config - Definition of the particular problem.
   * \param[in] iMesh - Index of the mesh in multigrid computations.
   */
  void Source_Template(CGeometry *geometry,
                       CSolver **solver_container,
                       CNumerics *numerics,
                       CConfig *config,
                       unsigned short iMesh) override;

  /*!
   * \brief Impose the Navier-Stokes wall boundary condition.
   * \param[in] geometry - Geometrical definition of the problem.
   * \param[in] solver_container - Container vector with all the solutions.
   * \param[in] conv_numerics - Description of the numerical method.
   * \param[in] visc_numerics - Description of the numerical method.
   * \param[in] config - Definition of the particular problem.
   * \param[in] val_marker - Surface marker where the boundary condition is applied.
   */
  void BC_HeatFlux_Wall(CGeometry *geometry,
                        CSolver **solver_container,
                        CNumerics *conv_numerics,
                        CNumerics *visc_numerics,
                        CConfig *config,
                        unsigned short val_marker) override;
  /*!
   * \brief Impose the Navier-Stokes wall boundary condition.
   * \param[in] geometry - Geometrical definition of the problem.
   * \param[in] solver_container - Container vector with all the solutions.
   * \param[in] conv_numerics - Description of the numerical method.
   * \param[in] visc_numerics - Description of the numerical method.
   * \param[in] config - Definition of the particular problem.
   * \param[in] val_marker - Surface marker where the boundary condition is applied.
   */
  void BC_Isothermal_Wall(CGeometry *geometry,
                          CSolver **solver_container,
                          CNumerics *conv_numerics,
                          CNumerics *visc_numerics,
                          CConfig *config,
                          unsigned short val_marker) override;

  /*!
   * \brief Impose the inlet boundary condition.
   * \param[in] geometry - Geometrical definition of the problem.
   * \param[in] solver_container - Container vector with all the solutions.
   * \param[in] conv_numerics - Description of the numerical method.
   * \param[in] visc_numerics - Description of the numerical method.
   * \param[in] config - Definition of the particular problem.
   * \param[in] val_marker - Surface marker where the boundary condition is applied.
   */
  void BC_Inlet(CGeometry *geometry,
                CSolver **solver_container,
                CNumerics *conv_numerics,
                CNumerics *visc_numerics,
                CConfig *config,
                unsigned short val_marker) override;

  /*!
   * \brief Impose the inlet boundary condition.
   * \param[in] geometry - Geometrical definition of the problem.
   * \param[in] solver_container - Container vector with all the solutions.
   * \param[in] conv_numerics - Description of the numerical method.
   * \param[in] visc_numerics - Description of the numerical method.
   * \param[in] config - Definition of the particular problem.
   * \param[in] val_marker - Surface marker where the boundary condition is applied.
   */
  void BC_Inlet_Turbo(CGeometry *geometry,
                      CSolver **solver_container,
                      CNumerics *conv_numerics,
                      CNumerics *visc_numerics,
                      CConfig *config,
                      unsigned short val_marker) override;

  /*!
   * \brief Impose the inlet boundary condition.
   * \param[in] geometry - Geometrical definition of the problem.
   * \param[in] solver_container - Container vector with all the solutions.
   * \param[in] conv_numerics - Description of the numerical method.
   * \param[in] visc_numerics - Description of the numerical method.
   * \param[in] config - Definition of the particular problem.
   * \param[in] val_marker - Surface marker where the boundary condition is applied.
   */
  void BC_Inlet_MixingPlane(CGeometry *geometry,
                            CSolver **solver_container,
                            CNumerics *conv_numerics,
                            CNumerics *visc_numerics,
                            CConfig *config,
                            unsigned short val_marker) override;
  /*!
   * \brief Impose the outlet boundary condition.
   * \param[in] geometry - Geometrical definition of the problem.
   * \param[in] solver_container - Container vector with all the solutions.
   * \param[in] conv_numerics - Description of the numerical method.
   * \param[in] visc_numerics - Description of the numerical method.
   * \param[in] config - Definition of the particular problem.
   * \param[in] val_marker - Surface marker where the boundary condition is applied.
   */
  void BC_Outlet(CGeometry *geometry,
                 CSolver **solver_container,
                 CNumerics *conv_numerics,
                 CNumerics *visc_numerics,
                 CConfig *config,
                 unsigned short val_marker) override;

  /*!
   * \brief Impose the far-field boundary condition, via the CScalarFlux_SST edge kernel.
   * \param[in] geometry - Geometrical definition of the problem.
   * \param[in] solver_container - Container vector with all the solutions.
   * \param[in] conv_numerics - Unused, kept only for the boundary condition dispatch.
   * \param[in] visc_numerics - Unused, kept only for the boundary condition dispatch.
   * \param[in] config - Definition of the particular problem.
   * \param[in] val_marker - Surface marker where the boundary condition is applied.
   */
  void BC_Far_Field(CGeometry *geometry,
                    CSolver **solver_container,
                    CNumerics *conv_numerics,
                    CNumerics *visc_numerics,
                    CConfig *config,
                    unsigned short val_marker) override;

  /*!
   * \brief Impose the fluid interface (sliding mesh) boundary condition, via the CScalarFlux_SST
   *        edge kernel. The convective term is a per-donor weighted average, computed in the same
   *        pass that fills the ghost row of each donor; the diffusive term is computed once per
   *        vertex, after the donor loop, from the ghost state the last donor left behind.
   * \param[in] geometry - Geometrical definition of the problem.
   * \param[in] solver_container - Container vector with all the solutions.
   * \param[in] conv_numerics - Unused, kept only for the boundary condition dispatch.
   * \param[in] visc_numerics - Unused, kept only for the boundary condition dispatch.
   * \param[in] config - Definition of the particular problem.
   */
  void BC_Fluid_Interface(CGeometry *geometry, CSolver **solver_container, CNumerics *conv_numerics,
                          CNumerics *visc_numerics, CConfig *config) override;

  /*!
   * \brief Get the constants for the SST model.
   * \return A pointer to an array containing a set of constants
   */
  inline const su2double* GetConstants() const override { return constants; }

  /*!
   * \brief Store of a set of provided inlet profile values at a vertex.
   * \param[in] val_inlet - vector containing the inlet values for the current vertex.
   * \param[in] iMarker - Surface marker where the coefficient is computed.
   * \param[in] iVertex - Vertex of the marker <i>iMarker</i> where the inlet is being set.
   */
  void SetInletAtVertex(const su2double *val_inlet,
                        unsigned short iMarker,
                        unsigned long iVertex) override;

  /*!
   * \brief Get the set of values imposed at an inlet.
   * \param[in] iMarker - Index of the surface marker.
   * \param[in] iVertex - Vertex of the marker <i>iMarker</i> where the inlet is being set.
   * \param[in] geometry - Geometrical definition of the problem.
   * \param[in,out] val_inlet - vector returning the inlet values for the current vertex.
   * \return Value of the face area at the vertex.
   */
  su2double GetInletAtVertex(unsigned short iMarker, unsigned long iVertex,
                             const CGeometry* geometry, su2double* val_inlet) const override;

  /*!
   * \brief Set a uniform inlet profile
   *
   * The values at the inlet are set to match the values specified for
   * inlets in the configuration file.
   *
   * \param[in] config - Definition of the particular problem.
   * \param[in] iMarker - Surface marker where the coefficient is computed.
   */
  void SetUniformInlet(const CConfig* config, unsigned short iMarker) override;

  /*!
   * \brief Get the value of the turbulent kinetic energy.
   * \return Value of the turbulent kinetic energy.
   */
  inline su2double GetTke_Inf(void) const override { return Solution_Inf[0]; }

  /*!
   * \brief Get the value of the turbulent frequency.
   * \return Value of the turbulent frequency.
   */
  inline su2double GetOmega_Inf(void) const override { return Solution_Inf[1]; }

};
