/*!
 * \file CTurbSASolver.hpp
 * \brief Headers of the CTurbSASolver class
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

#include "CTurbSADevice.hpp"
#include "CTurbSolver.hpp"

/*!
 * \class CTurbSASolver
 * \brief Main class for defining the turbulence model solver.
 * \ingroup Turbulence_Model
 * \author A. Bueno.
 */

class CTurbSASolver final : public CTurbSolver {
private:

  su2double nu_tilde_Engine[4] = {0.0};
  su2double nu_tilde_ActDisk[4] = {0.0};

#ifdef SU2_ENABLE_GEOMETRY_DEVICE
  /*!< \brief Kernels and state of the SA model on the device (finest grid), created by the first call of
   * ResidualOnDevice (or of the SU2_GPU_CHECK_TURB check). The arrays of the host that it mirrors are not page-locked,
   * so there is no order of destruction to respect. */
  std::unique_ptr<sa_gpu::CTurbSADevice> deviceSA;

  /*!< \brief SU2_GPU_CHECK_TURB: number of checks made, and whether the reason for not checking was printed. */
  unsigned long turbChecks = 0;
  bool turbCheckReported = false;

  /*!< \brief Milliseconds of the gradient and of the limiter of the last ResidualOnDevice (SU2_GPU_TURB_TIMING). */
  double deviceStageMs[2] = {0.0, 0.0};

  /*!
   * \brief Whether the kernels of the device can run this problem, and if not why (what the kernels do not have).
   */
  bool DeviceSupported(const CGeometry* geometry, const CConfig* config, std::string& why) const;

  /*! \brief Creates deviceSA (maps, colours, geometry arrays), once. */
  void InitDeviceSA(const CGeometry* geometry, const CConfig* config);

  /*!
   * \brief The data of the flow that the kernels read, as views of device arrays: the mirrors that the flow solver
   *        keeps (primitives, gradients, limiters) if it has them, a copy of the host arrays otherwise.
   */
  sa_gpu::FlowInputs MakeDeviceFlowInputs(CSolver* flowSolver, const CConfig* config, const sf::ScalarFluxParams& params,
                                          bool requireDevice = false);

  /*--- CUDA_OFFLOAD= (..., TURBULENCE): the iteration of the model on the device. The device holds the solution, the
   *    old solution, the residual and the matrix, the host copies of the solution and of the eddy viscosity are
   *    brought back only when something reads them (the multigrid restriction, the output). ---*/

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
  sa_gpu::FlowInputs deviceFlow;       /*!< \brief Flow data of the iteration that is running (device views). */
  sa_gpu::EdgeInputs deviceEdge;       /*!< \brief Constants of the interior edge flux of the iteration. */
  std::vector<long> deviceGhostSlot;   /*!< \brief Per marker: its ghost marker of the device (-1 if none). */
  std::vector<long> deviceWallSlot;    /*!< \brief Per marker: its wall marker of the device (-1 if none). */
  std::vector<std::vector<unsigned long>> deviceGhostVertex; /*!< \brief Per marker: the vertices that contribute. */
  std::vector<double> ghostPrimStage, ghostSolStage; /*!< \brief Host staging of the ghost states. */
  std::vector<size_t> reportedKindUp, reportedKindDown; /*!< \brief Totals at the last report, by kind. */

  /*! \brief Decides, once, whether the iteration runs on the device (CUDA_OFFLOAD= TURBULENCE, finest grid), and
   *         ends the run if the problem is not one the device can solve. One thread. */
  void DecideDeviceRun(CGeometry* geometry, CConfig* config);

  /*! \brief Targets of the assembly: the device residual and matrix of the linear system. */
  ef_device::AssemblyTargets DeviceTargets();

  /*! \brief Creates the device state, uploads the host solution (first time). One thread. */
  void StartDeviceRun(CGeometry* geometry, CSolver** solver_container, CConfig* config);

  /*! \brief CTurbSASolver::Preprocessing on the device: gradients, limiter, flow data, local CFL, vorticity. */
  void DevicePreprocessing(CGeometry* geometry, CSolver** solver_container, CConfig* config);

  /*! \brief Hybrid RANS/LES with the model on the host and the flow state on the device: the length scale and LES mode
   *         of the flow nodes (output), before the new length scale replaces those of the model. */
  void ProvideDESToFlowNodes(CSolver** solver_container);

  /*! \brief Far field, inlet and outlet: the flux against the ghost state, as BoundaryFluxResidual does. */
  void DeviceGhostBoundary(CGeometry* geometry, CSolver** solver_container, CConfig* config, unsigned short val_marker,
                           sa_gpu::GhostKind kind);

  /*! \brief The strong boundary condition of the smooth walls. */
  void DeviceWallBoundary(CGeometry* geometry, CConfig* config, unsigned short val_marker);

  /*! \brief CScalarSolver::ImplicitEuler_Iteration on the device: system, norms, linear solve, update. */
  void DeviceImplicitIteration(CGeometry* geometry, CSolver** solver_container, CConfig* config);
#endif

  /*!
   * \brief A virtual member.
   * \param[in] solver - Solver container
   * \param[in] geometry - Geometrical definition.
   * \param[in] config - Definition of the particular problem.
   */
  void SetDES_LengthScale(CSolver** solver,
                          CGeometry *geometry,
                          CConfig *config);

  /*!
   * \brief Mark the points that are located inside the box where the Stochastic Backscatter Model is active.
   * \param[in] config - Definition of the particular problem.
   * \param[in] geometry - Geometrical definition.
   */
  void SetBackscatterInBox(CConfig *config, CGeometry* geometry);

  /*!
   * \brief Update the source terms of the stochastic equations (Stochastic Backscatter Model).
   * \param[in] config - Definition of the particular problem.
   * \param[in] geometry - Geometrical definition.
   */
  void SetLangevinSourceTerms(CConfig *config, CGeometry* geometry);

  /*!
   * \brief Apply Laplacian smoothing to the source terms in Langevin equations (Stochastic Backscatter Model).
   * \param[in] config - Definition of the particular problem.
   * \param[in] geometry - Geometrical definition.
   */
  void SmoothLangevinSourceTerms(CConfig* config, CGeometry* geometry);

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
  void ComputeUnderRelaxationFactor(CSolver** solver_container, const CConfig *config) final;

  /*!
   * \brief Resolve the compile-time parameters of CScalarFlux_SA and run one of this solver's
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
   * \param[in] FluidModel
   */
  CTurbSASolver(CGeometry *geometry, CConfig *config, const CSolver* flow_solver, unsigned short iMesh,
                CFluidModel* FluidModel);

  /*!
   * \brief Destructor of the class.
   */
  ~CTurbSASolver() = default;

#ifdef SU2_ENABLE_GEOMETRY_DEVICE
  /*!
   * \brief The residual and the Jacobian of the SA equation on the device: the gradient of nu tilde and its limiter,
   *        vorticity and strain rate, the edge fluxes, the source, and the time step, with the same inputs and in the
   *        same order as the preprocessing and the residual evaluation of the CPU. The device residual and matrix of the
   *        linear system (LinSysRes, Jacobian) hold the result, the host ones are not touched. This is what the
   *        device solver will call every iteration (CUDA_OFFLOAD= TURBULENCE, step 3.3): the iteration does not call it
   *        yet, it is used by the SU2_GPU_CHECK_TURB debug comparison and the unit tests.
   * \param[in] geometry - Finest grid.
   * \param[in] solver_container - Solvers (the flow solver provides the primitives and their gradients).
   * \param[in] config - Definition of the problem (the options of the turbulence model are the global parameters
   *            of the SA system, see CConfig::SetGlobalParam).
   * \param[in] uploadSolution - Copy the host solution to the device first (the device solution is the master once it
   *            is updated on the device).
   * \return False, without doing anything, if the problem is not supported or the system has no device arrays.
   */
  bool ResidualOnDevice(CGeometry* geometry, CSolver** solver_container, CConfig* config, bool uploadSolution = true);

  /*!
   * \brief SU2_GPU_CHECK_TURB: after the CPU edge loop and source, runs ResidualOnDevice on the same state and compares
   *        everything with the host (vorticity and strain rate, the gradient and limiter of nu tilde, the residual, every
   *        block of the matrix, the time step), printing the largest differences. One thread, collective.
   */
  void CheckResidualDevice(CGeometry* geometry, CSolver** solver_container, CConfig* config);

  /*!
   * \brief SU2_GPU_CHECK_TURB: the eddy viscosity of the device against the host one, after Postprocessing.
   */
  void CheckEddyViscosityDevice(CGeometry* geometry, CSolver** solver_container, CConfig* config);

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
    return (deviceRun && deviceMuTValid && deviceSA) ? deviceSA->EddyViscosityData() : nullptr;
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
   * \brief A virtual member.
   * \param[in] geometry - Geometrical definition of the problem.
   * \param[in] solver_container - Container vector with all the solutions.
   * \param[in] config - Definition of the particular problem.
   */
  void Postprocessing(CGeometry *geometry,
                      CSolver **solver_container,
                      CConfig *config,
                      unsigned short iMesh) override;

  /*!
   * \brief Compute the spatial integration using the CScalarFlux_SA edge kernel, which computes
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
   * \brief Impose the Far Field boundary condition, via the CScalarFlux_SA edge kernel.
   * \param[in] geometry - Geometrical definition of the problem.
   * \param[in] solver_container - Container vector with all the solutions.
   * \param[in] conv_numerics - Unused, kept only for the boundary condition dispatch.
   * \param[in] visc_numerics - Unused, kept only for the boundary condition dispatch.
   * \param[in] config - Definition of the particular problem.
   * \param[in] val_marker - Surface marker where the boundary condition is applied.
   */
  void BC_Far_Field(CGeometry *geometry, CSolver **solver_container, CNumerics *conv_numerics,
                    CNumerics *visc_numerics, CConfig *config, unsigned short val_marker) override;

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
   * \brief Impose the engine inflow boundary condition.
   * \param[in] geometry - Geometrical definition of the problem.
   * \param[in] solver_container - Container vector with all the solutions.
   * \param[in] conv_numerics - Description of the numerical method.
   * \param[in] visc_numerics - Description of the numerical method.
   * \param[in] config - Definition of the particular problem.
   * \param[in] val_marker - Surface marker where the boundary condition is applied.
   */
  void BC_Engine_Inflow(CGeometry *geometry,
                        CSolver **solver_container,
                        CNumerics *conv_numerics,
                        CNumerics *visc_numerics,
                        CConfig *config,
                        unsigned short val_marker) override;

  /*!
   * \brief Impose the engine exhaust boundary condition.
   * \param[in] geometry - Geometrical definition of the problem.
   * \param[in] solver_container - Container vector with all the solutions.
   * \param[in] conv_numerics - Description of the numerical method.
   * \param[in] visc_numerics - Description of the numerical method.
   * \param[in] config - Definition of the particular problem.
   * \param[in] val_marker - Surface marker where the boundary condition is applied.
   */
  void BC_Engine_Exhaust(CGeometry *geometry,
                         CSolver **solver_container,
                         CNumerics *conv_numerics,
                         CNumerics *visc_numerics,
                         CConfig *config,
                         unsigned short val_marker) override;

  /*!
   * \brief Impose an actuator disk inlet boundary condition.
   * \param[in] geometry - Geometrical definition of the problem.
   * \param[in] solver_container - Container vector with all the solutions.
   * \param[in] conv_numerics - Description of the numerical method.
   * \param[in] visc_numerics - Description of the numerical method.
   * \param[in] config - Definition of the particular problem.
   * \param[in] val_marker - Surface marker where the boundary condition is applied.
   */
  void BC_ActDisk_Inlet(CGeometry *geometry,
                        CSolver **solver_container,
                        CNumerics *conv_numerics,
                        CNumerics *visc_numerics,
                        CConfig *config,
                        unsigned short val_marker) override;

  /*!
   * \brief Impose an actuator disk outlet boundary condition.
   * \param[in] geometry - Geometrical definition of the problem.
   * \param[in] solver_container - Container vector with all the solutions.
   * \param[in] conv_numerics - Description of the numerical method.
   * \param[in] visc_numerics - Description of the numerical method.
   * \param[in] config - Definition of the particular problem.
   * \param[in] val_marker - Surface marker where the boundary condition is applied.
   */
  void BC_ActDisk_Outlet(CGeometry *geometry,
                        CSolver **solver_container,
                        CNumerics *conv_numerics,
                        CNumerics *visc_numerics,
                        CConfig *config,
                        unsigned short val_marker) override;

  /*!
   * \brief Impose an actuator disk inlet boundary condition.
   * \param[in] geometry - Geometrical definition of the problem.
   * \param[in] solver_container - Container vector with all the solutions.
   * \param[in] conv_numerics - Description of the numerical method.
   * \param[in] visc_numerics - Description of the numerical method.
   * \param[in] config - Definition of the particular problem.
   * \param[in] val_marker - Surface marker where the boundary condition is applied.
   * \param[in] val_inlet_surface - Boolean for whether val_marker is an inlet
   */
  void BC_ActDisk(CGeometry *geometry,
                  CSolver **solver_container,
                  CNumerics *conv_numerics,
                  CNumerics *visc_numerics,
                  CConfig *config,
                  unsigned short val_marker,
                  bool val_inlet_surface) override;

  /*!
   * \brief Impose the fluid interface (sliding mesh) boundary condition, via the CScalarFlux_SA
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
   * \brief Get the value of nu tilde at the far-field.
   * \return Value of nu tilde at the far-field.
   */
  inline su2double GetNuTilde_Inf(void) const override { return Solution_Inf[0]; }

};
