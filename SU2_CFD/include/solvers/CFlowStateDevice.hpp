/*!
 * \file CFlowStateDevice.hpp
 * \brief Device kernels for the flow state of the finest grid of the flow solvers (CUDA_OFFLOAD= FLUXES): the
 *        primitive variables, the local time step, the spectral radius, pressure sensor and undivided Laplacian of
 *        the JST scheme, the diagonal of the implicit system and its right hand side with its residual norms, the
 *        update of the solution, and the adaption of the local CFL numbers (CFL_ADAPT= YES).
 * \details Every kernel does what the CPU code of CEulerVariable/CNSVariable::SetPrimVar,
 *          CFVMFlowSolverBase::SetTime_Step_impl, SetMax_Eigenvalue_impl, SetCentered_Dissipation_Sensor_impl,
 *          CEulerSolver::SetUndivided_Laplacian, PrepareImplicitIteration_impl and
 *          CEulerSolver::ComputeUnderRelaxationFactor + CompleteImplicitIteration do, in the same order of the
 *          operations for every point (the sums over the neighbors of a point follow the order of its adjacency).
 *          With Setup::incompressible the same object serves the density-based incompressible solver
 *          (CIncEulerSolver / CIncNSSolver, kernels in CFlowStateIncDevice.cu): the primitives are those of
 *          CIncEulerVariable/CIncNSVariable::SetPrimVar (nDim + 10 columns), the diagonal of the implicit system
 *          and the explicit update use the preconditioner of CIncEulerSolver::SetPreconditioner, there is no
 *          under-relaxation, and there are the artificial compressibility parameter, the pressure range and the
 *          body force and Boussinesq sources. The solution has nDim + 2 variables in both regimes.
 *          The reductions (norms, min/max of the time step) use a fixed partition of the points and a fixed order of
 *          combination, so they give the same result in every run.
 *          The class owns the device arrays that have no host counterpart (spectral radius, sensor, Laplacian, time
 *          step, under-relaxation, ...) and the staging buffers (page-locked) of the rows that are exchanged with the
 *          host. The arrays of the solution and the primitives are given by the caller (device mirrors).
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
#include "../../../Common/include/option_structure.hpp"
#include "CFLAdaptRule.hpp"

namespace flow_gpu {

/*!
 * \brief The fluid model of the finest grid as data: an ideal gas (CIdealGas) with the viscosity and conductivity
 *        models that are used by the compressible Navier-Stokes solvers. Filled by the host from the configuration,
 *        with the same values that CFluidModel::MakeLaminarViscosityModel and MakeThermalConductivityModel read.
 */
struct FluidParams {
  double gamma = 1.4;        /*!< \brief Ratio of specific heats of the CIdealGas. */
  double gasConstant = 287.0;/*!< \brief Gas constant (non-dimensional). */

  enum Viscosity { NO_VISCOSITY = 0, CONSTANT_VISCOSITY, SUTHERLAND };
  int viscosity = NO_VISCOSITY;
  double muConstant = 0.0;   /*!< \brief Constant viscosity. */
  double muRef = 0.0;        /*!< \brief Sutherland: reference viscosity, ... */
  double tRef = 1.0;         /*!< \brief ... reference temperature, ... */
  double sRef = 0.0;         /*!< \brief ... and Sutherland constant. */

  /*--- The "RANS" variants of the models of the CPU add the eddy viscosity of the fluid model (CFluidModel::Mu_Turb,
   *    which the flow solver never sets: zero), keeping the arithmetic of the CPU means evaluating them as well. ---*/
  enum Conductivity { NO_CONDUCTIVITY = 0, CONSTANT_PRANDTL, CONSTANT_PRANDTL_RANS, CONSTANT_CONDUCTIVITY,
                      CONSTANT_CONDUCTIVITY_RANS };
  int conductivity = NO_CONDUCTIVITY;
  double prandtlLam = 0.72, prandtlTurb = 0.9, ktConstant = 0.0;
};

/*!
 * \brief The fluid model of the incompressible solver as data: CConstantDensity (also with Boussinesq),
 *        CIncIdealGas or CIncIdealGasPolynomial with their viscosity and conductivity models (non-dimensional values,
 *        those that the constructors of the CPU classes receive).
 */
struct IncFluidParams {
  static constexpr int N_POLY = 5; /*!< \brief Number of polynomial coefficients (N_POLY_COEFFS). */

  enum Model { CONSTANT_DENSITY = 0, IDEAL_GAS, IDEAL_GAS_POLYNOMIAL };
  int model = CONSTANT_DENSITY;
  double density = 1.0;     /*!< \brief Constant density. */
  double cp = 1.0;          /*!< \brief Specific heat (not for the polynomial model). */
  double stdRefTemp = 0.0;  /*!< \brief Temperature of zero enthalpy. */
  double gasConstant = 1.0; /*!< \brief Ideal gases. */
  double pressure = 1.0;    /*!< \brief Ideal gases: the thermodynamic (operating) pressure. */
  double cpCoeffs[N_POLY] = {};
  double temperatureMin = 0.0;    /*!< \brief TEMPERATURE_LIMITS, outside of them the state is not physical. ... */
  double temperatureMax = 5000.0; /*!< \brief ... The minimum also bounds the Newton iterations (polynomial). */

  enum Viscosity { NO_VISCOSITY = 0, CONSTANT_VISCOSITY, SUTHERLAND, POLYNOMIAL_VISCOSITY };
  int viscosity = NO_VISCOSITY;
  double muConstant = 0.0, muRef = 0.0, tRef = 1.0, sRef = 0.0;
  double muCoeffs[N_POLY] = {};

  /*--- The "RANS" variants add cp * muT / Pr_t of the point, as CIncNSVariable::SetPrimVar gives the eddy viscosity
   *    to the fluid model before the conductivity is evaluated. ---*/
  enum Conductivity { NO_CONDUCTIVITY = 0, CONSTANT_CONDUCTIVITY, CONSTANT_CONDUCTIVITY_RANS, CONSTANT_PRANDTL,
                      CONSTANT_PRANDTL_RANS, POLYNOMIAL_CONDUCTIVITY, POLYNOMIAL_CONDUCTIVITY_RANS };
  int conductivity = NO_CONDUCTIVITY;
  double prandtlLam = 0.72, prandtlTurb = 0.9, ktConstant = 0.0;
  double ktCoeffs[N_POLY] = {};
};

/*!
 * \brief What the kernels of the incompressible regime need besides Setup.
 */
struct IncSetup {
  IncFluidParams fluid;
  bool energy = false;          /*!< \brief CConfig::GetEnergy_Equation. */
  bool variableDensity = false; /*!< \brief CConfig::GetVariable_Density_Model. */
  /*--- Sources (AddSourceResidual). ---*/
  bool bodyForce = false, boussinesq = false;
  double bodyForceVector[3] = {0.0, 0.0, 0.0};
  double forceRef = 1.0;              /*!< \brief CConfig::GetForce_Ref. */
  double densityFreeStream = 1.0;     /*!< \brief CConfig::GetDensity_FreeStreamND. */
  double temperatureFreeStream = 0.0; /*!< \brief CConfig::GetTemperature_FreeStreamND. */
  double thermalExpansion = 0.0;      /*!< \brief CConfig::GetThermal_Expansion_CoeffND. */
};

/*!
 * \brief What the kernels need to know of the problem.
 */
struct Setup {
  size_t nDim = 3;                /*!< \brief 2 or 3, the number of variables is nDim + 2, of primitives nDim + 9
                                              (compressible)
                                              or nDim + 10 (incompressible). */
  bool incompressible = false;    /*!< \brief Which regime; "fluid", "gamma", "prandtlTurb" and "maxUpdateFraction" are
                                              compressible only, "inc" incompressible only. */
  IncSetup inc;
  bool viscous = false;           /*!< \brief Navier-Stokes or RANS. */
  bool turbulent = false;         /*!< \brief The eddy viscosity of a turbulence model is an input of the primitives. */
  bool kineticEnergy = false;     /*!< \brief The turbulent kinetic energy is an input of the primitives (SST). */
  FluidParams fluid;
  double gamma = 1.4;             /*!< \brief CEulerSolver::Gamma, used by the viscous spectral radius. */
  double prandtlTurb = 0.9;       /*!< \brief CEulerSolver::Prandtl_Turb, used by the viscous spectral radius. */
  double maxDeltaTime = 1.0e30;   /*!< \brief CConfig::GetMax_DeltaTime. */
  double maxUpdateFraction = 0.2; /*!< \brief CConfig::GetMaxUpdateFractionFlow. */
};

/*! \brief Whether a boundary condition of this kind adds to the spectral radius of its points (the time step and the
 *         JST eigenvalue skip the markers of these kinds, as on the CPU). */
inline bool MarkerContributesToSpectralRadius(unsigned short kindBC) {
  return kindBC != INTERNAL_BOUNDARY && kindBC != SYMMETRY_PLANE && kindBC != EULER_WALL &&
         kindBC != NEARFIELD_BOUNDARY && kindBC != PERIODIC_BOUNDARY;
}

/*! \brief Min and max of the local time step before the cap of CConfig::GetMax_DeltaTime (of the domain points). */
struct TimeStepRange {
  double min = 1.0e30, max = 0.0;
};

/*! \brief Min and max of the pressure of all the points (of this rank), incompressible. */
struct PressureRange {
  double min = 1.0e300, max = -1.0e300;
};

/*! \brief Min, max and sum of the adapted local CFL numbers of the domain points (of this rank). */
struct CFLRange {
  double min = 1.0e30, max = 0.0, sum = 0.0;
};

/*! \brief Residual norms of the domain points of the right hand side of the system: per variable the sum of the
 *         squares, the maximum of the absolute value and the point where it is (the first one in case of a tie). */
struct ResidualNorms {
  std::vector<double> sumSquares, maximum;
  std::vector<unsigned long> point;
};

/*! \brief Bytes copied between the host and the device by the object, by kind. */
struct TransferCounters {
  size_t stateRowsDown = 0;     /*!< \brief Rows of the solution and primitives of the points of the boundary conditions. */
  size_t oldRowsUp = 0;         /*!< \brief Rows of the old solution of the projected points, back to the device. */
  size_t residualRowsDown = 0;  /*!< \brief Rows of the residual of the boundary points, brought to the host. */
  size_t residualRowsUp = 0;    /*!< \brief Rows of the residual of the boundary points, back to the device. */
  size_t turbulenceUp = 0;      /*!< \brief Eddy viscosity and turbulent kinetic energy (and, for the CFL adaption,
                                            under-relaxation) of a turbulence model of the host. */
  size_t cflUp = 0;             /*!< \brief Local CFL numbers (only when they changed). */
  size_t cflDown = 0;           /*!< \brief Local CFL numbers that the CFL adaption changed on the device. */
  size_t scalarsDown = 0;       /*!< \brief Partial results of the reductions, counters. */
  size_t timeStepDown = 0;      /*!< \brief The time step of the points, for the solvers that read it on the host. */
  size_t gradientRowsDown = 0;  /*!< \brief Rows of the gradient of the boundary points (with the turbulence model on
                                            the device, the host reads the gradient only there). */
};

/*!
 * \class CFlowStateDevice
 * \brief See the description of the file. One object per finest grid and rank. Not thread safe: call from one thread.
 */
class CFlowStateDevice {
 public:
  struct Impl; /*!< \brief Defined in the source files of the kernels (CFlowStateDeviceImpl.cuh). */

  /*!
   * \param[in] geometry - Device copy of the finest grid.
   * \param[in] setup - Dimension, fluid model and constants.
   * \param[in] physicalBoundary - One flag per point (including halos): CPoint::GetPhysicalBoundary.
   * \param[in] stateRows - Points whose rows of the solution and primitives the host reads while it applies the
   *            boundary conditions (the points of the markers and their normal neighbors, halos included).
   * \param[in] residualRows - Domain points whose rows of the residual the host boundary conditions modify.
   * \param[in] viscousWallPoints - Domain points of the no-slip walls (the strong boundary condition sets the
   *            momentum of the old solution to zero there).
   * \param[in] projectedPoints - Domain points of the symmetry planes and Euler walls (the boundary condition removes
   *            the normal momentum from the old solution, the update of the solution is relative to it).
   */
  CFlowStateDevice(const CGeometryDevice& geometry, const Setup& setup, const std::vector<uint8_t>& physicalBoundary,
                   const std::vector<unsigned long>& stateRows, const std::vector<unsigned long>& residualRows,
                   const std::vector<unsigned long>& viscousWallPoints,
                   const std::vector<unsigned long>& projectedPoints = {});
  ~CFlowStateDevice();
  CFlowStateDevice(const CFlowStateDevice&) = delete;
  CFlowStateDevice& operator=(const CFlowStateDevice&) = delete;

  /*!
   * \brief Eddy viscosity (and turbulent kinetic energy, if the setup has it) of the turbulence model, nPoint values
   *        each. They are copied to the device if they differ from the ones copied before.
   */
  void SetTurbulenceInputs(const double* muT, const double* kineticEnergy);

  /*! \brief Device array of the eddy viscosity input (nPoint values), null if the problem has no turbulence model. */
  double* MuTDevice();

  /*!
   * \brief Eddy viscosity of the turbulence model when it is on the device already (CUDA_OFFLOAD= TURBULENCE): a copy
   *        within the device, nothing crosses the bus. The inputs of the host are not read afterwards.
   * \param[in] deviceMuT - Device array of nPoint values.
   */
  void SetTurbulenceInputsDevice(const double* deviceMuT);

  /*!
   * \brief As above, with the turbulent kinetic energy (SST) read from a device array of the solution of the model:
   *        the first of every kineticEnergyStride values, a copy within the device (nothing if the setup has no
   *        kinetic energy).
   */
  void SetTurbulenceInputsDevice(const double* deviceMuT, const double* deviceKineticEnergy,
                                 size_t kineticEnergyStride);

  /*! \brief Device array of the kinetic energy input (nPoint values), null if the problem has none (not SST). */
  double* KineticEnergyDevice();

  /*!
   * \brief The first width entries of every row of a device array of rows of rowLength values (the gradient of the
   *        primitives) of the stateRows points to the host array, which has the layout of the device one. The other
   *        entries of the rows of the host are not touched.
   */
  void DownloadGradientRows(const double* gradient, double* hostGradient, size_t rowLength, size_t width);

  /*!
   * \brief Primitive variables of all the points (halos included) from the solution, as CEulerVariable::SetPrimVar
   *        and CNSVariable::SetPrimVar do (ideal gas). Where the state is not physical the solution is restored from
   *        the old one, as they do. Writes primitives (all the columns that the CPU writes), velocity2, and the
   *        solution of the non-physical points.
   * \return Number of points with a non-physical state.
   */
  unsigned long ComputePrimitives(double* solution, const double* solutionOld, double* primitives, double* velocity2);

  /*!
   * \brief Incompressible: the largest squared velocity of all the points (halos included) of this rank, at least 0,
   *        as CIncEulerSolver::SetBeta_Parameter computes it before the reduction over the ranks.
   */
  double MaxVelocity2(const double* velocity2);

  /*! \brief Incompressible: the artificial compressibility parameter of all the points, into their primitives. */
  void SetBetaInc2(double* primitives, double betaInc2);

  /*! \brief Incompressible: min and max of the pressure of all the points (CIncEulerSolver::SetRangePressure). */
  PressureRange ComputePressureRange(const double* primitives);

  /*!
   * \brief Incompressible: adds the body force and Boussinesq sources (CSourceIncBodyForce, CSourceBoussinesq) of the
   *        domain points to the momentum rows of the residual. With both on only the body force is added (CConfig
   *        refuses the combination). No Jacobians.
   */
  void AddSourceResidual(const double* solution, const double* primitives, double* residual);

  /*!
   * \brief The host wrote the time levels of the dual time stepping (and reset the pseudo time step, see
   *        CIntegration::SetDualTime_Solver): the device copies of the history are stale, the under-relaxation is 1.
   */
  void TimeLevelsModifiedOnHost();

  /*! \brief The host recomputed the density history (variable density), the device copies are stale. */
  void DensityTimeLevelsModifiedOnHost();

  /*! \brief Whether the device copies of the time levels are the current ones. */
  bool TimeLevelsCurrent() const;

  /*!
   * \brief Copy of the time levels of the host to the device (dual time stepping).
   * \param[in] solutionN - Solution at time n, nPoint x nVar.
   * \param[in] solutionN1 - Solution at time n-1, nullptr for the 1st order scheme.
   * \param[in] densityN - Incompressible with variable density: density at time n (nPoint values), else nullptr.
   * \param[in] densityN1 - As densityN at time n-1 (2nd order), else nullptr.
   */
  void UploadTimeLevels(const double* solutionN, const double* solutionN1, const double* densityN,
                        const double* densityN1);

  const double* SolutionTimeN() const;  /*!< \brief Device array, null before the first upload. */
  const double* SolutionTimeN1() const; /*!< \brief Null if it was not uploaded. */
  const double* DensityTimeN() const;   /*!< \brief Null if the density has no history array. */
  const double* DensityTimeN1() const;  /*!< \brief Null if it was not uploaded. */

  /*!
   * \brief The physical time derivative of the dual time stepping on a static mesh, for the domain points, from the
   *        uploaded time levels (CFVMFlowSolverBase::SetResidual_DualTime and CIncEulerSolver::SetResidual_DualTime).
   *        The 2nd order scheme is used if the solution at time n-1 was uploaded.
   * \param[in] solution - Device solution.
   * \param[in] primitives - Incompressible only: the density of the current time level.
   * \param[in] timeStep - Physical time step (CConfig::GetDelta_UnstTimeND).
   * \param[in,out] residual - Device residual.
   * \param[in,out] diagonal - Device diagonal blocks of the matrix, nullptr for the explicit schemes.
   */
  void AddDualTimeSource(const double* solution, const double* primitives, double timeStep, double* residual,
                         su2mixedfloat* diagonal);

  /*! \brief Sets the time step of all the domain points (TIME_MARCHING= TIME_STEPPING). */
  void SetDomainDeltaTime(double deltaTime);

  /*! \brief Limits the time step of the domain points (explicit pseudo time of the dual time stepping). */
  void LimitDomainDeltaTime(double maxDeltaTime);

  /*!
   * \brief Spectral radius of the JST scheme (SetMax_Eigenvalue_impl) of the domain points, and the halo exchange.
   */
  void ComputeSpectralRadius(const double* primitives);

  /*!
   * \brief Pressure sensor (SetCentered_Dissipation_Sensor_impl, JST) and undivided Laplacian
   *        (CEulerSolver::SetUndivided_Laplacian) of the domain points, and the halo exchanges.
   */
  void ComputeSensorAndLaplacian(const double* solution, const double* primitives);

  /*!
   * \brief Pressure sensor of the domain points and its halo exchange: the one of JST, JST_KE and JST_MAT
   *        (SetCentered_Dissipation_Sensor_impl), or, with msw, the one of the MSW scheme (largest relative pressure
   *        difference to a neighbor).
   */
  void ComputeSensor(const double* primitives, bool msw);

  /*! \brief Undivided Laplacian (CEulerSolver::SetUndivided_Laplacian) of the domain points and its halo exchange. */
  void ComputeLaplacian(const double* solution, const double* primitives);

  /*!
   * \brief Low dissipation Roe schemes (ROE_LOW_DISSIPATION), compressible: the data of the kernels, once. The
   *        coefficient, the vorticity and the strain rate are zero until they are computed.
   * \param[in] kind - FD, NTS or one of them with the Ducros sensor.
   * \param[in] constDES - DES_CONST (NTS).
   * \param[in] invTimeScale - Freestream velocity over the reference length (NTS).
   * \param[in] wallDistance, maxLength - Host arrays (nPoint values) of the geometry of this grid level.
   */
  void EnableRoeDissipation(ENUM_ROELOWDISS kind, double constDES, double invTimeScale, const double* wallDistance,
                            const double* maxLength);

  /*!
   * \brief Vorticity and strain rate of all the points for ComputeRoeDissipation, when the CPU computes those of the
   *        flow (the preprocessing of the output).
   * \param[in] gradient - Device gradient of the primitives (rows of ld values), or nullptr for zero.
   */
  void ComputeVorticityStrain(const double* gradient, size_t ld);

  /*!
   * \brief The dissipation coefficient of all the points (CNSSolver::SetRoe_Dissipation) and, with Ducros, the sensor
   *        of the domain points and its halo exchange (CEulerSolver::SetUpwind_Ducros_Sensor). The CPU calls both
   *        before the gradients of a preprocessing, the gradient is the one of the previous preprocessing.
   */
  void ComputeRoeDissipation(const double* solution, const double* primitives, const double* gradient, size_t ld);

  const double* RoeDissipation() const; /*!< \brief Device array (nPoint values), null without EnableRoeDissipation. */

  /*! \brief The coefficient of all the points to the host (output). */
  void DownloadRoeDissipation(double* host);

  const double* Lambda() const;     /*!< \brief Spectral radius of the points (JST). */
  const double* Sensor() const;     /*!< \brief Pressure sensor of the points (JST). */
  const double* Laplacian() const;  /*!< \brief Undivided Laplacian of the points (JST), nVar columns. */

  /*!
   * \brief Local time step of the domain points (CFVMFlowSolverBase::SetTime_Step_impl): inviscid
   *        and viscous spectral radius from the edges and the boundary vertices, then the time step with the local
   *        CFL number. The local CFL numbers are copied to the device if the host changed them since the last call
   *        (after AdaptLocalCFL the device ones are the current ones).
   * \param[in] localCFL - Host array, nPoint values.
   * \return Min and max of the time step of the domain points (of this rank), before the cap.
   */
  TimeStepRange ComputeTimeStep(const double* solution, const double* primitives, const double* localCFL);

  /*!
   * \brief CFL adaption (the loop over the points of CSolver::AdaptCFLNumber) of the domain points: the rule with the
   *        smallest of the under-relaxation of the last update of the flow and of the turbulence model. The device
   *        holds the current CFL numbers afterwards, see DownloadLocalCFL.
   * \param[in] hostLocalCFL - Host array, nPoint values, copied to the device if the host changed it.
   * \param[in] rule - The rule of one point.
   * \param[in] turbRelaxation - Device array of the under-relaxation of the turbulence model, or nullptr.
   * \param[in] turbReduction - CFL_REDUCTION_TURB.
   * \param[out] turbCFL - Device array of the CFL numbers of the turbulence model (CFL * turbReduction), or nullptr.
   * \param[out] turbFlowCFL - Device array where the turbulence model keeps the CFL numbers of the flow, or nullptr.
   */
  CFLRange AdaptLocalCFL(const double* hostLocalCFL, const CFLAdaptRule<double>& rule, const double* turbRelaxation,
                         double turbReduction, double* turbCFL, double* turbFlowCFL);

  /*! \brief Copy of the under-relaxation of a turbulence model of the host (nPoint values) for AdaptLocalCFL. */
  const double* UploadTurbulenceRelaxation(const double* host);

  /*! \brief Copy of the local CFL numbers to the host, only if AdaptLocalCFL changed them since the last copy. */
  void DownloadLocalCFL(double* host);

  /*! \brief The host wrote all the local CFL numbers: the next call copies them, whatever they are. */
  void LocalCFLModifiedOnHost();

  /*! \brief Device array of the under-relaxation of the flow (nPoint values, 1 until an implicit update). */
  double* UnderRelaxation();

  const double* DeltaTime() const;  /*!< \brief Time step of the points (zero where the volume is zero). */

  /*!
   * \brief Copy of the time step of the domain points to the host.
   */
  void DownloadDeltaTime(double* host, size_t nPointDomain);

  /*!
   * \brief Adds Vol/dt to the diagonal blocks (CFVMFlowSolverBase::PrepareImplicitIteration_impl: where the time
   *        step is zero the block is the identity), sets the right hand side to -residual and the initial guess to
   *        zero, and computes the norms of the right hand side. The rows of the halo points are set to zero.
   * \param[in,out] diagonal - Device diagonal blocks of the matrix, nPoint blocks of nVar x nVar.
   * \param[in,out] residual - Device residual, replaced by the right hand side.
   * \param[out] increment - Device vector of the solution of the linear system, set to zero.
   * \param[in,out] truncError - Device truncation error of the multigrid (TruncError(), coarse grids only, nullptr on
   *            the finest grid): the right hand side is -(residual + truncation error), and where the time step is
   *            zero it is set to zero, as the CPU does.
   * \param[in] primitives - Incompressible only (required): the term added to the diagonal block is the
   *            preconditioner of the point times Vol/dt.
   */
  ResidualNorms PrepareImplicitSystem(su2mixedfloat* diagonal, double* residual, double* increment,
                                      double* truncError = nullptr, const double* primitives = nullptr);

  /*!
   * \brief Device array (nPoint x nVar, zero at first) with the truncation error of the multigrid (the forcing term
   *        of the coarse grids), allocated by the first call.
   */
  double* TruncError();

  /*!
   * \brief Under-relaxation factor of every domain point (CEulerSolver::ComputeUnderRelaxationFactor), update of the
   *        solution (CompleteImplicitIteration: CVariable::AddSolution sets solution = old solution + relaxation *
   *        increment), and halo exchange of the new solution. Incompressible: the solver has no under-relaxation, the
   *        factor is 1 and UnderRelaxation() is not written.
   */
  void UpdateSolution(double* solution, const double* solutionOld, const double* increment);

  /*!
   * \brief Update of the explicit schemes (CFVMFlowSolverBase::Explicit_Iteration_impl without preconditioner, on the
   *        finest grid, where the truncation error of the multigrid is zero): for the domain points the solution is
   *        the old one minus alpha * dt / Vol * residual (CVariable::AddSolution), then the halo exchange of the
   *        solution. Also the norms of the residual, as the CPU accumulates them in the same loop.
   * \param[in,out] solution - Device solution, nPoint x nVar.
   * \param[in] solutionOld - Device old solution (the strong boundary conditions have been applied to it).
   * \param[in] residual - Device residual, with the contributions of the boundary conditions.
   * \param[in] alpha - Coefficient of the Runge-Kutta stage (1 for the explicit Euler scheme).
   * \param[in] truncError - Device truncation error of the multigrid (coarse grids), added to the residual, or nullptr.
   * \param[in] primitives - Incompressible only (required): the residual is multiplied by the inverse preconditioner of
   *            the point, the norms are those of the product.
   */
  ResidualNorms ExplicitUpdate(double* solution, const double* solutionOld, const double* residual, double alpha,
                               const double* truncError = nullptr, const double* primitives = nullptr);

  /*! \brief Rows of the old solution of the projected points, to the host and back (the symmetry planes and Euler
   *         walls read and modify them). */
  void DownloadOldRows(const double* solutionOld, double* hostSolutionOld);
  void UploadOldRows(const double* hostSolutionOld, double* solutionOld);

  /*! \brief Rows of the truncation error of the multigrid (TruncError()) of the same points, which the symmetry planes
   *         and Euler walls project on the host (coarse grids). */
  void DownloadTruncRows(const double* truncError, double* hostTruncError);
  void UploadTruncRows(const double* hostTruncError, double* truncError);

  /*! \brief The old solution is the current one (CVariable::Set_OldSolution), nPoint x nVar values. */
  void SetOldSolution(double* solutionOld, const double* solution);

  /*! \brief The strong no-slip condition: the momentum of the old solution of the walls is zero. */
  void SetWallMomentumOldToZero(double* solutionOld);

  /*!
   * \brief Rows of the solution, the primitives and velocity2 of the stateRows points to the host (host arrays with
   *        the layout of the device ones).
   */
  void DownloadStateRows(const double* solution, double* hostSolution, const double* primitives,
                         double* hostPrimitives, const double* velocity2, double* hostVelocity2);

  /*! \brief Rows of the residual of the residualRows points to the host. */
  void DownloadResidualRows(const double* residual, double* hostResidual);

  /*! \brief Rows of the residual of the residualRows points from the host. */
  void UploadResidualRows(const double* hostResidual, double* residual);

  const TransferCounters& Transfers() const;

  size_t GetNVar() const;
  size_t GetNPrim() const;

  /*! \brief Number of points whose rows are exchanged by DownloadStateRows, DownloadResidualRows. */
  size_t NumStateRows() const;
  size_t NumResidualRows() const;

 private:
  std::unique_ptr<Impl> impl;
};

}  // namespace flow_gpu

#endif  // SU2_ENABLE_GEOMETRY_DEVICE
