/*!
 * \file CSingleGridIntegration.cpp
 * \brief Single (fine) grid integration class implementation.
 * \author F. Palacios, T. Economon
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

#include "../../include/integration/CSingleGridIntegration.hpp"
#include "../../include/solvers/CMultigridDevice.hpp"
#include <vector>
#include "../../../Common/include/parallelization/omp_structure.hpp"
#include "../../../Common/include/toolboxes/CStartupProfile.hpp"


CSingleGridIntegration::CSingleGridIntegration() : CIntegration() { }

void CSingleGridIntegration::SingleGrid_Iteration(CGeometry ****geometry, CSolver *****solver_container,
                                                  CNumerics ******numerics_container, CConfig **config,
                                                  unsigned short RunTime_EqSystem, unsigned short iZone,
                                                  unsigned short iInst) {
  SU2_ZONE_SCOPED

  const unsigned short Solver_Position = config[iZone]->GetContainerPosition(RunTime_EqSystem);

#ifdef SU2_ENABLE_GEOMETRY_DEVICE
  /*--- Device arrays of the coarse flow states that the restriction of the eddy viscosity writes to. One thread fills
   *    them, all of them have to see them (the threads must agree on where the restriction happens). ---*/
  std::vector<double*> coarseMuT, coarseKe;
#endif

  /*--- Start an OpenMP parallel region covering the entire iteration. ---*/

  SU2_OMP_PARALLEL_(if(solver_container[iZone][iInst][MESH_0][Solver_Position]->GetHasHybridParallel()))
  {

  unsigned short FinestMesh = config[iZone]->GetFinestMesh();

  CGeometry* geometry_fine = geometry[iZone][iInst][FinestMesh];
  CSolver** solvers_fine = solver_container[iZone][iInst][FinestMesh];

  /*--- CFL scaling of turbulence during the warmpup phase if FMG. ---*/
  if ((RunTime_EqSystem == RUNTIME_TURB_SYS) && (FinestMesh != MESH_0)) {
    const su2double turbReduction = SU2_TYPE::GetValue(config[iZone]->GetCFLRedCoeff_Turb());
    const su2double turbCFL = SU2_TYPE::GetValue(config[iZone]->GetCFL(FinestMesh)) * turbReduction;
    auto* turbSolver = solvers_fine[Solver_Position];

    SU2_OMP_SAFE_GLOBAL_ACCESS(turbSolver->SetCFL_Local_Stats(turbCFL);)
    SU2_OMP_FOR_STAT(roundUpDiv(geometry_fine->GetnPoint(), omp_get_num_threads()))
    for (auto iPoint = 0ul; iPoint < geometry_fine->GetnPoint(); ++iPoint) {
      turbSolver->GetNodes()->SetLocalCFL(iPoint, turbCFL);
    }
    END_SU2_OMP_FOR
  }

  /*--- Preprocessing ---*/

  solvers_fine[Solver_Position]->Preprocessing(geometry_fine, solvers_fine, config[iZone],
                                               FinestMesh, 0, RunTime_EqSystem, false);

  if (StartupProfile::Enabled()) {
    SU2_OMP_MASTER {
      StartupProfile::Mark(RunTime_EqSystem == RUNTIME_FLOW_SYS ? "flow preprocessing done" : "turb preprocessing done");
    }
    END_SU2_OMP_MASTER
  }

  /*--- Set the old solution ---*/

  solvers_fine[Solver_Position]->Set_OldSolution();

  /*--- Time step evaluation ---*/

  solvers_fine[Solver_Position]->SetTime_Step(geometry_fine, solvers_fine, config[iZone],
                                              FinestMesh, config[iZone]->GetTimeIter());

  if (StartupProfile::Enabled()) {
    SU2_OMP_MASTER {
      StartupProfile::Mark(RunTime_EqSystem == RUNTIME_FLOW_SYS ? "flow time step done" : "turb time step done");
    }
    END_SU2_OMP_MASTER
  }

  /*--- Space integration ---*/

  Space_Integration(geometry_fine, solvers_fine,
                    numerics_container[iZone][iInst][FinestMesh][Solver_Position],
                    config[iZone], FinestMesh, NO_RK_ITER, RunTime_EqSystem);

  if (StartupProfile::Enabled()) {
    SU2_OMP_MASTER {
      StartupProfile::Mark(RunTime_EqSystem == RUNTIME_FLOW_SYS ? "flow space integration done" : "turb space integration done");
    }
    END_SU2_OMP_MASTER
  }

  /*--- Time integration ---*/

  Time_Integration(geometry_fine, solvers_fine, config[iZone], NO_RK_ITER, RunTime_EqSystem);

  if (StartupProfile::Enabled()) {
    SU2_OMP_MASTER {
      StartupProfile::Mark(RunTime_EqSystem == RUNTIME_FLOW_SYS ? "flow time integration done" : "turb time integration done");
    }
    END_SU2_OMP_MASTER
  }

  /*--- Postprocessing ---*/

  solvers_fine[Solver_Position]->Postprocessing(geometry_fine, solvers_fine, config[iZone], FinestMesh);

  if (RunTime_EqSystem == RUNTIME_HEAT_SYS) {
    SU2_OMP_SAFE_GLOBAL_ACCESS(solvers_fine[HEAT_SOL]->Heat_Fluxes(geometry_fine, solvers_fine, config[iZone]);)
  }

  /*--- Copy the turbulence or species variables to the coarse levels ---*/

  if (RunTime_EqSystem == RUNTIME_TURB_SYS || RunTime_EqSystem == RUNTIME_SPECIES_SYS) {

    bool eddyRestrictedOnDevice = false;

#ifdef SU2_ENABLE_GEOMETRY_DEVICE
    /*--- CUDA_OFFLOAD= (FLUXES, TURBULENCE) with the multigrid on the device: the eddy viscosity of the turbulence
     *    model, which is on the device, is restricted there to the flow states of the coarse levels, which read it
     *    from the device. The turbulence variables of the coarse levels are not used for anything else, so they are
     *    not restricted. ---*/
    const unsigned short nMG = config[iZone]->GetnMGLevels();
    if (RunTime_EqSystem == RUNTIME_TURB_SYS && FinestMesh == MESH_0 && nMG > 0 &&
        solvers_fine[Solver_Position]->GetEddyViscosityDevice() != nullptr) {
      bool coarseOnDevice = true;
      for (unsigned short iMesh = 1; iMesh <= nMG; iMesh++) {
        coarseOnDevice = coarseOnDevice && solver_container[iZone][iInst][iMesh][FLOW_SOL]->MultigridOnDevice(config[iZone]);
      }
      /*--- SST: the flow states of the coarse levels also read the turbulent kinetic energy (the first variable of the
       *    restricted solution), except in the incompressible solver, whose primitives do not have it. ---*/
      size_t fineKeStride = 1;
      const double* fineKe = (config[iZone]->GetKind_Regime() == ENUM_REGIME::INCOMPRESSIBLE)
                                 ? nullptr
                                 : solvers_fine[Solver_Position]->GetKineticEnergyDevice(fineKeStride);
      /*--- Every coarse flow state has to exist (the multigrid cycle makes them). ---*/
      if (coarseOnDevice) {
        BEGIN_SU2_OMP_SAFE_GLOBAL_ACCESS {
          coarseMuT.assign(nMG + 1, nullptr);
          coarseKe.assign(nMG + 1, nullptr);
          for (unsigned short iMesh = 1; iMesh <= nMG; iMesh++) {
            coarseMuT[iMesh] = solver_container[iZone][iInst][iMesh][FLOW_SOL]->MultigridEddyViscosityDevice();
            if (fineKe != nullptr) {
              coarseKe[iMesh] = solver_container[iZone][iInst][iMesh][FLOW_SOL]->MultigridKineticEnergyDevice();
            }
          }
        }
        END_SU2_OMP_SAFE_GLOBAL_ACCESS
        for (unsigned short iMesh = 1; iMesh <= nMG; iMesh++) {
          coarseOnDevice = coarseOnDevice && (coarseMuT[iMesh] != nullptr) && (fineKe == nullptr || coarseKe[iMesh] != nullptr);
        }
      }
      if (coarseOnDevice) {
        std::vector<mg_gpu::CTransitionDevice*> transitions(nMG + 1, nullptr);
        for (unsigned short iMesh = 0; iMesh < nMG; iMesh++) {
          transitions[iMesh] = &mg_gpu::SharedTransition(geometry[iZone][iInst][iMesh], geometry[iZone][iInst][iMesh + 1],
                                                         config[iZone]);
        }
        BEGIN_SU2_OMP_SAFE_GLOBAL_ACCESS {
          const double* fineMuT = solvers_fine[Solver_Position]->GetEddyViscosityDevice();
          const double* fineK = fineKe;
          size_t kStride = fineKeStride;
          for (unsigned short iMesh = 0; iMesh < nMG; iMesh++) {
            transitions[iMesh]->RestrictEddyViscosity(fineMuT, coarseMuT[iMesh + 1]);
            fineMuT = coarseMuT[iMesh + 1];
            if (fineK != nullptr) {
              transitions[iMesh]->RestrictKineticEnergy(fineK, kStride, coarseKe[iMesh + 1]);
              fineK = coarseKe[iMesh + 1];
              kStride = 1;
            }
          }
        }
        END_SU2_OMP_SAFE_GLOBAL_ACCESS
        eddyRestrictedOnDevice = true;
      }
    }
#endif

    /*--- CUDA_OFFLOAD= TURBULENCE: the restriction reads the solution and the eddy viscosity of the finest grid on the
     *    host, only if there are coarse grids. ---*/
    if (!eddyRestrictedOnDevice && FinestMesh < config[iZone]->GetnMGLevels()) {
      solvers_fine[Solver_Position]->SyncHostSolution();
    }

    for (unsigned short iMesh = FinestMesh; !eddyRestrictedOnDevice && iMesh < config[iZone]->GetnMGLevels(); iMesh++) {

      SetRestricted_Solution(RunTime_EqSystem,
                             solver_container[iZone][iInst][iMesh][Solver_Position],
                             solver_container[iZone][iInst][iMesh+1][Solver_Position],
                             geometry[iZone][iInst][iMesh],
                             geometry[iZone][iInst][iMesh+1],
                             config[iZone]);

      if (RunTime_EqSystem == RUNTIME_SPECIES_SYS) {
        /*--- The flow solver on the coarse level needs the species gradient for the enthalpy diffusion. ---*/
        CSolver* species_coarse = solver_container[iZone][iInst][iMesh+1][Solver_Position];
        CGeometry* geometry_coarse = geometry[iZone][iInst][iMesh+1];
        switch (config[iZone]->GetKind_Gradient_Method()) {
          case GREEN_GAUSS: species_coarse->SetSolution_Gradient_GG(geometry_coarse, config[iZone], -1); break;
          case WEIGHTED_LEAST_SQUARES: species_coarse->SetSolution_Gradient_LS(geometry_coarse, config[iZone], -1); break;
          default: break;
        }
      }

      if (RunTime_EqSystem == RUNTIME_TURB_SYS) {
        SetRestricted_EddyVisc(RunTime_EqSystem,
                               solver_container[iZone][iInst][iMesh][Solver_Position],
                               solver_container[iZone][iInst][iMesh+1][Solver_Position],
                               geometry[iZone][iInst][iMesh],
                               geometry[iZone][iInst][iMesh+1],
                               config[iZone]);
      }
    }

  }

  }
  END_SU2_OMP_PARALLEL
}

void CSingleGridIntegration::SetRestricted_Solution(unsigned short RunTime_EqSystem, CSolver *sol_fine, CSolver *sol_coarse,
                                                    CGeometry *geo_fine, CGeometry *geo_coarse, CConfig *config) {
  SU2_ZONE_SCOPED

  CSolver::MultigridRestriction(*geo_fine, sol_fine->GetNodes()->GetSolution(),
                                *geo_coarse, sol_coarse->GetNodes()->GetSolution());
  sol_coarse->InitiateComms(geo_coarse, config, MPI_QUANTITIES::SOLUTION);
  sol_coarse->CompleteComms(geo_coarse, config, MPI_QUANTITIES::SOLUTION);
}

void CSingleGridIntegration::SetRestricted_EddyVisc(unsigned short RunTime_EqSystem, CSolver *sol_fine, CSolver *sol_coarse,
                                                    CGeometry *geo_fine, CGeometry *geo_coarse, CConfig *config) {
  SU2_ZONE_SCOPED

  unsigned long iVertex, Point_Fine, Point_Coarse;
  unsigned short iMarker, iChildren;
  su2double Area_Parent, Area_Children, EddyVisc_Fine, EddyVisc;

  /*--- Compute coarse Eddy Viscosity from fine solution ---*/

  SU2_OMP_FOR_STAT(roundUpDiv(geo_coarse->GetnPointDomain(), omp_get_num_threads()))
  for (Point_Coarse = 0; Point_Coarse < geo_coarse->GetnPointDomain(); Point_Coarse++) {

    Area_Parent = geo_coarse->nodes->GetVolume(Point_Coarse);

    EddyVisc = 0.0;

    for (iChildren = 0; iChildren < geo_coarse->nodes->GetnChildren_CV(Point_Coarse); iChildren++) {
      Point_Fine = geo_coarse->nodes->GetChildren_CV(Point_Coarse, iChildren);
      Area_Children = geo_fine->nodes->GetVolume(Point_Fine);
      EddyVisc_Fine = sol_fine->GetNodes()->GetmuT(Point_Fine);
      EddyVisc += EddyVisc_Fine*Area_Children/Area_Parent;
    }

    sol_coarse->GetNodes()->SetmuT(Point_Coarse,EddyVisc);

  }
  END_SU2_OMP_FOR

  /*--- Update solution at the no slip wall boundary, only the first
   variable (nu_tilde -in SA and SA_NEG- and k -in SST-), to guarantee that the eddy viscoisty
   is zero on the surface ---*/

  for (iMarker = 0; iMarker < config->GetnMarker_All(); iMarker++) {
    if (config->GetViscous_Wall(iMarker)) {
      SU2_OMP_FOR_STAT(32)
      for (iVertex = 0; iVertex < geo_coarse->nVertex[iMarker]; iVertex++) {
        Point_Coarse = geo_coarse->vertex[iMarker][iVertex]->GetNode();
        sol_coarse->GetNodes()->SetmuT(Point_Coarse,0.0);
      }
      END_SU2_OMP_FOR
    }
  }

  /*--- MPI the new interpolated solution (this also includes the eddy viscosity) ---*/

  sol_coarse->InitiateComms(geo_coarse, config, MPI_QUANTITIES::SOLUTION_EDDY);
  sol_coarse->CompleteComms(geo_coarse, config, MPI_QUANTITIES::SOLUTION_EDDY);

}
