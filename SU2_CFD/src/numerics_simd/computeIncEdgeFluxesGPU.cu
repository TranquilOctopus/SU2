/*!
 * \file computeIncEdgeFluxesGPU.cu
 * \brief Device edge kernel of the density-based incompressible flow, see CEdgeFluxDevice::ComputeInc.
 * \details One thread per edge of a colour does what CIncEulerSolver::Upwind_Residual or Centered_Residual do for
 *          that edge, with the operations of CUpwFDSInc_Flow, CCentJSTInc_Flow or CCentLaxInc_Flow::ComputeResidual,
 *          CAvgGradInc_Flow::ComputeResidual (and the functions of CNumerics and CAvgGrad_Base that they call) in the
 *          order of the CPU, and the update of the residual and of
 *          the blocks of the matrix of CFVMFlowSolverBase (convective added to i and subtracted from j, viscous the
 *          opposite, one Jacobian update with the difference of the two).
 *          Not implemented (host only): wall functions, UQ, QCR, backscatter, multicomponent fluids, grid movement.
 *          The turbulent kinetic energy of SST does not appear: CAvgGradInc_Flow leaves it out of the stress tensor.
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

#include "../../../Common/include/basic_types/codi_host_only.hpp"

#include "../../include/numerics_simd/flow/computeEdgeFluxesGPU.hpp"

#ifdef SU2_ENABLE_GEOMETRY_DEVICE

#include <stdexcept>

#include "../../include/limiters/CLimiterDetails.hpp"
#include "../../include/numerics_simd/flow/convection/common.hpp"
#include "computeEdgeFluxesGPUImpl.cuh"

namespace ef_device {
namespace {

constexpr double EPS_INC = 1.0E-16; /*!< \brief EPS of option_structure.hpp. */

struct IncKernelArgs {
  ef::IncEdgeSetup setup;
  ef::FlowView view;
  double umusclRamp;
  bool implicit;
  const unsigned long* node0;
  const unsigned long* node1;
  const uint32_t* edgeToLower;
  double* residual;
  su2mixedfloat* diagonal;
  su2mixedfloat* lower;
  su2mixedfloat* upper;
  double* massFlux;
};

/*--- CNumerics::GetInviscidIncProjFlux. ---*/
template <int nDim>
__device__ void IncProjFlux(const double* v, const double* normal, double* flux) {
  const double pressure = v[0], density = v[nDim + 2], enthalpy = v[nDim + 3];
  const double* vel = v + 1;
  double rhoVel[nDim];
  for (int i = 0; i < nDim; ++i) rhoVel[i] = density * vel[i];

  flux[0] = rhoVel[0] * normal[0];
  for (int j = 1; j < nDim; ++j) flux[0] += rhoVel[j] * normal[j];
  for (int i = 0; i < nDim; ++i) {
    double f = 0.0;
    for (int j = 0; j < nDim; ++j) {
      const double term = (i == j) ? (rhoVel[i] * vel[j] + pressure) * normal[j] : rhoVel[i] * vel[j] * normal[j];
      f = (j == 0) ? term : f + term;
    }
    flux[i + 1] = f;
  }
  flux[nDim + 1] = flux[0] * enthalpy;
}

/*--- CNumerics::GetInviscidIncProjJac with val_scale = 0.5. ---*/
template <int nDim>
__device__ void IncProjJac(const double* v, double dRhodh, const double* normal, double (&jac)[nDim + 2][nDim + 2]) {
  constexpr int nVar = nDim + 2;
  constexpr double scale = 0.5;
  const double density = v[nDim + 2], enthalpy = v[nDim + 3], beta2 = v[nDim + 4];
  const double* vel = v + 1;
  double projVel = 0.0;
  for (int d = 0; d < nDim; ++d) projVel += vel[d] * normal[d];

  jac[0][0] = scale * (projVel / beta2);
  for (int j = 0; j < nDim; ++j) jac[0][j + 1] = scale * (normal[j] * density);
  jac[0][nVar - 1] = scale * (dRhodh * projVel);

  for (int i = 0; i < nDim; ++i) {
    jac[i + 1][0] = scale * (normal[i] + vel[i] * projVel / beta2);
    for (int j = 0; j < nDim; ++j) {
      jac[i + 1][j + 1] = (i == j) ? scale * (density * (projVel + normal[i] * vel[i]))
                                   : scale * (normal[j] * density * vel[i]);
    }
    jac[i + 1][nVar - 1] = scale * (dRhodh * vel[i] * projVel);
  }

  jac[nVar - 1][0] = scale * (enthalpy * projVel / beta2);
  for (int j = 0; j < nDim; ++j) jac[nVar - 1][j + 1] = scale * (enthalpy * normal[j] * density);
  jac[nVar - 1][nVar - 1] = scale * ((enthalpy * dRhodh + density) * projVel);
}

/*--- CUpwFDSInc_Flow::ComputeResidual. ---*/
template <int nDim>
__device__ void IncFdsFlux(const ef::IncEdgeSetup& setup, bool implicit, const double* vi, const double* vj,
                           const double* normal, double (&flux)[nDim + 2], double (&jacI)[nDim + 2][nDim + 2],
                           double (&jacJ)[nDim + 2][nDim + 2]) {
  constexpr int nVar = nDim + 2;

  double area2 = 0.0;
  for (int d = 0; d < nDim; ++d) area2 += normal[d] * normal[d];
  const double area = sqrt(area2);
  double unit[nDim];
  for (int d = 0; d < nDim; ++d) {
    unit[d] = normal[d] / area;
    if (fabs(unit[d]) < EPS_INC) unit[d] = EPS_INC;
  }

  double meanVel[nDim], projVel = 0.0;
  for (int d = 0; d < nDim; ++d) {
    meanVel[d] = 0.5 * (vi[d + 1] + vj[d + 1]);
    projVel += meanVel[d] * normal[d];
  }
  const double meanDensity = 0.5 * (vi[nDim + 2] + vj[nDim + 2]);
  const double meanBeta2 = 0.5 * (vi[nDim + 4] + vj[nDim + 4]);
  const double meanEnthalpy = 0.5 * (vi[nDim + 3] + vj[nDim + 3]);
  const double meanCp = 0.5 * (vi[nDim + 8] + vj[nDim + 8]);
  const double meanTemperature = 0.5 * (vi[nDim + 1] + vj[nDim + 1]);
  const double soundSpeed = sqrt(meanBeta2 * area * area);

  double meanDRhodh = 0.0, dRhodhI = 0.0, dRhodhJ = 0.0;
  if (setup.variableDensity) {
    meanDRhodh = -meanDensity / (meanTemperature * meanCp);
    dRhodhI = -vi[nDim + 2] / (vi[nDim + 1] * vi[nDim + 8]);
    dRhodhJ = -vj[nDim + 2] / (vj[nDim + 1] * vj[nDim + 8]);
  }

  double projFluxI[nVar], projFluxJ[nVar];
  IncProjFlux<nDim>(vi, normal, projFluxI);
  IncProjFlux<nDim>(vj, normal, projFluxJ);

  /*--- Absolute values of the eigenvalues. ---*/
  const double lambda0 = fabs(projVel);
  const double lambdaM = fabs(projVel - soundSpeed);
  const double lambdaP = fabs(projVel + soundSpeed);

  /*--- CNumerics::GetPreconditioner. ---*/
  double precon[nVar][nVar];
  precon[0][0] = 1.0 / meanBeta2;
  for (int i = 0; i < nDim; ++i) precon[i + 1][0] = meanVel[i] / meanBeta2;
  precon[nVar - 1][0] = meanEnthalpy / meanBeta2;
  for (int j = 0; j < nDim; ++j) {
    precon[0][j + 1] = 0.0;
    for (int i = 0; i < nDim; ++i) precon[i + 1][j + 1] = (i == j) ? meanDensity : 0.0;
    precon[nVar - 1][j + 1] = 0.0;
  }
  precon[0][nVar - 1] = meanDRhodh;
  for (int i = 0; i < nDim; ++i) precon[i + 1][nVar - 1] = meanVel[i] * meanDRhodh;
  precon[nVar - 1][nVar - 1] = meanDRhodh * meanEnthalpy + meanDensity;

  /*--- CNumerics::GetPreconditionedProjJac. ---*/
  double absA[nVar][nVar];
  absA[0][0] = lambdaM / 2.0 + lambdaP / 2.0;
  for (int i = 0; i < nDim; ++i)
    absA[i + 1][0] = unit[i] * (-lambdaM + lambdaP) / (2.0 * sqrt(meanBeta2) * meanDensity);
  absA[nVar - 1][0] = 0.0;
  for (int j = 0; j < nDim; ++j) {
    absA[0][j + 1] = sqrt(meanBeta2) * unit[j] * meanDensity * (-lambdaM + lambdaP) / 2.0;
    for (int i = 0; i < nDim; ++i) {
      if (i == j) {
        absA[i + 1][j + 1] = (lambdaM + lambdaP) * unit[i] * unit[i] / 2.0;
        for (int k = 0; k < nDim; ++k) {
          if (k != i) absA[i + 1][j + 1] += 2.0 * lambda0 * unit[k] * unit[k];
        }
      } else {
        absA[i + 1][j + 1] = unit[i] * unit[j] * (-2.0 * lambda0 + lambdaM + lambdaP) / 2.0;
      }
    }
    absA[nVar - 1][j + 1] = 0.0;
  }
  absA[0][nVar - 1] = 0.0;
  for (int i = 0; i < nDim; ++i) absA[i + 1][nVar - 1] = 0.0;
  absA[nVar - 1][nVar - 1] = lambda0;

  double diff[nVar];
  diff[0] = vj[0] - vi[0];
  for (int d = 0; d < nDim; ++d) diff[d + 1] = vj[d + 1] - vi[d + 1];
  diff[nVar - 1] = vj[nDim + 3] - vi[nDim + 3];

  if (implicit) {
    IncProjJac<nDim>(vi, dRhodhI, normal, jacI);
    IncProjJac<nDim>(vj, dRhodhJ, normal, jacJ);
  }

  for (int i = 0; i < nVar; ++i) {
    flux[i] = 0.5 * (projFluxI[i] + projFluxJ[i]);
    for (int j = 0; j < nVar; ++j) {
      double modJac = 0.0;
      for (int k = 0; k < nVar; ++k) modJac += precon[i][k] * absA[k][j];
      flux[i] -= 0.5 * modJac * diff[j];
      if (implicit) {
        jacI[i][j] += 0.5 * modJac;
        jacJ[i][j] -= 0.5 * modJac;
      }
    }
  }

  if (!setup.energy) {
    flux[nVar - 1] = 0.0;
    if (implicit) {
      for (int i = 0; i < nVar; ++i) {
        jacI[i][nVar - 1] = 0.0;
        jacJ[i][nVar - 1] = 0.0;
        jacI[nVar - 1][i] = 0.0;
        jacJ[nVar - 1][i] = 0.0;
      }
    }
  }
}

/*--- CCentJSTInc_Flow and CCentLaxInc_Flow::ComputeResidual. ---*/
template <int nDim>
__device__ void IncCentFlux(const IncKernelArgs& a, size_t iPoint, size_t jPoint, const double* vi, const double* vj,
                            const double* normal, double (&flux)[nDim + 2], double (&jacI)[nDim + 2][nDim + 2],
                            double (&jacJ)[nDim + 2][nDim + 2]) {
  constexpr int nVar = nDim + 2;
  const auto& setup = a.setup;
  const auto& view = a.view;
  const bool jst = (setup.scheme == ef::IncFluxScheme::JST);

  double area2 = 0.0, projI = 0.0, projJ = 0.0;
  for (int d = 0; d < nDim; ++d) {
    projI += vi[d + 1] * normal[d];
    projJ += vj[d + 1] * normal[d];
    area2 += normal[d] * normal[d];
  }
  const double area = sqrt(area2);

  /*--- The mean state, as the primitives that the flux and the Jacobian read. ---*/
  double mean[nDim + 10] = {};
  for (int d = 0; d < nDim; ++d) mean[d + 1] = 0.5 * (vi[d + 1] + vj[d + 1]);
  mean[0] = 0.5 * (vi[0] + vj[0]);
  mean[nDim + 2] = 0.5 * (vi[nDim + 2] + vj[nDim + 2]);
  mean[nDim + 3] = 0.5 * (vi[nDim + 3] + vj[nDim + 3]);
  mean[nDim + 4] = 0.5 * (vi[nDim + 4] + vj[nDim + 4]);
  const double meanCp = 0.5 * (vi[nDim + 8] + vj[nDim + 8]);
  const double meanTemperature = 0.5 * (vi[nDim + 1] + vj[nDim + 1]);

  if (setup.ld2) {
    constexpr double alphaLD2 = 0.36;
    double dij[nDim], diffPresGrad[nDim];
    for (int d = 0; d < nDim; ++d) dij[d] = view.coord(jPoint, d) - view.coord(iPoint, d);
    for (int i = 0; i < nDim; ++i) {
      diffPresGrad[i] = view.gradPrim(iPoint, 0, i) - view.gradPrim(jPoint, 0, i);
      double dot = 0.0;
      for (int j = 0; j < nDim; ++j) dot += (view.gradPrim(iPoint, i + 1, j) - view.gradPrim(jPoint, i + 1, j)) * dij[j];
      mean[i + 1] += 0.5 * alphaLD2 * dot;
    }
    double dot = 0.0;
    for (int d = 0; d < nDim; ++d) dot += diffPresGrad[d] * dij[d];
    mean[0] += 0.5 * alphaLD2 * dot;
  }

  const double meanDensity = mean[nDim + 2], meanEnthalpy = mean[nDim + 3], meanBeta2 = mean[nDim + 4];
  const double* meanVel = mean + 1;
  const double meanDRhodh = setup.variableDensity ? -meanDensity / (meanTemperature * meanCp) : 0.0;

  IncProjFlux<nDim>(mean, normal, flux);
  if (a.implicit) {
    IncProjJac<nDim>(mean, meanDRhodh, normal, jacI);
    for (int i = 0; i < nVar; ++i)
      for (int j = 0; j < nVar; ++j) jacJ[i][j] = jacI[i][j];
  }

  double diff[nVar];
  for (int v = 0; v < nVar - 1; ++v) diff[v] = vi[v] - vj[v];
  diff[nVar - 1] = vi[nDim + 3] - vj[nDim + 3];

  /*--- CNumerics::GetPreconditioner. ---*/
  double precon[nVar][nVar];
  precon[0][0] = 1.0 / meanBeta2;
  for (int i = 0; i < nDim; ++i) precon[i + 1][0] = meanVel[i] / meanBeta2;
  precon[nVar - 1][0] = meanEnthalpy / meanBeta2;
  for (int j = 0; j < nDim; ++j) {
    precon[0][j + 1] = 0.0;
    for (int i = 0; i < nDim; ++i) precon[i + 1][j + 1] = (i == j) ? meanDensity : 0.0;
    precon[nVar - 1][j + 1] = 0.0;
  }
  precon[0][nVar - 1] = meanDRhodh;
  for (int i = 0; i < nDim; ++i) precon[i + 1][nVar - 1] = meanVel[i] * meanDRhodh;
  precon[nVar - 1][nVar - 1] = meanDRhodh * meanEnthalpy + meanDensity;

  /*--- Local spectral radius of the preconditioned system and stretching factor. ---*/
  const double localLambdaI = fabs(projI) + sqrt(vi[nDim + 4] * area * area);
  const double localLambdaJ = fabs(projJ) + sqrt(vj[nDim + 4] * area * area);
  const double meanLambda = 0.5 * (localLambdaI + localLambdaJ);
  const double phiI = pow(view.lambda(iPoint) / (4.0 * meanLambda), 0.3);
  const double phiJ = pow(view.lambda(jPoint) / (4.0 * meanLambda), 0.3);
  const double stretching = 4.0 * phiI * phiJ / (phiI + phiJ);

  const double ni = view.nNeighbor[iPoint], nj = view.nNeighbor[jPoint];
  const double scale = 3.0 * (ni + nj) / (ni * nj);

  if (jst) {
    const double sc4 = scale * scale / 4.0;
    const double eps2 = setup.kappa2 * 0.5 * (view.sensor(iPoint) + view.sensor(jPoint)) * scale;
    const double eps4 = fmax(0.0, setup.kappa4 - eps2) * sc4;
    double diffLapl[nVar];
    for (int v = 0; v < nVar; ++v) diffLapl[v] = view.undivLaplacian(iPoint, v) - view.undivLaplacian(jPoint, v);
    for (int i = 0; i < nVar; ++i) {
      for (int j = 0; j < nVar; ++j) {
        flux[i] += precon[i][j] * (eps2 * diff[j] - eps4 * diffLapl[j]) * stretching * meanLambda;
        if (a.implicit) {
          jacI[i][j] += setup.fixFactor * precon[i][j] * (eps2 + eps4 * (ni + 1)) * stretching * meanLambda;
          jacJ[i][j] -= setup.fixFactor * precon[i][j] * (eps2 + eps4 * (nj + 1)) * stretching * meanLambda;
        }
      }
    }
  } else {
    const double eps0 = setup.kappa0 * scale * double(nDim) / 3.0;
    for (int i = 0; i < nVar; ++i) {
      for (int j = 0; j < nVar; ++j) {
        flux[i] += precon[i][j] * eps0 * diff[j] * stretching * meanLambda;
        if (a.implicit) {
          jacI[i][j] += setup.fixFactor * precon[i][j] * eps0 * stretching * meanLambda;
          jacJ[i][j] -= setup.fixFactor * precon[i][j] * eps0 * stretching * meanLambda;
        }
      }
    }
  }

  if (!setup.energy) {
    flux[nVar - 1] = 0.0;
    if (a.implicit) {
      for (int i = 0; i < nVar; ++i) {
        jacI[i][nVar - 1] = 0.0;
        jacJ[i][nVar - 1] = 0.0;
        jacI[nVar - 1][i] = 0.0;
        jacJ[nVar - 1][i] = 0.0;
      }
    }
  }
}

/*--- CAvgGradInc_Flow::ComputeResidual, the Jacobians are subtracted from those given (the Jacobian of the edge is the
 *    convective minus the viscous one, and the viscous one of j is minus that of i). ---*/
template <int nDim>
__device__ void IncViscousFlux(const IncKernelArgs& a, size_t iEdge, size_t iPoint, size_t jPoint,
                               const double* normal, double (&flux)[nDim + 2], double (&jacI)[nDim + 2][nDim + 2],
                               double (&jacJ)[nDim + 2][nDim + 2]) {
  constexpr int nVar = nDim + 2;
  const auto& view = a.view;
  const double* vi = &view.primitives(iPoint, 0);
  const double* vj = &view.primitives(jPoint, 0);

  double area2 = 0.0;
  for (int d = 0; d < nDim; ++d) area2 += normal[d] * normal[d];
  const double area = sqrt(area2);
  double unit[nDim];
  for (int d = 0; d < nDim; ++d) unit[d] = normal[d] / area;

  double edge[nDim], dist2 = 0.0;
  for (int d = 0; d < nDim; ++d) {
    edge[d] = view.coord(jPoint, d) - view.coord(iPoint, d);
    dist2 += edge[d] * edge[d];
  }

  const double laminar = 0.5 * (vi[nDim + 5] + vj[nDim + 5]);
  const double eddy = 0.5 * (vi[nDim + 6] + vj[nDim + 6]);
  const double conductivity = 0.5 * (vi[nDim + 7] + vj[nDim + 7]);

  /*--- Mean gradient, corrected along the edge (CAvgGrad_Base::CorrectGradient). ---*/
  double grad[nVar][nDim];
  for (int v = 0; v < nVar; ++v)
    for (int d = 0; d < nDim; ++d) grad[v][d] = 0.5 * (view.gradPrim(iPoint, v, d) + view.gradPrim(jPoint, v, d));
  if (a.setup.correct && dist2 != 0.0) {
    for (int v = 0; v < nVar; ++v) {
      double proj = 0.0;
      for (int d = 0; d < nDim; ++d) proj += grad[v][d] * edge[d];
      for (int d = 0; d < nDim; ++d) grad[v][d] -= (proj - (vj[v] - vi[v])) * edge[d] / dist2;
    }
  }

  /*--- CNumerics::ComputeStressTensor, without the turbulent kinetic energy (as SetStressTensor calls it). ---*/
  const double viscosity = laminar + eddy;
  double divVel = 0.0;
  for (int d = 0; d < nDim; ++d) divVel += grad[d + 1][d];
  const double pTerm = 2. / 3. * (divVel * viscosity);
  double tau[nDim][nDim];
  for (int i = 0; i < nDim; ++i) {
    for (int j = 0; j < nDim; ++j) tau[i][j] = viscosity * (grad[i + 1][j] + grad[j + 1][i]);
    tau[i][i] -= pTerm;
  }

  /*--- GetViscousIncProjFlux, the sign of the residual is the opposite of the convective one. ---*/
  double proj[nVar];
  proj[0] = 0.0;
  for (int i = 0; i < nDim; ++i) {
    double f = 0.0;
    for (int d = 0; d < nDim; ++d) f += tau[d][i] * normal[d];
    proj[i + 1] = f;
  }
  double heat = 0.0;
  for (int d = 0; d < nDim; ++d) heat += conductivity * grad[nVar - 1][d] * normal[d];
  proj[nVar - 1] = a.setup.energy ? heat : 0.0;
  for (int v = 0; v < nVar; ++v) flux[v] = proj[v];

  if (!a.implicit || dist2 == 0.0) return;

  /*--- SetIncTauJacobian and GetViscousIncProjJacs: only the momentum rows, then the temperature entry. ---*/
  const double dist = sqrt(dist2);
  const double xi = viscosity / dist;
  double projVector = 0.0;
  for (int d = 0; d < nDim; ++d) projVector += edge[d] * normal[d];
  projVector = projVector / dist2;
  const double meanCp = 0.5 * (vi[nDim + 8] + vj[nDim + 8]);

  for (int i = 0; i < nDim; ++i) {
    for (int j = 0; j < nDim; ++j) {
      const double delta = (i == j) ? 1.0 : 0.0;
      const double entry = area * (-xi * (delta + unit[i] * unit[j] / 3.0));
      jacI[i + 1][j + 1] -= entry;
      jacJ[i + 1][j + 1] -= -entry;
    }
  }
  if (a.setup.energy) {
    jacI[nVar - 1][nVar - 1] -= -conductivity * projVector / meanCp;
    jacJ[nVar - 1][nVar - 1] -= conductivity * projVector / meanCp;
  }
}

/*!
 * One thread per edge of a colour. Two edges of a colour never share a point, so there are no races (the counter of
 * the non-physical reconstructions is per edge).
 */
template <int nDim, bool kCentered>
__global__ void IncEdgeAssemblyKernel(IncKernelArgs a, const uint32_t* __restrict__ colorEdges, size_t nColorEdges) {
  constexpr int nVar = nDim + 2;
  constexpr int nPrim = nDim + 10;
  constexpr int nGrad = nDim + 4;
  constexpr size_t blkSz = nVar * nVar;

  const size_t k = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (k >= nColorEdges) return;
  const size_t iEdge = colorEdges[k];
  const size_t iPoint = a.node0[iEdge], jPoint = a.node1[iEdge];

  const auto& view = a.view;
  const auto& setup = a.setup;

  double normal[nDim];
  for (int d = 0; d < nDim; ++d) normal[d] = view.normal(iEdge, d);

  double vi[nPrim], vj[nPrim];
  for (int v = 0; v < nPrim; ++v) {
    vi[v] = view.primitives(iPoint, v);
    vj[v] = view.primitives(jPoint, v);
  }

  if (setup.muscl) {
    double edge[nDim];
    for (int d = 0; d < nDim; ++d) edge[d] = view.coord(jPoint, d) - view.coord(iPoint, d);
    const bool vanAlbada = setup.limiterType == LIMITER::VAN_ALBADA_EDGE;
    const bool limited = setup.limiterType != LIMITER::NONE;
    const double kappa = setup.umusclKappa;

    for (int v = 0; v < nGrad; ++v) {
      const double delta = view.primitives(jPoint, v) - view.primitives(iPoint, v);
      double dotI = 0.0, dotJ = 0.0;
      for (int d = 0; d < nDim; ++d) dotI += view.gradRecon(iPoint, v, d) * edge[d];
      for (int d = 0; d < nDim; ++d) dotJ += view.gradRecon(jPoint, v, d) * edge[d];
      const double projI = a.umusclRamp * LimiterHelpers<double>::umusclProjection(dotI, delta, kappa);
      const double projJ = a.umusclRamp * LimiterHelpers<double>::umusclProjection(dotJ, delta, kappa);

      double limI = 1.0, limJ = 1.0;
      if (vanAlbada) {
        limI = delta * (projI + delta) / (projI * projI + delta * delta + EPS_INC);
        limJ = delta * (projJ + delta) / (projJ * projJ + delta * delta + EPS_INC);
      } else if (limited) {
        limI = view.limiter(iPoint, v);
        limJ = view.limiter(jPoint, v);
      }
      vi[v] = view.primitives(iPoint, v) + 0.5 * limI * projI;
      vj[v] = view.primitives(jPoint, v) - 0.5 * limJ * projJ;
    }

    /*--- Only the temperature and the density are checked (the dynamic pressure may be negative). ---*/
    if (setup.energy) {
      bool bad = vi[nDim + 1] < 0.0 || vj[nDim + 1] < 0.0 || vi[nDim + 2] < 0.0 || vj[nDim + 2] < 0.0;
      bad = ef::updateNonPhysicalEdgeCounter(view, iEdge, bad);
      if (bad) {
        for (int v = 0; v < nPrim; ++v) {
          vi[v] = view.primitives(iPoint, v);
          vj[v] = view.primitives(jPoint, v);
        }
      }
    }
  }

  double conv[nVar], jacI[nVar][nVar], jacJ[nVar][nVar];
  if constexpr (kCentered) {
    IncCentFlux<nDim>(a, iPoint, jPoint, vi, vj, normal, conv, jacI, jacJ);
  } else {
    IncFdsFlux<nDim>(setup, a.implicit, vi, vj, normal, conv, jacI, jacJ);
  }

  double visc[nVar];
  if (setup.viscous) IncViscousFlux<nDim>(a, iEdge, iPoint, jPoint, normal, visc, jacI, jacJ);

  double* resI = a.residual + iPoint * nVar;
  double* resJ = a.residual + jPoint * nVar;
  for (int v = 0; v < nVar; ++v) {
    resI[v] += conv[v];
    resJ[v] -= conv[v];
    if (setup.viscous) {
      resI[v] -= visc[v];
      resJ[v] += visc[v];
    }
  }
  if (a.massFlux != nullptr) a.massFlux[iEdge] = conv[0];

  if (a.implicit) {
    su2mixedfloat* bii = a.diagonal + iPoint * blkSz;
    su2mixedfloat* bjj = a.diagonal + jPoint * blkSz;
    su2mixedfloat* bij = a.upper + iEdge * blkSz;
    su2mixedfloat* bji = a.lower + static_cast<size_t>(a.edgeToLower[iEdge]) * blkSz;
    for (int i = 0; i < nVar; ++i) {
      for (int j = 0; j < nVar; ++j) {
        bii[i * nVar + j] += static_cast<su2mixedfloat>(jacI[i][j]);
        bjj[i * nVar + j] -= static_cast<su2mixedfloat>(jacJ[i][j]);
        bij[i * nVar + j] = static_cast<su2mixedfloat>(jacJ[i][j]);
        bji[i * nVar + j] = -static_cast<su2mixedfloat>(jacI[i][j]);
      }
    }
  }
}

template <int nDim, bool kCentered>
void LaunchIncColors(const IncKernelArgs& args, const uint32_t* colorEdges, const std::vector<size_t>& colorBegin,
                     std::vector<cudaEvent_t>* events) {
  const size_t nColor = colorBegin.size() - 1;
  if (events) gpuErrChk(cudaEventRecord((*events)[0]));
  for (size_t iColor = 0; iColor < nColor; ++iColor) {
    const size_t n = colorBegin[iColor + 1] - colorBegin[iColor];
    if (n > 0) {
      const unsigned blocks = static_cast<unsigned>((n + BLOCK_SIZE - 1) / BLOCK_SIZE);
      IncEdgeAssemblyKernel<nDim, kCentered><<<blocks, BLOCK_SIZE>>>(args, colorEdges + colorBegin[iColor], n);
    }
    if (events) gpuErrChk(cudaEventRecord((*events)[iColor + 1]));
  }
  gpuErrChk(cudaGetLastError());
}

}  // namespace

bool CEdgeFluxDevice::ComputeInc(const ef::IncEdgeSetup& setup, bool implicit, double umusclRamp,
                                 const ef::FlowView& deviceView, const ef::FlowView& hostView,
                                 const AssemblyTargets& targets, ClearMode clear, double* edgeMassFlux,
                                 EdgeFluxTiming* timing) {
  if (setup.nDim != 2 && setup.nDim != 3) return false;
  auto& s = *impl;
  const size_t nPoint = s.nPoint, nEdge = s.nEdge, nVar = setup.nDim + 2;
  if (nEdge == 0) return true;

  if (targets.residual == nullptr || (implicit && (targets.diagonal == nullptr || targets.lower == nullptr ||
                                                   targets.upper == nullptr))) {
    throw std::runtime_error("CEdgeFluxDevice::ComputeInc: a target of the assembly is missing.");
  }

  /*--- The view of the device: what is on the device, and the staging copies of what is not. ---*/
  const ef::FlowView& h = hostView;
  ef::FlowView v = deviceView;

  auto matrix = [&](ef::MatrixView<double>& dst, const ef::MatrixView<double>& src, Slot slot, size_t rows) {
    if (src.ptr != nullptr) dst = {s.staging[slot].Upload(src.ptr, rows * src.ld), src.ld};
  };
  auto matrix3 = [&](ef::Matrix3View<double>& dst, const ef::Matrix3View<double>& src, Slot slot) {
    if (src.ptr != nullptr) dst = {s.staging[slot].Upload(src.ptr, nPoint * src.ld), src.ld, src.inner};
  };

  const bool limiter = setup.muscl && setup.limiterType != LIMITER::NONE &&
                       setup.limiterType != LIMITER::VAN_ALBADA_EDGE;
  const bool counter = setup.muscl && setup.energy;

  matrix(v.normal, h.normal, SLOT_NORMAL, nEdge);
  matrix(v.coord, h.coord, SLOT_COORD, nPoint);
  matrix(v.primitives, h.primitives, SLOT_PRIMITIVES, nPoint);
  if (setup.muscl) matrix3(v.gradRecon, h.gradRecon, SLOT_GRAD_RECON);
  if (setup.viscous) matrix3(v.gradPrim, h.gradPrim, SLOT_GRAD_PRIM);
  if (limiter) matrix(v.limiter, h.limiter, SLOT_LIMITER, nPoint);

  /*--- The memory of the non-physical reconstructions, see Compute. ---*/
  if (counter && h.nonPhysCounter != nullptr) {
    if (s.resident && s.counterReady) {
      v.nonPhysCounter = s.counter.Get<int8_t>();
    } else {
      v.nonPhysCounter = s.counter.Upload(h.nonPhysCounter, nEdge);
      s.counterReady = true;
    }
  }
  if (setup.scheme != ef::IncFluxScheme::FDS) {
    auto vector = [&](ef::VectorView<double>& dst, const ef::VectorView<double>& src, Slot slot) {
      if (src.ptr != nullptr) dst = {s.staging[slot].Upload(src.ptr, nPoint)};
    };
    vector(v.lambda, h.lambda, SLOT_LAMBDA);
    if (setup.scheme == ef::IncFluxScheme::JST) {
      vector(v.sensor, h.sensor, SLOT_SENSOR);
      matrix(v.undivLaplacian, h.undivLaplacian, SLOT_LAPLACIAN, nPoint);
    }
    if (h.nNeighbor != nullptr) {
      if (s.resident && s.neighborsReady) {
        v.nNeighbor = s.staging[SLOT_N_NEIGHBOR].Get<unsigned short>();
      } else {
        v.nNeighbor = s.staging[SLOT_N_NEIGHBOR].Upload(h.nNeighbor, nPoint);
        s.neighborsReady = true;
      }
    }
  }

  if (counter && v.nonPhysCounter == nullptr) {
    throw std::runtime_error("CEdgeFluxDevice::ComputeInc: the counters of the non-physical edges are missing.");
  }

  double* dMassFlux = nullptr;
  if (edgeMassFlux != nullptr) {
    s.massFlux.Reserve(nEdge * sizeof(double));
    dMassFlux = s.massFlux.Get<double>();
  }

  if (clear != ClearMode::NONE) {
    gpuErrChk(cudaMemset(targets.residual, 0, nPoint * nVar * sizeof(double)));
    if (implicit) {
      gpuErrChk(cudaMemset(targets.diagonal, 0, nPoint * nVar * nVar * sizeof(su2mixedfloat)));
      if (clear == ClearMode::ALL) {
        gpuErrChk(cudaMemset(targets.lower, 0, targets.nnzLower * nVar * nVar * sizeof(su2mixedfloat)));
        gpuErrChk(cudaMemset(targets.upper, 0, targets.nnzUpper * nVar * nVar * sizeof(su2mixedfloat)));
      }
    }
  }

  IncKernelArgs args{setup, v, umusclRamp, implicit, s.node0.Get<unsigned long>(), s.node1.Get<unsigned long>(),
                     s.edgeToLower.Get<uint32_t>(), targets.residual, targets.diagonal, targets.lower, targets.upper,
                     dMassFlux};

  const size_t nColor = NumColors();
  std::vector<cudaEvent_t>* events = nullptr;
  if (timing != nullptr) {
    while (s.events.size() < nColor + 1) {
      cudaEvent_t event;
      gpuErrChk(cudaEventCreate(&event));
      s.events.push_back(event);
    }
    events = &s.events;
  }

  const uint32_t* colorEdges = s.colorEdges.Get<uint32_t>();
  if (setup.scheme == ef::IncFluxScheme::FDS) {
    if (setup.nDim == 2) LaunchIncColors<2, false>(args, colorEdges, s.colorBegin, events);
    else LaunchIncColors<3, false>(args, colorEdges, s.colorBegin, events);
  } else {
    if (setup.nDim == 2) LaunchIncColors<2, true>(args, colorEdges, s.colorBegin, events);
    else LaunchIncColors<3, true>(args, colorEdges, s.colorBegin, events);
  }

  /*--- Results to the host. The copies wait for the kernels (same stream). ---*/
  if (counter && h.nonPhysCounter != nullptr && !s.resident) {
    gpuErrChk(cudaMemcpy(h.nonPhysCounter, s.counter.Get<int8_t>(), nEdge * sizeof(int8_t), cudaMemcpyDeviceToHost));
    s.bytesDown += nEdge * sizeof(int8_t);
  }
  if (edgeMassFlux != nullptr && !s.resident) {
    gpuErrChk(cudaMemcpy(edgeMassFlux, dMassFlux, nEdge * sizeof(double), cudaMemcpyDeviceToHost));
    s.bytesDown += nEdge * sizeof(double);
  }
  gpuErrChk(cudaDeviceSynchronize());
  gpuErrChk(cudaGetLastError());

  if (timing != nullptr) {
    timing->perColor.resize(nColor);
    for (size_t iColor = 0; iColor < nColor; ++iColor) {
      gpuErrChk(cudaEventElapsedTime(&timing->perColor[iColor], s.events[iColor], s.events[iColor + 1]));
    }
    gpuErrChk(cudaEventElapsedTime(&timing->total, s.events[0], s.events[nColor]));
  }
  return true;
}

}  // namespace ef_device

#endif
