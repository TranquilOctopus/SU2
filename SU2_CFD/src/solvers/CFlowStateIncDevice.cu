/*!
 * \file CFlowStateIncDevice.cu
 * \brief Device kernels of CFlowStateDevice for the density-based incompressible solver (Setup::incompressible).
 * \details Every kernel does what CIncEulerVariable/CIncNSVariable::SetPrimVar (with CConstantDensity, CIncIdealGas
 *          or CIncIdealGasPolynomial and their transport models), CIncEulerSolver::SetBeta_Parameter,
 *          SetRangePressure, SetTime_Step, SetPreconditioner (in PrepareImplicitIteration_impl and
 *          Explicit_Iteration_impl) and Source_Residual (body force and Boussinesq) do, in the order of the
 *          operations of the CPU. The rest of the object (rows exchanged with the host, old solution, truncation
 *          error, CFL adaption, reductions) is that of CFlowStateDevice.cu.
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

#include "../../include/solvers/CFlowStateDevice.hpp"

#ifdef SU2_ENABLE_GEOMETRY_DEVICE

#include <stdexcept>

#include "CFlowStateDeviceImpl.cuh"

namespace flow_gpu {

using namespace detail;

namespace {

/*--- Constants of the primitives kernel. ---*/
struct IncPrimitiveArgs {
  IncFluidParams fluid;
  bool viscous;
};

/*--- Temperature, density and specific heat from the enthalpy (CFluidModel::SetTDState_h). ---*/
__device__ void IncThermo(const IncFluidParams& f, double enthalpy, double& temperature, double& density, double& cp) {
  if (f.model != IncFluidParams::IDEAL_GAS_POLYNOMIAL) {
    cp = f.cp;
    temperature = enthalpy / f.cp + f.stdRefTemp;
    density = (f.model == IncFluidParams::IDEAL_GAS) ? f.pressure / (temperature * f.gasConstant) : f.density;
    return;
  }
  /*--- CIncIdealGasPolynomial: Newton-Raphson iterations, the specific heat is the one of the last iteration (at the
   *    temperature before its last correction). ---*/
  const double tolerance = 1e-5;
  double tempIter = 300.0, cpIter = 0.0, deltaTemp = 1e10;
  const int limit = 20;
  int counter = 0;
  while ((fabs(deltaTemp) > tolerance) && (counter++ < limit)) {
    cpIter = f.cpCoeffs[0];
    double enthalpyIter = f.cpCoeffs[0] * (tempIter - f.stdRefTemp);
    double ti = 1.0, tRefi = 1.0;
    for (int i = 1; i < IncFluidParams::N_POLY; ++i) {
      ti *= tempIter;
      tRefi *= f.stdRefTemp;
      cpIter += f.cpCoeffs[i] * ti;
      enthalpyIter += f.cpCoeffs[i] * (ti * tempIter - tRefi * f.stdRefTemp) / (i + 1);
    }
    deltaTemp = (enthalpy - enthalpyIter) / cpIter;
    tempIter += deltaTemp;
    if (tempIter < f.temperatureMin) {
      tempIter = f.temperatureMin;
      break;
    }
  }
  temperature = tempIter;
  cp = cpIter;
  density = f.pressure / (temperature * f.gasConstant);
}

__device__ double IncPolynomial(const double* coeffs, double t) {
  double value = coeffs[0], ti = 1.0;
  for (int i = 1; i < IncFluidParams::N_POLY; ++i) {
    ti *= t;
    value += coeffs[i] * ti;
  }
  return value;
}

/*--- One thread per point (halos too). ---*/
template <int nDim>
__global__ void IncPrimitivesKernel(IncPrimitiveArgs a, size_t nPoint, double* solution, const double* solutionOld,
                                    double* primitives, double* velocity2, const double* muT,
                                    unsigned int* nonPhysical) {
  constexpr int nVar = nDim + 2;
  constexpr int nPrim = nDim + 10;
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= nPoint) return;

  const IncFluidParams& f = a.fluid;
  double* u = solution + i * nVar;
  double* v = primitives + i * nPrim;

  v[0] = u[0];

  double temperature, density, cp;
  IncThermo(f, u[nDim + 1], temperature, density, cp);
  v[nDim + 1] = temperature;
  const bool badTemperature = (temperature <= f.temperatureMin) || (temperature >= f.temperatureMax);
  /*--- CIncNSVariable does not set (or check) the density when the temperature is out of bounds. ---*/
  bool badDensity = true;
  if (!a.viscous || !badTemperature) {
    v[nDim + 2] = density;
    badDensity = density <= 0.0;
  }

  if (badTemperature || badDensity) {
    /*--- Copy the old solution and recompute (the pressure of the primitives stays that of the rejected state, as on
     *    the CPU). ---*/
    for (int k = 0; k < nVar; ++k) u[k] = solutionOld[i * nVar + k];
    IncThermo(f, u[nDim + 1], temperature, density, cp);
    v[nDim + 1] = temperature;
    v[nDim + 2] = density;
    atomicAdd(nonPhysical, 1u);
  }

  double v2 = 0.0;
  for (int d = 0; d < nDim; ++d) {
    v[1 + d] = u[d + 1];
    v2 += v[1 + d] * v[1 + d];
  }
  velocity2[i] = v2;

  if (a.viscous) {
    double mu = 0.0;
    if (f.viscosity == IncFluidParams::CONSTANT_VISCOSITY) {
      mu = f.muConstant;
    } else if (f.viscosity == IncFluidParams::SUTHERLAND) {
      const double tRefInv = 1.0 / f.tRef;
      const double tNonDim = tRefInv * temperature;
      mu = f.muRef * tNonDim * sqrt(tNonDim) * ((f.tRef + f.sRef) / (temperature + f.sRef));
    } else {
      mu = IncPolynomial(f.muCoeffs, temperature);
    }
    const double eddy = (muT != nullptr) ? muT[i] : 0.0;
    v[nDim + 5] = mu;
    v[nDim + 6] = eddy;

    double kt = 0.0;
    switch (f.conductivity) {
      case IncFluidParams::CONSTANT_CONDUCTIVITY:
        kt = f.ktConstant;
        break;
      case IncFluidParams::CONSTANT_CONDUCTIVITY_RANS:
        kt = f.ktConstant + cp * eddy / f.prandtlTurb;
        break;
      case IncFluidParams::CONSTANT_PRANDTL:
        kt = mu * cp / f.prandtlLam;
        break;
      case IncFluidParams::CONSTANT_PRANDTL_RANS:
        kt = cp * ((mu / f.prandtlLam) + (eddy / f.prandtlTurb));
        break;
      case IncFluidParams::POLYNOMIAL_CONDUCTIVITY:
        kt = IncPolynomial(f.ktCoeffs, temperature);
        break;
      default:
        kt = IncPolynomial(f.ktCoeffs, temperature);
        kt += cp * eddy / f.prandtlTurb;
        break;
    }
    v[nDim + 7] = kt;
  }

  /*--- Cv = Cp for the three models (gamma = 1). ---*/
  v[nDim + 8] = cp;
  v[nDim + 9] = cp;
  v[nDim + 3] = u[nDim + 1];
}

/*--- Per block min and max of the values data[i*stride + offset], starting from the given ones. ---*/
__global__ void MinMaxKernel(size_t n, const double* data, size_t stride, size_t offset, double initMin, double initMax,
                             double* partialMin, double* partialMax) {
  __shared__ double sMin[REDUCE_BLOCK], sMax[REDUCE_BLOCK];
  double lo = initMin, hi = initMax;
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const double x = data[i * stride + offset];
    lo = (x < lo) ? x : lo;
    hi = (x > hi) ? x : hi;
  }
  sMin[threadIdx.x] = lo;
  sMax[threadIdx.x] = hi;
  __syncthreads();
  for (int s = REDUCE_BLOCK / 2; s > 0; s >>= 1) {
    if (threadIdx.x < s) {
      sMin[threadIdx.x] = (sMin[threadIdx.x + s] < sMin[threadIdx.x]) ? sMin[threadIdx.x + s] : sMin[threadIdx.x];
      sMax[threadIdx.x] = (sMax[threadIdx.x + s] > sMax[threadIdx.x]) ? sMax[threadIdx.x + s] : sMax[threadIdx.x];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    partialMin[blockIdx.x] = sMin[0];
    partialMax[blockIdx.x] = sMax[0];
  }
}

__global__ void SetColumnKernel(size_t n, double* data, size_t stride, size_t offset, double value) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) data[i * stride + offset] = value;
}

/*--- Inviscid and viscous spectral radius of the domain points from their edges (SetTime_Step_impl with the sound
 *    speed and LambdaVisc of CIncEulerSolver::SetTime_Step). ---*/
template <int nDim>
__global__ void IncTimeStepEdgesKernel(GeomRef g, size_t nPointDomain, const double* primitives, bool viscous,
                                       bool energy, double* lambdaInv, double* lambdaVisc) {
  constexpr int nPrim = nDim + 10;
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= nPointDomain) return;

  const double* vi = primitives + i * nPrim;
  double sumInv = 0.0, sumVisc = 0.0;
  for (auto k = g.nbrOuter[i]; k < g.nbrOuter[i + 1]; ++k) {
    const size_t j = g.nbrIdx[k];
    const double* n = g.normal + static_cast<size_t>(g.edgeIdx[k]) * nDim;
    const double* vj = primitives + j * nPrim;

    double area2 = 0.0;
    for (int d = 0; d < nDim; ++d) area2 += n[d] * n[d];
    double projI = 0.0, projJ = 0.0;
    for (int d = 0; d < nDim; ++d) projI += vi[1 + d] * n[d];
    for (int d = 0; d < nDim; ++d) projJ += vj[1 + d] * n[d];

    const double meanProjVel = 0.5 * (projI + projJ);
    const double meanSoundSpeed = sqrt(0.5 * (vi[nDim + 4] + vj[nDim + 4])) * sqrt(area2);
    sumInv += fabs(meanProjVel) + meanSoundSpeed;

    if (!viscous) continue;
    const double conductivity = 0.5 * (vi[nDim + 7] + vj[nDim + 7]);
    const double laminar = 0.5 * (vi[nDim + 5] + vj[nDim + 5]);
    const double eddy = 0.5 * (vi[nDim + 6] + vj[nDim + 6]);
    const double density = 0.5 * (vi[nDim + 2] + vj[nDim + 2]);
    const double cv = 0.5 * (vi[nDim + 9] + vj[nDim + 9]);
    const double lambda1 = (4.0 / 3.0) * (laminar + eddy);
    const double lambda2 = energy ? conductivity / cv : 0.0;
    sumVisc += ((lambda1 + lambda2) / density) * area2;
  }
  lambdaInv[i] = sumInv;
  if (viscous) lambdaVisc[i] = sumVisc;
}

/*--- The vertices of one marker add to the spectral radius of their (domain) points. ---*/
template <int nDim>
__global__ void IncTimeStepBoundaryKernel(size_t nVertex, const unsigned long* node, const double* vertexNormal,
                                          const uint8_t* domain, const double* primitives, bool viscous, bool energy,
                                          double* lambdaInv, double* lambdaVisc) {
  constexpr int nPrim = nDim + 10;
  const size_t k = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (k >= nVertex) return;
  const size_t i = node[k];
  if (!domain[i]) return;

  const double* n = vertexNormal + k * nDim;
  const double* vi = primitives + i * nPrim;
  double area2 = 0.0;
  for (int d = 0; d < nDim; ++d) area2 += n[d] * n[d];
  double proj = 0.0;
  for (int d = 0; d < nDim; ++d) proj += vi[1 + d] * n[d];
  const double soundSpeed = sqrt(vi[nDim + 4]) * sqrt(area2);
  lambdaInv[i] += fabs(proj) + soundSpeed;

  if (!viscous) return;
  const double lambda1 = (4.0 / 3.0) * (vi[nDim + 5] + vi[nDim + 6]);
  const double lambda2 = energy ? vi[nDim + 7] / vi[nDim + 9] : 0.0;
  lambdaVisc[i] += ((lambda1 + lambda2) / vi[nDim + 2]) * area2;
}

/*--- Spectral radius of the centered schemes (CIncEulerSolver::SetMax_Eigenvalue, SetMax_Eigenvalue_impl with the
 *    artificial sound speed), edges and vertices. ---*/
template <int nDim>
__global__ void IncLambdaEdgesKernel(GeomRef g, size_t nPointDomain, const double* primitives, double* lambda) {
  constexpr int nPrim = nDim + 10;
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= nPointDomain) return;
  const double* vi = primitives + i * nPrim;
  double sum = 0.0;
  for (auto k = g.nbrOuter[i]; k < g.nbrOuter[i + 1]; ++k) {
    const size_t j = g.nbrIdx[k];
    const double* n = g.normal + static_cast<size_t>(g.edgeIdx[k]) * nDim;
    const double* vj = primitives + j * nPrim;
    double area2 = 0.0;
    for (int d = 0; d < nDim; ++d) area2 += n[d] * n[d];
    double projI = 0.0, projJ = 0.0;
    for (int d = 0; d < nDim; ++d) projI += vi[1 + d] * n[d];
    for (int d = 0; d < nDim; ++d) projJ += vj[1 + d] * n[d];
    const double meanProjVel = 0.5 * (projI + projJ);
    const double meanSoundSpeed = sqrt(0.5 * (vi[nDim + 4] + vj[nDim + 4])) * sqrt(area2);
    sum += fabs(meanProjVel) + meanSoundSpeed;
  }
  lambda[i] = sum;
}

template <int nDim>
__global__ void IncLambdaBoundaryKernel(size_t nVertex, const unsigned long* node, const double* vertexNormal,
                                        const uint8_t* domain, const double* primitives, double* lambda) {
  constexpr int nPrim = nDim + 10;
  const size_t k = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (k >= nVertex) return;
  const size_t i = node[k];
  if (!domain[i]) return;
  const double* n = vertexNormal + k * nDim;
  const double* vi = primitives + i * nPrim;
  double area2 = 0.0;
  for (int d = 0; d < nDim; ++d) area2 += n[d] * n[d];
  double proj = 0.0;
  for (int d = 0; d < nDim; ++d) proj += vi[1 + d] * n[d];
  lambda[i] += fabs(proj) + sqrt(vi[nDim + 4]) * sqrt(area2);
}

/*--- Sensor of JST on the density (CIncEulerSolver::SetCentered_Dissipation_Sensor), zero for a constant density. A
 *    point of a physical boundary only takes the contributions of the other points of physical boundaries. ---*/
template <int nDim>
__global__ void IncSensorKernel(GeomRef g, size_t nPointDomain, const double* primitives, const uint8_t* physBoundary,
                                double* sensor) {
  constexpr int nPrim = nDim + 10;
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= nPointDomain) return;
  const bool boundaryI = physBoundary[i] != 0;
  const double di = primitives[i * nPrim + nDim + 2];
  double diff = 0.0, sum = 0.0;
  for (auto k = g.nbrOuter[i]; k < g.nbrOuter[i + 1]; ++k) {
    const size_t j = g.nbrIdx[k];
    if (boundaryI && !physBoundary[j]) continue;
    const double dj = primitives[j * nPrim + nDim + 2];
    diff += dj - di;
    sum += dj + di;
  }
  sensor[i] = fabs(diff) / sum;
}

/*--- CSolver::SetUndivided_Laplacian: differences of the solution (pressure, velocity, temperature), without the
 *    pressure correction of the compressible solver. ---*/
template <int nDim>
__global__ void IncLaplacianKernel(GeomRef g, size_t nPointDomain, const double* solution, const uint8_t* physBoundary,
                                   double* laplacian) {
  constexpr int nVar = nDim + 2;
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= nPointDomain) return;
  const bool boundaryI = physBoundary[i] != 0;
  double l[nVar];
  for (int v = 0; v < nVar; ++v) l[v] = 0.0;
  for (auto k = g.nbrOuter[i]; k < g.nbrOuter[i + 1]; ++k) {
    const size_t j = g.nbrIdx[k];
    if (boundaryI && !physBoundary[j]) continue;
    for (int v = 0; v < nVar; ++v) l[v] += solution[j * nVar + v] - solution[i * nVar + v];
  }
  for (int v = 0; v < nVar; ++v) laplacian[i * nVar + v] = l[v];
}

/*--- CIncEulerSolver::SetPreconditioner of one point: the preconditioner (implicit, delta = Vol/dt) or its inverse
 *    (explicit, delta unused). ---*/
template <int nDim>
__device__ void IncPreconditioner(const double* v, bool variableDensity, bool energy, bool implicit, double delta,
                                  double (&p)[nDim + 2][nDim + 2]) {
  constexpr int nVar = nDim + 2;
  const double density = v[nDim + 2], beta2 = v[nDim + 4], cp = v[nDim + 8];
  const double temperature = v[nDim + 1], enthalpy = v[nDim + 3];
  const double* vel = v + 1;
  const double dRhodh = variableDensity ? -density / (cp * temperature) : 0.0;

  for (int i = 0; i < nVar; ++i)
    for (int j = 0; j < nVar; ++j) p[i][j] = 0.0;

  if (implicit) {
    p[0][0] = 1.0 / beta2;
    for (int i = 0; i < nDim; ++i) p[i + 1][0] = vel[i] / beta2;
    p[nVar - 1][0] = energy ? enthalpy / beta2 : 0.0;
    for (int i = 0; i < nDim; ++i) p[i + 1][i + 1] = density;
    p[0][nVar - 1] = dRhodh;
    for (int i = 0; i < nDim; ++i) p[i + 1][nVar - 1] = vel[i] * dRhodh;
    p[nVar - 1][nVar - 1] = energy ? dRhodh * enthalpy + density : 1.0;
    for (int i = 0; i < nVar; ++i)
      for (int j = 0; j < nVar; ++j) p[i][j] = delta * p[i][j];
  } else {
    p[0][0] = enthalpy * beta2 * dRhodh / density + beta2;
    for (int i = 0; i < nDim; ++i) p[i + 1][0] = -1.0 * vel[i] / density;
    p[nVar - 1][0] = energy ? -1.0 * enthalpy / density : 0.0;
    for (int i = 0; i < nDim; ++i) p[i + 1][i + 1] = 1.0 / density;
    p[0][nVar - 1] = -1.0 * beta2 * dRhodh / density;
    p[nVar - 1][nVar - 1] = energy ? 1 / density : 0.0;
  }
}

/*--- As PrepareSystemKernel of the compressible solvers, with the preconditioner times Vol/dt on the diagonal. ---*/
template <int nDim, bool kTrunc>
__global__ void IncPrepareSystemKernel(GeomRef g, size_t nPoint, size_t nPointDomain, const double* deltaTime,
                                       const double* primitives, bool variableDensity, bool energy,
                                       su2mixedfloat* diagonal, double* residual, double* increment, double* truncError,
                                       double* partialSum, double* partialMax, unsigned long* partialIdx) {
  constexpr int nVar = nDim + 2;
  constexpr int nPrim = nDim + 10;
  constexpr int blk = nVar * nVar;
  __shared__ double sSum[nVar][REDUCE_BLOCK];
  __shared__ double sMax[nVar][REDUCE_BLOCK];
  __shared__ unsigned long sIdx[nVar][REDUCE_BLOCK];

  double sum[nVar], mx[nVar];
  unsigned long idx[nVar];
  for (int v = 0; v < nVar; ++v) {
    sum[v] = 0.0;
    mx[v] = 0.0;
    idx[v] = NO_POINT;
  }

  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < nPoint;
       i += static_cast<size_t>(gridDim.x) * blockDim.x) {
    double* r = residual + i * nVar;
    double* x = increment + i * nVar;
    if (i >= nPointDomain) {
      for (int v = 0; v < nVar; ++v) {
        r[v] = 0.0;
        x[v] = 0.0;
      }
      continue;
    }

    su2mixedfloat* d = diagonal + i * blk;
    const double dt = deltaTime[i];
    if (dt != 0.0) {
      const double vol = g.volume[i] + g.periodicVolume[i];
      double p[nVar][nVar];
      IncPreconditioner<nDim>(primitives + i * nPrim, variableDensity, energy, true, vol / dt, p);
      for (int v = 0; v < nVar; ++v)
        for (int w = 0; w < nVar; ++w) d[v * nVar + w] += static_cast<su2mixedfloat>(p[v][w]);
    } else {
      for (int k = 0; k < blk; ++k) d[k] = 0.0;
      for (int v = 0; v < nVar; ++v) d[v * (nVar + 1)] += 1.0;
      for (int v = 0; v < nVar; ++v) r[v] = 0.0;
      if constexpr (kTrunc) {
        for (int v = 0; v < nVar; ++v) truncError[i * nVar + v] = 0.0;
      }
    }

    for (int v = 0; v < nVar; ++v) {
      double rhs;
      if constexpr (kTrunc) {
        rhs = -(r[v] + truncError[i * nVar + v]);
      } else {
        rhs = -(r[v] + 0.0);
      }
      r[v] = rhs;
      x[v] = 0.0;
      const double a = fabs(rhs);
      sum[v] += a * a;
      if (a > mx[v]) {
        mx[v] = a;
        idx[v] = i;
      }
    }
  }

  for (int v = 0; v < nVar; ++v) {
    sSum[v][threadIdx.x] = sum[v];
    sMax[v][threadIdx.x] = mx[v];
    sIdx[v][threadIdx.x] = idx[v];
  }
  ReduceNorms<nVar>(sSum, sMax, sIdx, partialSum, partialMax, partialIdx);
}

/*--- Explicit update with the inverse preconditioner (CIncEulerSolver::Explicit_Iteration), the norms are those of the
 *    preconditioned residual. ---*/
template <int nDim, bool kTrunc>
__global__ void IncExplicitUpdateKernel(GeomRef g, size_t nPointDomain, const double* deltaTime, double alpha,
                                        const double* primitives, bool variableDensity, bool energy, double* solution,
                                        const double* solutionOld, const double* residual, const double* truncError,
                                        double* partialSum, double* partialMax, unsigned long* partialIdx) {
  constexpr int nVar = nDim + 2;
  constexpr int nPrim = nDim + 10;
  __shared__ double sSum[nVar][REDUCE_BLOCK];
  __shared__ double sMax[nVar][REDUCE_BLOCK];
  __shared__ unsigned long sIdx[nVar][REDUCE_BLOCK];

  double sum[nVar], mx[nVar];
  unsigned long idx[nVar];
  for (int v = 0; v < nVar; ++v) {
    sum[v] = 0.0;
    mx[v] = 0.0;
    idx[v] = NO_POINT;
  }

  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < nPointDomain;
       i += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const double vol = g.volume[i] + g.periodicVolume[i];
    const double delta = deltaTime[i] / vol;
    const double* r = residual + i * nVar;
    const double* uo = solutionOld + i * nVar;
    double* u = solution + i * nVar;

    double p[nVar][nVar];
    IncPreconditioner<nDim>(primitives + i * nPrim, variableDensity, energy, false, 1.0, p);

    for (int v = 0; v < nVar; ++v) {
      double res = 0.0;
      for (int w = 0; w < nVar; ++w) {
        double rw;
        if constexpr (kTrunc) {
          rw = r[w] + truncError[i * nVar + w];
        } else {
          rw = r[w] + 0.0;
        }
        res += p[v][w] * rw;
      }
      u[v] = uo[v] + (-res * delta * alpha);
      const double a = fabs(res);
      sum[v] += a * a;
      if (a > mx[v]) {
        mx[v] = a;
        idx[v] = i;
      }
    }
  }

  for (int v = 0; v < nVar; ++v) {
    sSum[v][threadIdx.x] = sum[v];
    sMax[v][threadIdx.x] = mx[v];
    sIdx[v][threadIdx.x] = idx[v];
  }
  ReduceNorms<nVar>(sSum, sMax, sIdx, partialSum, partialMax, partialIdx);
}

/*--- CVariable::AddSolution with an under-relaxation of 1. ---*/
__global__ void IncUpdateKernel(size_t n, double* solution, const double* solutionOld, const double* increment) {
  const size_t k = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (k < n) solution[k] = solutionOld[k] + increment[k];
}

/*--- CSourceIncBodyForce and CSourceBoussinesq of the domain points. The Boussinesq force takes its "temperature" from
 *    the last variable of the solution (the enthalpy), as the CPU does. ---*/
template <int nDim>
__global__ void IncSourceKernel(IncSetup s, size_t nPointDomain, const double* volume, const double* solution,
                                const double* primitives, double* residual) {
  constexpr int nVar = nDim + 2;
  constexpr int nPrim = nDim + 10;
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= nPointDomain) return;

  const double vol = volume[i];
  const double density = primitives[i * nPrim + nDim + 2];
  double* r = residual + i * nVar + 1;
  const double density0 = s.variableDensity ? s.densityFreeStream : 0.0;

  /*--- CConfig does not allow both. ---*/
  if (s.bodyForce) {
    for (int d = 0; d < nDim; ++d) r[d] += -vol * (density - density0) * s.bodyForceVector[d] / s.forceRef;
  } else if (s.boussinesq) {
    for (int d = 0; d < nDim; ++d) {
      const double gravity = (d == nDim - 1) ? -9.80665 : 0.0;
      r[d] += vol * density * (s.thermalExpansion * (solution[i * nVar + nDim + 1] - s.temperatureFreeStream)) *
              gravity / s.forceRef;
    }
  }
}

/*--- Min and max over the blocks of MinMaxKernel. ---*/
void MinMax(CFlowStateDevice::Impl& s, const double* data, size_t stride, size_t offset, double& lo, double& hi) {
  MinMaxKernel<<<REDUCE_GRID, REDUCE_BLOCK>>>(s.nPoint, data, stride, offset, lo, hi, s.partialA.get(),
                                              s.partialB.get());
  gpuErrChk(cudaGetLastError());
  std::vector<double> partialMin(REDUCE_GRID), partialMax(REDUCE_GRID);
  gpuErrChk(cudaMemcpy(partialMin.data(), s.partialA.get(), REDUCE_GRID * sizeof(double), cudaMemcpyDeviceToHost));
  gpuErrChk(cudaMemcpy(partialMax.data(), s.partialB.get(), REDUCE_GRID * sizeof(double), cudaMemcpyDeviceToHost));
  s.counters.scalarsDown += 2 * REDUCE_GRID * sizeof(double);
  for (int b = 0; b < REDUCE_GRID; ++b) {
    lo = (partialMin[b] < lo) ? partialMin[b] : lo;
    hi = (partialMax[b] > hi) ? partialMax[b] : hi;
  }
}

void RequireIncompressible(const CFlowStateDevice::Impl& s) {
  if (!s.setup.incompressible) throw std::logic_error("CFlowStateDevice: only for incompressible flow.");
}

/*--- CIncEulerSolver::SetResidual_DualTime on a static mesh: the conservatives of every time level with its density,
 *    without the energy equation its residual is not touched; the diagonal gets the term of the velocities and the
 *    temperature (not of the pressure). A null density history (constant density) means the current density. ---*/
template <int nDim, bool kSecond>
__global__ void IncDualTimeKernel(size_t nPointDomain, size_t nPrim, bool energy, const double* volume, double timeStep,
                                  const double* primitives, const double* solution, const double* solutionN,
                                  const double* solutionN1, const double* densityN, const double* densityN1,
                                  double* residual, su2mixedfloat* diagonal) {
  constexpr int nVar = nDim + 2;
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= nPointDomain) return;
  const double vol = volume[i];
  const double density = primitives[i * nPrim + nDim + 2];
  const double rhoN = densityN != nullptr ? densityN[i] : density;
  const double rhoN1 = densityN1 != nullptr ? densityN1[i] : density;

  for (int v = 0; v < nVar - (energy ? 0 : 1); ++v) {
    const size_t k = i * nVar + v;
    const double u = (v == 0) ? density : density * solution[k];
    const double uN = (v == 0) ? rhoN : rhoN * solutionN[k];
    if constexpr (kSecond) {
      const double uN1 = (v == 0) ? rhoN1 : rhoN1 * solutionN1[k];
      residual[k] += (3.0 * u - 4.0 * uN + 1.0 * uN1) * vol / (2.0 * timeStep);
    } else {
      residual[k] += (u - uN) * vol / timeStep;
    }
  }
  if (diagonal == nullptr) return;
  const double delta = (kSecond ? 1.5 : 1.0) * vol * density / timeStep;
  for (int v = 1; v < nVar; ++v) diagonal[i * nVar * nVar + v * (nVar + 1)] += static_cast<su2mixedfloat>(delta);
}

}  // namespace

namespace inc {

unsigned long ComputePrimitives(CFlowStateDevice::Impl& s, double* solution, const double* solutionOld,
                                double* primitives, double* velocity2) {
  const IncPrimitiveArgs a{s.setup.inc.fluid, s.setup.viscous};
  const double* muT = s.setup.turbulent ? s.muT.get() : nullptr;
  s.nonPhysical.Zero();
  if (s.nPoint > 0) {
    if (s.nDim == 2) {
      IncPrimitivesKernel<2><<<Blocks(s.nPoint), BLOCK_SIZE>>>(a, s.nPoint, solution, solutionOld, primitives,
                                                                 velocity2, muT, s.nonPhysical.get());
    } else {
      IncPrimitivesKernel<3><<<Blocks(s.nPoint), BLOCK_SIZE>>>(a, s.nPoint, solution, solutionOld, primitives,
                                                                 velocity2, muT, s.nonPhysical.get());
    }
    gpuErrChk(cudaGetLastError());
  }
  unsigned int count = 0;
  gpuErrChk(cudaMemcpy(&count, s.nonPhysical.get(), sizeof(count), cudaMemcpyDeviceToHost));
  s.counters.scalarsDown += sizeof(count);
  return count;
}

void LaunchTimeStepRadius(CFlowStateDevice::Impl& s, const double* primitives) {
  const GeomRef g = s.Geom();
  const bool viscous = s.setup.viscous, energy = s.setup.inc.energy;
  double* lambdaInv = s.lambdaInv.get();
  double* lambdaVisc = s.lambdaVisc.get();
  if (s.nPointDomain > 0) {
    if (s.nDim == 2) {
      IncTimeStepEdgesKernel<2><<<Blocks(s.nPointDomain), BLOCK_SIZE>>>(g, s.nPointDomain, primitives, viscous, energy,
                                                                        lambdaInv, lambdaVisc);
    } else {
      IncTimeStepEdgesKernel<3><<<Blocks(s.nPointDomain), BLOCK_SIZE>>>(g, s.nPointDomain, primitives, viscous, energy,
                                                                        lambdaInv, lambdaVisc);
    }
    gpuErrChk(cudaGetLastError());
  }
  for (size_t iMarker = 0; iMarker < s.geometry.GetnMarker(); ++iMarker) {
    const auto marker = s.geometry.GetMarker(iMarker);
    if (!MarkerContributesToSpectralRadius(marker.kindBC) || marker.nVertex == 0) continue;
    if (s.nDim == 2) {
      IncTimeStepBoundaryKernel<2><<<Blocks(marker.nVertex), BLOCK_SIZE>>>(
          marker.nVertex, marker.node, marker.normal, s.geometry.GetDomain(), primitives, viscous, energy, lambdaInv,
          lambdaVisc);
    } else {
      IncTimeStepBoundaryKernel<3><<<Blocks(marker.nVertex), BLOCK_SIZE>>>(
          marker.nVertex, marker.node, marker.normal, s.geometry.GetDomain(), primitives, viscous, energy, lambdaInv,
          lambdaVisc);
    }
    gpuErrChk(cudaGetLastError());
  }
}

void LaunchSpectralRadius(CFlowStateDevice::Impl& s, const double* primitives) {
  const GeomRef g = s.Geom();
  double* lambda = s.lambda.get();
  if (s.nPointDomain > 0) {
    if (s.nDim == 2) {
      IncLambdaEdgesKernel<2><<<Blocks(s.nPointDomain), BLOCK_SIZE>>>(g, s.nPointDomain, primitives, lambda);
    } else {
      IncLambdaEdgesKernel<3><<<Blocks(s.nPointDomain), BLOCK_SIZE>>>(g, s.nPointDomain, primitives, lambda);
    }
    gpuErrChk(cudaGetLastError());
  }
  for (size_t iMarker = 0; iMarker < s.geometry.GetnMarker(); ++iMarker) {
    const auto marker = s.geometry.GetMarker(iMarker);
    if (!MarkerContributesToSpectralRadius(marker.kindBC) || marker.nVertex == 0) continue;
    if (s.nDim == 2) {
      IncLambdaBoundaryKernel<2><<<Blocks(marker.nVertex), BLOCK_SIZE>>>(marker.nVertex, marker.node, marker.normal,
                                                                         s.geometry.GetDomain(), primitives, lambda);
    } else {
      IncLambdaBoundaryKernel<3><<<Blocks(marker.nVertex), BLOCK_SIZE>>>(marker.nVertex, marker.node, marker.normal,
                                                                         s.geometry.GetDomain(), primitives, lambda);
    }
    gpuErrChk(cudaGetLastError());
  }
}

void LaunchSensor(CFlowStateDevice::Impl& s, const double* primitives) {
  if (s.nPointDomain == 0) return;
  const GeomRef g = s.Geom();
  if (s.nDim == 2) {
    IncSensorKernel<2><<<Blocks(s.nPointDomain), BLOCK_SIZE>>>(g, s.nPointDomain, primitives, s.physBoundary.get(),
                                                               s.sensor.get());
  } else {
    IncSensorKernel<3><<<Blocks(s.nPointDomain), BLOCK_SIZE>>>(g, s.nPointDomain, primitives, s.physBoundary.get(),
                                                               s.sensor.get());
  }
  gpuErrChk(cudaGetLastError());
}

void LaunchLaplacian(CFlowStateDevice::Impl& s, const double* solution) {
  if (s.nPointDomain == 0) return;
  const GeomRef g = s.Geom();
  if (s.nDim == 2) {
    IncLaplacianKernel<2><<<Blocks(s.nPointDomain), BLOCK_SIZE>>>(g, s.nPointDomain, solution, s.physBoundary.get(),
                                                                  s.laplacian.get());
  } else {
    IncLaplacianKernel<3><<<Blocks(s.nPointDomain), BLOCK_SIZE>>>(g, s.nPointDomain, solution, s.physBoundary.get(),
                                                                  s.laplacian.get());
  }
  gpuErrChk(cudaGetLastError());
}

void LaunchPrepareSystem(CFlowStateDevice::Impl& s, su2mixedfloat* diagonal, double* residual, double* increment,
                         double* truncError, const double* primitives) {
  const GeomRef g = s.Geom();
#define SU2_INC_PREPARE_LAUNCH(DIM, TRUNC)                                                                   \
  IncPrepareSystemKernel<DIM, TRUNC><<<REDUCE_GRID, REDUCE_BLOCK>>>(                                         \
      g, s.nPoint, s.nPointDomain, s.deltaTime.get(), primitives, s.setup.inc.variableDensity,               \
      s.setup.inc.energy, diagonal, residual, increment, truncError, s.partialA.get(), s.partialB.get(),     \
      s.partialIdx.get())
  if (s.nDim == 2) {
    if (truncError != nullptr) SU2_INC_PREPARE_LAUNCH(2, true); else SU2_INC_PREPARE_LAUNCH(2, false);
  } else {
    if (truncError != nullptr) SU2_INC_PREPARE_LAUNCH(3, true); else SU2_INC_PREPARE_LAUNCH(3, false);
  }
#undef SU2_INC_PREPARE_LAUNCH
  gpuErrChk(cudaGetLastError());
}

void LaunchExplicitUpdate(CFlowStateDevice::Impl& s, double* solution, const double* solutionOld,
                          const double* residual, double alpha, const double* truncError, const double* primitives) {
  const GeomRef g = s.Geom();
#define SU2_INC_EXPLICIT_LAUNCH(DIM, TRUNC)                                                                  \
  IncExplicitUpdateKernel<DIM, TRUNC><<<REDUCE_GRID, REDUCE_BLOCK>>>(                                        \
      g, s.nPointDomain, s.deltaTime.get(), alpha, primitives, s.setup.inc.variableDensity,                  \
      s.setup.inc.energy, solution, solutionOld, residual, truncError, s.partialA.get(), s.partialB.get(),   \
      s.partialIdx.get())
  if (s.nDim == 2) {
    if (truncError != nullptr) SU2_INC_EXPLICIT_LAUNCH(2, true); else SU2_INC_EXPLICIT_LAUNCH(2, false);
  } else {
    if (truncError != nullptr) SU2_INC_EXPLICIT_LAUNCH(3, true); else SU2_INC_EXPLICIT_LAUNCH(3, false);
  }
#undef SU2_INC_EXPLICIT_LAUNCH
  gpuErrChk(cudaGetLastError());
}

void LaunchUpdate(CFlowStateDevice::Impl& s, double* solution, const double* solutionOld, const double* increment) {
  const size_t n = s.nPointDomain * s.nVar;
  if (n == 0) return;
  IncUpdateKernel<<<Blocks(n), BLOCK_SIZE>>>(n, solution, solutionOld, increment);
  gpuErrChk(cudaGetLastError());
}

}  // namespace inc

double CFlowStateDevice::MaxVelocity2(const double* velocity2) {
  auto& s = *impl;
  RequireIncompressible(s);
  double lo = 0.0, hi = 0.0;
  MinMax(s, velocity2, 1, 0, lo, hi);
  return hi;
}

void CFlowStateDevice::SetBetaInc2(double* primitives, double betaInc2) {
  auto& s = *impl;
  RequireIncompressible(s);
  if (s.nPoint == 0) return;
  SetColumnKernel<<<Blocks(s.nPoint), BLOCK_SIZE>>>(s.nPoint, primitives, s.nPrim, s.nDim + 4, betaInc2);
  gpuErrChk(cudaGetLastError());
}

PressureRange CFlowStateDevice::ComputePressureRange(const double* primitives) {
  auto& s = *impl;
  RequireIncompressible(s);
  PressureRange range;
  MinMax(s, primitives, s.nPrim, 0, range.min, range.max);
  return range;
}

namespace inc {

void LaunchDualTime(CFlowStateDevice::Impl& s, const double* solution, const double* primitives, double timeStep,
                    double* residual, su2mixedfloat* diagonal) {
  const double* volume = s.Geom().volume;
  const bool second = s.solutionTimeN1.size() != 0;
  const bool energy = s.setup.inc.energy;
#define SU2_DUAL_TIME_LAUNCH(DIM, SECOND)                                                                  \
  IncDualTimeKernel<DIM, SECOND><<<Blocks(s.nPointDomain), BLOCK_SIZE>>>(                                  \
      s.nPointDomain, s.nPrim, energy, volume, timeStep, primitives, solution, s.solutionTimeN.get(),      \
      s.solutionTimeN1.get(), s.densityTimeN.get(), s.densityTimeN1.get(), residual, diagonal)
  if (s.nDim == 2) {
    if (second) SU2_DUAL_TIME_LAUNCH(2, true); else SU2_DUAL_TIME_LAUNCH(2, false);
  } else {
    if (second) SU2_DUAL_TIME_LAUNCH(3, true); else SU2_DUAL_TIME_LAUNCH(3, false);
  }
#undef SU2_DUAL_TIME_LAUNCH
  gpuErrChk(cudaGetLastError());
}

}  // namespace inc

void CFlowStateDevice::AddSourceResidual(const double* solution, const double* primitives, double* residual) {
  auto& s = *impl;
  RequireIncompressible(s);
  const auto& inc = s.setup.inc;
  if ((!inc.bodyForce && !inc.boussinesq) || s.nPointDomain == 0) return;
  const double* volume = s.Geom().volume;
  if (s.nDim == 2) {
    IncSourceKernel<2><<<Blocks(s.nPointDomain), BLOCK_SIZE>>>(inc, s.nPointDomain, volume, solution, primitives,
                                                              residual);
  } else {
    IncSourceKernel<3><<<Blocks(s.nPointDomain), BLOCK_SIZE>>>(inc, s.nPointDomain, volume, solution, primitives,
                                                              residual);
  }
  gpuErrChk(cudaGetLastError());
}

}  // namespace flow_gpu

#endif  // SU2_ENABLE_GEOMETRY_DEVICE
