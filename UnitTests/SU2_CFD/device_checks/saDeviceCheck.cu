/*!
 * \file saDeviceCheck.cu
 * \brief Kernels that run the Spalart-Allmaras numerics (edge flux, source, eddy viscosity, vorticity and strain rate)
 *        on the device, one thread per edge or per point.
 * \note This is the proof that the SA numerics compile for the device, for the scalar type double, and the means of
 * testing them (UnitTests/SU2_CFD/numerics_sa_gpu.cpp), they do not take part in the solver yet. The kernels call the
 * same functions as the classes of the host: CScalarFlux_SA (its ComputeFlux, the update of the linear system stays on
 * the host), SASourceResidual and the policies of CSourceBase_TurbSA, SAEddyViscosity and the vorticity and strain
 * functions of numerics/flow/vorticity_strain.hpp, whose arguments are only data.
 * \author P. Gomes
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

#include "saDeviceCheck.hpp"

#ifdef SU2_ENABLE_GEOMETRY_DEVICE

#include "../../../Common/include/linear_algebra/GPUComms.cuh"
#include "../../../SU2_CFD/include/gradients/greenGaussPoint.hpp"
#include "../../../SU2_CFD/include/numerics/flow/vorticity_strain.hpp"
#include "../../../SU2_CFD/include/numerics/turbulent/turb_sa_eddy_viscosity.hpp"
#include "../../../SU2_CFD/include/numerics/turbulent/turb_sources.hpp"
#include "../../../SU2_CFD/include/variables/CEulerVariable.hpp"
#include "../../../SU2_CFD/include/variables/CIncEulerVariable.hpp"

namespace sa_device {
namespace {

constexpr int BLOCK_SIZE = 128;

inline unsigned NumBlocks(size_t n) { return static_cast<unsigned>((n + BLOCK_SIZE - 1) / BLOCK_SIZE); }

/*--- Device copy of an array of the host, released at the end of the scope. ---*/
template <class T>
class DeviceArray {
  T* ptr_ = nullptr;
  size_t n_ = 0;

 public:
  DeviceArray(const T* host, size_t n) : n_(n) {
    if (host == nullptr || n == 0) return;
    gpuErrChk(cudaMalloc(&ptr_, n * sizeof(T)));
    gpuErrChk(cudaMemcpy(ptr_, host, n * sizeof(T), cudaMemcpyHostToDevice));
  }
  explicit DeviceArray(size_t n) : n_(n) {
    if (n == 0) return;
    gpuErrChk(cudaMalloc(&ptr_, n * sizeof(T)));
    gpuErrChk(cudaMemset(ptr_, 0, n * sizeof(T)));
  }
  ~DeviceArray() { cudaFree(ptr_); }
  DeviceArray(const DeviceArray&) = delete;
  DeviceArray& operator=(const DeviceArray&) = delete;

  T* get() const { return ptr_; }
  void ToHost(T* host) const {
    if (ptr_ != nullptr) gpuErrChk(cudaMemcpy(host, ptr_, n_ * sizeof(T), cudaMemcpyDeviceToHost));
  }
};

/*============================================================================================================
 * Edge flux.
 *============================================================================================================*/

template <size_t nDim, class Indices>
__global__ void EdgeFluxKernel(ScalarFluxOptions opt, sf::ScalarFluxParams params, sgpu::SAEdgeParams sa, EdgeFluxData view,
                               size_t nEdge, double* out) {
  const size_t iEdge = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (iEdge >= nEdge) return;

  using Scheme = sgpu::CScalarFlux_SA<double, Indices, nDim, 1>;
  const Indices idx(nDim, 0);
  const Scheme flux(params, idx, sa);

  /*--- Both ends of the edge read the same data, as in the interior edge loop of the solver. ---*/
  const sgpu::EdgeSide<sf::ScalarNodesView> side{view.scalar, &view.flow, view.coord, view.gridVel};

  const unsigned long iPoint = view.edgeNodes[0][iEdge], jPoint = view.edgeNodes[1][iEdge];
  const auto normal = gatherVariables<nDim>(static_cast<unsigned long>(iEdge), view.normal);
  const double massFlux = opt.boundedScalar ? view.massFlux[iEdge] : 0.0;

  const auto res = flux.template ComputeFlux<gg::NoPreacc>(opt, iPoint, side, jPoint, side, normal, massFlux);

  double* o = out + 6 * iEdge;
  o[0] = res.flux_i(0);
  o[1] = res.flux_j(0);
  if (opt.implicit) {
    o[2] = res.jac_ii(0, 0);
    o[3] = res.jac_ij(0, 0);
    o[4] = res.jac_ji(0, 0);
    o[5] = res.jac_jj(0, 0);
  }
}

template <size_t nDim, class Indices>
void LaunchEdgeFlux(const ScalarFluxOptions& opt, const sf::ScalarFluxParams& params, const sgpu::SAEdgeParams& sa,
                    const EdgeFluxData& dView, size_t nEdge, double* out) {
  EdgeFluxKernel<nDim, Indices><<<NumBlocks(nEdge), BLOCK_SIZE>>>(opt, params, sa, dView, nEdge, out);
  gpuErrChk(cudaGetLastError());
  gpuErrChk(cudaDeviceSynchronize());
}

/*============================================================================================================
 * Source.
 *============================================================================================================*/

template <class Omega, class Ft2, class ModVort, class RFunc, class Terms>
__global__ void SourceKernel(unsigned short nDim, bool rotation, SourceData d, size_t nPoint, double* residual,
                             double* jacobian) {
  const size_t iPoint = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (iPoint >= nPoint) return;

  const RowView velGrad{d.velGrad + iPoint * nDim * nDim, nDim};
  const double nu = d.laminarViscosity[iPoint] / d.density[iPoint];

  SASourceResidual<Omega, Ft2, ModVort, RFunc, Terms>(rotation, d.nue[iPoint], nu, d.dist[iPoint], d.roughness[iPoint],
                                                      d.strainMag[iPoint], d.vorticity + 3 * iPoint, nDim, velGrad,
                                                      d.gradNue + nDim * iPoint, d.volume[iPoint], residual[iPoint],
                                                      jacobian[iPoint]);
}

template <class Omega, class Ft2, class ModVort, class RFunc, class Terms>
void LaunchSource(unsigned nDim, bool rotation, const SourceData& d, size_t nPoint, double* residual,
                  double* jacobian) {
  SourceKernel<Omega, Ft2, ModVort, RFunc, Terms><<<NumBlocks(nPoint), BLOCK_SIZE>>>(
      static_cast<unsigned short>(nDim), rotation, d, nPoint, residual, jacobian);
  gpuErrChk(cudaGetLastError());
  gpuErrChk(cudaDeviceSynchronize());
}

template <class Ft2>
bool DispatchSource(unsigned nDim, SAVariant variant, bool rotation, const SourceData& d, size_t nPoint,
                    double* residual, double* jacobian) {
  switch (variant) {
    case SAVariant::BASELINE:
      LaunchSource<detail::Omega::Bsl, Ft2, detail::ModVort::Bsl, detail::r::Bsl, detail::SourceTerms::Bsl>(
          nDim, rotation, d, nPoint, residual, jacobian);
      return true;
    case SAVariant::NEGATIVE:
      LaunchSource<detail::Omega::Bsl, Ft2, detail::ModVort::Neg, detail::r::Bsl, detail::SourceTerms::Neg>(
          nDim, rotation, d, nPoint, residual, jacobian);
      return true;
    case SAVariant::EDWARDS:
      LaunchSource<detail::Omega::Edw, Ft2, detail::ModVort::Edw, detail::r::Edw, detail::SourceTerms::Bsl>(
          nDim, rotation, d, nPoint, residual, jacobian);
      return true;
  }
  return false;
}

/*============================================================================================================
 * Eddy viscosity, vorticity and strain.
 *============================================================================================================*/

__global__ void EddyViscosityKernel(bool negativeSA, size_t nPoint, const double* rho, const double* mu,
                                    const double* nuHat, const double* roughness, const double* wallDistance,
                                    double* muT) {
  const size_t iPoint = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (iPoint >= nPoint) return;
  muT[iPoint] = SAEddyViscosity(negativeSA, rho[iPoint], mu[iPoint], nuHat[iPoint], roughness[iPoint],
                                wallDistance[iPoint]);
}

__global__ void VorticityStrainKernel(unsigned short nDim, bool axisymmetric, size_t nPoint, const double* velGrad,
                                      const double* vy, const double* y, double* vorticity, double* strainMag) {
  const size_t iPoint = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (iPoint >= nPoint) return;

  const RowView grad{velGrad + iPoint * nDim * nDim, nDim};
  ComputeVorticityAtPoint(nDim, grad, vorticity + 3 * iPoint);
  ComputeStrainMagAtPoint(nDim, axisymmetric, grad, vy[iPoint], y[iPoint], strainMag[iPoint]);
}

}  // namespace

bool ComputeSAEdgeFluxes(unsigned nDim, bool incompressible, const ScalarFluxOptions& opt,
                         const sf::ScalarFluxParams& params, const sgpu::SAEdgeParams& sa, const EdgeFluxData& data,
                         size_t nEdge, size_t nPoint, std::vector<double>& out) {
  if (nDim != 2 && nDim != 3) return false;
  out.assign(6 * nEdge, 0.0);
  if (nEdge == 0) return true;

  /*--- Device copy of the data, the views of the device have the same layout. ---*/

  EdgeFluxData d = data;

  DeviceArray<unsigned long> node0(data.edgeNodes[0], nEdge), node1(data.edgeNodes[1], nEdge);
  DeviceArray<double> normal(data.normal.ptr, nEdge * data.normal.ld);
  DeviceArray<double> massFlux(data.massFlux, nEdge);
  DeviceArray<double> coord(data.coord.ptr, nPoint * data.coord.ld);
  DeviceArray<double> gridVel(data.gridVel.ptr, nPoint * data.gridVel.ld);
  DeviceArray<double> solution(data.scalar.solution.ptr, nPoint * data.scalar.solution.ld);
  DeviceArray<double> gradient(data.scalar.gradient.ptr, nPoint * data.scalar.gradient.ld);
  DeviceArray<double> gradRecon(data.scalar.gradRecon.ptr, nPoint * data.scalar.gradRecon.ld);
  DeviceArray<double> limiter(data.scalar.limiter.ptr, nPoint * data.scalar.limiter.ld);
  DeviceArray<double> prim(data.flow.primitives.ptr, nPoint * data.flow.primitives.ld);
  DeviceArray<double> primGradRecon(data.flow.gradRecon.ptr, nPoint * data.flow.gradRecon.ld);
  DeviceArray<double> primLimiter(data.flow.limiter.ptr, nPoint * data.flow.limiter.ld);

  d.edgeNodes[0] = node0.get();
  d.edgeNodes[1] = node1.get();
  d.normal.ptr = normal.get();
  d.massFlux = massFlux.get();
  d.coord.ptr = coord.get();
  d.gridVel.ptr = gridVel.get();
  d.scalar.solution.ptr = solution.get();
  d.scalar.gradient.ptr = gradient.get();
  d.scalar.gradRecon.ptr = gradRecon.get();
  d.scalar.limiter.ptr = limiter.get();
  d.flow.primitives.ptr = prim.get();
  d.flow.gradRecon.ptr = primGradRecon.get();
  d.flow.limiter.ptr = primLimiter.get();

  DeviceArray<double> dOut(6 * nEdge);

  if (nDim == 2) {
    if (incompressible) {
      LaunchEdgeFlux<2, CIncEulerVariable::CIndices<unsigned short>>(opt, params, sa, d, nEdge, dOut.get());
    } else {
      LaunchEdgeFlux<2, CEulerVariable::CIndices<unsigned short>>(opt, params, sa, d, nEdge, dOut.get());
    }
  } else {
    if (incompressible) {
      LaunchEdgeFlux<3, CIncEulerVariable::CIndices<unsigned short>>(opt, params, sa, d, nEdge, dOut.get());
    } else {
      LaunchEdgeFlux<3, CEulerVariable::CIndices<unsigned short>>(opt, params, sa, d, nEdge, dOut.get());
    }
  }
  dOut.ToHost(out.data());
  return true;
}

bool ComputeSASource(unsigned nDim, SAVariant variant, bool ft2, bool rotation, const SourceData& data, size_t nPoint,
                     std::vector<double>& residual, std::vector<double>& jacobian) {
  if (nDim != 2 && nDim != 3) return false;
  residual.assign(nPoint, 0.0);
  jacobian.assign(nPoint, 0.0);
  if (nPoint == 0) return true;

  DeviceArray<double> nue(data.nue, nPoint), density(data.density, nPoint), mu(data.laminarViscosity, nPoint);
  DeviceArray<double> dist(data.dist, nPoint), roughness(data.roughness, nPoint), strain(data.strainMag, nPoint);
  DeviceArray<double> volume(data.volume, nPoint), vorticity(data.vorticity, 3 * nPoint);
  DeviceArray<double> velGrad(data.velGrad, nDim * nDim * nPoint), gradNue(data.gradNue, nDim * nPoint);
  DeviceArray<double> dRes(nPoint), dJac(nPoint);

  SourceData d;
  d.nue = nue.get();
  d.density = density.get();
  d.laminarViscosity = mu.get();
  d.dist = dist.get();
  d.roughness = roughness.get();
  d.strainMag = strain.get();
  d.volume = volume.get();
  d.vorticity = vorticity.get();
  d.velGrad = velGrad.get();
  d.gradNue = gradNue.get();

  const bool ok = ft2 ? DispatchSource<detail::ft2::Nonzero>(nDim, variant, rotation, d, nPoint, dRes.get(), dJac.get())
                      : DispatchSource<detail::ft2::Zero>(nDim, variant, rotation, d, nPoint, dRes.get(), dJac.get());
  if (!ok) return false;
  dRes.ToHost(residual.data());
  dJac.ToHost(jacobian.data());
  return true;
}

bool ComputeSAEddyViscosity(bool negativeSA, size_t nPoint, const double* rho, const double* mu, const double* nuHat,
                            const double* roughness, const double* wallDistance, std::vector<double>& muT) {
  muT.assign(nPoint, 0.0);
  if (nPoint == 0) return true;

  DeviceArray<double> dRho(rho, nPoint), dMu(mu, nPoint), dNu(nuHat, nPoint), dRough(roughness, nPoint);
  DeviceArray<double> dDist(wallDistance, nPoint), dMuT(nPoint);
  EddyViscosityKernel<<<NumBlocks(nPoint), BLOCK_SIZE>>>(negativeSA, nPoint, dRho.get(), dMu.get(), dNu.get(),
                                                         dRough.get(), dDist.get(), dMuT.get());
  gpuErrChk(cudaGetLastError());
  gpuErrChk(cudaDeviceSynchronize());
  dMuT.ToHost(muT.data());
  return true;
}

bool ComputeVorticityStrain(unsigned nDim, bool axisymmetric, size_t nPoint, const double* velGrad, const double* vy,
                            const double* y, std::vector<double>& vorticity, std::vector<double>& strainMag) {
  if (nDim != 2 && nDim != 3) return false;
  vorticity.assign(3 * nPoint, 0.0);
  strainMag.assign(nPoint, 0.0);
  if (nPoint == 0) return true;

  DeviceArray<double> dGrad(velGrad, nDim * nDim * nPoint), dVy(vy, nPoint), dY(y, nPoint);
  DeviceArray<double> dVort(3 * nPoint), dStrain(nPoint);
  VorticityStrainKernel<<<NumBlocks(nPoint), BLOCK_SIZE>>>(static_cast<unsigned short>(nDim), axisymmetric, nPoint,
                                                           dGrad.get(), dVy.get(), dY.get(), dVort.get(),
                                                           dStrain.get());
  gpuErrChk(cudaGetLastError());
  gpuErrChk(cudaDeviceSynchronize());
  dVort.ToHost(vorticity.data());
  dStrain.ToHost(strainMag.data());
  return true;
}

}  // namespace sa_device

#endif
