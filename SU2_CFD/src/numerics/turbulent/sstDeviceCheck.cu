/*!
 * \file sstDeviceCheck.cu
 * \brief Kernels that run the Menter SST numerics (edge flux, blending functions, eddy viscosity and source) on the
 *        device, one thread per edge or per point.
 * \note This is the proof that the SST numerics compile for the device, for the scalar type double, and the means of
 *       the unit tests to run them there. The solver does not use it.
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

#include "../../../../Common/include/basic_types/codi_host_only.hpp"

#include "../../../include/numerics/turbulent/sstDeviceCheck.hpp"

#ifdef SU2_ENABLE_GEOMETRY_DEVICE

#include "../../../../Common/include/linear_algebra/GPUComms.cuh"
#include "../../../include/gradients/greenGaussPoint.hpp"
#include "../../../include/variables/CEulerVariable.hpp"
#include "../../../include/variables/CIncEulerVariable.hpp"

namespace sst_device {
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
__global__ void EdgeFluxKernel(ScalarFluxOptions opt, sf::ScalarFluxParams params, EdgeFluxData view, size_t nEdge,
                               double* out) {
  const size_t iEdge = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (iEdge >= nEdge) return;

  using Scheme = sgpu::CScalarFlux_SST<double, Indices, nDim, 2>;
  const Indices idx(nDim, 0);
  const Scheme flux(params, idx);

  /*--- Both ends of the edge read the same data, as in the interior edge loop of the solver. ---*/
  const sgpu::EdgeSide<sf::ScalarNodesView> side{view.scalar, &view.flow, view.coord, view.gridVel};

  const unsigned long iPoint = view.edgeNodes[0][iEdge], jPoint = view.edgeNodes[1][iEdge];
  const auto normal = gatherVariables<nDim>(static_cast<unsigned long>(iEdge), view.normal);
  const double massFlux = opt.boundedScalar ? view.massFlux[iEdge] : 0.0;

  const auto res = flux.template ComputeFlux<gg::NoPreacc>(opt, iPoint, side, jPoint, side, normal, massFlux);

  double* o = out + 20 * iEdge;
  for (int i = 0; i < 2; ++i) {
    o[i] = res.flux_i(i);
    o[2 + i] = res.flux_j(i);
  }
  if (opt.implicit) {
    for (int i = 0; i < 2; ++i) {
      for (int j = 0; j < 2; ++j) {
        o[4 + 2 * i + j] = res.jac_ii(i, j);
        o[8 + 2 * i + j] = res.jac_ij(i, j);
        o[12 + 2 * i + j] = res.jac_ji(i, j);
        o[16 + 2 * i + j] = res.jac_jj(i, j);
      }
    }
  }
}

template <size_t nDim, class Indices>
void LaunchEdgeFlux(const ScalarFluxOptions& opt, const sf::ScalarFluxParams& params, const EdgeFluxData& dView,
                    size_t nEdge, double* out) {
  EdgeFluxKernel<nDim, Indices><<<NumBlocks(nEdge), BLOCK_SIZE>>>(opt, params, dView, nEdge, out);
  gpuErrChk(cudaGetLastError());
  gpuErrChk(cudaDeviceSynchronize());
}

/*============================================================================================================
 * Points.
 *============================================================================================================*/

__global__ void BlendingKernel(unsigned short nDim, double sigma_om2, double beta_star, double prod_lim_const,
                               PointData d, size_t nPoint, double* out) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= nPoint) return;

  const double* grad = d.gradient + 2 * nDim * i;
  SSTBlendingFunctions(nDim, grad, grad + nDim, d.k[i], d.omega[i], d.laminarViscosity[i], d.dist[i], d.density[i],
                       sigma_om2, beta_star, prod_lim_const, out[3 * i], out[3 * i + 1], out[3 * i + 2]);
}

__global__ void EddyViscosityKernel(bool v1994, double a1, PointData d, size_t nPoint, double* muT) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= nPoint) return;
  muT[i] = SSTEddyViscosity(v1994, d.density[i], a1, d.k[i], d.omega[i], d.vorticity + 3 * i, d.strainMag[i],
                            d.F2[i]);
}

__global__ void SourceKernel(SSTSourceConstants c, bool v1994, bool sust, PointData d, size_t nPoint,
                             double* residual, double* jacobian) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= nPoint) return;
  SSTSourceResidual(c, v1994, sust, d.density[i], d.eddyViscosity[i], d.k[i], d.omega[i], d.F1[i], d.strainMag[i],
                    d.dist[i], d.volume[i], residual + 2 * i, jacobian + 4 * i);
}

/*--- Device copies of the arrays of the point data, with the sizes that each function needs (zero: not copied). ---*/
struct DevicePointData {
  DeviceArray<double> k, omega, rho, mu, muT, dist, strain, volume, vorticity, gradient, F1, F2;
  PointData view;

  DevicePointData(const PointData& d, size_t n, unsigned nDim)
      : k(d.k, n), omega(d.omega, n), rho(d.density, n), mu(d.laminarViscosity, n), muT(d.eddyViscosity, n),
        dist(d.dist, n), strain(d.strainMag, n), volume(d.volume, n), vorticity(d.vorticity, 3 * n),
        gradient(d.gradient, 2 * nDim * n), F1(d.F1, n), F2(d.F2, n) {
    view.k = k.get();
    view.omega = omega.get();
    view.density = rho.get();
    view.laminarViscosity = mu.get();
    view.eddyViscosity = muT.get();
    view.dist = dist.get();
    view.strainMag = strain.get();
    view.volume = volume.get();
    view.vorticity = vorticity.get();
    view.gradient = gradient.get();
    view.F1 = F1.get();
    view.F2 = F2.get();
  }
};

}  // namespace

bool ComputeSSTEdgeFluxes(unsigned nDim, bool incompressible, const ScalarFluxOptions& opt,
                          const sf::ScalarFluxParams& params, const EdgeFluxData& data, size_t nEdge, size_t nPoint,
                          std::vector<double>& out) {
  if (nDim != 2 && nDim != 3) return false;
  out.assign(20 * nEdge, 0.0);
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
  DeviceArray<double> f1(data.scalar.f1.ptr, nPoint);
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
  d.scalar.f1.ptr = f1.get();
  d.flow.primitives.ptr = prim.get();
  d.flow.gradRecon.ptr = primGradRecon.get();
  d.flow.limiter.ptr = primLimiter.get();

  DeviceArray<double> dOut(20 * nEdge);

  if (nDim == 2) {
    if (incompressible) {
      LaunchEdgeFlux<2, CIncEulerVariable::CIndices<unsigned short>>(opt, params, d, nEdge, dOut.get());
    } else {
      LaunchEdgeFlux<2, CEulerVariable::CIndices<unsigned short>>(opt, params, d, nEdge, dOut.get());
    }
  } else {
    if (incompressible) {
      LaunchEdgeFlux<3, CIncEulerVariable::CIndices<unsigned short>>(opt, params, d, nEdge, dOut.get());
    } else {
      LaunchEdgeFlux<3, CEulerVariable::CIndices<unsigned short>>(opt, params, d, nEdge, dOut.get());
    }
  }
  dOut.ToHost(out.data());
  return true;
}

bool ComputeSSTBlending(unsigned nDim, double sigma_om2, double beta_star, double prod_lim_const, const PointData& data,
                        size_t nPoint, std::vector<double>& out) {
  if (nDim != 2 && nDim != 3) return false;
  out.assign(3 * nPoint, 0.0);
  if (nPoint == 0) return true;

  DevicePointData d(data, nPoint, nDim);
  DeviceArray<double> dOut(3 * nPoint);
  BlendingKernel<<<NumBlocks(nPoint), BLOCK_SIZE>>>(static_cast<unsigned short>(nDim), sigma_om2, beta_star,
                                                    prod_lim_const, d.view, nPoint, dOut.get());
  gpuErrChk(cudaGetLastError());
  gpuErrChk(cudaDeviceSynchronize());
  dOut.ToHost(out.data());
  return true;
}

bool ComputeSSTEddyViscosity(bool v1994, double a1, const PointData& data, size_t nPoint, std::vector<double>& muT) {
  muT.assign(nPoint, 0.0);
  if (nPoint == 0) return true;

  DevicePointData d(data, nPoint, 2);
  DeviceArray<double> dMuT(nPoint);
  EddyViscosityKernel<<<NumBlocks(nPoint), BLOCK_SIZE>>>(v1994, a1, d.view, nPoint, dMuT.get());
  gpuErrChk(cudaGetLastError());
  gpuErrChk(cudaDeviceSynchronize());
  dMuT.ToHost(muT.data());
  return true;
}

bool ComputeSSTSource(const SSTSourceConstants& constants, bool v1994, bool sust, const PointData& data, size_t nPoint,
                      std::vector<double>& residual, std::vector<double>& jacobian) {
  residual.assign(2 * nPoint, 0.0);
  jacobian.assign(4 * nPoint, 0.0);
  if (nPoint == 0) return true;

  DevicePointData d(data, nPoint, 2);
  DeviceArray<double> dRes(2 * nPoint), dJac(4 * nPoint);
  SourceKernel<<<NumBlocks(nPoint), BLOCK_SIZE>>>(constants, v1994, sust, d.view, nPoint, dRes.get(), dJac.get());
  gpuErrChk(cudaGetLastError());
  gpuErrChk(cudaDeviceSynchronize());
  dRes.ToHost(residual.data());
  dJac.ToHost(jacobian.data());
  return true;
}

}  // namespace sst_device

#endif
