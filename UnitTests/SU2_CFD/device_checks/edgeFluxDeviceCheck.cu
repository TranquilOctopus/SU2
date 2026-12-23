/*!
 * \file edgeFluxDeviceCheck.cu
 * \brief Kernels that compute the compressible flow edge fluxes and Jacobians, one thread per edge.
 * \note This is the proof that the code of the SIMD numerics (numerics_simd/device) compiles for the device,
 * for the scalar type double, and the means of testing it (UnitTests/SU2_CFD/numerics_simd_gpu.cpp), it does not
 * take part in the solver yet. The kernels call the same functions as the numerics classes of the host,
 * ef::upwindEdgeFlux and ef::centeredEdgeFlux, whose arguments are only data (ef::FlowParams and ef::FlowView).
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

#include "edgeFluxDeviceCheck.hpp"

#ifdef SU2_ENABLE_GEOMETRY_DEVICE

#include "../../../Common/include/linear_algebra/GPUComms.cuh"
#include "../../../SU2_CFD/include/gradients/greenGaussPoint.hpp"
#include "../../../SU2_CFD/include/numerics_simd/device/convection/upwind_flux.hpp"
#include "../../../SU2_CFD/include/numerics_simd/device/convection/centered_flux.hpp"
#include "../../../SU2_CFD/include/numerics_simd/device/diffusion/viscous_terms.hpp"

namespace ef_device {
namespace {

constexpr int BLOCK_SIZE = 128;

/*--- Without the UQ, which is host only. ---*/
template <size_t nDim>
using ViscousTerms = ef::CompressibleViscousTerms<nDim, ef::IdealGasThermo, false>;

/*--- One thread per edge, the body is the function shared with the CPU. ---*/
template <size_t nDim, class Flux, class Terms, bool Upwind>
__global__ void EdgeFluxKernel(ef::FlowParams params, bool implicit, double umusclRamp, ef::FlowView view,
                               size_t nEdge, double* flux, double* jacI, double* jacJ) {
  constexpr size_t nVar = nDim + 2;

  const size_t iEdge = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (iEdge >= nEdge) return;

  Vector<double, nVar> f;
  Matrix<double, nVar, nVar> ji, jj;
  if constexpr (Upwind) {
    ef::upwindEdgeFlux<double, nDim, Flux, Terms, gg::NoPreacc>(iEdge, params, implicit, umusclRamp, view, f, ji, jj);
  } else {
    ef::centeredEdgeFlux<double, nDim, Flux, Terms, gg::NoPreacc>(iEdge, params, implicit, view, f, ji, jj);
  }

  for (size_t iVar = 0; iVar < nVar; ++iVar) {
    flux[iEdge * nVar + iVar] = f(iVar);
    if (implicit) {
      for (size_t jVar = 0; jVar < nVar; ++jVar) {
        jacI[iEdge * nVar * nVar + iVar * nVar + jVar] = ji(iVar, jVar);
        jacJ[iEdge * nVar * nVar + iVar * nVar + jVar] = jj(iVar, jVar);
      }
    }
  }
}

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
  ~DeviceArray() { cudaFree(ptr_); }
  DeviceArray(const DeviceArray&) = delete;
  DeviceArray& operator=(const DeviceArray&) = delete;

  T* get() const { return ptr_; }
  void ToHost(T* host) const {
    if (ptr_ != nullptr) gpuErrChk(cudaMemcpy(host, ptr_, n_ * sizeof(T), cudaMemcpyDeviceToHost));
  }
};

template <size_t nDim, class Flux, class Terms, bool Upwind>
void Launch(const ef::FlowParams& params, bool implicit, double umusclRamp, const ef::FlowView& dView, size_t nEdge,
            double* flux, double* jacI, double* jacJ) {
  const unsigned blocks = static_cast<unsigned>((nEdge + BLOCK_SIZE - 1) / BLOCK_SIZE);
  EdgeFluxKernel<nDim, Flux, Terms, Upwind><<<blocks, BLOCK_SIZE>>>(params, implicit, umusclRamp, dView, nEdge, flux,
                                                                    jacI, jacJ);
  gpuErrChk(cudaGetLastError());
  gpuErrChk(cudaDeviceSynchronize());
}

template <size_t nDim>
bool Dispatch(Scheme scheme, bool viscous, const ef::FlowParams& params, bool implicit, double umusclRamp,
              const ef::FlowView& dView, size_t nEdge, double* flux, double* jacI, double* jacJ) {
  using NoTerms = ef::NoViscousTerms<nDim>;
  switch (scheme) {
    case Scheme::ROE:
      if (viscous) {
        Launch<nDim, ef::RoeFlux<nDim>, ViscousTerms<nDim>, true>(params, implicit, umusclRamp, dView, nEdge, flux, jacI, jacJ);
      } else {
        Launch<nDim, ef::RoeFlux<nDim>, NoTerms, true>(params, implicit, umusclRamp, dView, nEdge, flux, jacI, jacJ);
      }
      return true;
    case Scheme::MSW:
      if (viscous) return false;
      Launch<nDim, ef::MSWFlux<nDim>, NoTerms, true>(params, implicit, umusclRamp, dView, nEdge, flux, jacI, jacJ);
      return true;
    case Scheme::JST:
      if (viscous) {
        Launch<nDim, ef::JSTFlux<nDim>, ViscousTerms<nDim>, false>(params, implicit, umusclRamp, dView, nEdge, flux, jacI, jacJ);
      } else {
        Launch<nDim, ef::JSTFlux<nDim>, NoTerms, false>(params, implicit, umusclRamp, dView, nEdge, flux, jacI, jacJ);
      }
      return true;
    case Scheme::JST_KE:
      if (viscous) return false;
      Launch<nDim, ef::JSTkeFlux<nDim>, NoTerms, false>(params, implicit, umusclRamp, dView, nEdge, flux, jacI, jacJ);
      return true;
    case Scheme::JST_MAT:
      if (viscous) return false;
      Launch<nDim, ef::JSTmatFlux<nDim>, NoTerms, false>(params, implicit, umusclRamp, dView, nEdge, flux, jacI, jacJ);
      return true;
    case Scheme::LAX:
      if (viscous) return false;
      Launch<nDim, ef::LaxFlux<nDim>, NoTerms, false>(params, implicit, umusclRamp, dView, nEdge, flux, jacI, jacJ);
      return true;
    case Scheme::SLAU:
    case Scheme::SLAU2:
      /*--- Tested with the kernel of the solver (CEdgeFluxDevice). ---*/
      return false;
  }
  return false;
}

}  // namespace

bool ComputeEdgeFluxes(unsigned nDim, Scheme scheme, bool viscous, const ef::FlowParams& params, bool implicit,
                       double umusclRamp, const ef::FlowView& view, size_t nEdge, size_t nPoint,
                       std::vector<double>& flux, std::vector<double>& jac_i, std::vector<double>& jac_j) {
  if (nDim != 2 && nDim != 3) return false;
  if (nEdge == 0) return true;

  const size_t nVar = nDim + 2;

  /*--- Device copy of the data, the view of the device has the same layout. ---*/

  ef::FlowView dView = view;

  DeviceArray<unsigned long> node0(view.edgeNodes[0], nEdge), node1(view.edgeNodes[1], nEdge);
  DeviceArray<double> normal(view.normal.ptr, nEdge * view.normal.ld);
  DeviceArray<double> coord(view.coord.ptr, nPoint * view.coord.ld);
  DeviceArray<double> prim(view.primitives.ptr, nPoint * view.primitives.ld);
  DeviceArray<double> gradRecon(view.gradRecon.ptr, nPoint * view.gradRecon.ld);
  DeviceArray<double> gradPrim(view.gradPrim.ptr, nPoint * view.gradPrim.ld);
  DeviceArray<double> limiter(view.limiter.ptr, nPoint * view.limiter.ld);
  DeviceArray<double> lambda(view.lambda.ptr, nPoint);
  DeviceArray<double> sensor(view.sensor.ptr, nPoint);
  DeviceArray<double> lapl(view.undivLaplacian.ptr, nPoint * view.undivLaplacian.ld);
  DeviceArray<double> roeDissip(view.roeDissip.ptr, nPoint);
  DeviceArray<double> gridVel(view.gridVel.ptr, nPoint * view.gridVel.ld);
  DeviceArray<double> tauWall(view.tauWall.ptr, nPoint);
  DeviceArray<double> turb(view.turbSolution.ptr, nPoint * view.turbSolution.ld);
  DeviceArray<double> secondary(view.secondary.ptr, nPoint * view.secondary.ld);
  DeviceArray<unsigned short> nNeighbor(view.nNeighbor, nPoint);
  DeviceArray<uint8_t> outlier(view.outlier, nPoint);
  DeviceArray<int8_t> counter(view.nonPhysCounter, nEdge);

  dView.edgeNodes[0] = node0.get();
  dView.edgeNodes[1] = node1.get();
  dView.normal.ptr = normal.get();
  dView.coord.ptr = coord.get();
  dView.primitives.ptr = prim.get();
  dView.gradRecon.ptr = gradRecon.get();
  dView.gradPrim.ptr = gradPrim.get();
  dView.limiter.ptr = limiter.get();
  dView.lambda.ptr = lambda.get();
  dView.sensor.ptr = sensor.get();
  dView.undivLaplacian.ptr = lapl.get();
  dView.roeDissip.ptr = roeDissip.get();
  dView.gridVel.ptr = gridVel.get();
  dView.tauWall.ptr = tauWall.get();
  dView.turbSolution.ptr = turb.get();
  dView.secondary.ptr = secondary.get();
  dView.nNeighbor = nNeighbor.get();
  dView.outlier = outlier.get();
  dView.nonPhysCounter = counter.get();

  std::vector<double> zeroF(nEdge * nVar, 0.0), zeroJ(nEdge * nVar * nVar, 0.0);
  DeviceArray<double> dFlux(zeroF.data(), zeroF.size());
  DeviceArray<double> dJacI(zeroJ.data(), zeroJ.size());
  DeviceArray<double> dJacJ(zeroJ.data(), zeroJ.size());

  const bool ok = (nDim == 2) ? Dispatch<2>(scheme, viscous, params, implicit, umusclRamp, dView, nEdge, dFlux.get(), dJacI.get(),
                                dJacJ.get())
                              : Dispatch<3>(scheme, viscous, params, implicit, umusclRamp, dView, nEdge, dFlux.get(), dJacI.get(),
                                dJacJ.get());
  if (!ok) return false;

  flux.resize(zeroF.size());
  jac_i.resize(zeroJ.size());
  jac_j.resize(zeroJ.size());
  dFlux.ToHost(flux.data());
  dJacI.ToHost(jac_i.data());
  dJacJ.ToHost(jac_j.data());
  /*--- The memory of the non-physical reconstructions is updated. ---*/
  counter.ToHost(view.nonPhysCounter);
  return true;
}

}  // namespace ef_device

#endif
