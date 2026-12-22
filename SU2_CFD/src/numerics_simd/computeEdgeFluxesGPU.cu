/*!
 * \file computeEdgeFluxesGPU.cu
 * \brief Device edge kernel of the compressible flow, see computeEdgeFluxesGPU.hpp.
 * \note The kernels call the same functions as the numerics classes of the host (ef::upwindEdgeFlux and
 * ef::centeredEdgeFlux, whose arguments are only data: ef::FlowParams and ef::FlowView), one edge per thread, with
 * the scalar type double, and add the result to the residual and the blocks of the matrix like
 * CSysVector::UpdateBlocks and CSysMatrix::SetBlocks do for a pack of edges of one colour.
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

#include "../../include/numerics_simd/flow/computeEdgeFluxesGPU.hpp"

#ifdef SU2_ENABLE_GEOMETRY_DEVICE

#include <algorithm>
#include <array>
#include <stdexcept>
#include <string>

#include "../../../Common/include/linear_algebra/GPUComms.cuh"
#include "../../../Common/include/toolboxes/CStartupProfile.hpp"
#include "../../include/gradients/greenGaussPoint.hpp"
#include "../../include/numerics_simd/flow/convection/upwind_flux.hpp"
#include "../../include/numerics_simd/flow/convection/centered_flux.hpp"
#include "../../include/numerics_simd/flow/diffusion/viscous_terms.hpp"

namespace ef_device {
namespace {

constexpr int BLOCK_SIZE = 128;

/*--- Without the UQ, which is host only. ---*/
template <size_t nDim>
using ViscousTerms = ef::CompressibleViscousTerms<nDim, ef::IdealGasThermo, false>;

/*--- What every launch of a call has in common. ---*/
struct KernelArgs {
  ef::FlowParams params;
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

/*!
 * One thread per edge of a colour: the flux and Jacobians (the function shared with the CPU), then the update of
 * the residual and the matrix. Two edges of a colour never share a point, so there are no races. The updates are
 * those of CSysVector::UpdateBlocks (+ to i, - to j) and CSysMatrix::SetBlocks (the SIMD overload): the diagonal
 * blocks accumulate (D_i - (-jac_i), D_j - jac_j), the off-diagonal blocks are overwritten (U = jac_j, L = -jac_i).
 */
template <size_t nDim, class Flux, class Terms, bool Upwind>
__global__ void EdgeAssemblyKernel(KernelArgs a, const uint32_t* __restrict__ colorEdges, size_t nColorEdges) {
  constexpr size_t nVar = nDim + 2;
  constexpr size_t blkSz = nVar * nVar;

  const size_t k = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (k >= nColorEdges) return;
  const size_t iEdge = colorEdges[k];

  Vector<double, nVar> f;
  Matrix<double, nVar, nVar> ji, jj;
  if constexpr (Upwind) {
    ef::upwindEdgeFlux<double, nDim, Flux, Terms, gg::NoPreacc>(iEdge, a.params, a.implicit, a.umusclRamp, a.view, f, ji,
                                                                jj);
  } else {
    ef::centeredEdgeFlux<double, nDim, Flux, Terms, gg::NoPreacc>(iEdge, a.params, a.implicit, a.view, f, ji, jj);
  }

  const size_t iPoint = a.node0[iEdge], jPoint = a.node1[iEdge];

  double* resI = a.residual + iPoint * nVar;
  double* resJ = a.residual + jPoint * nVar;
  for (size_t iVar = 0; iVar < nVar; ++iVar) {
    resI[iVar] += f(iVar);
    resJ[iVar] -= f(iVar);
  }
  if (a.massFlux != nullptr) a.massFlux[iEdge] = f(0);

  if (a.implicit) {
    su2mixedfloat* bii = a.diagonal + iPoint * blkSz;
    su2mixedfloat* bjj = a.diagonal + jPoint * blkSz;
    su2mixedfloat* bij = a.upper + iEdge * blkSz;
    su2mixedfloat* bji = a.lower + static_cast<size_t>(a.edgeToLower[iEdge]) * blkSz;
    for (size_t iVar = 0; iVar < nVar; ++iVar) {
      for (size_t jVar = 0; jVar < nVar; ++jVar) {
        const double negJacI = -ji(iVar, jVar);
        bii[iVar * nVar + jVar] -= static_cast<su2mixedfloat>(negJacI);
        bjj[iVar * nVar + jVar] -= static_cast<su2mixedfloat>(jj(iVar, jVar));
        bij[iVar * nVar + jVar] = static_cast<su2mixedfloat>(jj(iVar, jVar));
        bji[iVar * nVar + jVar] = static_cast<su2mixedfloat>(negJacI);
      }
    }
  }
}

/*--- Device buffer that only grows. ---*/
class DeviceBuffer {
  void* ptr_ = nullptr;
  size_t bytes_ = 0;
  size_t uploaded_ = 0;

 public:
  /*--- Bytes copied to the buffer by Upload since it was created. ---*/
  size_t Uploaded() const { return uploaded_; }

  DeviceBuffer() = default;
  ~DeviceBuffer() { cudaFree(ptr_); }
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;

  void Reserve(size_t bytes) {
    if (bytes <= bytes_) return;
    cudaFree(ptr_);
    ptr_ = nullptr;
    bytes_ = 0;
    gpuErrChk(cudaMalloc(&ptr_, bytes));
    bytes_ = bytes;
  }
  template <class T>
  T* Get() const {
    return static_cast<T*>(ptr_);
  }
  template <class T>
  T* Upload(const T* host, size_t n) {
    Reserve(n * sizeof(T));
    if (n > 0) gpuErrChk(cudaMemcpy(ptr_, host, n * sizeof(T), cudaMemcpyHostToDevice));
    uploaded_ += n * sizeof(T);
    return Get<T>();
  }
};

/*--- The arrays that the kernel of a scheme reads (what the others do not read is not staged). ---*/
struct FieldUse {
  bool reconstruction, limiter, viscousGradient, lambda, sensor, laplacian, roeDissipation, gridVelocity, wallShear,
      numNeighbors, outlierAndCounter;
};

bool IsUpwindScheme(ef::FluxScheme scheme) { return scheme == ef::FluxScheme::ROE || scheme == ef::FluxScheme::MSW; }

FieldUse FieldsRead(const ef::EdgeKernelSetup& setup) {
  const auto scheme = setup.scheme;
  const bool upwind = IsUpwindScheme(scheme);
  const auto& p = setup.params;
  FieldUse use{};
  use.reconstruction = upwind && p.muscl;
  /*--- The edge limiter is computed from the reconstruction, only the point limiters are read. ---*/
  use.limiter = use.reconstruction && p.limiterType != LIMITER::NONE && p.limiterType != LIMITER::VAN_ALBADA_EDGE;
  use.outlierAndCounter = use.reconstruction;
  use.viscousGradient = setup.viscous;
  use.wallShear = setup.viscous && p.wallFun;
  use.gridVelocity = p.dynamicGrid;
  use.roeDissipation = scheme == ef::FluxScheme::ROE && p.roeLowDiss != NO_ROELOWDISS;
  /*--- The pressure sensor: MSW (switch to SW), JST, JST_KE and JST_MAT. The spectral radius: JST, JST_KE and LAX
   *    (JST_MAT scales its dissipation with the eigenvalues of the edge). The Laplacian: JST and JST_MAT. ---*/
  use.sensor = use.roeDissipation || scheme == ef::FluxScheme::MSW || scheme == ef::FluxScheme::JST ||
               scheme == ef::FluxScheme::JST_KE || scheme == ef::FluxScheme::JST_MAT;
  use.lambda = scheme == ef::FluxScheme::JST || scheme == ef::FluxScheme::JST_KE || scheme == ef::FluxScheme::LAX;
  use.laplacian = scheme == ef::FluxScheme::JST || scheme == ef::FluxScheme::JST_MAT;
  use.numNeighbors = !upwind;
  return use;
}

/*--- Every edge is in one colour, and no two edges of a colour share a point. ---*/
bool ValidColoring(const std::vector<EdgeColor>& colors, size_t nPoint, size_t nEdge, const unsigned long* node0,
                   const unsigned long* node1) {
  std::vector<uint32_t> lastColor(nPoint, UINT32_MAX);
  std::vector<char> seen(nEdge, 0);
  size_t total = 0;
  for (size_t iColor = 0; iColor < colors.size(); ++iColor) {
    for (size_t k = 0; k < colors[iColor].size; ++k) {
      const size_t iEdge = colors[iColor].edges[k];
      if (iEdge >= nEdge || seen[iEdge]) return false;
      seen[iEdge] = 1;
      ++total;
      for (const unsigned long iPoint : {node0[iEdge], node1[iEdge]}) {
        if (iPoint >= nPoint || lastColor[iPoint] == iColor) return false;
        lastColor[iPoint] = static_cast<uint32_t>(iColor);
      }
    }
  }
  return total == nEdge;
}

/*--- First fit colouring, in the order of the edges. ---*/
std::vector<std::vector<uint32_t>> GreedyColoring(size_t nPoint, size_t nEdge, const unsigned long* node0,
                                                  const unsigned long* node1) {
  constexpr size_t nWords = 4;
  std::vector<std::array<uint64_t, nWords>> used(nPoint);
  for (auto& u : used) u.fill(0);
  std::vector<std::vector<uint32_t>> colors;
  for (size_t iEdge = 0; iEdge < nEdge; ++iEdge) {
    auto& ui = used[node0[iEdge]];
    auto& uj = used[node1[iEdge]];
    size_t color = nWords * 64;
    for (size_t w = 0; w < nWords; ++w) {
      const uint64_t free = ~(ui[w] | uj[w]);
      if (free != 0) {
        color = w * 64 + static_cast<size_t>(__builtin_ctzll(free));
        break;
      }
    }
    if (color >= nWords * 64) throw std::runtime_error("The edge coloring needs more than 256 colors.");
    ui[color / 64] |= uint64_t(1) << (color % 64);
    uj[color / 64] |= uint64_t(1) << (color % 64);
    if (color >= colors.size()) colors.resize(color + 1);
    colors[color].push_back(static_cast<uint32_t>(iEdge));
  }
  return colors;
}

template <size_t nDim, class Flux, class Terms, bool Upwind>
void LaunchColors(const KernelArgs& args, const uint32_t* colorEdges, const std::vector<size_t>& colorBegin,
                  std::vector<cudaEvent_t>* events) {
  const size_t nColor = colorBegin.size() - 1;
  if (events) gpuErrChk(cudaEventRecord((*events)[0]));
  for (size_t iColor = 0; iColor < nColor; ++iColor) {
    const size_t n = colorBegin[iColor + 1] - colorBegin[iColor];
    if (n > 0) {
      const unsigned blocks = static_cast<unsigned>((n + BLOCK_SIZE - 1) / BLOCK_SIZE);
      EdgeAssemblyKernel<nDim, Flux, Terms, Upwind><<<blocks, BLOCK_SIZE>>>(args, colorEdges + colorBegin[iColor], n);
    }
    if (events) gpuErrChk(cudaEventRecord((*events)[iColor + 1]));
  }
  gpuErrChk(cudaGetLastError());
}

/*--- With or without the viscous terms. ---*/
template <size_t nDim, class Flux, bool Upwind>
void LaunchScheme(const ef::EdgeKernelSetup& setup, const KernelArgs& args, const uint32_t* colorEdges,
                  const std::vector<size_t>& colorBegin, std::vector<cudaEvent_t>* events) {
  if (setup.viscous) {
    LaunchColors<nDim, Flux, ViscousTerms<nDim>, Upwind>(args, colorEdges, colorBegin, events);
  } else {
    LaunchColors<nDim, Flux, ef::NoViscousTerms<nDim>, Upwind>(args, colorEdges, colorBegin, events);
  }
}

template <size_t nDim>
void Dispatch(const ef::EdgeKernelSetup& setup, const KernelArgs& args, const uint32_t* colorEdges,
              const std::vector<size_t>& colorBegin, std::vector<cudaEvent_t>* events) {
  switch (setup.scheme) {
    case ef::FluxScheme::ROE:
      LaunchScheme<nDim, ef::RoeFlux<nDim>, true>(setup, args, colorEdges, colorBegin, events);
      break;
    case ef::FluxScheme::MSW:
      LaunchScheme<nDim, ef::MSWFlux<nDim>, true>(setup, args, colorEdges, colorBegin, events);
      break;
    case ef::FluxScheme::JST:
      LaunchScheme<nDim, ef::JSTFlux<nDim>, false>(setup, args, colorEdges, colorBegin, events);
      break;
    case ef::FluxScheme::JST_KE:
      LaunchScheme<nDim, ef::JSTkeFlux<nDim>, false>(setup, args, colorEdges, colorBegin, events);
      break;
    case ef::FluxScheme::JST_MAT:
      LaunchScheme<nDim, ef::JSTmatFlux<nDim>, false>(setup, args, colorEdges, colorBegin, events);
      break;
    case ef::FluxScheme::LAX:
      LaunchScheme<nDim, ef::LaxFlux<nDim>, false>(setup, args, colorEdges, colorBegin, events);
      break;
    default:
      break;
  }
}

}  // namespace

EdgeColoringData BuildEdgeColoring(size_t nPoint, size_t nEdge, const unsigned long* node0, const unsigned long* node1,
                                   const std::vector<EdgeColor>& colors) {
  EdgeColoringData data;
  data.edges.reserve(nEdge);
  data.begin.assign(1, 0);
  if (ValidColoring(colors, nPoint, nEdge, node0, node1)) {
    for (const auto& color : colors) {
      data.edges.insert(data.edges.end(), color.edges, color.edges + color.size);
      data.begin.push_back(data.edges.size());
    }
  } else {
    data.rebuilt = true;
    for (const auto& color : GreedyColoring(nPoint, nEdge, node0, node1)) {
      data.edges.insert(data.edges.end(), color.begin(), color.end());
      data.begin.push_back(data.edges.size());
    }
  }
  return data;
}

/*--- Slots of the staging buffers of the data that comes from the host. ---*/
enum Slot {
  SLOT_NORMAL, SLOT_COORD, SLOT_PRIMITIVES, SLOT_GRAD_RECON, SLOT_GRAD_PRIM, SLOT_LIMITER, SLOT_LAMBDA, SLOT_SENSOR, SLOT_LAPLACIAN, SLOT_ROE_DISSIP, SLOT_GRID_VEL,
  SLOT_TAU_WALL, SLOT_N_NEIGHBOR, SLOT_OUTLIER, SLOT_NUM_SLOTS
};

struct CEdgeFluxDevice::Impl {
  size_t nPoint = 0, nEdge = 0;
  DeviceBuffer node0, node1, edgeToLower, colorEdges;
  std::vector<size_t> colorBegin;
  bool rebuilt = false;

  std::array<DeviceBuffer, SLOT_NUM_SLOTS> staging;
  DeviceBuffer counter, massFlux, countResult;
  bool resident = false, counterReady = false, neighborsReady = false, outliersReady = false;
  std::vector<cudaEvent_t> events;
  size_t bytesDown = 0;

  size_t BytesUp() const {
    size_t total = node0.Uploaded() + node1.Uploaded() + edgeToLower.Uploaded() + colorEdges.Uploaded() +
                   counter.Uploaded() + massFlux.Uploaded();
    for (const auto& buffer : staging) total += buffer.Uploaded();
    return total;
  }
};

CEdgeFluxDevice::CEdgeFluxDevice(size_t nPoint, size_t nEdge, const unsigned long* node0, const unsigned long* node1,
                                 const uint32_t* edgeToLower, const std::vector<EdgeColor>& colors)
    : impl(new Impl) {
  impl->nPoint = nPoint;
  impl->nEdge = nEdge;

  StartupProfile::Region profRegion("CEdgeFluxDevice construction");
  /*--- The colouring of the host, in the order it has, or ours. ---*/
  StartupProfile::Mark("edge flux device: begin");
  auto coloring = BuildEdgeColoring(nPoint, nEdge, node0, node1, colors);
  StartupProfile::Mark("edge flux device: colouring");
  impl->rebuilt = coloring.rebuilt;
  impl->colorBegin = std::move(coloring.begin);
  const auto& concatenated = coloring.edges;

  impl->node0.Upload(node0, nEdge);
  impl->node1.Upload(node1, nEdge);
  impl->edgeToLower.Upload(edgeToLower, nEdge);
  impl->colorEdges.Upload(concatenated.data(), concatenated.size());
}

CEdgeFluxDevice::~CEdgeFluxDevice() {
  for (auto event : impl->events) cudaEventDestroy(event);
}

size_t CEdgeFluxDevice::NumColors() const { return impl->colorBegin.size() - 1; }

void CEdgeFluxDevice::SetResident(bool resident) { impl->resident = resident; }

namespace {
__global__ void CountPositiveKernel(const int8_t* counter, size_t n, unsigned long long* result) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n && counter[i] > 0) atomicAdd(result, 1ull);
}
}  // namespace

unsigned long CEdgeFluxDevice::CountNonPhysicalEdges() {
  auto& s = *impl;
  if (!s.counterReady || s.nEdge == 0) return 0;
  s.countResult.Reserve(sizeof(unsigned long long));
  gpuErrChk(cudaMemset(s.countResult.Get<unsigned long long>(), 0, sizeof(unsigned long long)));
  CountPositiveKernel<<<static_cast<unsigned>((s.nEdge + 255) / 256), 256>>>(s.counter.Get<int8_t>(), s.nEdge,
                                                                            s.countResult.Get<unsigned long long>());
  gpuErrChk(cudaGetLastError());
  unsigned long long count = 0;
  gpuErrChk(cudaMemcpy(&count, s.countResult.Get<unsigned long long>(), sizeof(count), cudaMemcpyDeviceToHost));
  s.bytesDown += sizeof(count);
  return count;
}

void CEdgeFluxDevice::DownloadMassFlux(double* host) {
  auto& s = *impl;
  if (s.nEdge == 0) return;
  gpuErrChk(cudaMemcpy(host, s.massFlux.Get<double>(), s.nEdge * sizeof(double), cudaMemcpyDeviceToHost));
  s.bytesDown += s.nEdge * sizeof(double);
}

const double* CEdgeFluxDevice::MassFluxDevice() const {
  return impl->nEdge == 0 ? nullptr : impl->massFlux.Get<double>();
}

size_t CEdgeFluxDevice::BytesUploaded() const { return impl->BytesUp(); }

size_t CEdgeFluxDevice::BytesDownloaded() const { return impl->bytesDown; }

bool CEdgeFluxDevice::ColoringRebuilt() const { return impl->rebuilt; }

void DeviceToHost(void* host, const void* device, size_t bytes) {
  if (bytes > 0) gpuErrChk(cudaMemcpy(host, device, bytes, cudaMemcpyDeviceToHost));
}

bool CEdgeFluxDevice::HasKernel(const ef::EdgeKernelSetup& setup) {
  if (!setup.supported || (setup.nDim != 2 && setup.nDim != 3) || setup.params.uq) return false;
  switch (setup.scheme) {
    case ef::FluxScheme::ROE:
    case ef::FluxScheme::MSW:
    case ef::FluxScheme::JST:
    case ef::FluxScheme::JST_KE:
    case ef::FluxScheme::JST_MAT:
    case ef::FluxScheme::LAX:
      return true;
  }
  return false;
}

bool CEdgeFluxDevice::Compute(const ef::EdgeKernelSetup& setup, bool implicit, double umusclRamp,
                              const ef::FlowView& deviceView, const ef::FlowView& hostView,
                              const AssemblyTargets& targets, ClearMode clear, double* edgeMassFlux,
                              EdgeFluxTiming* timing) {
  if (!HasKernel(setup)) return false;
  auto& s = *impl;
  const size_t nPoint = s.nPoint, nEdge = s.nEdge, nVar = setup.nDim + 2;
  if (nEdge == 0) return true;

  if (targets.residual == nullptr || (implicit && (targets.diagonal == nullptr || targets.lower == nullptr ||
                                                   targets.upper == nullptr))) {
    throw std::runtime_error("CEdgeFluxDevice::Compute: a target of the assembly is missing.");
  }

  /*--- The view of the device: what is on the device, and the staging copies of what is not. ---*/
  const ef::FlowView& h = hostView;
  ef::FlowView v = deviceView;

  auto matrix = [&](ef::MatrixView<double>& dst, const ef::MatrixView<double>& src, Slot slot, size_t rows) {
    if (src.ptr != nullptr) dst = {s.staging[slot].Upload(src.ptr, rows * src.ld), src.ld};
  };
  auto vector = [&](ef::VectorView<double>& dst, const ef::VectorView<double>& src, Slot slot) {
    if (src.ptr != nullptr) dst = {s.staging[slot].Upload(src.ptr, nPoint)};
  };
  auto matrix3 = [&](ef::Matrix3View<double>& dst, const ef::Matrix3View<double>& src, Slot slot) {
    if (src.ptr != nullptr) dst = {s.staging[slot].Upload(src.ptr, nPoint * src.ld), src.ld, src.inner};
  };

  const auto use = FieldsRead(setup);
  matrix(v.normal, h.normal, SLOT_NORMAL, nEdge);
  matrix(v.coord, h.coord, SLOT_COORD, nPoint);
  matrix(v.primitives, h.primitives, SLOT_PRIMITIVES, nPoint);
  if (use.reconstruction) matrix3(v.gradRecon, h.gradRecon, SLOT_GRAD_RECON);
  if (use.viscousGradient) matrix3(v.gradPrim, h.gradPrim, SLOT_GRAD_PRIM);
  if (use.limiter) matrix(v.limiter, h.limiter, SLOT_LIMITER, nPoint);
  if (use.lambda) vector(v.lambda, h.lambda, SLOT_LAMBDA);
  if (use.sensor) vector(v.sensor, h.sensor, SLOT_SENSOR);
  if (use.laplacian) matrix(v.undivLaplacian, h.undivLaplacian, SLOT_LAPLACIAN, nPoint);
  if (use.roeDissipation) vector(v.roeDissip, h.roeDissip, SLOT_ROE_DISSIP);
  if (use.gridVelocity) matrix(v.gridVel, h.gridVel, SLOT_GRID_VEL, nPoint);
  if (use.wallShear) vector(v.tauWall, h.tauWall, SLOT_TAU_WALL);
  if (use.numNeighbors && h.nNeighbor != nullptr) {
    if (s.resident && s.neighborsReady) {
      v.nNeighbor = s.staging[SLOT_N_NEIGHBOR].Get<unsigned short>();
    } else {
      v.nNeighbor = s.staging[SLOT_N_NEIGHBOR].Upload(h.nNeighbor, nPoint);
      s.neighborsReady = true;
    }
  }
  if (use.outlierAndCounter && h.outlier != nullptr) {
    if (s.resident && s.outliersReady) {
      v.outlier = s.staging[SLOT_OUTLIER].Get<uint8_t>();
    } else {
      v.outlier = s.staging[SLOT_OUTLIER].Upload(h.outlier, nPoint);
      s.outliersReady = true;
    }
  }

  /*--- The memory of the non-physical reconstructions is a state of the host that the kernel updates (in resident
   *    mode it lives on the device after the first call). ---*/
  if (use.outlierAndCounter && h.nonPhysCounter != nullptr) {
    if (s.resident && s.counterReady) {
      v.nonPhysCounter = s.counter.Get<int8_t>();
    } else {
      v.nonPhysCounter = s.counter.Upload(h.nonPhysCounter, nEdge);
      s.counterReady = true;
    }
  }
  v.edgeNodes[0] = s.node0.Get<unsigned long>();
  v.edgeNodes[1] = s.node1.Get<unsigned long>();

  double* dMassFlux = nullptr;
  if (edgeMassFlux != nullptr) {
    s.massFlux.Reserve(nEdge * sizeof(double));
    dMassFlux = s.massFlux.Get<double>();
  }

  /*--- Clear. ---*/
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

  KernelArgs args{setup.params, v, umusclRamp, implicit, s.node0.Get<unsigned long>(), s.node1.Get<unsigned long>(),
                  s.edgeToLower.Get<uint32_t>(), targets.residual, targets.diagonal, targets.lower, targets.upper,
                  dMassFlux};

  /*--- Launch, one kernel per colour. ---*/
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

  if (setup.nDim == 2) {
    Dispatch<2>(setup, args, s.colorEdges.Get<uint32_t>(), s.colorBegin, events);
  } else {
    Dispatch<3>(setup, args, s.colorEdges.Get<uint32_t>(), s.colorBegin, events);
  }

  /*--- Results to the host. The copies wait for the kernels (same stream). ---*/
  if (use.outlierAndCounter && h.nonPhysCounter != nullptr && !s.resident) {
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
