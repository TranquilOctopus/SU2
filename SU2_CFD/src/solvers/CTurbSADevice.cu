/*!
 * \file CTurbSADevice.cu
 * \brief Device kernels of the Spalart-Allmaras turbulence model on the finest grid, see CTurbSADevice.hpp.
 * \note The kernels call the same functions as the CPU solver: CScalarFlux_SA::ComputeFlux (numerics/turbulent), the
 *       SA source (SASourceResidual), SAEddyViscosity, ComputeVorticityAtPoint and ComputeStrainMagAtPoint. The device
 *       compiler contracts products into fused multiply-adds (-fmad=true) and the host compiler (-O3 -march=native
 *       -ffast-math) reassociates, so the results agree to round-off, not bit by bit (see the unit test
 *       UnitTests/SU2_CFD/turb_sa_gpu.cpp).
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

#include "../../include/solvers/CTurbSADevice.hpp"

#ifdef SU2_ENABLE_GEOMETRY_DEVICE

#include <algorithm>
#include <stdexcept>
#include <string>
#include <type_traits>

#include "../../../Common/include/linear_algebra/GPUComms.cuh"
#include "../../include/gradients/greenGaussPoint.hpp"
#include "../../include/numerics/flow/vorticity_strain.hpp"
#include "../../include/numerics/turbulent/turb_sa_eddy_viscosity.hpp"
#include "../../include/numerics/turbulent/turb_sources.hpp"
#include "../../include/variables/CEulerVariable.hpp"
#include "../../include/variables/CIncEulerVariable.hpp"

static_assert(std::is_same<su2double, double>::value, "The kernels of the device need su2double to be double.");

namespace sa_gpu {
namespace {

constexpr int BLOCK_SIZE = 128;

inline unsigned NumBlocks(size_t n) { return static_cast<unsigned>((n + BLOCK_SIZE - 1) / BLOCK_SIZE); }

/*--- Owned device array. ---*/
template <class T>
class DevBuf {
  T* ptr_ = nullptr;
  size_t n_ = 0;
  size_t uploaded_ = 0;

 public:
  DevBuf() = default;
  ~DevBuf() { cudaFree(ptr_); }
  DevBuf(const DevBuf&) = delete;
  DevBuf& operator=(const DevBuf&) = delete;

  /*--- Only grows, the contents are not kept. ---*/
  void Reserve(size_t n) {
    if (n <= n_) return;
    cudaFree(ptr_);
    ptr_ = nullptr;
    n_ = 0;
    gpuErrChk(cudaMalloc(&ptr_, n * sizeof(T)));
    n_ = n;
  }
  void Zero() {
    if (n_ > 0) gpuErrChk(cudaMemset(ptr_, 0, n_ * sizeof(T)));
  }
  T* Upload(const T* host, size_t n) {
    Reserve(n);
    if (n > 0) gpuErrChk(cudaMemcpy(ptr_, host, n * sizeof(T), cudaMemcpyHostToDevice));
    uploaded_ += n * sizeof(T);
    return ptr_;
  }
  T* Get() const { return ptr_; }
  size_t Uploaded() const { return uploaded_; }
};

/*--- Gradient of the velocity of a point as the functions of the numerics read it: [i][j] and (i, j). ---*/
struct VelGrad {
  const double* ptr;
  size_t ld;
  SU2_HOST_DEVICE const double* operator[](size_t i) const { return ptr + i * ld; }
  SU2_HOST_DEVICE const double& operator()(size_t i, size_t j) const { return ptr[i * ld + j]; }
};

/*--- Positions of the variables of the primitives that the kernels read. ---*/
struct PrimIdx {
  unsigned density = 0, laminarViscosity = 0, velocity = 0;
};

template <class Indices>
PrimIdx MakePrimIdx(unsigned nDim) {
  const Indices idx(nDim, 0);
  return {idx.Density(), idx.LaminarViscosity(), idx.Velocity()};
}

/*============================================================================================================
 * Vorticity and strain rate.
 *============================================================================================================*/

struct VorticityArgs {
  unsigned short nDim;
  bool axisymmetric;
  size_t nPoint;
  const double* gradPrim;
  size_t gradLd;
  PrimIdx idx;
  const double* prim;
  size_t primLd;
  const double* coord;
  size_t coordLd;
  double* vorticity;
  double* strain;
};

__global__ void VorticityStrainKernel(VorticityArgs a) {
  const size_t iPoint = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (iPoint >= a.nPoint) return;

  const VelGrad grad{a.gradPrim + iPoint * a.gradLd + static_cast<size_t>(a.idx.velocity) * a.nDim, a.nDim};
  ComputeVorticityAtPoint(a.nDim, grad, a.vorticity + 3 * iPoint);

  const double vy = a.prim[iPoint * a.primLd + a.idx.velocity + 1];
  const double y = a.coord[iPoint * a.coordLd + 1];
  ComputeStrainMagAtPoint(a.nDim, a.axisymmetric, grad, vy, y, a.strain[iPoint]);
}

/*============================================================================================================
 * Edge flux.
 *============================================================================================================*/

struct EdgeArgs {
  ScalarFluxOptions opt;
  sf::ScalarFluxParams params;
  SAEdgeParams sa;
  ef::MatrixView<su2double> normal, coord, gridVel;
  sf::ScalarNodesView scalar;
  sf::FlowNodesView flow;
  const double* massFlux;
  const unsigned long* node0;
  const unsigned long* node1;
  const uint32_t* edgeToLower;
  double* residual;
  double* diagonal;
  double* lower;
  double* upper;
};

/*
 * One thread per edge of a colour: the flux and the four Jacobians (the function shared with the CPU), then the update of
 * the residual and the matrix, the same as CSysVector::AddBlock and CSysMatrix::SetBlocks (four independent blocks) do
 * for the colouring update. Two edges of a colour never share a point, so there are no races.
 */
template <size_t nDim, class Indices>
__global__ void EdgeKernel(EdgeArgs a, const uint32_t* __restrict__ colorEdges, size_t nColorEdges) {
  const size_t k = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (k >= nColorEdges) return;
  const size_t iEdge = colorEdges[k];

  using Scheme = CScalarFlux_SA<double, Indices, nDim, 1>;
  const Indices idx(nDim, 0);
  const Scheme flux(a.params, idx, a.sa);

  /*--- Both ends of the edge read the same data, as in the interior edge loop of the solver. ---*/
  const EdgeSide<sf::ScalarNodesView> side{a.scalar, &a.flow, a.coord, a.gridVel};

  const unsigned long iPoint = a.node0[iEdge], jPoint = a.node1[iEdge];
  const auto normal = gatherVariables<nDim>(static_cast<unsigned long>(iEdge), a.normal);
  const double massFlux = a.opt.boundedScalar ? a.massFlux[iEdge] : 0.0;

  const auto res = flux.template ComputeFlux<gg::NoPreacc>(a.opt, iPoint, side, jPoint, side, normal, massFlux);

  a.residual[iPoint] += res.flux_i(0);
  a.residual[jPoint] += res.flux_j(0);

  if (a.opt.implicit) {
    a.diagonal[iPoint] += res.jac_ii(0, 0);
    a.diagonal[jPoint] += res.jac_jj(0, 0);
    a.upper[iEdge] = res.jac_ij(0, 0);
    a.lower[a.edgeToLower[iEdge]] = res.jac_ji(0, 0);
  }

  /*--- Bounded scalar: divergence correction of the edge, as CScalarSolver::EdgeFluxResidual. ---*/
  if (a.opt.boundedScalar) {
    a.residual[iPoint] += a.scalar.solution(iPoint, 0) * (-massFlux);
    a.residual[jPoint] += a.scalar.solution(jPoint, 0) * massFlux;
    if (a.opt.implicit) {
      a.diagonal[iPoint] += -massFlux;
      a.diagonal[jPoint] += massFlux;
    }
  }
}

template <size_t nDim, class Indices>
void LaunchEdges(const EdgeArgs& args, const uint32_t* colorEdges, const std::vector<size_t>& colorBegin,
                 std::vector<cudaEvent_t>* events) {
  const size_t nColor = colorBegin.size() - 1;
  if (events) gpuErrChk(cudaEventRecord((*events)[0]));
  for (size_t iColor = 0; iColor < nColor; ++iColor) {
    const size_t n = colorBegin[iColor + 1] - colorBegin[iColor];
    if (n > 0) EdgeKernel<nDim, Indices><<<NumBlocks(n), BLOCK_SIZE>>>(args, colorEdges + colorBegin[iColor], n);
    if (events) gpuErrChk(cudaEventRecord((*events)[iColor + 1]));
  }
  gpuErrChk(cudaGetLastError());
}

/*============================================================================================================
 * Source.
 *============================================================================================================*/

struct SourceArgs {
  unsigned short nDim;
  bool rotation, implicit;
  size_t nPointDomain;
  PrimIdx idx;
  const double* nue;
  const double* prim;
  size_t primLd;
  const double* gradPrim;
  size_t gradLd;
  const double* dist;
  const double* roughness;
  const double* strain;
  const double* vorticity;
  const double* gradNue;
  const double* volume;
  double* residual;
  double* diagonal;
};

template <class Omega, class Ft2, class ModVort, class RFunc, class Terms>
__global__ void SourceKernel(SourceArgs a) {
  const size_t iPoint = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (iPoint >= a.nPointDomain) return;

  const VelGrad velGrad{a.gradPrim + iPoint * a.gradLd + static_cast<size_t>(a.idx.velocity) * a.nDim, a.nDim};
  const double nu = a.prim[iPoint * a.primLd + a.idx.laminarViscosity] / a.prim[iPoint * a.primLd + a.idx.density];

  double residual, jacobian;
  SASourceResidual<Omega, Ft2, ModVort, RFunc, Terms>(a.rotation, a.nue[iPoint], nu, a.dist[iPoint], a.roughness[iPoint],
                                                      a.strain[iPoint], a.vorticity + 3 * iPoint, a.nDim, velGrad,
                                                      a.gradNue + a.nDim * iPoint, a.volume[iPoint], residual, jacobian);

  /*--- Subtracted from the residual and the diagonal, as CTurbSASolver::Source_Residual does. ---*/
  a.residual[iPoint] -= residual;
  if (a.implicit) a.diagonal[iPoint] -= jacobian;
}

template <class Omega, class Ft2, class ModVort, class RFunc, class Terms>
void LaunchSource(const SourceArgs& a) {
  if (a.nPointDomain == 0) return;
  SourceKernel<Omega, Ft2, ModVort, RFunc, Terms><<<NumBlocks(a.nPointDomain), BLOCK_SIZE>>>(a);
  gpuErrChk(cudaGetLastError());
}

template <class Ft2>
void DispatchSource(Variant variant, const SourceArgs& a) {
  switch (variant) {
    case Variant::BASELINE:
      LaunchSource<detail::Omega::Bsl, Ft2, detail::ModVort::Bsl, detail::r::Bsl, detail::SourceTerms::Bsl>(a);
      break;
    case Variant::NEGATIVE:
      LaunchSource<detail::Omega::Bsl, Ft2, detail::ModVort::Neg, detail::r::Bsl, detail::SourceTerms::Neg>(a);
      break;
    case Variant::EDWARDS:
      LaunchSource<detail::Omega::Edw, Ft2, detail::ModVort::Edw, detail::r::Edw, detail::SourceTerms::Bsl>(a);
      break;
  }
}

/*============================================================================================================
 * Eddy viscosity, time step, Vol/dt.
 *============================================================================================================*/

__global__ void EddyViscosityKernel(bool negativeSA, size_t nPoint, PrimIdx idx, const double* prim, size_t primLd,
                                    const double* nuHat, const double* roughness, const double* wallDistance,
                                    double* muT) {
  const size_t iPoint = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (iPoint >= nPoint) return;
  const double rho = prim[iPoint * primLd + idx.density];
  const double mu = prim[iPoint * primLd + idx.laminarViscosity];
  muT[iPoint] = SAEddyViscosity(negativeSA, rho, mu, nuHat[iPoint], roughness[iPoint], wallDistance[iPoint]);
}

__global__ void TimeStepKernel(size_t nPointDomain, const double* cflTurb, const double* cflFlow,
                               const double* flowDt, double* dt) {
  const size_t iPoint = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (iPoint >= nPointDomain) return;
  dt[iPoint] = cflTurb[iPoint] / cflFlow[iPoint] * flowDt[iPoint];
}

__global__ void VolumeOverDtKernel(size_t nPointDomain, const double* dt, const double* volume,
                                   const double* periodicVolume, double* diagonal, double* residual) {
  const size_t iPoint = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (iPoint >= nPointDomain) return;
  if (dt[iPoint] != 0.0) {
    const double vol = volume[iPoint] + periodicVolume[iPoint];
    diagonal[iPoint] += vol / dt[iPoint];
  } else {
    diagonal[iPoint] = 1.0;
    residual[iPoint] = 0.0;
  }
}

}  // namespace

/*============================================================================================================
 * The class.
 *============================================================================================================*/

struct CTurbSADevice::Impl {
  const CGeometryDevice& geometry;
  Setup setup;
  PrimIdx idx;
  size_t nPoint, nPointDomain, nEdge, nDim;
  bool separateRecon;

  DevBuf<unsigned long> node0, node1;
  DevBuf<uint32_t> edgeToLower, colorEdges;
  std::vector<size_t> colorBegin;
  bool rebuilt = false;

  DevBuf<double> sourceDist, wallDist, roughness;
  DevBuf<double> solution, gradient, gradRecon, limiter;
  DevBuf<double> vorticity, strain, muT, dt, cflTurb, cflFlow;
  DevBuf<double> staging[static_cast<size_t>(Slot::NUM_SLOTS)];

  bool timing = false;
  KernelTimes times;
  std::vector<cudaEvent_t> events;
  cudaEvent_t evStart = nullptr, evStop = nullptr;
  size_t bytesDown = 0;

  Impl(const CGeometryDevice& g, const Setup& s) : geometry(g), setup(s) {}

  ~Impl() {
    for (auto event : events) cudaEventDestroy(event);
    if (evStart) cudaEventDestroy(evStart);
    if (evStop) cudaEventDestroy(evStop);
  }

  /*--- Runs f, and with the timing on measures it. ---*/
  template <class F>
  void Timed(float& ms, F&& f) {
    if (!timing) {
      f();
      return;
    }
    gpuErrChk(cudaEventRecord(evStart));
    f();
    gpuErrChk(cudaEventRecord(evStop));
    gpuErrChk(cudaEventSynchronize(evStop));
    gpuErrChk(cudaEventElapsedTime(&ms, evStart, evStop));
  }

  size_t BytesUp() const {
    size_t total = node0.Uploaded() + node1.Uploaded() + edgeToLower.Uploaded() + colorEdges.Uploaded() +
                   sourceDist.Uploaded() + wallDist.Uploaded() + roughness.Uploaded() + solution.Uploaded() +
                   cflTurb.Uploaded() + cflFlow.Uploaded();
    for (const auto& buffer : staging) total += buffer.Uploaded();
    return total;
  }

  sf::FlowNodesView FlowView(const FlowInputs& flow) const {
    sf::FlowNodesView v;
    v.primitives = flow.primitives;
    v.gradRecon = flow.gradRecon;
    v.limiter = flow.limiter;
    v.nPrimVarGrad = flow.nPrimVarGrad;
    return v;
  }
};

CTurbSADevice::CTurbSADevice(const CGeometryDevice& geometry, const Setup& setup, size_t nEdge,
                             const unsigned long* node0, const unsigned long* node1, const uint32_t* edgeToLower,
                             const std::vector<ef_device::EdgeColor>& colors, const double* wallDistance,
                             const double* roughness, bool separateReconGradient)
    : impl(new Impl(geometry, setup)) {
  auto& s = *impl;
  if (setup.nDim != 2 && setup.nDim != 3) throw std::runtime_error("CTurbSADevice: only 2D and 3D are supported.");
  s.nPoint = geometry.GetnPoint();
  s.nPointDomain = geometry.GetnPointDomain();
  s.nEdge = nEdge;
  s.nDim = setup.nDim;
  s.separateRecon = separateReconGradient;
  s.idx = setup.incompressible ? MakePrimIdx<CIncEulerVariable::CIndices<unsigned short>>(setup.nDim)
                               : MakePrimIdx<CEulerVariable::CIndices<unsigned short>>(setup.nDim);

  /*--- Maps and colours, once: the colouring of the flow kernel. ---*/
  auto coloring = ef_device::BuildEdgeColoring(s.nPoint, nEdge, node0, node1, colors);
  s.rebuilt = coloring.rebuilt;
  s.colorBegin = std::move(coloring.begin);
  s.node0.Upload(node0, nEdge);
  s.node1.Upload(node1, nEdge);
  s.edgeToLower.Upload(edgeToLower, nEdge);
  s.colorEdges.Upload(coloring.edges.data(), coloring.edges.size());

  /*--- The geometry that the source reads: the distance of the source is that of the CPU, "d += 0.03 * k_s". ---*/
  std::vector<double> sourceDist(wallDistance, wallDistance + s.nPoint);
  for (size_t iPoint = 0; iPoint < s.nPoint; ++iPoint) sourceDist[iPoint] += 0.03 * roughness[iPoint];
  s.sourceDist.Upload(sourceDist.data(), s.nPoint);
  s.wallDist.Upload(wallDistance, s.nPoint);
  s.roughness.Upload(roughness, s.nPoint);

  /*--- State and results. ---*/
  s.solution.Reserve(s.nPoint);
  s.gradient.Reserve(s.nPoint * s.nDim);
  if (separateReconGradient) s.gradRecon.Reserve(s.nPoint * s.nDim);
  s.limiter.Reserve(s.nPoint);
  s.vorticity.Reserve(3 * s.nPoint);
  s.strain.Reserve(s.nPoint);
  s.muT.Reserve(s.nPoint);
  s.dt.Reserve(s.nPoint);
  s.cflTurb.Reserve(s.nPoint);
  s.cflFlow.Reserve(s.nPoint);
  for (auto* buffer : {&s.solution, &s.gradient, &s.gradRecon, &s.limiter, &s.vorticity, &s.strain, &s.muT, &s.dt,
                       &s.cflTurb, &s.cflFlow}) {
    buffer->Zero();
  }

  gpuErrChk(cudaEventCreate(&s.evStart));
  gpuErrChk(cudaEventCreate(&s.evStop));
}

CTurbSADevice::~CTurbSADevice() = default;

const Setup& CTurbSADevice::GetSetup() const { return impl->setup; }
size_t CTurbSADevice::NumColors() const { return impl->colorBegin.size() - 1; }
bool CTurbSADevice::ColoringRebuilt() const { return impl->rebuilt; }

double* CTurbSADevice::Solution() { return impl->solution.Get(); }
double* CTurbSADevice::Gradient() { return impl->gradient.Get(); }
double* CTurbSADevice::GradRecon() { return impl->separateRecon ? impl->gradRecon.Get() : impl->gradient.Get(); }
double* CTurbSADevice::Limiter() { return impl->limiter.Get(); }
const double* CTurbSADevice::Vorticity() const { return impl->vorticity.Get(); }
const double* CTurbSADevice::StrainMag() const { return impl->strain.Get(); }
const double* CTurbSADevice::EddyViscosity() const { return impl->muT.Get(); }
const double* CTurbSADevice::DeltaTime() const { return impl->dt.Get(); }
const double* CTurbSADevice::SourceDistance() const { return impl->sourceDist.Get(); }

void CTurbSADevice::UploadSolution(const double* host) { impl->solution.Upload(host, impl->nPoint); }

void CTurbSADevice::SetLocalCFL(const double* turb, const double* flow) {
  impl->cflTurb.Upload(turb, impl->nPoint);
  impl->cflFlow.Upload(flow, impl->nPoint);
}

const double* CTurbSADevice::Stage(Slot slot, const double* host, size_t n) {
  return impl->staging[static_cast<size_t>(slot)].Upload(host, n);
}

void CTurbSADevice::SetTiming(bool on) { impl->timing = on; }
const KernelTimes& CTurbSADevice::Times() const { return impl->times; }
size_t CTurbSADevice::BytesUploaded() const { return impl->BytesUp(); }
size_t CTurbSADevice::BytesDownloaded() const { return impl->bytesDown; }

void DownloadArray(void* host, const void* device, size_t bytes) {
  if (bytes > 0) gpuErrChk(cudaMemcpy(host, device, bytes, cudaMemcpyDeviceToHost));
}

void CTurbSADevice::ComputeVorticityStrain(const FlowInputs& flow) {
  auto& s = *impl;
  if (s.nPoint == 0) return;
  const auto geom = s.geometry.GetGeomView();
  VorticityArgs a{static_cast<unsigned short>(s.nDim), s.setup.axisymmetric, s.nPoint, flow.gradPrim.ptr,
                  flow.gradPrim.ld, s.idx, flow.primitives.ptr, flow.primitives.ld, geom.coord, geom.coordLd,
                  s.vorticity.Get(), s.strain.Get()};
  s.Timed(s.times.vorticityStrain, [&] {
    VorticityStrainKernel<<<NumBlocks(s.nPoint), BLOCK_SIZE>>>(a);
    gpuErrChk(cudaGetLastError());
    gpuErrChk(cudaDeviceSynchronize());
  });
}

bool CTurbSADevice::ComputeEdgeResidual(const FlowInputs& flow, const EdgeInputs& edge,
                                        const ef_device::AssemblyTargets& targets, ef_device::ClearMode clear) {
  auto& s = *impl;
  if (edge.opt.dynamicGrid) return false;
  if (targets.residual == nullptr ||
      (edge.opt.implicit && (targets.diagonal == nullptr || targets.lower == nullptr || targets.upper == nullptr))) {
    throw std::runtime_error("CTurbSADevice::ComputeEdgeResidual: a target of the assembly is missing.");
  }
  if (edge.opt.boundedScalar && flow.edgeMassFlux == nullptr) {
    throw std::runtime_error("CTurbSADevice::ComputeEdgeResidual: the bounded scalar needs the mass flux of the edges.");
  }
  if (s.nEdge == 0) return true;

  if (clear != ef_device::ClearMode::NONE) {
    gpuErrChk(cudaMemset(targets.residual, 0, s.nPoint * sizeof(double)));
    if (edge.opt.implicit) {
      gpuErrChk(cudaMemset(targets.diagonal, 0, s.nPoint * sizeof(double)));
      if (clear == ef_device::ClearMode::ALL) {
        gpuErrChk(cudaMemset(targets.lower, 0, targets.nnzLower * sizeof(double)));
        gpuErrChk(cudaMemset(targets.upper, 0, targets.nnzUpper * sizeof(double)));
      }
    }
  }

  const auto geom = s.geometry.GetGeomView();
  EdgeArgs a;
  a.opt = edge.opt;
  a.params = edge.params;
  a.sa = s.setup.sa;
  a.normal = {geom.normal, geom.normalLd};
  a.coord = {geom.coord, geom.coordLd};
  a.gridVel = {};
  a.scalar.solution = {s.solution.Get(), 1};
  a.scalar.gradient = {s.gradient.Get(), s.nDim, s.nDim};
  a.scalar.gradRecon = {s.separateRecon ? s.gradRecon.Get() : s.gradient.Get(), s.nDim, s.nDim};
  a.scalar.limiter = {s.limiter.Get(), 1};
  a.flow = s.FlowView(flow);
  a.massFlux = flow.edgeMassFlux;
  a.node0 = s.node0.Get();
  a.node1 = s.node1.Get();
  a.edgeToLower = s.edgeToLower.Get();
  a.residual = targets.residual;
  a.diagonal = targets.diagonal;
  a.lower = targets.lower;
  a.upper = targets.upper;

  const size_t nColor = NumColors();
  std::vector<cudaEvent_t>* events = nullptr;
  if (s.timing) {
    while (s.events.size() < nColor + 1) {
      cudaEvent_t event;
      gpuErrChk(cudaEventCreate(&event));
      s.events.push_back(event);
    }
    events = &s.events;
  }

  const uint32_t* colorEdges = s.colorEdges.Get();
  if (s.nDim == 2) {
    if (s.setup.incompressible) {
      LaunchEdges<2, CIncEulerVariable::CIndices<unsigned short>>(a, colorEdges, s.colorBegin, events);
    } else {
      LaunchEdges<2, CEulerVariable::CIndices<unsigned short>>(a, colorEdges, s.colorBegin, events);
    }
  } else {
    if (s.setup.incompressible) {
      LaunchEdges<3, CIncEulerVariable::CIndices<unsigned short>>(a, colorEdges, s.colorBegin, events);
    } else {
      LaunchEdges<3, CEulerVariable::CIndices<unsigned short>>(a, colorEdges, s.colorBegin, events);
    }
  }
  gpuErrChk(cudaDeviceSynchronize());
  gpuErrChk(cudaGetLastError());

  if (s.timing) {
    s.times.perColor.resize(nColor);
    for (size_t iColor = 0; iColor < nColor; ++iColor) {
      gpuErrChk(cudaEventElapsedTime(&s.times.perColor[iColor], s.events[iColor], s.events[iColor + 1]));
    }
    gpuErrChk(cudaEventElapsedTime(&s.times.edge, s.events[0], s.events[nColor]));
  }
  return true;
}

void CTurbSADevice::ComputeSourceResidual(const FlowInputs& flow, bool implicit,
                                          const ef_device::AssemblyTargets& targets) {
  auto& s = *impl;
  if (s.nPointDomain == 0) return;
  const auto geom = s.geometry.GetGeomView();
  SourceArgs a{static_cast<unsigned short>(s.nDim), s.setup.rotation, implicit, s.nPointDomain, s.idx,
               s.solution.Get(), flow.primitives.ptr, flow.primitives.ld, flow.gradPrim.ptr, flow.gradPrim.ld,
               s.sourceDist.Get(), s.roughness.Get(), s.strain.Get(), s.vorticity.Get(), s.gradient.Get(),
               geom.volume, targets.residual, targets.diagonal};
  s.Timed(s.times.source, [&] {
    if (s.setup.ft2) {
      DispatchSource<detail::ft2::Nonzero>(s.setup.variant, a);
    } else {
      DispatchSource<detail::ft2::Zero>(s.setup.variant, a);
    }
    gpuErrChk(cudaDeviceSynchronize());
  });
}

void CTurbSADevice::ComputeEddyViscosity(const FlowInputs& flow) {
  auto& s = *impl;
  if (s.nPoint == 0) return;
  s.Timed(s.times.eddyViscosity, [&] {
    EddyViscosityKernel<<<NumBlocks(s.nPoint), BLOCK_SIZE>>>(s.setup.sa.negativeSA, s.nPoint, s.idx,
                                                             flow.primitives.ptr, flow.primitives.ld, s.solution.Get(),
                                                             s.roughness.Get(), s.wallDist.Get(), s.muT.Get());
    gpuErrChk(cudaGetLastError());
    gpuErrChk(cudaDeviceSynchronize());
  });
}

void CTurbSADevice::ComputeTimeStep(const FlowInputs& flow) {
  auto& s = *impl;
  if (s.nPointDomain == 0) return;
  s.Timed(s.times.timeStep, [&] {
    TimeStepKernel<<<NumBlocks(s.nPointDomain), BLOCK_SIZE>>>(s.nPointDomain, s.cflTurb.Get(), s.cflFlow.Get(),
                                                              flow.deltaTime, s.dt.Get());
    gpuErrChk(cudaGetLastError());
    gpuErrChk(cudaDeviceSynchronize());
  });
}

void CTurbSADevice::AddVolumeOverTimeStep(double* diagonal, double* residual) {
  auto& s = *impl;
  if (s.nPointDomain == 0) return;
  const auto geom = s.geometry.GetGeomView();
  s.Timed(s.times.diagonal, [&] {
    VolumeOverDtKernel<<<NumBlocks(s.nPointDomain), BLOCK_SIZE>>>(s.nPointDomain, s.dt.Get(), geom.volume,
                                                                  geom.periodicVolume, diagonal, residual);
    gpuErrChk(cudaGetLastError());
    gpuErrChk(cudaDeviceSynchronize());
  });
}

}  // namespace sa_gpu

#endif  // SU2_ENABLE_GEOMETRY_DEVICE
