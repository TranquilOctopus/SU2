/*!
 * \file CScalarTurbDeviceImpl.cuh
 * \brief The device state of CScalarTurbDevice, the edge and ghost boundary kernels of the models (templates on their
 *        flux function) and the small helpers their other kernels share. Internal header of the sources of the device
 *        (the classes of the models include it to reach the state of the base).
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

#include "../../include/solvers/CScalarTurbDevice.hpp"

#ifdef SU2_ENABLE_GEOMETRY_DEVICE

#include <algorithm>
#include <cstring>
#include <type_traits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "../../../Common/include/containers/CDeviceBuffer.hpp"
#include "../../../Common/include/linear_algebra/GPUComms.cuh"
#include "../../include/gradients/greenGaussPoint.hpp"
#include "../../include/variables/CEulerVariable.hpp"
#include "../../include/variables/CIncEulerVariable.hpp"

namespace turb_gpu {
namespace detail {

constexpr int BLOCK_SIZE = 128;

inline unsigned NumBlocks(size_t n) { return static_cast<unsigned>((n + BLOCK_SIZE - 1) / BLOCK_SIZE); }

/*--- Gradient of the velocity of a point as the functions of the numerics read it: [i][j] and (i, j). ---*/
struct VelGrad {
  const double* ptr;
  size_t ld;
  SU2_HOST_DEVICE const double* operator[](size_t i) const { return ptr + i * ld; }
  SU2_HOST_DEVICE const double& operator()(size_t i, size_t j) const { return ptr[i * ld + j]; }
};

/*--- Positions of the variables of the primitives that the kernels read. ---*/
struct PrimIdx {
  unsigned density = 0, laminarViscosity = 0, velocity = 0, eddyViscosity = 0;
};

template <class Indices>
PrimIdx MakePrimIdx(unsigned nDim) {
  const Indices idx(nDim, 0);
  return {idx.Density(), idx.LaminarViscosity(), idx.Velocity(), idx.EddyViscosity()};
}

constexpr int REDUCE_BLOCK = 256;
constexpr int REDUCE_GRID = 64;  /*!< Blocks of the reductions: a fixed partition, independent of the number of
                                  *  points. */

/*============================================================================================================
 * Edge flux and boundary fluxes. The flux of a model is that of Model::MakeFlux<nDim, Indices>(params, idx), the
 * scalar flux function that the CPU shares (numerics/scalar).
 *============================================================================================================*/

/*--- Calls launch(std::integral_constant<size_t, nDim>, TypeTag<Indices>) for the layout of the problem. ---*/
template <class T>
struct TypeTag {
  using type = T;
};

template <class Launch>
void DispatchLayout(size_t nDim, bool incompressible, Launch&& launch) {
  const TypeTag<CEulerVariable::CIndices<unsigned short>> comp;
  const TypeTag<CIncEulerVariable::CIndices<unsigned short>> inc;
  const std::integral_constant<size_t, 2> two;
  const std::integral_constant<size_t, 3> three;
  if (nDim == 2) {
    if (incompressible) launch(two, inc);
    else launch(two, comp);
  } else {
    if (incompressible) launch(three, inc);
    else launch(three, comp);
  }
}

struct EdgeArgs {
  ScalarFluxOptions opt;
  sf::ScalarFluxParams params;
  ef::MatrixView<su2double> normal, coord, gridVel;
  sf::ScalarNodesView scalar;
  sf::FlowNodesView flow;
  const double* massFlux;
  const unsigned long* node0;
  const unsigned long* node1;
  const uint32_t* edgeToLower;
  double* residual;
  su2mixedfloat* diagonal;
  su2mixedfloat* lower;
  su2mixedfloat* upper;
};

/*
 * One thread per edge of a colour: the flux and the four nVar x nVar Jacobians, then the update of the residual and the
 * matrix, the same as CSysVector::AddBlock and CSysMatrix::SetBlocks (four independent blocks) do for the colouring
 * update. Two edges of a colour never share a point, so there are no races.
 */
template <unsigned nVar, size_t nDim, class Indices, class Model>
__global__ void EdgeKernel(EdgeArgs a, Model model, const uint32_t* __restrict__ colorEdges, size_t nColorEdges) {
  const size_t k = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (k >= nColorEdges) return;
  const size_t iEdge = colorEdges[k];

  const Indices idx(nDim, 0);
  const auto flux = model.template MakeFlux<nDim, Indices>(a.params, idx);

  /*--- Both ends of the edge read the same data, as in the interior edge loop of the solver. ---*/
  const sgpu::EdgeSide<sf::ScalarNodesView> side{a.scalar, &a.flow, a.coord, a.gridVel};

  const unsigned long iPoint = a.node0[iEdge], jPoint = a.node1[iEdge];
  const auto normal = gatherVariables<nDim>(static_cast<unsigned long>(iEdge), a.normal);
  const double massFlux = a.opt.boundedScalar ? a.massFlux[iEdge] : 0.0;

  const auto res = flux.template ComputeFlux<gg::NoPreacc>(a.opt, iPoint, side, jPoint, side, normal, massFlux);

  for (unsigned v = 0; v < nVar; ++v) {
    a.residual[iPoint * nVar + v] += res.flux_i(v);
    a.residual[jPoint * nVar + v] += res.flux_j(v);
  }

  if (a.opt.implicit) {
    su2mixedfloat* dii = a.diagonal + iPoint * nVar * nVar;
    su2mixedfloat* djj = a.diagonal + jPoint * nVar * nVar;
    su2mixedfloat* bij = a.upper + iEdge * nVar * nVar;
    su2mixedfloat* bji = a.lower + static_cast<size_t>(a.edgeToLower[iEdge]) * nVar * nVar;
    for (unsigned r = 0; r < nVar; ++r) {
      for (unsigned c = 0; c < nVar; ++c) {
        dii[r * nVar + c] += static_cast<su2mixedfloat>(res.jac_ii(r, c));
        djj[r * nVar + c] += static_cast<su2mixedfloat>(res.jac_jj(r, c));
        bij[r * nVar + c] = static_cast<su2mixedfloat>(res.jac_ij(r, c));
        bji[r * nVar + c] = static_cast<su2mixedfloat>(res.jac_ji(r, c));
      }
    }
  }

  /*--- Bounded scalar: divergence correction of the edge, as CScalarSolver::EdgeFluxResidual. ---*/
  if (a.opt.boundedScalar) {
    for (unsigned v = 0; v < nVar; ++v) {
      a.residual[iPoint * nVar + v] += a.scalar.solution(iPoint, v) * (-massFlux);
      a.residual[jPoint * nVar + v] += a.scalar.solution(jPoint, v) * massFlux;
    }
    if (a.opt.implicit) {
      for (unsigned v = 0; v < nVar; ++v) {
        a.diagonal[iPoint * nVar * nVar + v * (nVar + 1)] += static_cast<su2mixedfloat>(-massFlux);
        a.diagonal[jPoint * nVar * nVar + v * (nVar + 1)] += static_cast<su2mixedfloat>(massFlux);
      }
    }
  }
}

struct GhostArgs {
  ScalarFluxOptions opt;
  sf::ScalarFluxParams params;
  GhostKind kind;
  size_t nVertex, nPrim;
  const unsigned long* point;
  const double* normal;      /*!< \brief nDim per vertex, outward. */
  const double* ghostPrim;   /*!< \brief nPrim per vertex. */
  const double* ghostSol;    /*!< \brief nVar per vertex (far field, inlet). */
  sf::ScalarNodesView scalar;
  sf::FlowNodesView flow;
  ef::MatrixView<su2double> coord, gridVel;
  double* residual;
  su2mixedfloat* diagonal;
};

/*
 * One thread per vertex of a marker: the flux between the interior point and a ghost state (the flat views of one row
 * each: the ghost has no row in the matrix), the function of CScalarSolver::BoundaryFluxResidual. A point is once in a
 * marker, so there are no races, and the markers are launched in the order of the CPU loop (a corner point of two
 * markers receives the contributions in the same order). The convective flux alone is evaluated, which reads neither
 * the blending function nor the gradient.
 */
template <unsigned nVar, size_t nDim, class Indices, class Model>
__global__ void GhostKernel(GhostArgs a, Model model) {
  const size_t v = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (v >= a.nVertex) return;
  const unsigned long iPoint = a.point[v];

  const Indices idx(nDim, 0);
  const auto flux = model.template MakeFlux<nDim, Indices>(a.params, idx);

  /*--- The ghost state: a single row. An outlet copies the variables of the interior point (Neumann). ---*/
  double ghostValue[nVar];
  for (unsigned k = 0; k < nVar; ++k) {
    ghostValue[k] = (a.kind == GhostKind::OUTLET) ? a.scalar.solution(iPoint, k) : a.ghostSol[v * nVar + k];
  }
  sf::ScalarNodesView ghostScalar;
  ghostScalar.solution = {ghostValue, nVar};
  sf::FlowNodesView ghostFlow;
  ghostFlow.primitives = {a.ghostPrim + v * a.nPrim, a.nPrim};

  const sgpu::EdgeSide<sf::ScalarNodesView> side_i{a.scalar, &a.flow, a.coord, a.gridVel};
  const sgpu::EdgeSide<sf::ScalarNodesView> side_j{ghostScalar, &ghostFlow, a.coord, a.gridVel};

  const ef::MatrixView<su2double> normals{a.normal, nDim};
  const auto normal = gatherVariables<nDim>(static_cast<unsigned long>(v), normals);

  /*--- Bounded scalar: mass flux of the boundary (CScalarSolver::BoundedScalarBCFlux), added to the residual and the
   *    diagonal before the flux. ---*/
  double massFlux = 0.0;
  if (a.opt.boundedScalar) {
    const double density = a.flow.primitives(iPoint, idx.Density());
    double dotProduct = 0.0;
    for (size_t iDim = 0; iDim < nDim; ++iDim) dotProduct += ghostFlow.primitives(0, idx.Velocity() + iDim) * normal(iDim);
    massFlux = density * dotProduct;
    for (unsigned k = 0; k < nVar; ++k) a.residual[iPoint * nVar + k] += a.scalar.solution(iPoint, k) * (-massFlux);
    if (a.opt.implicit) {
      for (unsigned k = 0; k < nVar; ++k) {
        a.diagonal[iPoint * nVar * nVar + k * (nVar + 1)] += static_cast<su2mixedfloat>(-massFlux);
      }
    }
  }

  const auto res = flux.template ComputeFlux<gg::NoPreacc>(a.opt, iPoint, side_i, 0ul, side_j, normal, massFlux);

  for (unsigned k = 0; k < nVar; ++k) a.residual[iPoint * nVar + k] += res.flux_i(k);
  if (a.opt.implicit) {
    for (unsigned r = 0; r < nVar; ++r) {
      for (unsigned c = 0; c < nVar; ++c) {
        a.diagonal[iPoint * nVar * nVar + r * nVar + c] += static_cast<su2mixedfloat>(res.jac_ii(r, c));
      }
    }
  }
}

}  // namespace detail

template <unsigned nVar>
struct CScalarTurbDevice<nVar>::Impl {
  const CGeometryDevice& geometry;
  BaseParams params;
  detail::PrimIdx idx;
  size_t nPoint = 0, nPointDomain = 0, nEdge = 0, nDim = 0;
  bool separateRecon = false;

  CDeviceBuffer<unsigned long> node0, node1;
  CDeviceBuffer<uint32_t> edgeToLower, colorEdges;
  std::vector<size_t> colorBegin;
  bool rebuilt = false;

  CDeviceBuffer<double> wallDist;
  CDeviceBuffer<double> solution, gradient, gradRecon, limiter;
  CDeviceBuffer<double> vorticity, strain, muT, dt, cflTurb, cflFlow;

  CDeviceBuffer<double> solutionOld, underRelax;
  CDeviceBuffer<double> solutionTimeN, solutionTimeN1; /*!< \brief Dual time stepping, reserved on first upload. */
  bool timeLevelsCurrent = false, secondOrder = false;
  CDeviceBuffer<double> partialSum, partialMax;
  CDeviceBuffer<unsigned long> partialIdx;
  std::vector<double> shadowCflTurb, shadowCflFlow;
  CDeviceBuffer<unsigned long> rowPoint;   /*!< Points whose solution rows the host reads (SetHostRows). */
  CDeviceBuffer<double> rowBuffer;
  size_t nRows = 0;
  TransferCounters counters;

  struct GhostMarker {
    GhostKind kind = GhostKind::FAR_FIELD;
    size_t n = 0, nPrim = 0;
    CDeviceBuffer<unsigned long> point;
    CDeviceBuffer<double> normal, prim, sol;
    std::vector<double> shadowPrim, shadowSol;
  };
  struct WallMarker {
    size_t n = 0;
    CDeviceBuffer<unsigned long> point;
  };
  std::vector<std::unique_ptr<GhostMarker>> ghosts;
  std::vector<std::unique_ptr<WallMarker>> walls;

  size_t bytesDown = 0;

  Impl(const CGeometryDevice& g, const BaseParams& p) : geometry(g), params(p) {}

  /*--- Bytes uploaded by the state of the base (the derived classes add theirs). ---*/
  size_t BytesUp() const {
    size_t total = node0.Uploaded() + node1.Uploaded() + edgeToLower.Uploaded() + colorEdges.Uploaded() +
                   wallDist.Uploaded() + solution.Uploaded() + cflTurb.Uploaded() + cflFlow.Uploaded();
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

  /*--- Checks the targets of an edge sweep and clears what the edges add to (CScalarSolver::CommonPreprocessing). ---*/
  void PrepareSweep(const EdgeInputs& edge, const ef_device::AssemblyTargets& targets, ef_device::ClearMode clear,
                    const FlowInputs& flow, const char* who) {
    if (targets.residual == nullptr ||
        (edge.opt.implicit && (targets.diagonal == nullptr || targets.lower == nullptr || targets.upper == nullptr))) {
      throw std::runtime_error(std::string(who) + "::ComputeEdgeResidual: a target of the assembly is missing.");
    }
    if (edge.opt.boundedScalar && flow.edgeMassFlux == nullptr) {
      throw std::runtime_error(std::string(who) +
                               "::ComputeEdgeResidual: the bounded scalar needs the mass flux of the edges.");
    }
    if (nEdge == 0) return;

    if (clear != ef_device::ClearMode::NONE) {
      gpuErrChk(cudaMemset(targets.residual, 0, nPoint * nVar * sizeof(double)));
      if (edge.opt.implicit) {
        gpuErrChk(cudaMemset(targets.diagonal, 0, nPoint * nVar * nVar * sizeof(su2mixedfloat)));
        if (clear == ef_device::ClearMode::ALL) {
          gpuErrChk(cudaMemset(targets.lower, 0, targets.nnzLower * nVar * nVar * sizeof(su2mixedfloat)));
          gpuErrChk(cudaMemset(targets.upper, 0, targets.nnzUpper * nVar * nVar * sizeof(su2mixedfloat)));
        }
      }
    }
  }

  /*--- One launch per colour (launch(colorEdges, nEdgesOfTheColour)). ---*/
  template <class Launch>
  void SweepColors(Launch&& launch) {
    const size_t nColor = colorBegin.size() - 1;
    const uint32_t* edges = colorEdges.get();
    for (size_t iColor = 0; iColor < nColor; ++iColor) {
      const size_t n = colorBegin[iColor + 1] - colorBegin[iColor];
      if (n > 0) launch(edges + colorBegin[iColor], n);
    }
    gpuErrChk(cudaGetLastError());
    gpuErrChk(cudaDeviceSynchronize());
    gpuErrChk(cudaGetLastError());
  }
  /*--- ComputeEdgeResidual of the models: one EdgeKernel launch per colour. f1 is the first blending function of
   *    SST. ---*/
  template <class Model>
  bool EdgeResidual(const Model& model, const char* who, const FlowInputs& flow, const EdgeInputs& edge,
                    const ef_device::AssemblyTargets& targets, ef_device::ClearMode clear, const double* f1 = nullptr) {
    if (edge.opt.dynamicGrid) return false;
    PrepareSweep(edge, targets, clear, flow, who);
    if (nEdge == 0) return true;

    const auto geom = geometry.GetGeomView();
    detail::EdgeArgs a;
    a.opt = edge.opt;
    a.params = edge.params;
    a.normal = {geom.normal, geom.normalLd};
    a.coord = {geom.coord, geom.coordLd};
    a.gridVel = {};
    a.scalar.solution = {solution.get(), nVar};
    a.scalar.gradient = {gradient.get(), nVar * nDim, nDim};
    a.scalar.gradRecon = {separateRecon ? gradRecon.get() : gradient.get(), nVar * nDim, nDim};
    a.scalar.limiter = {limiter.get(), nVar};
    a.scalar.f1 = {f1};
    a.flow = FlowView(flow);
    a.massFlux = flow.edgeMassFlux;
    a.node0 = node0.get();
    a.node1 = node1.get();
    a.edgeToLower = edgeToLower.get();
    a.residual = targets.residual;
    a.diagonal = targets.diagonal;
    a.lower = targets.lower;
    a.upper = targets.upper;

    detail::DispatchLayout(nDim, params.incompressible, [&](auto dim, auto indices) {
      SweepColors([&](const uint32_t* edges, size_t n) {
        detail::EdgeKernel<nVar, decltype(dim)::value, typename decltype(indices)::type>
            <<<detail::NumBlocks(n), detail::BLOCK_SIZE>>>(a, model, edges, n);
      });
    });
    return true;
  }

  /*--- ApplyGhostFlux of the models. ---*/
  template <class Model>
  void GhostFlux(const Model& model, const char* who, size_t iMarker, const FlowInputs& flow, const EdgeInputs& edge,
                 const ef_device::AssemblyTargets& targets) {
    auto& m = *ghosts.at(iMarker);
    if (m.n == 0) return;
    if (edge.opt.dynamicGrid) {
      throw std::runtime_error(std::string(who) + "::ApplyGhostFlux: dynamic grids have no kernel.");
    }

    const auto geom = geometry.GetGeomView();
    detail::GhostArgs a;
    a.opt = edge.opt;
    a.params = edge.params;
    a.kind = m.kind;
    a.nVertex = m.n;
    a.nPrim = m.nPrim;
    a.point = m.point.get();
    a.normal = m.normal.get();
    a.ghostPrim = m.prim.get();
    a.ghostSol = m.sol.get();
    a.scalar.solution = {solution.get(), nVar};
    a.flow = FlowView(flow);
    a.coord = {geom.coord, geom.coordLd};
    a.gridVel = {};
    a.residual = targets.residual;
    a.diagonal = targets.diagonal;

    detail::DispatchLayout(nDim, params.incompressible, [&](auto dim, auto indices) {
      detail::GhostKernel<nVar, decltype(dim)::value, typename decltype(indices)::type>
          <<<detail::NumBlocks(a.nVertex), detail::BLOCK_SIZE>>>(a, model);
      gpuErrChk(cudaGetLastError());
    });
  }
};

}  // namespace turb_gpu

#endif  // SU2_ENABLE_GEOMETRY_DEVICE
