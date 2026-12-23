/*!
 * \file viscous_fluxes.hpp
 * \brief Decorator classes to add the viscous fluxes to the convective schemes.
 * \author P. Gomes, F. Palacios, T. Economon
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

#include "../../CNumericsSIMD.hpp"
#include "../../util.hpp"
#include "../variables.hpp"
#include "../edge_data.hpp"
#include "../edge_view_host.hpp"
#include "common.hpp"
#include "uq.hpp"
#include "viscous_terms.hpp"
#include "../../../variables/CEulerVariable.hpp"
#include "../../../variables/CNSVariable.hpp"

namespace ef {

/*!
 * \class CFlowEdgeNumerics
 * \ingroup ConvDiscr
 * \brief Base of the numerics of the compressible flow edge fluxes, holds the constants that
 * are passed to the edge kernels (see ef::FlowParams), filled by the derived classes.
 */
class CFlowEdgeNumerics : public CNumericsSIMD {
protected:
  ef::FlowParams params;
};

/*!
 * \class CNoViscousFlux
 * \ingroup ViscDiscr
 * \brief Numerics classes that accept a compile-time decorator should use this
 * class template as a "do-nothing" decorator and as a link to the interface when
 * they are not being decorated.
 * Compile-time decoration works by specifying the base class as a template parameter.
 * Then the class being decorated should call, in the edge kernel, a method of the "Terms"
 * type of its base class (see ef::NoViscousTerms) to add some contribution to the flux/source
 * and Jacobians just before writting the results to CSysVector and CSysMatrix.
 * The mechanism can be used to chain any number of classes at compile-time, but
 * its main purpose is to combine convective and viscous fluxes in the most (nearly)
 * efficient way. The decorator also fills the data it needs in the view of the edge.
 */
template<size_t NDIM>
class CNoViscousFlux : public CFlowEdgeNumerics {
protected:
  static constexpr size_t nDim = NDIM;
  static constexpr size_t nPrimVar = 0;
  using Terms = ef::NoViscousTerms<NDIM>;
  static constexpr bool IsNS = false; /*!< \brief The solution is not a CNSVariable. */
  static constexpr bool DeviceCompatible = true; /*!< \brief There is a device kernel for the terms. */

  template<class... Ts>
  CNoViscousFlux(Ts&...) {}

  /*!
   * \brief Nothing to add to the view of the edges.
   */
  void completeView(const ef::FlowParams&, ef::FlowView&, const CEulerVariable&) const {}
};

template<size_t NDIM>
class CCompressibleViscousFlux;

/*!
 * \class CCompressibleViscousFluxBase
 * \ingroup ViscDiscr
 * \brief Decorator class to add viscous fluxes (compressible flow).
 */
template<size_t NDIM, class Derived>
class CCompressibleViscousFluxBase : public CFlowEdgeNumerics {
protected:
  static constexpr size_t nDim = NDIM;

  /*--- Turbulence variables, only used by UQ. The view of the solution is taken unconditionally, to keep the
   *    edge kernels free of branches that are not in their own code, a flow without turbulence points to an
   *    empty container. ---*/
  const su2activematrix* turbSolution;
  static constexpr bool IsNS = true; /*!< \brief The solution is a CNSVariable. */
  /*!< \brief Whether there is a device kernel for the terms (ideal gas only). */
  static constexpr bool DeviceCompatible = std::is_same<Derived, CCompressibleViscousFlux<NDIM> >::value;

  static const su2activematrix& EmptyMatrix() {
    static const su2activematrix empty;
    return empty;
  }

  /*!
   * \brief Constructor, initialize constants and booleans.
   */
  template<class... Ts>
  CCompressibleViscousFluxBase(const CConfig& config, int iMesh,
                               const CVariable* turbVars_, Ts&...) :
    turbSolution(turbVars_ ? &turbVars_->GetSolution() : &EmptyMatrix()) {
    params.gamma = config.GetGamma();
    params.gasConst = config.GetGas_ConstantND();
    params.prandtlTurb = config.GetPrandtl_Turb();
    params.correct = (iMesh == MESH_0);
    params.useSA_QCR = config.GetSAParsedOptions().qcr2000;
    params.wallFun = config.GetWall_Functions();
    params.uq = config.GetSSTParsedOptions().uq;
    params.uq_permute = config.GetUQ_Permute();
    params.uq_eigval_comp = config.GetEig_Val_Comp();
    params.uq_delta_b = config.GetUQ_Delta_B();
    params.uq_urlx = config.GetUQ_URLX();
  }

  /*!
   * \brief Add to the view of the edges the data needed by the viscous terms.
   */
  void completeView(const ef::FlowParams&, ef::FlowView& view, const CEulerVariable& solution_) const {
    const auto& solution = static_cast<const CNSVariable&>(solution_);
    view.gradPrim = ef::makeMatrix3View(solution.GetGradient_Primitive());
    view.tauWall = ef::makeVectorView(solution.GetTau_Wall());
    view.turbSolution = ef::makeMatrixView(*turbSolution);
  }
};

/*!
 * \class CCompressibleViscousFlux
 * \ingroup ViscDiscr
 * \brief Decorator class to add viscous fluxes (compressible flow, ideal gas).
 */
template<size_t NDIM>
class CCompressibleViscousFlux : public CCompressibleViscousFluxBase<NDIM, CCompressibleViscousFlux<NDIM> > {
public:
  using Base = CCompressibleViscousFluxBase<NDIM, CCompressibleViscousFlux<NDIM> >;
  using Terms = ef::CompressibleViscousTerms<NDIM, ef::IdealGasThermo>;
  static constexpr size_t nPrimVar = Terms::nPrimVar;

  /*!
   * \brief Constructor, initialize constants and booleans.
   */
  template<class... Ts>
  CCompressibleViscousFlux(Ts&... args) : Base(args...) {}
};

/*!
 * \class CGeneralCompressibleViscousFlux
 * \ingroup ViscDiscr
 * \brief Decorator class to add viscous fluxes (compressible flow, real gas).
 */
template<size_t NDIM>
class CGeneralCompressibleViscousFlux : public CCompressibleViscousFluxBase<NDIM, CGeneralCompressibleViscousFlux<NDIM> > {
public:
  using Base = CCompressibleViscousFluxBase<NDIM, CGeneralCompressibleViscousFlux<NDIM> >;
  using Terms = ef::CompressibleViscousTerms<NDIM, ef::GeneralGasThermo>;
  static constexpr size_t nPrimVar = Terms::nPrimVar;

  /*!
   * \brief Constructor, initialize constants and booleans.
   */
  template<class... Ts>
  CGeneralCompressibleViscousFlux(Ts&... args) : Base(args...) {}

  /*!
   * \brief Add to the view of the edges the data needed by the viscous terms, and by the fluid model.
   */
  void completeView(const ef::FlowParams& p, ef::FlowView& view, const CEulerVariable& solution) const {
    Base::completeView(p, view, solution);
    view.secondary = ef::makeMatrixView(solution.GetSecondary());
  }
};

}  // namespace ef
