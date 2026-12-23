/*!
 * \file centered.hpp
 * \brief Centered convective schemes (compressible flow).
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
#include "centered_flux.hpp"
#include "../../../variables/CEulerVariable.hpp"
#include "../../../../../Common/include/geometry/CGeometry.hpp"
#include "../../../gradients/AdPreacc.hpp"

namespace ef {

/*!
 * \class CCenteredBase
 * \ingroup ConvDiscr
 * \brief Base class for Centered schemes, which implements the interface
 * of the numerics. The flux is computed by ef::centeredEdgeFlux, whose scheme
 * (see ef::JSTFlux) adds the dissipation, it is the "Flux" type defined
 * by the derived class.
 * \note See CUpwindBase for the role of Base.
 */
template<class Derived, class Base>
class CCenteredBase : public Base {
protected:
  using Base::nDim;
  using Base::params;
  static constexpr size_t nVar = CCompressibleConservatives<nDim>::nVar;

  /*!
   * \brief Constructor, store some constants and forward args to base.
   */
  template<class... Ts>
  CCenteredBase(const CConfig& config, Ts&... args) : Base(config, args...) {
    params.gamma = config.GetGamma();
    params.fixFactor = config.GetCent_Jac_Fix_Factor();
    params.dynamicGrid = config.GetDynamic_Grid();
  }

public:
  /*!
   * \brief Setup of the device kernel that does the same as ComputeFlux, see CNumericsSIMD.
   */
  bool GetEdgeKernelSetup(ef::EdgeKernelSetup& setup, ef::FlowView& view, const CGeometry& geometry,
                          const CVariable& solution_) const final {
    const auto& solution = static_cast<const CEulerVariable&>(solution_);
    setup.nDim = nDim;
    setup.scheme = Derived::Flux::kScheme;
    setup.viscous = Base::IsNS;
    setup.supported = Base::DeviceCompatible;
    setup.params = params;
    view = ef::makeFlowView(geometry, solution);
    Derived::completeView(params, view, solution);
    Base::completeView(params, view, solution);
    return true;
  }

  /*!
   * \brief Implementation of the base centered flux.
   */
  void ComputeFlux(const Int iEdge,
                   const CConfig& config,
                   const CGeometry& geometry,
                   const CVariable& solution_,
                   const UpdateType updateType,
                   const Double updateMask,
                   CSysVector<su2double>& vector,
                   SparseMatrixType& matrix,
                   su2activevector* edgeMassFluxes) const final {

    const bool implicit = (config.GetKind_TimeIntScheme() == EULER_IMPLICIT);
    const auto& solution = static_cast<const CEulerVariable&>(solution_);

    /*--- Constants and data of the edges, what the flux computation (shared with the device) reads. ---*/

    const ef::FlowParams& p = params;

    auto view = ef::makeFlowView(geometry, solution);
    Derived::completeView(p, view, solution);
    Base::completeView(p, view, solution);
    ef::keepInMemory(view);

    /*--- Compute the flux and Jacobians, with the preaccumulation of AD. ---*/

    using Real = Double;
    using Scheme = typename Derived::Flux;
    using Terms = typename Base::Terms;
    using Preacc = detail::AdPreacc;
#include "centered_edge_flux.inc"

    /*--- Update the vector and system matrix. ---*/

    updateLinearSystem(iEdge, iPoint, jPoint, implicit, updateType,
                       updateMask, flux, jac_i, jac_j, vector, matrix);

    /*--- Store the mass flux (density-equation flux) for bounded-scalar transport. ---*/

    updateEdgeMassFlux(iEdge, flux(0), edgeMassFluxes);
  }
};

/*!
 * \class CJSTScheme
 * \ingroup ConvDiscr
 * \brief Classical JST scheme with scalar dissipation.
 */
template<class Decorator>
class CJSTScheme : public CCenteredBase<CJSTScheme<Decorator>,Decorator> {
private:
  using Base = CCenteredBase<CJSTScheme<Decorator>,Decorator>;
  using Base::nDim;
  using Base::params;

public:
  using Flux = ef::JSTFlux<nDim>;

  /*!
   * \brief Constructor, forward everything to base.
   */
  template<class... Ts>
  CJSTScheme(const CConfig& config, Ts&... args) : Base(config, args...) {
    params.kappa2 = config.GetKappa_2nd_Flow();
    params.kappa4 = config.GetKappa_4th_Flow();
  }

  /*!
   * \brief The scheme needs no data other than what the base class provides.
   */
  static void completeView(const ef::FlowParams&, ef::FlowView&, const CEulerVariable&) {}
};

/*!
 * \class CJSTmatScheme
 * \ingroup ConvDiscr
 * \brief JST scheme with matrix dissipation.
 */
template<class Decorator>
class CJSTmatScheme : public CCenteredBase<CJSTmatScheme<Decorator>,Decorator> {
private:
  using Base = CCenteredBase<CJSTmatScheme<Decorator>,Decorator>;
  using Base::nDim;
  using Base::params;

public:
  using Flux = ef::JSTmatFlux<nDim>;

  /*!
   * \brief Constructor, forward everything to base.
   */
  template<class... Ts>
  CJSTmatScheme(const CConfig& config, Ts&... args) : Base(config, args...) {
    params.kappa2 = config.GetKappa_2nd_Flow();
    params.kappa4 = config.GetKappa_4th_Flow();
    params.entropyFix = config.GetEntropyFix_Coeff();
  }

  /*!
   * \brief The scheme needs no data other than what the base class provides.
   */
  static void completeView(const ef::FlowParams&, ef::FlowView&, const CEulerVariable&) {}
};

/*!
 * \class CJSTkeScheme
 * \ingroup ConvDiscr
 * \brief JST scheme without 4th order dissipation.
 */
template<class Decorator>
class CJSTkeScheme : public CCenteredBase<CJSTkeScheme<Decorator>,Decorator> {
private:
  using Base = CCenteredBase<CJSTkeScheme<Decorator>,Decorator>;
  using Base::nDim;
  using Base::params;

public:
  using Flux = ef::JSTkeFlux<nDim>;

  /*!
   * \brief Constructor, forward everything to base.
   */
  template<class... Ts>
  CJSTkeScheme(const CConfig& config, Ts&... args) : Base(config, args...) {
    params.kappa2 = config.GetKappa_2nd_Flow();
  }

  /*!
   * \brief The scheme needs no data other than what the base class provides.
   */
  static void completeView(const ef::FlowParams&, ef::FlowView&, const CEulerVariable&) {}
};

/*!
 * \class CLaxScheme
 * \ingroup ConvDiscr
 * \brief Lax-Friedrichs 1st order scheme.
 */
template<class Decorator>
class CLaxScheme : public CCenteredBase<CLaxScheme<Decorator>,Decorator> {
private:
  using Base = CCenteredBase<CLaxScheme<Decorator>,Decorator>;
  using Base::nDim;
  using Base::params;

public:
  using Flux = ef::LaxFlux<nDim>;

  /*!
   * \brief Constructor, forward everything to base.
   */
  template<class... Ts>
  CLaxScheme(const CConfig& config, Ts&... args) : Base(config, args...) {
    params.kappa0 = config.GetKappa_1st_Flow();
  }

  /*!
   * \brief The scheme needs no data other than what the base class provides.
   */
  static void completeView(const ef::FlowParams&, ef::FlowView&, const CEulerVariable&) {}
};

}  // namespace ef
