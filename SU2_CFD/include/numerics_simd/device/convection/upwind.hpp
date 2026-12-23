/*!
 * \file upwind.hpp
 * \brief Upwind convective schemes (compressible flow, ideal gas).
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
#include "upwind_flux.hpp"
#include "../../../variables/CEulerVariable.hpp"
#include "../../../variables/CNSVariable.hpp"
#include "../../../../../Common/include/geometry/CGeometry.hpp"
#include "../../../gradients/AdPreacc.hpp"

namespace ef {

/*!
 * \class CUpwindBase
 * \ingroup ConvDiscr
 * \brief Base class for upwind schemes, which implements the interface
 * of the numerics. The flux is computed by ef::upwindEdgeFlux, whose scheme
 * (see ef::RoeFlux) is the "Flux" type defined by the derived class.
 * A base class implementing the viscous terms (the "Terms" type, see
 * ef::CompressibleViscousTerms) is accepted as template parameter, that
 * and the scheme work on the data of the edge in the same way and are, in
 * turn, usable from the device. Derived is meant to select details,
 * Base is meant to do heavy lifting.
 */
template<class Derived, class Base>
class CUpwindBase : public Base {
protected:
  using Base::nDim;
  using Base::params;
  static constexpr size_t nVar = CCompressibleConservatives<nDim>::nVar;

  const bool finestGrid;

  /*!
   * \brief Constructor, store some constants and forward args to base.
   */
  template<class... Ts>
  CUpwindBase(const CConfig& config, unsigned iMesh, Ts&... args) : Base(config, iMesh, args...),
    finestGrid(iMesh == MESH_0) {
    params.gamma = config.GetGamma();
    params.gasConst = config.GetGas_ConstantND();
    params.dynamicGrid = config.GetDynamic_Grid();
    params.muscl = finestGrid && config.GetMUSCL_Flow();
    params.umusclKappa = config.GetMUSCL_Kappa_Flow();
    params.limiterType = config.GetKind_SlopeLimit_Flow();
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
   * \brief Implementation of the base Roe flux.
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
    const su2double umusclRamp = config.GetMUSCLRampValue() * config.GetNewtonKrylovRelaxation();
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
#include "upwind_edge_flux.inc"

    /*--- Update the vector and system matrix. ---*/

    updateLinearSystem(iEdge, iPoint, jPoint, implicit, updateType,
                       updateMask, flux, jac_i, jac_j, vector, matrix);

    /*--- Store the mass flux (density-equation flux) for bounded-scalar transport. ---*/

    updateEdgeMassFlux(iEdge, flux(0), edgeMassFluxes);
  }
};

/*!
 * \class CRoeScheme
 * \ingroup ConvDiscr
 * \brief Classical Roe scheme.
 */
template<class Decorator>
class CRoeScheme : public CUpwindBase<CRoeScheme<Decorator>, Decorator> {
private:
  using Base = CUpwindBase<CRoeScheme<Decorator>, Decorator>;
  using Base::nDim;
  using Base::params;

public:
  using Flux = ef::RoeFlux<nDim>;

  /*!
   * \brief Constructor, store some constants and forward to base.
   */
  template<class... Ts>
  CRoeScheme(const CConfig& config, Ts&... args) : Base(config, args...) {
    params.roeKappa = config.GetRoe_Kappa();
    params.entropyFix = config.GetEntropyFix_Coeff();
    params.roeLowDiss = static_cast<ENUM_ROELOWDISS>(config.GetKind_RoeLowDiss());
  }

  /*!
   * \brief Add the data needed by the scheme to the view of the edges.
   */
  static void completeView(const ef::FlowParams&, ef::FlowView& view, const CEulerVariable& solution) {
    if constexpr (Decorator::IsNS) {
      view.roeDissip = ef::makeVectorView(static_cast<const CNSVariable&>(solution).GetRoe_Dissipation());
    }
  }
};

/*!
 * \class CMSWScheme
 * \ingroup ConvDiscr
 * \brief MSW scheme with switch to SW based on a pressure sensor.
 */
template<class Decorator>
class CMSWScheme : public CUpwindBase<CMSWScheme<Decorator>, Decorator> {
protected:
  using Base = CUpwindBase<CMSWScheme<Decorator>, Decorator>;
  using Base::nDim;
  using Base::params;

public:
  using Flux = ef::MSWFlux<nDim>;

  /*!
   * \brief Constructor, store some constants and forward args to base.
   */
  template<class... Ts>
  CMSWScheme(const CConfig& config, unsigned iMesh, Ts&... args) : Base(config, iMesh, args...) {
    params.mswAlpha = config.GetMSW_Alpha();
  }

  /*!
   * \brief Nothing to add to the view of the edges.
   */
  static void completeView(const ef::FlowParams&, ef::FlowView&, const CEulerVariable&) {}
};

}  // namespace ef
