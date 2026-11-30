/*--- Body of the flux computation of one edge (a pack of edges, or a single one) of the centered schemes, see
 * centered_flux.hpp and upwind_edge_flux.inc for why it is included instead of being a function.
 *
 * Expects in scope:
 *   Real - Type of the values: a SIMD array (the edges of a pack) or a scalar (a single edge).
 *   nDim, Scheme, Terms, Preacc - Number of dimensions, scheme, viscous terms and preaccumulation policy
 *                                 (see centeredEdgeFlux).
 *   iEdge, p, implicit, view - The edge(s), constants and data (see centeredEdgeFlux).
 * Defines:
 *   iPoint, jPoint - The nodes of the edge(s).
 *   flux, jac_i, jac_j - The flux of the edge(s), from i to j, and its Jacobians (if implicit). ---*/

constexpr size_t nVar = nDim+2;
constexpr size_t nPrimVar = Terms::nPrimVar > nDim+5 ? Terms::nPrimVar : nDim+5;

/*--- Start preaccumulation, inputs are registered
 *    automatically in "gatherVariables". ---*/
Preacc::StartUnguarded();

const auto iPoint = ef::edgeNode(view, iEdge, 0);
const auto jPoint = ef::edgeNode(view, iEdge, 1);

/*--- Geometric properties. ---*/

const auto normal = gatherVariables<nDim>(iEdge, view.normal);
const auto area = norm(normal);
Vector<Real,nDim> unitNormal;
for (size_t iDim = 0; iDim < nDim; ++iDim) {
  unitNormal(iDim) = normal(iDim) / area;
}

/*--- Primitive variables. ---*/

CPair<CCompressiblePrimitives<nDim,nPrimVar,Real> > V;
V.i.all = gatherVariables<nPrimVar>(iPoint, view.primitives);
V.j.all = gatherVariables<nPrimVar>(jPoint, view.primitives);

CCompressiblePrimitives<nDim,nPrimVar,Real> avgV;
for (size_t iVar = 0; iVar < nPrimVar; ++iVar) {
  avgV.all(iVar) = 0.5 * (V.i.all(iVar) + V.j.all(iVar));
}

/*--- Compute conservative variables. ---*/

CPair<CCompressibleConservatives<nDim,Real> > U;
U.i = compressibleConservatives(V.i);
U.j = compressibleConservatives(V.j);

auto avgU = compressibleConservatives(avgV);

Vector<Real,nVar> diffU;
for (size_t iVar = 0; iVar < nVar-1; ++iVar) {
  diffU(iVar) = U.i.all(iVar) - U.j.all(iVar);
}
diffU(nVar-1) = V.i.density()*V.i.enthalpy() - V.j.density()*V.j.enthalpy();

/*--- Inviscid fluxes and Jacobians. ---*/

auto flux = ef::inviscidProjFlux(avgV, avgU, normal);

Matrix<Real,nVar,nVar> jac_i, jac_j;
if (implicit) {
  jac_i = ef::inviscidProjJac(p.gamma, V.i.velocity(), U.i.energy(), normal, 0.5);
  jac_j = ef::inviscidProjJac(p.gamma, V.j.velocity(), U.j.energy(), normal, 0.5);
}

/*--- Grid motion. ---*/

Real projGridVel = 0.0;
if (p.dynamicGrid) {
  const auto& gridVel = view.gridVel;
  projGridVel = 0.5*(dot(gatherVariables<nDim>(iPoint,gridVel), normal)+
                     dot(gatherVariables<nDim>(jPoint,gridVel), normal));

  for (size_t iVar = 0; iVar < nVar; ++iVar) {
    flux(iVar) -= projGridVel * avgU.all(iVar);
    if (implicit) {
      jac_i(iVar,iVar) -= 0.5 * projGridVel;
      jac_j(iVar,iVar) -= 0.5 * projGridVel;
    }
  }
}

const Real projVel = dot(avgV.velocity(), normal) - projGridVel;

/*--- Finalize in the scheme. ---*/

Scheme::finalizeFlux(flux, jac_i, jac_j, implicit, p, area, projVel, avgV, V,
                     diffU, iPoint, jPoint, view, unitNormal);

/*--- Add the contributions from the viscous terms. ---*/

Terms::centered(iPoint, jPoint, avgV, V, p, implicit, view, area, unitNormal, flux, jac_i, jac_j);

/*--- Stop preaccumulation. ---*/

Preacc::OutVector(flux);
Preacc::End();
