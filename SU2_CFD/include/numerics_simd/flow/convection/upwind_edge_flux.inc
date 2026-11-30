/*--- Body of the flux computation of one edge (a pack of edges, or a single one) of the upwind schemes, see
 * upwind_flux.hpp. It is not a function on purpose: it is included inside the function that uses it, which
 * is ef::upwindEdgeFlux for the device and the tests, and CUpwindBase::ComputeFlux for the CPU. The CPU needs
 * it in the same function as the update of the linear system, with the same order of the statements as ever,
 * because the host is compiled with -ffast-math and contracts and reassociates the arithmetic depending on the
 * code around it, a call to a separate function has changed the last digits of the results in the past.
 *
 * Expects in scope:
 *   Real - Type of the values: a SIMD array (the edges of a pack) or a scalar (a single edge).
 *   nDim, Scheme, Terms, Preacc - Number of dimensions, scheme, viscous terms and preaccumulation policy
 *                                 (see upwindEdgeFlux).
 *   iEdge, p, implicit, umusclRamp, view - The edge(s), constants and data (see upwindEdgeFlux).
 * Defines:
 *   iPoint, jPoint - The nodes of the edge(s).
 *   flux, jac_i, jac_j - The flux of the edge(s), from i to j, and its Jacobians (if implicit). ---*/

constexpr size_t nVar = nDim+2;
constexpr size_t nPrimVarGrad = nDim+4;
constexpr size_t nPrimVar = Terms::nPrimVar > nPrimVarGrad ? Terms::nPrimVar : nPrimVarGrad;

/*--- Start preaccumulation, inputs are registered
 *    automatically in "gatherVariables". ---*/
Preacc::StartUnguarded();

const auto iPoint = ef::edgeNode(view, iEdge, 0);
const auto jPoint = ef::edgeNode(view, iEdge, 1);

/*--- Geometric properties. ---*/

const auto vector_ij = distanceVector<nDim>(iPoint, jPoint, view.coord);

const auto normal = gatherVariables<nDim>(iEdge, view.normal);
const auto area = norm(normal);
Vector<Real,nDim> unitNormal;
for (size_t iDim = 0; iDim < nDim; ++iDim) {
  unitNormal(iDim) = normal(iDim) / area;
}

/*--- Reconstructed primitives. ---*/

CPair<CCompressiblePrimitives<nDim,nPrimVar,Real> > V1st;
V1st.i.all = gatherVariables<nPrimVar>(iPoint, view.primitives);
V1st.j.all = gatherVariables<nPrimVar>(jPoint, view.primitives);

/*--- Recompute density and enthalpy instead of reconstructing. ---*/
Real nonPhysical;
auto V = ef::reconstructPrimitives<CCompressiblePrimitives<nDim,nPrimVarGrad,Real> >(
    iEdge, iPoint, jPoint, p.gamma, p.gasConst, p.muscl, p.umusclKappa, umusclRamp,
    p.limiterType, V1st, vector_ij, view, nonPhysical);

/*--- Compute conservative variables. ---*/

CPair<CCompressibleConservatives<nDim,Real> > U;
U.i = compressibleConservatives(V.i);
U.j = compressibleConservatives(V.j);

/*--- Finalize in the scheme. ---*/

Vector<Real,nVar> flux;
Matrix<Real,nVar,nVar> jac_i, jac_j;
Scheme::finalizeFlux(flux, jac_i, jac_j, implicit, p, area, unitNormal, normal,
                     V, U, iPoint, jPoint, nonPhysical, view);

/*--- Add the contributions from the viscous terms. ---*/

Terms::upwind(iPoint, jPoint, V1st, vector_ij, p, implicit, view, area, unitNormal, flux, jac_i, jac_j);

/*--- Stop preaccumulation. ---*/

Preacc::OutVector(flux);
Preacc::End();
