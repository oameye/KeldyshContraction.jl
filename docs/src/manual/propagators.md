```@meta
CurrentModule = KeldyshContraction
```

# [Propagators and self-energy](@id propagators-manual)

From any rotated [`QExpr`](@ref) action, choose the lowercase verb matching the correlation
function you need. For the diagrammatic conventions and Dyson equation, see
[Perturbation theory and 2PI](@ref perturbation-theory).

## Perturbative two-point and higher-point functions

Call [`propagator`](@ref) for the full order-`O` dressed Keldysh propagator
([`DressedPropagator`](@ref)), [`self_energy`](@ref) for the 1PI or 2PI-skeleton self-energy
([`SelfEnergy`](@ref)), and [`effective_vertex`](@ref) for amputated ``N``-point 1PI vertices
([`EffectiveVertex`](@ref)). Plain `Int` orders work uniformly across local, non-local,
indexed, and mixed-statistics actions, storing momentum-space graphs with exact tensor weights
in [`WeightedFourierDiagrams`](@ref).

```@example propagators
using KeldyshContraction

@qfields ϕ::Boson
@params g
S = coherent_action((g // 2) * bar(ϕ)^2 * ϕ^2)

G1 = propagator(S, 1)
Σ1 = self_energy(S, 1)
V4 = effective_vertex(S, 1, 4)
(Σ1 == self_energy(G1), length(V4))
```

```@docs
correlator
propagator
self_energy
self_energy_diagram
effective_vertex
bubble
DressedPropagator
SelfEnergy
EffectiveVertex
WeightedFourierDiagrams
DiagramExpr
DiagramKey
FeynmanGraph
FieldSpec
PropagatorLineSpec
ExternalLeg
PropagatorEdge
IndexSkeleton
MomentumEdgeFlow
MomentumFlowData
ResummedLineDef
AbstractDiagramRep
CoordinateRep
MomentumRep
WignerRep
KineticRep
AbstractDiagramRole
CorrelatorRole
PropagatorRole
SelfEnergyRole
EffectiveActionRole
VertexRole
BetheSalpeterRole
LineRole
CausalDirection
AbstractPropagatorRule
PropagatorRule
DefaultPropagatorRule
AnomalousPropagatorRule
MatrixPropagatorRule
MixingPropagatorRule
BareCorrelator
can_contract
propagator_spec
edge_index_tensor
ResummedPropagator
dyson_resum
rpa_propagator
tmatrix_propagator
expand_skeleton
dyson_expand
```

## Topologies, components, and rendering

Group diagrams by bulk graph topology with [`topologies`](@ref). Access retarded, advanced,
and Keldysh entries semantically with [`component`](@ref) or assemble the full Keldysh matrix
with [`matrix`](@ref). Metadata accessors [`order`](@ref) and [`statistics`](@ref) work
uniformly across propagators, self-energies, and 2PI functionals. Export any symbolic field,
diagram, or two-point object to LaTeX, Typst, `tikz-feynman`, Graphviz DOT, or standalone SVG
with [`render`](@ref).

```@example propagators
KeldyshContraction.component(Σ1, :retarded)
```

```@docs
topologies
component
matrix
terms
weight
edges
is_tadpole
is_hartree
is_fock
is_skeleton
loop_order
vertex_order
order
statistics
render
Rendered
```
