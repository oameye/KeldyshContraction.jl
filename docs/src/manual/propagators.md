```@meta
CurrentModule = KeldyshContraction
```

# [Propagators and self-energy](@id propagators-manual)

From any rotated [`QExpr`](@ref) or [`Action`](@ref), every diagrammatic contraction returns
a unified [`DiagramExpr`](@ref). For the diagrammatic conventions and Dyson equation, see
[Perturbation theory and 2PI](@ref perturbation-theory).

## Perturbative correlators, propagators, self-energies, and vertices

Call [`correlator`](@ref) for general ``N``-point functions, [`propagator`](@ref) for dressed
two-point Keldysh propagators, [`self_energy`](@ref) for 1PI or skeleton self-energies,
[`effective_vertex`](@ref) for amputated ``N``-point 1PI vertices, and [`bubble`](@ref) for
composite-operator response bubbles. Customize contractions (anomalous pairing, matrix-valued
internal propagators, species mixing, or quadratic bare actions) with [`PropagatorRule`](@ref)
and [`AbstractPropagatorRule`](@ref).

```@example propagators
using KeldyshContraction

@qfields ϕ::Boson
@params g
S = keldysh_action(-(g // 2) * bar(ϕ)^2 * ϕ^2)

G1 = propagator(S, 1)
Σ1 = self_energy(S, 1)
V4 = effective_vertex(S, (bar(ϕ[Quantum]), bar(ϕ[Classical]), ϕ[Classical], ϕ[Classical]), 1)
(length(G1), length(Σ1), length(V4))
```

```@docs
DiagramExpr
correlator
propagator
self_energy
effective_vertex
bubble
AbstractPropagatorRule
PropagatorRule
can_contract
propagator_spec
edge_index_tensor
Orientation
FieldStatistics
FieldFamily
FieldKindTag
FieldSpec
PropagatorLineSpec
LineRole
CausalDirection
```

## Dyson resummation, skeleton expansion, and rendering

Resum a self-energy into a symbolic [`ResummedPropagator`](@ref) with [`dyson_resum`](@ref),
re-expand resummed lines to finite order with [`dyson_expand`](@ref), or expand 2PI skeleton
self-energies into bare perturbative diagrams with [`expand_skeleton`](@ref). Extract semantic
Keldysh entries via [`component`](@ref) (or `Σ[:R]`, `Σ[:A]`, `Σ[:K]`), assemble matrix blocks
with [`matrix`](@ref), and export any symbolic expression or diagram to plain text, LaTeX,
Typst, TikZ, Graphviz DOT, or standalone SVG with [`render`](@ref).

```@example propagators
G_res = dyson_resum(Propagator(ϕ), Σ1)
(Σ1[:R], render(Σ1[:R], :latex))
```

```@docs
ResummedPropagator
dyson_resum
dyson_expand
expand_skeleton
component
matrix
render
```
