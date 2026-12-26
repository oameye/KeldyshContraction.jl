```@meta
CurrentModule = KeldyshContraction
```

# [Propagators and self-energy](@id propagators-manual)

From an interaction action, choose the perturbative object matching the correlation function
you need. For the diagrammatic conventions and Dyson equation, see
[Perturbation theory and 2PI](@ref perturbation-theory).

## Perturbative two-point and higher-point functions

Construct a fixed-order [`DressedPropagator`](@ref) when you need the full perturbative
two-point function (or want to route momenta via [`fourier_transform`](@ref) before
amputation). When only the coordinate-space 1PI self-energy is needed, construct
[`SelfEnergy`](@ref) directly from the interaction to avoid materializing reducible diagrams.
For ``N \ge 2`` amputated external legs (``\Gamma^{(3)}``, ``\Gamma^{(4)}``, and higher), use
[`EffectiveVertex`](@ref).

```@example propagators
using KeldyshContraction

@qfields ϕ::Boson
c, q = ϕ[Classical], ϕ[Quantum]
elastic = -((1 // 2) * (c^2 + q^2) * bar(c) * bar(q) + (1 // 2) * c * q * (bar(c)^2 + bar(q)^2))
L = InteractionLagrangian(elastic, :g)

G1 = DressedPropagator(L, Val(1), Val(3))
Σ1 = SelfEnergy(G1)
```

```@docs
DressedPropagator
SelfEnergy
EffectiveVertex
```

## Wick contractions, topologies, and skeletons

For low-level diagrammatic inspection, [`wick_contraction`](@ref) expands a field product into
signed contractions, [`topologies`](@ref) groups diagrams by graph topology, and
[`skeleton_self_energy`](@ref) filters a 1PI self-energy to its two-particle-irreducible
skeletons.

```@docs
wick_contraction
topologies
skeleton_self_energy
```

## Inspecting components and rendering

Access retarded, advanced, and Keldysh entries semantically with [`component`](@ref) or
assemble the full Keldysh matrix with [`matrix`](@ref). Metadata accessors [`order`](@ref) and
[`statistics`](@ref) work uniformly across propagators, self-energies, and 2PI functionals.
Export any symbolic field, interaction, diagram, or two-point object to LaTeX, Typst,
`tikz-feynman`, Graphviz DOT, or standalone SVG with [`render`](@ref).

```@example propagators
KeldyshContraction.component(Σ1, :retarded)
```

```@docs
component
matrix
order
statistics
render
```
