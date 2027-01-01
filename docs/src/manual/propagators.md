```@meta
CurrentModule = KeldyshContraction
```

# [Propagators and self-energy](@id propagators-manual)

From any [`Action`](@ref), every diagrammatic contraction returns
a unified [`DiagramExpr`](@ref). For the diagrammatic conventions and Dyson equation, see
[Perturbation theory and 2PI](@ref perturbation-theory).

## Perturbative correlators, propagators, self-energies, and vertices

Call [`correlator`](@ref) for general ``N``-point functions, [`propagator`](@ref) for dressed
two-point Keldysh propagators, [`self_energy`](@ref) for 1PI or skeleton self-energies,
[`effective_vertex`](@ref) for amputated ``N``-point 1PI vertices, and [`bubble`](@ref) for
composite-operator response bubbles. The quadratic terms of the action decide which fields
share a line, and `pairing=` in [`keldysh_action`](@ref) adds anomalous lines. Your own
[`AbstractPropagatorRule`](@ref), passed as `rule=`, overrides this.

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
```

## Free propagator

[`free_propagator`](@ref) reads G₀ from the quadratic terms of the action, as formulas in the
frequency `ω` and the momentum `k`. Its entries are lines, and [`substitute`](@ref) writes the
lines of a diagram out. A mode `a` that couples to a lossy mode `b`:

```@example propagators
@qfields a::Boson b::Boson
@params J κ
S_bath = keldysh_action(
    im * bar(a) * partial(a, :t) + im * bar(b) * partial(b, :t);
    interaction=-J * (bar(a) * b + bar(b) * a),
    jump_ops=[b => κ],
)
G₀ = free_propagator(S_bath)
Σ_bath = self_energy(S_bath, 2; target=a)[Retarded]
(G₀[Propagator(b, bar(b))][Retarded()], substitute(Σ_bath, G₀))
```

A line that starts and ends at one time is fixed by the canonical commutator, whatever the
state. Such a line is evaluated for you: `1(l1)` in a printed diagram is the commutator at one
point, ``\int_{l_1} 1``, and for a single mode it is the number 1.

```@docs
free_propagator
thermal
PropagatorMatrix
poles
```

## Numbers

[`integrate`](@ref) evaluates a diagram expression over a [`Domain`](@ref). The lines take their
values from S₀:

```@example propagators
@params ε U P
S_kerr = keldysh_action(
    im * bar(a) * partial(a, :t) - ε * bar(a) * a - (U // 2) * bar(a)^2 * a^2;
    jump_ops=[a => κ, bar(a) => P],
)
Σ_kerr = self_energy(S_kerr, 1)[Retarded]
integrate(Σ_kerr, Domain(Residues()); at=(q=0.2,), params=(ε=1.0, U=0.3, κ=0.6, P=0.2))
```

This is ``U(2n+1)`` with ``n = P/(κ-P) = 1/2``.

With vectors in `at`, `integrate` returns the matrix over all external points. For a one-loop
diagram this is a convolution if the external points have the spacing of the loop nodes. Load FFTW
to do it by FFT: `integrate(Σ, Domain(MomentumGrid(ks), Quadrature(ωs)); at=(q=(ωs, ks),), params)`.

`Residues()` is exact and needs rational lines. [`Quadrature`](@ref) takes frequency nodes and any
line:

```@example propagators
nodes = Quadrature(range(-400, 400; length=40001))
integrate(Σ_kerr, Domain(nodes); at=(q=0.2,), params=(ε=1.0, U=0.3, κ=0.6, P=0.2))
```

To integrate over the momentum adaptively, hand a domain with one momentum to QuadGK.jl. The
frequency integral stays exact. This is the density response of a gas with loss ``κ(1+k^2)``:

```@example propagators
using QuadGK
@params g
@qfields χ::RealBoson
S_gas = keldysh_action(
    im * bar(a) * partial(a, :t) - (1//2) * bar(partial(a, :x)) * partial(a, :x) -
    g * χ * bar(a) * a + (1//2) * χ^2;
    jump_ops=[a => κ, partial(a, :x) => κ, bar(a) => P],
)
at_momentum(k) = Domain(MomentumGrid([(k,)], [1.0]), Residues())
Π = compile(
    self_energy(S_gas, 2; target=χ)[Retarded], at_momentum(0.0); params=(g=1.0, κ=1.0, P=0.4)
)
quadgk(k -> integrate(Π, at_momentum(k); at=(q=(0.5, 1.0),)), -Inf, Inf)
```

`lines` replaces the line of a field. A table of values over `ω`, or over `(ω, k)`,
becomes a line through an interpolant of FastInterpolations.jl. Check the spacing of the table against the sharpest feature of the line:

```@example propagators
using FastInterpolations: cubic_interp
ωs = range(-6, 6; length=61)
G_K = cubic_interp(ωs, -2im .* exp.(-ωs .^ 2))
table = (R=(ω, k) -> 0.0im, A=(ω, k) -> 0.0im, K=G_K)
Σ_table = self_energy(keldysh_action(-(U // 2) * bar(a)^2 * a^2), 1)[Retarded]
integrate(Σ_table, Domain(Quadrature(ωs)); at=(q=0.0,), lines=(a => table,), params=(U=0.3,))
```

This is ``U ∫ e^{-ω^2} dω/π = U/\sqrt{π}``. A static disorder potential with variance 0.2 is a number, and
the Born self-energy is ``0.2/(ω-ε)``:

```@example propagators
@qfields c::Fermion W::QuenchedDisorder
S_dis = keldysh_action(
    im * bar(c) * partial(c, :t) - ε * bar(c) * c; interaction=-W * bar(c) * c
)
Σ_born = self_energy(S_dis, 2; target=c, skeleton=true)[Retarded]
integrate(Σ_born, Domain(Residues()); at=(q=0.3,), lines=(W => 0.2,), params=(ε=1.0,))
```

A resummed line takes the domain of its own loops. `substitute` puts it into another diagram, and
[`poles`](@ref) finds its spectrum:

```@example propagators
S_mode = keldysh_action(
    im * bar(a) * partial(a, :t) - ε * bar(a) * a + im * bar(b) * partial(b, :t);
    interaction=-J * (bar(a) * b + bar(b) * a),
    jump_ops=[b => κ],
)
G_a = dyson_resum(a, self_energy(S_mode, 2; target=a), Domain(Residues()))
poles(G_a; near=1.0, params=(ε=1.0, J=0.3, κ=0.5))
```

```@docs
Domain
Residues
Quadrature
integrate
Integrand
```

## Dyson resummation, skeleton expansion, and rendering

Resum a self-energy into a symbolic [`ResummedLine`](@ref) with [`dyson_resum`](@ref),
re-expand resummed lines to finite order with [`dyson_expand`](@ref), or expand 2PI skeleton
self-energies into bare perturbative diagrams with [`expand_skeleton`](@ref). Extract semantic
Keldysh entries via [`component`](@ref) (or `Σ[Retarded]`, `Σ[Advanced]`, `Σ[Keldysh]`),
assemble matrix blocks with [`matrix`](@ref), and export any symbolic expression or diagram
to plain text, LaTeX, Typst, CeTZ, TikZ, Graphviz DOT, or standalone SVG with [`render`](@ref)
(a `String`). [`topology`](@ref) names the shape of one diagram.

```@example propagators
using KeldyshContraction: LaTeX, render

G_res = dyson_resum(Propagator(ϕ), Σ1)
(Σ1[Retarded], render(Σ1[Retarded], LaTeX))
```

```@docs
ResummedLine
dyson_resum
bethe_salpeter_resum
ChannelKind
dyson_expand
expand_skeleton
component
Retarded
Advanced
Keldysh
Lesser
Greater
TimeOrdered
AntiTimeOrdered
Formal
matrix
render
LaTeX
Typst
CeTZ
SVG
TikZ
DOT
terms
weight
edges
loop_order
topology
Topology
symmetry_factor
```

## Automated physics invariant checks

Verify Keldysh causality, thermal KMS boundary conditions, fluctuation-dissipation relations,
detailed balance, and symbolic moment conservation on diagrams, contour blocks, and collision
kernels using [`check_invariants`](@ref).

```@docs
InvariantKind
InvariantCheckResult
InvariantReport
check_invariants
```
