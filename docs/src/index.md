```@raw html
---
layout: home

hero:
  name: KeldyshContraction.jl
  text: Symbolic Schwinger–Keldysh field theory and quantum kinetics
  tagline: Derive perturbative diagrams, 2PI self-energies, and kinetic collision kernels symbolically in Julia.
  actions:
    - theme: brand
      text: Manual
      link: manual/fields_and_actions/
    - theme: alt
      text: Theory
      link: theory/keldysh/
    - theme: alt
      text: Literature
      link: literature/
    - theme: alt
      text: View on GitHub
      link: https://github.com/oameye/KeldyshContraction.jl

features:
  - icon: 〰️
    title: Expression-first Keldysh algebra
    details: Write microscopic Hamiltonians and Lindblad jump operators directly and rotate automatically into RAK, Larkin–Ovchinnikov, or Majorana Keldysh actions with exact Trotter shifts.
  - icon: ⧗
    title: 1PI and 2PI diagram compilers
    details: Generate dressed propagators, 1PI self-energies, higher-point effective vertices, 2PI vacuum skeletons, Nambu–Gor'kov blocks, and Bethe–Salpeter kernels from one unified action expression.
  - icon: ∮
    title: Quantum-kinetic collision compiler
    details: Route momenta exactly, apply Wigner and Kadanoff–Baym lowering, integrate internal frequencies, and quotient loop symmetries into canonical collision kernels.
  - icon: Δ
    title: Open spectral, background, and Wigner protocols
    details: Extend kinetics with custom occupation backgrounds, Lorentzian spectral models, self-consistent linearizations, moment projections, and Wigner jet arithmetic.
  - icon: ∑
    title: Open index spaces, tensors, and contours
    details: Contract arbitrary symbolic dimensions, O(N), SU(N), Pauli, and user-defined tensors for large-N expansions, and evaluate two- and three-branch Langreth rules.
  - icon: ✓
    title: Exact, type-stable Julia workflow
    details: Keep exact rational and symbolic coefficients end to end, with LaTeX, Typst, TikZ, DOT, and SVG rendering built in.
---
```

```@meta
CurrentModule = KeldyshContraction
```

`KeldyshContraction.jl` performs symbolic perturbation theory and quantum-kinetic reduction on
the Schwinger–Keldysh contour [Schwinger1961, Keldysh1965, Kamenev2011](@cite). Starting from a
microscopic Hamiltonian or Lindblad jump operator, it rotates the action automatically into the
Keldysh basis and compiles Wick contractions into dressed propagators ``\hat G``, 1PI and 2PI
self-energies ``\hat\Sigma``, and Kadanoff–Baym collision kernels
[KadanoffBaym1962, Sieberer2016, Gerbino2025](@cite):

```math
I_{\mathrm{coll}} = i\Sigma^K - F_k\, i\left(\Sigma^R - \Sigma^A\right).
```

## Get started

Install the development version in Julia's package manager:

```julia-repl
pkg> add https://github.com/oameye/KeldyshContraction.jl
```

Declare a bosonic field and coupling, rotate a coherent contact interaction automatically, and
compile the second-order Boltzmann collision kernel:

```julia
using KeldyshContraction

@qfields ϕ::Boson
@params g

S = coherent_action((g // 2) * bar(ϕ)^2 * ϕ^2)
C = collision_kernel(S, 2)
```

See the [Manual](@ref fields-and-actions-manual) for the public workflow and
[Theory](@ref keldysh-theory) for conventions and derivations.

## Main features

### Expression-first actions and 1PI/2PI diagrams

Write interactions directly as [`QExpr`](@ref) expressions with [`coherent_action`](@ref),
[`lindblad_action`](@ref), and [`contour_action`](@ref), combining fields, couplings,
condensate backgrounds, non-local [`Kernel`](@ref) factors, and internal index tensors in one
algebra. Lower them directly with [`propagator`](@ref), [`self_energy`](@ref),
[`effective_vertex`](@ref), [`twopi_action`](@ref), [`nambu_self_energy`](@ref), and
[`bethe_salpeter`](@ref). See [Fields and interactions](@ref fields-and-actions-manual) and
[2PI effective action and condensates](@ref twopi-and-condensates-manual).

### Strict-quasiparticle and finite-width kinetics

[`collision_kernel`](@ref) compiles an action or dressed propagator directly into a canonical
[`CollisionKernel`](@ref) (or a finite-width [`Lorentzian`](@ref) collision via
`spectral=Lorentzian`), while every intermediate stage ([`fourier_transform`](@ref),
[`wigner_transform`](@ref), [`kinetic_expression`](@ref), [`off_shell_collision`](@ref),
[`spectral_dispersive`](@ref), [`reduce_frequencies`](@ref), [`reduce_occupations`](@ref),
[`quotient_momenta`](@ref)) remains public for derivations and custom spectral modeling.
See [Kinetic reduction and linear response](@ref kinetics-manual) and
[Finite-width kinetics](@ref finite-width-manual).
