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
    title: Unified bosonic and fermionic algebra
    details: Work with classical/quantum bosons, Larkin–Ovchinnikov fermions, self-conjugate real or Majorana fields, derivatives, and equal-time Trotter regulators.
  - icon: ⧗
    title: 1PI and 2PI diagram compilers
    details: Generate dressed propagators, 1PI self-energies, higher-point effective vertices, 2PI vacuum skeletons, Nambu–Gor'kov blocks, and Bethe–Salpeter kernels.
  - icon: ∮
    title: Quantum-kinetic collision compiler
    details: Route momenta exactly, apply Wigner and Kadanoff–Baym lowering, integrate internal frequencies, and quotient loop symmetries into canonical collision kernels.
  - icon: Δ
    title: Finite-width and linear response
    details: Evaluate analytic Lorentzian spectral models, self-consistent product-rule linearizations, moment projections, and collective-mode poles.
  - icon: ∑
    title: Internal symmetries and Matsubara contour
    details: Contract O(N), SU(N), and Pauli spin indices for large-N expansions, and evaluate three-branch Konstantinov–Perel Langreth rules.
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
contour interaction action ``S_{\mathrm{int}}``, it compiles Wick contractions into dressed
propagators ``\hat G``, 1PI and 2PI self-energies ``\hat\Sigma``, and Kadanoff–Baym collision
kernels [KadanoffBaym1962, Sieberer2016, Gerbino2025](@cite):

```math
I_{\mathrm{coll}} = i\Sigma^K - F_k\, i\left(\Sigma^R - \Sigma^A\right).
```

## Get started

Install the development version in Julia's package manager:

```julia-repl
pkg> add https://github.com/oameye/KeldyshContraction.jl
```

Declare a bosonic field, define a coherent contact interaction, and compile the second-order
Boltzmann collision kernel:

```julia
using KeldyshContraction

@qfields ϕ::Boson
c, q = ϕ[Classical], ϕ[Quantum]
elastic = -((1 // 2) * (c^2 + q^2) * bar(c) * bar(q) + (1 // 2) * c * q * (bar(c)^2 + bar(q)^2))

L = InteractionLagrangian(elastic, :g)
G = DressedPropagator(L, Val(2), Val(5))
C = collision_kernel(G)
```

See the [Manual](@ref fields-and-actions-manual) for the public workflow and
[Theory](@ref keldysh-theory) for conventions and derivations.

## Main features

### Perturbative and 2PI diagrams

[`DressedPropagator`](@ref), [`SelfEnergy`](@ref), and [`EffectiveVertex`](@ref) perform exact
fixed-order Wick contractions with bosonic symmetry factors and fermionic permutation parity.
[`TwoPIEffectiveAction`](@ref) builds the Luttinger–Ward / CJT vacuum functional ``\Gamma_2[G]``
and derives physical self-energies, [`NambuSelfEnergy`](@ref) blocks, [`BetheSalpeterKernel`](@ref)
four-point kernels, and condensate equations of motion. See
[2PI effective action and condensates](@ref twopi-and-condensates-manual).

### Strict-quasiparticle and finite-width kinetics

[`collision_kernel`](@ref) compiles a dressed propagator directly into a canonical
[`CollisionKernel`](@ref), while each intermediate stage ([`fourier_transform`](@ref),
[`wigner_transform`](@ref), [`kinetic_expression`](@ref), [`off_shell_collision`](@ref),
[`spectral_dispersive`](@ref), [`reduce_frequencies`](@ref), [`reduce_occupations`](@ref),
[`quotient_momenta`](@ref)) remains public for derivations and finite-width Lorentzian modeling.
See [Kinetic reduction and linear response](@ref kinetics-manual) and
[Finite-width kinetics](@ref finite-width-manual).
