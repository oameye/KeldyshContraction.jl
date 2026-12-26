# 2PI effective action

`TwoPIEffectiveAction` is the diagrammatic entry point for self-consistent two-particle-irreducible
(2PI) approximations.

At fixed interaction order it generates the connected vacuum skeleton contribution

```math
\Gamma_2[G]
```

directly from the interaction action. The current compiler milestone is

```text
interaction action
    -> TwoPIEffectiveAction
    -> graph functional derivative
    -> physical SelfEnergy
```

This reaches self-energy compiler parity with KC's existing 1PI route. Dyson/Kadanoff--Baym
equation IR, self-consistent Fourier/Wigner routing, and numerical solution are deliberately
deferred beyond this milestone.

```@docs
TwoPIEffectiveAction
ChargedInteractionLagrangian
KeldyshContraction.field_charge
KeldyshContraction.twopi_terms
KeldyshContraction.twopi_self_energy
KeldyshContraction.twopi_self_energy_terms
KeldyshContraction.physical_self_energy
```

## Formal full propagators

The effective action is a functional of the **formal full propagator matrix**. This is different
from generating an ordinary physical vacuum expectation value.

In particular, KC's perturbative Wick path normally applies physical Keldysh identities while the
diagrams are generated: the quantum--quantum propagator is zero and causal vacuum loops vanish.
Those reductions must not be applied before differentiating ``\Gamma_2``. A contribution that
vanishes after restriction to the physical propagator manifold can still have a nonzero functional
derivative and therefore contribute to the proper self-energy.

For that reason the 2PI generator stores formal endpoint contractions directly and retains all
Keldysh matrix components, including `qq`, until functional differentiation has been performed. It
still enforces field-family compatibility, barred/unbarred orientation, exact bosonic/fermionic
Wick parity, connectedness, and two-particle irreducibility.

## Functional derivative and physical projection

KC represents a complex bosonic propagator as one oriented line from an unbarred field to its
barred partner. In this non-Nambu representation the stationary 2PI functional uses an `i Tr`
propagator trace, and `twopi_self_energy` implements

```math
\Sigma_{a b}(x,x') = i\,\frac{\delta\Gamma_2}{\delta G_{b a}(x',x)}.
```

This is equivalent to the familiar

```math
\Sigma = 2i\,\frac{\delta\Gamma_2}{\delta G^{T}}
```

when a complex field is written in an explicitly doubled Nambu representation: the Nambu trace
then carries an additional factor `1/2`. The two-body-loss 2PI derivation uses that doubled
convention, while KC's graph IR stores each oriented complex propagator only once. Importing the
Nambu `2i` prefactor directly into the oriented graph representation would therefore double-count
the self-energy.

The derivative is an exact graph operation. Each target-family full-propagator line is cut once,
the two cut vertices remain distinguished during canonicalization, and equivalent cuts accumulate
with their exact multiplicity.

The result remains a formal self-energy functional. Internal `qq` propagators are not removed at
this stage. `physical_self_energy` performs the subsequent restriction to the physical bosonic
Keldysh manifold and maps the surviving channels to the existing retarded, advanced, and Keldysh
`SelfEnergy` representation.

This order matters: cutting a formal `G_qq` line is what generates the physical Keldysh
self-energy channel. Imposing `G_qq = 0` before differentiation would erase it.

The graph-cut machinery is statistics-generic, and mixed Boson-Fermion 2PI effective actions
use `+i` for bosonic targets and `-i` for fermionic targets (certified against perturbative
self-energies). Purely fermionic `TwoPIEffectiveAction` differentiation remains explicitly guarded
until its single-family convention is independently enabled.

## Charged auxiliary interactions

`ChargedInteractionLagrangian` extends the interaction boundary without weakening the existing
`InteractionLagrangian` conservation contract. Each field family receives an immutable integer
U(1) charge, and every monomial must have zero orientation-weighted charge.

For the Hubbard--Stratonovich two-body-loss vertex,

```math
\bar\chi\psi^2 + \chi\bar\psi^2,
```

the assignments are `qψ = 1` and `qχ = 2`. Thus `bar(χ) ψ ψ` is neutral because
`-2 + 1 + 1 = 0`, although it does not contain equal raw numbers of barred and unbarred fields.
The ordinary interaction representation continues to reject this monomial.

The formal vacuum matcher evaluates the complete selected vertex product before pairing. Products
that do not contain equal total numbers of unbarred and barred fields have no complete Wick
matching and contribute zero. At leading nonzero order the charged cubic interaction therefore
selects one vertex of each orientation and produces the connected `G²D` 2PI skeleton without an
HS-specific topology path.

## Self-energy solver parity

The high-level 2PI route lowers to the same physical `SelfEnergy` compiler object as the existing
1PI route:

```julia
Σ1 = SelfEnergy(G)          # existing 1PI compiler
Σ2 = SelfEnergy(Γ2)         # single-family 2PI compiler
Σψ = SelfEnergy(Γ2, ψ)      # explicit target in a multi-family theory
Ωχ = SelfEnergy(Γ2, χ)
```

`SelfEnergy(Γ2, target)` is only a thin semantic lowering of

```julia
physical_self_energy(twopi_self_energy(Γ2, target))
```

and does not introduce another graph derivative or physical projection path. The target-free form
is accepted only when `Γ2` contains one field family; multi-family theories require an explicit
target.

Once lowered, `order`, `statistics`, `parameters`, `target_family`, `matrix`, and the retarded,
advanced, and Keldysh component accessors have exactly the same meaning as for the existing 1PI
`SelfEnergy` result.

## Fixed shape

The current constructor follows KC's explicit static-shape convention:

```julia
Γ2 = TwoPIEffectiveAction(L, Val(order), Val(edges))
```

For an interaction whose monomials each contain `N` fields,

```math
2E = O N,
```

where `O` is the interaction order and `E` is the number of full propagator lines in the vacuum
diagram.

The exact perturbative parameter monomial is retained. Semantic metadata are available through
`order`, `statistics`, `parameters`, `field_families`, and `twopi_terms`.

## Relation to `skeleton_self_energy`

`skeleton_self_energy` remains an independent perturbative oracle. It selects the 2PI subset of an
ordinary generated self-energy; it is not the semantic foundation of the 2PI compiler.

The certification invariant is

```text
SelfEnergy(TwoPIEffectiveAction(...))
    == independently generated skeleton_self_energy(...)
```

diagram by diagram, with exact multiplicities and Keldysh components.

## Non-perturbative resummed pair-response evaluation

After lowering a composite Hubbard--Stratonovich self-energy to a response-aware off-shell
collision expression, both the regular pair response `D_reg = D - D_0`
(`evaluate_resummed_pair_response`) and the full combined propagator `D = D_0 + D_reg`
(`evaluate_full_pair_response`) can be evaluated directly without expanding the Dyson
denominators `1 / Q_R` or `1 / Q_A`:

```@docs
KeldyshContraction.twopi_composite_fourier_self_energy
KeldyshContraction.response_aware_wigner_transform
KeldyshContraction.response_polarization
KeldyshContraction.ResummedPairResponseValue
KeldyshContraction.evaluate_resummed_pair_response
KeldyshContraction.evaluate_full_pair_response
KeldyshContraction.PhysicalPropagatorData
KeldyshContraction.PhysicalPropagatorModel
KeldyshContraction.PairPolarizationIntegrand
KeldyshContraction.pair_polarization_integrand
KeldyshContraction.PairPolarizationModel
KeldyshContraction.ResummedResponseExpressionIntegrand
KeldyshContraction.ResummedResponseCollisionIntegrand
KeldyshContraction.resummed_response_collision_integrand
```

## Higher-point 1PI effective vertices

`EffectiveVertex` and `effective_vertex` generalize 1PI diagram extraction beyond two-point
self-energies to arbitrary `N >= 2` amputated external legs (``\Gamma^{(3)}``, ``\Gamma^{(4)}``,
and higher):

```julia
Γ3 = KeldyshContraction.effective_vertex(L_phi3, (c, c, q), Val(3), Val(3))
Γ4 = KeldyshContraction.effective_vertex(L_psi4, (c, c, bar(c), bar(q)), Val(2), Val(2))
Γ2 = KeldyshContraction.effective_vertex(G)
```

Each diagram carries the standard effective-action weight ``(-i)(i^O / O!) i^E`` times the
interaction coefficient product and signed Wick multiplicity (reducing to the bare vertex at
tree level `O = 1, E = 0` and to ``\Gamma^{(2)} = -\Sigma`` at `N = 2`). External leg slots
`1..N` stay distinguished during bulk-vertex canonicalization so distinct momentum channels
(`s`, `t`, `u` in ``\phi^4``, particle-particle ladders vs particle-hole bubbles in complex
``|\psi|^4``) remain separated with their exact symmetry factors.

```@docs
KeldyshContraction.EffectiveVertex
KeldyshContraction.effective_vertex
KeldyshContraction.external_legs
KeldyshContraction.vertex_terms
KeldyshContraction.vertex_component
```

## 2PI Bethe-Salpeter four-point kernel

`BetheSalpeterKernel` and `bethe_salpeter_kernel` compute the 2PI four-point irreducible
kernel by functional differentiation of `TwoPIEffectiveAction` with respect to two full
propagators (or by cutting one internal propagator line of a 2PI self-energy):

```math
\Lambda^{(a,b)}_{r_1 c_1; r_2 c_2}(x_1, x_1'; x_2, x_2')
= \frac{\delta \Sigma^{(a)}_{r_1 c_1}(x_1, x_1')}{\delta G^{(b)}_{c_2 r_2}(x_2', x_2)}
= \eta_a \frac{\delta^2 \Gamma_2}{\delta G^{(b)}_{c_2 r_2}(x_2', x_2)\, \delta G^{(a)}_{c_1 r_1}(x_1', x_1)},
```

where ``\eta_a = +i`` for a bosonic first target family `a` and ``\eta_a = -i`` for a fermionic
first target family `a` (matching `twopi_self_energy`). Formal full-propagator components are
retained by default; call `physical_bethe_salpeter_kernel` (or pass `physical=true`) to
project onto the physical Keldysh propagator manifold.

```@docs
KeldyshContraction.BetheSalpeterKernel
KeldyshContraction.bethe_salpeter_kernel
KeldyshContraction.bethe_salpeter_terms
KeldyshContraction.bethe_salpeter_component
KeldyshContraction.physical_bethe_salpeter_kernel
KeldyshContraction.target_families
```

## Nambu--Gor'kov anomalous propagators

Passing `anomalous=true` to `TwoPIEffectiveAction` generalizes formal 2PI vacuum contraction to
include anomalous pairings `⟨ψ ψ⟩` (`F`) and `⟨bar(ψ) bar(ψ)⟩` (`F̄`) alongside normal
`⟨ψ bar(ψ)⟩` (`G`) propagators for bosonic, fermionic, and mixed theories (including shifted
condensate interactions `ShiftedInteractionLagrangian`).

Functional differentiation with respect to each block of the 2×2 Nambu--Gor'kov propagator
matrix is available either per channel via `twopi_self_energy(Γ2, target; channel=..., physical=...)`
(`:normal`, `:anomalous`, `:anomalous_bar`, `:normal_transpose`) or as a complete 2×2 block via
`nambu_twopi_self_energy(Γ2, target; physical=...)`:

```julia
Γ2 = TwoPIEffectiveAction(L, Val(1), Val(2); anomalous=true)
Σ_nambu = KeldyshContraction.nambu_twopi_self_energy(Γ2, ψ; physical=true)
Σ11, Σ12, Σ21, Σ22 = Σ_nambu.normal, Σ_nambu.anomalous, Σ_nambu.anomalous_bar, Σ_nambu.normal_transpose
```

```@docs
KeldyshContraction.NambuTwoPISelfEnergy
KeldyshContraction.nambu_twopi_self_energy
```
