```@meta
CurrentModule = KeldyshContraction
```

# [Fields and interactions](@id fields-and-actions-manual)

Every calculation starts by declaring physical field families and assembling an interaction
action on the Schwinger–Keldysh contour. For the underlying RAK and Larkin–Ovchinnikov
conventions, see [Schwinger–Keldysh field theory](@ref keldysh-theory).

## Declaring fields

Use [`@qfields`](@ref) to declare bosonic or fermionic field families and index them by their
Keldysh component: [`Classical`](@ref) / [`Quantum`](@ref) for [`Boson`](@ref) fields and
[`One`](@ref) / [`Two`](@ref) for [`Fermion`](@ref) fields. Mixing bosonic and fermionic fields
in one expression promotes the statistics automatically to [`Mixed`](@ref).

```@example fields
using KeldyshContraction

@qfields ϕ::Boson ψ::Fermion
c, q = ϕ[Classical], ϕ[Quantum]
ψ1, ψ2 = ψ[One], ψ[Two]
(c, q, ψ1, ψ2)
```

```@docs
@qfields
FieldFamily
Field
Boson
Fermion
Mixed
Classical
Quantum
One
Two
field_family
```

## Orientation and self-conjugate fields

Use [`bar`](@ref) to toggle between unbarred and barred fields. For real bosonic scalars,
phonons, or Majorana fermions, construct a self-conjugate family with [`real_field`](@ref) so
that `bar(φ) == φ`.

```@example fields
φ = KeldyshContraction.real_field(:φ)
bar(φ[Classical]) == φ[Classical]
```

```@docs
bar
real_field
is_self_conjugate
```

## Derivatives, regularisation, and coefficients

Attach symbolic coordinate derivatives with [`partial`](@ref) and equal-time Trotter regulators
with [`Regularisation`](@ref) before building a dissipative interaction; see
[Equal-time regularisation](@ref regularisation-theory). Use [`convert_coefficients`](@ref)
when switching between exact rational and floating-point coefficients.

```@example fields
∂xψ = partial(ψ1, :x)
KeldyshContraction.derivatives(∂xψ)
```

```@docs
partial
derivatives
Regularisation
convert_coefficients
```

## Interaction actions

Choose the interaction container matching the symmetry and locality of the vertex:

- [`InteractionLagrangian`](@ref) for local, charge-conserving vertices (sums of interactions
  keep each coupling sector distinct).
- [`ChargedInteractionLagrangian`](@ref) for local vertices with explicit integer ``U(1)``
  charges, such as Hubbard–Stratonovich cubic couplings ``\bar\chi\psi^2 + \chi\bar\psi^2``.
- [`NonLocalVertex`](@ref) together with [`VertexKernel`](@ref) or [`transfer_kernel`](@ref)
  for momentum-dependent or bilocal interactions ``V(x - y)``.

```@example fields
elastic = -((1 // 2) * (c^2 + q^2) * bar(c) * bar(q) + (1 // 2) * c * q * (bar(c)^2 + bar(q)^2))
L = InteractionLagrangian(elastic, :g)
```

```@docs
InteractionLagrangian
ChargedInteractionLagrangian
field_charge
NonLocalVertex
VertexKernel
transfer_kernel
```

Use the provenance accessors to inspect the participating field families, external target
family, and perturbative parameter monomials across any interaction or downstream diagram
object.

```@docs
field_families
target_family
parameters
```
