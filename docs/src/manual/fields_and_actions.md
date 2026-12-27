```@meta
CurrentModule = KeldyshContraction
```

# [Fields and interactions](@id fields-and-actions-manual)

Every calculation starts by declaring physical field families and assembling a contour
interaction action as a [`QExpr`](@ref). For the underlying RAK and Larkin–Ovchinnikov
conventions, see [Schwinger–Keldysh field theory](@ref keldysh-theory).

## Declaring fields

Use [`@qfields`](@ref) to declare bosonic or fermionic field families, including real scalars
(`real=true`), Majorana fermions (`Fermion(real=true)`), and fields with custom integer
``U(1)`` charges (`charge=q`). Brackets `[...]` bind Keldysh components ([`Classical`](@ref) /
[`Quantum`](@ref) for [`Boson`](@ref), [`One`](@ref) / [`Two`](@ref) for [`Fermion`](@ref),
or contour branches `+` / `-`) and internal symmetry indices; parentheses `(...)` bind
spacetime coordinates and Trotter regulators. Mixing bosonic and fermionic fields promotes
statistics automatically to [`Mixed`](@ref).

```@example fields
using KeldyshContraction

@qfields ψ::Boson(charge=1) χ::Boson(charge=2) ϕ::Boson(real=true) c::Fermion
(ψ[Classical], c[One], KeldyshContraction.is_self_conjugate(ϕ), KeldyshContraction.field_charge(χ))
```

```@docs
@qfields
FieldFamily
Field
Boson
RealBoson
Fermion
Majorana
Ghost
QuenchedDisorder
MSRField
PopovFedotov
Mixed
Classical
Quantum
One
Two
Forward
Backward
Matsubara
BranchKind
BranchId
at_branch
field_family
bar
is_self_conjugate
field_charge
AbstractFieldKind
FieldKindTag
ExchangeStatistics
CommutingExchange
GrassmannExchange
KMSStatistics
PeriodicKMS
AntiperiodicKMS
TwistedKMS
ClassicalFDT
NoKMS
CausalStructure
DynamicalCausal
StaticDisorderCausal
InstantaneousCausal
ConjugationStructure
ComplexConjugation
RealConjugation
exchange_statistics
kms_statistics
causal_structure
conjugation_structure
```

## Derivatives, regularisation, and coefficients

Attach symbolic coordinate derivatives with [`partial`](@ref) (accepting a coordinate symbol
such as `:x` or a [`@coords`](@ref) variable) and equal-time Trotter regulators with
[`Regularisation`](@ref); see [Equal-time regularisation](@ref regularisation-theory). Use
[`convert_coefficients`](@ref) when switching between exact rational and floating-point
coefficients.

```@example fields
∂xψ = partial(c[One], :x)
KeldyshContraction.derivatives(∂xψ)
```

```@docs
partial
covariant_partial
derivatives
indexed_derivatives
Regularisation
convert_coefficients
```

## Couplings, backgrounds, coordinates, and non-local kernels

Declare symbolic couplings with [`@params`](@ref), uniform c-number backgrounds with
[`@cfields`](@ref), discrete spacetime coordinates with [`@coords`](@ref), and non-local
interaction kernels with [`Kernel`](@ref). All of these compose with quantum fields inside one
canonical [`QExpr`](@ref) algebra with simultaneous [`substitute`](@ref).

```@example fields
@params g
@coords x y
V = KeldyshContraction.Kernel(:V; symmetric=true)
H_nl = (g // 2) * V(x - y) * bar(c(x)) * bar(c(y)) * c(y) * c(x)
```

```@docs
@params
@cfields
@coords
@kernels
Kernel
BilocalKernel
KernelAtom
FactorKey
WeightExpr
AbstractWeightedSum
QExpr
Action
substitute
coeff
sector
collect_terms
filter_terms
series
integrate_by_parts
rewrite
```

## Contour rotation and action builders

Rather than expanding Keldysh polynomials by hand, construct rotated actions directly from
microscopic Hamiltonians and Lindblad jump operators:

- [`coherent_action`](@ref) builds ``-(H_+ - H_-)`` and rotates using an
  [`AbstractKeldyshBasis`](@ref) ([`DefaultBasis`](@ref), [`SymmetricRAK`](@ref),
  [`AsymmetricRAK`](@ref), [`LarkinOvchinnikov`](@ref), or [`MajoranaRAK`](@ref)).
- [`lindblad_action`](@ref) builds the Markovian dissipative Keldysh action with automatic
  Grassmann parity and Trotter time-step shifts (`Plus` / `Minus`).
- [`contour_action`](@ref) combines a coherent Hamiltonian and a list of `L => γ` jump
  operator pairs in one call; [`keldysh_rotate`](@ref) rotates an arbitrary `(+/-)` contour
  expression directly.

```@example fields
@params γ
S_g = coherent_action((g // 2) * bar(ψ)^2 * ψ^2)
S_γ = lindblad_action(ψ^2, γ)
S_full = contour_action((g // 2) * bar(ψ)^2 * ψ^2; jump_ops=[ψ^2 => γ])
S_full == S_g + S_γ
```

```@docs
AbstractContourBasis
AbstractKeldyshBasis
DefaultBasis
SymmetricRAK
AsymmetricRAK
LarkinOvchinnikov
MajoranaRAK
ContourPM
BasisNormalization
ContourMeta
unbarred_rotation_matrix
barred_rotation_matrix
basis_normalization
keldysh_action
coherent_action
lindblad_action
contour_action
influence_action
split_action
keldysh_rotate
change_basis
to_contour_basis
keldysh_op
is_keldysh_real
is_keldysh_causal
```

Use the provenance accessors to inspect the participating field families, external target
family, and perturbative parameter monomials across any action or downstream diagram object.

```@docs
field_families
target_family
parameters
```
