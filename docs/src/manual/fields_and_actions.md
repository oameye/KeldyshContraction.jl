```@meta
CurrentModule = KeldyshContraction
```

# [Fields and interactions](@id fields-and-actions-manual)

Every calculation starts by declaring physical field families and assembling a contour
interaction action as a [`QExpr`](@ref). For the underlying RAK and Larkin–Ovchinnikov
conventions, see [Schwinger–Keldysh field theory](@ref keldysh-theory).

## Declaring fields and field traits

Use [`@qfields`](@ref) to declare bosonic, real scalar, fermionic, Majorana, ghost, quenched
disorder, Martin–Siggia–Rose, or Popov–Fedotov field families. Brackets `[...]` bind contour
branches ([`Forward`](@ref), [`Backward`](@ref), [`Matsubara`](@ref), [`Classical`](@ref),
[`Quantum`](@ref)) and internal symmetry indices; parentheses `(...)` bind spacetime
coordinates and Trotter regulators. Custom field species plug into the algebra through the
open [`AbstractFieldKind`](@ref) trait interface.

```@example fields
using KeldyshContraction

@qfields ψ::Boson(charge=1) χ::Boson(charge=2) ϕ::RealBoson c::Fermion
(ψ[Classical], ϕ[Quantum], bar(c))
```

```@docs
@qfields
Boson
RealBoson
Fermion
Majorana
Ghost
QuenchedDisorder
MSRField
PopovFedotov
Forward
Backward
Matsubara
Classical
Quantum
bar
at_branch
AbstractFieldKind
exchange_statistics
kms_statistics
causal_structure
conjugation_structure
CommutingExchange
GrassmannExchange
PeriodicKMS
AntiperiodicKMS
TwistedKMS
ClassicalFDT
NoKMS
DynamicalCausal
StaticDisorderCausal
InstantaneousCausal
RealConjugation
ComplexConjugation
```

## Derivatives, regularization, and expressions

Attach symbolic coordinate derivatives with [`partial`](@ref) and equal-time Trotter
regulators with [`Regularization`](@ref); see [Equal-time regularization](@ref regularisation-theory).
Declare symbolic parameters with [`@params`](@ref) (backed by exact `ExactScalars.ExactScalar`),
c-number backgrounds with [`@cfields`](@ref), spacetime sites with [`@coords`](@ref), and
non-local interaction kernels with [`@kernels`](@ref). Manipulate any [`QExpr`](@ref) or
degree-split [`Action`](@ref) with [`substitute`](@ref), `simplify`, [`coeff`](@ref),
[`sector`](@ref), and [`rewrite`](@ref).

```@example fields
@params g
@coords x y
@kernels V(symmetric=true)
L_nl = -(g // 2) * V(x - y) * bar(c(x)) * bar(c(y)) * c(y) * c(x)
```

```@docs
partial
covariant_partial
FundamentalGenerator
keldysh_op
Regularization
@params
@cfields
@coords
@kernels
QExpr
Action
substitute
coeff
map_coefficients
series
sector
rewrite
to_contour_basis
DefaultBasis
```

## Contour rotation and action builders

Construct rotated actions directly from microscopic Lagrangians, Lindblad jump operators, or
retarded bilocal influence kernels:

- [`keldysh_action`](@ref) builds the rotated contour action from a Lagrangian `L` (and
  optional `jump_ops=[L_i => γ_i]`) in any [`AbstractContourBasis`](@ref)
  ([`SymmetricRAK`](@ref), [`AsymmetricRAK`](@ref), [`LarkinOvchinnikov`](@ref),
  [`MajoranaRAK`](@ref), or [`ContourPM`](@ref)).
- [`lindblad_action`](@ref) builds a Trotter-regulated Markovian dissipative action with exact
  Grassmann parity.
- [`influence_action`](@ref) constructs double-contour Feynman–Vernon influence actions for
  retarded bilocal kernels.
- [`split_action`](@ref) separates an action by quantum-field degree into background, linear,
  quadratic, and interaction sectors; [`change_basis`](@ref) converts between contour bases.

```@example fields
@params γ
S_g = keldysh_action(-(g // 2) * bar(ψ)^2 * ψ^2)
S_γ = lindblad_action(ψ^2 => γ)
S_full = keldysh_action(-(g // 2) * bar(ψ)^2 * ψ^2; jump_ops=[ψ^2 => γ])
S_full == S_g + S_γ
```

```@docs
AbstractContourBasis
Mat2
BasisNormalization
SymmetricRAK
AsymmetricRAK
LarkinOvchinnikov
MajoranaRAK
ContourPM
unbarred_rotation_matrix
barred_rotation_matrix
basis_normalization
keldysh_action
lindblad_action
influence_action
msr_action
AbstractStochasticCalculus
Ito
Stratonovich
split_action
change_basis
```
