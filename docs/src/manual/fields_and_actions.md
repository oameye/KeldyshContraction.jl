```@meta
CurrentModule = KeldyshContraction
```

# [Fields and interactions](@id fields-and-actions-manual)

Every calculation starts by declaring physical field families and assembling a contour
[`Action`](@ref). For the underlying RAK and Larkin–Ovchinnikov
conventions, see [Schwinger–Keldysh field theory](@ref keldysh-theory).

## Declaring fields and field traits

Use [`@qfields`](@ref) to declare bosonic, real scalar, fermionic, Majorana, ghost, quenched
disorder, Martin–Siggia–Rose, or Popov–Fedotov field families. Brackets `[...]` bind contour
branches ([`Forward`](@ref), [`Backward`](@ref), [`Matsubara`](@ref), [`Classical`](@ref),
[`Quantum`](@ref)) and internal symmetry indices; parentheses `(...)` bind spacetime
coordinates and Trotter regulators. For your own species see
[Adding your own physics](@ref hooks-manual).

```@example fields
using KeldyshContraction

@qfields ψ::Boson(charge=1) χ::Boson(charge=2) ϕ::RealBoson c::Fermion
(ψ[Classical], ϕ[Quantum], bar(c))
```

The field kind fixes the statistics and the lines. A Majorana field is its own conjugate, and a
`QuenchedDisorder` field is static:

```@example fields
@qfields χ₁::Majorana χ₂::Majorana W::QuenchedDisorder
(χ₁ * χ₂ == -χ₂ * χ₁, bar(χ₁) == χ₁)
```

```@docs
@qfields
Boson
RealBoson
Fermion
Majorana
Ghost
QuenchedDisorder
MSRJField
PopovFedotov
Forward
Backward
Matsubara
Classical
Quantum
bar
at_branch
```

## Derivatives, regularization, and expressions

Attach symbolic coordinate derivatives with [`partial`](@ref). The builders add the time order of
jump operators themselves; see [Equal-time regularization](@ref regularisation-theory).
Declare symbolic parameters with [`@params`](@ref) (backed by exact `ExactScalars.ExactScalar`),
c-number backgrounds with [`@cfields`](@ref), spacetime sites with [`@coords`](@ref), and
non-local interaction kernels with [`@kernels`](@ref). Manipulate any [`QExpr`](@ref) or
degree-split [`Action`](@ref) with [`substitute`](@ref), [`coeff`](@ref),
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
keldysh_op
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
DefaultBasis
```

## Contour rotation and action builders

Construct rotated actions directly from microscopic Lagrangians and Lindblad jump operators:

- [`keldysh_action`](@ref) builds the rotated contour action from a Lagrangian `L` (and
  optional `jump_ops=[L_i => γ_i]`) in any contour basis
  ([`SymmetricRAK`](@ref), [`AsymmetricRAK`](@ref), [`LarkinOvchinnikov`](@ref),
  [`MajoranaRAK`](@ref), or [`ContourPM`](@ref)).
- [`lindblad_action`](@ref) builds a Trotter-regulated Markovian dissipative action with exact
  Grassmann parity.
- [`msrj_action`](@ref) builds the response-field action of a Langevin equation.
- Every builder returns an [`Action`](@ref) with background, linear, quadratic, and
  interaction sectors. Actions add with `+`; [`change_basis`](@ref) converts between contour bases.

```@example fields
@params γ
S_g = keldysh_action(-(g // 2) * bar(ψ)^2 * ψ^2)
S_γ = lindblad_action(ψ^2 => γ)
S_full = keldysh_action(-(g // 2) * bar(ψ)^2 * ψ^2; jump_ops=[ψ^2 => γ])
S_full == S_g + S_γ
```

[`coeff`](@ref) takes the terms of one coupling:

```@example fields
coeff(S_full, γ) * γ == S_γ
```

`L` is a [`Weyl`](@ref) symbol by default. With [`NormalOrdered`](@ref) it is an operator with every
`ψ̄` to the left, and the commutators appear as extra quadratic terms:

```@example fields
S_normal = keldysh_action(-(g // 2) * bar(ψ)^2 * ψ^2; ordering=NormalOrdered)
S_weyl = keldysh_action(-(g // 2) * bar(ψ)^2 * ψ^2; ordering=Weyl)
(S_weyl == S_g, S_normal == S_g)
```

### Langevin equations

[`msrj_action`](@ref) takes the drift and the noise strength of ``∂_t φ = \mathrm{drift} + η``. When
the noise depends on the field, choose [`Ito`](@ref) or [`Stratonovich`](@ref). The two differ by
the drift ``∂_φ(\mathrm{noise})/4``:

```@example fields
@qfields h::MSRJField
@params r T
S_ito = msrj_action(-r * h, g^2 * h^2; field=h, calculus=Ito)
S_str = msrj_action(-r * h, g^2 * h^2; field=h, calculus=Stratonovich)
S_str == msrj_action(-r * h + g^2 * h / 2, g^2 * h^2; field=h, calculus=Ito)
```

```@docs
SymmetricRAK
AsymmetricRAK
LarkinOvchinnikov
MajoranaRAK
ContourPM
keldysh_action
lindblad_action
msrj_action
StochasticCalculus
Ito
Stratonovich
OperatorOrdering
Weyl
NormalOrdered
change_basis
```
