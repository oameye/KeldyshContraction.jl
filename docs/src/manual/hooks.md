```@meta
CurrentModule = KeldyshContraction
```

# [Adding your own physics](@id hooks-manual)

New physics is a new type with a few methods. No function of the package needs a new branch.

| To add | Define |
|---|---|
| A line: a bath, a measured spectrum, a cutoff | [`line_value`](@ref); `poles(model, line, k)` if it is rational, so that `Residues()` accepts it; [`spectral_branches`](@ref) for kinetics |
| A field kind | [`exchange_statistics`](@ref), [`kms_statistics`](@ref), [`causal_structure`](@ref), [`conjugation_structure`](@ref) |
| A contour | [`branches`](@ref), [`branch_sign`](@ref), [`is_imaginary`](@ref), [`default_basis`](@ref), [`block_components`](@ref) |
| A contraction rule | [`can_contract`](@ref), passed as `rule=` |
| A tensor or contraction identity | [`tensor_indices`](@ref), [`apply_tensor_rule!`](@ref) |

## Lines

An Ohmic bath in equilibrium. [`retarded_from_spectral`](@ref) gives Gᴿ from the spectral function:

```@example hooks
using KeldyshContraction
using KeldyshContraction: AbstractLineModel, Line, line_value, retarded_from_spectral

struct OhmicBath <: AbstractLineModel
    α::Float64
    cutoff::Float64
    β::Float64
end
spectrum(m::OhmicBath, ω) = m.α * ω * exp(-abs(ω) / m.cutoff)

function KeldyshContraction.line_value(m::OhmicBath, ::Line, ::Retarded, ω, k, params)
    return retarded_from_spectral(x -> spectrum(m, x), real(ω))
end
function KeldyshContraction.line_value(m::OhmicBath, l::Line, ::Advanced, ω, k, params)
    return conj(line_value(m, l, Retarded(), ω, k, params))
end
function KeldyshContraction.line_value(m::OhmicBath, ::Line, ::Keldysh, ω, k, params)
    iszero(ω) && return -2im * m.α / m.β
    return -im * coth(m.β * real(ω) / 2) * spectrum(m, real(ω))
end
nothing # hide
```

A mode `a` that couples to a field `X` of this bath has ``\Sigma = g^2 G_X``. The coupling is
quadratic, so pass it as `interaction`. Otherwise it is a part of S₀:

```@example hooks
@qfields a::Boson X::RealBoson
@params g ε
S = keldysh_action(
    im * bar(a) * partial(a, :t) - ε * bar(a) * a; interaction=-g * X * (a + bar(a))
)
Σ = self_energy(S, 2; target=a)
bath = (X => OhmicBath(0.1, 5.0, 2.0),)
value(c) = integrate(Σ[c], Domain(Residues()); at=(q=1.0,), lines=bath, params=(g=1.0,))
value(Keldysh) / (value(Retarded) - value(Advanced))   # coth(β ω / 2) = coth(1)
```

```@docs
AbstractLineModel
Line
line_value
```

## Fields, contours, rules and tensors

```@docs
AbstractContour
AbstractFieldKind
AbstractPropagatorRule
AbstractTensor
AbstractTensorRule
AntiperiodicKMS
ClassicalFDT
CommutingExchange
ComplexConjugation
DynamicalCausal
GrassmannExchange
NoKMS
PeriodicKMS
RealConjugation
StaticDisorderCausal
TwistedKMS
apply_tensor_rule!
block_components
branch_sign
branches
can_contract
causal_structure
conjugation_structure
default_basis
exchange_statistics
is_imaginary
kms_statistics
tensor_indices
```
