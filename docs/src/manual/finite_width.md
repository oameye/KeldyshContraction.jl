```@meta
CurrentModule = KeldyshContraction
```

# [Finite-width kinetics](@id finite-width-manual)

Finite-width analysis evaluates factorized Lorentzian powers and regular Cauchy convolutions
analytically before the strict-quasiparticle limit, then composes directly with
[`evaluate`](@ref), [`linearize`](@ref), and [`project`](@ref). For the analytic integrals
and the repeated-line caveat, see [Finite-width spectral models](@ref finite-width-theory).

## Open spectral models and Lorentzian evaluation

Pass `spectral=Lorentzian` to [`collision_kernel`](@ref) to obtain the finite-width frequency
collision directly from a [`QExpr`](@ref) action or [`DiagramExpr`](@ref) self-energy, in
contrast to the default strict-quasiparticle [`Quasiparticle`](@ref) model. Specify broadened
quasiparticle lines with [`Lorentzian`](@ref) (a concrete [`AbstractSpectralModel`](@ref)
accepting constant or callable `(E, Γ, Z)` parameters) and choose how the external frequency
is treated via the `ω` keyword:

- `ω=nothing` (default) integrates the remaining external Lorentzian line analytically by
  Cauchy stability.
- `ω::Real` evaluates at a fixed microscopic frequency ``\omega_{\mathrm{ext}}``.

```@example finite_width
using KeldyshContraction
using KeldyshContraction:
    Lorentzian, OccupationComponent, SpectralComponent, component, evaluate, linearize

@qfields ϕ::Boson
@params g
Sg = keldysh_action(-(g // 2) * bar(ϕ)^2 * ϕ^2)

fw = collision_kernel(Sg, 2; spectral=Lorentzian)
lor = Lorentzian(1.0, 0.25)
ev_ext = evaluate(fw, lor)
ev_fix = evaluate(fw, lor; ω=1.0)
lin_sc = linearize(fw, lor, 1.0; response=(_atom, _line) -> (0.0, 0.1, 0.0))
(
    length(component(lin_sc, OccupationComponent)),
    length(component(lin_sc, SpectralComponent)),
)
```

Inspect the total, occupation, and spectral-response pieces of `lin_sc` with
[`component`](@ref) ([`TotalComponent`](@ref), [`OccupationComponent`](@ref),
[`SpectralComponent`](@ref)), and project the result onto a matrix with [`project`](@ref).

```@docs
AbstractSpectralModel
Quasiparticle
Lorentzian
FiniteWidthFrequencyCollision
MultiSectorFiniteWidthCollision
FiniteWidthEvaluatedCollision
FiniteWidthLinearization
TotalComponent
OccupationComponent
SpectralComponent
```
