```@meta
CurrentModule = KeldyshContraction
```

# [Finite-width kinetics](@id finite-width-manual)

Finite-width analysis branches off [`spectral_dispersive`](@ref) before the strict
quasiparticle frequency limit. It evaluates factorized Lorentzian powers and regular Cauchy
convolutions analytically, then composes directly with [`evaluate`](@ref),
[`reduce_occupations`](@ref), [`linearize`](@ref), and [`project`](@ref). For the analytic
integrals and the repeated-line caveat, see [Finite-width spectral models](@ref finite-width-theory).

## Spectral models and frequency boundaries

Specify each broadened spectral line with [`LorentzianSpectralData`](@ref) and assemble a
model over every resolved line of a finite-width collision with
[`LorentzianSpectralModel`](@ref). Choose how the microscopic external frequency is handled
when calling [`evaluate`](@ref) or [`linearize`](@ref):

- [`FixedFrequency`](@ref) evaluates the collision at a fixed microscopic frequency
  ``\omega_{\mathrm{ext}}``.
- [`IntegrateExternal`](@ref) integrates the remaining external Lorentzian line analytically
  by Cauchy stability.

```@example finite_width
using KeldyshContraction

@qfields ϕ::Boson
c, q = ϕ[Classical], ϕ[Quantum]
elastic = -((1 // 2) * (c^2 + q^2) * bar(c) * bar(q) + (1 // 2) * c * q * (bar(c)^2 + bar(q)^2))
L = InteractionLagrangian(elastic, :g)

ΣW = wigner_transform(SelfEnergy(fourier_transform(DressedPropagator(L, Val(2), Val(5)))); gradient_order=Val(0))
sd = KeldyshContraction.spectral_dispersive(KeldyshContraction.off_shell_collision(KeldyshContraction.kinetic_expression(ΣW)))
fw = KeldyshContraction.reduce_frequencies(sd, KeldyshContraction.LorentzianSpectralModel)

model = KeldyshContraction.LorentzianSpectralModel(
    KeldyshContraction.LorentzianSpectralData(1.0, 0.25, 1.0), fw
)
ev = KeldyshContraction.evaluate(fw, model, KeldyshContraction.IntegrateExternal())
```

To linearize self-consistently when ``(E, \Gamma, Z)`` depend on the occupation state, pass a
response callback `(atom, line) -> (δE, δΓ, δZ)` to [`linearize`](@ref); inspect the total,
occupation, and spectral-response pieces with [`component`](@ref) (`:total`, `:occupation`,
`:spectral`), and project the result onto a matrix with [`project`](@ref).

```@docs
LorentzianSpectralData
LorentzianSpectralModel
FixedFrequency
IntegrateExternal
```
