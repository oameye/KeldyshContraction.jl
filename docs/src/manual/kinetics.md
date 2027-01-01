```@meta
CurrentModule = KeldyshContraction
```

# [Kinetics](@id kinetics-manual)

[`collision_kernel`](@ref) reduces an action to the collision integral of one field, a
[`Collision`](@ref). It is an exact symbolic object. [`compile`](@ref) turns it into a rate on a
momentum grid, and [`linearize`](@ref) into a relaxation matrix. The derivation from the
Kadanoff-Baym equations is in [Quantum kinetic theory](@ref kinetics-theory).

## The collision integral

```@example kinetics
using KeldyshContraction

@qfields ϕ::Boson
@params g γ γp γl
L = im * bar(ϕ) * partial(ϕ, :t) - (1//2) * bar(partial(ϕ, :x)) * partial(ϕ, :x) -
    (g//2) * bar(ϕ)^2 * ϕ^2
S = keldysh_action(L; jump_ops=[bar(ϕ) => γp, ϕ => γl])
C = collision_kernel(S, 2)
```

One-body pump and loss sit in S₀. They enter the kernel once, next to the scattering. `n_ϕ(k)` is
the occupation, and `δ` stands for ``2\pi\delta``. `C[g^2]` selects a coupling, and
[`dilute_limit`](@ref) and [`classical_limit`](@ref) keep the lowest and highest powers of the
occupation.

A real field is read as ``\varphi = b + \bar b`` with a positive energy, so its line has a branch at
``\varepsilon`` and one at ``-\varepsilon``. This gives emission and absorption:

```@example kinetics
@qfields c::Fermion φ::RealBoson
@params λ
Ce = collision_kernel(keldysh_action(-λ * φ * bar(c) * c), 2; target=c)
```

At second order in a loss rate, some diagrams have pinched frequency integrals. The kernel then
says that it left out a sector, and `compile` refuses it until you accept the finite part with
[`regular_branch`](@ref):

```@example kinetics
using KeldyshContraction: regular_branch

C2 = collision_kernel(lindblad_action(ϕ^2 => γ), 2)
```

```@docs
collision_kernel(::Action, ::Union{Int,AbstractUnitRange{Int}})
Collision
CollisionKernel
ReducedFrequencyCollision
AffineCollision
OffsetComponent
DistributionComponent
regular_branch
pinch_branch
StrictPinch
RegularPinch
AllPinch
dilute_limit
classical_limit
```

## Rates on a momentum grid

A process that conserves energy needs the half width `OnShell(η)` of its energy conservation in the
[`Domain`](@ref). Lines that you do not give come from S₀, undamped:

```@example kinetics
using KeldyshContraction: MomentumGrid

D = Domain(MomentumGrid(range(-5, 5; length=41)), OnShell(0.2))
params = (g=1.0, γp=0.2, γl=0.5)
rhs = compile(C, D; params)
maximum(abs, rhs(fill(0.2 / 0.3, 41)))   # the steady state n = γp / (γl - γp)
```

Without S₀, or to replace it, give a [`Quasiparticle`](@ref) per field. Key the occupations by
field when there are several. `rhs(dn, n, p, t)` has the form of an ODE function.

```@example kinetics
lines = (c => Quasiparticle(k -> k^2 / 2), φ => Quasiparticle(k -> 0.5))
rate = compile(Ce, D; lines, params=(λ=1.0,))
n = (c=[1 / (exp(2(k[1]^2 / 2 - 1)) + 1) for k in D.grid.points], φ=fill(0.6, 41))
integrate(rate(n), D)                    # scattering conserves the number
```

A line may carry a weight and a half width, `Quasiparticle(ε; weight, width)`. The half widths of all
lines of a process, the outer one included, add to the one of the rule. Your own line model needs
one method, [`spectral_branches`](@ref).

```@docs
Quasiparticle
OnShell
spectral_branches
retarded_from_spectral
CollisionRHS
compile(::Collision, ::Domain)
```

## Linear response

[`linearize`](@ref) varies the occupation of the target around a background. `project` restricts the
response to modes. For processes without energy conservation or momentum factors, and for those that
conserve the number, the number mode is symbolic:

```@example kinetics
using KeldyshContraction: EnergyMoment, NumberMoment, linearize, project

matrix(project(linearize(C, 2//3), (NumberMoment(),)))
```

On a grid `matrix` gives the full Jacobian, or the projected one, with every shell, coupling and
measure included. It is exact, since the rate is a polynomial in the occupation:

```@example kinetics
n0 = [0.3exp(-k[1]^2) for k in D.grid.points]
J = matrix(linearize(C, n0), D; params)
modes = (NumberMoment(), EnergyMoment())
size(J), matrix(project(linearize(C, n0), modes), D; params)
```

```@docs
LinearizedCollision
ProjectedCollision
BackgroundStyle
PointwiseBackground
MomentumBackground
background_style
background_value
evaluate
linearize
LinearizedCollisionKernel
BackgroundLinearizedCollisionKernel
LinearizedCollisionIntegrandKernel
project
CollisionMomentProjection
ProjectedCollisionMatrix
NumberMoment
EnergyMoment
```

## Other compiled objects

[`compile`](@ref) also evaluates momentum-space self-energies and real-time contour
self-energies, and [`emit_code`](@ref) writes standalone Julia source.

```@docs
collective_mode_poles
CollectiveModePole
MomentumGrid
radial_momentum_grid
NonlocalCollisionKernel
compile
CompiledPlan
CompiledCollision
CompiledContourSelfEnergy
CompiledNonlocalCollision
CompiledFiniteWidthCollision
emit_code
```
