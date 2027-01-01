```@meta
CurrentModule = KeldyshContraction
```

# [Matsubara contour](@id matsubara-manual)

When finite-time initial correlations are kept alongside real-time evolution, represent
two-point contour functions on the three-branch Konstantinov–Perel contour
``\mathcal{C} = \mathcal{C}_+ \cup \mathcal{C}_- \cup \mathcal{C}_M``. For the component
normalizations, generalized Langreth rules, and KMS boundary conditions, see
[Matsubara–Keldysh contour](@ref matsubara-theory).

## Open contours, contour grids, and generalized Langreth rules

Choose [`KeldyshContour`](@ref) for two-branch real-time evolution or
[`KonstantinovPerelContour`](@ref) for three-branch real-time plus imaginary-time evolution at
inverse temperature ``\beta``. For your own contour see [Adding your own physics](@ref hooks-manual).

Discretize the contour with [`ContourGrid`](@ref), compile a line of the
[`free_propagator`](@ref) on it as a [`ContourBlock`](@ref), drop initial thermal correlations with [`restrict_contour`](@ref), and evaluate fourth-order Gregory
generalized Langreth convolutions with [`langreth_convolution`](@ref).

```@example matsubara
using KeldyshContraction

@qfields ψ::Fermion
@params ε
S = keldysh_action(im * bar(ψ) * partial(ψ, :t) - ε * bar(ψ) * ψ)
G₀ = free_propagator(S; distribution=thermal(2.0; μ=0))

grid_kp = ContourGrid(KonstantinovPerelContour(2.0); nt=8, dt=0.2, nτ=11)
G_kp = compile(G₀[Propagator(ψ)], grid_kp; params=(ε=1.0,))
C_full = langreth_convolution(G_kp, G_kp, grid_kp)

grid_kel = ContourGrid(KeldyshContour(); nt=8, dt=0.2)
G_kel = restrict_contour(G_kp, KeldyshContour())
C_asym = langreth_convolution(G_kel, G_kel, grid_kel)
size(C_full[Lesser]), size(C_asym[Lesser]), size(C_full[Matsubara])
```

## Time evolution

Load [KadanoffBaym.jl](https://github.com/NonequilibriumDynamics/KadanoffBaym.jl) to solve the
Kadanoff-Baym equations of an action. `kbsolve!(S, Σ, occupations, (t0, tmax); params)` takes the
free part, the loss and the noise from S₀ and the memory integrals from Σ. Their stepper chooses the
time grid. A mode with interaction and two-body loss:

```@example evolution
using KeldyshContraction, KadanoffBaym

@qfields a::Boson
@params ε U γ
S = keldysh_action(
    im * bar(a) * partial(a, :t) - ε * bar(a) * a - (U//2) * bar(a)^2 * a^2; jump_ops=[a^2 => γ]
)
t, w, G = kbsolve!(
    S, self_energy(S, 1), (a => 0.8,), (0.0, 3.0); params=(ε=1.0, U=0.3, γ=0.5)
)
n = -imag(G[Propagator(a)][Lesser][end, end])
(n, 0.8 / (1 + 4 * 0.5 * 0.8 * 3))    # dn/dt = -4γn² in mean field
```

- `Σ` is one self-energy, a tuple of them, or a 2PI action. Use `twopi_action(S, 1:2)` when S₀
  couples several fields: it gives the self-energy of every pair, and then energy is conserved.
- Σ has one vertex, or two vertices with a leg at each. Real fields, pairing and momenta are refused.
- `G` holds a [`ContourBlock`](@ref) per line on the grid `t`, and `w` are its integration weights.
- The initial state has no correlations. Other keywords, such as `atol`, `rtol` and `dtmax`, go to
  the stepper.

## Reference

```@docs
KeldyshContour
KonstantinovPerelContour
OTOCContour
BranchId
ContourGrid
ContourBlock
compile(::KeldyshContraction.PropagatorEntry{<:KeldyshContraction.AbstractDistribution,KeldyshContraction.AllComponents}, ::ContourGrid)
RightMixing
LeftMixing
Wightman
restrict_contour
langreth_convolution
```
