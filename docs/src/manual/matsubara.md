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
