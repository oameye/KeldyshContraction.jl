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

Choose an [`AbstractContour`](@ref): [`KeldyshContour`](@ref) for two-branch real-time
evolution or [`KonstantinovPerelContour`](@ref) for three-branch real-time plus imaginary-time
evolution at inverse temperature ``\beta``. Custom contours implement [`BranchId`](@ref),
[`branches`](@ref), [`branch_sign`](@ref), [`is_imaginary`](@ref), [`default_basis`](@ref),
and [`block_components`](@ref).

Discretize the contour with [`ContourGrid`](@ref), construct exact free thermal Green's
functions as a [`ContourBlock`](@ref) via [`thermal_propagator`](@ref), drop initial thermal
correlations cleanly with [`restrict_contour`](@ref), and evaluate fourth-order Gregory
generalized Langreth convolutions with [`langreth_convolution`](@ref).

```@example matsubara
using KeldyshContraction
using KeldyshContraction:
    ContourGrid,
    KeldyshContour,
    KonstantinovPerelContour,
    component,
    langreth_convolution,
    restrict_contour,
    thermal_propagator

grid_kp = ContourGrid(KonstantinovPerelContour(2.0); nt=8, dt=0.2, nτ=11)
G_kp = thermal_propagator(grid_kp, Fermion; energy=1.0)
C_full = langreth_convolution(G_kp, G_kp, grid_kp)

grid_kel = ContourGrid(KeldyshContour(); nt=8, dt=0.2)
G_kel = restrict_contour(G_kp, KeldyshContour())
C_asym = langreth_convolution(G_kel, G_kel, grid_kel)
size(component(C_full, Lesser)), size(component(C_asym, Lesser))
```

```@docs
AbstractContour
KeldyshContour
KonstantinovPerelContour
OTOCContour
BranchId
BranchKind
branches
branch_sign
is_imaginary
default_basis
block_components
ContourGrid
ContourBlock
RightMixing
LeftMixing
Wightman
thermal_propagator
restrict_contour
langreth_convolution
k_convolution
SelfEnergyMode
BubbleMode
```
