```@meta
CurrentModule = KeldyshContraction
```

# [Matsubara contour](@id matsubara-manual)

When finite-time initial correlations are kept alongside real-time evolution, represent
two-point contour functions on the three-branch Konstantinov–Perel contour
``\mathcal{C} = \mathcal{C}_+ \cup \mathcal{C}_- \cup \mathcal{C}_M``. For the component
normalizations, generalized Langreth rules, and KMS boundary conditions, see
[Matsubara–Keldysh contour](@ref matsubara-theory).

## Open contours, contour blocks, and generalized Langreth rules

Choose an [`AbstractContour`](@ref): [`KeldyshContour`](@ref) for two-branch real-time
evolution or [`KonstantinovPerelContour`](@ref) for three-branch real-time plus imaginary-time
evolution at inverse temperature ``\beta``. Store components in a [`ContourBlock`](@ref),
inspect its geometry with [`contour`](@ref), and drop initial thermal correlations cleanly with
[`restrict_contour`](@ref).

[`langreth_product`](@ref) and [`langreth_convolution`](@ref) dispatch on the contour geometry,
automatically inferring ``\Delta\tau = \beta / n_\tau`` on [`KonstantinovPerelContour`](@ref).

```@example matsubara
using KeldyshContraction
using KeldyshContraction:
    KeldyshContour, KonstantinovPerelContour, ContourBlock, restrict_contour, langreth_convolution

β = 2.0
nt, nτ = 4, 8
GR = ComplexF64[i >= j ? -im * exp(-0.1 * (i - j)) : 0.0 for i in 1:nt, j in 1:nt]
GA = ComplexF64.(GR')
GL = ComplexF64[0.2im * exp(-0.05 * abs(i - j)) for i in 1:nt, j in 1:nt]
GG = GL + (GR - GA)
GM = ComplexF64[-0.5 * exp(-0.2 * abs(i - j)) for i in 1:nτ, j in 1:nτ]
Grm = ComplexF64[0.3 * exp(-0.1 * (i + j)) for i in 1:nt, j in 1:nτ]
Glm = ComplexF64[0.3 * exp(-0.1 * (i + j)) for i in 1:nτ, j in 1:nt]

G_kp = ContourBlock(
    KonstantinovPerelContour(β), Fermion;
    retarded=GR, advanced=GA, lesser=GL, greater=GG,
    matsubara=GM, right_mixing=Grm, left_mixing=Glm,
)
C_full = langreth_convolution(G_kp, G_kp; dt=0.25)
C_asym = langreth_convolution(restrict_contour(G_kp, KeldyshContour()), restrict_contour(G_kp, KeldyshContour()); dt=0.25)
(C_full, C_asym)
```

```@docs
ContourBranch
AbstractContour
KeldyshContour
KonstantinovPerelContour
FloquetContour
branches
branch_sign
contour_order
is_imaginary
default_basis
block_components
KeldyshStorage
KPStorage
OTOCStorage
ContourGrid
ContourBlock
contour
thermal_propagator
restrict_contour
langreth_product
langreth_convolution
langreth_convolution_slice
compile_contour
CompiledContourSelfEnergy
```
