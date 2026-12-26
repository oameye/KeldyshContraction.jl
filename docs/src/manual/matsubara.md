```@meta
CurrentModule = KeldyshContraction
```

# [Matsubara contour](@id matsubara-manual)

When finite-time initial correlations are kept alongside real-time evolution, represent
two-point contour functions on the three-branch Konstantinov–Perel contour
``\mathcal{C} = \mathcal{C}_+ \cup \mathcal{C}_- \cup \mathcal{C}_M``. For the component
normalizations, generalized Langreth rules, and KMS boundary conditions, see
[Matsubara–Keldysh contour](@ref matsubara-theory).

## Three-branch blocks and generalized Langreth rules

Tag contour segments with [`ContourBranch`](@ref) and store the seven real-time, Matsubara, and
mixing components in [`MatsubaraKeldyshBlock`](@ref). Use [`langreth_product`](@ref) for
algebraic or matrix products and [`langreth_convolution`](@ref) when passing custom real-time
and imaginary-time convolution operators.

```@example matsubara
using KeldyshContraction

A = KeldyshContraction.MatsubaraKeldyshBlock(
    Boson;
    retarded=1.0, advanced=1.0, lesser=0.2, greater=1.2, matsubara=0.5,
    right_mixing=0.1, left_mixing=0.1,
)
B = KeldyshContraction.MatsubaraKeldyshBlock(
    Boson;
    retarded=0.5, advanced=0.5, lesser=0.3, greater=0.8, matsubara=0.4,
    right_mixing=0.2, left_mixing=0.2,
)
C = KeldyshContraction.langreth_product(A, B)
(C.retarded, C.matsubara, C.lesser)
```

```@docs
ContourBranch
MatsubaraKeldyshBlock
langreth_product
langreth_convolution
```
