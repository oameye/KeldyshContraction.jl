# Fourier and Wigner representations

`fourier_transform` converts coordinate-space diagrams to an exact momentum-space representation. Momentum conservation is solved symbolically and coordinate derivatives become momentum polynomials.

```julia
ΣF = fourier_transform(Σ)
```

```@docs
fourier_transform
```

`wigner_transform` then separates centre and relative coordinates. The gradient order is explicit: `Val(0)` produces a homogeneous Wigner representation (used by the kinetic compiler) and `Val(1)` produces an inhomogeneous Wigner representation with [`KeldyshContraction.InhomogeneousWignerContext`](@ref), alongside first-gradient Moyal star-product helpers.

```julia
ΣW0 = wigner_transform(ΣF; gradient_order=Val(0))
ΣW1 = wigner_transform(ΣF; gradient_order=Val(1))
```

```@docs
wigner_transform
KeldyshContraction.InhomogeneousWignerContext
KeldyshContraction.WignerPhaseSpaceJet
KeldyshContraction.moyal_poisson_bracket
KeldyshContraction.moyal_star_product
```

Both transformations preserve the semantic retarded, advanced, and Keldysh components and the physical target-field provenance. Finite equal-time regularisation is also preserved until the kinetic reduction resolves it.

Users normally do not need to construct or dispatch on the Fourier/Wigner intermediate types. Pass the returned object directly to the next stage of the workflow.

See [Quantum kinetic theory](../theory/kinetics.md) for the approximation made after the Wigner representation is formed.