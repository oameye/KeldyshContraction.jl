# Fourier and Wigner representations

`fourier_transform` converts coordinate-space diagrams to an exact momentum-space representation. Momentum conservation is solved symbolically and coordinate derivatives become momentum polynomials.

For a perturbative self-energy, Fourier routing must happen before amputation:

```julia
GF = fourier_transform(G)
ΣF = SelfEnergy(GF)
```

A coordinate-space `SelfEnergy` has already removed its external propagators and therefore cannot prove that derivative momentum factors at those endpoints were retained. Direct `fourier_transform(::SelfEnergy)` is rejected for that reason.

The 2PI route uses the same ordering. `twopi_fourier_self_energy` cuts the target full-propagator line while its interaction endpoints still exist, attaches the physical external propagator segments, routes and derivative-lowers the complete two-point graph, and only then amputates those segments.

```julia
ΣF = KeldyshContraction.twopi_fourier_self_energy(Γ2, ψ)
```

```@docs
fourier_transform
KeldyshContraction.twopi_fourier_self_energy
KeldyshContraction.evaluate_kinematic_factor
```

## Non-local and momentum-dependent vertices

For non-local interactions such as `V(x - y) ψ̄(x) ψ(x) ψ̄(y) ψ(y)` or general `n`-leg
momentum-dependent kernels `V(p_1, ..., p_n)`, construct a [`KeldyshContraction.VertexKernel`](@ref)
(or [`KeldyshContraction.transfer_kernel`](@ref)) and attach it to ordered field legs with
[`KeldyshContraction.nonlocal_vertex`](@ref) or [`KeldyshContraction.NonLocalVertex`](@ref).
[`KeldyshContraction.fourier_dressed_propagator`](@ref) supports arbitrary perturbation order
`Val(O)` and tracks the exact routed momentum entering each vertex slot at every bulk vertex
(returned via [`KeldyshContraction.vertex_factors`](@ref)), so Hartree (`V(0)`) and Fock
(`V(k - q)`) contractions at one loop and direct RPA bubble (`V(q)^2`) versus exchange sunset
(`V(q_1) V(q_2)`) diagrams at two loops remain distinct after amputation with `SelfEnergy`.
Equal-time `advanced_to_retarded` simplification is not applied (matching
`DressedPropagator(...; simplify=false)`), while causal loop filtering treats each bulk vertex
as an instantaneous spatial interaction `V(x - y) δ(t_x - t_y)`.

```@docs
KeldyshContraction.VertexKernel
KeldyshContraction.VertexFactor
KeldyshContraction.NonLocalVertex
KeldyshContraction.NonLocalFourierContribution
KeldyshContraction.transfer_kernel
KeldyshContraction.nonlocal_vertex
KeldyshContraction.vertex_kernel
KeldyshContraction.vertex_factors
KeldyshContraction.vertex_arguments
KeldyshContraction.fourier_dressed_propagator
KeldyshContraction.evaluate_vertex_factor
KeldyshContraction.evaluate_nonlocal_contribution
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
KeldyshContraction.vlasov_drift_term
KeldyshContraction.kadanoff_baym_gradient_lhs
```

Both transformations preserve the semantic retarded, advanced, and Keldysh components and the physical target-field provenance. Finite equal-time regularisation is also preserved until the kinetic reduction resolves it.

Users normally do not need to construct or dispatch on the Fourier/Wigner intermediate types. Pass the returned object directly to the next stage of the workflow.

See [Quantum kinetic theory](../theory/kinetics.md) for the approximation made after the Wigner representation is formed.