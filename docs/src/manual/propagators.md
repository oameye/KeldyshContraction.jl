# Propagators and self-energy

`DressedPropagator` generates the perturbative two-point function at a chosen interaction order. The number of propagator edges is static and is therefore supplied as a `Val`.

```julia
G = DressedPropagator(L, Val(2), Val(5))
```

Equal-time/Trotter shifts are preserved by default (`preserve_regularisation=true`); pass `preserve_regularisation=false` to strip them after Wick contraction.

```@docs
DressedPropagator
```

The retarded, advanced, and Keldysh components are accessed semantically rather than through storage fields.

```@docs
KeldyshContraction.component
KeldyshContraction.matrix
KeldyshContraction.order
KeldyshContraction.statistics
```

For direct diagrammatic work, `wick_contraction` exposes the underlying Wick expansion and `KeldyshContraction.topologies` groups diagrams by graph topology.

```@docs
wick_contraction
KeldyshContraction.topologies
```

`SelfEnergy` amputates the external lines and retains the irreducible two-point diagrams. If the dressed propagator is already needed, extract the self-energy from it directly,

```julia
Σ = SelfEnergy(G)
```

If only the self-energy is required, construct it directly from the interaction (bosonic or fermionic, single or a `LagrangianSum`),

```julia
Σ = SelfEnergy(L, Val(2), Val(5))
```

which avoids materializing reducible dressed-propagator diagrams. Both routes produce the same fixed-order self-energy and support the same `target`, `simplify`, and regularisation choices used by `DressedPropagator`.

```@docs
SelfEnergy
```

For a sum of interactions, `DressedPropagator` and `SelfEnergy` preserve the perturbative parameter sectors. Index the result with the same symbolic parameter expressions used to label the interactions.

The package constructs the fixed-order 1PI self-energy; a nonlinear Dyson iteration is not performed automatically. See [Perturbation theory and self-consistency](../theory/perturbation.md).