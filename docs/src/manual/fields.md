# Fields and algebra

Declare physical field families with `@qfields`. A family is either bosonic or fermionic; its Keldysh component is selected by indexing.

```julia
using KeldyshContraction

@qfields ϕ::Boson ψ::Fermion
c, q = ϕ[Classical], ϕ[Quantum]
ψ1, ψ2 = ψ[One], ψ[Two]
```

`Classical`/`Quantum` are the bosonic Keldysh labels; `One`/`Two` are the fermionic Larkin--Ovchinnikov labels.

```@docs
KeldyshContraction.@qfields
Boson
Fermion
Mixed
FieldFamily
Field
field_family
One
Two
```

`bar` changes field orientation. For fermions it constructs the independent barred Grassmann variable; it is not an operator adjoint.

```@docs
bar
```

Coordinate derivatives remain symbolic until Fourier transformation.

```julia
∂xψ = partial(ψ1, :x)
∂xyψ = partial(partial(ψ1, :x), :y)
```

```@docs
partial
derivatives
```

Bosonic products commute. Fermionic products obey Grassmann antisymmetry and nilpotency. Users normally work through ordinary `+`, `-`, `*`, and powers rather than constructing the package's algebra containers directly.

Numeric coefficient conversion is explicit rather than value-dependent:

```@docs
convert_coefficients
rationalize_coefficients
```

For finite-Trotter vertices, regularisation labels are attached by calling a field with `Regularisation.Plus` or `Regularisation.Minus`.

```@docs
KeldyshContraction.Regularisation
```

See [Equal-time regularisation](../theory/regularisation.md) for the physical meaning of these shifts.

## LaTeX and Typst rendering

Symbolic fields, expressions, interaction Lagrangians, edges, and diagrams can be rendered directly to LaTeX or Typst math without AST intermediaries:

```@docs
KeldyshContraction.write_latex
KeldyshContraction.write_typst
KeldyshContraction.latex_string
KeldyshContraction.typst_string
```
