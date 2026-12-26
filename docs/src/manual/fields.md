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
KeldyshContraction.field_family
Classical
Quantum
One
Two
```

`bar` changes field orientation. For fermions it constructs the independent barred Grassmann variable; it is not an operator adjoint.

```@docs
bar
```

## Self-conjugate (real and Majorana) fields

Real scalar fields, real phonons, and Majorana fermions are self-conjugate (`bar(φ) == φ`). Construct them with `real_field` or the `self_conjugate=true` keyword on `FieldFamily`:

```julia
φ = KeldyshContraction.real_field(:φ)             # real bosonic scalar
χ = KeldyshContraction.real_field(:χ, Fermion)    # Majorana fermion
φc, φq = φ[Classical], φ[Quantum]
@assert bar(φc) == φc && bar(φq) == φq
```

During Wick contraction and 2PI generation, any two fields of the same self-conjugate family can pair directly without requiring opposite orientations, with exact bosonic symmetry factors and Grassmann exchange signs.

```@docs
KeldyshContraction.real_field
KeldyshContraction.is_self_conjugate
```

Coordinate derivatives remain symbolic until Fourier transformation.

```julia
∂xψ = partial(ψ1, :x)
∂xyψ = partial(partial(ψ1, :x), :y)
```

```@docs
partial
KeldyshContraction.derivatives
```

Bosonic products commute. Fermionic products obey Grassmann antisymmetry and nilpotency. Users normally work through ordinary `+`, `-`, `*`, and powers rather than constructing the package's algebra containers directly.

Numeric coefficient conversion is explicit (`KeldyshContraction.convert_coefficients` or `Base.rationalize`):

```@docs
KeldyshContraction.convert_coefficients
```

For finite-Trotter vertices, regularisation labels are attached by calling a field with `Regularisation.Plus` or `Regularisation.Minus`.

```@docs
KeldyshContraction.Regularisation
```

See [Equal-time regularisation](../theory/regularisation.md) for the physical meaning of these shifts.

## LaTeX, Typst, TikZ, DOT, and SVG rendering

Symbolic fields, expressions, interaction Lagrangians, edges, diagrams, propagators, self-energies, and 2PI effective actions can be rendered via the unified `render` function (`:latex`, `:typst`, `:tikz`, `:dot`, `:svg`):

```@docs
KeldyshContraction.render
```
