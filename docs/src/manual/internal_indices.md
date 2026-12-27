```@meta
CurrentModule = KeldyshContraction
```

# [Internal symmetries and large-N](@id internal-indices-manual)

When fields carry internal flavor, color, or spin indices with diagonal propagators, declare
symbolic dimensions, index spaces, and tensor factors directly inside the interaction
expression rather than wrapping diagrams in a closed symmetry model. See
[Perturbation theory and 2PI](@ref perturbation-theory) for the large-``N`` power-counting
convention.

## Symbolic dimensions, index spaces, and tensors

Declare symbolic dimension variables with [`@dims`](@ref) (exact multivariate Laurent
polynomials `DimPoly`, backed by `ExactCoefficients.Coeff`, supporting rational powers such
as `sqrt(N)`), construct open [`AbstractIndexSpace`](@ref) spaces with [`IndexSpace`](@ref),
[`SpinSpace`](@ref), or [`PauliSpace`](@ref), and bind index variables with [`@indices`](@ref).

Built-in [`AbstractTensor`](@ref) types include [`Delta`](@ref), [`Epsilon`](@ref),
[`Pauli`](@ref), and [`SUNGenerator`](@ref), and user-defined subtypes compose seamlessly
inside [`TensorExpr`](@ref) and [`contract_tensors`](@ref).

```@example indices
using KeldyshContraction
using KeldyshContraction: IndexSpace, SpinSpace, PauliSpace, Delta, Pauli, contract_tensors

@dims N
flavor = IndexSpace(:flavor, N)
@indices a b :: flavor
@indices α β γ δ :: SpinSpace()
@indices μ :: PauliSpace()

contract_tensors(Pauli(μ, α, β) * Pauli(μ, γ, δ))
```

```@docs
@dims
@indices
AbstractIndexSpace
IndexSpace
Orthogonal
Unitary
FundamentalSpace
AdjointSpace
LorentzSpace
SpinorSpace
SpinSpace
PauliSpace
IndexVariance
MetricKind
SymIndex
up
down
dual
AbstractTensor
TensorAtom
Delta
Metric
Epsilon
Pauli
SUNGenerator
MomVec
MomDot
TensorExpr
AbstractTensorRule
ContractionContext
fresh_index!
to_tensor_atom
contract_custom_atom
contract_custom_pair
contract_custom_cluster
contract_tensors
canonicalize_indices
```

## Large-N scaling and filtering

Because symbolic dimension factors such as `λ / (4 * N)` or `g / sqrt(N)` live directly inside
the [`QExpr`](@ref) action, [`self_energy`](@ref) and [`twopi_action`](@ref) compute exact
rational ``N``-polynomials automatically. Inspect the leading exponent with
[`large_n_order`](@ref) and isolate leading or subleading sectors with [`filter_large_n`](@ref).

```@example indices
@params λ
@qfields ϕ::Boson(real=true)

S_on = coherent_action((λ / (4 * N)) * (ϕ[a] * ϕ[a]) * (ϕ[b] * ϕ[b]))
Σ1 = self_energy(S_on, 1)
Σ1_lo = filter_large_n(Σ1; dim=N, max_subleading=0)
(KeldyshContraction.large_n_order(Σ1; dim=N), Σ1_lo)
```

```@docs
large_n_order
filter_large_n
```
