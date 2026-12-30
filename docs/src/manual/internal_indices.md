```@meta
CurrentModule = KeldyshContraction
```

# [Internal symmetries and large-N](@id internal-indices-manual)

When fields carry internal flavor, color, Lorentz, or spinor indices, declare symbolic
dimensions, index spaces, and tensor factors directly inside the interaction expression. See
[Perturbation theory and 2PI](@ref perturbation-theory) for the large-``N`` power-counting
convention.

## Symbolic dimensions, index spaces, and tensors

Declare symbolic dimension variables with [`@dims`](@ref) (exact `ExactScalars.ExactScalar` Laurent
expressions supporting rational powers such as `sqrt(N)`), choose or define an
[`AbstractIndexSpace`](@ref) ([`Orthogonal`](@ref), [`FundamentalSpace`](@ref),
[`AdjointSpace`](@ref), [`LorentzSpace`](@ref), [`SpinorSpace`](@ref)), and bind index
variables with [`@indices`](@ref) (raising or lowering metric indices with [`up`](@ref) and
[`down`](@ref)). Inside [`@indices`](@ref), concise space shorthands are available:
`O(N)` for [`Orthogonal`](@ref), `SU(N)` for [`FundamentalSpace`](@ref), `Adjoint(N)` for
[`AdjointSpace`](@ref), `Lorentz(4)` for [`LorentzSpace`](@ref), and `Spinor(4)` for
[`SpinorSpace`](@ref) (for example, `@indices a::O(N)`).

Built-in tensors include [`Delta`](@ref), [`Metric`](@ref), [`Epsilon`](@ref),
[`Pauli`](@ref), and [`SUNGenerator`](@ref). User-defined tensor rules extend contraction via
[`AbstractTensorRule`](@ref) and [`contract_tensors`](@ref).

```@example indices
using KeldyshContraction
using KeldyshContraction:
    AdjointSpace, FundamentalSpace, Orthogonal, Pauli, contract_tensors, down, up

@dims N
@indices a b :: Orthogonal(N)
@indices α β γ δ :: FundamentalSpace(2)
@indices μ :: AdjointSpace(2)

contract_tensors(Pauli(μ, α, β) * Pauli(μ, γ, δ))
```

```@docs
@dims
@indices
AbstractIndexSpace
IndexSpace
MetricKind
IndexVariance
space_name
space_dim
metric_kind
index_variance
SymIndex
same_index_label
AbstractTensor
tensor_indices
tensor_name
to_tensor_atom
contract_custom_atom
contract_custom_pair
contract_custom_cluster
TensorAtom
TensorExpr
Orthogonal
FundamentalSpace
AdjointSpace
LorentzSpace
SpinorSpace
up
down
Delta
Metric
Epsilon
Pauli
SUNGenerator
DiracGamma
momentum
AbstractTensorRule
DiracTraceRule
apply_tensor_rule!
ContractionContext
fresh_index!
DEFAULT_TENSOR_RULES
contract_tensors
large_n_order
truncate_large_n
```

## Large-N scaling in diagrams

Because symbolic dimension factors such as `λ / (4 * N)` or `g / sqrt(N)` live directly inside
the [`QExpr`](@ref) action, [`self_energy`](@ref) and [`twopi_action`](@ref) retain exact
symbolic ``N``-dependence automatically.

```@example indices
@params λ
@qfields ϕ::RealBoson

S_on = keldysh_action(-(λ / (4 * N)) * (ϕ[a] * ϕ[a]) * (ϕ[b] * ϕ[b]))
self_energy(S_on, 1)
```
