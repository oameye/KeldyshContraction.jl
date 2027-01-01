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
expressions supporting rational powers such as `sqrt(N)`) and bind index variables with
[`@indices`](@ref). The index spaces are `O(N)`, `SU(N)`, `Adjoint(N)`, `Lorentz(4)` and
`Spinor(4)`. [`up`](@ref) and [`down`](@ref) raise and lower metric indices.

Built-in tensors include [`Delta`](@ref), [`Metric`](@ref), [`Epsilon`](@ref),
[`Pauli`](@ref), and [`SUNGenerator`](@ref). User-defined tensor rules extend contraction via
[`AbstractTensorRule`](@ref) and [`contract_tensors`](@ref).

```@example indices
using KeldyshContraction
using KeldyshContraction: Pauli, contract_tensors

@dims N
@indices a b :: O(N)
@indices α β γ δ :: SU(2)
@indices μ :: Adjoint(2)

contract_tensors(Pauli(μ, α, β) * Pauli(μ, γ, δ))
```

```@docs
@dims
@indices
MetricKind
up
down
Delta
Metric
Epsilon
Pauli
SUNGenerator
DiracGamma
momentum
contract_tensors
large_n_order
truncate_large_n
```

## Large-N scaling in diagrams

Because symbolic dimension factors such as `λ / (4 * N)` or `g / sqrt(N)` live directly inside
the [`Action`](@ref), [`self_energy`](@ref) and [`twopi_action`](@ref) retain exact
symbolic ``N``-dependence automatically.

```@example indices
@params λ
@qfields ϕ::RealBoson

S_on = keldysh_action(-(λ / (4 * N)) * (ϕ[a] * ϕ[a]) * (ϕ[b] * ϕ[b]))
self_energy(S_on, 1)
```
