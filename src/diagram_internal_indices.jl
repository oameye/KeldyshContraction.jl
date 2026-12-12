#########################
#   Symmetry Models
#########################

abstract type InternalSymmetryModel end

function _dimension_symbol(x::CSym)::Symbol
    SymbolicUtils.iscall(x) &&
        throw(ArgumentError("symbolic internal dimension must be a single symbol"))
    return Symbol(string(x))
end

function _resolve_exchange_sign(statistics)::Int8
    if statistics === nothing
        return Int8(0)
    elseif statistics === Boson
        return Int8(1)
    elseif statistics === Fermion
        return Int8(-1)
    else
        throw(ArgumentError("statistics must be Boson, Fermion, or nothing"))
    end
end

"""
    ONModel(; dimension=:N, coupling_power=0)
    ONModel(N; coupling_power=0)

`O(N)` scalar symmetry model with totally symmetric quartic vertex tensor
``T_{abcd} = \\frac{1}{3}(\\delta_{ab}\\delta_{cd} + \\delta_{ac}\\delta_{bd} + \\delta_{ad}\\delta_{bc})``.

Pass an integer `N` to evaluate at a fixed flavor count, or a `Symbol` / `SymbolicUtils`
symbol to retain exact symbolic `N` dependence. Set `coupling_power = -1` for the standard
large-`N` coupling normalization ``\\lambda / (4! N)``.
"""
struct ONModel <: InternalSymmetryModel
    dimension_name::Symbol
    dimension_value::Int
    coupling_power::Int

    function ONModel(dimension_name::Symbol, dimension_value::Int, coupling_power::Int)
        dimension_value >= 0 ||
            throw(ArgumentError("dimension_value must be non-negative, got $dimension_value"))
        return new(dimension_name, dimension_value, coupling_power)
    end
end

function ONModel(; dimension::Symbol=:N, coupling_power::Integer=0)
    return ONModel(dimension, 0, Int(coupling_power))
end
function ONModel(N::Integer; coupling_power::Integer=0)
    N > 0 || throw(ArgumentError("concrete flavor dimension N must be positive, got $N"))
    return ONModel(:N, Int(N), Int(coupling_power))
end
function ONModel(N::Symbol; coupling_power::Integer=0)
    return ONModel(N, 0, Int(coupling_power))
end
function ONModel(N::CSym; coupling_power::Integer=0)
    return ONModel(_dimension_symbol(N), 0, Int(coupling_power))
end

"""
    SUNModel(; dimension=:N, coupling_power=0, statistics=nothing)
    SUNModel(N; coupling_power=0, statistics=nothing)

`U(N)` / `SU(N)` fundamental vector symmetry model for ``(\\psi^\\dagger_a \\psi_a)^2``
quartic interactions with unnormalized direct (Hartree) and exchange (Fock) contractions
``\\delta_{u_1 b_1}\\delta_{u_2 b_2} \\pm \\delta_{u_1 b_2}\\delta_{u_2 b_1}``.

This convention yields `N + 1` for bosons and `N - 1` for fermions on the 1-loop tadpole
self-energy (unlike [`ONModel`](@ref), which divides by `3` so `N = 1` gives `1`).

When `statistics` is `nothing`, the exchange sign is inferred automatically from pure
`Boson` (`+1`) or `Fermion` (`-1`) diagram statistics; `Mixed` statistics require an
explicit `statistics=Boson` or `statistics=Fermion` argument.
"""
struct SUNModel <: InternalSymmetryModel
    dimension_name::Symbol
    dimension_value::Int
    coupling_power::Int
    exchange_sign::Int8

    function SUNModel(
        dimension_name::Symbol,
        dimension_value::Int,
        coupling_power::Int,
        exchange_sign::Int8,
    )
        dimension_value >= 0 ||
            throw(ArgumentError("dimension_value must be non-negative, got $dimension_value"))
        exchange_sign in (Int8(-1), Int8(0), Int8(1)) ||
            throw(ArgumentError("exchange_sign must be -1, 0, or 1"))
        return new(dimension_name, dimension_value, coupling_power, exchange_sign)
    end
end

function SUNModel(; dimension::Symbol=:N, coupling_power::Integer=0, statistics=nothing)
    return SUNModel(dimension, 0, Int(coupling_power), _resolve_exchange_sign(statistics))
end
function SUNModel(N::Integer; coupling_power::Integer=0, statistics=nothing)
    N > 0 || throw(ArgumentError("concrete flavor dimension N must be positive, got $N"))
    return SUNModel(:N, Int(N), Int(coupling_power), _resolve_exchange_sign(statistics))
end
function SUNModel(N::Symbol; coupling_power::Integer=0, statistics=nothing)
    return SUNModel(N, 0, Int(coupling_power), _resolve_exchange_sign(statistics))
end
function SUNModel(N::CSym; coupling_power::Integer=0, statistics=nothing)
    return SUNModel(
        _dimension_symbol(N), 0, Int(coupling_power), _resolve_exchange_sign(statistics)
    )
end

"""
    PauliSpinModel(kind::Symbol=:exchange)

Spin-1/2 Pauli coupling model on `:spin` space (dimension 2).

- `:exchange`: quartic spin-exchange vertex ``\\sum_k (\\psi^\\dagger \\sigma^k \\psi)^2``,
  reduced via the Pauli Fierz identity.
- `:polarization`: bilinear spin-density vertices ``\\sigma^{i_v}_{\\alpha\\beta}`` at bulk
  vertices ``v = 1, 2, \\ldots``, producing traces such as
  ``\\mathrm{Tr}(\\sigma^i \\sigma^j) = 2\\delta^{ij}`` on 1-loop polarization bubbles.
"""
struct PauliSpinModel <: InternalSymmetryModel
    kind::Symbol

    function PauliSpinModel(kind::Symbol=:exchange)
        (kind === :exchange || kind === :polarization) || throw(
            ArgumentError("PauliSpinModel kind must be :exchange or :polarization, got :$kind")
        )
        return new(kind)
    end
end

@inline _model_space(::ONModel) = :flavor
@inline _model_space(::SUNModel) = :flavor
@inline _model_space(::PauliSpinModel) = :spin

@inline _model_dimension_name(m::ONModel) = m.dimension_name
@inline _model_dimension_name(m::SUNModel) = m.dimension_name
@inline _model_dimension_name(::PauliSpinModel) = :N

@inline _model_dimension_value(m::ONModel) = m.dimension_value
@inline _model_dimension_value(m::SUNModel) = m.dimension_value
@inline _model_dimension_value(::PauliSpinModel) = 0

function _external_pauli_axis(vertex::Int)::InternalIndex
    name = if vertex == 1
        :i
    elseif vertex == 2
        :j
    elseif vertex == 3
        :k
    elseif vertex == 4
        :l
    else
        Symbol(:i, vertex)
    end
    return InternalIndex(name, :pauli)
end

function _vertex_tensor(
    model::ONModel,
    ::Type{S},
    out_legs::Vector{InternalIndex},
    in_legs::Vector{InternalIndex},
    ::Int,
)::IndexTensor where {S<:Statistics}
    dim = model.dimension_name
    scale = FlavorPolynomial(dim, model.coupling_power, 1)
    legs = vcat(out_legs, in_legs)
    if length(legs) == 2
        return scale * IndexTensor(KroneckerDelta(legs[1], legs[2]), dim)
    elseif length(legs) == 4
        a, b, c, d = legs[1], legs[2], legs[3], legs[4]
        t1 = IndexTensor(KroneckerDelta(a, b), dim) * IndexTensor(KroneckerDelta(c, d), dim)
        t2 = IndexTensor(KroneckerDelta(a, c), dim) * IndexTensor(KroneckerDelta(b, d), dim)
        t3 = IndexTensor(KroneckerDelta(a, d), dim) * IndexTensor(KroneckerDelta(b, c), dim)
        return (FlavorPolynomial(1 // 3, dim) * scale) * (t1 + t2 + t3)
    else
        throw(
            ArgumentError(
                "ONModel supports 2-leg and 4-leg vertices, got vertex with $(length(legs)) legs"
            ),
        )
    end
end

function _vertex_tensor(
    model::SUNModel,
    ::Type{S},
    out_legs::Vector{InternalIndex},
    in_legs::Vector{InternalIndex},
    ::Int,
)::IndexTensor where {S<:Statistics}
    dim = model.dimension_name
    scale = FlavorPolynomial(dim, model.coupling_power, 1)
    sgn = if model.exchange_sign != 0
        Int(model.exchange_sign)
    elseif S === Fermion
        -1
    elseif S === Boson
        1
    else
        throw(
            ArgumentError(
                "SUNModel cannot infer exchange sign for Mixed statistics; specify statistics=Boson or statistics=Fermion"
            ),
        )
    end
    if length(out_legs) == 1 && length(in_legs) == 1
        return scale * IndexTensor(KroneckerDelta(out_legs[1], in_legs[1]), dim)
    elseif length(out_legs) == 2 && length(in_legs) == 2
        u1, u2 = out_legs[1], out_legs[2]
        b1, b2 = in_legs[1], in_legs[2]
        direct =
            IndexTensor(KroneckerDelta(u1, b1), dim) *
            IndexTensor(KroneckerDelta(u2, b2), dim)
        exchange =
            IndexTensor(KroneckerDelta(u1, b2), dim) *
            IndexTensor(KroneckerDelta(u2, b1), dim)
        return scale * (direct + sgn * exchange)
    else
        throw(
            ArgumentError(
                "SUNModel expects balanced (1,1) or (2,2) legs per vertex, got ($(length(out_legs)), $(length(in_legs)))"
            ),
        )
    end
end

function _vertex_tensor(
    model::PauliSpinModel,
    ::Type{S},
    out_legs::Vector{InternalIndex},
    in_legs::Vector{InternalIndex},
    vertex_rank::Int,
)::IndexTensor where {S<:Statistics}
    if model.kind === :polarization
        (length(out_legs) == 1 && length(in_legs) == 1) || throw(
            ArgumentError(
                "PauliSpinModel(:polarization) requires bilinear (1,1) vertices, got ($(length(out_legs)), $(length(in_legs)))"
            ),
        )
        axis = _external_pauli_axis(vertex_rank)
        return IndexTensor(PauliMatrix(axis, in_legs[1], out_legs[1]))
    else
        (length(out_legs) == 2 && length(in_legs) == 2) || throw(
            ArgumentError(
                "PauliSpinModel(:exchange) requires quartic (2,2) vertices, got ($(length(out_legs)), $(length(in_legs)))"
            ),
        )
        u1, u2 = out_legs[1], out_legs[2]
        b1, b2 = in_legs[1], in_legs[2]
        sgn = if S === Fermion
            -1
        elseif S === Boson
            1
        else
            throw(
                ArgumentError(
                    "PauliSpinModel(:exchange) requires pure Boson or Fermion statistics"
                ),
            )
        end
        direct = fierz_pauli(b1, u1, b2, u2)
        exchange = fierz_pauli(b2, u1, b1, u2)
        return direct + sgn * exchange
    end
end

#########################
#  Diagram Contraction
#########################

function _contract_diagram_edges(
    edges,
    ::Type{S},
    model::InternalSymmetryModel,
    is_amputated::Bool,
    amputated_legs::Tuple{Int,Int},
)::IndexTensor where {S<:Statistics}
    space = _model_space(model)
    dim = _model_dimension_name(model)
    dim_val = _model_dimension_value(model)

    verts = Int[]
    for e in edges
        for p in positions(e)
            if is_bulk(p)
                v = Int(index(p))
                v in verts || push!(verts, v)
            end
        end
    end
    sort!(verts)

    if isempty(verts)
        ext_out = InternalIndex(:a, space)
        ext_in = InternalIndex(:b, space)
        return IndexTensor(KroneckerDelta(ext_out, ext_in), dim)
    end

    # Tag every half-edge by (is_external, other_vertex_id, edge_ordinal, index) so vertex
    # leg ordering depends purely on topology, never on Keldysh propagator type or
    # DressedPropagator vs amputated SelfEnergy edge ordering.
    LegTag = Tuple{Bool,Int,Int,InternalIndex}
    out_tagged = Dict{Int,Vector{LegTag}}(v => LegTag[] for v in verts)
    in_tagged = Dict{Int,Vector{LegTag}}(v => LegTag[] for v in verts)
    prop_deltas = KroneckerDelta[]
    contracted = InternalIndex[]
    ext_out = InternalIndex(:a, space)
    ext_in = InternalIndex(:b, space)

    half_id = 0
    for e in edges
        p_out, p_in = positions(e)
        if is_bulk(p_out) && is_bulk(p_in)
            v_out = Int(index(p_out))
            v_in = Int(index(p_in))
            half_id += 1
            h_out = InternalIndex(Symbol(:_ho, half_id), space)
            h_in = InternalIndex(Symbol(:_hi, half_id), space)
            push!(out_tagged[v_out], (false, v_in, half_id, h_out))
            push!(in_tagged[v_in], (false, v_out, half_id, h_in))
            push!(prop_deltas, KroneckerDelta(h_out, h_in))
            push!(contracted, h_out)
            push!(contracted, h_in)
        elseif is_out(p_out) && is_bulk(p_in)
            push!(in_tagged[Int(index(p_in))], (true, 0, 0, ext_out))
        elseif is_bulk(p_out) && is_in(p_in)
            push!(out_tagged[Int(index(p_out))], (true, 0, 0, ext_in))
        end
    end

    if is_amputated
        out_v, in_v = amputated_legs
        (iszero(out_v) || iszero(in_v)) && throw(
            ArgumentError("could not infer amputated external leg vertices for diagram")
        )
        push!(in_tagged[out_v], (true, 0, 0, ext_out))
        push!(out_tagged[in_v], (true, 0, 0, ext_in))
    end

    tensor = IndexTensor(FlavorPolynomial(1, dim))
    for (rank, v) in enumerate(verts)
        sort!(out_tagged[v]; by=t -> (t[1], t[2], t[3]))
        sort!(in_tagged[v]; by=t -> (t[1], t[2], t[3]))
        v_out_legs = InternalIndex[t[4] for t in out_tagged[v]]
        v_in_legs = InternalIndex[t[4] for t in in_tagged[v]]
        tensor = tensor * _vertex_tensor(model, S, v_out_legs, v_in_legs, rank)
    end
    for d in prop_deltas
        tensor = tensor * IndexTensor(d, dim)
    end

    return contract_indices(tensor, contracted; dimension=dim, dimension_value=dim_val)
end

"""
    contract_internal_indices(diagram, model)
    contract_internal_indices(collection, model)

Contract symbolic internal indices along every propagator line of a `Diagram`,
`TwoPIDiagram`, `Diagrams`, `DressedPropagator`, `SelfEnergy`, or `TwoPIEffectiveAction`
under `model` (`ONModel`, `SUNModel`, or `PauliSpinModel`).
"""
function contract_internal_indices(
    d::Diagram{S,E1,E2}, model::InternalSymmetryModel
)::IndexTensor where {S<:Statistics,E1,E2}
    edges = contractions(d)
    if isempty(edges)
        space = _model_space(model)
        dim = _model_dimension_name(model)
        return IndexTensor(
            KroneckerDelta(InternalIndex(:a, space), InternalIndex(:b, space)), dim
        )
    end
    if model isa PauliSpinModel && model.kind === :polarization
        return _contract_diagram_edges(edges, S, model, false, (0, 0))
    end
    has_ext = has_external_legs(d)
    amp = has_ext ? (0, 0) : amputated_leg_indices(d)
    return _contract_diagram_edges(edges, S, model, !has_ext, amp)
end

function contract_internal_indices(
    d::TwoPIDiagram{S,E,E2}, model::InternalSymmetryModel
)::IndexTensor where {S<:Statistics,E,E2}
    return _contract_diagram_edges(twopi_contractions(d), S, model, false, (0, 0))
end

#########################
#  Indexed Result Types
#########################

"""
    IndexedDiagramTerm{D,C}

A single diagram paired with its diagrammatic coefficient and contracted [`IndexTensor`](@ref).
"""
struct IndexedDiagramTerm{D,C<:Number}
    diagram::D
    coefficient::C
    index_tensor::IndexTensor
end

function Base.isequal(a::IndexedDiagramTerm{D,C}, b::IndexedDiagramTerm{D,C}) where {D,C}
    return isequal(a.diagram, b.diagram) &&
           isequal(a.coefficient, b.coefficient) &&
           isequal(a.index_tensor, b.index_tensor)
end
Base.:(==)(a::IndexedDiagramTerm, b::IndexedDiagramTerm) = isequal(a, b)

"""
    IndexedDiagrams{D,C}

Collection of [`IndexedDiagramTerm`](@ref) entries produced by
[`contract_internal_indices`](@ref).
"""
struct IndexedDiagrams{D,C<:Number}
    terms::Vector{IndexedDiagramTerm{D,C}}
end

"""Return the vector of [`IndexedDiagramTerm`](@ref) entries."""
indexed_terms(ds::IndexedDiagrams) = copy(ds.terms)

Base.length(ds::IndexedDiagrams) = length(ds.terms)
Base.isempty(ds::IndexedDiagrams) = isempty(ds.terms)
Base.iszero(ds::IndexedDiagrams) = isempty(ds.terms)
Base.iterate(ds::IndexedDiagrams) = iterate(ds.terms)
Base.iterate(ds::IndexedDiagrams, state) = iterate(ds.terms, state)

"""
    IndexedSelfEnergy

Self-energy in the Retarded-Advanced-Keldysh basis with symbolic internal index tensors
attached to every diagram.
"""
struct IndexedSelfEnergy{D,C<:Number,S<:Statistics,O}
    keldysh::IndexedDiagrams{D,C}
    retarded::IndexedDiagrams{D,C}
    advanced::IndexedDiagrams{D,C}
    parameter::ParameterMonomial
    target::FieldFamily{S}
end

order(::IndexedSelfEnergy{D,C,S,O}) where {D,C,S,O} = O
statistics(::IndexedSelfEnergy{D,C,S}) where {D,C,S} = S
parameters(Σ::IndexedSelfEnergy) = Σ.parameter
target_family(Σ::IndexedSelfEnergy) = Σ.target
keldysh_component(Σ::IndexedSelfEnergy) = Σ.keldysh
retarded_component(Σ::IndexedSelfEnergy) = Σ.retarded
advanced_component(Σ::IndexedSelfEnergy) = Σ.advanced

"""
    IndexedDressedPropagator

Dressed propagator in the Retarded-Advanced-Keldysh basis with symbolic internal index
tensors attached to every diagram.
"""
struct IndexedDressedPropagator{D,C<:Number,S<:Statistics,O}
    keldysh::IndexedDiagrams{D,C}
    retarded::IndexedDiagrams{D,C}
    advanced::IndexedDiagrams{D,C}
    parameter::ParameterMonomial
    target::FieldFamily{S}
end

order(::IndexedDressedPropagator{D,C,S,O}) where {D,C,S,O} = O
statistics(::IndexedDressedPropagator{D,C,S}) where {D,C,S} = S
parameters(G::IndexedDressedPropagator) = G.parameter
target_family(G::IndexedDressedPropagator) = G.target
keldysh_component(G::IndexedDressedPropagator) = G.keldysh
retarded_component(G::IndexedDressedPropagator) = G.retarded
advanced_component(G::IndexedDressedPropagator) = G.advanced

"""
    IndexedTwoPIEffectiveAction

2PI effective action with symbolic internal index tensors attached to every vacuum diagram.
"""
struct IndexedTwoPIEffectiveAction{D,C<:Number,S<:Statistics,O}
    terms::IndexedDiagrams{D,C}
    parameter::ParameterMonomial
    families::Vector{FieldFamily{S}}
end

order(::IndexedTwoPIEffectiveAction{D,C,S,O}) where {D,C,S,O} = O
statistics(::IndexedTwoPIEffectiveAction{D,C,S}) where {D,C,S} = S
parameters(Γ::IndexedTwoPIEffectiveAction) = Γ.parameter
field_families(Γ::IndexedTwoPIEffectiveAction) = copy(Γ.families)
indexed_terms(Γ::IndexedTwoPIEffectiveAction) = indexed_terms(Γ.terms)
Base.length(Γ::IndexedTwoPIEffectiveAction) = length(Γ.terms)
Base.isempty(Γ::IndexedTwoPIEffectiveAction) = isempty(Γ.terms)
Base.iszero(Γ::IndexedTwoPIEffectiveAction) = iszero(Γ.terms)
Base.iterate(Γ::IndexedTwoPIEffectiveAction) = iterate(Γ.terms)
Base.iterate(Γ::IndexedTwoPIEffectiveAction, state) = iterate(Γ.terms, state)

function contract_internal_indices(
    ds::Diagrams{C,S,E1,E2}, model::InternalSymmetryModel
)::IndexedDiagrams{Diagram{S,E1,E2},C} where {C<:Number,S<:Statistics,E1,E2}
    D = Diagram{S,E1,E2}
    out = IndexedDiagramTerm{D,C}[]
    sizehint!(out, length(ds))
    for (diagram, coeff) in ds
        tensor = contract_internal_indices(diagram, model)
        iszero(tensor) && continue
        push!(out, IndexedDiagramTerm{D,C}(diagram, coeff, tensor))
    end
    return IndexedDiagrams{D,C}(out)
end

function contract_internal_indices(
    Σ::SelfEnergy{C,S,O,E1,E2}, model::InternalSymmetryModel
)::IndexedSelfEnergy{Diagram{S,E1,E2},C,S,O} where {C<:Number,S<:Statistics,O,E1,E2}
    D = Diagram{S,E1,E2}
    return IndexedSelfEnergy{D,C,S,O}(
        contract_internal_indices(Σ.keldysh, model),
        contract_internal_indices(Σ.retarded, model),
        contract_internal_indices(Σ.advanced, model),
        Σ.parameter,
        Σ.target,
    )
end

function contract_internal_indices(
    G::DressedPropagator{C,S,O,E1,E2}, model::InternalSymmetryModel
)::IndexedDressedPropagator{Diagram{S,E1,E2},C,S,O} where {C<:Number,S<:Statistics,O,E1,E2}
    D = Diagram{S,E1,E2}
    return IndexedDressedPropagator{D,C,S,O}(
        contract_internal_indices(G.keldysh, model),
        contract_internal_indices(G.retarded, model),
        contract_internal_indices(G.advanced, model),
        G.parameter,
        G.target,
    )
end

function contract_internal_indices(
    Γ::TwoPIEffectiveAction{C,S,O,E,E2}, model::InternalSymmetryModel
)::IndexedTwoPIEffectiveAction{TwoPIDiagram{S,E,E2},C,S,O} where {C<:Number,S<:Statistics,O,E,E2}
    D = TwoPIDiagram{S,E,E2}
    out = IndexedDiagramTerm{D,C}[]
    sizehint!(out, length(Γ))
    for (diagram, coeff) in Γ
        tensor = contract_internal_indices(diagram, model)
        iszero(tensor) && continue
        push!(out, IndexedDiagramTerm{D,C}(diagram, coeff, tensor))
    end
    return IndexedTwoPIEffectiveAction{D,C,S,O}(
        IndexedDiagrams{D,C}(out), Γ.parameter, copy(Γ.families)
    )
end

#########################
#  Large-N Extraction
#########################

"""
    large_n_factor(tensor::IndexTensor)
    large_n_factor(diagram, model)

Extract the scalar [`FlavorPolynomial`](@ref) factor from a contracted index tensor (either a
pure scalar vacuum factor or a flavor-diagonal two-point factor proportional to
``\\delta_{ab}``).
"""
function large_n_factor(t::IndexTensor)::FlavorPolynomial
    iszero(t) && return zero(FlavorPolynomial)
    length(t.terms) == 1 || throw(
        ArgumentError("large_n_factor requires a single-structure scalar or diagonal tensor")
    )
    m, poly = first(t.terms)
    if _is_scalar_monomial(m)
        return poly
    elseif length(m.deltas) == 1 && isempty(m.epsilons) && isempty(m.paulis)
        return poly
    else
        throw(
            ArgumentError("large_n_factor requires a scalar or single-delta tensor structure")
        )
    end
end

function large_n_factor(
    d::Union{Diagram,TwoPIDiagram}, model::InternalSymmetryModel
)::FlavorPolynomial
    return large_n_factor(contract_internal_indices(d, model))
end

function evaluate_flavor(t::IndexTensor, sym::CSym)::CSym
    return evaluate_flavor(large_n_factor(t), sym)
end

large_n_order(term::IndexedDiagramTerm)::Int = large_n_order(term.index_tensor)

function large_n_order(ds::IndexedDiagrams)::Int
    isempty(ds.terms) && return typemin(Int)
    best = typemin(Int)
    for term in ds.terms
        o = large_n_order(term)
        o > best && (best = o)
    end
    return best
end

function large_n_order(Σ::IndexedSelfEnergy)::Int
    return max(
        large_n_order(Σ.keldysh), large_n_order(Σ.retarded), large_n_order(Σ.advanced)
    )
end

function large_n_order(G::IndexedDressedPropagator)::Int
    return max(large_n_order(G.keldysh), large_n_order(G.retarded), large_n_order(G.advanced))
end

large_n_order(Γ::IndexedTwoPIEffectiveAction)::Int = large_n_order(Γ.terms)

function large_n_order(
    d::Union{Diagram,TwoPIDiagram}, model::InternalSymmetryModel
)::Int
    return large_n_order(contract_internal_indices(d, model))
end

function _filter_indexed_diagrams(
    ds::IndexedDiagrams{D,C}, min_power::Int
)::IndexedDiagrams{D,C} where {D,C<:Number}
    kept = IndexedDiagramTerm{D,C}[]
    for term in ds.terms
        truncated = _truncate_large_n(term.index_tensor, min_power)
        iszero(truncated) && continue
        push!(kept, IndexedDiagramTerm{D,C}(term.diagram, term.coefficient, truncated))
    end
    return IndexedDiagrams{D,C}(kept)
end

"""
    filter_large_n(indexed; max_subleading=0)
    filter_large_n(collection, model; max_subleading=0)

Retain only contributions within `max_subleading` powers of `1/N` of the leading large-`N`
order (`max_subleading = 0` keeps leading order only; `max_subleading = 1` keeps LO + NLO).
"""
function filter_large_n(
    ds::IndexedDiagrams{D,C}; max_subleading::Integer=0
)::IndexedDiagrams{D,C} where {D,C<:Number}
    max_subleading >= 0 || throw(ArgumentError("max_subleading must be non-negative"))
    lead = large_n_order(ds)
    lead == typemin(Int) && return ds
    return _filter_indexed_diagrams(ds, lead - Int(max_subleading))
end

function filter_large_n(
    Σ::IndexedSelfEnergy{D,C,S,O}; max_subleading::Integer=0
)::IndexedSelfEnergy{D,C,S,O} where {D,C<:Number,S<:Statistics,O}
    max_subleading >= 0 || throw(ArgumentError("max_subleading must be non-negative"))
    lead = large_n_order(Σ)
    lead == typemin(Int) && return Σ
    min_power = lead - Int(max_subleading)
    return IndexedSelfEnergy{D,C,S,O}(
        _filter_indexed_diagrams(Σ.keldysh, min_power),
        _filter_indexed_diagrams(Σ.retarded, min_power),
        _filter_indexed_diagrams(Σ.advanced, min_power),
        Σ.parameter,
        Σ.target,
    )
end

function filter_large_n(
    G::IndexedDressedPropagator{D,C,S,O}; max_subleading::Integer=0
)::IndexedDressedPropagator{D,C,S,O} where {D,C<:Number,S<:Statistics,O}
    max_subleading >= 0 || throw(ArgumentError("max_subleading must be non-negative"))
    lead = large_n_order(G)
    lead == typemin(Int) && return G
    min_power = lead - Int(max_subleading)
    return IndexedDressedPropagator{D,C,S,O}(
        _filter_indexed_diagrams(G.keldysh, min_power),
        _filter_indexed_diagrams(G.retarded, min_power),
        _filter_indexed_diagrams(G.advanced, min_power),
        G.parameter,
        G.target,
    )
end

function filter_large_n(
    Γ::IndexedTwoPIEffectiveAction{D,C,S,O}; max_subleading::Integer=0
)::IndexedTwoPIEffectiveAction{D,C,S,O} where {D,C<:Number,S<:Statistics,O}
    max_subleading >= 0 || throw(ArgumentError("max_subleading must be non-negative"))
    lead = large_n_order(Γ)
    lead == typemin(Int) && return Γ
    min_power = lead - Int(max_subleading)
    return IndexedTwoPIEffectiveAction{D,C,S,O}(
        _filter_indexed_diagrams(Γ.terms, min_power), Γ.parameter, copy(Γ.families)
    )
end

function filter_large_n(
    x::Union{Diagrams,SelfEnergy,DressedPropagator,TwoPIEffectiveAction},
    model::InternalSymmetryModel;
    max_subleading::Integer=0,
)
    return filter_large_n(contract_internal_indices(x, model); max_subleading)
end
