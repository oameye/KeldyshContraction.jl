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

function _normalize_coupling_power(p::Integer)::Rational{Int}
    return Rational{Int}(Int(p))
end
function _normalize_coupling_power(p::Rational)::Rational{Int}
    return Rational{Int}(p)
end

function _normalize_flavored_families(flavored)::Vector{FieldFamily{Mixed}}
    flavored === nothing && return FieldFamily{Mixed}[]
    if flavored isa FieldFamily
        return FieldFamily{Mixed}[promote_family(Mixed, flavored)]
    end
    out = FieldFamily{Mixed}[]
    for fam in flavored
        fam isa FieldFamily || throw(
            ArgumentError(
                "flavored entries must be FieldFamily values, got $(typeof(fam))"
            ),
        )
        pf = promote_family(Mixed, fam)
        pf in out || push!(out, pf)
    end
    isempty(out) && throw(
        ArgumentError(
            "flavored must be nothing or a non-empty collection of FieldFamily values"
        ),
    )
    sort!(out)
    return out
end

"""
    ONModel(; dimension=:N, coupling_power=0, flavored=nothing)
    ONModel(N; coupling_power=0, flavored=nothing)

`O(N)` scalar symmetry model with totally symmetric quartic vertex tensor
``T_{abcd} = \\frac{1}{3}(\\delta_{ab}\\delta_{cd} + \\delta_{ac}\\delta_{bd} + \\delta_{ad}\\delta_{bc})``.

Pass an integer `N` to evaluate at a fixed flavor count, or a `Symbol` / `SymbolicUtils`
symbol to retain exact symbolic `N` dependence. Set `coupling_power = -1` for the standard
large-`N` quartic normalization ``\\lambda / (4! N)``, or `coupling_power = -1//2` for
cubic Yukawa normalization ``g / \\sqrt{N}``. Pass `flavored=[ψ]` to restrict internal
flavor indices to specific `FieldFamily` values while leaving all other families flavorless.

On bosonic bilocal transfer-kernel vertices `V(x - y) (ϕ†_a(x) ϕ_a(x)) (ϕ†_b(y) ϕ_b(y))`,
each balanced half-vertex bilinear carries `δ_{ab}`, so `contract_internal_indices`
contracts the half-vertex tensors via `contract_indices` at arbitrary perturbation order
`O`. At 1-loop this assigns `N δ_{ab}` to Hartree (`V(0)`) and `δ_{ab}` to Fock
(`V(k - q)`), yielding `(N V(0) + V(k - q)) / 2` relative to the unindexed local weight
(which reduces to `1` at `N = 1`, matching the unindexed non-local result). Because
`NonLocalVertex` enforces charge-conserving (`balanced_orientation`) complex fields with
no anomalous `V(k + q)` pairing channel, this conserved bilocal contact limit is
`(N + 1) / 2` rather than the real-scalar local `O(N)` factor `(N + 2) / 3` (which sums
1 Hartree plus 2 Fock channels). Fermionic bilocal vertices require [`SUNModel`](@ref).
"""
struct ONModel <: InternalSymmetryModel
    dimension_name::Symbol
    dimension_value::Int
    coupling_power::Rational{Int}
    flavored_families::Vector{FieldFamily{Mixed}}

    function ONModel(
        dimension_name::Symbol,
        dimension_value::Int,
        coupling_power::Rational{Int},
        flavored_families::Vector{FieldFamily{Mixed}},
    )
        dimension_value >= 0 || throw(
            ArgumentError("dimension_value must be non-negative, got $dimension_value")
        )
        return new(dimension_name, dimension_value, coupling_power, flavored_families)
    end
end

function ONModel(;
    dimension::Symbol=:N, coupling_power::Union{Integer,Rational}=0, flavored=nothing
)
    return ONModel(
        dimension,
        0,
        _normalize_coupling_power(coupling_power),
        _normalize_flavored_families(flavored),
    )
end
function ONModel(N::Integer; coupling_power::Union{Integer,Rational}=0, flavored=nothing)
    N > 0 || throw(ArgumentError("concrete flavor dimension N must be positive, got $N"))
    return ONModel(
        :N,
        Int(N),
        _normalize_coupling_power(coupling_power),
        _normalize_flavored_families(flavored),
    )
end
function ONModel(N::Symbol; coupling_power::Union{Integer,Rational}=0, flavored=nothing)
    return ONModel(
        N,
        0,
        _normalize_coupling_power(coupling_power),
        _normalize_flavored_families(flavored),
    )
end
function ONModel(N::CSym; coupling_power::Union{Integer,Rational}=0, flavored=nothing)
    return ONModel(
        _dimension_symbol(N),
        0,
        _normalize_coupling_power(coupling_power),
        _normalize_flavored_families(flavored),
    )
end

"""
    SUNModel(; dimension=:N, coupling_power=0, statistics=nothing, flavored=nothing)
    SUNModel(N; coupling_power=0, statistics=nothing, flavored=nothing)

`U(N)` / `SU(N)` fundamental vector symmetry model for ``(\\psi^\\dagger_a \\psi_a)^2``
quartic interactions with unnormalized direct (Hartree) and exchange (Fock) contractions
``\\delta_{u_1 b_1}\\delta_{u_2 b_2} \\pm \\delta_{u_1 b_2}\\delta_{u_2 b_1}``, as well as
bilinear ``\\chi \\bar{\\psi}_a \\psi_a`` couplings.

This convention yields `N + 1` for bosons and `N - 1` for fermions on the 1-loop tadpole
self-energy (unlike [`ONModel`](@ref), which divides by `3` so `N = 1` gives `1`).

When `statistics` is `nothing`, the exchange sign is inferred automatically from pure
`Boson` (`+1`) or `Fermion` (`-1`) diagram statistics; `Mixed` statistics require an
explicit `statistics=Boson` or `statistics=Fermion` argument for quartic vertices unless
all `flavored` families share a single statistics. Set `coupling_power = -1//2` for cubic
Yukawa couplings ``g / \\sqrt{N}`` and `flavored=[ψ]` to leave mediator bosons flavorless.
On bilocal transfer-kernel `NonLocalFourierDressedPropagator` and
`NonLocalFourierSelfEnergy` results at arbitrary perturbation order `O`, each balanced
half-vertex carries `δ_{ab}` and internal indices are contracted directly via
`contract_indices`.
"""
struct SUNModel <: InternalSymmetryModel
    dimension_name::Symbol
    dimension_value::Int
    coupling_power::Rational{Int}
    exchange_sign::Int8
    flavored_families::Vector{FieldFamily{Mixed}}

    function SUNModel(
        dimension_name::Symbol,
        dimension_value::Int,
        coupling_power::Rational{Int},
        exchange_sign::Int8,
        flavored_families::Vector{FieldFamily{Mixed}},
    )
        dimension_value >= 0 || throw(
            ArgumentError("dimension_value must be non-negative, got $dimension_value")
        )
        exchange_sign in (Int8(-1), Int8(0), Int8(1)) ||
            throw(ArgumentError("exchange_sign must be -1, 0, or 1"))
        return new(
            dimension_name,
            dimension_value,
            coupling_power,
            exchange_sign,
            flavored_families,
        )
    end
end

function SUNModel(;
    dimension::Symbol=:N,
    coupling_power::Union{Integer,Rational}=0,
    statistics=nothing,
    flavored=nothing,
)
    return SUNModel(
        dimension,
        0,
        _normalize_coupling_power(coupling_power),
        _resolve_exchange_sign(statistics),
        _normalize_flavored_families(flavored),
    )
end
function SUNModel(
    N::Integer;
    coupling_power::Union{Integer,Rational}=0,
    statistics=nothing,
    flavored=nothing,
)
    N > 0 || throw(ArgumentError("concrete flavor dimension N must be positive, got $N"))
    return SUNModel(
        :N,
        Int(N),
        _normalize_coupling_power(coupling_power),
        _resolve_exchange_sign(statistics),
        _normalize_flavored_families(flavored),
    )
end
function SUNModel(
    N::Symbol;
    coupling_power::Union{Integer,Rational}=0,
    statistics=nothing,
    flavored=nothing,
)
    return SUNModel(
        N,
        0,
        _normalize_coupling_power(coupling_power),
        _resolve_exchange_sign(statistics),
        _normalize_flavored_families(flavored),
    )
end
function SUNModel(
    N::CSym; coupling_power::Union{Integer,Rational}=0, statistics=nothing, flavored=nothing
)
    return SUNModel(
        _dimension_symbol(N),
        0,
        _normalize_coupling_power(coupling_power),
        _resolve_exchange_sign(statistics),
        _normalize_flavored_families(flavored),
    )
end

"""
    PauliSpinModel(kind::Symbol=:exchange; flavored=nothing)

Spin-1/2 Pauli coupling model on `:spin` space (dimension 2).

- `:exchange`: quartic spin-exchange vertex ``\\sum_k (\\psi^\\dagger \\sigma^k \\psi)^2``,
  reduced via the Pauli Fierz identity.
- `:polarization`: bilinear spin-density vertices ``\\sigma^{i_v}_{\\alpha\\beta}`` at bulk
  vertices ``v = 1, 2, \\ldots``, producing traces such as
  ``\\mathrm{Tr}(\\sigma^i \\sigma^j) = 2\\delta^{ij}`` on 1-loop polarization bubbles.

Pass `flavored=[ψ]` to restrict spin indices to specific `FieldFamily` values while leaving
other families (such as flavorless bosonic mediators) unindexed.
"""
struct PauliSpinModel <: InternalSymmetryModel
    kind::Symbol
    flavored_families::Vector{FieldFamily{Mixed}}

    function PauliSpinModel(kind::Symbol, flavored_families::Vector{FieldFamily{Mixed}})
        (kind === :exchange || kind === :polarization) || throw(
            ArgumentError(
                "PauliSpinModel kind must be :exchange or :polarization, got :$kind"
            ),
        )
        return new(kind, flavored_families)
    end
end

function PauliSpinModel(kind::Symbol=:exchange; flavored=nothing)
    return PauliSpinModel(kind, _normalize_flavored_families(flavored))
end

function Base.isequal(a::ONModel, b::ONModel)
    return a.dimension_name === b.dimension_name &&
           a.dimension_value == b.dimension_value &&
           a.coupling_power == b.coupling_power &&
           isequal(a.flavored_families, b.flavored_families)
end
Base.:(==)(a::ONModel, b::ONModel) = isequal(a, b)
function Base.hash(m::ONModel, h::UInt)
    return hash(
        ONModel,
        hash(
            (m.dimension_name, m.dimension_value, m.coupling_power, m.flavored_families), h
        ),
    )
end

function Base.isequal(a::SUNModel, b::SUNModel)
    return a.dimension_name === b.dimension_name &&
           a.dimension_value == b.dimension_value &&
           a.coupling_power == b.coupling_power &&
           a.exchange_sign == b.exchange_sign &&
           isequal(a.flavored_families, b.flavored_families)
end
Base.:(==)(a::SUNModel, b::SUNModel) = isequal(a, b)
function Base.hash(m::SUNModel, h::UInt)
    return hash(
        SUNModel,
        hash(
            (
                m.dimension_name,
                m.dimension_value,
                m.coupling_power,
                m.exchange_sign,
                m.flavored_families,
            ),
            h,
        ),
    )
end

function Base.isequal(a::PauliSpinModel, b::PauliSpinModel)
    return a.kind === b.kind && isequal(a.flavored_families, b.flavored_families)
end
Base.:(==)(a::PauliSpinModel, b::PauliSpinModel) = isequal(a, b)
function Base.hash(m::PauliSpinModel, h::UInt)
    return hash(PauliSpinModel, hash((m.kind, m.flavored_families), h))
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

@inline _model_coupling_power(m::ONModel)::Rational{Int} = m.coupling_power
@inline _model_coupling_power(m::SUNModel)::Rational{Int} = m.coupling_power
@inline _model_coupling_power(::PauliSpinModel)::Rational{Int} = Rational{Int}(0)

@inline _model_flavored_families(m::ONModel) = m.flavored_families
@inline _model_flavored_families(m::SUNModel) = m.flavored_families
@inline _model_flavored_families(m::PauliSpinModel) = m.flavored_families

@inline function _is_family_flavored(model::InternalSymmetryModel, fam::FieldFamily)::Bool
    fams = _model_flavored_families(model)
    isempty(fams) && return true
    return promote_family(Mixed, fam) in fams
end

function _coupling_scale_polynomial(
    model::InternalSymmetryModel, n_verts::Int
)::FlavorPolynomial
    dim = _model_dimension_name(model)
    total_power = n_verts * _model_coupling_power(model)
    isinteger(total_power) || throw(
        ArgumentError(
            "total coupling power $(total_power) across $(n_verts) vertices must be an integer power of $(dim)",
        ),
    )
    return FlavorPolynomial(dim, Int(total_power), 1)
end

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
    legs = vcat(out_legs, in_legs)
    if isempty(legs)
        return IndexTensor(FlavorPolynomial(1, dim))
    elseif length(legs) == 2
        return IndexTensor(KroneckerDelta(legs[1], legs[2]), dim)
    elseif length(legs) == 4
        a, b, c, d = legs[1], legs[2], legs[3], legs[4]
        t1 = IndexTensor(KroneckerDelta(a, b), dim) * IndexTensor(KroneckerDelta(c, d), dim)
        t2 = IndexTensor(KroneckerDelta(a, c), dim) * IndexTensor(KroneckerDelta(b, d), dim)
        t3 = IndexTensor(KroneckerDelta(a, d), dim) * IndexTensor(KroneckerDelta(b, c), dim)
        return FlavorPolynomial(1 // 3, dim) * (t1 + t2 + t3)
    else
        throw(
            ArgumentError(
                "ONModel supports 0-leg, 2-leg, and 4-leg flavored vertices, got vertex with $(length(legs)) legs",
            ),
        )
    end
end

function _infer_sun_exchange_sign(model::SUNModel, ::Type{S})::Int where {S<:Statistics}
    if model.exchange_sign != 0
        return Int(model.exchange_sign)
    elseif S === Fermion
        return -1
    elseif S === Boson
        return 1
    elseif !isempty(model.flavored_families)
        if all(is_fermionic, model.flavored_families)
            return -1
        elseif all(is_bosonic, model.flavored_families)
            return 1
        end
    end
    return throw(
        ArgumentError(
            "SUNModel cannot infer exchange sign for Mixed statistics; specify statistics=Boson or statistics=Fermion",
        ),
    )
end

function _vertex_tensor(
    model::SUNModel,
    ::Type{S},
    out_legs::Vector{InternalIndex},
    in_legs::Vector{InternalIndex},
    ::Int,
)::IndexTensor where {S<:Statistics}
    dim = model.dimension_name
    if isempty(out_legs) && isempty(in_legs)
        return IndexTensor(FlavorPolynomial(1, dim))
    elseif length(out_legs) == 1 && length(in_legs) == 1
        return IndexTensor(KroneckerDelta(out_legs[1], in_legs[1]), dim)
    elseif length(out_legs) == 2 && length(in_legs) == 2
        sgn = _infer_sun_exchange_sign(model, S)
        u1, u2 = out_legs[1], out_legs[2]
        b1, b2 = in_legs[1], in_legs[2]
        direct =
            IndexTensor(KroneckerDelta(u1, b1), dim) *
            IndexTensor(KroneckerDelta(u2, b2), dim)
        exchange =
            IndexTensor(KroneckerDelta(u1, b2), dim) *
            IndexTensor(KroneckerDelta(u2, b1), dim)
        return direct + sgn * exchange
    else
        throw(
            ArgumentError(
                "SUNModel expects balanced (0,0), (1,1), or (2,2) flavored legs per vertex, got ($(length(out_legs)), $(length(in_legs)))",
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
    if isempty(out_legs) && isempty(in_legs)
        return IndexTensor(FlavorPolynomial(1, :N))
    end
    if model.kind === :polarization
        (length(out_legs) == 1 && length(in_legs) == 1) || throw(
            ArgumentError(
                "PauliSpinModel(:polarization) requires bilinear (1,1) vertices, got ($(length(out_legs)), $(length(in_legs)))",
            ),
        )
        axis = _external_pauli_axis(vertex_rank)
        return IndexTensor(PauliMatrix(axis, in_legs[1], out_legs[1]))
    else
        (length(out_legs) == 2 && length(in_legs) == 2) || throw(
            ArgumentError(
                "PauliSpinModel(:exchange) requires quartic (2,2) vertices, got ($(length(out_legs)), $(length(in_legs)))",
            ),
        )
        u1, u2 = out_legs[1], out_legs[2]
        b1, b2 = in_legs[1], in_legs[2]
        sgn = if S === Fermion
            -1
        elseif S === Boson
            1
        elseif !isempty(model.flavored_families) &&
            all(is_fermionic, model.flavored_families)
            -1
        elseif !isempty(model.flavored_families) && all(is_bosonic, model.flavored_families)
            1
        else
            throw(
                ArgumentError(
                    "PauliSpinModel(:exchange) requires pure Boson or Fermion statistics",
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

function _infer_amputated_flavored_legs(
    edges,
    verts::Vector{Int},
    model::InternalSymmetryModel,
    target::Union{Nothing,FieldFamily},
)::Tuple{Bool,Tuple{Int,Int}}
    if target !== nothing && !_is_family_flavored(model, target)
        return (false, (0, 0))
    end
    target_mixed = target === nothing ? nothing : promote_family(Mixed, target)
    outgoing = zeros(Int, length(verts))
    incoming = zeros(Int, length(verts))
    n_matching = 0
    for e in edges
        p_out, p_in = positions(e)
        (is_bulk(p_out) && is_bulk(p_in)) || continue
        fam = field_family(e.out)
        _is_family_flavored(model, fam) || continue
        if target_mixed !== nothing && !isequal(promote_family(Mixed, fam), target_mixed)
            continue
        end
        n_matching += 1
        outgoing[searchsortedfirst(verts, Int(index(p_out)))] += 1
        incoming[searchsortedfirst(verts, Int(index(p_in)))] += 1
    end

    if n_matching == 0
        if target_mixed !== nothing
            length(verts) == 1 && return (true, (verts[1], verts[1]))
            throw(
                ArgumentError(
                    "could not infer amputated external leg vertices for flavored target $(target)",
                ),
            )
        end
        return (false, (0, 0))
    end

    # When external legs attach to distinct vertices, out_leg has outgoing - incoming == +1
    # and in_leg has incoming - outgoing == +1 on the flavored sub-graph.
    out_deficits = Int[]
    in_deficits = Int[]
    for i in eachindex(verts)
        diff = outgoing[i] - incoming[i]
        if diff == 1
            push!(out_deficits, verts[i])
        elseif diff == -1
            push!(in_deficits, verts[i])
        end
    end
    if length(out_deficits) == 1 && length(in_deficits) == 1
        return (true, (out_deficits[1], in_deficits[1]))
    end

    # If target is unknown on a multi-vertex diagram and all flavored degrees are already
    # balanced, the amputated external legs were flavorless (e.g. a boson polarization bubble).
    if target === nothing && length(verts) > 1 && outgoing == incoming
        return (false, (0, 0))
    end

    # Otherwise check uniform valence (handles 1-loop tadpoles where out_leg == in_leg).
    valence, remainder = divrem(n_matching + 1, length(verts))
    if iszero(remainder)
        out_leg =
            count(<(valence), incoming) == 1 ? verts[findfirst(<(valence), incoming)] : 0
        in_leg =
            count(<(valence), outgoing) == 1 ? verts[findfirst(<(valence), outgoing)] : 0
        if !iszero(out_leg) && !iszero(in_leg)
            return (true, (out_leg, in_leg))
        end
    end

    return throw(
        ArgumentError("could not infer amputated external leg vertices for diagram")
    )
end

function _has_antisymmetric_quartic_vertex(
    model::InternalSymmetryModel, ::Type{S}
)::Bool where {S<:Statistics}
    if model isa SUNModel
        return _infer_sun_exchange_sign(model, S) == -1
    elseif model isa PauliSpinModel && model.kind === :exchange
        if S === Fermion
            return true
        elseif S === Boson
            return false
        elseif !isempty(model.flavored_families) &&
            all(is_fermionic, model.flavored_families)
            return true
        else
            return false
        end
    end
    return false
end

function _permutation_cycle_count(next_edge::Vector{Int}, visited::Vector{Bool})::Int
    fill!(visited, false)
    cycles = 0
    @inbounds for i in eachindex(next_edge)
        visited[i] && continue
        cycles += 1
        cur = i
        while !visited[cur]
            visited[cur] = true
            cur = next_edge[cur]
        end
    end
    return cycles
end

# For any 2-in, 2-out graph with antisymmetric quartic vertices, swapping two legs at any
# vertex flips the cycle-count parity of every routing by 1, so the contracted polynomial
# depends on the arbitrary local half-edge ordering only through an overall sign
# (-1)^(L(sigma_0) + L_max). Flipping when L(sigma_0) + L_max is odd fixes a canonical,
# vertex-relabeling-invariant sign aligned with the maximum-loop (leading large-N) sector.
function _needs_antisymmetric_sign_flip(
    verts::Vector{Int},
    out_tagged::Dict{Int,Vector{Tuple{Bool,Int,Int,InternalIndex}}},
    in_tagged::Dict{Int,Vector{Tuple{Bool,Int,Int,InternalIndex}}},
    n_internal_edges::Int,
)::Bool
    ext_out_count = 0
    ext_in_count = 0
    quartic_verts = Int[]
    bilinear_verts = Int[]
    for v in verts
        outs = out_tagged[v]
        ins = in_tagged[v]
        for t in ins
            t[1] && (ext_out_count += 1)
        end
        for t in outs
            t[1] && (ext_in_count += 1)
        end
        if length(outs) == 2 && length(ins) == 2
            push!(quartic_verts, v)
        elseif length(outs) == 1 && length(ins) == 1
            push!(bilinear_verts, v)
        elseif !(isempty(outs) && isempty(ins))
            return false
        end
    end
    n_q = length(quartic_verts)
    n_q == 0 && return false
    (ext_out_count == ext_in_count && ext_out_count <= 1) || return false

    n_edges = n_internal_edges + ext_out_count
    n_edges == 0 && return false
    ext_eid = n_internal_edges + 1

    bi_in = Vector{Int}(undef, length(bilinear_verts))
    bi_out = Vector{Int}(undef, length(bilinear_verts))
    @inbounds for (i, v) in enumerate(bilinear_verts)
        ti = in_tagged[v][1]
        to = out_tagged[v][1]
        bi_in[i] = ti[1] ? ext_eid : ti[3]
        bi_out[i] = to[1] ? ext_eid : to[3]
    end

    q_in1 = Vector{Int}(undef, n_q)
    q_in2 = Vector{Int}(undef, n_q)
    q_out1 = Vector{Int}(undef, n_q)
    q_out2 = Vector{Int}(undef, n_q)
    @inbounds for (i, v) in enumerate(quartic_verts)
        ti1, ti2 = in_tagged[v][1], in_tagged[v][2]
        to1, to2 = out_tagged[v][1], out_tagged[v][2]
        q_in1[i] = ti1[1] ? ext_eid : ti1[3]
        q_in2[i] = ti2[1] ? ext_eid : ti2[3]
        q_out1[i] = to1[1] ? ext_eid : to1[3]
        q_out2[i] = to2[1] ? ext_eid : to2[3]
    end

    next_edge = zeros(Int, n_edges)
    visited = Vector{Bool}(undef, n_edges)
    @inbounds for i in eachindex(bi_in)
        next_edge[bi_in[i]] = bi_out[i]
    end

    l0 = 0
    l_max = 0
    n_masks = 1 << n_q
    @inbounds for mask in 0:(n_masks - 1)
        for i in 1:n_q
            if ((mask >> (i - 1)) & 1) == 0
                next_edge[q_in1[i]] = q_out1[i]
                next_edge[q_in2[i]] = q_out2[i]
            else
                next_edge[q_in1[i]] = q_out2[i]
                next_edge[q_in2[i]] = q_out1[i]
            end
        end
        c = _permutation_cycle_count(next_edge, visited)
        if mask == 0
            l0 = c
            l_max = c
        elseif c > l_max
            l_max = c
        end
    end
    return isodd(l0 + l_max)
end

function _contract_diagram_edges(
    edges,
    ::Type{S},
    model::InternalSymmetryModel,
    is_amputated::Bool,
    amputated_legs::Tuple{Int,Int},
    ext_flavored::Bool,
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
        ext_flavored || return IndexTensor(FlavorPolynomial(1, dim))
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
        _is_family_flavored(model, field_family(e.out)) || continue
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

    has_quartic = false
    for v in verts
        sort!(out_tagged[v]; by=t -> (t[1], t[2], t[3]))
        sort!(in_tagged[v]; by=t -> (t[1], t[2], t[3]))
        if length(out_tagged[v]) == 2 && length(in_tagged[v]) == 2
            has_quartic = true
        end
    end

    scale = _coupling_scale_polynomial(model, length(verts))
    if has_quartic &&
        _has_antisymmetric_quartic_vertex(model, S) &&
        _needs_antisymmetric_sign_flip(verts, out_tagged, in_tagged, half_id)
        scale = -scale
    end

    tensor = IndexTensor(scale)
    for (rank, v) in enumerate(verts)
        v_out_legs = InternalIndex[t[4] for t in out_tagged[v]]
        v_in_legs = InternalIndex[t[4] for t in in_tagged[v]]
        tensor = tensor * _vertex_tensor(model, S, v_out_legs, v_in_legs, rank)
    end
    for d in prop_deltas
        tensor = tensor * IndexTensor(d, dim)
    end

    return contract_indices(tensor, contracted; dimension=dim, dimension_value=dim_val)
end

function _contract_diagram(
    d::Diagram{S,E1,E2}, model::InternalSymmetryModel, target::Union{Nothing,FieldFamily}
)::IndexTensor where {S<:Statistics,E1,E2}
    edges = contractions(d)
    ext_flavored = target === nothing ? true : _is_family_flavored(model, target)
    if isempty(edges)
        dim = _model_dimension_name(model)
        ext_flavored || return IndexTensor(FlavorPolynomial(1, dim))
        space = _model_space(model)
        return IndexTensor(
            KroneckerDelta(InternalIndex(:a, space), InternalIndex(:b, space)), dim
        )
    end
    if model isa PauliSpinModel && model.kind === :polarization
        return _contract_diagram_edges(edges, S, model, false, (0, 0), false)
    end
    has_ext = has_external_legs(d)
    if has_ext
        return _contract_diagram_edges(edges, S, model, false, (0, 0), ext_flavored)
    end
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
    if isempty(_model_flavored_families(model))
        amp = amputated_leg_indices(d)
        return _contract_diagram_edges(edges, S, model, true, amp, true)
    end
    need_amp, amp = _infer_amputated_flavored_legs(edges, verts, model, target)
    return _contract_diagram_edges(edges, S, model, need_amp, amp, ext_flavored)
end

"""
    contract_internal_indices(diagram, model)
    contract_internal_indices(collection, model)

Contract symbolic internal indices along every flavored propagator line of a `Diagram`,
`TwoPIDiagram`, `Diagrams`, `DressedPropagator`, `SelfEnergy`, `TwoPIEffectiveAction`,
`NonLocalFourierDressedPropagator`, or `NonLocalFourierSelfEnergy` under `model`
(`ONModel`, `SUNModel`, or `PauliSpinModel`).
"""
function contract_internal_indices(
    d::Diagram{S,E1,E2}, model::InternalSymmetryModel
)::IndexTensor where {S<:Statistics,E1,E2}
    return _contract_diagram(d, model, nothing)
end

function contract_internal_indices(
    d::TwoPIDiagram{S,E,E2}, model::InternalSymmetryModel
)::IndexTensor where {S<:Statistics,E,E2}
    return _contract_diagram_edges(twopi_contractions(d), S, model, false, (0, 0), false)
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
function Base.hash(t::IndexedDiagramTerm, h::UInt)
    return hash(IndexedDiagramTerm, hash((t.diagram, t.coefficient, t.index_tensor), h))
end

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
Base.isequal(a::IndexedDiagrams, b::IndexedDiagrams) = isequal(a.terms, b.terms)
Base.:(==)(a::IndexedDiagrams, b::IndexedDiagrams) = isequal(a, b)
Base.hash(ds::IndexedDiagrams, h::UInt) = hash(IndexedDiagrams, hash(ds.terms, h))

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
function Base.isequal(
    a::IndexedSelfEnergy{D1,C1,S,O1}, b::IndexedSelfEnergy{D2,C2,S,O2}
) where {D1,D2,C1,C2,S,O1,O2}
    return O1 == O2 &&
           isequal(a.keldysh, b.keldysh) &&
           isequal(a.retarded, b.retarded) &&
           isequal(a.advanced, b.advanced) &&
           isequal(a.parameter, b.parameter) &&
           isequal(a.target, b.target)
end
Base.:(==)(a::IndexedSelfEnergy, b::IndexedSelfEnergy) = isequal(a, b)
function Base.hash(Σ::IndexedSelfEnergy{D,C,S,O}, h::UInt) where {D,C,S,O}
    return hash(
        IndexedSelfEnergy,
        hash((O, Σ.keldysh, Σ.retarded, Σ.advanced, Σ.parameter, Σ.target), h),
    )
end
function matrix(Σ::IndexedSelfEnergy{D,C,S,O}) where {D,C<:Number,S<:Statistics,O}
    return assemble_keldysh_matrix(
        keldysh_basis(Σ.target),
        SelfEnergyRole(),
        Σ.keldysh,
        Σ.retarded,
        Σ.advanced,
        IndexedDiagrams{D,C}(IndexedDiagramTerm{D,C}[]),
    )
end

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
function Base.isequal(
    a::IndexedDressedPropagator{D1,C1,S,O1}, b::IndexedDressedPropagator{D2,C2,S,O2}
) where {D1,D2,C1,C2,S,O1,O2}
    return O1 == O2 &&
           isequal(a.keldysh, b.keldysh) &&
           isequal(a.retarded, b.retarded) &&
           isequal(a.advanced, b.advanced) &&
           isequal(a.parameter, b.parameter) &&
           isequal(a.target, b.target)
end
Base.:(==)(a::IndexedDressedPropagator, b::IndexedDressedPropagator) = isequal(a, b)
function Base.hash(G::IndexedDressedPropagator{D,C,S,O}, h::UInt) where {D,C,S,O}
    return hash(
        IndexedDressedPropagator,
        hash((O, G.keldysh, G.retarded, G.advanced, G.parameter, G.target), h),
    )
end
function matrix(G::IndexedDressedPropagator{D,C,S,O}) where {D,C<:Number,S<:Statistics,O}
    return assemble_keldysh_matrix(
        keldysh_basis(G.target),
        PropagatorRole(),
        G.keldysh,
        G.retarded,
        G.advanced,
        IndexedDiagrams{D,C}(IndexedDiagramTerm{D,C}[]),
    )
end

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
function Base.isequal(
    a::IndexedTwoPIEffectiveAction{D1,C1,S,O1}, b::IndexedTwoPIEffectiveAction{D2,C2,S,O2}
) where {D1,D2,C1,C2,S,O1,O2}
    return O1 == O2 &&
           isequal(a.terms, b.terms) &&
           isequal(a.parameter, b.parameter) &&
           isequal(a.families, b.families)
end
Base.:(==)(a::IndexedTwoPIEffectiveAction, b::IndexedTwoPIEffectiveAction) = isequal(a, b)
function Base.hash(Γ::IndexedTwoPIEffectiveAction{D,C,S,O}, h::UInt) where {D,C,S,O}
    return hash(IndexedTwoPIEffectiveAction, hash((O, Γ.terms, Γ.parameter, Γ.families), h))
end

function _contract_diagrams_with_target(
    ds::Diagrams{C,S,E1,E2},
    model::InternalSymmetryModel,
    target::Union{Nothing,FieldFamily},
)::IndexedDiagrams{Diagram{S,E1,E2},C} where {C<:Number,S<:Statistics,E1,E2}
    D = Diagram{S,E1,E2}
    out = IndexedDiagramTerm{D,C}[]
    sizehint!(out, length(ds))
    for (diagram, coeff) in ds
        tensor = _contract_diagram(diagram, model, target)
        iszero(tensor) && continue
        push!(out, IndexedDiagramTerm{D,C}(diagram, coeff, tensor))
    end
    return IndexedDiagrams{D,C}(out)
end

function contract_internal_indices(
    ds::Diagrams{C,S,E1,E2}, model::InternalSymmetryModel
)::IndexedDiagrams{Diagram{S,E1,E2},C} where {C<:Number,S<:Statistics,E1,E2}
    return _contract_diagrams_with_target(ds, model, nothing)
end

function contract_internal_indices(
    Σ::SelfEnergy{C,S,O,E1,E2}, model::InternalSymmetryModel
)::IndexedSelfEnergy{Diagram{S,E1,E2},C,S,O} where {C<:Number,S<:Statistics,O,E1,E2}
    D = Diagram{S,E1,E2}
    return IndexedSelfEnergy{D,C,S,O}(
        _contract_diagrams_with_target(Σ.keldysh, model, Σ.target),
        _contract_diagrams_with_target(Σ.retarded, model, Σ.target),
        _contract_diagrams_with_target(Σ.advanced, model, Σ.target),
        Σ.parameter,
        Σ.target,
    )
end

function contract_internal_indices(
    G::DressedPropagator{C,S,O,E1,E2}, model::InternalSymmetryModel
)::IndexedDressedPropagator{Diagram{S,E1,E2},C,S,O} where {C<:Number,S<:Statistics,O,E1,E2}
    D = Diagram{S,E1,E2}
    return IndexedDressedPropagator{D,C,S,O}(
        _contract_diagrams_with_target(G.keldysh, model, G.target),
        _contract_diagrams_with_target(G.retarded, model, G.target),
        _contract_diagrams_with_target(G.advanced, model, G.target),
        G.parameter,
        G.target,
    )
end

function contract_internal_indices(
    Γ::TwoPIEffectiveAction{C,S,O,E,E2}, model::InternalSymmetryModel
)::IndexedTwoPIEffectiveAction{
    TwoPIDiagram{S,E,E2},C,S,O
} where {C<:Number,S<:Statistics,O,E,E2}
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
        ArgumentError(
            "large_n_factor requires a single-structure scalar or diagonal tensor"
        ),
    )
    m, poly = first(t.terms)
    if _is_scalar_monomial(m)
        return poly
    elseif length(m.deltas) == 1 && isempty(m.epsilons) && isempty(m.paulis)
        return poly
    else
        throw(
            ArgumentError(
                "large_n_factor requires a scalar or single-delta tensor structure"
            ),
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
    return max(
        large_n_order(G.keldysh), large_n_order(G.retarded), large_n_order(G.advanced)
    )
end

large_n_order(Γ::IndexedTwoPIEffectiveAction)::Int = large_n_order(Γ.terms)

function large_n_order(d::Union{Diagram,TwoPIDiagram}, model::InternalSymmetryModel)::Int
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
    x::Union{
        Diagrams,
        SelfEnergy,
        DressedPropagator,
        TwoPIEffectiveAction,
        NonLocalFourierDressedPropagator,
        NonLocalFourierSelfEnergy,
    },
    model::InternalSymmetryModel;
    max_subleading::Integer=0,
)
    return filter_large_n(contract_internal_indices(x, model); max_subleading)
end

############################################################
#  Indexed Non-Local Fourier Composition
############################################################

"""
    IndexedNonLocalFourierContribution{C<:Number}

Numeric coefficient, exact derivative `MomentumPolynomial`, canonically ordered routed
[`VertexFactor`](@ref) list, and contracted [`IndexTensor`](@ref) attached to one canonical
non-local Fourier graph.

For first-order contributions (`length(vertex_factors) == 1`), `c.vertex_factor` returns
the sole `VertexFactor`.
"""
struct IndexedNonLocalFourierContribution{C<:Number}
    coefficient::C
    kinematic::MomentumPolynomial{ComplexRationals}
    vertex_factors::Vector{VertexFactor}
    index_tensor::IndexTensor
end

function IndexedNonLocalFourierContribution{C}(
    coefficient::C,
    kinematic::MomentumPolynomial{ComplexRationals},
    vertex_factor::VertexFactor,
    index_tensor::IndexTensor,
) where {C<:Number}
    return IndexedNonLocalFourierContribution{C}(
        coefficient, kinematic, VertexFactor[vertex_factor], index_tensor
    )
end

function Base.getproperty(c::IndexedNonLocalFourierContribution, s::Symbol)
    if s === :vertex_factor
        vfs = getfield(c, :vertex_factors)
        length(vfs) == 1 || throw(
            ArgumentError(
                "vertex_factor is only defined for first-order contributions (got $(length(vfs)) vertex factors); use vertex_factors instead",
            ),
        )
        return vfs[1]
    end
    return getfield(c, s)
end

kinematic_factor(c::IndexedNonLocalFourierContribution) = c.kinematic
vertex_factors(c::IndexedNonLocalFourierContribution) = c.vertex_factors
vertex_arguments(c::IndexedNonLocalFourierContribution) = c.vertex_factor.arguments
large_n_factor(c::IndexedNonLocalFourierContribution)::FlavorPolynomial =
    large_n_factor(c.index_tensor)
large_n_order(c::IndexedNonLocalFourierContribution)::Int = large_n_order(c.index_tensor)

function Base.isequal(
    a::IndexedNonLocalFourierContribution{C}, b::IndexedNonLocalFourierContribution{C}
) where {C<:Number}
    return isequal(a.coefficient, b.coefficient) &&
           isequal(a.kinematic, b.kinematic) &&
           isequal(a.vertex_factors, b.vertex_factors) &&
           isequal(a.index_tensor, b.index_tensor)
end
function Base.:(==)(
    a::IndexedNonLocalFourierContribution, b::IndexedNonLocalFourierContribution
)
    return isequal(a, b)
end
function Base.hash(c::IndexedNonLocalFourierContribution, h::UInt)
    return hash(
        IndexedNonLocalFourierContribution,
        hash(
            c.index_tensor,
            hash(c.vertex_factors, hash(c.kinematic, hash(c.coefficient, h))),
        ),
    )
end

"""
    IndexedNonLocalFourierDiagrams{C<:Number,S<:Statistics,E1,E2}

Collection of exact momentum-space diagrams carrying both non-local [`VertexFactor`](@ref)
arguments and symbolic [`IndexTensor`](@ref) factors.
"""
struct IndexedNonLocalFourierDiagrams{C<:Number,S<:Statistics,E1,E2}
    diagrams::Dict{
        FourierDiagram{S,E1,E2,Nothing},Vector{IndexedNonLocalFourierContribution{C}}
    }
end

function IndexedNonLocalFourierDiagrams{C,S,E1,E2}() where {C<:Number,S<:Statistics,E1,E2}
    K = FourierDiagram{S,E1,E2,Nothing}
    return IndexedNonLocalFourierDiagrams{C,S,E1,E2}(
        Dict{K,Vector{IndexedNonLocalFourierContribution{C}}}()
    )
end

Base.length(c::IndexedNonLocalFourierDiagrams) = length(c.diagrams)
Base.isempty(c::IndexedNonLocalFourierDiagrams) = isempty(c.diagrams)
Base.iszero(c::IndexedNonLocalFourierDiagrams) = isempty(c.diagrams)
Base.iterate(c::IndexedNonLocalFourierDiagrams) = iterate(c.diagrams)
Base.iterate(c::IndexedNonLocalFourierDiagrams, state) = iterate(c.diagrams, state)
function Base.eltype(::Type{IndexedNonLocalFourierDiagrams{C,S,E1,E2}}) where {C,S,E1,E2}
    return Pair{
        FourierDiagram{S,E1,E2,Nothing},Vector{IndexedNonLocalFourierContribution{C}}
    }
end
function Base.isequal(
    a::IndexedNonLocalFourierDiagrams{C,S,E1,E2},
    b::IndexedNonLocalFourierDiagrams{C,S,E1,E2},
) where {C,S,E1,E2}
    return isequal(a.diagrams, b.diagrams)
end
function Base.:(==)(a::IndexedNonLocalFourierDiagrams, b::IndexedNonLocalFourierDiagrams)
    return isequal(a, b)
end
Base.hash(c::IndexedNonLocalFourierDiagrams, h::UInt) = hash(c.diagrams, h)

"""
    IndexedNonLocalFourierDressedPropagator

Exact Fourier-space dressed propagator with both a non-local [`VertexKernel`](@ref) and
contracted symbolic internal index tensors on every contribution.
"""
struct IndexedNonLocalFourierDressedPropagator{C<:Number,S<:Statistics,O,E1,E2,F,A}
    keldysh::IndexedNonLocalFourierDiagrams{C,S,E1,E2}
    retarded::IndexedNonLocalFourierDiagrams{C,S,E1,E2}
    advanced::IndexedNonLocalFourierDiagrams{C,S,E1,E2}
    kernel::VertexKernel{F,A}
    parameter::ParameterMonomial
    target::FieldFamily{S}
end

order(::IndexedNonLocalFourierDressedPropagator{C,S,O}) where {C,S,O} = O
statistics(::IndexedNonLocalFourierDressedPropagator{C,S}) where {C,S} = S
parameters(G::IndexedNonLocalFourierDressedPropagator) = G.parameter
target_family(G::IndexedNonLocalFourierDressedPropagator) = G.target
vertex_kernel(G::IndexedNonLocalFourierDressedPropagator) = G.kernel
keldysh_component(G::IndexedNonLocalFourierDressedPropagator) = G.keldysh
retarded_component(G::IndexedNonLocalFourierDressedPropagator) = G.retarded
advanced_component(G::IndexedNonLocalFourierDressedPropagator) = G.advanced

function Base.isequal(
    a::IndexedNonLocalFourierDressedPropagator{C,S,O,E1,E2,F1,A1},
    b::IndexedNonLocalFourierDressedPropagator{C,S,O,E1,E2,F2,A2},
) where {C,S,O,E1,E2,F1,F2,A1,A2}
    return isequal(a.keldysh, b.keldysh) &&
           isequal(a.retarded, b.retarded) &&
           isequal(a.advanced, b.advanced) &&
           isequal(a.kernel, b.kernel) &&
           isequal(a.parameter, b.parameter) &&
           isequal(a.target, b.target)
end
function Base.:(==)(
    a::IndexedNonLocalFourierDressedPropagator, b::IndexedNonLocalFourierDressedPropagator
)
    return isequal(a, b)
end
function Base.hash(G::IndexedNonLocalFourierDressedPropagator, h::UInt)
    return hash(
        IndexedNonLocalFourierDressedPropagator,
        hash((G.keldysh, G.retarded, G.advanced, G.kernel, G.parameter, G.target), h),
    )
end
function matrix(
    G::IndexedNonLocalFourierDressedPropagator{C,S,O,E1,E2}
) where {C<:Number,S<:Statistics,O,E1,E2}
    return assemble_keldysh_matrix(
        keldysh_basis(G.target),
        PropagatorRole(),
        G.keldysh,
        G.retarded,
        G.advanced,
        IndexedNonLocalFourierDiagrams{C,S,E1,E2}(),
    )
end

"""
    IndexedNonLocalFourierSelfEnergy

Exact Fourier-space self-energy with both a non-local [`VertexKernel`](@ref) and contracted
symbolic internal index tensors on every contribution.
"""
struct IndexedNonLocalFourierSelfEnergy{C<:Number,S<:Statistics,O,E1,E2,F,A}
    keldysh::IndexedNonLocalFourierDiagrams{C,S,E1,E2}
    retarded::IndexedNonLocalFourierDiagrams{C,S,E1,E2}
    advanced::IndexedNonLocalFourierDiagrams{C,S,E1,E2}
    kernel::VertexKernel{F,A}
    parameter::ParameterMonomial
    target::FieldFamily{S}
end

order(::IndexedNonLocalFourierSelfEnergy{C,S,O}) where {C,S,O} = O
statistics(::IndexedNonLocalFourierSelfEnergy{C,S}) where {C,S} = S
parameters(Σ::IndexedNonLocalFourierSelfEnergy) = Σ.parameter
target_family(Σ::IndexedNonLocalFourierSelfEnergy) = Σ.target
vertex_kernel(Σ::IndexedNonLocalFourierSelfEnergy) = Σ.kernel
keldysh_component(Σ::IndexedNonLocalFourierSelfEnergy) = Σ.keldysh
retarded_component(Σ::IndexedNonLocalFourierSelfEnergy) = Σ.retarded
advanced_component(Σ::IndexedNonLocalFourierSelfEnergy) = Σ.advanced

function Base.isequal(
    a::IndexedNonLocalFourierSelfEnergy{C,S,O,E1,E2,F1,A1},
    b::IndexedNonLocalFourierSelfEnergy{C,S,O,E1,E2,F2,A2},
) where {C,S,O,E1,E2,F1,F2,A1,A2}
    return isequal(a.keldysh, b.keldysh) &&
           isequal(a.retarded, b.retarded) &&
           isequal(a.advanced, b.advanced) &&
           isequal(a.kernel, b.kernel) &&
           isequal(a.parameter, b.parameter) &&
           isequal(a.target, b.target)
end
function Base.:(==)(
    a::IndexedNonLocalFourierSelfEnergy, b::IndexedNonLocalFourierSelfEnergy
)
    return isequal(a, b)
end
function Base.hash(Σ::IndexedNonLocalFourierSelfEnergy, h::UInt)
    return hash(
        IndexedNonLocalFourierSelfEnergy,
        hash((Σ.keldysh, Σ.retarded, Σ.advanced, Σ.kernel, Σ.parameter, Σ.target), h),
    )
end
function matrix(
    Σ::IndexedNonLocalFourierSelfEnergy{C,S,O,E1,E2}
) where {C<:Number,S<:Statistics,O,E1,E2}
    return assemble_keldysh_matrix(
        keldysh_basis(Σ.target),
        SelfEnergyRole(),
        Σ.keldysh,
        Σ.retarded,
        Σ.advanced,
        IndexedNonLocalFourierDiagrams{C,S,E1,E2}(),
    )
end

function _bilocal_vertex_tensor(
    model::Union{ONModel,SUNModel},
    fam_x::FieldFamily,
    idx_ux::InternalIndex,
    idx_bx::InternalIndex,
    fam_y::FieldFamily,
    idx_uy::InternalIndex,
    idx_by::InternalIndex,
)::IndexTensor
    dim = _model_dimension_name(model)
    tx = if _is_family_flavored(model, fam_x)
        IndexTensor(KroneckerDelta(idx_ux, idx_bx), dim)
    else
        IndexTensor(FlavorPolynomial(1, dim))
    end
    ty = if _is_family_flavored(model, fam_y)
        IndexTensor(KroneckerDelta(idx_uy, idx_by), dim)
    else
        IndexTensor(FlavorPolynomial(1, dim))
    end
    return tx * ty
end

function _bilocal_vertex_tensor(
    model::PauliSpinModel,
    fam_x::FieldFamily,
    idx_ux::InternalIndex,
    idx_bx::InternalIndex,
    fam_y::FieldFamily,
    idx_uy::InternalIndex,
    idx_by::InternalIndex,
)::IndexTensor
    (_is_family_flavored(model, fam_x) && _is_family_flavored(model, fam_y)) ||
        return IndexTensor()
    return fierz_pauli(idx_bx, idx_ux, idx_by, idx_uy)
end

function _contract_nonlocal_contribution(
    graph::FourierDiagram{S,E1,E2,Nothing},
    contribution::NonLocalFourierContribution{C,O},
    ::VertexKernel{F,A},
    target::FieldFamily{S},
    ::Val{O},
    model::InternalSymmetryModel,
)::IndexTensor where {C<:Number,S<:Statistics,E1,E2,F,A,O}
    A === Val{:transfer} || throw(
        ArgumentError(
            "contract_internal_indices on non-local Fourier results requires a transfer_kernel VertexKernel (got arity $(A))",
        ),
    )
    if model isa PauliSpinModel && model.kind !== :exchange
        throw(
            ArgumentError(
                "PauliSpinModel(:polarization) requires bilinear (1,1) vertices, not bilocal quartic non-local vertices",
            ),
        )
    end
    for vf in contribution.vertex_factors
        length(vf.arguments) == 1 || throw(
            ArgumentError("transfer VertexFactor must carry exactly one momentum argument"),
        )
    end

    edges = contractions(graph.coordinate)
    momenta = graph.edge_momenta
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
    length(verts) == O || throw(
        ArgumentError(
            "bilocal transfer-kernel contraction expected $O bulk vertices, got $(length(verts))",
        ),
    )

    space = _model_space(model)
    dim = _model_dimension_name(model)
    dim_val = _model_dimension_value(model)
    ext_out_idx = InternalIndex(:a, space)
    ext_in_idx = InternalIndex(:b, space)

    HalfLeg = Tuple{FieldFamily{S},LinearMomentum,InternalIndex}
    out_legs = [HalfLeg[] for _ in 1:O]
    in_legs = [HalfLeg[] for _ in 1:O]
    prop_deltas = KroneckerDelta[]
    contracted = InternalIndex[]
    has_fermionic_leg = (S === Fermion) || is_fermionic(target)

    half_id = 0
    for i in 1:E1
        e = edges[i]
        p = momenta[i]
        fam = field_family(e.out)
        is_fermionic(fam) && (has_fermionic_leg = true)
        p_out, p_in = positions(e)
        if is_bulk(p_out) && is_bulk(p_in)
            r_out = searchsortedfirst(verts, Int(index(p_out)))
            r_in = searchsortedfirst(verts, Int(index(p_in)))
            half_id += 1
            h_out = InternalIndex(Symbol(:_ho, half_id), space)
            h_in = InternalIndex(Symbol(:_hi, half_id), space)
            push!(out_legs[r_out], (fam, p, h_out))
            push!(in_legs[r_in], (fam, p, h_in))
            if _is_family_flavored(model, fam)
                push!(prop_deltas, KroneckerDelta(h_out, h_in))
                push!(contracted, h_out)
                push!(contracted, h_in)
            end
        elseif is_out(p_out) && is_bulk(p_in)
            r_in = searchsortedfirst(verts, Int(index(p_in)))
            push!(in_legs[r_in], (fam, p, ext_out_idx))
        elseif is_bulk(p_out) && is_in(p_in)
            r_out = searchsortedfirst(verts, Int(index(p_out)))
            push!(out_legs[r_out], (fam, p, ext_in_idx))
        end
    end

    if model isa ONModel && has_fermionic_leg
        throw(
            ArgumentError(
                "ONModel bilocal transfer contraction only supports bosonic scalar interactions; use SUNModel for fermionic bilocal density-density vertices",
            ),
        )
    end

    if !has_external_legs(graph.coordinate)
        r_out_ext = 0
        r_in_ext = 0
        n_out_ext = 0
        n_in_ext = 0
        for r in 1:O
            if length(in_legs[r]) == 1
                r_out_ext = r
                n_out_ext += 1
            end
            if length(out_legs[r]) == 1
                r_in_ext = r
                n_in_ext += 1
            end
        end
        (n_out_ext == 1 && n_in_ext == 1) || throw(
            ArgumentError(
                "could not infer amputated external leg vertices for bilocal transfer-kernel diagram",
            ),
        )
        k_ext = basis_momentum(graph.basis, 1)
        push!(in_legs[r_out_ext], (target, k_ext, ext_out_idx))
        push!(out_legs[r_in_ext], (target, k_ext, ext_in_idx))
    end

    for r in 1:O
        (length(out_legs[r]) == 2 && length(in_legs[r]) == 2) || throw(
            ArgumentError(
                "bilocal transfer-kernel internal index contraction requires quartic (2,2) vertices, got ($(length(out_legs[r])), $(length(in_legs[r])))",
            ),
        )
    end

    split_valid0 = Vector{Bool}(undef, O)
    split_valid1 = Vector{Bool}(undef, O)
    split_q0 = Vector{LinearMomentum}(undef, O)
    split_q1 = Vector{LinearMomentum}(undef, O)
    for r in 1:O
        u1, u2 = out_legs[r][1], out_legs[r][2]
        b1, b2 = in_legs[r][1], in_legs[r][2]
        split_valid0[r] = isequal(u1[1], b1[1]) && isequal(u2[1], b2[1])
        split_valid1[r] = isequal(u1[1], b2[1]) && isequal(u2[1], b1[1])
        split_q0[r] = _canonicalize_momentum_sign(b1[2] - u1[2])
        split_q1[r] = _canonicalize_momentum_sign(b2[2] - u1[2])
    end

    target_qs = LinearMomentum[
        _canonicalize_momentum_sign(vf.arguments[1]) for vf in contribution.vertex_factors
    ]
    sort!(target_qs; lt=_linear_momentum_isless)

    scale = _coupling_scale_polynomial(model, O)
    cand_qs = Vector{LinearMomentum}(undef, O)
    matched_tensor = IndexTensor()
    has_match = false
    n_masks = 1 << O

    for mask in 0:(n_masks - 1)
        valid = true
        for r in 1:O
            bit = (mask >> (r - 1)) & 1
            if bit == 0
                if !split_valid0[r]
                    valid = false
                    break
                end
                cand_qs[r] = split_q0[r]
            else
                if !split_valid1[r]
                    valid = false
                    break
                end
                cand_qs[r] = split_q1[r]
            end
        end
        valid || continue
        sort!(cand_qs; lt=_linear_momentum_isless)
        isequal(cand_qs, target_qs) || continue

        tensor = IndexTensor(scale)
        for r in 1:O
            u1, u2 = out_legs[r][1], out_legs[r][2]
            b1, b2 = in_legs[r][1], in_legs[r][2]
            bit = (mask >> (r - 1)) & 1
            bx, by = bit == 0 ? (b1, b2) : (b2, b1)
            tensor =
                tensor *
                _bilocal_vertex_tensor(model, u1[1], u1[3], bx[3], u2[1], u2[3], by[3])
        end
        for d in prop_deltas
            tensor = tensor * IndexTensor(d, dim)
        end
        contracted_tensor = contract_indices(
            tensor, contracted; dimension=dim, dimension_value=dim_val
        )
        if !has_match
            matched_tensor = contracted_tensor
            has_match = true
        elseif !isequal(contracted_tensor, matched_tensor)
            throw(
                ArgumentError(
                    "ambiguous bilocal half-vertex splittings produced distinct internal index tensors for the same VertexFactor tuple",
                ),
            )
        end
    end

    has_match || throw(
        ArgumentError(
            "could not match bilocal half-vertex splitting to VertexFactor transfer momenta",
        ),
    )
    return matched_tensor
end

function _contract_nonlocal_diagrams(
    ds::NonLocalFourierDiagrams{C,S,O,E1,E2},
    kernel::VertexKernel{F,A},
    target::FieldFamily{S},
    ::Val{O},
    model::InternalSymmetryModel,
)::IndexedNonLocalFourierDiagrams{C,S,E1,E2} where {C<:Number,S<:Statistics,O,E1,E2,F,A}
    K = FourierDiagram{S,E1,E2,Nothing}
    out = Dict{K,Vector{IndexedNonLocalFourierContribution{C}}}()
    for (graph, contributions) in ds
        indexed = IndexedNonLocalFourierContribution{C}[]
        sizehint!(indexed, length(contributions))
        for contribution in contributions
            tensor = _contract_nonlocal_contribution(
                graph, contribution, kernel, target, Val(O), model
            )
            iszero(tensor) && continue
            vfs = VertexFactor[vf for vf in contribution.vertex_factors]
            push!(
                indexed,
                IndexedNonLocalFourierContribution{C}(
                    contribution.coefficient, contribution.kinematic, vfs, tensor
                ),
            )
        end
        isempty(indexed) || (out[graph] = indexed)
    end
    return IndexedNonLocalFourierDiagrams{C,S,E1,E2}(out)
end

function contract_internal_indices(
    G::NonLocalFourierDressedPropagator{C,S,O,E1,E2,F,A}, model::InternalSymmetryModel
)::IndexedNonLocalFourierDressedPropagator{
    C,S,O,E1,E2,F,A
} where {C<:Number,S<:Statistics,O,E1,E2,F,A}
    return IndexedNonLocalFourierDressedPropagator{C,S,O,E1,E2,F,A}(
        _contract_nonlocal_diagrams(G.keldysh, G.kernel, G.target, Val(O), model),
        _contract_nonlocal_diagrams(G.retarded, G.kernel, G.target, Val(O), model),
        _contract_nonlocal_diagrams(G.advanced, G.kernel, G.target, Val(O), model),
        G.kernel,
        G.parameter,
        G.target,
    )
end

function contract_internal_indices(
    Σ::NonLocalFourierSelfEnergy{C,S,O,E1,E2,F,A}, model::InternalSymmetryModel
)::IndexedNonLocalFourierSelfEnergy{
    C,S,O,E1,E2,F,A
} where {C<:Number,S<:Statistics,O,E1,E2,F,A}
    return IndexedNonLocalFourierSelfEnergy{C,S,O,E1,E2,F,A}(
        _contract_nonlocal_diagrams(Σ.keldysh, Σ.kernel, Σ.target, Val(O), model),
        _contract_nonlocal_diagrams(Σ.retarded, Σ.kernel, Σ.target, Val(O), model),
        _contract_nonlocal_diagrams(Σ.advanced, Σ.kernel, Σ.target, Val(O), model),
        Σ.kernel,
        Σ.parameter,
        Σ.target,
    )
end

function large_n_order(ds::IndexedNonLocalFourierDiagrams)::Int
    isempty(ds.diagrams) && return typemin(Int)
    best = typemin(Int)
    for contribs in values(ds.diagrams)
        for c in contribs
            o = large_n_order(c)
            o > best && (best = o)
        end
    end
    return best
end

function large_n_order(Σ::IndexedNonLocalFourierSelfEnergy)::Int
    return max(
        large_n_order(Σ.keldysh), large_n_order(Σ.retarded), large_n_order(Σ.advanced)
    )
end

function large_n_order(G::IndexedNonLocalFourierDressedPropagator)::Int
    return max(
        large_n_order(G.keldysh), large_n_order(G.retarded), large_n_order(G.advanced)
    )
end

function _filter_indexed_nonlocal_diagrams(
    ds::IndexedNonLocalFourierDiagrams{C,S,E1,E2}, min_power::Int
)::IndexedNonLocalFourierDiagrams{C,S,E1,E2} where {C<:Number,S<:Statistics,E1,E2}
    K = FourierDiagram{S,E1,E2,Nothing}
    out = Dict{K,Vector{IndexedNonLocalFourierContribution{C}}}()
    for (graph, contribs) in ds
        kept = IndexedNonLocalFourierContribution{C}[]
        for c in contribs
            truncated = _truncate_large_n(c.index_tensor, min_power)
            iszero(truncated) && continue
            push!(
                kept,
                IndexedNonLocalFourierContribution{C}(
                    c.coefficient, c.kinematic, copy(c.vertex_factors), truncated
                ),
            )
        end
        isempty(kept) || (out[graph] = kept)
    end
    return IndexedNonLocalFourierDiagrams{C,S,E1,E2}(out)
end

function filter_large_n(
    ds::IndexedNonLocalFourierDiagrams{C,S,E1,E2}; max_subleading::Integer=0
)::IndexedNonLocalFourierDiagrams{C,S,E1,E2} where {C<:Number,S<:Statistics,E1,E2}
    max_subleading >= 0 || throw(ArgumentError("max_subleading must be non-negative"))
    lead = large_n_order(ds)
    lead == typemin(Int) && return ds
    return _filter_indexed_nonlocal_diagrams(ds, lead - Int(max_subleading))
end

function filter_large_n(
    Σ::IndexedNonLocalFourierSelfEnergy{C,S,O,E1,E2,F,A}; max_subleading::Integer=0
)::IndexedNonLocalFourierSelfEnergy{
    C,S,O,E1,E2,F,A
} where {C<:Number,S<:Statistics,O,E1,E2,F,A}
    max_subleading >= 0 || throw(ArgumentError("max_subleading must be non-negative"))
    lead = large_n_order(Σ)
    lead == typemin(Int) && return Σ
    min_power = lead - Int(max_subleading)
    return IndexedNonLocalFourierSelfEnergy{C,S,O,E1,E2,F,A}(
        _filter_indexed_nonlocal_diagrams(Σ.keldysh, min_power),
        _filter_indexed_nonlocal_diagrams(Σ.retarded, min_power),
        _filter_indexed_nonlocal_diagrams(Σ.advanced, min_power),
        Σ.kernel,
        Σ.parameter,
        Σ.target,
    )
end

function filter_large_n(
    G::IndexedNonLocalFourierDressedPropagator{C,S,O,E1,E2,F,A}; max_subleading::Integer=0
)::IndexedNonLocalFourierDressedPropagator{
    C,S,O,E1,E2,F,A
} where {C<:Number,S<:Statistics,O,E1,E2,F,A}
    max_subleading >= 0 || throw(ArgumentError("max_subleading must be non-negative"))
    lead = large_n_order(G)
    lead == typemin(Int) && return G
    min_power = lead - Int(max_subleading)
    return IndexedNonLocalFourierDressedPropagator{C,S,O,E1,E2,F,A}(
        _filter_indexed_nonlocal_diagrams(G.keldysh, min_power),
        _filter_indexed_nonlocal_diagrams(G.retarded, min_power),
        _filter_indexed_nonlocal_diagrams(G.advanced, min_power),
        G.kernel,
        G.parameter,
        G.target,
    )
end

function _evaluate_indexed_vertex_factors(
    kernel::VertexKernel, vfs::Vector{VertexFactor}, basis_momenta
)
    isempty(vfs) && throw(ArgumentError("expected at least one VertexFactor"))
    acc = evaluate_vertex_factor(kernel, vfs[1], basis_momenta)
    for i in 2:length(vfs)
        acc = acc * evaluate_vertex_factor(kernel, vfs[i], basis_momenta)
    end
    return acc
end

"""
    evaluate_nonlocal_contribution(kernel::VertexKernel, contribution::IndexedNonLocalFourierContribution, basis_momenta, flavor_value::Number; vertex_momenta=basis_momenta)
    evaluate_nonlocal_contribution(kernel::VertexKernel, contribution::IndexedNonLocalFourierContribution, basis_momenta; vertex_momenta=basis_momenta)

Evaluate the full scalar weight of one [`IndexedNonLocalFourierContribution`](@ref),
combining its diagrammatic coefficient, derivative kinematic factor, product of routed
non-local momentum kernels `V(q_1) ... V(q_O)`, and internal flavor factor
`evaluate_flavor(large_n_factor(contribution.index_tensor), flavor_value)`.

When `contribution.index_tensor` already has a constant flavor factor (for example from a
concrete `SUNModel(2)` or `PauliSpinModel(:exchange)`), `flavor_value` may be omitted.
"""
function evaluate_nonlocal_contribution(
    kernel::VertexKernel,
    contribution::IndexedNonLocalFourierContribution,
    basis_momenta,
    flavor_value::Number;
    vertex_momenta=basis_momenta,
)
    k_val = evaluate_kinematic_factor(contribution.kinematic, basis_momenta)
    v_val = _evaluate_indexed_vertex_factors(
        kernel, contribution.vertex_factors, vertex_momenta
    )
    f_val = evaluate_flavor(large_n_factor(contribution.index_tensor), flavor_value)
    return contribution.coefficient * k_val * v_val * f_val
end

function evaluate_nonlocal_contribution(
    kernel::VertexKernel,
    contribution::IndexedNonLocalFourierContribution,
    basis_momenta;
    vertex_momenta=basis_momenta,
)
    poly = large_n_factor(contribution.index_tensor)
    _is_constant_flavor(poly) || throw(
        ArgumentError(
            "symbolic flavor factor $(poly) requires an explicit numeric flavor_value argument",
        ),
    )
    k_val = evaluate_kinematic_factor(contribution.kinematic, basis_momenta)
    v_val = _evaluate_indexed_vertex_factors(
        kernel, contribution.vertex_factors, vertex_momenta
    )
    f_val = evaluate_flavor(poly, 1)
    return contribution.coefficient * k_val * v_val * f_val
end
