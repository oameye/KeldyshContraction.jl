#################################
#       Wick pairing
#################################

"""A Wick pairing with its statistics-dependent exchange sign."""
struct WickPairing{S<:Statistics}
    contractions::Vector{Contraction{S}}
    sign::Int8
end

function WickPairing(
    contractions::Vector{Contraction{S}}, sign::Int8, ::Val{E}
) where {S<:Statistics,E}
    @assert length(contractions) == E "The supplied Val{edges} must match the pairing size"
    return WickPairing{S}(copy(contractions), sign)
end

Base.length(p::WickPairing) = length(p.contractions)
Base.iterate(p::WickPairing) = iterate(p.contractions)
Base.iterate(p::WickPairing, state) = iterate(p.contractions, state)
Base.eltype(::Type{WickPairing{S}}) where {S} = Contraction{S}
function Base.isequal(a::WickPairing{S}, b::WickPairing{S}) where {S}
    return a.sign === b.sign && isequal(a.contractions, b.contractions)
end
Base.:(==)(a::WickPairing{S}, b::WickPairing{S}) where {S} = isequal(a, b)
function Base.hash(p::WickPairing, h::UInt)
    return hash(WickPairing, hash(p.sign, hash(p.contractions, h)))
end

function Diagram(pairing::WickPairing{S}) where {S<:Statistics}
    return Diagram(copy(pairing.contractions))
end
function Diagram(pairing::WickPairing{S}, ::Val{E}, ::Val{E2}) where {S<:Statistics,E,E2}
    @assert length(pairing) == E "The supplied Val{edges} must match the pairing size"
    return Diagram(copy(pairing.contractions))
end

pairing_sign(::Type{Boson}, perm) = Int8(1)
function pairing_sign(::Type{S}, ::Vector{Field{S}}, perm) where {S<:Statistics}
    return pairing_sign(S, perm)
end

function wick_prefactor(::Type{C}, order::Int) where {C<:Number}
    exact = convert(ComplexRationals, -im * im^order) / factorial(order)
    return convert(C, exact)
end
wick_prefactor(::Type{C}, ::Val{O}) where {C<:Number,O} = wick_prefactor(C, Int(O))

@inline _fields_per_vertex(L::AbstractSingleInteraction) =
    length(first(L.lagrangian.arguments))
function _uniform_vertex_arity(L::AbstractSingleInteraction)::Int
    valences = unique(length(term) for term in L.lagrangian.arguments)
    length(valences) == 1 || throw(
        ArgumentError(
            "mixed-arity interaction requires explicit edge count; found vertex arities $valences",
        ),
    )
    return only(valences)
end
@inline function _valid_propagator_edges(
    L::AbstractSingleInteraction, order::Int, edges::Int
)
    return _fields_per_vertex(L) * order + 2 == 2 * edges
end
@inline function _valid_propagator_edges(
    L::AbstractSingleInteraction, ::Val{O}, ::Val{E}
) where {O,E}
    return _valid_propagator_edges(L, Int(O), Int(E))
end

function _infer_propagator_edges(L::AbstractSingleInteraction, order::Int)::Int
    order > 0 || throw(ArgumentError("perturbation order must be positive, got $order"))
    arity = _uniform_vertex_arity(L)
    total = arity * order + 2
    iseven(total) || throw(
        ArgumentError(
            "order $order with vertex arity $arity cannot form a two-point function (odd half-edge count $total)",
        ),
    )
    return total ÷ 2
end

function _infer_twopi_edges(L::AbstractSingleInteraction, order::Int)::Int
    order > 0 || throw(ArgumentError("perturbation order must be positive, got $order"))
    arity = _uniform_vertex_arity(L)
    total = arity * order
    iseven(total) || throw(
        ArgumentError(
            "order $order with vertex arity $arity cannot form a closed 2PI vacuum diagram (odd half-edge count $total)",
        ),
    )
    return total ÷ 2
end

"""
    prepare_args(args, E::Int)

Split a canonical field product into `E` unbarred fields and the reversed sequence of
`E` barred fields. Wick permutations act on indices of that reversed partner sequence.
This ordering is the parity reference used by statistics-dependent `pairing_sign` methods.
"""
function prepare_args(args::Vector{Field{S}}, E::Int) where {S<:Statistics}
    @assert length(args) == 2E "Number of fields must be twice the pairing size"
    destroys = args[1:E]
    creates = reverse(args[(E + 1):end])
    return destroys, creates
end
function prepare_args(args::Vector{Field{S}}, ::Val{E}) where {S<:Statistics,E}
    return prepare_args(args, Int(E))
end

@inline function wick_contraction_isless(a::Contraction{S}, b::Contraction{S}) where {S}
    isequal(a.out, b.out) || return isless(a.out, b.out)
    return isless(a.in, b.in)
end

function sorted_wick_key(contractions::Vector{Contraction{S}}) where {S<:Statistics}
    key = copy(contractions)
    sort!(key; lt=wick_contraction_isless)
    return key
end
function sorted_wick_key(
    contractions::Vector{Contraction{S}}, ::Val{E}
) where {S<:Statistics,E}
    return sorted_wick_key(contractions)
end

"""
Build the locally admissible partners for each destroying field.

Family/index compatibility, orientation, physicality, QQ exclusion, and regularisation are
pair-local constraints. Applying them once here avoids constructing all `E!` permutations
only to reject almost all of them later.
"""
function wick_candidates(
    destroys::Vector{Field{S}},
    creates::Vector{Field{S}},
    E::Int;
    regularise=true,
    _set_reg_to_zero=false,
    skip_external_pair=false,
)::Vector{Vector{Tuple{Int,Contraction{S}}}} where {S<:Statistics}
    rows = Vector{Vector{Tuple{Int,Contraction{S}}}}(undef, E)
    for k in 1:E
        candidates = Tuple{Int,Contraction{S}}[]
        for l in 1:E
            skip_external_pair && k == 1 && l == 1 && continue

            potential = Contraction(destroys[k], creates[l])
            contraction_filter(potential) || continue
            regularise && !regular(potential) && continue

            if regularise
                different_position = !allequal(position.(potential))
                if _set_reg_to_zero && (different_position || is_keldysh(potential))
                    potential = map(set_reg_to_zero, potential)
                end
            end
            push!(candidates, (l, potential))
        end
        rows[k] = candidates
    end
    return rows
end
function wick_candidates(
    destroys::Vector{Field{S}}, creates::Vector{Field{S}}, ::Val{E}; kwargs...
) where {S<:Statistics,E}
    return wick_candidates(destroys, creates, Int(E); kwargs...)
end

function _foreach_wick_matching!(
    f::F,
    candidates::Vector{Vector{Tuple{Int,C}}},
    contractions::Vector{C},
    permutation::Vector{Int},
    used::Vector{Bool},
    k::Int,
) where {F,C<:Contraction}
    if k > length(candidates)
        f(contractions, permutation)
        return nothing
    end

    for (l, contraction) in candidates[k]
        used[l] && continue
        used[l] = true
        contractions[k] = contraction
        permutation[k] = l
        _foreach_wick_matching!(f, candidates, contractions, permutation, used, k + 1)
        used[l] = false
    end
    return nothing
end

function foreach_wick_matching(
    f::F, candidates::Vector{Vector{Tuple{Int,C}}}, E::Int
) where {F,C<:Contraction}
    contractions = Vector{C}(undef, E)
    permutation = Vector{Int}(undef, E)
    used = fill(false, E)
    _foreach_wick_matching!(f, candidates, contractions, permutation, used, 1)
    return nothing
end
function foreach_wick_matching(
    f::F, candidates::Vector{Vector{Tuple{Int,C}}}, ::Val{E}
) where {F,C<:Contraction,E}
    return foreach_wick_matching(f, candidates, Int(E))
end

function wick_matching_key_u128(
    contractions::Vector{C}, candidates::Vector{Vector{Tuple{Int,C}}}, E::Int
)::UInt128 where {C<:Contraction}
    key = UInt128(0)
    @inbounds for k in 1:E
        idx = findfirst(candidates[k]) do candidate
            return isequal(candidate[2], contractions[k])
        end
        isnothing(idx) &&
            error("Wick matching contraction is not present in its candidate row")
        key |= UInt128(UInt8(idx)) << (8 * (k - 1))
    end
    return key
end

function contractions_from_matching_key(
    key::UInt128,
    candidates::Vector{Vector{Tuple{Int,Contraction{S}}}},
    ::Type{Contraction{S}},
    E::Int,
) where {S<:Statistics}
    contractions = Vector{Contraction{S}}(undef, E)
    @inbounds for k in 1:E
        idx = Int((key >> (8 * (k - 1))) & UInt128(0xff))
        contractions[k] = candidates[k][idx][2]
    end
    return contractions
end

function _foreach_wick_matching_weights_u128(
    f::F,
    candidates::Vector{Vector{Tuple{Int,Contraction{S}}}},
    destroys::Vector{Field{S}},
    E::Int,
) where {F,S<:Statistics}
    matching_weights = Dict{UInt128,Int}()
    foreach_wick_matching(candidates, E) do contractions, permutation
        key = wick_matching_key_u128(contractions, candidates, E)
        weight = Int(pairing_sign(S, destroys, permutation))
        matching_weights[key] = get(matching_weights, key, 0) + weight
        return nothing
    end
    for (key, weight) in matching_weights
        iszero(weight) && continue
        contractions = contractions_from_matching_key(key, candidates, Contraction{S}, E)
        f(contractions, weight)
    end
    return nothing
end

function _foreach_wick_matching_weights_vec(
    f::F,
    candidates::Vector{Vector{Tuple{Int,Contraction{S}}}},
    destroys::Vector{Field{S}},
    E::Int,
) where {F,S<:Statistics}
    matching_weights = Dict{Vector{UInt8},Int}()
    foreach_wick_matching(candidates, E) do contractions, permutation
        key = wick_matching_key(contractions, candidates, E)
        weight = Int(pairing_sign(S, destroys, permutation))
        matching_weights[key] = get(matching_weights, key, 0) + weight
        return nothing
    end
    for (key, weight) in matching_weights
        iszero(weight) && continue
        contractions = contractions_from_matching_key(key, candidates, Contraction{S})
        f(contractions, weight)
    end
    return nothing
end

function _foreach_wick_matching_weights(
    f::F,
    candidates::Vector{Vector{Tuple{Int,Contraction{S}}}},
    destroys::Vector{Field{S}},
    E::Int,
) where {F,S<:Statistics}
    if E <= 16
        return _foreach_wick_matching_weights_u128(f, candidates, destroys, E)
    end
    return _foreach_wick_matching_weights_vec(f, candidates, destroys, E)
end

function wick_matching_key(
    contractions::Vector{C}, candidates::Vector{Vector{Tuple{Int,C}}}, E::Int
)::Vector{UInt8} where {C<:Contraction}
    key = Vector{UInt8}(undef, E)
    @inbounds for k in 1:E
        idx = findfirst(candidates[k]) do candidate
            return isequal(candidate[2], contractions[k])
        end
        isnothing(idx) &&
            error("Wick matching contraction is not present in its candidate row")
        key[k] = UInt8(idx)
    end
    return key
end
function wick_matching_key(
    contractions::Vector{C}, candidates::Vector{Vector{Tuple{Int,C}}}, ::Val{E}
) where {C<:Contraction,E}
    return wick_matching_key(contractions, candidates, Int(E))
end

function contractions_from_matching_key(
    key::Vector{UInt8},
    candidates::Vector{Vector{Tuple{Int,Contraction{S}}}},
    ::Type{Contraction{S}},
) where {S<:Statistics}
    E = length(key)
    contractions = Vector{Contraction{S}}(undef, E)
    @inbounds for k in 1:E
        contractions[k] = candidates[k][Int(key[k])][2]
    end
    return contractions
end

function _wick_contraction(
    args_nc::Vector{Field{S}}, E::Int; regularise=true, _set_reg_to_zero=false
)::Vector{WickPairing{S}} where {S<:Statistics}
    if any(is_self_conjugate, args_nc)
        return _general_wick_contraction(args_nc, E; regularise, _set_reg_to_zero)
    end
    destroys, creates = prepare_args(args_nc, E)
    ps = map(position, args_nc)
    skip = has_in(ps) && has_out(ps)
    candidates = wick_candidates(
        destroys, creates, E; regularise, _set_reg_to_zero, skip_external_pair=skip
    )

    wick_pairings = WickPairing{S}[]
    foreach_wick_matching(candidates, E) do contractions, permutation
        passes_wick_filters(contractions) || return nothing

        canonical = canonicalize(contractions)
        push!(
            wick_pairings, WickPairing{S}(canonical, pairing_sign(S, destroys, permutation))
        )
        return nothing
    end
    return wick_pairings
end
function _wick_contraction(
    args_nc::Vector{Field{S}}, ::Val{E}; kwargs...
) where {S<:Statistics,E}
    return _wick_contraction(args_nc, Int(E); kwargs...)
end

"""
Generate final physical Wick-pairing representatives together with their static legacy topology.

Matching permutations are first merged by a compact exact raw-contraction signature, including the
statistics-dependent signed multiplicity. The signature indexes the precomputed candidate rows and
therefore avoids storing full fixed contraction tuples as dictionary keys. Connectivity, causal
filtering, optional advanced-to-retarded simplification, and color-aware physical canonicalization
are then paid once per unique raw pairing. Legacy uncolored topology is computed once per final
physical diagram.
"""
function _wick_contraction_grouped(
    args_nc::Vector{Field{S}},
    E::Int;
    regularise=true,
    _set_reg_to_zero=false,
    simplify=false,
)::Vector{Tuple{WickPairing{S},Vector{Int},Int}} where {S<:Statistics}
    if any(is_self_conjugate, args_nc)
        return _general_wick_contraction_grouped(
            args_nc, E; regularise, _set_reg_to_zero, simplify
        )
    end
    destroys, creates = prepare_args(args_nc, E)
    ps = map(position, args_nc)
    skip = has_in(ps) && has_out(ps)
    candidates = wick_candidates(
        destroys, creates, E; regularise, _set_reg_to_zero, skip_external_pair=skip
    )

    canonical_weights = Dict{Vector{Contraction{S}},Int}()
    _foreach_wick_matching_weights(candidates, destroys, E) do contractions, weight
        passes_wick_filters(contractions) || return nothing

        final_contractions, simplification_sign = if simplify
            advanced_to_retarded(contractions, 1)
        else
            contractions, 1
        end
        iszero(simplification_sign) && return nothing
        canonical = canonicalize(final_contractions)
        canonical_key = sorted_wick_key(canonical)
        final_weight = weight * Int(simplification_sign)
        canonical_weights[canonical_key] =
            get(canonical_weights, canonical_key, 0) + final_weight
        return nothing
    end

    wick_pairings = Tuple{WickPairing{S},Vector{Int},Int}[]
    sizehint!(wick_pairings, length(canonical_weights))
    for (canonical, weight) in canonical_weights
        iszero(weight) && continue
        topology = topology_signature(canonical)
        pairing = WickPairing{S}(canonical, Int8(sign(weight)))
        push!(wick_pairings, (pairing, topology, abs(weight)))
    end
    return wick_pairings
end
function _wick_contraction(
    args_nc::Vector{Field{S}}, ::Val{E}, ::Val{E2}; kwargs...
) where {S<:Statistics,E,E2}
    return _wick_contraction_grouped(args_nc, Int(E); kwargs...)
end

#################################
# General (Self-Conjugate & Anomalous) Perfect-Matching Wick Engine
#################################

@inline _general_pairing_sign(::Type{Boson}, ::Vector{Field{Boson}}, ::Vector{Int})::Int8 =
    Int8(1)

function _general_pairing_sign(
    ::Type{S}, args_nc::Vector{Field{S}}, seq::Vector{Int}
)::Int8 where {S<:Statistics}
    sign = Int8(1)
    n = length(seq)
    @inbounds for a in 1:(n - 1)
        ia = seq[a]
        is_fermionic(args_nc[ia]) || continue
        for b in (a + 1):n
            ib = seq[b]
            is_fermionic(args_nc[ib]) || continue
            ia > ib && (sign = -sign)
        end
    end
    return sign
end

function _orient_general_pair(
    a::Field{S}, b::Field{S}, i::Int, j::Int
)::Tuple{Contraction{S},Int,Int} where {S<:Statistics}
    if !is_self_conjugate(a) && orientation(a) !== orientation(b)
        return is_unbarred(a) ? (Contraction(a, b), i, j) : (Contraction(b, a), j, i)
    end
    if is_out(a) || is_in(b)
        return Contraction(a, b), i, j
    elseif is_out(b) || is_in(a)
        return Contraction(b, a), j, i
    elseif is_bosonic(a)
        if keldysh_index(a) === Quantum && keldysh_index(b) === Classical
            return Contraction(b, a), j, i
        end
        return Contraction(a, b), i, j
    elseif is_self_conjugate(a) || is_unbarred(a)
        # Majorana and complex fermionic anomalous F = ⟨ψ ψ⟩ use (One, Two)=R, (Two, One)=A.
        if keldysh_index(a) === Two && keldysh_index(b) === One
            return Contraction(b, a), j, i
        end
        return Contraction(a, b), i, j
    else
        # Complex fermionic conjugate anomalous F̄ = ⟨bar(ψ) bar(ψ)⟩ uses (Two, One)=R, (One, Two)=A.
        if keldysh_index(a) === One && keldysh_index(b) === Two
            return Contraction(b, a), j, i
        end
        return Contraction(a, b), i, j
    end
end

function _general_wick_partners(
    args_nc::Vector{Field{S}};
    physical::Bool,
    anomalous::Bool,
    regularise::Bool=true,
    _set_reg_to_zero::Bool=false,
    skip_external_pair::Bool=false,
)::Vector{Vector{Tuple{Int,Contraction{S},Int,Int}}} where {S<:Statistics}
    n = length(args_nc)
    partners = [Tuple{Int,Contraction{S},Int,Int}[] for _ in 1:n]
    @inbounds for i in 1:(n - 1)
        ai = args_nc[i]
        for j in (i + 1):n
            aj = args_nc[j]
            same_field_family(ai, aj) || continue
            if !anomalous && !is_self_conjugate(ai)
                orientation(ai) === orientation(aj) && continue
            end
            potential, out_idx, in_idx = _orient_general_pair(ai, aj, i, j)
            if skip_external_pair && is_out(potential.out) && is_in(potential.in)
                continue
            end
            if physical
                contraction_filter(potential) || continue
                regularise && !regular(potential) && continue
                if regularise && _set_reg_to_zero
                    different_position = !allequal(position.(potential))
                    if different_position || is_keldysh(potential)
                        potential = map(set_reg_to_zero, potential)
                    end
                end
            else
                is_physical_propagator(potential) || continue
            end
            push!(partners[i], (j, potential, out_idx, in_idx))
        end
    end
    return partners
end

function _foreach_general_matching!(
    f::F,
    partners::Vector{Vector{Tuple{Int,Contraction{S},Int,Int}}},
    args_nc::Vector{Field{S}},
    contractions::Vector{Contraction{S}},
    seq::Vector{Int},
    used::Vector{Bool},
    depth::Int,
    E::Int,
    start_i::Int,
) where {F,S<:Statistics}
    if depth > E
        f(contractions, _general_pairing_sign(S, args_nc, seq))
        return nothing
    end

    i = start_i
    n = length(used)
    @inbounds while i <= n && used[i]
        i += 1
    end
    i > n && return nothing

    used[i] = true
    @inbounds for (j, contraction, out_idx, in_idx) in partners[i]
        used[j] && continue
        used[j] = true
        contractions[depth] = contraction
        seq[2 * depth - 1] = out_idx
        seq[2 * depth] = in_idx
        _foreach_general_matching!(
            f, partners, args_nc, contractions, seq, used, depth + 1, E, i + 1
        )
        used[j] = false
    end
    used[i] = false
    return nothing
end

function foreach_general_matching(
    f::F,
    partners::Vector{Vector{Tuple{Int,Contraction{S},Int,Int}}},
    args_nc::Vector{Field{S}},
    E::Int,
) where {F,S<:Statistics}
    length(args_nc) == 2E || return nothing
    contractions = Vector{Contraction{S}}(undef, E)
    seq = Vector{Int}(undef, 2E)
    used = fill(false, 2E)
    _foreach_general_matching!(f, partners, args_nc, contractions, seq, used, 1, E, 1)
    return nothing
end
function foreach_general_matching(
    f::F,
    partners::Vector{Vector{Tuple{Int,Contraction{S},Int,Int}}},
    args_nc::Vector{Field{S}},
    ::Val{E},
) where {F,S<:Statistics,E}
    return foreach_general_matching(f, partners, args_nc, Int(E))
end

function _general_wick_contraction(
    args_nc::Vector{Field{S}}, E::Int; regularise=true, _set_reg_to_zero=false
)::Vector{WickPairing{S}} where {S<:Statistics}
    ps = map(position, args_nc)
    skip = has_in(ps) && has_out(ps)
    partners = _general_wick_partners(
        args_nc;
        physical=true,
        anomalous=false,
        regularise,
        _set_reg_to_zero,
        skip_external_pair=skip,
    )

    wick_pairings = WickPairing{S}[]
    foreach_general_matching(partners, args_nc, E) do contractions, sign
        passes_wick_filters(contractions) || return nothing
        canonical = canonicalize(contractions)
        endpoint_sign = _canonicalize_symmetric_endpoints!(canonical)
        push!(wick_pairings, WickPairing{S}(canonical, sign * endpoint_sign))
        return nothing
    end
    return wick_pairings
end

function _general_wick_contraction_grouped(
    args_nc::Vector{Field{S}},
    E::Int;
    regularise=true,
    _set_reg_to_zero=false,
    simplify=false,
)::Vector{Tuple{WickPairing{S},Vector{Int},Int}} where {S<:Statistics}
    ps = map(position, args_nc)
    skip = has_in(ps) && has_out(ps)
    partners = _general_wick_partners(
        args_nc;
        physical=true,
        anomalous=false,
        regularise,
        _set_reg_to_zero,
        skip_external_pair=skip,
    )

    canonical_weights = Dict{Vector{Contraction{S}},Int}()
    foreach_general_matching(partners, args_nc, E) do contractions, sign
        passes_wick_filters(contractions) || return nothing
        final_contractions, simplification_sign = if simplify
            advanced_to_retarded(contractions, 1)
        else
            contractions, 1
        end
        iszero(simplification_sign) && return nothing
        canonical = canonicalize(final_contractions)
        endpoint_sign = _canonicalize_symmetric_endpoints!(canonical)
        canonical_key = sorted_wick_key(canonical)
        final_weight = Int(sign) * Int(simplification_sign) * Int(endpoint_sign)
        canonical_weights[canonical_key] =
            get(canonical_weights, canonical_key, 0) + final_weight
        return nothing
    end

    wick_pairings = Tuple{WickPairing{S},Vector{Int},Int}[]
    sizehint!(wick_pairings, length(canonical_weights))
    for (canonical, weight) in canonical_weights
        iszero(weight) && continue
        topology = topology_signature(canonical)
        pairing = WickPairing{S}(canonical, Int8(sign(weight)))
        push!(wick_pairings, (pairing, topology, abs(weight)))
    end
    return wick_pairings
end
