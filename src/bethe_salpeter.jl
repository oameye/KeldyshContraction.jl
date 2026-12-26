##########################################
#    2PI Bethe-Salpeter four-point kernel
##########################################

"""
$(DocStringExtensions.TYPEDEF)

Single canonical four-point two-particle-irreducible Bethe-Salpeter kernel diagram obtained by
cutting two propagator lines of a [`TwoPIEffectiveAction`](@ref) (or one internal propagator
line of a 2PI self-energy).

`attachments` stores the canonical bulk attachment vertices `(out1, in1, out2, in2)` of the
two cut lines, and `keldysh` stores `(row1, col1, row2, col2)` corresponding to
``\\Lambda^{(a,b)}_{r_1 c_1; r_2 c_2} = \\delta \\Sigma^{(a)}_{r_1 c_1} / \\delta G^{(b)}_{c_2 r_2}``.

# Fields
$(DocStringExtensions.FIELDS)
"""
struct BetheSalpeterDiagram{S<:Statistics,E,E2}
    "Canonical remaining internal propagator contractions."
    contractions::FixedVector{E,Contraction{S}}
    "Canonical bulk attachment vertices `(out1, in1, out2, in2)` of the two cut lines."
    attachments::NTuple{4,Position}
    "Keldysh indices `(row1, col1, row2, col2)` of the differentiated self-energy and propagator."
    keldysh::NTuple{4,KeldyshIndex.T}
    "Uncolored undirected bulk multigraph topology signature."
    topology::FixedVector{E2,Int}
end

function Base.isequal(
    a::BetheSalpeterDiagram{S,E,E2}, b::BetheSalpeterDiagram{S,E,E2}
) where {S,E,E2}
    return a.keldysh === b.keldysh &&
           a.attachments == b.attachments &&
           isequal(a.contractions, b.contractions)
end
function Base.:(==)(
    a::BetheSalpeterDiagram{S,E,E2}, b::BetheSalpeterDiagram{S,E,E2}
) where {S,E,E2}
    return isequal(a, b)
end
function Base.hash(d::BetheSalpeterDiagram, h::UInt)
    return hash(
        BetheSalpeterDiagram, hash(d.keldysh, hash(d.attachments, hash(d.contractions, h)))
    )
end

contractions(d::BetheSalpeterDiagram) = d.contractions
topology(d::BetheSalpeterDiagram) = d.topology

"""
$(DocStringExtensions.TYPEDEF)

Fixed-order 2PI Bethe-Salpeter four-point irreducible kernel

```math
\\Lambda^{(a,b)}_{r_1 c_1; r_2 c_2}(x_1, x_1'; x_2, x_2')
= \\frac{\\delta \\Sigma^{(a)}_{r_1 c_1}(x_1, x_1')}{\\delta G^{(b)}_{c_2 r_2}(x_2', x_2)}
= \\eta_a \\frac{\\delta^2 \\Gamma_2}{\\delta G^{(b)}_{c_2 r_2}(x_2', x_2)\\, \\delta G^{(a)}_{c_1 r_1}(x_1', x_1)},
```

where ``\\eta_a = +i`` for a bosonic first target family `a` and ``\\eta_a = -i`` for a
fermionic first target family `a` (matching [`twopi_self_energy`](@ref)).

# Fields
$(DocStringExtensions.FIELDS)
"""
struct BetheSalpeterKernel{C<:Number,S<:Statistics,O,E,E2}
    "Canonical 4-point kernel diagrams mapped to their exact coefficients."
    diagrams::Dict{BetheSalpeterDiagram{S,E,E2},C}
    "Canonical perturbation-parameter monomial."
    parameter::ParameterMonomial
    "First differentiated field family (self-energy target `a`)."
    target1::FieldFamily{S}
    "Second differentiated field family (propagator target `b`)."
    target2::FieldFamily{S}
    "Whether the kernel has been projected onto the physical Keldysh propagator manifold."
    is_physical::Bool
end

order(::BetheSalpeterKernel{C,S,O}) where {C,S,O} = O
statistics(::BetheSalpeterKernel{C,S}) where {C,S} = S
parameters(Λ::BetheSalpeterKernel) = Λ.parameter

"""Return the pair `(target1, target2)` of differentiated field families of a Bethe-Salpeter kernel."""
target_families(Λ::BetheSalpeterKernel) = (Λ.target1, Λ.target2)

Base.length(Λ::BetheSalpeterKernel) = length(Λ.diagrams)
Base.isempty(Λ::BetheSalpeterKernel) = isempty(Λ.diagrams)
Base.iszero(Λ::BetheSalpeterKernel) = isempty(Λ.diagrams)
Base.iterate(Λ::BetheSalpeterKernel) = iterate(Λ.diagrams)
Base.iterate(Λ::BetheSalpeterKernel, state) = iterate(Λ.diagrams, state)

function Base.isequal(
    a::BetheSalpeterKernel{C,S,O,E,E2}, b::BetheSalpeterKernel{C,S,O,E,E2}
) where {C,S,O,E,E2}
    return a.is_physical === b.is_physical &&
           isequal(a.target1, b.target1) &&
           isequal(a.target2, b.target2) &&
           isequal(a.parameter, b.parameter) &&
           isequal(a.diagrams, b.diagrams)
end
function Base.:(==)(
    a::BetheSalpeterKernel{C,S,O,E,E2}, b::BetheSalpeterKernel{C,S,O,E,E2}
) where {C,S,O,E,E2}
    return isequal(a, b)
end
function Base.hash(Λ::BetheSalpeterKernel, h::UInt)
    return hash(
        BetheSalpeterKernel,
        hash(
            Λ.is_physical,
            hash(Λ.target2, hash(Λ.target1, hash(Λ.parameter, hash(Λ.diagrams, h)))),
        ),
    )
end

"""Return a copy of the exact canonical diagram dictionary of a [`BetheSalpeterKernel`](@ref)."""
bethe_salpeter_terms(Λ::BetheSalpeterKernel) = copy(Λ.diagrams)

"""
    bethe_salpeter_component(Λ::BetheSalpeterKernel, keldysh::NTuple{4,KeldyshIndex.T})

Return the sub-[`BetheSalpeterKernel`](@ref) containing only diagrams matching the four
Keldysh indices `(row1, col1, row2, col2)`.
"""
function bethe_salpeter_component(
    Λ::BetheSalpeterKernel{C,S,O,E,E2}, keldysh::NTuple{4,KeldyshIndex.T}
) where {C<:Number,S<:Statistics,O,E,E2}
    filtered = Dict{BetheSalpeterDiagram{S,E,E2},C}()
    for (diagram, coeff) in Λ.diagrams
        if diagram.keldysh === keldysh
            filtered[diagram] = coeff
        end
    end
    return BetheSalpeterKernel{C,S,O,E,E2}(
        filtered, Λ.parameter, Λ.target1, Λ.target2, Λ.is_physical
    )
end

function topologies(
    Λ::BetheSalpeterKernel{C,S,O,E,E2}
) where {C<:Number,S<:Statistics,O,E,E2}
    terms_list = collect(keys(Λ.diagrams))
    result = Dict{FixedVector{E2,Int},Vector{BetheSalpeterDiagram{S,E,E2}}}()
    isempty(terms_list) && return result
    if E2 == 0
        result[FixedVector{0,Int}(Int[])] = terms_list
        return result
    end
    diagram_topologies = FixedVector{E2,Int}[d.topology for d in terms_list]
    unique_topos = unique(diagram_topologies)
    for topo in unique_topos
        matched = BetheSalpeterDiagram{S,E,E2}[]
        for (d, t) in zip(terms_list, diagram_topologies)
            if all(j -> t[j] == topo[j], 1:E2)
                push!(matched, d)
            end
        end
        result[topo] = matched
    end
    return result
end

function Base.show(io::IO, Λ::BetheSalpeterKernel{C,S,O,E,E2}) where {C,S,O,E,E2}
    return print(
        io,
        "BetheSalpeterKernel{",
        S,
        ", order=",
        O,
        ", internal_edges=",
        E,
        ", physical=",
        Λ.is_physical,
        "}(",
        length(Λ),
        " diagrams, parameter=",
        Λ.parameter,
        ")",
    )
end

function Base.show(
    io::IO, ::MIME"text/plain", Λ::BetheSalpeterKernel{C,S,O,E,E2}
) where {C,S,O,E,E2}
    println(
        io,
        "BetheSalpeterKernel{",
        S,
        "} (order=",
        O,
        ", internal_edges=",
        E,
        ", physical=",
        Λ.is_physical,
        ", parameter=",
        Λ.parameter,
        "):",
    )
    if isempty(Λ)
        print(io, "  0 diagrams")
        return nothing
    end
    n = length(Λ)
    print(io, "  ", n, n == 1 ? " diagram" : " diagrams")
    print(io, " across ", length(topologies(Λ)), " bulk topologies")
    return nothing
end

##########################################
#  Target promotion & physical projection
##########################################

_promote_bs_target(::Type{Boson}, target::FieldFamily{Boson}) = target
_promote_bs_target(::Type{Fermion}, target::FieldFamily{Fermion}) = target
_promote_bs_target(::Type{Mixed}, target::FieldFamily) = promote_family(Mixed, target)

@inline function _is_bosonic_family(::Type{Boson}, ::FieldFamily{Boson})::Bool
    return true
end
@inline function _is_bosonic_family(::Type{Fermion}, ::FieldFamily{Fermion})::Bool
    return false
end
@inline function _is_bosonic_family(::Type{Mixed}, family::FieldFamily{Mixed})::Bool
    return is_bosonic(family)
end

@inline function _bs_se_component_is_physical(
    ::Type{S}, target1::FieldFamily{S}, row1::KeldyshIndex.T, col1::KeldyshIndex.T
)::Bool where {S<:Statistics}
    if _is_bosonic_family(S, target1)
        return !(row1 === Classical && col1 === Classical)
    elseif is_self_conjugate(target1)
        return !(row1 === One && col1 === One)
    else
        return !(row1 === Two && col1 === One)
    end
end

@inline function _bs_prop_cut_is_physical(
    ::Type{S}, target2::FieldFamily{S}, row2::KeldyshIndex.T, col2::KeldyshIndex.T
)::Bool where {S<:Statistics}
    # Remember: row2 = keldysh_index(cut2.in), col2 = keldysh_index(cut2.out),
    # so the cut propagator is G_{col2, row2}.
    if _is_bosonic_family(S, target2)
        return !(col2 === Quantum && row2 === Quantum)
    elseif is_self_conjugate(target2)
        return !(col2 === Two && row2 === Two)
    else
        return !(col2 === Two && row2 === One)
    end
end

"""
    physical_bethe_salpeter_kernel(Λ::BetheSalpeterKernel)

Restrict a formal 2PI [`BetheSalpeterKernel`](@ref) to the physical Keldysh propagator
manifold: structural-zero self-energy components, structural-zero cut propagators, internal
quantum-quantum (or fermionic `(Two, One)` / Majorana `(Two, Two)`) propagators, and causal
zero loops are removed.
"""
function physical_bethe_salpeter_kernel(
    Λ::BetheSalpeterKernel{C,S,O,E,E2}
) where {C<:Number,S<:Statistics,O,E,E2}
    filtered = Dict{BetheSalpeterDiagram{S,E,E2},C}()
    for (diagram, coeff) in Λ.diagrams
        row1, col1, row2, col2 = diagram.keldysh
        _bs_se_component_is_physical(S, Λ.target1, row1, col1) || continue
        _bs_prop_cut_is_physical(S, Λ.target2, row2, col2) || continue
        if E > 0
            _twopi_nambu_internal_is_physical(diagram.contractions) || continue
        end
        filtered[diagram] = coeff
    end
    return BetheSalpeterKernel{C,S,O,E,E2}(
        filtered, Λ.parameter, Λ.target1, Λ.target2, true
    )
end

##########################################
#  Construction from TwoPIEffectiveAction
##########################################

@inline function _bs_is_symmetric_line(cut::Contraction)::Bool
    return _twopi_contraction_kind(cut) !== :normal
end

@inline function _bs_swap_sign(cut::Contraction)::Int8
    return is_bosonic(cut.out) ? Int8(1) : Int8(-1)
end

@inline function _bs_cut_endpoints(cut::Contraction)::Tuple{Position,Position}
    if is_self_conjugate(cut.out)
        return (position(cut.in), position(cut.out))
    end
    return (position(cut.out), position(cut.in))
end

function _canonical_bs_diagram_with_sign(
    rem::Vector{Contraction{S}},
    ext_positions::Vector{Position},
    keldysh::NTuple{4,KeldyshIndex.T},
    ::Val{O},
    ::Val{ER},
    ::Val{E2},
)::Tuple{BetheSalpeterDiagram{S,ER,E2},Int8} where {S<:Statistics,O,ER,E2}
    canon_ext, canon_rem, _ = _canonicalize_open_graph(ext_positions, rem, Val(O))
    endpoint_sign = _canonicalize_symmetric_endpoints!(canon_rem)
    sort!(canon_rem; lt=wick_contraction_isless)
    fixed_rem = _fixed_vector(canon_rem, Val(ER))
    topo = _safe_topology_signature(canon_rem, Val(O), Val(E2))
    attachments = (canon_ext[1], canon_ext[2], canon_ext[3], canon_ext[4])
    return BetheSalpeterDiagram{S,ER,E2}(fixed_rem, attachments, keldysh, topo),
    endpoint_sign
end

function _canonical_bs_diagram(
    rem::Vector{Contraction{S}},
    ext_positions::Vector{Position},
    keldysh::NTuple{4,KeldyshIndex.T},
    ::Val{O},
    ::Val{ER},
    ::Val{E2},
) where {S<:Statistics,O,ER,E2}
    return first(
        _canonical_bs_diagram_with_sign(
            rem, ext_positions, keldysh, Val(O), Val(ER), Val(E2)
        ),
    )
end

function _accumulate_bs_diagram!(
    diagrams::Dict{BetheSalpeterDiagram{S,ER,E2},C},
    rem::Vector{Contraction{S}},
    out1::Position,
    in1::Position,
    row1::KeldyshIndex.T,
    col1::KeldyshIndex.T,
    cut2::Contraction{S},
    weight::C,
    ::Val{O},
    ::Val{ER},
    ::Val{E2},
) where {C<:Number,S<:Statistics,O,ER,E2}
    out2, in2 = _bs_cut_endpoints(cut2)
    ext_positions = Position[out1, in1, out2, in2]
    keldysh = (row1, col1, keldysh_index(cut2.in), keldysh_index(cut2.out))
    bs_diag, endpoint_sign = _canonical_bs_diagram_with_sign(
        rem, ext_positions, keldysh, Val(O), Val(ER), Val(E2)
    )
    contribution = _simplify(weight * Int(endpoint_sign))
    combined = _simplify(get(diagrams, bs_diag, zero(C)) + contribution)
    if iszero(combined)
        delete!(diagrams, bs_diag)
    else
        diagrams[bs_diag] = combined
    end
    return nothing
end

function _accumulate_bs_cut2!(
    diagrams::Dict{BetheSalpeterDiagram{S,ER,E2},C},
    rem::Vector{Contraction{S}},
    out1::Position,
    in1::Position,
    row1::KeldyshIndex.T,
    col1::KeldyshIndex.T,
    cut2::Contraction{S},
    weight::C,
    ::Val{O},
    ::Val{ER},
    ::Val{E2},
) where {C<:Number,S<:Statistics,O,ER,E2}
    _accumulate_bs_diagram!(
        diagrams, rem, out1, in1, row1, col1, cut2, weight, Val(O), Val(ER), Val(E2)
    )
    if _bs_is_symmetric_line(cut2)
        rev_cut2 = Contraction(cut2.in, cut2.out)
        rev_weight = _simplify(weight * Int(_bs_swap_sign(cut2)))
        _accumulate_bs_diagram!(
            diagrams,
            rem,
            out1,
            in1,
            row1,
            col1,
            rev_cut2,
            rev_weight,
            Val(O),
            Val(ER),
            Val(E2),
        )
    end
    return nothing
end

"""
    bethe_salpeter_kernel(Γ₂::TwoPIEffectiveAction, target1::FieldFamily, target2::FieldFamily;
        physical=false)

Compute the 2PI four-point irreducible Bethe-Salpeter kernel

```math
\\Lambda^{(a,b)}_{r_1 c_1; r_2 c_2}
= \\eta_a \\frac{\\delta^2 \\Gamma_2}{\\delta G^{(b)}_{c_2 r_2}\\, \\delta G^{(a)}_{c_1 r_1}}
```

by cutting every ordered pair of distinct internal propagator lines `(i, j)` of `Γ₂` matching
`(target1, target2)`. The four open endpoints remain distinguished during canonicalization so
all distinct exchange and ladder channels are preserved with exact symmetry factors. Self-conjugate
and anomalous propagator lines are cut in both endpoint orientations with the statistics exchange
sign (`+1` for bosons, `-1` for fermions), matching [`twopi_self_energy`](@ref) and
[`nambu_twopi_self_energy`](@ref).

When `physical=false` (the default), formal full-propagator components are retained. Set
`physical=true` or call [`physical_bethe_salpeter_kernel`](@ref) to project onto the physical
Keldysh manifold.
"""
function bethe_salpeter_kernel(
    Γ::TwoPIEffectiveAction{C,S,O,E,E2},
    target1::FieldFamily,
    target2::FieldFamily;
    physical::Bool=false,
) where {C<:Number,S<:Statistics,O,E,E2}
    E >= 2 || throw(
        ArgumentError(
            "2PI Bethe-Salpeter kernel requires at least 2 vacuum propagator lines"
        ),
    )
    t1 = _promote_bs_target(S, target1)
    t2 = _promote_bs_target(S, target2)
    fams = field_families(Γ)
    (t1 in fams && t2 in fams) ||
        throw(ArgumentError("target field family is absent from the 2PI effective action"))

    derivative_factor = _nambu_derivative_factor(t1, C)
    ER = E - 2
    diagrams = Dict{BetheSalpeterDiagram{S,ER,E2},C}()

    for (vacuum, coeff) in Γ
        cs = twopi_contractions(vacuum)
        for i in eachindex(cs)
            cut1 = cs[i]
            isequal(field_family(cut1.out), t1) || continue
            base_weight = _simplify(derivative_factor * coeff)
            sym1 = _bs_is_symmetric_line(cut1)
            for j in eachindex(cs)
                j == i && continue
                cut2 = cs[j]
                isequal(field_family(cut2.out), t2) || continue

                rem = Contraction{S}[]
                sizehint!(rem, ER)
                for k in eachindex(cs)
                    (k == i || k == j) && continue
                    push!(rem, cs[k])
                end

                out1, in1 = _bs_cut_endpoints(cut1)
                _accumulate_bs_cut2!(
                    diagrams,
                    rem,
                    out1,
                    in1,
                    keldysh_index(cut1.in),
                    keldysh_index(cut1.out),
                    cut2,
                    base_weight,
                    Val(O),
                    Val(ER),
                    Val(E2),
                )
                if sym1
                    rev_cut1 = Contraction(cut1.in, cut1.out)
                    rev_out1, rev_in1 = _bs_cut_endpoints(rev_cut1)
                    rev_weight = _simplify(base_weight * Int(_bs_swap_sign(cut1)))
                    _accumulate_bs_cut2!(
                        diagrams,
                        rem,
                        rev_out1,
                        rev_in1,
                        keldysh_index(rev_cut1.in),
                        keldysh_index(rev_cut1.out),
                        cut2,
                        rev_weight,
                        Val(O),
                        Val(ER),
                        Val(E2),
                    )
                end
            end
        end
    end

    kernel = BetheSalpeterKernel{C,S,O,ER,E2}(diagrams, parameters(Γ), t1, t2, false)
    return physical ? physical_bethe_salpeter_kernel(kernel) : kernel
end

"""
    bethe_salpeter_kernel(Γ₂::TwoPIEffectiveAction; physical=false)

Single-family shorthand for `bethe_salpeter_kernel(Γ₂, target, target; physical)`.
"""
function bethe_salpeter_kernel(
    Γ::TwoPIEffectiveAction{C,S,O,E,E2}; physical::Bool=false
) where {C<:Number,S<:Statistics,O,E,E2}
    fams = field_families(Γ)
    length(fams) == 1 || throw(
        ArgumentError(
            "a multi-family 2PI effective action requires explicit Bethe-Salpeter target families",
        ),
    )
    t = only(fams)
    return bethe_salpeter_kernel(Γ, t, t; physical)
end

##########################################
#  Construction from SelfEnergy / 2PI SE
##########################################

function _infer_self_energy_anchors(
    cs::AbstractVector{Contraction{S}}, target::FieldFamily{S}, ::Val{O}
)::Tuple{Position,Position} where {S<:Statistics,O}
    O == 1 && return (Bulk(1), Bulk(1))

    # 1. For oriented (non-self-conjugate) targets, check oriented degree imbalance on
    #    `target` edges: cutting an edge `out -> in` leaves `out - in == -1` at `out`
    #    and `+1` at `in`.
    if !is_self_conjugate(target)
        out_counts = zeros(Int, O)
        in_counts = zeros(Int, O)
        for c in cs
            isequal(field_family(c.out), target) || continue
            out_counts[Int(index(position(c.out)))] += 1
            in_counts[Int(index(position(c.in)))] += 1
        end
        v_out = 0
        v_in = 0
        n_neg = 0
        n_pos = 0
        @inbounds for v in 1:O
            d = out_counts[v] - in_counts[v]
            if d == -1
                v_out = v
                n_neg += 1
            elseif d == 1
                v_in = v
                n_pos += 1
            end
        end
        if n_neg == 1 && n_pos == 1
            return (Bulk(v_out), Bulk(v_in))
        end
    end

    # 2. Check undirected total degree deficit across all families for uniform-valence
    #    interactions (total internal half-edges + 2 amputated legs = O * valence).
    deg = zeros(Int, O)
    for c in cs
        deg[Int(index(position(c.out)))] += 1
        deg[Int(index(position(c.in)))] += 1
    end
    valence, rem = divrem(2 * length(cs) + 2, O)
    if iszero(rem)
        v_double = 0
        n_double = 0
        v_first = 0
        v_second = 0
        n_single = 0
        valid = true
        @inbounds for v in 1:O
            def = valence - deg[v]
            if def < 0
                valid = false
                break
            elseif def == 2
                v_double = v
                n_double += 1
            elseif def == 1
                if n_single == 0
                    v_first = v
                else
                    v_second = v
                end
                n_single += 1
            elseif def != 0
                valid = false
                break
            end
        end
        if valid && n_double == 1 && n_single == 0
            return (Bulk(v_double), Bulk(v_double))
        elseif valid && n_double == 0 && n_single == 2
            if !is_self_conjugate(target)
                total_out = zeros(Int, O)
                total_in = zeros(Int, O)
                for c in cs
                    total_out[Int(index(position(c.out)))] += 1
                    total_in[Int(index(position(c.in)))] += 1
                end
                half_val, half_rem = divrem(valence, 2)
                if iszero(half_rem)
                    v_out = 0
                    v_in = 0
                    n_out = 0
                    n_in = 0
                    @inbounds for v in 1:O
                        if total_out[v] < half_val
                            v_out = v
                            n_out += 1
                        end
                        if total_in[v] < half_val
                            v_in = v
                            n_in += 1
                        end
                    end
                    if n_out == 1 && n_in == 1
                        return (Bulk(v_out), Bulk(v_in))
                    end
                end
            end
            # Canonicalization of the 2PI self-energy places the Out-anchored vertex at
            # Bulk(1), so when one of the two deficit-1 vertices is Bulk(1), it is the Out
            # anchor and the other is the In anchor.
            v_first == 1 && return (Bulk(v_first), Bulk(v_second))
        end
    end

    return throw(
        ArgumentError(
            "cannot uniquely infer amputated external attachment vertices for self-energy of order $O",
        ),
    )
end

"""
    bethe_salpeter_kernel(Σ::TwoPISelfEnergyFunctional, target2::FieldFamily; physical=false)

Compute the 2PI Bethe-Salpeter kernel ``\\Lambda = \\delta \\Sigma / \\delta G^{(b)}`` by
cutting one internal propagator line matching `target2` from a formal 2PI self-energy
functional `Σ = twopi_self_energy(Γ₂, target1)`.
"""
function bethe_salpeter_kernel(
    Σ::TwoPISelfEnergyFunctional{C,S,O,E,E2}, target2::FieldFamily; physical::Bool=false
) where {C<:Number,S<:Statistics,O,E,E2}
    E >= 1 || throw(
        ArgumentError(
            "Bethe-Salpeter kernel requires at least 1 internal propagator line in the self-energy",
        ),
    )
    t1 = target_family(Σ)
    t2 = _promote_bs_target(S, target2)
    ER = E - 1
    diagrams = Dict{BetheSalpeterDiagram{S,ER,E2},C}()

    for (se_diag, coeff) in Σ
        cs = se_diag.contractions
        out1 = se_diag.out_position
        in1 = se_diag.in_position
        for j in eachindex(cs)
            cut2 = cs[j]
            isequal(field_family(cut2.out), t2) || continue

            rem = Contraction{S}[]
            sizehint!(rem, ER)
            for k in eachindex(cs)
                k == j && continue
                push!(rem, cs[k])
            end

            _accumulate_bs_cut2!(
                diagrams,
                rem,
                out1,
                in1,
                se_diag.row,
                se_diag.column,
                cut2,
                coeff,
                Val(O),
                Val(ER),
                Val(E2),
            )
        end
    end

    kernel = BetheSalpeterKernel{C,S,O,ER,E2}(diagrams, parameters(Σ), t1, t2, false)
    return physical ? physical_bethe_salpeter_kernel(kernel) : kernel
end

function _se_component_keldysh(
    ::Type{S}, target::FieldFamily{S}, prop_type::PropagatorType.T
)::Tuple{KeldyshIndex.T,KeldyshIndex.T} where {S<:Statistics}
    if _is_bosonic_family(S, target)
        if prop_type === PropagatorType.Retarded
            return (Quantum, Classical)
        elseif prop_type === PropagatorType.Advanced
            return (Classical, Quantum)
        else
            return (Quantum, Quantum)
        end
    elseif is_self_conjugate(target)
        if prop_type === PropagatorType.Retarded
            return (Two, One)
        elseif prop_type === PropagatorType.Advanced
            return (One, Two)
        else
            return (Two, Two)
        end
    else
        if prop_type === PropagatorType.Retarded
            return (One, One)
        elseif prop_type === PropagatorType.Advanced
            return (Two, Two)
        else
            return (One, Two)
        end
    end
end

"""
    bethe_salpeter_kernel(Σ::SelfEnergy, target2::FieldFamily)

Compute the subset of physical Bethe-Salpeter kernel diagrams
``\\Lambda = \\delta \\Sigma / \\delta G^{(b)}`` obtained by cutting one internal propagator
line matching `target2` from an already-projected physical [`SelfEnergy`](@ref).

!!! warning "Incomplete physical kernel when cutting breaks causal zero loops"
    Because `Σ::SelfEnergy` has already discarded diagrams containing causal zero loops on
    the physical Keldysh manifold, cutting a second propagator line from `Σ` silently omits
    every valid Bethe-Salpeter diagram whose parent self-energy diagram contained a causal
    zero loop that is broken by removing `target2` (for example, cutting one causal line of
    a two-line causal loop in a 2-loop basketball or Yukawa self-energy).

    For the complete physical 2PI Bethe-Salpeter kernel, differentiate the formal 2PI action
    or formal 2PI self-energy first and project afterward:
    `physical_bethe_salpeter_kernel(bethe_salpeter_kernel(Γ₂, target1, target2))` (or
    `bethe_salpeter_kernel(Γ₂, target1, target2; physical=true)`).

Because a lowered physical `SelfEnergy` does not retain external attachment labels explicitly,
attachment vertices are inferred from oriented `target1` degree imbalance or uniform-valence
bulk vertex degree deficits. For non-uniform or higher-order interactions where anchors cannot
be inferred uniquely, differentiate `Γ₂` or [`twopi_self_energy`](@ref) directly.
"""
function bethe_salpeter_kernel(
    Σ::SelfEnergy{C,S,O,E,E2}, target2::FieldFamily
) where {C<:Number,S<:Statistics,O,E,E2}
    E >= 1 || throw(
        ArgumentError(
            "Bethe-Salpeter kernel requires at least 1 internal propagator line in the self-energy",
        ),
    )
    t1 = target_family(Σ)
    t2 = _promote_bs_target(S, target2)
    ER = E - 1
    diagrams = Dict{BetheSalpeterDiagram{S,ER,E2},C}()

    components = (
        (Σ.retarded, PropagatorType.Retarded),
        (Σ.advanced, PropagatorType.Advanced),
        (Σ.keldysh, PropagatorType.Keldysh),
    )
    for (comp_diagrams, prop_type) in components
        row1, col1 = _se_component_keldysh(S, t1, prop_type)
        for (diag, coeff) in comp_diagrams
            cs = Contraction{S}[Contraction(fields(e)) for e in contractions(diag)]
            out1, in1 = _infer_self_energy_anchors(cs, t1, Val(O))
            for j in eachindex(cs)
                cut2 = cs[j]
                isequal(field_family(cut2.out), t2) || continue

                rem = Contraction{S}[]
                sizehint!(rem, ER)
                for k in eachindex(cs)
                    k == j && continue
                    push!(rem, cs[k])
                end

                _accumulate_bs_cut2!(
                    diagrams,
                    rem,
                    out1,
                    in1,
                    row1,
                    col1,
                    cut2,
                    coeff,
                    Val(O),
                    Val(ER),
                    Val(E2),
                )
            end
        end
    end

    return BetheSalpeterKernel{C,S,O,ER,E2}(diagrams, parameters(Σ), t1, t2, true)
end

"""
    bethe_salpeter_kernel(Σ::SelfEnergy)

Single-family shorthand for `bethe_salpeter_kernel(Σ, target_family(Σ))`.
"""
function bethe_salpeter_kernel(Σ::SelfEnergy)
    return bethe_salpeter_kernel(Σ, target_family(Σ))
end

function BetheSalpeterKernel(
    Γ::TwoPIEffectiveAction,
    target1::FieldFamily,
    target2::FieldFamily;
    physical::Bool=false,
)
    return bethe_salpeter_kernel(Γ, target1, target2; physical)
end
function BetheSalpeterKernel(Γ::TwoPIEffectiveAction; physical::Bool=false)
    return bethe_salpeter_kernel(Γ; physical)
end
function BetheSalpeterKernel(
    Σ::TwoPISelfEnergyFunctional, target2::FieldFamily; physical::Bool=false
)
    return bethe_salpeter_kernel(Σ, target2; physical)
end
function BetheSalpeterKernel(Σ::SelfEnergy, target2::FieldFamily)
    return bethe_salpeter_kernel(Σ, target2)
end
BetheSalpeterKernel(Σ::SelfEnergy) = bethe_salpeter_kernel(Σ)
