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
        BetheSalpeterDiagram,
        hash(d.keldysh, hash(d.attachments, hash(d.contractions, h))),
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
    else
        return !(col2 === Two && row2 === One)
    end
end

"""
    physical_bethe_salpeter_kernel(Λ::BetheSalpeterKernel)

Restrict a formal 2PI [`BetheSalpeterKernel`](@ref) to the physical Keldysh propagator
manifold: structural-zero self-energy components, structural-zero cut propagators, internal
quantum-quantum (or fermionic `(Two, One)`) propagators, and causal zero loops are removed.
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
            _twopi_internal_is_physical(diagram.contractions) || continue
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

function _canonical_bs_diagram(
    rem::Vector{Contraction{S}},
    ext_positions::Vector{Position},
    keldysh::NTuple{4,KeldyshIndex.T},
    ::Val{O},
    ::Val{ER},
    ::Val{E2},
) where {S<:Statistics,O,ER,E2}
    canon_ext, canon_rem, _ = _canonicalize_open_graph(ext_positions, rem, Val(O))
    sort!(canon_rem; lt=wick_contraction_isless)
    fixed_rem = _fixed_vector(canon_rem, Val(ER))
    topo = _safe_topology_signature(canon_rem, Val(O), Val(E2))
    attachments = (canon_ext[1], canon_ext[2], canon_ext[3], canon_ext[4])
    return BetheSalpeterDiagram{S,ER,E2}(fixed_rem, attachments, keldysh, topo)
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
all distinct exchange and ladder channels are preserved with exact symmetry factors.

When `physical=false` (the default), formal full-propagator components are retained (matching
[`twopi_self_energy`](@ref)). Set `physical=true` or call
[`physical_bethe_salpeter_kernel`](@ref) to project onto the physical Keldysh manifold.
"""
function bethe_salpeter_kernel(
    Γ::TwoPIEffectiveAction{C,S,O,E,E2},
    target1::FieldFamily,
    target2::FieldFamily;
    physical::Bool=false,
) where {C<:Number,S<:Statistics,O,E,E2}
    E >= 2 || throw(
        ArgumentError("2PI Bethe-Salpeter kernel requires at least 2 vacuum propagator lines")
    )
    t1 = _promote_bs_target(S, target1)
    t2 = _promote_bs_target(S, target2)
    fams = field_families(Γ)
    (t1 in fams && t2 in fams) || throw(
        ArgumentError("target field family is absent from the 2PI effective action")
    )

    derivative_factor = _twopi_derivative_factor(S, t1, C)
    ER = E - 2
    diagrams = Dict{BetheSalpeterDiagram{S,ER,E2},C}()

    for (vacuum, coeff) in Γ
        cs = twopi_contractions(vacuum)
        for i in eachindex(cs)
            cut1 = cs[i]
            isequal(field_family(cut1.out), t1) || continue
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

                ext_positions = Position[
                    position(cut1.out),
                    position(cut1.in),
                    position(cut2.out),
                    position(cut2.in),
                ]
                keldysh = (
                    keldysh_index(cut1.in),
                    keldysh_index(cut1.out),
                    keldysh_index(cut2.in),
                    keldysh_index(cut2.out),
                )
                bs_diag = _canonical_bs_diagram(
                    rem, ext_positions, keldysh, Val(O), Val(ER), Val(E2)
                )
                contribution = _simplify(derivative_factor * coeff)
                combined = _simplify(get(diagrams, bs_diag, zero(C)) + contribution)
                if iszero(combined)
                    delete!(diagrams, bs_diag)
                else
                    diagrams[bs_diag] = combined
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

    # Check oriented degree imbalance for `target`: cutting an edge `out -> in` reduces
    # `out_count[out]` by 1 and `in_count[in]` by 1, so `out - in` is -1 at `out` and +1 at `in`.
    out_counts = zeros(Int, O)
    in_counts = zeros(Int, O)
    for c in cs
        isequal(field_family(c.out), target) || continue
        out_counts[Int(index(position(c.out)))] += 1
        in_counts[Int(index(position(c.in)))] += 1
    end
    imbalance = out_counts .- in_counts
    if count(==(-1), imbalance) == 1 && count(==(1), imbalance) == 1
        v_out = findfirst(==(-1), imbalance)
        v_in = findfirst(==(1), imbalance)
        return (Bulk(v_out), Bulk(v_in))
    end

    # Fallback: check total degree deficit across all families (uniform-valence vertices).
    total_out = zeros(Int, O)
    total_in = zeros(Int, O)
    for c in cs
        total_out[Int(index(position(c.out)))] += 1
        total_in[Int(index(position(c.in)))] += 1
    end
    valence, rem = divrem(length(cs) + 1, O)
    if iszero(rem) && count(<(valence), total_out) == 1 && count(<(valence), total_in) == 1
        v_out = findfirst(<(valence), total_out)
        v_in = findfirst(<(valence), total_in)
        return (Bulk(v_out), Bulk(v_in))
    end

    # For O == 2 with symmetric vertices (e.g. bosonic polarization in Yukawa/HS),
    # canonicalization of the 2PI self-energy places the Out-anchored vertex at Bulk(1)
    # and the In-anchored vertex at Bulk(2).
    O == 2 && return (Bulk(1), Bulk(2))
    throw(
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

            ext_positions = Position[out1, in1, position(cut2.out), position(cut2.in)]
            keldysh = (
                se_diag.row,
                se_diag.column,
                keldysh_index(cut2.in),
                keldysh_index(cut2.out),
            )
            bs_diag = _canonical_bs_diagram(
                rem, ext_positions, keldysh, Val(O), Val(ER), Val(E2)
            )
            combined = _simplify(get(diagrams, bs_diag, zero(C)) + coeff)
            if iszero(combined)
                delete!(diagrams, bs_diag)
            else
                diagrams[bs_diag] = combined
            end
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

Compute the physical Bethe-Salpeter kernel ``\\Lambda = \\delta \\Sigma / \\delta G^{(b)}`` by
cutting one internal propagator line matching `target2` from a physical [`SelfEnergy`](@ref).

Because a lowered physical `SelfEnergy` does not retain external attachment labels explicitly,
attachment vertices are inferred from U(1)-balanced vertex degrees (or the canonical
`Bulk(1)` / `Bulk(2)` convention at order 2). For general higher-order charged interactions,
differentiate the formal self-energy returned by [`twopi_self_energy`](@ref) or
[`TwoPIEffectiveAction`](@ref) directly.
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

                ext_positions = Position[out1, in1, position(cut2.out), position(cut2.in)]
                keldysh = (row1, col1, keldysh_index(cut2.in), keldysh_index(cut2.out))
                bs_diag = _canonical_bs_diagram(
                    rem, ext_positions, keldysh, Val(O), Val(ER), Val(E2)
                )
                combined = _simplify(get(diagrams, bs_diag, zero(C)) + coeff)
                if iszero(combined)
                    delete!(diagrams, bs_diag)
                else
                    diagrams[bs_diag] = combined
                end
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
    Γ::TwoPIEffectiveAction, target1::FieldFamily, target2::FieldFamily; physical::Bool=false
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
