"""Formal two-point diagram obtained by cutting one line of a 2PI vacuum skeleton."""
struct TwoPISelfEnergyDiagram{S<:Statistics,E,E2}
    contractions::FixedVector{E,Contraction{S}}
    row::KeldyshIndex.T
    column::KeldyshIndex.T
    out_position::Position
    in_position::Position
    topology::FixedVector{E2,Int}
end

function Base.isequal(
    a::TwoPISelfEnergyDiagram{S,E,E2}, b::TwoPISelfEnergyDiagram{S,E,E2}
) where {S,E,E2}
    return a.row === b.row &&
           a.column === b.column &&
           a.out_position === b.out_position &&
           a.in_position === b.in_position &&
           isequal(a.contractions, b.contractions)
end
function Base.:(==)(
    a::TwoPISelfEnergyDiagram{S,E,E2}, b::TwoPISelfEnergyDiagram{S,E,E2}
) where {S,E,E2}
    return isequal(a, b)
end
function Base.hash(d::TwoPISelfEnergyDiagram, h::UInt)
    return hash(
        TwoPISelfEnergyDiagram,
        hash(
            d.in_position,
            hash(d.out_position, hash(d.column, hash(d.row, hash(d.contractions, h)))),
        ),
    )
end

twopi_self_energy_contractions(d::TwoPISelfEnergyDiagram) = d.contractions
twopi_self_energy_component(d::TwoPISelfEnergyDiagram) = (d.row, d.column)

"""
$(DocStringExtensions.TYPEDEF)

Formal proper self-energy obtained by graph-functional differentiation of a
[`TwoPIEffectiveAction`](@ref).

The representation still lives on the formal full-propagator space: internal quantum--quantum
contractions are retained until an explicit physical projection is requested. The two Keldysh
indices stored by each diagram are the row and column indices of the self-energy after the
transpose in ``Σ_{a b} ∝ δΓ₂/δG_{b a}``.

# Fields
$(DocStringExtensions.FIELDS)
"""
struct TwoPISelfEnergyFunctional{C<:Number,S<:Statistics,O,E,E2}
    "Canonical open two-point diagrams with exact derivative coefficients."
    diagrams::Dict{TwoPISelfEnergyDiagram{S,E,E2},C}
    "Canonical perturbation-parameter monomial."
    parameter::ParameterMonomial
    "Field family with respect to whose full propagator Γ₂ was differentiated."
    target::FieldFamily{S}
end

order(::TwoPISelfEnergyFunctional{C,S,O}) where {C,S,O} = O
statistics(::TwoPISelfEnergyFunctional{C,S}) where {C,S} = S
parameters(Σ::TwoPISelfEnergyFunctional) = Σ.parameter
target_family(Σ::TwoPISelfEnergyFunctional) = Σ.target
Base.length(Σ::TwoPISelfEnergyFunctional) = length(Σ.diagrams)
Base.iszero(Σ::TwoPISelfEnergyFunctional) = isempty(Σ.diagrams)
Base.iterate(Σ::TwoPISelfEnergyFunctional) = iterate(Σ.diagrams)
Base.iterate(Σ::TwoPISelfEnergyFunctional, state) = iterate(Σ.diagrams, state)

"""Return a copy of the exact formal 2PI self-energy derivative terms."""
twopi_self_energy_terms(Σ::TwoPISelfEnergyFunctional) = copy(Σ.diagrams)

function Base.isequal(
    a::TwoPISelfEnergyFunctional{C,S,O,E,E2}, b::TwoPISelfEnergyFunctional{C,S,O,E,E2}
) where {C<:Number,S<:Statistics,O,E,E2}
    return isequal(a.diagrams, b.diagrams) &&
           isequal(a.parameter, b.parameter) &&
           isequal(a.target, b.target)
end
function Base.:(==)(
    a::TwoPISelfEnergyFunctional{C,S,O,E,E2}, b::TwoPISelfEnergyFunctional{C,S,O,E,E2}
) where {C<:Number,S<:Statistics,O,E,E2}
    return isequal(a, b)
end
function Base.hash(Σ::TwoPISelfEnergyFunctional, h::UInt)
    return hash(
        TwoPISelfEnergyFunctional, hash(Σ.target, hash(Σ.parameter, hash(Σ.diagrams, h)))
    )
end

function _twopi_cut_anchors(cut::Contraction{S}) where {S<:Statistics}
    if is_self_conjugate(cut.out)
        # In Σ_{row, col}(x, x') = 2i δΓ₂/δG_{col, row}(x', x), cut.in sits at x (Out)
        # and cut.out sits at x' (In), matching DressedPropagator and twopi_fourier_self_energy.
        row_vertex = position(cut.in)
        col_vertex = position(cut.out)
        out_anchor = Contraction(cut.in(Out()), cut.in(row_vertex))
        in_anchor = Contraction(cut.out(col_vertex), cut.out(In()))
        return out_anchor, in_anchor
    end
    out_vertex = position(cut.out)
    in_vertex = position(cut.in)
    out_anchor = Contraction(cut.out(Out()), bar(cut.out)(out_vertex))
    in_anchor = Contraction(bar(cut.in)(in_vertex), cut.in(In()))
    return out_anchor, in_anchor
end

function _twopi_canonical_cut(
    contractions::FixedVector{E,Contraction{S}},
    cut_index::Int,
    cut::Contraction{S},
    ::Val{E2},
) where {S<:Statistics,E,E2}
    out_anchor, in_anchor = _twopi_cut_anchors(cut)

    anchored = Contraction{S}[]
    sizehint!(anchored, E + 1)
    for index in eachindex(contractions)
        index == cut_index && continue
        push!(anchored, contractions[index])
    end
    push!(anchored, out_anchor)
    push!(anchored, in_anchor)

    canonical = canonicalize(anchored)
    out_position = position(canonical[end - 1].in)
    in_position = position(canonical[end].out)
    internal = Contraction{S}[
        contraction for contraction in canonical if is_bulk(contraction)
    ]
    length(internal) == E - 1 || error("2PI line cut produced an invalid anchored graph")
    endpoint_sign = _canonicalize_symmetric_endpoints!(internal)
    key = sorted_wick_key(internal, Val(E - 1))
    topology = topology_signature(collect(key), Val(E2))
    row = keldysh_index(cut.in)
    column = keldysh_index(cut.out)
    return TwoPISelfEnergyDiagram{S,E - 1,E2}(
        key, row, column, out_position, in_position, topology
    ),
    endpoint_sign
end

function _twopi_canonical_cut(
    contractions::FixedVector{E,Contraction{S}}, cut_index::Int, ::Val{E2}
) where {S<:Statistics,E,E2}
    diagram, _ = _twopi_canonical_cut(
        contractions, cut_index, contractions[cut_index], Val(E2)
    )
    return diagram
end

@inline function _twopi_contraction_kind(c::Contraction)::Symbol
    if is_self_conjugate(c.out)
        return :self_conjugate
    elseif is_unbarred(c.out) && is_barred(c.in)
        return :normal
    elseif is_unbarred(c.out) && is_unbarred(c.in)
        return :anomalous
    else
        return :anomalous_bar
    end
end

@inline function _nambu_structural_zero(c::Contraction)::Bool
    if is_bosonic(c.out)
        return keldysh_index(c.out) === Quantum && keldysh_index(c.in) === Quantum
    end
    kind = _twopi_contraction_kind(c)
    k1, k2 = keldysh_index(c.out), keldysh_index(c.in)
    if kind === :normal
        return k1 === Two && k2 === One
    elseif kind === :anomalous || kind === :self_conjugate
        return k1 === Two && k2 === Two
    else
        return k1 === One && k2 === One
    end
end

@inline function _nambu_propagator_type(c::Contraction)::PropagatorType.T
    if is_bosonic(c.out)
        k1, k2 = keldysh_index(c.out), keldysh_index(c.in)
        if k1 === Classical
            return k2 === Classical ? PropagatorType.Keldysh : PropagatorType.Retarded
        else
            return PropagatorType.Advanced
        end
    end
    kind = _twopi_contraction_kind(c)
    k1, k2 = keldysh_index(c.out), keldysh_index(c.in)
    if kind === :normal
        if k1 === One
            return k2 === One ? PropagatorType.Retarded : PropagatorType.Keldysh
        else
            return PropagatorType.Advanced
        end
    elseif kind === :anomalous || kind === :self_conjugate
        if k1 === One
            return k2 === One ? PropagatorType.Keldysh : PropagatorType.Retarded
        else
            return PropagatorType.Advanced
        end
    else
        if k1 === Two
            return k2 === Two ? PropagatorType.Keldysh : PropagatorType.Retarded
        else
            return PropagatorType.Advanced
        end
    end
end

function _nambu_visit_causal_position(
    vs::AbstractVector{<:Contraction}, current::Int8, visited::UInt128, active::UInt128
)::Tuple{Bool,UInt128}
    current_bit = causal_position_bit(current)
    visited |= current_bit
    active |= current_bit

    for contraction in vs
        pt = _nambu_propagator_type(contraction)
        is_causal_propagator(pt) || continue

        pos = integer_positions(contraction)
        source, destination = is_retarded(pt) ? (pos[2], pos[1]) : pos
        source == destination && continue
        source == current || continue

        destination_bit = causal_position_bit(destination)
        !iszero(active & destination_bit) && return true, visited
        if iszero(visited & destination_bit)
            has_loop, visited = _nambu_visit_causal_position(
                vs, destination, visited, active
            )
            has_loop && return true, visited
        end
    end
    return false, visited
end

function _nambu_has_zero_loop(vs::AbstractVector{<:Contraction})::Bool
    visited = zero(UInt128)
    self_positions = zero(UInt128)
    for contraction in vs
        pt = _nambu_propagator_type(contraction)
        is_causal_propagator(pt) || continue

        pos = integer_positions(contraction)
        source, destination = is_retarded(pt) ? (pos[2], pos[1]) : pos
        if source == destination
            source_bit = causal_position_bit(source)
            !iszero(self_positions & source_bit) && return true
            self_positions |= source_bit
            continue
        end

        source_bit = causal_position_bit(source)
        if iszero(visited & source_bit)
            has_loop, visited = _nambu_visit_causal_position(
                vs, source, visited, zero(UInt128)
            )
            has_loop && return true
        end
    end
    return false
end

function _twopi_nambu_internal_is_physical(
    contractions::AbstractVector{C}
)::Bool where {C<:Contraction}
    for c in contractions
        c_con = c::Contraction
        same_field_family(c_con.out, c_con.in) || return false
        is_physical_propagator(c_con) || return false
        _nambu_structural_zero(c_con) && return false
        if isequal(position(c_con.out), position(c_con.in)) && is_bulk(c_con)
            diff_reg = subtraction(regularisations(c_con))
            pt = _nambu_propagator_type(c_con)
            if diff_reg < 0 && pt === PropagatorType.Retarded
                return false
            elseif diff_reg > 0 && pt === PropagatorType.Advanced
                return false
            end
        end
    end
    return !_nambu_has_zero_loop(contractions)
end

function _twopi_nambu_external_is_physical(
    row::KeldyshIndex.T, column::KeldyshIndex.T, target::FieldFamily, channel::Symbol
)::Bool
    if is_bosonic(target)
        return !(row === Classical && column === Classical)
    elseif is_self_conjugate(target)
        return !(row === One && column === One)
    elseif channel === :normal
        return !(row === Two && column === One)
    elseif channel === :normal_transpose
        return !(row === One && column === Two)
    elseif channel === :anomalous
        return !(row === Two && column === Two)
    else
        return !(row === One && column === One)
    end
end

# KC represents a complex bosonic propagator as one oriented ψ -> ψ̄ line. In this
# non-Nambu representation the 2PI stationary functional contains i Tr rather than
# (i/2) Tr over a doubled field space, hence Σ = i δΓ₂/δGᵀ. A Nambu-doubled
# representation instead carries the familiar 2i prefactor.
_twopi_derivative_factor(::Type{Boson}, ::Type{C}) where {C<:Number} = convert(C, im)
function _twopi_derivative_factor(::Type{Fermion}, ::Type{C}) where {C<:Number}
    return throw(
        ArgumentError(
            "fermionic 2PI functional-derivative normalization is not yet certified for KC's oriented propagator representation",
        ),
    )
end
function _twopi_derivative_factor(
    ::Type{S}, target::FieldFamily{S}, ::Type{C}
) where {S<:Statistics,C<:Number}
    if S === Fermion && is_self_conjugate(target)
        return convert(C, -im)
    end
    return _twopi_derivative_factor(S, C)
end

function _nambu_derivative_factor(target::FieldFamily, ::Type{C}) where {C<:Number}
    return is_bosonic(target) ? convert(C, im) : convert(C, -im)
end

function _accumulate_twopi_cut!(
    diagrams::Dict{TwoPISelfEnergyDiagram{S,E1,E2},C},
    contractions::FixedVector{E,Contraction{S}},
    cut_index::Int,
    cut::Contraction{S},
    prefactor::C,
    target::FieldFamily{S},
    channel::Symbol,
    physical::Bool,
    ::Val{E2},
) where {C<:Number,S<:Statistics,E,E1,E2}
    open_diagram, endpoint_sign = _twopi_canonical_cut(
        contractions, cut_index, cut, Val(E2)
    )
    if physical
        _twopi_nambu_external_is_physical(
            open_diagram.row, open_diagram.column, target, channel
        ) || return nothing
        _twopi_nambu_internal_is_physical(open_diagram.contractions) || return nothing
    end
    contribution = _simplify(prefactor * endpoint_sign)
    combined = _simplify(get(diagrams, open_diagram, zero(C)) + contribution)
    if iszero(combined)
        delete!(diagrams, open_diagram)
    else
        diagrams[open_diagram] = combined
    end
    return nothing
end

function _twopi_self_energy_impl(
    Γ::TwoPIEffectiveAction{C,S,O,E,E2},
    target::FieldFamily{S},
    channel::Symbol,
    derivative_factor::C,
    physical::Bool,
) where {C<:Number,S<:Statistics,O,E,E2}
    channel in (:normal, :normal_transpose, :anomalous, :anomalous_bar) || throw(
        ArgumentError(
            "unknown 2PI self-energy channel :$channel; expected :normal, :normal_transpose, :anomalous, or :anomalous_bar",
        ),
    )

    bosonic_target = is_bosonic(target)
    self_conj = is_self_conjugate(target)
    swap_sign = bosonic_target ? Int8(1) : Int8(-1)
    diagrams = Dict{TwoPISelfEnergyDiagram{S,E - 1,E2},C}()

    for (vacuum, coefficient) in Γ
        contractions = twopi_contractions(vacuum)
        for cut_index in eachindex(contractions)
            cut = contractions[cut_index]
            isequal(field_family(cut.out), target) || continue
            kind = _twopi_contraction_kind(cut)

            if self_conj
                if channel === :normal
                    base = _simplify(derivative_factor * coefficient)
                    _accumulate_twopi_cut!(
                        diagrams,
                        contractions,
                        cut_index,
                        cut,
                        base,
                        target,
                        channel,
                        physical,
                        Val(E2),
                    )
                    rev_cut = Contraction(cut.in, cut.out)
                    _accumulate_twopi_cut!(
                        diagrams,
                        contractions,
                        cut_index,
                        rev_cut,
                        _simplify(base * swap_sign),
                        target,
                        channel,
                        physical,
                        Val(E2),
                    )
                elseif channel === :normal_transpose
                    base = _simplify(derivative_factor * coefficient * swap_sign)
                    rev_cut = Contraction(cut.in, cut.out)
                    _accumulate_twopi_cut!(
                        diagrams,
                        contractions,
                        cut_index,
                        rev_cut,
                        base,
                        target,
                        channel,
                        physical,
                        Val(E2),
                    )
                    _accumulate_twopi_cut!(
                        diagrams,
                        contractions,
                        cut_index,
                        cut,
                        _simplify(base * swap_sign),
                        target,
                        channel,
                        physical,
                        Val(E2),
                    )
                end
            elseif channel === :normal
                kind === :normal || continue
                base = _simplify(derivative_factor * coefficient)
                _accumulate_twopi_cut!(
                    diagrams,
                    contractions,
                    cut_index,
                    cut,
                    base,
                    target,
                    channel,
                    physical,
                    Val(E2),
                )
            elseif channel === :normal_transpose
                kind === :normal || continue
                base = _simplify(derivative_factor * coefficient * swap_sign)
                rev_cut = Contraction(cut.in, cut.out)
                _accumulate_twopi_cut!(
                    diagrams,
                    contractions,
                    cut_index,
                    rev_cut,
                    base,
                    target,
                    channel,
                    physical,
                    Val(E2),
                )
            elseif channel === :anomalous
                # Σ_12 = Δ comes from cutting F̄ = ⟨bar(ψ) bar(ψ)⟩
                kind === :anomalous_bar || continue
                base = _simplify(derivative_factor * coefficient)
                _accumulate_twopi_cut!(
                    diagrams,
                    contractions,
                    cut_index,
                    cut,
                    base,
                    target,
                    channel,
                    physical,
                    Val(E2),
                )
                rev_cut = Contraction(cut.in, cut.out)
                _accumulate_twopi_cut!(
                    diagrams,
                    contractions,
                    cut_index,
                    rev_cut,
                    _simplify(base * swap_sign),
                    target,
                    channel,
                    physical,
                    Val(E2),
                )
            else
                # :anomalous_bar -> Σ_21 = Δ̄ comes from cutting F = ⟨ψ ψ⟩
                kind === :anomalous || continue
                base = _simplify(derivative_factor * coefficient)
                _accumulate_twopi_cut!(
                    diagrams,
                    contractions,
                    cut_index,
                    cut,
                    base,
                    target,
                    channel,
                    physical,
                    Val(E2),
                )
                rev_cut = Contraction(cut.in, cut.out)
                _accumulate_twopi_cut!(
                    diagrams,
                    contractions,
                    cut_index,
                    rev_cut,
                    _simplify(base * swap_sign),
                    target,
                    channel,
                    physical,
                    Val(E2),
                )
            end
        end
    end
    return TwoPISelfEnergyFunctional{C,S,O,E - 1,E2}(diagrams, parameters(Γ), target)
end

"""
    twopi_self_energy(Γ₂, target; channel=:normal, physical=false)

Differentiate a 2PI effective action with respect to the formal full propagator of `target`.
For KC's oriented complex-boson propagator representation this implements

```math
Σ_{a b}(x,x') = i δΓ₂/δG_{b a}(x',x).
```

For self-conjugate fields (`is_self_conjugate(target) == true`) and anomalous Nambu--Gor'kov
channels (`channel=:anomalous` for `Σ₁₂ ∝ δΓ₂/δF̄` and `channel=:anomalous_bar` for
`Σ₂₁ ∝ δΓ₂/δF`), each symmetric (bosonic) or antisymmetric (fermionic) line is cut in both
endpoint orientations with the exact Nambu symmetry factor and exchange sign. Use
`channel=:normal_transpose` for the hole--hole block `Σ₂₂`.

Set `physical=true` to filter out structural-zero Keldysh components and causal zero loops
while retaining both normal `G` and anomalous `F, F̄` physical internal lines. When
`physical=false` (the default), internal `G_qq` lines are retained for subsequent projection
with [`physical_self_energy`](@ref).

For purely fermionic non-self-conjugate 2PI effective actions, `twopi_self_energy(Γ₂, target)`
preserves its `ArgumentError` guard on `channel=:normal`; use [`nambu_twopi_self_energy`](@ref)
to differentiate all four Nambu--Gor'kov blocks of a purely fermionic `TwoPIEffectiveAction`.
"""
function twopi_self_energy(
    Γ::TwoPIEffectiveAction{C,S,O,E,E2},
    target::FieldFamily{S};
    channel::Symbol=:normal,
    physical::Bool=false,
) where {C<:Number,S<:Statistics,O,E,E2}
    target in field_families(Γ) ||
        throw(ArgumentError("target field family is absent from the 2PI effective action"))

    derivative_factor = if channel === :normal
        _twopi_derivative_factor(S, target, C)
    else
        _nambu_derivative_factor(target, C)
    end
    return _twopi_self_energy_impl(Γ, target, channel, derivative_factor, physical)
end

"""
$(DocStringExtensions.TYPEDEF)

Full 2×2 Nambu--Gor'kov 2PI self-energy block obtained by differentiating a
[`TwoPIEffectiveAction`](@ref) with respect to the normal (`G`, `Gᵀ`) and anomalous (`F`, `F̄`)
propagators of `target`.

# Fields
$(DocStringExtensions.FIELDS)
"""
struct NambuTwoPISelfEnergy{C<:Number,S<:Statistics,O,E,E2}
    "Normal particle-particle block Σ₁₁ (from cutting G)."
    normal::TwoPISelfEnergyFunctional{C,S,O,E,E2}
    "Anomalous pairing block Σ₁₂ = Δ (from cutting F̄)."
    anomalous::TwoPISelfEnergyFunctional{C,S,O,E,E2}
    "Conjugate anomalous pairing block Σ₂₁ = Δ̄ (from cutting F)."
    anomalous_bar::TwoPISelfEnergyFunctional{C,S,O,E,E2}
    "Transposed hole-hole block Σ₂₂ (from cutting Gᵀ)."
    normal_transpose::TwoPISelfEnergyFunctional{C,S,O,E,E2}
    "Canonical perturbation-parameter monomial."
    parameter::ParameterMonomial
    "Target physical field family."
    target::FieldFamily{S}
end

order(::NambuTwoPISelfEnergy{C,S,O}) where {C,S,O} = O
statistics(::NambuTwoPISelfEnergy{C,S}) where {C,S} = S
parameters(Σ::NambuTwoPISelfEnergy) = Σ.parameter
target_family(Σ::NambuTwoPISelfEnergy) = Σ.target

function Base.isequal(
    a::NambuTwoPISelfEnergy{C,S,O,E,E2}, b::NambuTwoPISelfEnergy{C,S,O,E,E2}
) where {C<:Number,S<:Statistics,O,E,E2}
    return isequal(a.normal, b.normal) &&
           isequal(a.anomalous, b.anomalous) &&
           isequal(a.anomalous_bar, b.anomalous_bar) &&
           isequal(a.normal_transpose, b.normal_transpose) &&
           isequal(a.parameter, b.parameter) &&
           isequal(a.target, b.target)
end
function Base.:(==)(
    a::NambuTwoPISelfEnergy{C,S,O,E,E2}, b::NambuTwoPISelfEnergy{C,S,O,E,E2}
) where {C<:Number,S<:Statistics,O,E,E2}
    return isequal(a, b)
end
function Base.hash(Σ::NambuTwoPISelfEnergy, h::UInt)
    h = hash(NambuTwoPISelfEnergy, h)
    h = hash(Σ.normal, h)
    h = hash(Σ.anomalous, h)
    h = hash(Σ.anomalous_bar, h)
    h = hash(Σ.normal_transpose, h)
    h = hash(Σ.parameter, h)
    return hash(Σ.target, h)
end

function Base.show(io::IO, Σ::NambuTwoPISelfEnergy{C,S,O,E,E2}) where {C,S,O,E,E2}
    return print(
        io,
        "NambuTwoPISelfEnergy{",
        S,
        ", order=",
        O,
        ", internal_edges=",
        E,
        "}(target=",
        name(Σ.target),
        ", normal=",
        length(Σ.normal),
        ", anomalous=",
        length(Σ.anomalous),
        ", anomalous_bar=",
        length(Σ.anomalous_bar),
        ", normal_transpose=",
        length(Σ.normal_transpose),
        ")",
    )
end

function Base.show(
    io::IO, ::MIME"text/plain", Σ::NambuTwoPISelfEnergy{C,S,O,E,E2}
) where {C,S,O,E,E2}
    println(
        io,
        "NambuTwoPISelfEnergy{",
        S,
        "} (order=",
        O,
        ", internal_edges=",
        E,
        ", target=",
        name(Σ.target),
        ", parameter=",
        Σ.parameter,
        "):",
    )
    println(io, "  Σ₁₁ (normal):           ", length(Σ.normal), " terms")
    println(io, "  Σ₁₂ (anomalous):        ", length(Σ.anomalous), " terms")
    println(io, "  Σ₂₁ (anomalous_bar):    ", length(Σ.anomalous_bar), " terms")
    print(io, "  Σ₂₂ (normal_transpose): ", length(Σ.normal_transpose), " terms")
    return nothing
end

function matrix(Σ::NambuTwoPISelfEnergy{C,S,O,E,E2}) where {C<:Number,S<:Statistics,O,E,E2}
    T = TwoPISelfEnergyFunctional{C,S,O,E,E2}
    result = Matrix{T}(undef, 2, 2)
    result[1, 1] = Σ.normal
    result[1, 2] = Σ.anomalous
    result[2, 1] = Σ.anomalous_bar
    result[2, 2] = Σ.normal_transpose
    return result
end

"""
    nambu_twopi_self_energy(Γ₂, target; physical=false)

Differentiate a 2PI effective action with respect to all four blocks of the 2×2 Nambu--Gor'kov
propagator matrix `𝒢 = [G F; F̄ Gᵀ]` for `target`, returning a [`NambuTwoPISelfEnergy`](@ref)
with `(Σ₁₁, Σ₁₂, Σ₂₁, Σ₂₂)` carrying exact symmetry factors and Bose/Fermi signs.

Works for bosonic, fermionic, and mixed theories. Set `physical=true` to project out
structural-zero Keldysh components and causal zero loops while preserving physical normal and
anomalous internal lines.
"""
function nambu_twopi_self_energy(
    Γ::TwoPIEffectiveAction{C,S,O,E,E2}, target::FieldFamily{S}; physical::Bool=false
) where {C<:Number,S<:Statistics,O,E,E2}
    target in field_families(Γ) ||
        throw(ArgumentError("target field family is absent from the 2PI effective action"))
    factor = _nambu_derivative_factor(target, C)
    s11 = _twopi_self_energy_impl(Γ, target, :normal, factor, physical)
    s12 = _twopi_self_energy_impl(Γ, target, :anomalous, factor, physical)
    s21 = _twopi_self_energy_impl(Γ, target, :anomalous_bar, factor, physical)
    s22 = _twopi_self_energy_impl(Γ, target, :normal_transpose, factor, physical)
    return NambuTwoPISelfEnergy{C,S,O,E - 1,E2}(s11, s12, s21, s22, parameters(Γ), target)
end

function _twopi_physical_component(row::KeldyshIndex.T, column::KeldyshIndex.T)::UInt8
    if row === Classical && column === Classical
        return 0x00
    elseif row === Quantum && column === Classical
        return 0x01
    elseif row === Classical && column === Quantum
        return 0x02
    elseif row === Quantum && column === Quantum
        return 0x03
    end
    return error("unknown Keldysh self-energy component")
end

function _twopi_internal_is_physical(contractions::AbstractVector{<:Contraction})::Bool
    all(contraction_filter, contractions) || return false
    all(regular, contractions) || return false
    return !has_zero_loop(contractions)
end

"""
    physical_self_energy(Σ₂PI)

Restrict a formal 2PI self-energy derivative to the physical Keldysh propagator manifold.
The structural zero component is discarded, residual internal nonphysical propagators and
causal zero loops vanish, and surviving components (including physical anomalous internal
lines when present) are converted to the existing [`SelfEnergy`](@ref) representation.

Physical projection is deliberately separate from [`twopi_self_energy`](@ref): cutting a formal
`G_qq` line is what generates the physical Keldysh self-energy ``Σ_qq``.
"""
function physical_self_energy(
    Σ::TwoPISelfEnergyFunctional{C,Boson,O,E,E2}
) where {C<:Number,O,E,E2}
    D = Diagrams{C,Boson,E,E2}
    components = SmallCollections.SmallDict{3,PropagatorType.T,D}((
        PropagatorType.Advanced => D(),
        PropagatorType.Retarded => D(),
        PropagatorType.Keldysh => D(),
    ))

    for (formal_diagram, coefficient) in Σ
        component = _twopi_physical_component(formal_diagram.row, formal_diagram.column)
        iszero(component) && continue
        internal = formal_diagram.contractions
        _twopi_nambu_internal_is_physical(internal) || continue
        E > 0 || throw(ArgumentError("cannot project a zero-line 2PI self-energy diagram"))
        edges = Edge{Boson}[Edge(c.out, c.in, _nambu_propagator_type(c)) for c in internal]
        diagram = Diagram(edges, Val(E), Val(E2))
        if component == 0x01
            push!(components[PropagatorType.Retarded], diagram, coefficient)
        elseif component == 0x02
            push!(components[PropagatorType.Advanced], diagram, coefficient)
        else
            push!(components[PropagatorType.Keldysh], diagram, coefficient)
        end
    end

    _simplify_prefactors!(components[PropagatorType.Keldysh])
    _simplify_prefactors!(components[PropagatorType.Retarded])
    _simplify_prefactors!(components[PropagatorType.Advanced])
    return SelfEnergy{C,Boson,O,E,E2}(
        components[PropagatorType.Keldysh],
        components[PropagatorType.Retarded],
        components[PropagatorType.Advanced],
        parameters(Σ),
        target_family(Σ),
    )
end

"""
    physical_self_energy(Σ::TwoPISelfEnergyFunctional{C,Fermion})

Project a normal (`channel=:normal`) or self-conjugate Majorana fermionic 2PI self-energy
functional onto the physical [`SelfEnergy`](@ref) representation. For anomalous or
transposed complex-fermion Nambu blocks (which carry distinct Larkin-Ovchinnikov structural
zeros), use [`nambu_twopi_self_energy`](@ref) with `physical=true`.
"""
function physical_self_energy(
    Σ::TwoPISelfEnergyFunctional{C,Fermion,O,E,E2}
) where {C<:Number,O,E,E2}
    D = Diagrams{C,Fermion,E,E2}
    components = SmallCollections.SmallDict{3,PropagatorType.T,D}((
        PropagatorType.Advanced => D(),
        PropagatorType.Retarded => D(),
        PropagatorType.Keldysh => D(),
    ))

    majorana_target = is_self_conjugate(target_family(Σ))
    for (formal_diagram, coefficient) in Σ
        component = if majorana_target
            _twopi_physical_component_majorana(formal_diagram.row, formal_diagram.column)
        else
            _twopi_physical_component_fermion(formal_diagram.row, formal_diagram.column)
        end
        iszero(component) && continue
        internal = formal_diagram.contractions
        _twopi_nambu_internal_is_physical(internal) || continue
        E > 0 || throw(ArgumentError("cannot project a zero-line 2PI self-energy diagram"))
        edges = Edge{Fermion}[
            Edge(c.out, c.in, _nambu_propagator_type(c)) for c in internal
        ]
        diagram = Diagram(edges, Val(E), Val(E2))
        if component == 0x01
            push!(components[PropagatorType.Retarded], diagram, coefficient)
        elseif component == 0x02
            push!(components[PropagatorType.Advanced], diagram, coefficient)
        else
            push!(components[PropagatorType.Keldysh], diagram, coefficient)
        end
    end

    _simplify_prefactors!(components[PropagatorType.Keldysh])
    _simplify_prefactors!(components[PropagatorType.Retarded])
    _simplify_prefactors!(components[PropagatorType.Advanced])
    return SelfEnergy{C,Fermion,O,E,E2}(
        components[PropagatorType.Keldysh],
        components[PropagatorType.Retarded],
        components[PropagatorType.Advanced],
        parameters(Σ),
        target_family(Σ),
    )
end

"""
    SelfEnergy(Γ₂::TwoPIEffectiveAction, target::FieldFamily)

Lower a bosonic or self-conjugate fermionic 2PI effective action to KC's ordinary physical
[`SelfEnergy`](@ref) representation for `target`.

This is the high-level 2PI counterpart of `SelfEnergy(G::DressedPropagator)`. It is deliberately
a thin semantic lowering through [`twopi_self_energy`](@ref) followed by
[`physical_self_energy`](@ref); no separate graph or projection path is introduced.
"""
function SelfEnergy(
    Γ::TwoPIEffectiveAction{C,Boson,O,E,E2}, target::FieldFamily{Boson}
) where {C<:Number,O,E,E2}
    return physical_self_energy(twopi_self_energy(Γ, target))
end

function SelfEnergy(
    Γ::TwoPIEffectiveAction{C,Fermion,O,E,E2}, target::FieldFamily{Fermion}
) where {C<:Number,O,E,E2}
    return physical_self_energy(twopi_self_energy(Γ, target))
end

"""
    SelfEnergy(Γ₂::TwoPIEffectiveAction)

Lower a single-family bosonic or self-conjugate fermionic 2PI effective action to the ordinary
physical [`SelfEnergy`](@ref) representation.

For a multi-family effective action, such as the Hubbard--Stratonovich `G²D` theory, the target
family is physically meaningful and must be supplied explicitly with `SelfEnergy(Γ₂, target)`.
"""
function SelfEnergy(Γ::TwoPIEffectiveAction{C,Boson,O,E,E2}) where {C<:Number,O,E,E2}
    families = field_families(Γ)
    length(families) == 1 || throw(
        ArgumentError(
            "a multi-family 2PI effective action requires an explicit self-energy target",
        ),
    )
    return SelfEnergy(Γ, only(families))
end

function SelfEnergy(Γ::TwoPIEffectiveAction{C,Fermion,O,E,E2}) where {C<:Number,O,E,E2}
    families = field_families(Γ)
    length(families) == 1 || throw(
        ArgumentError(
            "a multi-family 2PI effective action requires an explicit self-energy target",
        ),
    )
    return SelfEnergy(Γ, only(families))
end
