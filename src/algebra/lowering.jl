# Unified lowering of `QExpr` actions into the slot-tagged Wick, 2PI, Fourier, and
# collision-kernel engines, plus expression-first verb API (`propagator`, `self_energy`,
# `twopi_action`, `collision_kernel`, `filter_large_n`, `evaluate`).

#########################
#  LoweredAction IR
#########################

"""One lowered vertex term ready for slot-tagged Wick / 2PI contraction."""
struct LoweredVertexTerm
    coeff::ExactScalar
    param::ParameterMonomial
    dimpoly::DimPoly
    tensors::Vector{TensorAtom}
    kernels::Vector{KernelFactor}
    fields::Vector{Field{Mixed}}
    field_indices::Vector{Vector{SymIndex}}
    field_coords::Vector{CoordExpr}
end

"""Lowered boundary representation of a `QExpr` interaction action."""
struct LoweredAction
    terms::Vector{LoweredVertexTerm}
    families::Vector{FieldFamily{Mixed}}
    has_indices::Bool
    has_kernels::Bool
    has_self_conjugate::Bool
    has_regularisation::Bool
end

function _atom_to_mixed_family(a::FieldAtom)::FieldFamily{Mixed}
    return FieldFamily{Mixed}(a.name, a.family_indices, a.stats, a.real, Int(a.charge))
end

function _atom_to_mixed_field(a::FieldAtom, pos::Position=Bulk(1))::Field{Mixed}
    fam = _atom_to_mixed_family(a)
    k = _keldysh_from_branch(a.branch)
    return Field{Mixed}(fam, a.orientation, k, pos, a.reg, a.deriv)
end

function _collect_action_dim_vars(S::QExpr)::Set{Symbol}
    dvars = Set{Symbol}()
    for (mono, w) in S.terms
        for fa in mono.fields
            for idx in fa.indices
                for s in dim_variables(space_dim(idx.space))
                    push!(dvars, s)
                end
            end
        end
        for (fk, _) in w.terms
            for t in fk.tensors
                for idx in t.indices
                    for s in dim_variables(space_dim(idx.space))
                        push!(dvars, s)
                    end
                end
            end
        end
    end
    return dvars
end

function _split_coeff_for_lowering(
    c::Coeff, cfields::Vector{CFieldAtom}, dim_vars::Set{Symbol}
)::Vector{Tuple{Coeff,ParameterMonomial,Coeff}}
    out = Tuple{Coeff,ParameterMonomial,Coeff}[]
    for term in ExactCoefficients.poly_terms(c)
        vars = ExactCoefficients.variables(term)
        powers = ParameterPower[]
        for cf in cfields
            sym = if cf.orientation === Orientation.Barred
                Symbol(cf.family.name, :_bar)
            else
                cf.family.name
            end
            push!(powers, ParameterPower(sym, 1))
        end
        # Separate coupling variables (positive integer powers not in dim_vars) from dim_vars
        coupling_factor = one(Coeff)
        dim_factor = one(Coeff)
        for v in vars
            s = Symbol(string(v))
            e = ExactCoefficients.max_exponent(term, v)
            cv = Coeff(v)
            if !(s in dim_vars) && isone(denominator(e)) && e > 0
                push!(powers, ParameterPower(s, Int(numerator(e))))
                coupling_factor = coupling_factor * (cv^Int(numerator(e)))
            else
                dim_factor = dim_factor * (cv^e)
            end
        end
        scalar_part = term / (coupling_factor * dim_factor)
        pm = isempty(powers) ? DEFAULT_PARAMETER : ParameterMonomial(powers)
        push!(out, (scalar_part, pm, dim_factor))
    end
    return out
end

"""
    lower_action(S::QExpr)

Validate and lower a rotated [`QExpr`](@ref) interaction action into a concrete
[`LoweredAction`](@ref) ready for Wick contraction, 2PI vacuum generation, and Fourier
routing. Enforces rotated Keldysh branches and universal U(1) charge neutrality.
"""
@inline function _signed_cfield_charge(cf::CFieldAtom)::Int
    cf.family.real && return 0
    q = Int(cf.family.charge)
    return cf.orientation === Orientation.Barred ? -q : q
end

function lower_action(S::QExpr; check_charge::Bool=true)::LoweredAction
    isempty(S.terms) && throw(ArgumentError("cannot lower an empty (zero) QExpr action"))
    dim_vars = _collect_action_dim_vars(S)
    out_terms = LoweredVertexTerm[]
    sizehint!(out_terms, length(S.terms))
    fams = FieldFamily{Mixed}[]
    has_indices = false
    has_kernels = false
    has_self_conj = false
    has_reg = false

    for (mono, w) in S.terms
        isempty(mono.fields) && throw(
            ArgumentError(
                "action term has zero quantum fields; use fluctuation_sector(S, deg) or split_action(S) to remove tree-level c-number terms",
            ),
        )
        for (fk, c_val) in w.terms
            for (term_coeff, pm, rem_dp) in
                _split_coeff_for_lowering(c_val, fk.cfields, dim_vars)
                iszero(term_coeff) && continue
                net_charge = 0
                for cf in fk.cfields
                    net_charge += _signed_cfield_charge(cf)
                end
                fs = Vector{Field{Mixed}}(undef, length(mono.fields))
                fidxs = Vector{Vector{SymIndex}}(undef, length(mono.fields))
                fcoords = Vector{CoordExpr}(undef, length(mono.fields))
                for (i, fa) in enumerate(mono.fields)
                    net_charge += signed_charge(fa)
                    f = _atom_to_mixed_field(fa, Bulk(1))
                    fs[i] = f
                    fidxs[i] = copy(fa.indices)
                    fcoords[i] = fa.coord
                    fam = field_family(f)
                    fam in fams || push!(fams, fam)
                    !isempty(fa.indices) && (has_indices = true)
                    fa.real && (has_self_conj = true)
                    fa.reg !== Regularisation.Zero && (has_reg = true)
                end
                if check_charge && net_charge != 0
                    throw(
                        ArgumentError(
                            "interaction term violates U(1) charge conservation (net charge $net_charge)",
                        ),
                    )
                end
                (!isempty(fk.tensors) || !isone(rem_dp)) && (has_indices = true)
                ref_coord = fcoords[1]
                if !isempty(fk.kernels) ||
                    any(c -> !isequal(c, ref_coord), fcoords) ||
                    any(
                        cf -> !is_local_coord(cf.coord) && !isequal(cf.coord, ref_coord),
                        fk.cfields,
                    )
                    has_kernels = true
                end
                push!(
                    out_terms,
                    LoweredVertexTerm(
                        term_coeff,
                        pm,
                        rem_dp,
                        copy(fk.tensors),
                        copy(fk.kernels),
                        fs,
                        fidxs,
                        fcoords,
                    ),
                )
            end
        end
    end
    sort!(fams)
    return LoweredAction(out_terms, fams, has_indices, has_kernels, has_self_conj, has_reg)
end

function _resolve_lowered_target(
    action::LoweredAction, target::Union{Nothing,FieldFamily}
)::FieldFamily{Mixed}
    if target === nothing
        length(action.families) == 1 || throw(
            ArgumentError(
                "multi-family action with families $([name(f) for f in action.families]) requires an explicit `target` keyword",
            ),
        )
        return only(action.families)
    end
    tf = promote_family(Mixed, target)
    tf in action.families || throw(
        ArgumentError("target field family $(name(target)) is not present in the action"),
    )
    return tf
end

function _external_fields_for_target(target::FieldFamily{Mixed})
    if is_bosonic(target)
        return target[Quantum], target[Classical]
    else
        return target[One], target[Two]
    end
end

function _target_sample_indices(
    action::LoweredAction, target::FieldFamily{Mixed}
)::Vector{SymIndex}
    for term in action.terms
        for (i, f) in enumerate(term.fields)
            if isequal(field_family(f), target) && !isempty(term.field_indices[i])
                return term.field_indices[i]
            end
        end
    end
    return SymIndex[]
end

function _make_external_indices(
    sample::Vector{SymIndex}
)::Tuple{Vector{SymIndex},Vector{SymIndex}}
    isempty(sample) && return (SymIndex[], SymIndex[])
    if length(sample) == 1
        sp = sample[1].space
        return (
            SymIndex[SymIndex(:a, sp, EXTERNAL_COPY_ID)],
            SymIndex[SymIndex(:b, sp, EXTERNAL_COPY_ID)],
        )
    end
    out_idxs = SymIndex[
        SymIndex(Symbol(:a, k), sample[k].space, EXTERNAL_COPY_ID) for
        k in eachindex(sample)
    ]
    in_idxs = SymIndex[
        SymIndex(Symbol(:b, k), sample[k].space, EXTERNAL_COPY_ID) for
        k in eachindex(sample)
    ]
    return (out_idxs, in_idxs)
end

#########################
#  WeightedFourierDiagrams
#########################

"""
    WeightedFourierDiagrams{S<:Statistics}

Unified momentum-space diagram collection whose contributions carry full [`TensorExpr`](@ref)
weights (encompassing exact rational coefficients, multivariate [`DimPoly`](@ref) factors,
and symbolic internal-symmetry tensors) alongside derivative kinematics and non-local
`VertexFactor` arguments.
"""
struct WeightedFourierDiagrams{S<:Statistics}
    diagrams::Dict{FourierDiagram{S,Nothing},Vector{FourierContribution{TensorExpr}}}
end

function WeightedFourierDiagrams{S}() where {S<:Statistics}
    K = FourierDiagram{S,Nothing}
    return WeightedFourierDiagrams{S}(Dict{K,Vector{FourierContribution{TensorExpr}}}())
end

function SmallCollections.default(::Type{WeightedFourierDiagrams{S}}) where {S<:Statistics}
    return WeightedFourierDiagrams{S}()
end

Base.length(c::WeightedFourierDiagrams) = length(c.diagrams)
Base.isempty(c::WeightedFourierDiagrams) = isempty(c.diagrams)
Base.iszero(c::WeightedFourierDiagrams) = isempty(c.diagrams)
Base.iterate(c::WeightedFourierDiagrams) = iterate(c.diagrams)
Base.iterate(c::WeightedFourierDiagrams, state) = iterate(c.diagrams, state)
Base.pairs(c::WeightedFourierDiagrams) = pairs(c.diagrams)
function Base.eltype(::Type{WeightedFourierDiagrams{S}}) where {S<:Statistics}
    return Pair{FourierDiagram{S,Nothing},Vector{FourierContribution{TensorExpr}}}
end
function Base.isequal(
    a::WeightedFourierDiagrams{S}, b::WeightedFourierDiagrams{S}
) where {S}
    return isequal(a.diagrams, b.diagrams)
end
Base.:(==)(a::WeightedFourierDiagrams, b::WeightedFourierDiagrams) = isequal(a, b)
function Base.hash(c::WeightedFourierDiagrams, h::UInt)
    return hash(WeightedFourierDiagrams, hash(c.diagrams, h))
end

function _push_weighted_fourier!(
    collection::WeightedFourierDiagrams{S},
    graph::FourierDiagram{S,Nothing},
    weight::TensorExpr,
    kinematic::MomentumPolynomial{ComplexRationals},
    vfs::Vector{VertexFactor},
) where {S<:Statistics}
    iszero(weight) && return collection
    contributions = get!(collection.diagrams, graph) do
        return FourierContribution{TensorExpr}[]
    end
    for i in eachindex(contributions)
        existing = contributions[i]
        isequal(existing.kinematic, kinematic) || continue
        isequal(existing.vertex_factors, vfs) || continue
        combined = existing.weight + weight
        if iszero(combined)
            deleteat!(contributions, i)
            isempty(contributions) && delete!(collection.diagrams, graph)
        else
            contributions[i] = FourierContribution{TensorExpr}(combined, kinematic, vfs)
        end
        return collection
    end
    push!(contributions, FourierContribution{TensorExpr}(weight, kinematic, vfs))
    return collection
end

function _scope_index(idx::SymIndex, v::Int)::SymIndex
    return with_copy_id(idx, v)
end

function _scope_tensor_atom(t::TensorAtom, v::Int)::TensorAtom
    return TensorAtom(
        t.species,
        t.name,
        SymIndex[_scope_index(i, v) for i in t.indices];
        edge_id=t.edge_id,
        mom1=t.mom1,
        mom2=t.mom2,
        symmetry=t.symmetry,
    )
end

function _build_kernel_vertex_factors(
    term::LoweredVertexTerm, leg_signed_momenta::Vector{LinearMomentum}
)::Vector{VertexFactor}
    isempty(term.kernels) && return VertexFactor[]
    out = VertexFactor[]
    sizehint!(out, length(term.kernels))
    for k in term.kernels
        if length(k.args) == 1 &&
            length(k.args[1].terms) == 2 &&
            (
                (
                    k.args[1].terms[1].second == Int8(1) &&
                    k.args[1].terms[2].second == Int8(-1)
                ) || (
                    k.args[1].terms[1].second == Int8(-1) &&
                    k.args[1].terms[2].second == Int8(1)
                )
            )
            # Bilocal transfer kernel V(x - y) or V(y - x): sum signed momenta at the +1 site.
            pos_sym = if k.args[1].terms[1].second == Int8(1)
                k.args[1].terms[1].first
            else
                k.args[1].terms[2].first
            end
            site_x = CoordExpr(pos_sym)
            q = nothing
            for s in eachindex(term.field_coords)
                isequal(term.field_coords[s], site_x) || continue
                p_s = leg_signed_momenta[s]
                q = q === nothing ? p_s : (q + p_s)
            end
            q === nothing && throw(
                ArgumentError(
                    "kernel $(k) site $(site_x) does not match any field coordinate in vertex",
                ),
            )
            q_canon = k.symmetric ? _canonicalize_momentum_sign(q) : q
            push!(out, VertexFactor(k.name, LinearMomentum[q_canon]))
        else
            # General multi-point kernel U(x_1, ..., x_m): total signed momentum at each coordinate arg.
            arg_moms = LinearMomentum[]
            sizehint!(arg_moms, length(k.args))
            for arg_c in k.args
                q = nothing
                for s in eachindex(term.field_coords)
                    isequal(term.field_coords[s], arg_c) || continue
                    p_s = leg_signed_momenta[s]
                    q = q === nothing ? p_s : (q + p_s)
                end
                q === nothing && throw(
                    ArgumentError(
                        "kernel $(k) argument $(arg_c) does not match any field coordinate in vertex",
                    ),
                )
                push!(arg_moms, q)
            end
            push!(out, VertexFactor(k.name, arg_moms))
        end
    end
    return out
end

function _contract_pairing_index_tensor(
    slots::Vector{NTuple{4,Int}},
    vertex_terms::Vector{LoweredVertexTerm},
    ext_out_indices::Vector{SymIndex},
    ext_in_indices::Vector{SymIndex},
    scalar_coeff::ComplexRationals,
)::TensorExpr
    O = length(vertex_terms)
    dim_acc = DimPoly(scalar_coeff)
    atoms = TensorAtom[]
    contracted = Set{SymIndex}()

    for v in 1:O
        vt = vertex_terms[v]
        dim_acc = dim_acc * vt.dimpoly
        for ta in vt.tensors
            scoped = _scope_tensor_atom(ta, v)
            push!(atoms, scoped)
            for idx in scoped.indices
                push!(contracted, idx)
            end
        end
    end

    for (v_out, s_out, v_in, s_in) in slots
        out_idxs = if v_out == 0
            ext_out_indices
        else
            SymIndex[_scope_index(i, v_out) for i in vertex_terms[v_out].field_indices[s_out]]
        end
        in_idxs = if v_in == 0
            ext_in_indices
        else
            SymIndex[_scope_index(i, v_in) for i in vertex_terms[v_in].field_indices[s_in]]
        end
        length(out_idxs) == length(in_idxs) || throw(
            ArgumentError(
                "propagator contraction connects mismatched index counts ($(length(out_idxs)) vs $(length(in_idxs)))",
            ),
        )
        for r in eachindex(out_idxs)
            push!(atoms, tensor_atom(Delta(out_idxs[r], in_idxs[r])))
            out_idxs[r].copy_id != EXTERNAL_COPY_ID && push!(contracted, out_idxs[r])
            in_idxs[r].copy_id != EXTERNAL_COPY_ID && push!(contracted, in_idxs[r])
        end
    end

    raw = TensorExpr(Pair{Vector{TensorAtom},DimPoly}[atoms => dim_acc])
    return isempty(atoms) ? raw : contract_tensors(raw, contracted)
end

function _evaluate_lowered_routed_factors(
    routed::FourierDiagram{Mixed,Nothing},
    stripped_diagram::Diagram{Mixed},
    decorated::Vector{Edge{Mixed}},
    slots::Vector{NTuple{4,Int}},
    vertex_terms::Vector{LoweredVertexTerm},
    O::Int,
    E::Int,
)
    decorated_diagram = Diagram(copy(decorated), topology(stripped_diagram))
    decorated_routed = FourierDiagram{Mixed,Nothing}(
        decorated_diagram,
        routed.basis,
        routed.edge_momenta,
        routed.external_count,
        routed.loop_count,
        nothing,
    )
    lowered = lower_fourier_derivatives(decorated_routed)

    vfs = VertexFactor[]
    if any(vt -> !isempty(vt.kernels), vertex_terms)
        leg_signed_moms = [
            Vector{LinearMomentum}(undef, length(vertex_terms[v].fields)) for v in 1:O
        ]
        @inbounds for i in 1:E
            v_out, s_out, v_in, s_in = slots[i]
            p = routed.edge_momenta[i]
            # Momentum flows into `in` (+p, barred) and out of `out` (-p, unbarred).
            if v_out > 0
                leg_signed_moms[v_out][s_out] = -p
            end
            if v_in > 0
                leg_signed_moms[v_in][s_in] = p
            end
        end
        for v in 1:O
            append!(vfs, _build_kernel_vertex_factors(vertex_terms[v], leg_signed_moms[v]))
        end
        if length(vfs) > 1
            sort!(vfs; lt=_vertex_factor_isless)
        end
    end
    return kinematic_factor(lowered), vfs
end

function _push_lowered_parallel_perms!(
    out::WeightedFourierDiagrams{Mixed},
    routed::FourierDiagram{Mixed,Nothing},
    stripped_diagram::Diagram{Mixed},
    base_decorated::Vector{Edge{Mixed}},
    base_slots::Vector{NTuple{4,Int}},
    perm_decorated::Vector{Edge{Mixed}},
    perm_slots::Vector{NTuple{4,Int}},
    groups::Vector{UnitRange{Int}},
    group_idx::Int,
    vertex_terms::Vector{LoweredVertexTerm},
    O::Int,
    E::Int,
    weight::TensorExpr,
)::Nothing
    if group_idx > length(groups)
        kinematic, vfs = _evaluate_lowered_routed_factors(
            routed, stripped_diagram, perm_decorated, perm_slots, vertex_terms, O, E
        )
        _push_weighted_fourier!(out, routed, weight, kinematic, vfs)
        return nothing
    end
    g = groups[group_idx]
    offset = first(g) - 1
    for p in Combinatorics.permutations(1:length(g))
        @inbounds for k in eachindex(p)
            src = offset + p[k]
            dst = offset + k
            perm_decorated[dst] = base_decorated[src]
            perm_slots[dst] = base_slots[src]
        end
        _push_lowered_parallel_perms!(
            out,
            routed,
            stripped_diagram,
            base_decorated,
            base_slots,
            perm_decorated,
            perm_slots,
            groups,
            group_idx + 1,
            vertex_terms,
            O,
            E,
            weight,
        )
    end
    return nothing
end

function _route_and_push_lowered_pairing!(
    out::WeightedFourierDiagrams{Mixed},
    contractions_vec::Vector{Contraction{Mixed}},
    edge_local_slots::Vector{Tuple{UInt8,UInt8}},
    vertex_terms::Vector{LoweredVertexTerm},
    ext_out_indices::Vector{SymIndex},
    ext_in_indices::Vector{SymIndex},
    O::Int,
    E::Int,
    coeff_exact::ExactScalar,
    simplify::Bool,
)::Nothing
    scalar_coeff = to_complex_rational(coeff_exact)
    iszero(scalar_coeff) && return nothing

    final_contractions, simp_sign = if simplify
        advanced_to_retarded(contractions_vec, 1)
    else
        contractions_vec, 1
    end
    iszero(simp_sign) && return nothing
    eff_coeff = simp_sign == 1 ? scalar_coeff : -scalar_coeff

    decorated = Vector{Edge{Mixed}}(undef, E)
    stripped = Vector{Edge{Mixed}}(undef, E)
    slots = Vector{NTuple{4,Int}}(undef, E)
    @inbounds for i in 1:E
        c_orig = contractions_vec[i]
        c_fin = final_contractions[i]
        edge = Edge(c_fin)
        decorated[i] = edge
        stripped[i] = _without_derivatives(edge)
        p_out, p_in = positions(c_orig)
        v_out = is_bulk(p_out) ? Int(index(p_out)) : 0
        v_in = is_bulk(p_in) ? Int(index(p_in)) : 0
        su, sb = edge_local_slots[i]
        slots[i] = (v_out, Int(su), v_in, Int(sb))
    end

    weight = _contract_pairing_index_tensor(
        slots, vertex_terms, ext_out_indices, ext_in_indices, eff_coeff
    )
    iszero(weight) && return nothing

    graph_positions = canonicalization_positions(stripped)
    physical_permutation, _, _, _ = canonicalization_permutations(stripped, graph_positions)
    mapping = make_permutation_dict(physical_permutation, graph_positions, stripped)

    @inbounds for i in 1:E
        decorated[i] = _relabel_fourier_edge(decorated[i], mapping)
        stripped[i] = _relabel_fourier_edge(stripped[i], mapping)
    end
    _sort_fourier_source_with_slots!(stripped, decorated, slots)

    stripped_diagram = Diagram(stripped)
    routed = _routing_only_fourier_diagram(stripped_diagram)

    groups = UnitRange{Int}[]
    n_perms = 1
    i = 1
    while i <= E
        j = i
        while j < E && isequal(stripped[j + 1], stripped[i])
            j += 1
        end
        if j > i
            push!(groups, i:j)
            n_perms *= factorial(j - i + 1)
        end
        i = j + 1
    end

    if isempty(groups)
        kinematic, vfs = _evaluate_lowered_routed_factors(
            routed, stripped_diagram, decorated, slots, vertex_terms, O, E
        )
        _push_weighted_fourier!(out, routed, weight, kinematic, vfs)
    else
        avg_weight = (1 // n_perms) * weight
        _push_lowered_parallel_perms!(
            out,
            routed,
            stripped_diagram,
            decorated,
            slots,
            copy(decorated),
            copy(slots),
            groups,
            1,
            vertex_terms,
            O,
            E,
            avg_weight,
        )
    end
    return nothing
end

# Slot-tracked general Wick matcher for self-conjugate (real / Majorana) fields and 2PI vacuum graphs.
function _foreach_slot_general_matching!(
    f::F,
    partners::Vector{Vector{Tuple{Int,Contraction{Mixed},Int,Int}}},
    seq::Vector{Field{Mixed}},
    seq_slots::Vector{UInt8},
    contractions::Vector{Contraction{Mixed}},
    edge_slots::Vector{Tuple{UInt8,UInt8}},
    order_seq::Vector{Int},
    used::Vector{Bool},
    pair_idx::Int,
    E::Int,
    start_i::Int,
) where {F}
    if pair_idx > E
        f(contractions, edge_slots, Int8(_general_pairing_sign(Mixed, seq, order_seq)))
        return nothing
    end
    first_free = start_i
    n = length(used)
    @inbounds while first_free <= n && used[first_free]
        first_free += 1
    end
    first_free > n && return nothing

    used[first_free] = true
    @inbounds for (j, contraction, out_idx, in_idx) in partners[first_free]
        used[j] && continue
        used[j] = true
        contractions[pair_idx] = contraction
        edge_slots[pair_idx] = (seq_slots[out_idx], seq_slots[in_idx])
        order_seq[2 * pair_idx - 1] = out_idx
        order_seq[2 * pair_idx] = in_idx
        _foreach_slot_general_matching!(
            f,
            partners,
            seq,
            seq_slots,
            contractions,
            edge_slots,
            order_seq,
            used,
            pair_idx + 1,
            E,
            first_free + 1,
        )
        used[j] = false
    end
    used[first_free] = false
    return nothing
end

function _contract_lowered_component!(
    out::WeightedFourierDiagrams{Mixed},
    ext_out::Field{Mixed},
    ext_in::Field{Mixed},
    ext_coeff::Number,
    action::LoweredAction,
    ext_out_indices::Vector{SymIndex},
    ext_in_indices::Vector{SymIndex},
    O::Int;
    regularise::Bool,
    _set_reg_to_zero::Bool,
    simplify::Bool,
)
    base_prefactor =
        exact_scalar(wick_prefactor(ComplexRationals, O)) * exact_scalar(ext_coeff)
    nterms = length(action.terms)
    vertex_terms = Vector{LoweredVertexTerm}(undef, O)

    for exponents in Combinatorics.multiexponents(nterms, O)
        idxs = indices_from_counts(exponents)
        mult = Combinatorics.multinomial(exponents...)
        term_coeff = exact_scalar(mult)
        total_legs = 2
        @inbounds for v in 1:O
            vt = action.terms[idxs[v]]
            vertex_terms[v] = vt
            term_coeff = term_coeff * vt.coeff
            total_legs += length(vt.fields)
        end
        (iszero(term_coeff) || isodd(total_legs)) && continue
        E = total_legs ÷ 2
        term_prefactor = base_prefactor * exact_scalar(im^E) * term_coeff

        seq = Vector{Field{Mixed}}(undef, total_legs)
        seq_slots = Vector{UInt8}(undef, total_legs)
        seq[1] = ext_out
        seq[2] = ext_in
        seq_slots[1] = UInt8(0)
        seq_slots[2] = UInt8(0)
        pos_cursor = 2
        @inbounds for v in 1:O
            vt = vertex_terms[v]
            bulk_pos = Bulk(v)
            for s in eachindex(vt.fields)
                pos_cursor += 1
                seq[pos_cursor] = vt.fields[s](bulk_pos)
                seq_slots[pos_cursor] = UInt8(s)
            end
        end

        if action.has_self_conjugate || any(is_self_conjugate, seq)
            partners = _general_wick_partners(
                seq;
                regularise,
                _set_reg_to_zero,
                skip_external_pair=true,
                physical=true,
                anomalous=false,
            )
            contractions_buf = Vector{Contraction{Mixed}}(undef, E)
            slots_buf = Vector{Tuple{UInt8,UInt8}}(undef, E)
            order_buf = Vector{Int}(undef, total_legs)
            used = fill(false, total_legs)
            _foreach_slot_general_matching!(
                partners,
                seq,
                seq_slots,
                contractions_buf,
                slots_buf,
                order_buf,
                used,
                1,
                E,
                1,
            ) do contractions_vec, edge_local_slots, sign
                passes_wick_filters(contractions_vec) || return nothing
                c_copy = copy(contractions_vec)
                s_copy = copy(edge_local_slots)
                _route_and_push_lowered_pairing!(
                    out,
                    c_copy,
                    s_copy,
                    vertex_terms,
                    ext_out_indices,
                    ext_in_indices,
                    O,
                    E,
                    term_prefactor * Int(sign),
                    simplify,
                )
                return nothing
            end
        else
            u_indices = Int[]
            b_indices = Int[]
            sizehint!(u_indices, E)
            sizehint!(b_indices, E)
            for i in eachindex(seq)
                if is_unbarred(seq[i])
                    push!(u_indices, i)
                else
                    push!(b_indices, i)
                end
            end
            (length(u_indices) == E && length(b_indices) == E) || continue

            ref_order = Vector{Int}(undef, 2E)
            copyto!(ref_order, 1, u_indices, 1, E)
            copyto!(ref_order, E + 1, b_indices, 1, E)
            init_sign = _sequence_pairing_sign(Mixed, seq, ref_order)

            destroys = Field{Mixed}[seq[i] for i in u_indices]
            destroy_slots = UInt8[seq_slots[i] for i in u_indices]
            rev_b = reverse(b_indices)
            creates = Field{Mixed}[seq[i] for i in rev_b]
            create_slots = UInt8[seq_slots[i] for i in rev_b]

            problem, lookup, transport = _gc_build_slot_wick_problem(
                destroys,
                creates,
                destroy_slots,
                create_slots,
                E;
                regularise,
                _set_reg_to_zero,
                causal_pruning=true,
                skip_external_pair=true,
            )
            completions, _ = generation_statistics(problem, AnyConnectivity, transport)
            for completion in completions
                iszero(completion.weight) && continue
                contractions_vec, edge_local_slots = _gc_completion_slot_contractions(
                    completion.port_edges, lookup, E
                )
                passes_wick_filters(contractions_vec) || continue
                _route_and_push_lowered_pairing!(
                    out,
                    contractions_vec,
                    edge_local_slots,
                    vertex_terms,
                    ext_out_indices,
                    ext_in_indices,
                    O,
                    E,
                    term_prefactor * (Int(init_sign) * Int(completion.weight)),
                    simplify,
                )
            end
        end
    end
    return out
end

function _action_parameter(action::LoweredAction)::ParameterMonomial
    ps = unique(t.param for t in action.terms)
    length(ps) == 1 && return only(ps)
    return throw(
        ArgumentError(
            "action contains multiple distinct coupling monomials $(ps); evaluate each coupling sector separately (e.g. via `substitute`) or pass a single-coupling action",
        ),
    )
end

function _ext_pair_from_mul(ext_mul::QMul{C,Mixed}) where {C<:Number}
    length(ext_mul.args_nc) == 2 ||
        throw(ArgumentError("expected a two-field external product"))
    f1, f2 = ext_mul.args_nc[1], ext_mul.args_nc[2]
    if is_self_conjugate(f1)
        if is_out(position(f1))
            return f1, f2, ext_mul.arg_c
        else
            sign = exchange_sign(Mixed, f1, f2)
            return f2, f1, sign == 1 ? ext_mul.arg_c : -ext_mul.arg_c
        end
    elseif is_unbarred(f1) && is_barred(f2)
        return f1, f2, ext_mul.arg_c
    elseif is_unbarred(f2) && is_barred(f1)
        sign = exchange_sign(Mixed, f1, f2)
        return f2, f1, sign == 1 ? ext_mul.arg_c : -ext_mul.arg_c
    else
        throw(ArgumentError("external product must have compatible endpoints"))
    end
end

function propagator(
    S::QExpr,
    O::Int;
    target::Union{Nothing,FieldFamily}=nothing,
    simplify::Bool=true,
    preserve_regularisation::Bool=true,
)::DressedPropagator{WeightedFourierDiagrams{Mixed},Mixed,Nothing}
    O >= 1 || throw(ArgumentError("perturbation order must be a positive Int, got $O"))
    action = lower_action(S)
    selected_target = _resolve_lowered_target(action, target)
    f1, f2 = _external_fields_for_target(selected_target)
    keldysh_ext, retarded_ext, advanced_ext = propagator_external_products(Mixed, f1, f2)
    ext_out_indices, ext_in_indices = _make_external_indices(
        _target_sample_indices(action, selected_target)
    )

    regularise = action.has_regularisation
    _set_reg_to_zero = !preserve_regularisation
    eff_simplify = simplify && !action.has_kernels

    keldysh = WeightedFourierDiagrams{Mixed}()
    retarded = WeightedFourierDiagrams{Mixed}()
    advanced = WeightedFourierDiagrams{Mixed}()

    for (dest, ext_mul) in
        ((keldysh, keldysh_ext), (retarded, retarded_ext), (advanced, advanced_ext))
        ext_out, ext_in, ext_coeff = _ext_pair_from_mul(ext_mul)
        _contract_lowered_component!(
            dest,
            ext_out,
            ext_in,
            ext_coeff,
            action,
            ext_out_indices,
            ext_in_indices,
            O;
            regularise,
            _set_reg_to_zero,
            simplify=eff_simplify,
        )
    end

    return DressedPropagator(
        keldysh,
        retarded,
        advanced,
        O,
        _action_parameter(action)^O,
        selected_target,
        nothing,
    )
end

function _construct_weighted_self_energy!(
    self_energy::SmallCollections.SmallDict,
    diagrams::WeightedFourierDiagrams{Mixed},
    skeleton::Bool,
)
    for (graph, contributions) in diagrams
        coordinate_edges = contractions(graph.coordinate)
        is_irreducible(coordinate_edges) || continue

        external_types = Dict{Symbol,PropagatorType.T}()
        for edge in coordinate_edges
            external_types[position_category(edge)] = propagator_type(edge)
        end
        if is_keldysh(external_types[:out]) && is_keldysh(external_types[:in])
            continue
        end

        component = self_energy_type(Mixed, external_types)
        amputated = _amputate_fourier_graph(graph)
        if skeleton
            is_two_particle_irreducible(contractions(amputated.coordinate)) || continue
        end
        for contribution in contributions
            _push_weighted_fourier!(
                self_energy[component],
                amputated,
                contribution.weight,
                contribution.kinematic,
                contribution.vertex_factors,
            )
        end
    end
    return self_energy
end

"""
    self_energy(G::DressedPropagator{WeightedFourierDiagrams{Mixed},Mixed,Nothing}; skeleton=false)
    self_energy(S::QExpr, order::Int; target=nothing, skeleton=false, simplify=true, preserve_regularisation=true)

Extract the 1PI (or 2PI-irreducible `skeleton=true`) momentum-space self-energy from a
dressed propagator or directly from a `QExpr` action.
"""
function self_energy(
    G::DressedPropagator{WeightedFourierDiagrams{Mixed},Mixed,Nothing}; skeleton::Bool=false
)::SelfEnergy{WeightedFourierDiagrams{Mixed},Mixed,Nothing}
    D = WeightedFourierDiagrams{Mixed}
    se = SmallCollections.SmallDict{3,PropagatorType.T,D}((
        PropagatorType.Advanced => D(),
        PropagatorType.Retarded => D(),
        PropagatorType.Keldysh => D(),
    ))
    _construct_weighted_self_energy!(se, G.keldysh, skeleton)
    return SelfEnergy(
        se[PropagatorType.Keldysh],
        se[PropagatorType.Retarded],
        se[PropagatorType.Advanced],
        G.order,
        G.parameter,
        G.target,
        nothing,
    )
end

function self_energy(
    S::QExpr,
    O::Int;
    target::Union{Nothing,FieldFamily}=nothing,
    skeleton::Bool=false,
    simplify::Bool=true,
    preserve_regularisation::Bool=true,
)::SelfEnergy{WeightedFourierDiagrams{Mixed},Mixed,Nothing}
    G = propagator(S, O; target, simplify, preserve_regularisation)
    return self_energy(G; skeleton)
end

#########################
#  Symbolic 2PI Effective Action & Differentiation
#########################

"""2PI vacuum diagram retaining edge-level `SymIndex` slots and uncontracted vertex `TensorExpr`."""
struct SymbolicTwoPIDiagram{S<:Statistics}
    contractions::Vector{Contraction{S}}
    topology::Vector{Int}
    edge_indices::Vector{Tuple{Vector{SymIndex},Vector{SymIndex}}}
    vertex_tensor::TensorExpr
    cached_hash::UInt
end

function SymbolicTwoPIDiagram(
    contractions::Vector{Contraction{S}},
    topology::Vector{Int},
    edge_indices::Vector{Tuple{Vector{SymIndex},Vector{SymIndex}}},
    vertex_tensor::TensorExpr,
) where {S<:Statistics}
    h = hash(vertex_tensor, hash(edge_indices, hash(contractions)))
    return SymbolicTwoPIDiagram{S}(contractions, topology, edge_indices, vertex_tensor, h)
end

function Base.isequal(a::SymbolicTwoPIDiagram{S}, b::SymbolicTwoPIDiagram{S}) where {S}
    return a.cached_hash == b.cached_hash &&
           isequal(a.contractions, b.contractions) &&
           isequal(a.edge_indices, b.edge_indices) &&
           isequal(a.vertex_tensor, b.vertex_tensor)
end
Base.:(==)(a::SymbolicTwoPIDiagram, b::SymbolicTwoPIDiagram) = isequal(a, b)
function Base.hash(d::SymbolicTwoPIDiagram, h::UInt)
    return hash(SymbolicTwoPIDiagram, hash(d.cached_hash, h))
end

"""2PI effective action `Γ₂` generated directly from a `QExpr` with exact symbolic index tensors."""
struct SymbolicTwoPIAction{S<:Statistics}
    diagrams::Dict{SymbolicTwoPIDiagram{S},TensorExpr}
    order::Int
    parameter::ParameterMonomial
    families::Vector{FieldFamily{S}}
end

order(Γ::SymbolicTwoPIAction) = Γ.order
statistics(::SymbolicTwoPIAction{S}) where {S} = S
parameters(Γ::SymbolicTwoPIAction) = Γ.parameter
field_families(Γ::SymbolicTwoPIAction) = copy(Γ.families)
Base.length(Γ::SymbolicTwoPIAction) = length(Γ.diagrams)
Base.isempty(Γ::SymbolicTwoPIAction) = isempty(Γ.diagrams)
Base.iszero(Γ::SymbolicTwoPIAction) = isempty(Γ.diagrams)
Base.iterate(Γ::SymbolicTwoPIAction) = iterate(Γ.diagrams)
Base.iterate(Γ::SymbolicTwoPIAction, state) = iterate(Γ.diagrams, state)
Base.pairs(Γ::SymbolicTwoPIAction) = pairs(Γ.diagrams)
function Base.isequal(a::SymbolicTwoPIAction{S}, b::SymbolicTwoPIAction{S}) where {S}
    return a.order == b.order &&
           isequal(a.parameter, b.parameter) &&
           isequal(a.families, b.families) &&
           isequal(a.diagrams, b.diagrams)
end
Base.:(==)(a::SymbolicTwoPIAction, b::SymbolicTwoPIAction) = isequal(a, b)
function Base.hash(Γ::SymbolicTwoPIAction, h::UInt)
    return hash(
        SymbolicTwoPIAction,
        hash(Γ.diagrams, hash(Γ.families, hash(Γ.parameter, hash(Γ.order, h)))),
    )
end

"""2PI self-energy obtained by functional differentiation of a [`SymbolicTwoPIAction`](@ref)."""
struct SymbolicTwoPISelfEnergy{S<:Statistics}
    diagrams::Dict{TwoPISelfEnergyDiagram{S},TensorExpr}
    order::Int
    parameter::ParameterMonomial
    target::FieldFamily{S}
    channel::Symbol
end

order(Σ::SymbolicTwoPISelfEnergy) = Σ.order
statistics(::SymbolicTwoPISelfEnergy{S}) where {S} = S
parameters(Σ::SymbolicTwoPISelfEnergy) = Σ.parameter
target_family(Σ::SymbolicTwoPISelfEnergy) = Σ.target
Base.length(Σ::SymbolicTwoPISelfEnergy) = length(Σ.diagrams)
Base.isempty(Σ::SymbolicTwoPISelfEnergy) = isempty(Σ.diagrams)
Base.iszero(Σ::SymbolicTwoPISelfEnergy) = isempty(Σ.diagrams)
Base.iterate(Σ::SymbolicTwoPISelfEnergy) = iterate(Σ.diagrams)
Base.iterate(Σ::SymbolicTwoPISelfEnergy, state) = iterate(Σ.diagrams, state)
Base.pairs(Σ::SymbolicTwoPISelfEnergy) = pairs(Σ.diagrams)
function Base.isequal(
    a::SymbolicTwoPISelfEnergy{S}, b::SymbolicTwoPISelfEnergy{S}
) where {S}
    return a.order == b.order &&
           a.channel === b.channel &&
           isequal(a.target, b.target) &&
           isequal(a.parameter, b.parameter) &&
           isequal(a.diagrams, b.diagrams)
end
Base.:(==)(a::SymbolicTwoPISelfEnergy, b::SymbolicTwoPISelfEnergy) = isequal(a, b)
function Base.hash(Σ::SymbolicTwoPISelfEnergy, h::UInt)
    return hash(
        SymbolicTwoPISelfEnergy,
        hash(
            Σ.diagrams, hash(Σ.parameter, hash(Σ.target, hash(Σ.channel, hash(Σ.order, h))))
        ),
    )
end

function _contract_symbolic_twopi_vacuum(
    edge_indices::Vector{Tuple{Vector{SymIndex},Vector{SymIndex}}},
    vertex_tensor::TensorExpr,
)::TensorExpr
    atoms = TensorAtom[]
    contracted = Set{SymIndex}()
    for (ts, _) in vertex_tensor.terms
        for a in ts
            for idx in a.indices
                idx.copy_id != EXTERNAL_COPY_ID && push!(contracted, idx)
            end
        end
    end
    for (o_idxs, i_idxs) in edge_indices
        for r in eachindex(o_idxs)
            push!(atoms, tensor_atom(Delta(o_idxs[r], i_idxs[r])))
            push!(contracted, o_idxs[r])
            push!(contracted, i_idxs[r])
        end
    end
    isempty(atoms) && return vertex_tensor
    prod_expr =
        vertex_tensor * TensorExpr(Pair{Vector{TensorAtom},DimPoly}[atoms => one(DimPoly)])
    return contract_tensors(prod_expr, contracted)
end

function _relabel_sym_index_copy(
    idx::SymIndex, physical_map::Dict{Position,Position}
)::SymIndex
    idx.copy_id == EXTERNAL_COPY_ID && return idx
    old_pos = Bulk(Int(idx.copy_id))
    new_pos = get(physical_map, old_pos, old_pos)
    return with_copy_id(idx, Int(index(new_pos)))
end

function _relabel_tensor_expr_copies(
    t::TensorExpr, physical_map::Dict{Position,Position}
)::TensorExpr
    isempty(t.terms) && return t
    raw = Pair{Vector{TensorAtom},DimPoly}[]
    sizehint!(raw, length(t.terms))
    for (atoms, p) in t.terms
        new_atoms = TensorAtom[
            TensorAtom(
                a.species,
                a.name,
                SymIndex[_relabel_sym_index_copy(i, physical_map) for i in a.indices];
                edge_id=a.edge_id,
                mom1=a.mom1,
                mom2=a.mom2,
                symmetry=a.symmetry,
            ) for a in atoms
        ]
        push!(raw, new_atoms => p)
    end
    return TensorExpr(raw)
end

function _cut_symbolic_twopi_edge_tensor(
    d::SymbolicTwoPIDiagram,
    cut_index::Int,
    ext_out_indices::Vector{SymIndex},
    ext_in_indices::Vector{SymIndex};
    reversed::Bool=false,
)::TensorExpr
    atoms = TensorAtom[]
    contracted = Set{SymIndex}()
    for (ts, _) in d.vertex_tensor.terms
        for a in ts
            for idx in a.indices
                idx.copy_id != EXTERNAL_COPY_ID && push!(contracted, idx)
            end
        end
    end
    for (k, (o_idxs, i_idxs)) in enumerate(d.edge_indices)
        isempty(o_idxs) && continue
        for r in eachindex(o_idxs)
            push!(contracted, o_idxs[r])
            push!(contracted, i_idxs[r])
            if k == cut_index
                row_idx, col_idx =
                    reversed ? (o_idxs[r], i_idxs[r]) : (i_idxs[r], o_idxs[r])
                push!(atoms, tensor_atom(Delta(row_idx, ext_out_indices[r])))
                push!(atoms, tensor_atom(Delta(col_idx, ext_in_indices[r])))
            else
                push!(atoms, tensor_atom(Delta(o_idxs[r], i_idxs[r])))
            end
        end
    end
    isempty(atoms) && return d.vertex_tensor
    prod_expr =
        d.vertex_tensor *
        TensorExpr(Pair{Vector{TensorAtom},DimPoly}[atoms => one(DimPoly)])
    return contract_tensors(prod_expr, contracted)
end

"""
    twopi_action(S::QExpr, order::Int; anomalous=false)

Generate the order-`order` 2PI effective action `Γ₂` directly from a `QExpr` action,
preserving edge-level internal indices and uncontracted vertex tensors for exact functional
differentiation via [`self_energy`](@ref).
"""
function twopi_action(S::QExpr, O::Int; anomalous::Bool=false)::SymbolicTwoPIAction{Mixed}
    O >= 1 || throw(ArgumentError("2PI order must be positive, got $O"))
    action = lower_action(S; check_charge=!anomalous)
    action.has_kernels && throw(
        ArgumentError(
            "twopi_action does not yet support non-local kernel or multi-site coordinate vertices",
        ),
    )
    action_param = _action_parameter(action)
    base_prefactor = exact_scalar(wick_prefactor(ComplexRationals, O))
    nterms = length(action.terms)
    vertex_terms = Vector{LoweredVertexTerm}(undef, O)

    acc = Dict{SymbolicTwoPIDiagram{Mixed},TensorExpr}()

    for exponents in Combinatorics.multiexponents(nterms, O)
        idxs = indices_from_counts(exponents)
        mult = Combinatorics.multinomial(exponents...)
        term_coeff = exact_scalar(mult)
        total_legs = 0
        @inbounds for v in 1:O
            vt = action.terms[idxs[v]]
            vertex_terms[v] = vt
            term_coeff = term_coeff * vt.coeff
            total_legs += length(vt.fields)
        end
        (iszero(term_coeff) || isodd(total_legs) || total_legs == 0) && continue
        E = total_legs ÷ 2
        term_prefactor = base_prefactor * exact_scalar(im^E) * term_coeff
        scalar_pref = to_complex_rational(term_prefactor)
        iszero(scalar_pref) && continue

        # Assemble per-copy vertex tensor (uncontracted across propagator lines)
        dim_acc = DimPoly(scalar_pref)
        vt_atoms = TensorAtom[]
        for v in 1:O
            vt = vertex_terms[v]
            dim_acc = dim_acc * vt.dimpoly
            for ta in vt.tensors
                push!(vt_atoms, _scope_tensor_atom(ta, v))
            end
        end
        base_vertex_tensor = TensorExpr(
            Pair{Vector{TensorAtom},DimPoly}[vt_atoms => dim_acc]
        )

        seq = Vector{Field{Mixed}}(undef, total_legs)
        seq_slots = Vector{UInt8}(undef, total_legs)
        cursor = 0
        @inbounds for v in 1:O
            vt = vertex_terms[v]
            bulk_pos = Bulk(v)
            for s in eachindex(vt.fields)
                cursor += 1
                seq[cursor] = vt.fields[s](bulk_pos)
                seq_slots[cursor] = UInt8(s)
            end
        end

        partners = _general_wick_partners(seq; physical=false, anomalous)
        contractions_buf = Vector{Contraction{Mixed}}(undef, E)
        slots_buf = Vector{Tuple{UInt8,UInt8}}(undef, E)
        order_buf = Vector{Int}(undef, total_legs)
        used = fill(false, total_legs)

        _foreach_slot_general_matching!(
            partners, seq, seq_slots, contractions_buf, slots_buf, order_buf, used, 1, E, 1
        ) do contractions_vec, edge_local_slots, sign
            is_two_particle_irreducible(contractions_vec) || return nothing
            raw_c = copy(contractions_vec)
            raw_edges = Tuple{Vector{SymIndex},Vector{SymIndex}}[]
            sizehint!(raw_edges, E)
            for i in 1:E
                c = raw_c[i]
                p_out, p_in = positions(c)
                v_out = Int(index(p_out))
                v_in = Int(index(p_in))
                su, sb = edge_local_slots[i]
                o_idxs = SymIndex[
                    _scope_index(idx, v_out) for
                    idx in vertex_terms[v_out].field_indices[Int(su)]
                ]
                i_idxs = SymIndex[
                    _scope_index(idx, v_in) for
                    idx in vertex_terms[v_in].field_indices[Int(sb)]
                ]
                push!(raw_edges, (o_idxs, i_idxs))
            end

            # Canonicalize contractions while permuting SymIndex copy IDs and endpoints in lockstep.
            graph_positions = canonicalization_positions(raw_c)
            physical_permutation, _, _, _ = canonicalization_permutations(
                raw_c, graph_positions
            )
            physical_map = make_permutation_dict(
                physical_permutation, graph_positions, raw_c
            )
            canon_c = Contraction{Mixed}[
                relabel_bulk_positions(c, physical_map) for c in raw_c
            ]
            relabeled_edges = Tuple{Vector{SymIndex},Vector{SymIndex}}[
                (
                    SymIndex[_relabel_sym_index_copy(idx, physical_map) for idx in o_idxs],
                    SymIndex[_relabel_sym_index_copy(idx, physical_map) for idx in i_idxs],
                ) for (o_idxs, i_idxs) in raw_edges
            ]
            relabeled_vt = _relabel_tensor_expr_copies(base_vertex_tensor, physical_map)

            pre_c = copy(canon_c)
            endpoint_sign = _canonicalize_symmetric_endpoints!(canon_c)
            for i in 1:E
                if !isequal(canon_c[i], pre_c[i])
                    relabeled_edges[i] = (relabeled_edges[i][2], relabeled_edges[i][1])
                end
            end
            perm = sortperm(canon_c; lt=wick_contraction_isless)
            sorted_c = canon_c[perm]
            sorted_e = relabeled_edges[perm]
            topo = topology_signature(sorted_c)

            tot_sign = Int(sign) * Int(endpoint_sign)
            signed_vt = tot_sign == 1 ? relabeled_vt : -relabeled_vt
            vac_weight = _contract_symbolic_twopi_vacuum(sorted_e, signed_vt)
            iszero(vac_weight) && return nothing

            diag_key = SymbolicTwoPIDiagram(sorted_c, topo, sorted_e, relabeled_vt)
            if haskey(acc, diag_key)
                combined = acc[diag_key] + vac_weight
                if iszero(combined)
                    delete!(acc, diag_key)
                else
                    acc[diag_key] = combined
                end
            else
                acc[diag_key] = vac_weight
            end
            return nothing
        end
    end

    return SymbolicTwoPIAction{Mixed}(acc, O, action_param^O, copy(action.families))
end

function _accumulate_symbolic_twopi_cut!(
    acc::Dict{TwoPISelfEnergyDiagram{Mixed},TensorExpr},
    vacuum::SymbolicTwoPIDiagram{Mixed},
    cut_index::Int,
    cut::Contraction{Mixed},
    mult_factor::ComplexRationals,
    target::FieldFamily{Mixed},
    channel::Symbol,
    physical::Bool,
    ext_out_indices::Vector{SymIndex},
    ext_in_indices::Vector{SymIndex};
    reversed::Bool=false,
)
    open_diagram, endpoint_sign = _twopi_canonical_cut(vacuum.contractions, cut_index, cut)
    if physical
        _twopi_nambu_external_is_physical(
            open_diagram.row, open_diagram.column, target, channel
        ) || return nothing
        _twopi_nambu_internal_is_physical(open_diagram.contractions) || return nothing
    end
    cut_tensor = _cut_symbolic_twopi_edge_tensor(
        vacuum, cut_index, ext_out_indices, ext_in_indices; reversed
    )
    iszero(cut_tensor) && return nothing
    eff = endpoint_sign == 1 ? mult_factor : -mult_factor
    contrib = eff * cut_tensor
    combined = haskey(acc, open_diagram) ? (acc[open_diagram] + contrib) : contrib
    if iszero(combined)
        delete!(acc, open_diagram)
    else
        acc[open_diagram] = combined
    end
    return nothing
end

function _sample_edge_indices_for_target(
    Γ::SymbolicTwoPIAction{Mixed}, target::FieldFamily{Mixed}
)::Vector{SymIndex}
    for vacuum in keys(Γ.diagrams)
        for (k, c) in enumerate(vacuum.contractions)
            if isequal(field_family(c.out), target) && !isempty(vacuum.edge_indices[k][1])
                return vacuum.edge_indices[k][1]
            end
        end
    end
    return SymIndex[]
end

"""2x2 Nambu-Gor'kov 2PI self-energy block obtained from a [`SymbolicTwoPIAction`](@ref)."""
struct SymbolicNambuSelfEnergy{S<:Statistics}
    normal::SymbolicTwoPISelfEnergy{S}
    anomalous::SymbolicTwoPISelfEnergy{S}
    anomalous_bar::SymbolicTwoPISelfEnergy{S}
    normal_transpose::SymbolicTwoPISelfEnergy{S}
    order::Int
    parameter::ParameterMonomial
    target::FieldFamily{S}
end

order(Σ::SymbolicNambuSelfEnergy) = Σ.order
statistics(::SymbolicNambuSelfEnergy{S}) where {S} = S
parameters(Σ::SymbolicNambuSelfEnergy) = Σ.parameter
target_family(Σ::SymbolicNambuSelfEnergy) = Σ.target

function Base.isequal(
    a::SymbolicNambuSelfEnergy{S}, b::SymbolicNambuSelfEnergy{S}
) where {S}
    return a.order == b.order &&
           isequal(a.normal, b.normal) &&
           isequal(a.anomalous, b.anomalous) &&
           isequal(a.anomalous_bar, b.anomalous_bar) &&
           isequal(a.normal_transpose, b.normal_transpose) &&
           isequal(a.parameter, b.parameter) &&
           isequal(a.target, b.target)
end
Base.:(==)(a::SymbolicNambuSelfEnergy, b::SymbolicNambuSelfEnergy) = isequal(a, b)
function Base.hash(Σ::SymbolicNambuSelfEnergy, h::UInt)
    return hash(
        SymbolicNambuSelfEnergy,
        hash(
            Σ.target,
            hash(
                Σ.parameter,
                hash(
                    Σ.order,
                    hash(
                        Σ.normal_transpose,
                        hash(Σ.anomalous_bar, hash(Σ.anomalous, hash(Σ.normal, h))),
                    ),
                ),
            ),
        ),
    )
end

function component(Σ::SymbolicNambuSelfEnergy, which::Symbol)
    if which === :normal
        return Σ.normal
    elseif which === :anomalous
        return Σ.anomalous
    elseif which === :anomalous_bar
        return Σ.anomalous_bar
    elseif which === :normal_transpose
        return Σ.normal_transpose
    end
    return throw(
        ArgumentError(
            "unknown SymbolicNambuSelfEnergy component :$which; expected :normal, :anomalous, :anomalous_bar, or :normal_transpose",
        ),
    )
end

function matrix(Σ::SymbolicNambuSelfEnergy{S})::Matrix{SymbolicTwoPISelfEnergy{S}} where {S}
    return SymbolicTwoPISelfEnergy{S}[
        Σ.normal Σ.anomalous
        Σ.anomalous_bar Σ.normal_transpose
    ]
end

function differentiate(
    Γ::SymbolicTwoPIAction{Mixed},
    target_pos::Union{Nothing,FieldFamily}=nothing;
    target::Union{Nothing,FieldFamily}=target_pos,
    physical::Bool=true,
    channel::Symbol=:normal,
)::SymbolicTwoPISelfEnergy{Mixed}
    return self_energy(Γ, target; physical, channel)
end

function large_n_order(
    Σ::SymbolicNambuSelfEnergy; dim::Union{Nothing,Symbol,DimPoly}=nothing
)::Rational{Int}
    vars = Symbol[]
    for blk in (Σ.normal, Σ.anomalous, Σ.anomalous_bar, Σ.normal_transpose)
        for w in values(blk.diagrams)
            _collect_dim_vars!(vars, w)
        end
    end
    sym = _resolve_container_dim(vars, dim, "SymbolicNambuSelfEnergy")
    return max(
        large_n_order(Σ.normal; dim=sym),
        large_n_order(Σ.anomalous; dim=sym),
        large_n_order(Σ.anomalous_bar; dim=sym),
        large_n_order(Σ.normal_transpose; dim=sym),
    )
end

function filter_large_n(
    Σ::SymbolicNambuSelfEnergy{S};
    dim::Union{Nothing,Symbol,DimPoly}=nothing,
    max_subleading::Union{Integer,Rational}=0,
)::SymbolicNambuSelfEnergy{S} where {S<:Statistics}
    max_subleading >= 0 || throw(ArgumentError("max_subleading must be non-negative"))
    vars = Symbol[]
    for blk in (Σ.normal, Σ.anomalous, Σ.anomalous_bar, Σ.normal_transpose)
        for w in values(blk.diagrams)
            _collect_dim_vars!(vars, w)
        end
    end
    sym = _resolve_container_dim(vars, dim, "SymbolicNambuSelfEnergy")
    lead = large_n_order(Σ; dim=sym)
    lead == Rational{Int}(typemin(Int32)) && return Σ
    mp = lead - Rational{Int}(max_subleading)
    _trunc(blk) = begin
        out = Dict{TwoPISelfEnergyDiagram{S},TensorExpr}()
        for (d, w) in blk.diagrams
            t_terms = Pair{Vector{TensorAtom},DimPoly}[]
            for (atoms, p) in w.terms
                tp = truncate_large_n(p, mp; dim=sym)
                iszero(tp) || push!(t_terms, atoms => tp)
            end
            tw = TensorExpr(t_terms)
            iszero(tw) || (out[d] = tw)
        end
        SymbolicTwoPISelfEnergy{S}(out, blk.order, blk.parameter, blk.target, blk.channel)
    end
    return SymbolicNambuSelfEnergy{S}(
        _trunc(Σ.normal),
        _trunc(Σ.anomalous),
        _trunc(Σ.anomalous_bar),
        _trunc(Σ.normal_transpose),
        Σ.order,
        Σ.parameter,
        Σ.target,
    )
end

function evaluate(
    Σ::SymbolicNambuSelfEnergy{S}, subs::Pair...
)::SymbolicNambuSelfEnergy{S} where {S<:Statistics}
    return SymbolicNambuSelfEnergy{S}(
        evaluate(Σ.normal, subs...),
        evaluate(Σ.anomalous, subs...),
        evaluate(Σ.anomalous_bar, subs...),
        evaluate(Σ.normal_transpose, subs...),
        Σ.order,
        Σ.parameter,
        Σ.target,
    )
end

"""
    nambu_self_energy(Γ::SymbolicTwoPIAction[, target]; physical=true)

Differentiate a [`SymbolicTwoPIAction`](@ref) into the full 2x2 Nambu-Gor'kov self-energy
block `(:normal, :anomalous, :anomalous_bar, :normal_transpose)` with respect to `target`.
"""
function nambu_self_energy(
    Γ::SymbolicTwoPIAction{Mixed},
    target_pos::Union{Nothing,FieldFamily}=nothing;
    target::Union{Nothing,FieldFamily}=target_pos,
    physical::Bool=true,
)::SymbolicNambuSelfEnergy{Mixed}
    normal = self_energy(Γ, target; physical, channel=:normal)
    anomalous = self_energy(Γ, target; physical, channel=:anomalous)
    anomalous_bar = self_energy(Γ, target; physical, channel=:anomalous_bar)
    normal_transpose = self_energy(Γ, target; physical, channel=:normal_transpose)
    return SymbolicNambuSelfEnergy{Mixed}(
        normal,
        anomalous,
        anomalous_bar,
        normal_transpose,
        Γ.order,
        Γ.parameter,
        normal.target,
    )
end

function _scalar_twopi_from_symbolic(
    Γ::SymbolicTwoPIAction{Mixed}
)::TwoPIEffectiveAction{ComplexRationals,Mixed}
    out = Dict{TwoPIDiagram{Mixed},ComplexRationals}()
    for (diag, w) in Γ.diagrams
        iszero(w) && continue
        (length(w.terms) == 1 && isempty(w.terms[1].first)) || throw(
            ArgumentError(
                "bethe_salpeter(::SymbolicTwoPIAction) currently requires unindexed scalar 2PI vacuum weights, got $w",
            ),
        )
        poly = w.terms[1].second
        is_rational_scalar(poly) || throw(
            ArgumentError(
                "bethe_salpeter(::SymbolicTwoPIAction) currently requires dimension-free numeric vacuum weights; call evaluate(Γ, N => ...) first",
            ),
        )
        c = to_complex_rational(poly)
        base_diag = TwoPIDiagram(diag.contractions, diag.topology)
        out[base_diag] = get(out, base_diag, zero(ComplexRationals)) + c
        iszero(out[base_diag]) && delete!(out, base_diag)
    end
    return TwoPIEffectiveAction{ComplexRationals,Mixed}(
        out, Γ.order, Γ.parameter, copy(Γ.families)
    )
end

"""
    bethe_salpeter(Γ::SymbolicTwoPIAction[, target1[, target2]]; physical=true)

Compute the four-point 2PI Bethe-Salpeter kernel `δ²Γ₂ / (δG_{target2} δG_{target1})` from
a [`SymbolicTwoPIAction`](@ref).
"""
function bethe_salpeter(
    Γ::SymbolicTwoPIAction{Mixed},
    target1::Union{Nothing,FieldFamily}=nothing,
    target2::Union{Nothing,FieldFamily}=target1;
    physical::Bool=true,
)::BetheSalpeterKernel{ComplexRationals,Mixed}
    scalar_Γ = _scalar_twopi_from_symbolic(Γ)
    t1 = if target1 === nothing
        length(Γ.families) == 1 || throw(
            ArgumentError("multi-family SymbolicTwoPIAction requires an explicit target1"),
        )
        only(Γ.families)
    else
        promote_family(Mixed, target1)
    end
    t2 = target2 === nothing ? t1 : promote_family(Mixed, target2)
    return bethe_salpeter_kernel(scalar_Γ, t1, t2; physical)
end

fourier_transform(G::DressedPropagator{WeightedFourierDiagrams{S},S,Nothing}) where {S} = G
fourier_transform(Σ::SelfEnergy{WeightedFourierDiagrams{S},S,Nothing}) where {S} = Σ

"""
    self_energy(Γ::SymbolicTwoPIAction[, target]; physical=true, channel=:normal)

Differentiate a [`SymbolicTwoPIAction`](@ref) edge-by-edge with respect to `target`,
replacing the cut edge's propagator delta with open external indices (or leaving all
flavored loops contracted when `target` is flavorless).
"""
function self_energy(
    Γ::SymbolicTwoPIAction{Mixed},
    target_pos::Union{Nothing,FieldFamily}=nothing;
    target::Union{Nothing,FieldFamily}=target_pos,
    physical::Bool=true,
    channel::Symbol=:normal,
)::SymbolicTwoPISelfEnergy{Mixed}
    channel in (:normal, :normal_transpose, :anomalous, :anomalous_bar) ||
        throw(ArgumentError("unknown 2PI self-energy channel :$channel"))
    selected = if target === nothing
        length(Γ.families) == 1 || throw(
            ArgumentError("multi-family SymbolicTwoPIAction requires an explicit target"),
        )
        only(Γ.families)
    else
        tf = promote_family(Mixed, target)
        tf in Γ.families || throw(
            ArgumentError("target family $(name(target)) is not in SymbolicTwoPIAction"),
        )
        tf
    end

    deriv_factor = _nambu_derivative_factor(selected, ComplexRationals)
    bosonic_target = is_bosonic(selected)
    self_conj = is_self_conjugate(selected)
    swap_sign = bosonic_target ? Int8(1) : Int8(-1)
    ext_out_indices, ext_in_indices = _make_external_indices(
        _sample_edge_indices_for_target(Γ, selected)
    )

    acc = Dict{TwoPISelfEnergyDiagram{Mixed},TensorExpr}()
    for (vacuum, vac_weight) in Γ.diagrams
        unit_vac = _contract_symbolic_twopi_vacuum(
            vacuum.edge_indices, vacuum.vertex_tensor
        )
        iszero(unit_vac) && continue
        ratio = _tensor_scalar_ratio(vac_weight, unit_vac)
        iszero(ratio) && continue
        contractions = vacuum.contractions
        for cut_index in eachindex(contractions)
            cut = contractions[cut_index]
            isequal(field_family(cut.out), selected) || continue
            kind = _twopi_contraction_kind(cut)
            if self_conj
                if channel === :normal
                    base = deriv_factor * ratio
                    _accumulate_symbolic_twopi_cut!(
                        acc,
                        vacuum,
                        cut_index,
                        cut,
                        base,
                        selected,
                        channel,
                        physical,
                        ext_out_indices,
                        ext_in_indices;
                        reversed=false,
                    )
                    rev_cut = Contraction(cut.in, cut.out)
                    _accumulate_symbolic_twopi_cut!(
                        acc,
                        vacuum,
                        cut_index,
                        rev_cut,
                        base * swap_sign,
                        selected,
                        channel,
                        physical,
                        ext_out_indices,
                        ext_in_indices;
                        reversed=true,
                    )
                elseif channel === :normal_transpose
                    base = deriv_factor * ratio * swap_sign
                    rev_cut = Contraction(cut.in, cut.out)
                    _accumulate_symbolic_twopi_cut!(
                        acc,
                        vacuum,
                        cut_index,
                        rev_cut,
                        base,
                        selected,
                        channel,
                        physical,
                        ext_out_indices,
                        ext_in_indices;
                        reversed=true,
                    )
                    _accumulate_symbolic_twopi_cut!(
                        acc,
                        vacuum,
                        cut_index,
                        cut,
                        base * swap_sign,
                        selected,
                        channel,
                        physical,
                        ext_out_indices,
                        ext_in_indices;
                        reversed=false,
                    )
                end
            elseif channel === :normal
                kind === :normal || continue
                _accumulate_symbolic_twopi_cut!(
                    acc,
                    vacuum,
                    cut_index,
                    cut,
                    deriv_factor * ratio,
                    selected,
                    channel,
                    physical,
                    ext_out_indices,
                    ext_in_indices;
                    reversed=false,
                )
            elseif channel === :normal_transpose
                kind === :normal || continue
                rev_cut = Contraction(cut.in, cut.out)
                _accumulate_symbolic_twopi_cut!(
                    acc,
                    vacuum,
                    cut_index,
                    rev_cut,
                    deriv_factor * ratio * swap_sign,
                    selected,
                    channel,
                    physical,
                    ext_out_indices,
                    ext_in_indices;
                    reversed=true,
                )
            elseif channel === :anomalous
                kind === :anomalous_bar || continue
                base = deriv_factor * ratio
                _accumulate_symbolic_twopi_cut!(
                    acc,
                    vacuum,
                    cut_index,
                    cut,
                    base,
                    selected,
                    channel,
                    physical,
                    ext_out_indices,
                    ext_in_indices;
                    reversed=false,
                )
                rev_cut = Contraction(cut.in, cut.out)
                _accumulate_symbolic_twopi_cut!(
                    acc,
                    vacuum,
                    cut_index,
                    rev_cut,
                    base * swap_sign,
                    selected,
                    channel,
                    physical,
                    ext_out_indices,
                    ext_in_indices;
                    reversed=true,
                )
            elseif channel === :anomalous_bar
                kind === :anomalous || continue
                base = deriv_factor * ratio
                _accumulate_symbolic_twopi_cut!(
                    acc,
                    vacuum,
                    cut_index,
                    cut,
                    base,
                    selected,
                    channel,
                    physical,
                    ext_out_indices,
                    ext_in_indices;
                    reversed=false,
                )
                rev_cut = Contraction(cut.in, cut.out)
                _accumulate_symbolic_twopi_cut!(
                    acc,
                    vacuum,
                    cut_index,
                    rev_cut,
                    base * swap_sign,
                    selected,
                    channel,
                    physical,
                    ext_out_indices,
                    ext_in_indices;
                    reversed=true,
                )
            end
        end
    end

    return SymbolicTwoPISelfEnergy{Mixed}(acc, Γ.order, Γ.parameter, selected, channel)
end

function _tensor_scalar_ratio(num::TensorExpr, den::TensorExpr)::ComplexRationals
    (isempty(num.terms) || isempty(den.terms)) && return zero(ComplexRationals)
    for (atoms_n, p_num) in num.terms
        for (atoms_d, p_den) in den.terms
            isequal(atoms_n, atoms_d) || continue
            iszero(p_den) && continue
            ratio = p_num / p_den
            if is_constant_dim(ratio) && is_rational_scalar(ratio)
                return to_complex_rational(ratio)
            end
            # Fallback: match individual monomial terms
            for tn in ExactCoefficients.poly_terms(p_num)
                for td in ExactCoefficients.poly_terms(p_den)
                    iszero(td) && continue
                    r = tn / td
                    if is_constant_dim(r) && is_rational_scalar(r)
                        return to_complex_rational(r)
                    end
                end
            end
        end
    end
    return throw(
        ArgumentError(
            "cannot determine scalar ratio between incompatible tensors $num and $den"
        ),
    )
end

#########################
#  Large-N Filtering & Numeric Evaluation
#########################

function _collect_dim_vars!(vars::Vector{Symbol}, t::TensorExpr)::Nothing
    for (_, p) in t.terms
        for v in dim_variables(p)
            v in vars || push!(vars, v)
        end
    end
    return nothing
end

function _resolve_container_dim(
    vars::Vector{Symbol}, dim::Union{Nothing,Symbol,DimPoly}, label::String
)::Symbol
    if dim isa Symbol
        return dim
    elseif dim isa DimPoly
        return _bare_dim_variable(dim, "dim argument")
    end
    sort!(vars)
    isempty(vars) && return :N
    length(vars) == 1 || throw(
        ArgumentError(
            "multivariate $label with dimensions $vars requires an explicit `dim` keyword",
        ),
    )
    return only(vars)
end

function _resolve_weighted_dim(
    ds::WeightedFourierDiagrams, dim::Union{Nothing,Symbol,DimPoly}
)::Symbol
    vars = Symbol[]
    for contribs in values(ds.diagrams)
        for c in contribs
            _collect_dim_vars!(vars, c.weight)
        end
    end
    return _resolve_container_dim(vars, dim, "WeightedFourierDiagrams")
end

function large_n_order(
    ds::WeightedFourierDiagrams; dim::Union{Nothing,Symbol,DimPoly}=nothing
)::Rational{Int}
    isempty(ds.diagrams) && return Rational{Int}(typemin(Int32))
    sym = _resolve_weighted_dim(ds, dim)
    best = Rational{Int}(typemin(Int32))
    for contribs in values(ds.diagrams)
        for c in contribs
            o = large_n_order(c.weight; dim=sym)
            o > best && (best = o)
        end
    end
    return best
end

function _resolve_twopoint_dim(
    x::Union{
        SelfEnergy{WeightedFourierDiagrams{S},S,Nothing},
        DressedPropagator{WeightedFourierDiagrams{S},S,Nothing},
    },
    dim::Union{Nothing,Symbol,DimPoly},
)::Symbol where {S<:Statistics}
    vars = Symbol[]
    for comp in (x.keldysh, x.retarded, x.advanced)
        for contribs in values(comp.diagrams)
            for c in contribs
                _collect_dim_vars!(vars, c.weight)
            end
        end
    end
    return _resolve_container_dim(vars, dim, "two-point function")
end

function large_n_order(
    Σ::SelfEnergy{WeightedFourierDiagrams{S},S,Nothing};
    dim::Union{Nothing,Symbol,DimPoly}=nothing,
)::Rational{Int} where {S<:Statistics}
    sym = _resolve_twopoint_dim(Σ, dim)
    return max(
        large_n_order(Σ.keldysh; dim=sym),
        large_n_order(Σ.retarded; dim=sym),
        large_n_order(Σ.advanced; dim=sym),
    )
end

function large_n_order(
    G::DressedPropagator{WeightedFourierDiagrams{S},S,Nothing};
    dim::Union{Nothing,Symbol,DimPoly}=nothing,
)::Rational{Int} where {S<:Statistics}
    sym = _resolve_twopoint_dim(G, dim)
    return max(
        large_n_order(G.keldysh; dim=sym),
        large_n_order(G.retarded; dim=sym),
        large_n_order(G.advanced; dim=sym),
    )
end

function _resolve_twopi_dim(
    Γ::Union{SymbolicTwoPIAction,SymbolicTwoPISelfEnergy},
    dim::Union{Nothing,Symbol,DimPoly},
)::Symbol
    vars = Symbol[]
    for w in values(Γ.diagrams)
        _collect_dim_vars!(vars, w)
    end
    return _resolve_container_dim(vars, dim, "SymbolicTwoPI container")
end

function large_n_order(
    Γ::Union{SymbolicTwoPIAction,SymbolicTwoPISelfEnergy};
    dim::Union{Nothing,Symbol,DimPoly}=nothing,
)::Rational{Int}
    isempty(Γ.diagrams) && return Rational{Int}(typemin(Int32))
    sym = _resolve_twopi_dim(Γ, dim)
    best = Rational{Int}(typemin(Int32))
    for w in values(Γ.diagrams)
        o = large_n_order(w; dim=sym)
        o > best && (best = o)
    end
    return best
end

function _filter_weighted_diagrams(
    ds::WeightedFourierDiagrams{S},
    min_pow::Rational{Int},
    dim::Union{Nothing,Symbol,DimPoly},
)::WeightedFourierDiagrams{S} where {S<:Statistics}
    K = FourierDiagram{S,Nothing}
    out = Dict{K,Vector{FourierContribution{TensorExpr}}}()
    for (graph, contribs) in ds
        kept = FourierContribution{TensorExpr}[]
        for c in contribs
            t_terms = Pair{Vector{TensorAtom},DimPoly}[]
            for (atoms, p) in c.weight.terms
                tp = truncate_large_n(p, min_pow; dim)
                iszero(tp) || push!(t_terms, atoms => tp)
            end
            tw = TensorExpr(t_terms)
            iszero(tw) || push!(
                kept,
                FourierContribution{TensorExpr}(tw, c.kinematic, copy(c.vertex_factors)),
            )
        end
        isempty(kept) || (out[graph] = kept)
    end
    return WeightedFourierDiagrams{S}(out)
end

function filter_large_n(
    ds::WeightedFourierDiagrams{S};
    dim::Union{Nothing,Symbol,DimPoly}=nothing,
    max_subleading::Union{Integer,Rational}=0,
)::WeightedFourierDiagrams{S} where {S<:Statistics}
    max_subleading >= 0 || throw(ArgumentError("max_subleading must be non-negative"))
    isempty(ds.diagrams) && return ds
    sym = _resolve_weighted_dim(ds, dim)
    lead = large_n_order(ds; dim=sym)
    lead == Rational{Int}(typemin(Int32)) && return ds
    return _filter_weighted_diagrams(ds, lead - Rational{Int}(max_subleading), sym)
end

function filter_large_n(
    Σ::SelfEnergy{WeightedFourierDiagrams{S},S,Nothing};
    dim::Union{Nothing,Symbol,DimPoly}=nothing,
    max_subleading::Union{Integer,Rational}=0,
)::SelfEnergy{WeightedFourierDiagrams{S},S,Nothing} where {S<:Statistics}
    max_subleading >= 0 || throw(ArgumentError("max_subleading must be non-negative"))
    sym = _resolve_twopoint_dim(Σ, dim)
    lead = large_n_order(Σ; dim=sym)
    lead == Rational{Int}(typemin(Int32)) && return Σ
    mp = lead - Rational{Int}(max_subleading)
    return SelfEnergy(
        _filter_weighted_diagrams(Σ.keldysh, mp, sym),
        _filter_weighted_diagrams(Σ.retarded, mp, sym),
        _filter_weighted_diagrams(Σ.advanced, mp, sym),
        Σ.order,
        Σ.parameter,
        Σ.target,
        nothing,
    )
end

function filter_large_n(
    G::DressedPropagator{WeightedFourierDiagrams{S},S,Nothing};
    dim::Union{Nothing,Symbol,DimPoly}=nothing,
    max_subleading::Union{Integer,Rational}=0,
)::DressedPropagator{WeightedFourierDiagrams{S},S,Nothing} where {S<:Statistics}
    max_subleading >= 0 || throw(ArgumentError("max_subleading must be non-negative"))
    sym = _resolve_twopoint_dim(G, dim)
    lead = large_n_order(G; dim=sym)
    lead == Rational{Int}(typemin(Int32)) && return G
    mp = lead - Rational{Int}(max_subleading)
    return DressedPropagator(
        _filter_weighted_diagrams(G.keldysh, mp, sym),
        _filter_weighted_diagrams(G.retarded, mp, sym),
        _filter_weighted_diagrams(G.advanced, mp, sym),
        G.order,
        G.parameter,
        G.target,
        nothing,
    )
end

function filter_large_n(
    Γ::SymbolicTwoPIAction{S};
    dim::Union{Nothing,Symbol,DimPoly}=nothing,
    max_subleading::Union{Integer,Rational}=0,
)::SymbolicTwoPIAction{S} where {S<:Statistics}
    max_subleading >= 0 || throw(ArgumentError("max_subleading must be non-negative"))
    isempty(Γ.diagrams) && return Γ
    sym = _resolve_twopi_dim(Γ, dim)
    lead = large_n_order(Γ; dim=sym)
    lead == Rational{Int}(typemin(Int32)) && return Γ
    mp = lead - Rational{Int}(max_subleading)
    out = Dict{SymbolicTwoPIDiagram{S},TensorExpr}()
    for (d, w) in Γ.diagrams
        t_terms = Pair{Vector{TensorAtom},DimPoly}[]
        for (atoms, p) in w.terms
            tp = truncate_large_n(p, mp; dim=sym)
            iszero(tp) || push!(t_terms, atoms => tp)
        end
        tw = TensorExpr(t_terms)
        iszero(tw) || (out[d] = tw)
    end
    return SymbolicTwoPIAction{S}(out, Γ.order, Γ.parameter, copy(Γ.families))
end

function filter_large_n(
    Σ::SymbolicTwoPISelfEnergy{S};
    dim::Union{Nothing,Symbol,DimPoly}=nothing,
    max_subleading::Union{Integer,Rational}=0,
)::SymbolicTwoPISelfEnergy{S} where {S<:Statistics}
    max_subleading >= 0 || throw(ArgumentError("max_subleading must be non-negative"))
    isempty(Σ.diagrams) && return Σ
    sym = _resolve_twopi_dim(Σ, dim)
    lead = large_n_order(Σ; dim=sym)
    lead == Rational{Int}(typemin(Int32)) && return Σ
    mp = lead - Rational{Int}(max_subleading)
    out = Dict{TwoPISelfEnergyDiagram{S},TensorExpr}()
    for (d, w) in Σ.diagrams
        t_terms = Pair{Vector{TensorAtom},DimPoly}[]
        for (atoms, p) in w.terms
            tp = truncate_large_n(p, mp; dim=sym)
            iszero(tp) || push!(t_terms, atoms => tp)
        end
        tw = TensorExpr(t_terms)
        iszero(tw) || (out[d] = tw)
    end
    return SymbolicTwoPISelfEnergy{S}(out, Σ.order, Σ.parameter, Σ.target, Σ.channel)
end

function _scalar_tensor_weight(t::TensorExpr, dim_subs::Dict{Symbol,Float64})::ComplexF64
    iszero(t) && return zero(ComplexF64)
    length(t.terms) == 1 || throw(
        ArgumentError(
            "numeric scalar evaluation requires a single-structure scalar or diagonal tensor, got $t",
        ),
    )
    atoms, poly = first(t.terms)
    (isempty(atoms) || (length(atoms) == 1 && atoms[1].species === :Delta)) || throw(
        ArgumentError(
            "numeric scalar evaluation requires a scalar or single-delta tensor, got $t"
        ),
    )
    return evaluate_dim(poly, dim_subs)
end

function _eval_vertex_factor_from_table(
    vf::VertexFactor, basis_momenta, kernels::NamedTuple
)::ComplexF64
    haskey(kernels, vf.kernel_name) || throw(
        ArgumentError(
            "missing numeric evaluator for kernel :$(vf.kernel_name) in `kernels` keyword",
        ),
    )
    fn = getfield(kernels, vf.kernel_name)
    if length(vf.arguments) == 1
        q = evaluate_linear_momentum(vf.arguments[1], basis_momenta)
        return ComplexF64(fn(q))
    else
        args = [evaluate_linear_momentum(a, basis_momenta) for a in vf.arguments]
        return ComplexF64(fn(args...))
    end
end

function _build_dim_sub_dict(dim_subs::Tuple{Vararg{Pair}})::Dict{Symbol,Float64}
    d = Dict{Symbol,Float64}()
    for (k, v) in dim_subs
        d[_dim_sub_key(k)] = Float64(v)
    end
    return d
end

function evaluate(
    ds::WeightedFourierDiagrams{S}, subs::Pair...
)::WeightedFourierDiagrams{S} where {S<:Statistics}
    out = Dict{FourierDiagram{S,Nothing},Vector{FourierContribution{TensorExpr}}}()
    for (diag, contribs) in ds.diagrams
        ev = FourierContribution{TensorExpr}[]
        for c in contribs
            ew = evaluate(c.weight, subs...)
            iszero(ew) || push!(
                ev, FourierContribution{TensorExpr}(ew, c.kinematic, c.vertex_factors)
            )
        end
        isempty(ev) || (out[diag] = ev)
    end
    return WeightedFourierDiagrams{S}(out)
end

function evaluate(
    Σ::SelfEnergy{WeightedFourierDiagrams{S},S,Nothing}, subs::Pair...
)::SelfEnergy{WeightedFourierDiagrams{S},S,Nothing} where {S<:Statistics}
    return SelfEnergy(
        evaluate(Σ.keldysh, subs...),
        evaluate(Σ.retarded, subs...),
        evaluate(Σ.advanced, subs...),
        Σ.order,
        Σ.parameter,
        Σ.target,
        nothing,
    )
end

function evaluate(
    Γ::SymbolicTwoPIAction{S}, subs::Pair...
)::SymbolicTwoPIAction{S} where {S<:Statistics}
    out = Dict{SymbolicTwoPIDiagram{S},TensorExpr}()
    for (d, w) in Γ.diagrams
        ew = evaluate(w, subs...)
        iszero(ew) || (out[d] = ew)
    end
    return SymbolicTwoPIAction{S}(out, Γ.order, Γ.parameter, copy(Γ.families))
end

function evaluate(
    Σ::SymbolicTwoPISelfEnergy{S}, subs::Pair...
)::SymbolicTwoPISelfEnergy{S} where {S<:Statistics}
    out = Dict{TwoPISelfEnergyDiagram{S},TensorExpr}()
    for (d, w) in Σ.diagrams
        ew = evaluate(w, subs...)
        iszero(ew) || (out[d] = ew)
    end
    return SymbolicTwoPISelfEnergy{S}(out, Σ.order, Σ.parameter, Σ.target, Σ.channel)
end

"""
    evaluate(x, subs::Pair...)
    evaluate(x, basis_momenta, dim_subs...; kernels=(;), component=:retarded)

Substitute symbolic dimensions (`N => 2`) into a `DimPoly`, `TensorExpr`,
`WeightedFourierDiagrams`, `SelfEnergy`, `SymbolicTwoPIAction`, or
`SymbolicTwoPISelfEnergy`; or evaluate numerically at `basis_momenta` with dimension
substitutions and named-tuple kernel evaluators (e.g. `kernels=(V = p -> 1 / (1 + p^2),)`).
"""
function evaluate(
    c::FourierContribution{TensorExpr},
    basis_momenta::Union{AbstractVector,Tuple},
    dim_subs::Pair...;
    kernels::NamedTuple=(;),
)::ComplexF64
    d = _build_dim_sub_dict(dim_subs)
    w_val = _scalar_tensor_weight(c.weight, d)
    k_val = ComplexF64(evaluate_kinematic_factor(c.kinematic, basis_momenta))
    v_val = one(ComplexF64)
    for vf in c.vertex_factors
        v_val *= _eval_vertex_factor_from_table(vf, basis_momenta, kernels)
    end
    return w_val * k_val * v_val
end

function evaluate(
    ds::WeightedFourierDiagrams,
    basis_momenta::Union{AbstractVector,Tuple},
    dim_subs::Pair...;
    kernels::NamedTuple=(;),
)::ComplexF64
    acc = zero(ComplexF64)
    for contribs in values(ds.diagrams)
        for c in contribs
            acc += evaluate(c, basis_momenta, dim_subs...; kernels)
        end
    end
    return acc
end

function evaluate(
    Σ::SelfEnergy{WeightedFourierDiagrams{S},S,Nothing},
    basis_momenta::Union{AbstractVector,Tuple},
    dim_subs::Pair...;
    component::Symbol=:retarded,
    kernels::NamedTuple=(;),
)::ComplexF64 where {S<:Statistics}
    comp = if component === :retarded
        Σ.retarded
    elseif component === :advanced
        Σ.advanced
    elseif component === :keldysh
        Σ.keldysh
    else
        throw(
            ArgumentError(
                "component must be :retarded, :advanced, or :keldysh, got :$component"
            ),
        )
    end
    return evaluate(comp, basis_momenta, dim_subs...; kernels)
end

#########################
#  Direct Collision Kernel from QExpr
#########################

function _lower_local_qexpr_parts(
    action::LoweredAction, O::Int, caller::String
)::Tuple{QAdd{ComplexRationals,Mixed},ParameterMonomial,Bool,Bool}
    action.has_kernels && throw(ArgumentError("$caller currently requires a local action"))
    action.has_indices &&
        throw(ArgumentError("$caller currently requires an unindexed local action"))

    all_rat = all(t -> is_rational_scalar(t.coeff), action.terms)
    all_irrat = all(
        t -> !is_rational_scalar(t.coeff) && is_rational_scalar(t.coeff * INV_SQRT2),
        action.terms,
    )
    (all_rat || (all_irrat && iseven(O))) || throw(
        ArgumentError(
            "$caller requires exact rational vertex weights at order $O (got mixed √2 factors)",
        ),
    )

    qmuls = QMul{ComplexRationals,Mixed}[]
    for t in action.terms
        c = if all_rat
            to_complex_rational(t.coeff)
        else
            to_complex_rational(t.coeff * INV_SQRT2)
        end
        push!(qmuls, canonical_qmul(c, copy(t.fields)))
    end
    L_expr = normalized_add(qmuls)
    param = _action_parameter(action)
    has_nonunit_charge = any(
        f -> !is_self_conjugate(f) && field_charge(f) != 1, action.families
    )
    return L_expr, param, all_irrat, has_nonunit_charge
end

function _lower_to_coordinate_propagator(
    S::QExpr, O::Int; target::Union{Nothing,FieldFamily}=nothing
)::CoordinateDressedPropagator{ComplexRationals,Mixed}
    action = lower_action(S)
    selected_target = _resolve_lowered_target(action, target)
    L_expr, param, all_irrat, has_nonunit_charge = _lower_local_qexpr_parts(
        action, O, "collision_kernel(S, order)"
    )
    has_nonunit_charge && throw(
        ArgumentError(
            "collision_kernel(S, order) currently requires unit-charge or real fields " *
            "(non-unit charges are supported by propagator, self_energy, twopi_action, and effective_vertex)",
        ),
    )
    L_int = InteractionLagrangian(L_expr, param)
    E = _infer_propagator_edges(L_int, O)
    G = DressedPropagator(L_int, O, E; target=selected_target)
    if all_irrat
        scale = ComplexRationals(2^(O ÷ 2), 0)
        return DressedPropagator(
            _scale_diagrams(G.keldysh, scale),
            _scale_diagrams(G.retarded, scale),
            _scale_diagrams(G.advanced, scale),
            G.order,
            G.parameter,
            G.target,
            nothing,
        )
    end
    return G
end

function _scale_effective_vertex(
    Γ::EffectiveVertex{C,S}, scale::C
)::EffectiveVertex{C,S} where {C<:Number,S}
    out = Dict{VertexDiagram{S},C}()
    for (d, c) in Γ.diagrams
        out[d] = c * scale
    end
    return EffectiveVertex{C,S}(out, Γ.order, Γ.n_legs, Γ.parameter, copy(Γ.families))
end

function _build_charged_effective_vertex_legs(
    L_expr::QAdd{ComplexRationals,Mixed},
    fams::Vector{FieldFamily{Mixed}},
    param::ParameterMonomial,
    mixed_legs::NTuple{N,Field{Mixed}},
    O::Int,
    simplify::Bool,
    preserve_regularisation::Bool,
)::EffectiveVertex{ComplexRationals,Mixed} where {N}
    nf = length(fams)
    if nf == 1
        L = ChargedInteractionLagrangian(
            L_expr, fams[1] => field_charge(fams[1]); parameter=param
        )
        return effective_vertex(L, mixed_legs, O; simplify, preserve_regularisation)
    elseif nf == 2
        L = ChargedInteractionLagrangian(
            L_expr,
            fams[1] => field_charge(fams[1]),
            fams[2] => field_charge(fams[2]);
            parameter=param,
        )
        return effective_vertex(L, mixed_legs, O; simplify, preserve_regularisation)
    elseif nf == 3
        L = ChargedInteractionLagrangian(
            L_expr,
            fams[1] => field_charge(fams[1]),
            fams[2] => field_charge(fams[2]),
            fams[3] => field_charge(fams[3]);
            parameter=param,
        )
        return effective_vertex(L, mixed_legs, O; simplify, preserve_regularisation)
    elseif nf == 4
        L = ChargedInteractionLagrangian(
            L_expr,
            fams[1] => field_charge(fams[1]),
            fams[2] => field_charge(fams[2]),
            fams[3] => field_charge(fams[3]),
            fams[4] => field_charge(fams[4]);
            parameter=param,
        )
        return effective_vertex(L, mixed_legs, O; simplify, preserve_regularisation)
    end
    return throw(
        ArgumentError("charged local lowering supports up to 4 field families, got $nf")
    )
end

function _build_charged_effective_vertex_nlegs(
    L_expr::QAdd{ComplexRationals,Mixed},
    fams::Vector{FieldFamily{Mixed}},
    param::ParameterMonomial,
    O::Int,
    n_legs::Int,
    simplify::Bool,
    preserve_regularisation::Bool,
)::EffectiveVertex{ComplexRationals,Mixed}
    nf = length(fams)
    if nf == 1
        L = ChargedInteractionLagrangian(
            L_expr, fams[1] => field_charge(fams[1]); parameter=param
        )
        return effective_vertex(L, O, n_legs; simplify, preserve_regularisation)
    elseif nf == 2
        L = ChargedInteractionLagrangian(
            L_expr,
            fams[1] => field_charge(fams[1]),
            fams[2] => field_charge(fams[2]);
            parameter=param,
        )
        return effective_vertex(L, O, n_legs; simplify, preserve_regularisation)
    elseif nf == 3
        L = ChargedInteractionLagrangian(
            L_expr,
            fams[1] => field_charge(fams[1]),
            fams[2] => field_charge(fams[2]),
            fams[3] => field_charge(fams[3]);
            parameter=param,
        )
        return effective_vertex(L, O, n_legs; simplify, preserve_regularisation)
    elseif nf == 4
        L = ChargedInteractionLagrangian(
            L_expr,
            fams[1] => field_charge(fams[1]),
            fams[2] => field_charge(fams[2]),
            fams[3] => field_charge(fams[3]),
            fams[4] => field_charge(fams[4]);
            parameter=param,
        )
        return effective_vertex(L, O, n_legs; simplify, preserve_regularisation)
    end
    return throw(
        ArgumentError("charged local lowering supports up to 4 field families, got $nf")
    )
end

"""
    effective_vertex(S::QExpr, external_fields::NTuple{N,Field}, order::Int; simplify=true, preserve_regularisation=true)
    effective_vertex(S::QExpr, order::Int, n_legs::Int; simplify=true, preserve_regularisation=true)

Compute the order-`order` amputated 1PI effective `N`-point vertex directly from a local
`QExpr` action.
"""
function effective_vertex(
    S::QExpr,
    external_fields::NTuple{N,Field},
    O::Int;
    simplify::Bool=true,
    preserve_regularisation::Bool=true,
)::EffectiveVertex{ComplexRationals,Mixed} where {N}
    action = lower_action(S)
    L_expr, param, all_irrat, has_nonunit_charge = _lower_local_qexpr_parts(
        action, O, "effective_vertex(S, ...)"
    )
    mixed_legs = ntuple(i -> promote_field(Mixed, external_fields[i]), Val(N))
    Γ = if has_nonunit_charge
        _build_charged_effective_vertex_legs(
            L_expr,
            action.families,
            param,
            mixed_legs,
            O,
            simplify,
            preserve_regularisation,
        )
    else
        L_int = InteractionLagrangian(L_expr, param)
        effective_vertex(L_int, mixed_legs, O; simplify, preserve_regularisation)
    end
    return all_irrat ? _scale_effective_vertex(Γ, ComplexRationals(2^(O ÷ 2), 0)) : Γ
end

function effective_vertex(
    S::QExpr, O::Int, n_legs::Int; simplify::Bool=true, preserve_regularisation::Bool=true
)::EffectiveVertex{ComplexRationals,Mixed}
    action = lower_action(S)
    L_expr, param, all_irrat, has_nonunit_charge = _lower_local_qexpr_parts(
        action, O, "effective_vertex(S, ...)"
    )
    Γ = if has_nonunit_charge
        _build_charged_effective_vertex_nlegs(
            L_expr, action.families, param, O, n_legs, simplify, preserve_regularisation
        )
    else
        L_int = InteractionLagrangian(L_expr, param)
        effective_vertex(L_int, O, n_legs; simplify, preserve_regularisation)
    end
    return all_irrat ? _scale_effective_vertex(Γ, ComplexRationals(2^(O ÷ 2), 0)) : Γ
end

function _scale_diagrams(ds::Diagrams{C,S}, scale::C)::Diagrams{C,S} where {C<:Number,S}
    out = Diagrams{C,S}()
    for (d, c) in ds
        push!(out, d, c * scale)
    end
    return out
end

"""
    collision_kernel(S::QExpr, order::Int; target=nothing, spectral=nothing, resolved_only=false)

Generate the quantum-kinetic collision kernel directly from a local `QExpr` action at
perturbation order `order`.
- Default (`spectral=nothing`): strict quasiparticle `CollisionKernel`. Set
  `resolved_only=true` to project only the finite regular collision branch when unresolved
  Trotter or causal-pinch blockers are present.
- `spectral=Lorentzian`: finite-width `FiniteWidthFrequencyCollision` ready for
  `evaluate(fw, Lorentzian(E, Γ))` and `linearize(fw, Lorentzian(E, Γ), bg; ...)`.
"""
function collision_kernel(
    S::QExpr,
    O::Int;
    target::Union{Nothing,FieldFamily}=nothing,
    spectral=nothing,
    resolved_only::Bool=false,
)
    return _collision_kernel_from_qexpr(S, O, target, resolved_only, spectral)
end
