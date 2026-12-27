# Direct self-energy construction. This bypasses materialization of reducible two-point diagrams
# while preserving the existing `SelfEnergy(DressedPropagator(...))` path as an independent
# compatibility oracle.

function _direct_onepi_wick_pairings(
    args_nc::Vector{Field{S}},
    E::Int;
    regularise=true,
    _set_reg_to_zero=false,
    simplify=false,
) where {S<:Statistics}
    if _use_gc_wick(E) && !any(is_self_conjugate, args_nc)
        pairings, _ = _gc_wick_contraction_with_stats(
            args_nc, E; regularise, _set_reg_to_zero, simplify, onepi_pruning=true
        )
        return pairings
    end

    pairings = _wick_contraction_grouped(args_nc, E; regularise, _set_reg_to_zero, simplify)
    filter!(entry -> is_irreducible(first(entry).contractions), pairings)
    return pairings
end

function _onepi_wick_contraction!(
    diagrams::Diagrams{C,S},
    a::QMul{A,S},
    E1::Int;
    regularise=true,
    simplify=false,
    _set_reg_to_zero=false,
) where {C<:Number,A<:Number,S<:Statistics}
    @assert is_conserved(a)
    @assert is_physical(a)

    pairings = _direct_onepi_wick_pairings(
        a.args_nc, E1; regularise, _set_reg_to_zero, simplify
    )
    make_diagram!(diagrams, pairings, a.arg_c, E1)
    return nothing
end

function _onepi_wick_contraction(
    in_out::QMul{CI,S},
    L::InteractionLagrangian{CL,S},
    O::Int,
    E::Int;
    simplify=true,
    _set_reg_to_zero=false,
) where {CI<:Number,CL<:Number,S<:Statistics}
    l = length(L.lagrangian)
    C = diagram_coefficient_type(CI, CL)
    diagrams = Diagrams{C,S}()
    prefactor = wick_prefactor(C, O)
    regularise = should_regularise(L.lagrangian)

    for coefficients in Combinatorics.multiexponents(l, O)
        idxs = indices_from_counts(coefficients)
        mult = Combinatorics.multinomial(coefficients...)
        qmul = mult * prod(L(i).lagrangian.arguments[j] for (i, j) in pairs(idxs))
        term = prefactor * in_out * qmul
        _onepi_wick_contraction!(diagrams, term, E; regularise, simplify, _set_reg_to_zero)
    end
    return diagrams
end

function _onepi_wick_contraction(
    in_out::QMul{CI,S}, a::QAdd{CA,S}, O::Int, E::Int; simplify=true, _set_reg_to_zero=false
) where {CI<:Number,CA<:Number,S<:Statistics}
    C = diagram_coefficient_type(CI, CA)
    diagrams = Diagrams{C,S}()
    prefactor = wick_prefactor(C, O)
    regularise = should_regularise(a)

    for arg in terms(a)
        _onepi_wick_contraction!(
            diagrams, prefactor * in_out * arg, E; regularise, simplify, _set_reg_to_zero
        )
    end
    return diagrams
end

# Mirrors `wick_contraction(in_out, Ls::LagrangianSum, ...)`, including the mixed-term handling
# and the per-term `simplify` flags, but keeps only irreducible pairings.
function _onepi_wick_contraction(
    in_out::QMul{CI,S},
    Ls::LagrangianSum{CL,S},
    O::Int,
    E::Union{Int,Nothing};
    simplify::Vector{Bool},
    _set_reg_to_zero=false,
) where {CI<:Number,CL<:Number,S<:Statistics}
    O > 0 || throw(ArgumentError("perturbation order must be positive, got $O"))
    ps = parameters(Ls)
    L_args = arguments(Ls)

    return map(Combinatorics.multiexponents(length(Ls), O)) do coefficients
        idxs = indices_from_counts(coefficients)
        E_sector = if E === nothing
            total_half_edges = sum(_uniform_vertex_arity(L_args[idx]) for idx in idxs) + 2
            iseven(total_half_edges) || throw(
                ArgumentError(
                    "order $O sector cannot form a self-energy (odd half-edge count $total_half_edges)",
                ),
            )
            total_half_edges ÷ 2
        else
            E
        end

        diagrams = if allequal(idxs)
            idx = first(idxs)
            _onepi_wick_contraction(
                in_out,
                L_args[idx],
                O,
                E_sector;
                simplify=simplify[idx],
                _set_reg_to_zero,
            )
        else
            mult = Combinatorics.multinomial(coefficients...)
            qadd = mult * prod(L_args[j](i).lagrangian for (i, j) in enumerate(idxs))
            _simplify = prod(simplify[i] for i in idxs)

            _onepi_wick_contraction(
                in_out, qadd, O, E_sector; simplify=_simplify, _set_reg_to_zero
            )
        end
        return (prod(ps[idx] for idx in idxs), diagrams)
    end
end

function _direct_self_energy_from_keldysh(
    keldysh::Diagrams{C,S}, O::Int, parameter::ParameterMonomial, target::FieldFamily{S}
) where {C<:Number,S<:Statistics}
    D = Diagrams{C,S}
    self_energy = SmallCollections.SmallDict{3,PropagatorType.T,D}((
        PropagatorType.Advanced => D(),
        PropagatorType.Retarded => D(),
        PropagatorType.Keldysh => D(),
    ))

    # This deliberately mirrors `_self_energy(G)` for both statistics: all three self-energy
    # components are classified from the physical contractions in the Keldysh two-point function.
    # The separate retarded and advanced dressed-propagator components are not inputs to
    # self-energy extraction.
    construct_self_energy!(self_energy, keldysh)

    _simplify_prefactors!(self_energy[PropagatorType.Keldysh])
    _simplify_prefactors!(self_energy[PropagatorType.Retarded])
    _simplify_prefactors!(self_energy[PropagatorType.Advanced])

    return SelfEnergy(
        self_energy[PropagatorType.Keldysh],
        self_energy[PropagatorType.Retarded],
        self_energy[PropagatorType.Advanced],
        O,
        parameter,
        target,
    )
end

function _direct_self_energy(
    L::InteractionLagrangian{C,S},
    O::Int,
    E::Int=_infer_propagator_edges(L, O);
    target=nothing,
    simplify=true,
    preserve_regularisation=true,
) where {C<:Number,S<:Statistics}
    @assert _valid_propagator_edges(L, O, E) "The supplied edges must satisfy 2*edges == order*fields_per_vertex + 2"

    fields = propagator_fields(L, target)
    selected_target = field_family(first(fields))
    keldysh_external = first(propagator_external_products(S, fields...))
    set_reg_to_zero = !preserve_regularisation

    keldysh = _onepi_wick_contraction(
        keldysh_external, L, O, E; simplify, _set_reg_to_zero=set_reg_to_zero
    )
    filter_nonzero!(keldysh)

    return _direct_self_energy_from_keldysh(keldysh, O, parameters(L)^O, selected_target)
end

function _direct_self_energy(
    Ls::LagrangianSum{C,S},
    O::Int,
    E::Union{Int,Nothing}=nothing;
    target=nothing,
    simplify=true,
    preserve_regularisation=true,
) where {C<:Number,S<:Statistics}
    if E !== nothing
        @assert all(L -> _valid_propagator_edges(L, O, E), arguments(Ls)) "All LagrangianSum terms must produce the supplied number of propagator edges"
    end

    fields = propagator_fields(first(arguments(Ls)), target)
    selected_target = field_family(first(fields))
    keldysh_external = first(propagator_external_products(S, fields...))
    simplify_flags = isa(simplify, Bool) ? fill(simplify, length(Ls)) : simplify

    pairs = _onepi_wick_contraction(
        keldysh_external,
        Ls,
        O,
        E;
        simplify=simplify_flags,
        _set_reg_to_zero=!preserve_regularisation,
    )

    D = diagram_coefficient_type(C)
    ΣT = CoordinateSelfEnergy{D,S}
    dict = Dict{ParameterMonomial,ΣT}()
    for (parameter, keldysh) in pairs
        filter_nonzero!(keldysh)
        _simplify_prefactors!(keldysh)
        dict[parameter] = _direct_self_energy_from_keldysh(
            keldysh, O, parameter, selected_target
        )
    end
    return SelfEnergySum{ΣT}(dict, O)
end

"""
    SelfEnergy(L::Union{InteractionLagrangian,LagrangianSum}, order[, edges];
        target=nothing, simplify=true, preserve_regularisation=true)

Construct the fixed-order bosonic or fermionic 1PI self-energy directly from an interaction
or a sum of interactions without first materializing the reducible dressed two-point
diagrams. A `LagrangianSum` returns one self-energy per perturbative parameter sector. The
result is semantically identical to `SelfEnergy(DressedPropagator(L, order[, edges]; ...))`;
when `edges` is omitted it is inferred automatically from the vertex valence and order.
"""
function SelfEnergy(
    L::InteractionLagrangian{C,S}, O::Int, E::Int=_infer_propagator_edges(L, O); kwargs...
) where {C<:Number,S<:Statistics}
    return _direct_self_energy(L, O, E; kwargs...)
end
function SelfEnergy(
    L::InteractionLagrangian{C,S}, ::Val{O}, ::Val{E}; kwargs...
) where {C<:Number,S<:Statistics,O,E}
    return _direct_self_energy(L, Int(O), Int(E); kwargs...)
end
function SelfEnergy(
    L::InteractionLagrangian{C,S}, ::Val{O}; kwargs...
) where {C<:Number,S<:Statistics,O}
    return _direct_self_energy(L, Int(O); kwargs...)
end
function SelfEnergy(
    Ls::LagrangianSum{C,S}, O::Int, E::Union{Int,Nothing}=nothing; kwargs...
) where {C<:Number,S<:Statistics}
    return _direct_self_energy(Ls, O, E; kwargs...)
end
function SelfEnergy(
    Ls::LagrangianSum{C,S}, ::Val{O}, ::Val{E}; kwargs...
) where {C<:Number,S<:Statistics,O,E}
    return _direct_self_energy(Ls, Int(O), Int(E); kwargs...)
end
function SelfEnergy(
    Ls::LagrangianSum{C,S}, ::Val{O}; kwargs...
) where {C<:Number,S<:Statistics,O}
    return _direct_self_energy(Ls, Int(O); kwargs...)
end
