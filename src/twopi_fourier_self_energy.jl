function _twopi_fourier_out_anchor(
    cut::Contraction{S}, target::FieldFamily{S}, desired::PropagatorType.T
) where {S<:Statistics}
    for index in basis_indices(keldysh_basis(target))
        candidate = Contraction(target[index](Out()), cut.in)
        _nambu_structural_zero(candidate) && continue
        propagator_type(candidate) === desired && return candidate
    end
    return error("could not construct the requested outgoing 2PI Fourier anchor")
end

function _twopi_fourier_in_anchor(
    cut::Contraction{S}, target::FieldFamily{S}, desired::PropagatorType.T
) where {S<:Statistics}
    for index in basis_indices(keldysh_basis(target))
        candidate = Contraction(cut.out, bar(target[index])(In()))
        _nambu_structural_zero(candidate) && continue
        propagator_type(candidate) === desired && return candidate
    end
    return error("could not construct the requested incoming 2PI Fourier anchor")
end

function _twopi_fourier_anchored_diagram(
    contractions::FixedVector{E,Contraction{S}},
    cut_index::Int,
    cut::Contraction{S},
    target::FieldFamily{S},
    component::PhysicalComponent.T,
    ::Val{ST},
) where {S<:Statistics,E,ST}
    out_type, in_type, _ = twopi_external_propagator_types(component)

    anchored = Contraction{S}[]
    sizehint!(anchored, E + 1)
    for index in eachindex(contractions)
        index == cut_index && continue
        push!(anchored, contractions[index])
    end
    push!(anchored, _twopi_fourier_out_anchor(cut, target, out_type))
    push!(anchored, _twopi_fourier_in_anchor(cut, target, in_type))
    canonical = canonicalize(anchored)
    endpoint_sign = _canonicalize_symmetric_endpoints!(canonical)
    edges = Edge{S}[Edge(c.out, c.in, _nambu_propagator_type(c)) for c in canonical]
    return Diagram(edges, Val(E + 1), Val(ST)), endpoint_sign
end

function _emit_physical_twopi_fourier_cut!(
    f::F,
    contractions::FixedVector{E,Contraction{S}},
    cut_index::Int,
    cut::Contraction{S},
    component::PhysicalComponent.T,
    prefactor::C,
    target::FieldFamily{S},
    ::Val{SE},
    ::Val{ST},
)::Nothing where {F,C<:Number,S<:Statistics,E,SE,ST}
    source, endpoint_sign = _twopi_fourier_anchored_diagram(
        contractions, cut_index, cut, target, component, Val(ST)
    )
    routed, kinematic, _ = _canonical_fourier_source(source)
    amputated = _amputate_fourier_graph(routed, Val(SE), Val(ST))
    _, _, destination_type = twopi_external_propagator_types(component)
    f(destination_type, amputated, _simplify(prefactor * endpoint_sign), kinematic)
    return nothing
end

function _foreach_physical_twopi_fourier_cut!(
    f::F, Γ::TwoPIEffectiveAction{C,S,O,E,E2}, target::FieldFamily{S}, ::Val{SE}, ::Val{ST}
)::Nothing where {F,C<:Number,S<:Statistics,O,E,E2,SE,ST}
    derivative_factor = _twopi_derivative_factor(S, target, C)
    self_conj = is_self_conjugate(target)
    swap_sign = is_bosonic(target) ? Int8(1) : Int8(-1)
    internal = Vector{Contraction{S}}(undef, E - 1)

    for (vacuum, coefficient) in Γ
        contractions = twopi_contractions(vacuum)
        base = _simplify(derivative_factor * coefficient)
        rev_base = self_conj ? _simplify(base * swap_sign) : base

        for cut_index in eachindex(contractions)
            cut = contractions[cut_index]
            isequal(field_family(cut.out), target) || continue

            comp = self_energy_physical_component(
                target, keldysh_index(cut.in), keldysh_index(cut.out)
            )
            rev_comp = if self_conj
                self_energy_physical_component(
                    target, keldysh_index(cut.out), keldysh_index(cut.in)
                )
            else
                PhysicalComponent.Zero
            end
            (comp === PhysicalComponent.Zero && rev_comp === PhysicalComponent.Zero) &&
                continue

            pos = 0
            @inbounds for index in eachindex(contractions)
                index == cut_index && continue
                pos += 1
                internal[pos] = contractions[index]
            end
            _twopi_nambu_internal_is_physical(internal) || continue

            if comp !== PhysicalComponent.Zero
                _emit_physical_twopi_fourier_cut!(
                    f, contractions, cut_index, cut, comp, base, target, Val(SE), Val(ST)
                )
            end
            if rev_comp !== PhysicalComponent.Zero
                rev_cut = Contraction(cut.in, cut.out)
                _emit_physical_twopi_fourier_cut!(
                    f,
                    contractions,
                    cut_index,
                    rev_cut,
                    rev_comp,
                    rev_base,
                    target,
                    Val(SE),
                    Val(ST),
                )
            end
        end
    end
    return nothing
end

"""
    twopi_fourier_self_energy(Γ₂, target)

Lower a bosonic, self-conjugate fermionic, or mixed Boson-Fermion
[`TwoPIEffectiveAction`](@ref) directly to the exact Fourier-space `FourierSelfEnergy`
representation for `target`.

The target full-propagator line is cut while its two interaction-vertex endpoints are still known.
Physical external propagator segments are attached to those endpoints, the complete two-point graph
is Fourier-routed and derivative-lowered with KC's ordinary Fourier machinery, and only then are the
external segments amputated. This ordering preserves external momentum factors and is therefore
intentionally different from `fourier_transform(SelfEnergy(Γ₂, target))`, which is unsafe and
remains rejected.

The returned `FourierSelfEnergy` uses the ordinary downstream representation and can be passed
directly to `wigner_transform`. The operation is purely symbolic; it does not solve the Dyson or
Kadanoff--Baym equations.
"""
function twopi_fourier_self_energy(
    Γ::TwoPIEffectiveAction{C,S,O,E,E2}, target::FieldFamily{S}
) where {C<:Number,S<:Statistics,O,E,E2}
    target in field_families(Γ) ||
        throw(ArgumentError("target field family is absent from the 2PI effective action"))

    SE = E - 1
    ST = max_edges(O)
    D = FourierDiagrams{C,S,SE,ST}
    self_energy = SmallCollections.SmallDict{3,PropagatorType.T,D}((
        PropagatorType.Advanced => D(),
        PropagatorType.Retarded => D(),
        PropagatorType.Keldysh => D(),
    ))
    _foreach_physical_twopi_fourier_cut!(
        Γ, target, Val(SE), Val(ST)
    ) do destination_type, amputated, coeff, kinematic
        return _push_fourier!(self_energy[destination_type], amputated, coeff, kinematic)
    end

    return SelfEnergy(
        self_energy[PropagatorType.Keldysh],
        self_energy[PropagatorType.Retarded],
        self_energy[PropagatorType.Advanced],
        Val(O),
        parameters(Γ),
        target,
    )
end

function twopi_fourier_self_energy(
    Γ::TwoPIEffectiveAction{C,Mixed,O,E,E2}, target::FieldFamily{T}
) where {C<:Number,T<:Union{Boson,Fermion},O,E,E2}
    return twopi_fourier_self_energy(Γ, promote_family(Mixed, target))
end
