"""
Return the outgoing and incoming external propagator types and the self-energy component type
for a physical self-energy component.
"""
function _twopi_fourier_external_types(component::UInt8)
    if component == 0x01
        return PropagatorType.Retarded, PropagatorType.Keldysh, PropagatorType.Retarded
    elseif component == 0x02
        return PropagatorType.Keldysh, PropagatorType.Advanced, PropagatorType.Advanced
    elseif component == 0x03
        return PropagatorType.Retarded, PropagatorType.Advanced, PropagatorType.Keldysh
    end
    return throw(
        ArgumentError("structural zero self-energy component has no physical external legs")
    )
end

function _twopi_fourier_out_anchor(
    cut::Contraction{S}, target::FieldFamily{S}, desired::PropagatorType.T
) where {S<:Statistics}
    indices = is_bosonic(target) ? (Classical, Quantum) : (One, Two)
    for index in indices
        candidate = Contraction(target[index](Out()), cut.in)
        _twopi_anchor_is_zero(S, candidate) && continue
        propagator_type(candidate) === desired && return candidate
    end
    return error("could not construct the requested outgoing 2PI Fourier anchor")
end

function _twopi_fourier_in_anchor(
    cut::Contraction{S}, target::FieldFamily{S}, desired::PropagatorType.T
) where {S<:Statistics}
    indices = is_bosonic(target) ? (Classical, Quantum) : (One, Two)
    for index in indices
        candidate = Contraction(cut.out, bar(target[index])(In()))
        _twopi_anchor_is_zero(S, candidate) && continue
        propagator_type(candidate) === desired && return candidate
    end
    return error("could not construct the requested incoming 2PI Fourier anchor")
end

_twopi_anchor_is_zero(::Type{Boson}, c::Contraction{Boson}) = is_qq_contraction(c)
function _twopi_anchor_is_zero(::Type{Fermion}, c::Contraction{Fermion})
    return fermionic_structural_zero(c.out, c.in)
end
function _twopi_anchor_is_zero(::Type{Mixed}, c::Contraction{Mixed})
    return mixed_structural_zero(c.out, c.in)
end

@inline function _twopi_fourier_physical_component(
    row::KeldyshIndex.T, column::KeldyshIndex.T, bosonic_target::Bool, majorana_target::Bool
)::UInt8
    if bosonic_target
        return _twopi_physical_component(row, column)
    elseif majorana_target
        return _twopi_physical_component_majorana(row, column)
    else
        return _twopi_physical_component_fermion(row, column)
    end
end

function _twopi_fourier_anchored_diagram(
    contractions::FixedVector{E,Contraction{S}},
    cut_index::Int,
    cut::Contraction{S},
    target::FieldFamily{S},
    component::UInt8,
    ::Val{ST},
) where {S<:Statistics,E,ST}
    out_type, in_type, _ = _twopi_fourier_external_types(component)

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
    return Diagram(canonical, Val(E + 1), Val(ST)), endpoint_sign
end

function _accumulate_twopi_fourier_cut!(
    self_energy::SmallCollections.SmallDict{3,PropagatorType.T,FourierDiagrams{C,S,SE,ST}},
    contractions::FixedVector{E,Contraction{S}},
    cut_index::Int,
    cut::Contraction{S},
    prefactor::C,
    target::FieldFamily{S},
    bosonic_target::Bool,
    majorana_target::Bool,
    ::Val{SE},
    ::Val{ST},
) where {C<:Number,S<:Statistics,E,SE,ST}
    component = _twopi_fourier_physical_component(
        keldysh_index(cut.in), keldysh_index(cut.out), bosonic_target, majorana_target
    )
    iszero(component) && return nothing

    source, endpoint_sign = _twopi_fourier_anchored_diagram(
        contractions, cut_index, cut, target, component, Val(ST)
    )
    routed, kinematic, _ = _canonical_fourier_source(source)
    amputated = _amputate_fourier_graph(routed, Val(SE), Val(ST))

    _, _, destination_type = _twopi_fourier_external_types(component)
    _push_fourier!(
        self_energy[destination_type],
        amputated,
        _simplify(prefactor * endpoint_sign),
        kinematic,
    )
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
    derivative_factor = _twopi_derivative_factor(S, target, C)
    bosonic_target = is_bosonic(target)
    self_conj = is_self_conjugate(target)
    majorana_target = !bosonic_target && self_conj
    swap_sign = bosonic_target ? Int8(1) : Int8(-1)

    for (vacuum, coefficient) in Γ
        contractions = twopi_contractions(vacuum)
        for cut_index in eachindex(contractions)
            cut = contractions[cut_index]
            isequal(field_family(cut.out), target) || continue

            internal = Contraction{S}[
                contractions[index] for
                index in eachindex(contractions) if index != cut_index
            ]
            _twopi_internal_is_physical(internal) || continue

            base = _simplify(derivative_factor * coefficient)
            _accumulate_twopi_fourier_cut!(
                self_energy,
                contractions,
                cut_index,
                cut,
                base,
                target,
                bosonic_target,
                majorana_target,
                Val(SE),
                Val(ST),
            )
            if self_conj
                rev_cut = Contraction(cut.in, cut.out)
                _accumulate_twopi_fourier_cut!(
                    self_energy,
                    contractions,
                    cut_index,
                    rev_cut,
                    _simplify(base * swap_sign),
                    target,
                    bosonic_target,
                    majorana_target,
                    Val(SE),
                    Val(ST),
                )
            end
        end
    end

    return FourierSelfEnergy{C,S,O,SE,ST}(
        self_energy[PropagatorType.Keldysh],
        self_energy[PropagatorType.Retarded],
        self_energy[PropagatorType.Advanced],
        parameters(Γ),
        target,
    )
end

function twopi_fourier_self_energy(
    Γ::TwoPIEffectiveAction{C,Mixed,O,E,E2}, target::FieldFamily{T}
) where {C<:Number,T<:Union{Boson,Fermion},O,E,E2}
    return twopi_fourier_self_energy(Γ, promote_family(Mixed, target))
end
