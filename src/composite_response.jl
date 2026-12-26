"""
Opaque homogeneous regular HS response for the physical two-body-loss closure.

`polarization` is the χ-target Fourier self-energy generated from the same 2PI skeleton. The
physical pair parameters are named explicitly because the exact response is non-perturbative in
`g` and `γ` and therefore is not an ordinary `ParameterMonomial`. This object represents
`Dreg = D - D0`, with `D⁻¹ = D0⁻¹ - Ω`, without expanding the rational response into a graph
series.
"""
struct TwoBodyLossHSResponse{C<:Number,S<:Statistics,O,E1,E2}
    polarization::FourierSelfEnergy{C,S,O,E1,E2}
    family::FieldFamily{S}
    coherent_parameter::Symbol
    loss_parameter::Symbol
end

function TwoBodyLossHSResponse(
    polarization::FourierSelfEnergy{C,S,O,E1,E2},
    family::FieldFamily{S};
    coherent_parameter::Symbol=:g,
    loss_parameter::Symbol=:γ,
) where {C<:Number,S<:Statistics,O,E1,E2}
    isequal(target_family(polarization), family) ||
        throw(ArgumentError("HS response family must equal the polarization target family"))
    is_bosonic(family) || throw(ArgumentError("HS response family must be bosonic"))
    coherent_parameter == loss_parameter &&
        throw(ArgumentError("coherent and loss parameters must be distinct"))
    return TwoBodyLossHSResponse{C,S,O,E1,E2}(
        polarization, family, coherent_parameter, loss_parameter
    )
end

"""Return the pair-polarization self-energy attached to a composite or response-aware object."""
response_polarization(response::TwoBodyLossHSResponse) = response.polarization
response_family(response::TwoBodyLossHSResponse) = response.family
response_coherent_parameter(response::TwoBodyLossHSResponse) = response.coherent_parameter
response_loss_parameter(response::TwoBodyLossHSResponse) = response.loss_parameter

"""
One canonically routed Fourier graph carrying an opaque composite response.

The edge selected by `response_edge` remains in the coordinate graph only as a routing and
endpoint-provenance placeholder. It must never be interpreted as an independent statistical χ
propagator. Its momentum and Keldysh component specify which component of the opaque regular
response multiplies the remaining physical ψ graph.
"""
struct CompositeFourierDiagram{S<:Statistics,E1,E2}
    fourier::FourierDiagram{S,E1,E2,Nothing}
    response_edge::Int16
end

function CompositeFourierDiagram(
    fourier::FourierDiagram{S,E1,E2,Nothing}, response_edge::Integer
) where {S<:Statistics,E1,E2}
    1 <= response_edge <= E1 || throw(ArgumentError("invalid composite response edge"))
    return CompositeFourierDiagram{S,E1,E2}(fourier, convert(Int16, response_edge))
end

fourier_diagram(diagram::CompositeFourierDiagram) = diagram.fourier
coordinate_diagram(diagram::CompositeFourierDiagram) = coordinate_diagram(diagram.fourier)
momentum_basis(diagram::CompositeFourierDiagram) = momentum_basis(diagram.fourier)
edge_momenta(diagram::CompositeFourierDiagram) = edge_momenta(diagram.fourier)
function external_momentum_count(diagram::CompositeFourierDiagram)
    return external_momentum_count(diagram.fourier)
end
loop_momentum_count(diagram::CompositeFourierDiagram) = loop_momentum_count(diagram.fourier)
response_edge_index(diagram::CompositeFourierDiagram) = Int(diagram.response_edge)

function _composite_response_edge(diagram::CompositeFourierDiagram)
    return contractions(coordinate_diagram(diagram))[response_edge_index(diagram)]
end

function response_family(diagram::CompositeFourierDiagram)
    return field_family(_composite_response_edge(diagram).out)
end
function response_component(diagram::CompositeFourierDiagram)
    return propagator_type(_composite_response_edge(diagram))
end
function response_momentum(diagram::CompositeFourierDiagram)
    return edge_momenta(diagram)[response_edge_index(diagram)]
end

function physical_contractions(diagram::CompositeFourierDiagram{S}) where {S<:Statistics}
    index = response_edge_index(diagram)
    return Edge{S}[
        edge for
        (i, edge) in enumerate(contractions(coordinate_diagram(diagram))) if i != index
    ]
end

function Base.isequal(
    a::CompositeFourierDiagram{S1,E1a,E2a}, b::CompositeFourierDiagram{S2,E1b,E2b}
) where {S1<:Statistics,S2<:Statistics,E1a,E2a,E1b,E2b}
    return S1 === S2 &&
           E1a == E1b &&
           E2a == E2b &&
           isequal(a.fourier, b.fourier) &&
           a.response_edge == b.response_edge
end
Base.:(==)(a::CompositeFourierDiagram, b::CompositeFourierDiagram) = isequal(a, b)
function Base.hash(diagram::CompositeFourierDiagram, h::UInt)
    return hash(
        CompositeFourierDiagram, hash(diagram.response_edge, hash(diagram.fourier, h))
    )
end

"""Collection of routed outer graphs with one opaque response edge each."""
struct CompositeFourierDiagrams{C<:Number,S<:Statistics,E1,E2}
    diagrams::Dict{CompositeFourierDiagram{S,E1,E2},Vector{FourierContribution{C}}}
end

function CompositeFourierDiagrams{C,S,E1,E2}() where {C<:Number,S<:Statistics,E1,E2}
    K = CompositeFourierDiagram{S,E1,E2}
    return CompositeFourierDiagrams{C,S,E1,E2}(Dict{K,Vector{FourierContribution{C}}}())
end

function SmallCollections.default(
    ::Type{CompositeFourierDiagrams{C,S,E1,E2}}
) where {C<:Number,S<:Statistics,E1,E2}
    return CompositeFourierDiagrams{C,S,E1,E2}()
end

Base.length(collection::CompositeFourierDiagrams) = length(collection.diagrams)
Base.isempty(collection::CompositeFourierDiagrams) = isempty(collection.diagrams)
Base.iszero(collection::CompositeFourierDiagrams) = isempty(collection.diagrams)
Base.iterate(collection::CompositeFourierDiagrams) = iterate(collection.diagrams)
function Base.iterate(collection::CompositeFourierDiagrams, state)
    return iterate(collection.diagrams, state)
end
function Base.isequal(
    a::CompositeFourierDiagrams{C1,S1,E1a,E2a}, b::CompositeFourierDiagrams{C2,S2,E1b,E2b}
) where {C1<:Number,C2<:Number,S1<:Statistics,S2<:Statistics,E1a,E2a,E1b,E2b}
    return S1 === S2 && E1a == E1b && E2a == E2b && isequal(a.diagrams, b.diagrams)
end
Base.:(==)(a::CompositeFourierDiagrams, b::CompositeFourierDiagrams) = isequal(a, b)
Base.hash(collection::CompositeFourierDiagrams, h::UInt) = hash(collection.diagrams, h)

function _push_composite_fourier!(
    collection::CompositeFourierDiagrams{C,S,E1,E2},
    graph::CompositeFourierDiagram{S,E1,E2},
    coefficient::D,
    kinematic::MomentumPolynomial{ComplexRationals},
) where {C<:Number,D<:Number,S<:Statistics,E1,E2}
    _push_fourier_contribution!(collection.diagrams, graph, coefficient, kinematic)
    return collection
end

"""
Two-point self-energy carrying an opaque composite/resummed pair response.

`polarization` is `nothing` before kinetic lowering of the nested polarization; `context` is
`nothing` before Wigner transformation.
"""
struct ResponseSelfEnergy{Comp,S<:Statistics,O,R,P,Ctx} <: AbstractTwoPointFunction{S}
    keldysh::Comp
    retarded::Comp
    advanced::Comp
    response::R
    polarization::P
    target::FieldFamily{S}
    context::Ctx
end

order(::ResponseSelfEnergy{Comp,S,O}) where {Comp,S,O} = O
response_family(self_energy::ResponseSelfEnergy) = response_family(self_energy.response)
function response_polarization(self_energy::ResponseSelfEnergy)
    return if self_energy.polarization === nothing
        response_polarization(self_energy.response)
    else
        self_energy.polarization
    end
end
function response_coherent_parameter(self_energy::ResponseSelfEnergy)
    return response_coherent_parameter(self_energy.response)
end
function response_loss_parameter(self_energy::ResponseSelfEnergy)
    return response_loss_parameter(self_energy.response)
end
function gradient_order(
    ::ResponseSelfEnergy{Comp,S,O,R,P,Ctx}
) where {Comp,S,O,R,P,Ctx<:AbstractWignerContext}
    return Val(0)
end
function wigner_context(
    self_energy::ResponseSelfEnergy{Comp,S,O,R,P,Ctx}
) where {Comp,S,O,R,P,Ctx<:AbstractWignerContext}
    return self_energy.context
end

function Base.isequal(
    a::ResponseSelfEnergy{Ca,S1,O1,R1,P1,Ctx1}, b::ResponseSelfEnergy{Cb,S2,O2,R2,P2,Ctx2}
) where {Ca,Cb,S1<:Statistics,S2<:Statistics,O1,O2,R1,R2,P1,P2,Ctx1,Ctx2}
    return S1 === S2 &&
           O1 == O2 &&
           isequal(a.keldysh, b.keldysh) &&
           isequal(a.retarded, b.retarded) &&
           isequal(a.advanced, b.advanced) &&
           isequal(a.response, b.response) &&
           isequal(a.polarization, b.polarization) &&
           isequal(a.target, b.target) &&
           isequal(a.context, b.context)
end
Base.:(==)(a::ResponseSelfEnergy, b::ResponseSelfEnergy) = isequal(a, b)
function Base.hash(se::ResponseSelfEnergy{Comp,S,O}, h::UInt) where {Comp,S,O}
    return hash(
        ResponseSelfEnergy,
        hash(
            (
                O,
                se.keldysh,
                se.retarded,
                se.advanced,
                se.response,
                se.polarization,
                se.target,
                se.context,
            ),
            h,
        ),
    )
end

"""
Fourier-side self-energy whose regular HS line is an opaque composite response.

Unlike `FourierSelfEnergy`, this object is deliberately not a valid input to the ordinary Wigner
compiler. The response edge still carries χ routing provenance, and a dedicated physical lowering
must eliminate that placeholder into ψ response content before statistical atoms are constructed.
"""
const CompositeFourierSelfEnergy{C,S,O,E1,E2,R} = ResponseSelfEnergy{
    CompositeFourierDiagrams{C,S,E1,E2},S,O,R,Nothing,Nothing
}

function _composite_response_edge_index(
    graph::FourierDiagram{S,E1,E2,Nothing}, family::FieldFamily{S}
) where {S<:Statistics,E1,E2}
    found = 0
    for (index, edge) in enumerate(contractions(coordinate_diagram(graph)))
        isequal(field_family(edge.out), family) || continue
        found == 0 ||
            throw(ArgumentError("composite graph contains multiple response edges"))
        found = index
    end
    found == 0 && throw(ArgumentError("composite graph is missing its response edge"))
    return found
end

"""
    twopi_composite_fourier_self_energy(Γ₂, target, response_family; ...)

Construct the production Fourier-side carrier for the physical regular HS response. The target
line is cut while its endpoints are known, physical external segments are attached, and the
outer matter+response graph is canonically Fourier-routed before amputation. The response-family
edge is retained only as an opaque routing placeholder whose exact `Dreg[Ω[G]]` semantics live in
the attached `TwoBodyLossHSResponse`.

No response denominator is expanded into diagrams and χ is not lowered as a statistical species.
"""
function twopi_composite_fourier_self_energy(
    Γ::TwoPIEffectiveAction{C,S,O,E,E2},
    target_in::FieldFamily,
    response_in::FieldFamily;
    coherent_parameter::Symbol=:g,
    loss_parameter::Symbol=:γ,
) where {C<:Number,S<:Union{Boson,Mixed},O,E,E2}
    target = if S === Mixed
        promote_family(Mixed, target_in)
    elseif target_in isa FieldFamily{S}
        target_in
    else
        throw(ArgumentError("target field family statistics do not match Γ₂"))
    end
    response_family_field = if S === Mixed
        promote_family(Mixed, response_in)
    elseif response_in isa FieldFamily{S}
        response_in
    else
        throw(ArgumentError("response field family statistics do not match Γ₂"))
    end

    families = field_families(Γ)
    target in families || throw(ArgumentError("target field family is absent from Γ₂"))
    response_family_field in families ||
        throw(ArgumentError("response field family is absent from Γ₂"))
    isequal(target, response_family_field) &&
        throw(ArgumentError("target and response field families must be distinct"))

    polarization = twopi_fourier_self_energy(Γ, response_family_field)
    response = TwoBodyLossHSResponse(
        polarization,
        response_family_field;
        coherent_parameter=coherent_parameter,
        loss_parameter=loss_parameter,
    )

    SE = E - 1
    ST = max_edges(O)
    D = CompositeFourierDiagrams{C,S,SE,ST}
    components = SmallCollections.SmallDict{3,PropagatorType.T,D}((
        PropagatorType.Advanced => D(),
        PropagatorType.Retarded => D(),
        PropagatorType.Keldysh => D(),
    ))
    _foreach_physical_twopi_fourier_cut!(
        Γ, target, Val(SE), Val(ST)
    ) do destination_type, amputated, coeff, kinematic
        response_index = _composite_response_edge_index(amputated, response_family_field)
        graph = CompositeFourierDiagram(amputated, response_index)
        return _push_composite_fourier!(
            components[destination_type], graph, coeff, kinematic
        )
    end

    return CompositeFourierSelfEnergy{C,S,O,SE,ST,typeof(response)}(
        components[PropagatorType.Keldysh],
        components[PropagatorType.Retarded],
        components[PropagatorType.Advanced],
        response,
        nothing,
        target,
        nothing,
    )
end

function wigner_transform(::CompositeFourierSelfEnergy; gradient_order::Val=Val(0))
    return throw(
        ArgumentError(
            "composite HS response must be eliminated into physical ψ content before ordinary Wigner/statistical lowering",
        ),
    )
end
