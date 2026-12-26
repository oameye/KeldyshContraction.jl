"""One physical ψ kinetic monomial multiplied by one opaque regular pair-response component."""
struct ResponseAwareKineticTerm{S<:Statistics,E1,E2}
    physical::KineticTerm{S,E1,E2}
    response_component::PropagatorType.T
    response_momentum::LinearMomentum
end

kinetic_lines(term::ResponseAwareKineticTerm) = kinetic_lines(term.physical)
kinematic_factor(term::ResponseAwareKineticTerm) = kinematic_factor(term.physical)
momentum_basis(term::ResponseAwareKineticTerm) = momentum_basis(term.physical)
function external_wigner_momentum(term::ResponseAwareKineticTerm)
    return external_wigner_momentum(term.physical)
end
response_component(term::ResponseAwareKineticTerm) = term.response_component
response_momentum(term::ResponseAwareKineticTerm) = term.response_momentum

function Base.isequal(
    a::ResponseAwareKineticTerm{S1,E1a,E2a}, b::ResponseAwareKineticTerm{S2,E1b,E2b}
) where {S1<:Statistics,S2<:Statistics,E1a,E2a,E1b,E2b}
    return S1 === S2 &&
           E1a == E1b &&
           E2a == E2b &&
           isequal(a.physical, b.physical) &&
           a.response_component === b.response_component &&
           isequal(a.response_momentum, b.response_momentum)
end
Base.:(==)(a::ResponseAwareKineticTerm, b::ResponseAwareKineticTerm) = isequal(a, b)
function Base.hash(term::ResponseAwareKineticTerm, h::UInt)
    return hash(
        ResponseAwareKineticTerm,
        hash(term.response_momentum, hash(term.response_component, hash(term.physical, h))),
    )
end

"""Exact physical-line kinetic expression with an unresolved nested `Dreg[Ω[G]]` factor."""
const ResponseAwareKineticExpression{C,S,E1,E2,Ctx} = ContextExpression{
    ResponseAwareKineticTerm{S,E1,E2},C,S,0,Ctx,:response_aware_kinetic
}

function _lower_response_aware_kinetic_term(
    graph::ResponseAwareWignerDiagram{S,E1,E2,Ctx},
    contribution::WignerContribution{C},
    ::Type{D},
) where {C<:Number,D<:Number,S<:Statistics,E1,E2,Ctx<:AbstractWignerContext}
    response_index = response_edge_index(graph.composite)
    source_edges = contractions(coordinate_diagram(graph))
    routed_momenta = edge_momenta(graph)
    physical_count = E1 - 1
    lines = Vector{KineticLine{S}}(undef, physical_count)
    keldysh_count = Int8(0)
    destination = 1

    @inbounds for source in eachindex(source_edges)
        source == response_index && continue
        line, is_statistical = _lower_kinetic_line(
            source_edges[source], routed_momenta[source]
        )
        lines[destination] = line
        destination += 1
        keldysh_count += is_statistical
    end

    physical = KineticTerm{S,physical_count,E2}(
        KineticMonomial(lines, Val(physical_count)),
        topology(coordinate_diagram(graph)),
        momentum_basis(graph),
        external_wigner_momentum(graph),
        contribution.kinematic,
    )
    term = ResponseAwareKineticTerm{S,physical_count,E2}(
        physical, response_component(graph), response_momentum(graph)
    )
    phase = convert(D, (-im)^Int(keldysh_count))
    coefficient = _simplify(convert(D, contribution.coefficient) * phase)
    return term, coefficient
end

function kinetic_expression(
    diagrams::ResponseAwareWignerDiagrams{C,S,E1,E2,Ctx}
) where {C<:Number,S<:Statistics,E1,E2,Ctx<:AbstractWignerContext}
    D = kinetic_coefficient_type(C)
    physical_count = E1 - 1
    out = ResponseAwareKineticExpression{D,S,physical_count,E2,Ctx}(
        wigner_context(diagrams)
    )
    for (graph, contributions) in diagrams
        for contribution in contributions
            term, coefficient = _lower_response_aware_kinetic_term(graph, contribution, D)
            push!(out, term, coefficient)
        end
    end
    return out
end

"""
Response-aware physical ψ self-energy after spectral/statistical lowering of physical lines.

`polarization` is the spectral/statistical lowering of the nested pair polarization, wrapped in a
`ResponseAwareKineticPolarization` that records only the physical ψ family. It is retained as a
nested response input and is never interpreted as a χ distribution or χ quasiparticle collision.
"""
const ResponseAwareKineticSelfEnergy{C,S,O,E1,E2,R,P,Ctx} = ResponseSelfEnergy{
    ResponseAwareKineticExpression{C,S,E1,E2,Ctx},S,O,R,P,Ctx
}

"""
Pure-ψ pair polarization after spectral/statistical lowering of its physical lines.

Only the physical ψ family is recorded. The χ target of the underlying polarization is dropped,
so ordinary kinetic self-energy methods such as `off_shell_collision_expression` do not apply.
"""
struct ResponseAwareKineticPolarization{
    C<:Number,S<:Statistics,O,E1,E2,G,Ctx<:AbstractWignerContext
}
    keldysh::KineticExpression{C,S,E1,E2,G,Ctx}
    retarded::KineticExpression{C,S,E1,E2,G,Ctx}
    advanced::KineticExpression{C,S,E1,E2,G,Ctx}
    parameter::ParameterMonomial
    physical_family::FieldFamily{S}
    context::Ctx
end

order(::ResponseAwareKineticPolarization{C,S,O}) where {C,S,O} = O
statistics(::ResponseAwareKineticPolarization{C,S}) where {C,S} = S
parameters(polarization::ResponseAwareKineticPolarization) = polarization.parameter
wigner_context(polarization::ResponseAwareKineticPolarization) = polarization.context
function gradient_order(
    ::ResponseAwareKineticPolarization{C,S,O,E1,E2,G}
) where {C,S,O,E1,E2,G}
    return Val(G)
end
keldysh_component(polarization::ResponseAwareKineticPolarization) = polarization.keldysh
retarded_component(polarization::ResponseAwareKineticPolarization) = polarization.retarded
advanced_component(polarization::ResponseAwareKineticPolarization) = polarization.advanced
function response_physical_family(polarization::ResponseAwareKineticPolarization)
    return polarization.physical_family
end

function _assert_physical_kinetic_family(
    expression::KineticExpression, excluded_response_family::FieldFamily{S}
) where {S<:Statistics}
    for (term, _) in expression
        for line in kinetic_lines(term)
            !isequal(line.family, excluded_response_family) || throw(
                ArgumentError("nested HS polarization contains a nonphysical kinetic line"),
            )
        end
    end
    return nothing
end

function _response_aware_kinetic_polarization(
    polarization::KineticSelfEnergy{C,S,O,E1,E2,G,Ctx},
    family::FieldFamily{S},
    excluded_response_family::FieldFamily{S},
) where {C<:Number,S<:Statistics,O,E1,E2,G,Ctx<:AbstractWignerContext}
    _assert_physical_kinetic_family(polarization.keldysh, excluded_response_family)
    _assert_physical_kinetic_family(polarization.retarded, excluded_response_family)
    _assert_physical_kinetic_family(polarization.advanced, excluded_response_family)
    return ResponseAwareKineticPolarization{C,S,O,E1,E2,G,Ctx}(
        polarization.keldysh,
        polarization.retarded,
        polarization.advanced,
        polarization.parameter,
        family,
        wigner_context(polarization),
    )
end

function kinetic_expression(
    self_energy::ResponseAwareWignerSelfEnergy{C,S,O,E1,E2,R,Ctx}
) where {C<:Number,S<:Statistics,O,E1,E2,R,Ctx<:AbstractWignerContext}
    polarization_wigner = wigner_transform(response_polarization(self_energy.response))
    polarization_kinetic = _response_aware_kinetic_polarization(
        kinetic_expression(polarization_wigner),
        target_family(self_energy),
        response_family(self_energy.response),
    )

    keldysh = kinetic_expression(self_energy.keldysh)
    retarded = kinetic_expression(self_energy.retarded)
    advanced = kinetic_expression(self_energy.advanced)
    D = kinetic_coefficient_type(C)
    physical_count = E1 - 1
    return ResponseAwareKineticSelfEnergy{
        D,S,O,physical_count,E2,R,typeof(polarization_kinetic),Ctx
    }(
        keldysh,
        retarded,
        advanced,
        self_energy.response,
        polarization_kinetic,
        target_family(self_energy),
        self_energy.context,
    )
end

"""Affine homogeneous KB collision with an exact nested pair response."""
struct ResponseAwareOffShellCollisionExpression{
    C<:Number,S<:Statistics,O,E1,E2,R,P,Ctx<:AbstractWignerContext
}
    offset::ResponseAwareKineticExpression{C,S,E1,E2,Ctx}
    distribution_coefficient::ResponseAwareKineticExpression{C,S,E1,E2,Ctx}
    response::R
    polarization::P
    target::FieldFamily{S}
    context::Ctx
end

statistics(::ResponseAwareOffShellCollisionExpression{C,S}) where {C,S} = S
order(::ResponseAwareOffShellCollisionExpression{C,S,O}) where {C,S,O} = O
target_family(collision::ResponseAwareOffShellCollisionExpression) = collision.target
function response_family(collision::ResponseAwareOffShellCollisionExpression)
    return response_family(collision.response)
end
function response_polarization(collision::ResponseAwareOffShellCollisionExpression)
    return collision.polarization
end
function response_coherent_parameter(collision::ResponseAwareOffShellCollisionExpression)
    return response_coherent_parameter(collision.response)
end
function response_loss_parameter(collision::ResponseAwareOffShellCollisionExpression)
    return response_loss_parameter(collision.response)
end
gradient_order(::ResponseAwareOffShellCollisionExpression) = Val(0)
wigner_context(collision::ResponseAwareOffShellCollisionExpression) = collision.context
collision_offset(collision::ResponseAwareOffShellCollisionExpression) = collision.offset
function collision_distribution_coefficient(
    collision::ResponseAwareOffShellCollisionExpression
)
    return collision.distribution_coefficient
end

function off_shell_collision(
    self_energy::ResponseAwareKineticSelfEnergy{C,S,O,E1,E2,R,P,Ctx}
) where {C<:Number,S<:Statistics,O,E1,E2,R,P,Ctx<:AbstractWignerContext}
    D = promote_type(C, ComplexRationals)
    offset = convert(D, im) * self_energy.keldysh
    distribution_coefficient =
        -convert(D, im) * (self_energy.retarded - self_energy.advanced)
    return ResponseAwareOffShellCollisionExpression{D,S,O,E1,E2,R,P,Ctx}(
        offset,
        distribution_coefficient,
        self_energy.response,
        self_energy.polarization,
        target_family(self_energy),
        self_energy.context,
    )
end

function spectral_dispersive(::ResponseAwareOffShellCollisionExpression)
    return throw(
        ArgumentError(
            "resummed pair response has no assumed quasiparticle shell; use a controlled weak-response expansion or a dedicated response spectral backend before ordinary frequency reduction",
        ),
    )
end
