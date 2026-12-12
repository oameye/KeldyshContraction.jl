"""Exact regular two-body-loss HS response components in KC's symmetric Keldysh basis."""
function _two_body_loss_regular_response(
    g::Real, γ::Real, ΩK::Number, ΩR::Number, ΩA::Number
)
    λ = g - im * γ
    λbar = g + im * γ
    λ2 = g * g + γ * γ
    QR = one(λ) + im * λ * ΩR
    QA = one(λbar) + im * λbar * ΩA

    retarded = -(λ * λ * ΩR) / QR
    advanced = -(λbar * λbar * ΩA) / QA
    keldysh = (-λ2 * ΩK + 2im * γ * (λ * ΩR + λbar * ΩA) - 2 * γ * λ2 * ΩR * ΩA) / (QR * QA)

    return (; keldysh, retarded, advanced)
end

"""
One homogeneous Wigner graph carrying a routed opaque pair response.

The embedded `CompositeFourierDiagram` retains the response edge only as routing provenance.
`physical_contractions` excludes that edge, so downstream physical-line lowering cannot interpret
χ as an independent quasiparticle.
"""
struct ResponseAwareWignerDiagram{S<:Statistics,E1,E2,Ctx<:AbstractWignerContext}
    composite::CompositeFourierDiagram{S,E1,E2}
    external_momentum::MomentumVariable
    context::Ctx
end

statistics(::ResponseAwareWignerDiagram{S}) where {S} = S
gradient_order(::ResponseAwareWignerDiagram) = Val(0)
fourier_diagram(diagram::ResponseAwareWignerDiagram) = fourier_diagram(diagram.composite)
function coordinate_diagram(diagram::ResponseAwareWignerDiagram)
    return coordinate_diagram(diagram.composite)
end
momentum_basis(diagram::ResponseAwareWignerDiagram) = momentum_basis(diagram.composite)
edge_momenta(diagram::ResponseAwareWignerDiagram) = edge_momenta(diagram.composite)
external_wigner_momentum(diagram::ResponseAwareWignerDiagram) = diagram.external_momentum
wigner_context(diagram::ResponseAwareWignerDiagram) = diagram.context
response_family(diagram::ResponseAwareWignerDiagram) = response_family(diagram.composite)
function response_component(diagram::ResponseAwareWignerDiagram)
    return response_component(diagram.composite)
end
function response_momentum(diagram::ResponseAwareWignerDiagram)
    return response_momentum(diagram.composite)
end
function physical_contractions(diagram::ResponseAwareWignerDiagram)
    return physical_contractions(diagram.composite)
end

function Base.isequal(
    a::ResponseAwareWignerDiagram{S,E1,E2,Ctx}, b::ResponseAwareWignerDiagram{S,E1,E2,Ctx}
) where {S<:Statistics,E1,E2,Ctx}
    return isequal(a.composite, b.composite) &&
           isequal(a.external_momentum, b.external_momentum) &&
           isequal(a.context, b.context)
end
Base.:(==)(a::ResponseAwareWignerDiagram, b::ResponseAwareWignerDiagram) = isequal(a, b)
function Base.hash(diagram::ResponseAwareWignerDiagram, h::UInt)
    return hash(
        ResponseAwareWignerDiagram,
        hash(diagram.context, hash(diagram.external_momentum, hash(diagram.composite, h))),
    )
end

function _homogeneous_response_wigner_diagram(
    diagram::CompositeFourierDiagram{S,E1,E2}
) where {S<:Statistics,E1,E2}
    external_momentum_count(diagram) == 1 || throw(
        ArgumentError(
            "response-aware homogeneous Wigner carrier requires one external momentum"
        ),
    )
    basis = momentum_basis(diagram)
    isempty(basis.variables) && error("response-aware Wigner input has no momentum basis")
    return ResponseAwareWignerDiagram{S,E1,E2,HomogeneousWignerContext}(
        diagram, basis[1], HomogeneousWignerContext()
    )
end

"""Concrete homogeneous Wigner collection with one opaque response factor per graph."""
struct ResponseAwareWignerDiagrams{C<:Number,S<:Statistics,E1,E2,Ctx<:AbstractWignerContext}
    diagrams::Dict{ResponseAwareWignerDiagram{S,E1,E2,Ctx},Vector{WignerContribution{C}}}
    context::Ctx
end

Base.length(collection::ResponseAwareWignerDiagrams) = length(collection.diagrams)
Base.isempty(collection::ResponseAwareWignerDiagrams) = isempty(collection.diagrams)
Base.iszero(collection::ResponseAwareWignerDiagrams) = isempty(collection.diagrams)
Base.iterate(collection::ResponseAwareWignerDiagrams) = iterate(collection.diagrams)
function Base.iterate(collection::ResponseAwareWignerDiagrams, state)
    return iterate(collection.diagrams, state)
end
wigner_context(collection::ResponseAwareWignerDiagrams) = collection.context
gradient_order(::ResponseAwareWignerDiagrams) = Val(0)

function _homogeneous_response_wigner_diagrams(
    diagrams::CompositeFourierDiagrams{C,S,E1,E2}
) where {C<:Number,S<:Statistics,E1,E2}
    context = HomogeneousWignerContext()
    K = ResponseAwareWignerDiagram{S,E1,E2,HomogeneousWignerContext}
    out = ResponseAwareWignerDiagrams{C,S,E1,E2,HomogeneousWignerContext}(
        Dict{K,Vector{WignerContribution{C}}}(), context
    )
    for (graph, contributions) in diagrams
        wigner_graph = _homogeneous_response_wigner_diagram(graph)
        values = Vector{WignerContribution{C}}(undef, length(contributions))
        @inbounds for i in eachindex(contributions)
            contribution = contributions[i]
            values[i] = WignerContribution{C}(
                contribution.coefficient, contribution.kinematic
            )
        end
        out.diagrams[wigner_graph] = values
    end
    return out
end

"""
Homogeneous Wigner self-energy with a nested exact HS response.

The response polarization remains a separate pure-ψ object. No χ `KineticLine`, statistical
atom, occupation, or dispersion object is constructed at this boundary.
"""
struct ResponseAwareWignerSelfEnergy{
    C<:Number,S<:Statistics,O,E1,E2,R,Ctx<:AbstractWignerContext
}
    keldysh::ResponseAwareWignerDiagrams{C,S,E1,E2,Ctx}
    retarded::ResponseAwareWignerDiagrams{C,S,E1,E2,Ctx}
    advanced::ResponseAwareWignerDiagrams{C,S,E1,E2,Ctx}
    response::R
    target::FieldFamily{S}
    context::Ctx
end

statistics(::ResponseAwareWignerSelfEnergy{C,S}) where {C,S} = S
order(::ResponseAwareWignerSelfEnergy{C,S,O}) where {C,S,O} = O
target_family(self_energy::ResponseAwareWignerSelfEnergy) = self_energy.target
function response_family(self_energy::ResponseAwareWignerSelfEnergy)
    return response_family(self_energy.response)
end
function response_polarization(self_energy::ResponseAwareWignerSelfEnergy)
    return response_polarization(self_energy.response)
end
function response_coherent_parameter(self_energy::ResponseAwareWignerSelfEnergy)
    return response_coherent_parameter(self_energy.response)
end
function response_loss_parameter(self_energy::ResponseAwareWignerSelfEnergy)
    return response_loss_parameter(self_energy.response)
end
keldysh_component(self_energy::ResponseAwareWignerSelfEnergy) = self_energy.keldysh
retarded_component(self_energy::ResponseAwareWignerSelfEnergy) = self_energy.retarded
advanced_component(self_energy::ResponseAwareWignerSelfEnergy) = self_energy.advanced
gradient_order(::ResponseAwareWignerSelfEnergy) = Val(0)
wigner_context(self_energy::ResponseAwareWignerSelfEnergy) = self_energy.context

function _response_aware_wigner_transform(
    self_energy::CompositeFourierSelfEnergy{C,S,O,E1,E2,R}, ::Val{0}
) where {C<:Number,S<:Statistics,O,E1,E2,R}
    context = HomogeneousWignerContext()
    return ResponseAwareWignerSelfEnergy{C,S,O,E1,E2,R,HomogeneousWignerContext}(
        _homogeneous_response_wigner_diagrams(self_energy.keldysh),
        _homogeneous_response_wigner_diagrams(self_energy.retarded),
        _homogeneous_response_wigner_diagrams(self_energy.advanced),
        self_energy.response,
        target_family(self_energy),
        context,
    )
end

function _response_aware_wigner_transform(
    ::CompositeFourierSelfEnergy, gradient_order::Val{G}
) where {G}
    return _unsupported_wigner_gradient(gradient_order)
end

"""
    response_aware_wigner_transform(composite; gradient_order=Val(0))

Lower a composite Fourier self-energy to a response-aware Wigner self-energy, keeping the
resummed pair-response propagator and nested pair polarization explicit.
"""
function response_aware_wigner_transform(
    self_energy::CompositeFourierSelfEnergy; gradient_order::Val=Val(0)
)
    return _response_aware_wigner_transform(self_energy, gradient_order)
end
