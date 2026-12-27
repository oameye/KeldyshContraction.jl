############################################################
#  Unified Public API Layer & Base/LinearAlgebra Protocols
############################################################

#########################
#  Core Inspection Docs
#########################

@doc """
    field_families(x)

Return the physical field families carried by an interaction or 2PI effective action.
""" field_families

@doc """
    momentum(x)

Return the routed linear momentum carried by a kinetic line, occupation atom, dispersion
atom, statistical atom, spectral line identity, or momentum component.
""" momentum

@doc """
    target_family(x)

Return the physical field family selected for an external two-point function or kinetic
result.
""" target_family

@doc """
    parameters(x)

Return the perturbative parameter monomial, or the available monomials for a multi-process
result.
""" parameters

@doc """
    matrix(x)

Assemble the statistics-specific 2x2 Keldysh matrix of a propagator, self-energy, Nambu
block, or Matsubara-Keldysh block, or return the numeric matrix of a projected collision
operator.
""" matrix

@doc """
    order(x)

Return the perturbative order represented by `x`.
""" order

@doc """
    statistics(x)

Return the field statistics (`Boson`, `Fermion`, or `Mixed`) represented by `x`.
""" statistics

@doc """
    topologies(diagrams)

Group diagrams by their canonical uncolored bulk topology signature.
""" topologies

@doc """
    wigner_transform(x; gradient_order=Val(0))
    wigner_transform(x, context::InhomogeneousWignerContext; gradient_order=Val(1))

Transform a Fourier-space propagator or self-energy to Wigner variables while preserving
exact momentum routing, derivative kinematics, target provenance, and finite equal-time
regularisation. Supports `gradient_order=Val(0)` (homogeneous) and `gradient_order=Val(1)`
(inhomogeneous); the current kinetic compiler requires `gradient_order=Val(0)`.
""" wigner_transform

#########################
#  Unified `component`
#########################

"""
    component(x, which::Symbol)
    component(block::MatsubaraKeldyshBlock, b1::ContourBranch.T, b2::ContourBranch.T)
    component(V::EffectiveVertex, keldysh::NTuple)
    component(Λ::BetheSalpeterKernel, keldysh::NTuple{4,KeldyshIndex.T})

Select a semantic component from any multi-component object:
- Two-point functions (`DressedPropagator`, `SelfEnergy`, and Fourier/Wigner/kinetic/indexed
  representations): `:keldysh` (`:K`), `:retarded` (`:R`), or `:advanced` (`:A`).
- `MatsubaraKeldyshBlock`: `:retarded` (`:R`), `:advanced` (`:A`), `:keldysh` (`:K`),
  `:lesser`, `:greater`, `:matsubara`, `:right_mixing`, `:left_mixing`, or a pair of
  `ContourBranch.T` branches.
- `NambuSelfEnergy`: `:normal`, `:anomalous`, `:anomalous_bar`, or `:normal_transpose`.
- Affine collision containers (`OffShellCollisionExpression`, `SpectralDispersiveCollision`,
  `FiniteWidthFrequencyCollision`, `FiniteWidthEvaluatedCollision`): `:offset` or
  `:distribution`.
- Finite-width linearizations: `:total`, `:occupation`, or `:spectral`.
- `EffectiveVertex` and `BetheSalpeterKernel`: an `NTuple` of `KeldyshIndex.T` indices.
"""
function component(x::AbstractTwoPointFunction, which::Symbol)
    if which === :keldysh || which === :K
        return keldysh_component(x)
    elseif which === :retarded || which === :R
        return retarded_component(x)
    elseif which === :advanced || which === :A
        return advanced_component(x)
    end
    return throw(
        ArgumentError(
            "unknown two-point component :$which; expected :keldysh, :retarded, or :advanced",
        ),
    )
end

function component(block::MatsubaraKeldyshBlock, which::Symbol)
    if which === :retarded || which === :R
        return block.retarded
    elseif which === :advanced || which === :A
        return block.advanced
    elseif which === :keldysh || which === :K
        return keldysh_component(block)
    elseif which === :lesser
        return lesser_component(block)
    elseif which === :greater
        return greater_component(block)
    elseif which === :matsubara
        return matsubara_component(block)
    elseif which === :right_mixing
        return right_mixing_component(block)
    elseif which === :left_mixing
        return left_mixing_component(block)
    end
    return throw(
        ArgumentError(
            "unknown MatsubaraKeldyshBlock component :$which; expected :retarded, :advanced, :keldysh, :lesser, :greater, :matsubara, :right_mixing, or :left_mixing",
        ),
    )
end

function component(block::MatsubaraKeldyshBlock, b1::ContourBranch.T, b2::ContourBranch.T)
    return branch_component(block, b1, b2)
end

function component(V::EffectiveVertex, keldysh::NTuple{N,KeldyshIndex.T}) where {N}
    return vertex_component(V, keldysh)
end

function component(Λ::BetheSalpeterKernel, keldysh::NTuple{4,KeldyshIndex.T})
    return bethe_salpeter_component(Λ, keldysh)
end

function component(Σ::NambuTwoPISelfEnergy, which::Symbol)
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
            "unknown NambuSelfEnergy component :$which; expected :normal, :anomalous, :anomalous_bar, or :normal_transpose",
        ),
    )
end

function component(collision::AffineCollision, which::Symbol)
    if which === :offset
        return collision_offset(collision)
    elseif which === :distribution
        return collision_distribution_coefficient(collision)
    end
    return throw(
        ArgumentError(
            "unknown affine collision component :$which; expected :offset or :distribution"
        ),
    )
end

function component(response::FiniteWidthLinearization, which::Symbol)
    if which === :total
        return response.terms
    elseif which === :occupation
        return response.occupation
    elseif which === :spectral
        return response.spectral
    end
    return throw(
        ArgumentError(
            "unknown finite-width linearization component :$which; expected :total, :occupation, or :spectral",
        ),
    )
end

#########################
#  Unified `render`
#########################

"""
    render(x, format::Symbol; kwargs...) -> String
    render(io::IO, x, format::Symbol; kwargs...) -> Nothing

Render a Keldysh object to a supported format:
- `:latex`: LaTeX math representation (expressions, Lagrangians, diagrams, propagators,
  self-energies, and kinetic/collision stages).
- `:typst`: Typst math representation (expressions, Lagrangians, and coordinate diagrams).
- `:tikz`: `tikz-feynman` LaTeX diagram (`standalone`, `component`, `caption`, `boson_style`)
  for diagram, propagator, self-energy, and 2PI effective-action containers.
- `:dot`: Graphviz DOT diagram (`graph_name`, `component`, `caption`).
- `:svg`: standalone zero-dependency SVG diagram (`width`, `height`, `columns`, `component`, `caption`).
"""
function render(
    x,
    format::Symbol;
    standalone::Bool=false,
    component::Symbol=:all,
    caption::String="",
    boson_style::String="boson",
    graph_name::String="FeynmanDiagram",
    width::Int=360,
    height::Int=220,
    columns::Int=2,
)::String
    if format === :latex
        return latex_string(x)
    elseif format === :typst
        return typst_string(x)
    elseif format === :tikz
        return to_tikz(x; standalone, component, caption, boson_style)
    elseif format === :dot
        return to_dot(x; graph_name, component, caption)
    elseif format === :svg
        return to_svg(x; width, height, columns, component, caption)
    end
    return throw(
        ArgumentError(
            "unknown render format :$format; expected :latex, :typst, :tikz, :dot, or :svg"
        ),
    )
end

function render(
    io::IO,
    x,
    format::Symbol;
    standalone::Bool=false,
    component::Symbol=:all,
    caption::String="",
    boson_style::String="boson",
    graph_name::String="FeynmanDiagram",
    width::Int=360,
    height::Int=220,
    columns::Int=2,
)::Nothing
    if format === :latex
        write_latex(io, x)
        return nothing
    elseif format === :typst
        write_typst(io, x)
        return nothing
    end
    write(
        io,
        render(
            x,
            format;
            standalone,
            component,
            caption,
            boson_style,
            graph_name,
            width,
            height,
            columns,
        ),
    )
    return nothing
end

#########################
#  Lowercase Verb Dispatch on Core IR Types
#########################

"""
    propagator(S, order::Int; target=nothing, simplify=true, preserve_regularisation=true)

Compute the order-`order` dressed Keldysh propagator for a `QExpr` or local interaction.
"""
function propagator(
    L::AbstractLocalInteraction,
    O::Int;
    target::Union{Nothing,FieldFamily}=nothing,
    simplify::Bool=true,
    preserve_regularisation::Bool=true,
)
    return DressedPropagator(L, O; target, simplify, preserve_regularisation)
end

function self_energy(
    L::AbstractLocalInteraction,
    O::Int;
    target::Union{Nothing,FieldFamily}=nothing,
    simplify::Bool=true,
    preserve_regularisation::Bool=true,
)
    return SelfEnergy(propagator(L, O; target, simplify, preserve_regularisation))
end

function self_energy(
    G::Union{CoordinateDressedPropagator,FourierDressedPropagator}; skeleton::Bool=false
)
    return skeleton ? skeleton_self_energy(G) : SelfEnergy(G)
end

function self_energy(
    Γ::TwoPIEffectiveAction,
    target_pos::Union{Nothing,FieldFamily}=nothing;
    target::Union{Nothing,FieldFamily}=target_pos,
    physical::Bool=true,
    channel::Symbol=:normal,
)
    selected = if target === nothing
        fams = field_families(Γ)
        length(fams) == 1 || throw(
            ArgumentError("multi-family TwoPIEffectiveAction requires an explicit target"),
        )
        only(fams)
    else
        promote_family(statistics(Γ), target)
    end
    return twopi_self_energy(Γ, selected; physical, channel)
end

function twopi_action(L::AbstractLocalInteraction, O::Int; anomalous::Bool=false)
    return TwoPIEffectiveAction(L, O; anomalous)
end

"""
    nambu_self_energy(Γ[, target]; physical=true)

Compute the full 2x2 Nambu-Gor'kov 2PI self-energy block from a 2PI effective action `Γ`.
"""
function nambu_self_energy(
    Γ::TwoPIEffectiveAction,
    target_pos::Union{Nothing,FieldFamily}=nothing;
    target::Union{Nothing,FieldFamily}=target_pos,
    physical::Bool=true,
)
    selected = if target === nothing
        fams = field_families(Γ)
        length(fams) == 1 || throw(
            ArgumentError("multi-family TwoPIEffectiveAction requires an explicit target"),
        )
        only(fams)
    else
        promote_family(statistics(Γ), target)
    end
    return NambuSelfEnergy(Γ, selected; physical)
end

"""
    bethe_salpeter(Γ[, target1[, target2]]; physical=true)
    bethe_salpeter(Σ[, target2]; physical=true)

Compute the four-point 2PI Bethe-Salpeter irreducible kernel `δΣ / δG` from a 2PI
effective action `Γ` or 2PI self-energy `Σ`.
"""
function bethe_salpeter(
    Γ::TwoPIEffectiveAction,
    target1::Union{Nothing,FieldFamily}=nothing,
    target2::Union{Nothing,FieldFamily}=target1;
    physical::Bool=true,
)
    if target1 === nothing
        return bethe_salpeter_kernel(Γ; physical)
    end
    t2 = target2 === nothing ? target1 : target2
    return bethe_salpeter_kernel(Γ, target1, t2; physical)
end

function bethe_salpeter(
    Σ::TwoPISelfEnergyFunctional,
    target2::Union{Nothing,FieldFamily}=nothing;
    physical::Bool=true,
)
    t2 = target2 === nothing ? target_family(Σ) : target2
    return bethe_salpeter_kernel(Σ, t2; physical)
end

function bethe_salpeter(
    Σ::CoordinateSelfEnergy, target2::Union{Nothing,FieldFamily}=nothing
)
    t2 = target2 === nothing ? target_family(Σ) : target2
    return bethe_salpeter_kernel(Σ, t2)
end

#########################
#  2PI `differentiate` & `physical_project`
#########################

"""
    differentiate(Γ₂::TwoPIEffectiveAction[, target]; channel=:normal)
    differentiate(Σ::TwoPISelfEnergyFunctional, target2)
    differentiate(poly::BackgroundPolynomial, field::BackgroundField)

Take a formal functional or background derivative:
- `differentiate(Γ₂, target)` returns the formal (unprojected) 2PI self-energy functional
  `δΓ₂ / δG` retaining internal `G_qq` lines.
- `differentiate(Σ, target2)` returns the formal 2PI Bethe-Salpeter four-point kernel
  `δΣ / δG`.
- `differentiate(poly, field)` differentiates a condensate background polynomial with respect
  to `field`.
"""
function differentiate(
    Γ::TwoPIEffectiveAction, target::FieldFamily; channel::Symbol=:normal
)
    return twopi_self_energy(Γ, target; channel, physical=false)
end

function differentiate(Γ::TwoPIEffectiveAction; channel::Symbol=:normal)
    families = field_families(Γ)
    length(families) == 1 || throw(
        ArgumentError(
            "a multi-family 2PI effective action requires an explicit differentiation target",
        ),
    )
    return twopi_self_energy(Γ, only(families); channel, physical=false)
end

function differentiate(Σ::TwoPISelfEnergyFunctional, target2::FieldFamily)
    return bethe_salpeter_kernel(Σ, target2; physical=false)
end

function differentiate(poly::BackgroundPolynomial, field::BackgroundField)
    return differentiate_background(poly, field)
end

"""
    physical_project(Σ::TwoPISelfEnergyFunctional) -> SelfEnergy
    physical_project(Σ::NambuSelfEnergy) -> NambuSelfEnergy
    physical_project(Λ::BetheSalpeterKernel) -> BetheSalpeterKernel

Project a formal 2PI self-energy, Nambu self-energy block, or Bethe-Salpeter kernel onto the
physical Keldysh propagator manifold, discarding structural-zero components and causal zero
loops.
"""
physical_project(Σ::TwoPISelfEnergyFunctional) = physical_self_energy(Σ)
physical_project(Λ::BetheSalpeterKernel) = physical_bethe_salpeter_kernel(Λ)

#########################
#  Unified `evaluate`, `linearize`, `project`
#########################

"""
    evaluate(x, args...; kwargs...)

Evaluate a symbolic momentum, vertex, flavor, background, kinetic, or spectral object.

Supports `LinearMomentum`, kinematic polynomials, [`VertexKernel`](@ref) factors, flavor
polynomials, background polynomials, occupation polynomials, collision kernels, spectral
self-energy kernels, [`LorentzianSpectralData`](@ref), and finite-width collision
expressions at supplied numerical or symbolic data.
"""
evaluate(m::LinearMomentum, basis_momenta) = evaluate_linear_momentum(m, basis_momenta)
function evaluate(poly::MomentumPolynomial, basis_momenta)
    return evaluate_kinematic_factor(poly, basis_momenta)
end
function evaluate(kernel::VertexKernel, vf::VertexFactor, basis_momenta)
    return evaluate_vertex_factor(kernel, vf, basis_momenta)
end
function evaluate(vf::VertexFactor, kernel::VertexKernel, basis_momenta)
    return evaluate_vertex_factor(kernel, vf, basis_momenta)
end
function evaluate(
    kernel::VertexKernel,
    contribution::NonLocalFourierContribution,
    basis_momenta;
    vertex_momenta=basis_momenta,
)
    return evaluate_nonlocal_contribution(
        kernel, contribution, basis_momenta; vertex_momenta
    )
end
function evaluate(
    kernel::VertexKernel,
    contribution::IndexedNonLocalFourierContribution,
    basis_momenta;
    vertex_momenta=basis_momenta,
)
    return evaluate_nonlocal_contribution(
        kernel, contribution, basis_momenta; vertex_momenta
    )
end
function evaluate(
    kernel::VertexKernel,
    contribution::IndexedNonLocalFourierContribution,
    basis_momenta,
    flavor_value::Number;
    vertex_momenta=basis_momenta,
)
    return evaluate_nonlocal_contribution(
        kernel, contribution, basis_momenta, flavor_value; vertex_momenta
    )
end
function evaluate(poly::OccupationPolynomial, bg::PointwiseOccupationBackground)
    return evaluate_occupation_polynomial(poly, bg)
end
function evaluate(
    poly::OccupationPolynomial, bg::MomentumOccupationBackground, basis_momenta
)
    return evaluate_occupation_polynomial(poly, bg, basis_momenta)
end
function evaluate(lin::OccupationLinearization, bg::PointwiseOccupationBackground)
    return evaluate_occupation_linearization(lin, bg)
end
function evaluate(
    lin::OccupationLinearization, bg::MomentumOccupationBackground, basis_momenta
)
    return evaluate_occupation_linearization(lin, bg, basis_momenta)
end
function evaluate(kernel::LinearizedCollisionKernel, bg::OccupationBackground)
    return evaluate_collision_background(kernel, bg)
end
function evaluate(kernel::SpectralSelfEnergyKernel, bg::OccupationBackground)
    return evaluate_spectral_self_energy_background(kernel, bg)
end
function evaluate(
    collision::FiniteWidthFrequencyCollision,
    model::LorentzianSpectralModel,
    freq::FixedFrequency,
)
    return evaluate_finite_width_collision(collision, model, freq.ω)
end
function evaluate(
    collision::FiniteWidthFrequencyCollision,
    model::LorentzianSpectralModel,
    ω_external::Real,
)
    return evaluate_finite_width_collision(collision, model, ω_external)
end
function evaluate(
    collision::FiniteWidthFrequencyCollision,
    model::LorentzianSpectralModel,
    ::IntegrateExternal,
)
    return evaluate_external_finite_width_collision(collision, model)
end
evaluate(data::LorentzianSpectralData, ω::Real) = lorentzian_spectral_value(data, ω)
evaluate(p::Union{FlavorPolynomial,IndexTensor}, value) = evaluate_flavor(p, value)
evaluate(poly::BackgroundPolynomial, values) = substitute_background(poly, values)

"""
    linearize(x, args...)

Linearize an occupation polynomial, collision kernel, collision moment projection, or
finite-width collision expression around a background state:
- `linearize(kernel)` / `linearize(kernel, bg)`: symbolic or background-evaluated Fréchet
  derivative of a strict-QP `CollisionKernel`.
- `linearize(projection)` / `linearize(projection, bg)`: symbolic or background-evaluated
  linearization of a `CollisionMomentProjection`.
- `linearize(fw, model, bg, FixedFrequency(ω))` / `linearize(fw, model, bg, IntegrateExternal())`:
  fixed-model finite-width linearization (zero spectral-model response).
- `linearize(fw, model, bg, response_fn, FixedFrequency(ω)[, R])` /
  `linearize(fw, model, bg, response_fn, IntegrateExternal()[, R])`:
  self-consistent finite-width linearization where `response_fn(atom, line) -> (δE, δΓ, δZ)`
  supplies the spectral response per occupation channel (default scalar type `R = M`).
"""
linearize(poly::OccupationPolynomial) = occupation_linearization(poly)
linearize(kernel::CollisionKernel) = linearize_collision_kernel(kernel)
function linearize(kernel::CollisionKernel, bg::OccupationBackground)
    return linearize_collision_kernel(kernel, bg)
end
linearize(projection::CollisionMomentProjection) = linearize_collision_moment(projection)
function linearize(projection::CollisionMomentProjection, bg::OccupationBackground)
    return linearize_collision_moment(projection, bg)
end
function linearize(
    collision::FiniteWidthFrequencyCollision,
    model::LorentzianSpectralModel{M,S},
    background::PointwiseOccupationBackground,
    freq::FixedFrequency,
) where {M<:Real,S<:Statistics}
    return linearize_finite_width_collision(
        collision, model, background, _empty_occupation_spectral_response(M, S), freq.ω
    )
end
function linearize(
    collision::FiniteWidthFrequencyCollision,
    model::LorentzianSpectralModel{M,S},
    background::PointwiseOccupationBackground,
    ω_external::Real,
) where {M<:Real,S<:Statistics}
    return linearize_finite_width_collision(
        collision, model, background, _empty_occupation_spectral_response(M, S), ω_external
    )
end
function linearize(
    collision::FiniteWidthFrequencyCollision,
    model::LorentzianSpectralModel{M,S},
    background::PointwiseOccupationBackground,
    ::IntegrateExternal,
) where {M<:Real,S<:Statistics}
    return linearize_external_spectral_collision(
        collision, model, background, _empty_occupation_spectral_response(M, S)
    )
end
function linearize(
    collision::FiniteWidthFrequencyCollision{C,S},
    model::LorentzianSpectralModel{M,S},
    background::PointwiseOccupationBackground,
    response::OccupationSpectralResponse,
    freq::FixedFrequency,
) where {C<:Number,S<:Statistics,M<:Real}
    return linearize_finite_width_collision(collision, model, background, response, freq.ω)
end
function linearize(
    collision::FiniteWidthFrequencyCollision{C,S},
    model::LorentzianSpectralModel{M,S},
    background::PointwiseOccupationBackground,
    response::OccupationSpectralResponse,
    ω_external::Real,
) where {C<:Number,S<:Statistics,M<:Real}
    return linearize_finite_width_collision(
        collision, model, background, response, ω_external
    )
end
function linearize(
    collision::FiniteWidthFrequencyCollision{C,S},
    model::LorentzianSpectralModel{M,S},
    background::PointwiseOccupationBackground,
    response::OccupationSpectralResponse,
    ::IntegrateExternal,
) where {C<:Number,S<:Statistics,M<:Real}
    return linearize_external_spectral_collision(collision, model, background, response)
end
function linearize(
    collision::FiniteWidthFrequencyCollision{C,S},
    model::LorentzianSpectralModel{M,S},
    background::PointwiseOccupationBackground,
    response_fn::F,
    freq::FixedFrequency,
    ::Type{R}=M,
) where {C<:Number,S<:Statistics,M<:Real,F,R<:Real}
    response = _build_occupation_spectral_response(collision, response_fn, R)
    return linearize_finite_width_collision(collision, model, background, response, freq.ω)
end
function linearize(
    collision::FiniteWidthFrequencyCollision{C,S},
    model::LorentzianSpectralModel{M,S},
    background::PointwiseOccupationBackground,
    response_fn::F,
    ω_external::Real,
    ::Type{R}=M,
) where {C<:Number,S<:Statistics,M<:Real,F,R<:Real}
    response = _build_occupation_spectral_response(collision, response_fn, R)
    return linearize_finite_width_collision(
        collision, model, background, response, ω_external
    )
end
function linearize(
    collision::FiniteWidthFrequencyCollision{C,S},
    model::LorentzianSpectralModel{M,S},
    background::PointwiseOccupationBackground,
    response_fn::F,
    ::IntegrateExternal,
    ::Type{R}=M,
) where {C<:Number,S<:Statistics,M<:Real,F,R<:Real}
    response = _build_occupation_spectral_response(collision, response_fn, R)
    return linearize_external_spectral_collision(collision, model, background, response)
end

const _MomentProjectablePublic = Union{
    _MomentProjectableCollision,LinearizedCollisionIntegrandKernel
}

"""
    project(kernel, ::NumberMoment)
    project(kernel, ::EnergyMoment)
    project(kernel, descriptor)
    project(linearized, basis, closure, functional)
    project(linearized, left::Tuple, right::Tuple, closure_fn, functional_fn[, closure_type=Float64[, value_type=Float64]])

Project a collision kernel onto a moment or a linearized collision operator onto a matrix.

Supports nonlinear, linearized, background-evaluated, and integrand collision kernels with
[`NumberMoment`](@ref), [`EnergyMoment`](@ref), or custom descriptors, as well as
finite-dimensional matrix assembly `K_ij` using plain callables
`(right_mode, atom) -> amplitude` and `(left_mode, sector, atom, response) -> entry`.
"""
project(kernel::_MomentProjectablePublic, ::NumberMoment) = number_moment_projection(kernel)
project(kernel::_MomentProjectablePublic, ::EnergyMoment) = energy_moment_projection(kernel)
function project(kernel::_MomentProjectablePublic, descriptor)
    return project_collision_moment(kernel, descriptor)
end
function project(
    kernel_or_response::Union{BackgroundLinearizedCollisionKernel,FiniteWidthLinearization},
    basis::CollisionProjectionBasis,
    closure::CollisionPerturbationClosure,
    functional::CollisionProjectionFunctional,
)
    return projected_collision_matrix(kernel_or_response, basis, closure, functional)
end
function project(
    kernel::LinearizedCollisionIntegrandKernel,
    basis::CollisionProjectionBasis,
    closure::MomentumPerturbationClosure,
    functional::MomentumProjectionFunctional,
)
    return projected_collision_matrix(kernel, basis, closure, functional)
end
function project(
    kernel_or_response::Union{BackgroundLinearizedCollisionKernel,FiniteWidthLinearization},
    left::Tuple,
    right::Tuple,
    closure_fn::F1,
    functional_fn::F2,
    ::Type{A}=Float64,
    ::Type{V}=Float64,
) where {F1,F2,A<:Number,V<:Number}
    return projected_collision_matrix(
        kernel_or_response,
        CollisionProjectionBasis(left, right),
        CollisionPerturbationClosure(closure_fn, A),
        CollisionProjectionFunctional(functional_fn, V),
    )
end
function project(
    kernel::LinearizedCollisionIntegrandKernel,
    left::Tuple,
    right::Tuple,
    closure_fn::F1,
    functional_fn::F2,
    ::Type{A}=Float64,
    ::Type{V}=Float64,
) where {F1,F2,A<:Number,V<:Number}
    return projected_collision_matrix(
        kernel,
        CollisionProjectionBasis(left, right),
        MomentumPerturbationClosure(closure_fn, A),
        MomentumProjectionFunctional(functional_fn, V),
    )
end

#########################
#  Unified `contract_indices`
#########################

function contract_indices(
    x::Union{
        Diagram,
        TwoPIDiagram,
        Diagrams,
        CoordinateSelfEnergy,
        CoordinateDressedPropagator,
        TwoPIEffectiveAction,
        NonLocalFourierDressedPropagator,
        NonLocalFourierSelfEnergy,
    },
    model::InternalSymmetryModel,
)
    return contract_internal_indices(x, model)
end
