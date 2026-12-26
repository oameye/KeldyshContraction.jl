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

Return the routed [`LinearMomentum`](@ref) carried by a kinetic line, occupation atom,
dispersion atom, statistical atom, spectral line identity, or momentum component.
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

#########################
#  Unified `render`
#########################

"""
    render(x, format::Symbol; kwargs...) -> String
    render(io::IO, x, format::Symbol; kwargs...) -> Nothing

Render a Keldysh expression, diagram, propagator, self-energy, or 2PI effective action to a
supported format:
- `:latex`: LaTeX math expression.
- `:typst`: Typst math expression.
- `:tikz`: `tikz-feynman` LaTeX diagram (`standalone`, `component`, `caption`, `boson_style`).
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
#  Finite-Width Policy Tags & Dispatch
#########################

"""
    FixedFrequency(ω)

Concrete frequency policy tag selecting evaluation or linearization of a finite-width
collision expression at a fixed microscopic external frequency `ω`.
"""
struct FixedFrequency{T<:Real}
    ω::T
end

"""
    IntegrateExternal()

Concrete frequency policy tag selecting evaluation or linearization of a finite-width
collision expression with the microscopic external spectral line integrated over frequency.
"""
struct IntegrateExternal end

"""
    reduce_frequencies(collision::SpectralDispersiveCollision, ::Type{LorentzianSpectralModel})

Classify every term of `collision` for analytic finite-width Lorentzian frequency reduction
(factorized repeated/independent lines or one-residual-shell Cauchy convolutions), returning
a finite-width frequency collision ready for [`evaluate`](@ref) or [`linearize`](@ref).
"""
function reduce_frequencies(
    collision::SpectralDispersiveCollision, ::Type{LorentzianSpectralModel}
)
    return finite_width_frequency_collision(collision)
end

"""
    reduce_occupations(collision::FiniteWidthEvaluatedCollision)

Lower the analytically resolved branch of an evaluated finite-width collision to occupation
variables using `F_S = 1 + 2σ_S n_S` and `C_n = σ_S I_package/2`.
"""
function reduce_occupations(collision::FiniteWidthEvaluatedCollision)
    return finite_width_occupation_collision(collision)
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

Evaluate a symbolic momentum, kinematic polynomial, vertex factor, flavor polynomial,
condensate background polynomial, occupation polynomial, collision kernel, spectral
self-energy kernel, Lorentzian spectral data, or finite-width collision expression at
supplied numerical or symbolic data.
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
- `linearize(fw, model, bg, FixedFrequency(ω))` / `linearize(fw, model, bg, IntegrateExternal())`:
  fixed-model finite-width linearization (zero spectral-model response).
- `linearize(fw, model, bg, response_fn, FixedFrequency(ω); response_type=M)` /
  `linearize(fw, model, bg, response_fn, IntegrateExternal(); response_type=M)`:
  self-consistent finite-width linearization where `response_fn(atom, line) -> (δE, δΓ, δZ)`
  supplies the spectral response per occupation channel.
"""
linearize(poly::OccupationPolynomial) = occupation_linearization(poly)
linearize(kernel::CollisionKernel) = linearize_collision_kernel(kernel)
function linearize(kernel::CollisionKernel, bg::OccupationBackground)
    return linearize_collision_kernel(kernel, bg)
end
linearize(projection::CollisionMomentProjection) = linearize_collision_moment(projection)
function linearize(
    collision::FiniteWidthFrequencyCollision,
    model::LorentzianSpectralModel{M,S},
    background::PointwiseOccupationBackground,
    freq::FixedFrequency,
) where {M<:Real,S<:Statistics}
    empty_response = OccupationSpectralResponse{M,S}(
        Pair{OccupationAtom{S},LorentzianSpectralModelVariation{M,S}}[], Val(:raw)
    )
    return linearize_finite_width_collision(
        collision, model, background, empty_response, freq.ω
    )
end
function linearize(
    collision::FiniteWidthFrequencyCollision,
    model::LorentzianSpectralModel{M,S},
    background::PointwiseOccupationBackground,
    ω_external::Real,
) where {M<:Real,S<:Statistics}
    empty_response = OccupationSpectralResponse{M,S}(
        Pair{OccupationAtom{S},LorentzianSpectralModelVariation{M,S}}[], Val(:raw)
    )
    return linearize_finite_width_collision(
        collision, model, background, empty_response, ω_external
    )
end
function linearize(
    collision::FiniteWidthFrequencyCollision,
    model::LorentzianSpectralModel{M,S},
    background::PointwiseOccupationBackground,
    ::IntegrateExternal,
) where {M<:Real,S<:Statistics}
    empty_response = OccupationSpectralResponse{M,S}(
        Pair{OccupationAtom{S},LorentzianSpectralModelVariation{M,S}}[], Val(:raw)
    )
    return linearize_external_spectral_collision(
        collision, model, background, empty_response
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
    freq::FixedFrequency;
    response_type::Type{R}=M,
) where {C<:Number,S<:Statistics,M<:Real,F,R<:Real}
    response = _build_occupation_spectral_response(collision, response_fn, R)
    return linearize_finite_width_collision(collision, model, background, response, freq.ω)
end
function linearize(
    collision::FiniteWidthFrequencyCollision{C,S},
    model::LorentzianSpectralModel{M,S},
    background::PointwiseOccupationBackground,
    response_fn::F,
    ω_external::Real;
    response_type::Type{R}=M,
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
    ::IntegrateExternal;
    response_type::Type{R}=M,
) where {C<:Number,S<:Statistics,M<:Real,F,R<:Real}
    response = _build_occupation_spectral_response(collision, response_fn, R)
    return linearize_external_spectral_collision(collision, model, background, response)
end

"""
    project(kernel::CollisionKernel, ::NumberMoment)
    project(kernel::CollisionKernel, ::EnergyMoment)
    project(kernel::CollisionKernel, descriptor)
    project(linearized, basis, closure, functional)
    project(linearized, left::Tuple, right::Tuple, closure_fn, functional_fn; closure_type=Float64, value_type=Float64)

Project a collision kernel onto a moment (`NumberMoment()`, `EnergyMoment()`, or custom
descriptor) or project a background-linearized collision operator onto a finite-dimensional
matrix `K_ij`. Plain callables `(right_mode, atom) -> amplitude` and
`(left_mode, sector, atom, response) -> entry` may be passed directly without constructing
wrapper structs.
"""
project(kernel::CollisionKernel, ::NumberMoment) = number_moment_projection(kernel)
project(kernel::CollisionKernel, ::EnergyMoment) = energy_moment_projection(kernel)
project(kernel::CollisionKernel, descriptor) = project_collision_moment(kernel, descriptor)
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
    functional_fn::F2;
    closure_type::Type{A}=Float64,
    value_type::Type{V}=Float64,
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
    functional_fn::F2;
    closure_type::Type{A}=Float64,
    value_type::Type{V}=Float64,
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
