using KeldyshContraction, LinearAlgebra, Test
import KeldyshContraction as KC

const EXPECTED_EXPORTS = Set{Symbol}([
    Symbol("@qfields"),
    :FieldFamily,
    :Field,
    :Boson,
    :Fermion,
    :Mixed,
    :Classical,
    :Quantum,
    :One,
    :Two,
    :bar,
    :partial,
    :InteractionLagrangian,
    :ChargedInteractionLagrangian,
    :NonLocalVertex,
    :DressedPropagator,
    :SelfEnergy,
    :TwoPIEffectiveAction,
    :EffectiveVertex,
    :BetheSalpeterKernel,
    :wick_contraction,
    :fourier_transform,
    :wigner_transform,
    :CollisionKernel,
    :collision_kernel,
])

const EXPECTED_PUBLIC = Set{Symbol}([
    :Regularisation,
    :real_field,
    :is_self_conjugate,
    :field_family,
    :field_families,
    :field_charge,
    :derivatives,
    :convert_coefficients,
    :target_family,
    :parameters,
    :order,
    :statistics,
    :matrix,
    :component,
    :topologies,
    :render,
    :NambuSelfEnergy,
    :differentiate,
    :physical_project,
    :skeleton_self_energy,
    :BackgroundField,
    :shift_field,
    :classical_lagrangian,
    :fluctuation_sector,
    :set_quantum_background_zero,
    :one_point_eom,
    :VertexKernel,
    :transfer_kernel,
    :InhomogeneousWignerContext,
    :WignerPhaseSpaceJet,
    :moyal_star_product,
    :moyal_poisson_bracket,
    :vlasov_drift_term,
    :kadanoff_baym_gradient_lhs,
    :kinetic_expression,
    :off_shell_collision,
    :spectral_dispersive,
    :reduce_frequencies,
    :reduce_occupations,
    :quotient_momenta,
    :evaluate,
    :linearize,
    :project,
    :NumberMoment,
    :EnergyMoment,
    :OccupationBackground,
    :LorentzianSpectralData,
    :LorentzianSpectralModel,
    :FixedFrequency,
    :IntegrateExternal,
    :resolved_only,
    :collective_mode_poles,
    :ONModel,
    :SUNModel,
    :PauliSpinModel,
    :KroneckerDelta,
    :LeviCivita,
    :PauliMatrix,
    :contract_indices,
    :filter_large_n,
    :ContourBranch,
    :MatsubaraKeldyshBlock,
    :langreth_product,
    :langreth_convolution,
])

@testset "exact public API manifest" begin
    all_public = Set(names(KC; all=false))
    delete!(all_public, :KeldyshContraction)
    exported = Set(n for n in all_public if Base.isexported(KC, n))
    qualified_public = setdiff(all_public, exported)

    @test exported == EXPECTED_EXPORTS
    @test qualified_public == EXPECTED_PUBLIC
    @test length(all_public) == 89

    # Internal IR types and legacy verbose names are strictly private.
    for sym in (
        :QTerm,
        :QMul,
        :QAdd,
        :Edge,
        :Diagram,
        :Diagrams,
        :DressedPropagatorSum,
        :SelfEnergySum,
        :FourierDressedPropagator,
        :FourierSelfEnergy,
        :WignerDressedPropagator,
        :WignerSelfEnergy,
        :KineticSelfEnergy,
        :OffShellCollisionExpression,
        :SpectralDispersiveCollision,
        :ReducedFrequencyCollision,
        :OccupationReducedExpression,
        :LoopQuotientedExpression,
        :IndexedSelfEnergy,
        :IndexedDressedPropagator,
        :keldysh_component,
        :retarded_component,
        :advanced_component,
        :keldysh_matrix,
        :write_latex,
        :to_tikz,
        :to_svg,
        :evaluate_collision_background,
        :linearize_collision_kernel,
        :projected_collision_matrix,
        :contract_internal_indices,
        :pauli_trace,
        :rationalize_coefficients,
        :twopi_self_energy,
        :physical_self_energy,
    )
        @test !Base.ispublic(KC, sym)
    end
end

@testset "unified component, render, matrix, and pairs protocols" begin
    @qfields api_ϕ::Boson
    c, q = api_ϕ[Classical], api_ϕ[Quantum]
    interaction = -(
        (1 // 2) * (c^2 + q^2) * bar(c) * bar(q) + (1 // 2) * c * q * (bar(c)^2 + bar(q)^2)
    )
    L = InteractionLagrangian(interaction, :g)
    G = DressedPropagator(L, Val(1), Val(3))
    Σ = SelfEnergy(G)
    GF = fourier_transform(G)
    ΣF = SelfEnergy(GF)
    ΣW = wigner_transform(ΣF; gradient_order=Val(0))
    KΣ = KC.kinetic_expression(ΣW)

    for obj in (G, Σ, GF, ΣF, ΣW, KΣ)
        @test @inferred(KC.component(obj, :keldysh)) === obj.keldysh
        @test @inferred(KC.component(obj, :retarded)) === obj.retarded
        @test @inferred(KC.component(obj, :advanced)) === obj.advanced
        @test KC.component(obj, :K) === obj.keldysh
        @test KC.component(obj, :R) === obj.retarded
        @test KC.component(obj, :A) === obj.advanced
    end
    @test_throws ArgumentError KC.component(G, :bogus)

    # render unifies latex, typst, tikz, dot, svg
    @test !isempty(KC.render(L, :latex))
    @test !isempty(KC.render(L, :typst))
    @test occursin("tikzpicture", KC.render(Σ, :tikz; component=:retarded))
    @test occursin("digraph", KC.render(Σ, :dot; component=:retarded))
    @test occursin("<svg", KC.render(Σ, :svg; component=:retarded))
    @test_throws ArgumentError KC.render(Σ, :bogus)

    # Base.rationalize and LinearAlgebra.tr
    L_float = InteractionLagrangian(
        -0.5 * ((c^2 + q^2) * bar(c) * bar(q) + c * q * (bar(c)^2 + bar(q)^2)), :g
    )
    @test rationalize(L_float) == L
    σ = KC.PauliMatrix(:i, :a, :b)
    @test iszero(tr(σ))

    # MatsubaraKeldyshBlock component and matrix
    blk = KC.MatsubaraKeldyshBlock(
        Boson; retarded=1.0 + 0im, advanced=1.0 - 0im, lesser=0.5im
    )
    @test KC.component(blk, :retarded) == 1.0 + 0im
    @test KC.component(blk, :lesser) == 0.5im
    @test KC.matrix(blk)[1, 2] == 1.0 + 0im

    # contract_indices absorbs contract_internal_indices
    iΣ = KC.contract_indices(Σ, KC.ONModel(:N))
    @test iΣ == KC.contract_internal_indices(Σ, KC.ONModel(:N))
    @test !isempty(KC.component(iΣ, :retarded))
end

@testset "2PI physical-by-default constructors, differentiate, and physical_project" begin
    @qfields api_b::Boson
    c, q = api_b[Classical], api_b[Quantum]
    L = InteractionLagrangian(c * q * bar(c) * bar(q), :λ)
    Γ2 = TwoPIEffectiveAction(L, Val(1), Val(2))

    # Physical by default
    Σ_phys = SelfEnergy(Γ2)
    @test Σ_phys isa SelfEnergy
    Σ_formal = KC.differentiate(Γ2)
    @test KC.physical_project(Σ_formal) == Σ_phys

    N_phys = KC.NambuSelfEnergy(Γ2)
    N_formal = KC.NambuSelfEnergy(Γ2; physical=false)
    @test KC.physical_project(N_formal) == N_phys
    @test KC.component(N_phys, :normal) === N_phys.normal

    Λ_phys = BetheSalpeterKernel(Γ2)
    Λ_formal = KC.differentiate(Σ_formal, api_b)
    @test Λ_phys.is_physical
    @test !Λ_formal.is_physical
    @test KC.physical_project(Λ_formal) == Λ_phys
end

@testset "kinetic pipeline, evaluate, linearize, project, and resolved_only" begin
    @qfields api_k::Boson
    c, q = api_k[Classical], api_k[Quantum]
    elastic = -(
        (1 // 2) * (c^2 + q^2) * bar(c) * bar(q) + (1 // 2) * c * q * (bar(c)^2 + bar(q)^2)
    )
    L = InteractionLagrangian(elastic, :g)
    G2 = DressedPropagator(L, Val(2), Val(5))
    C = collision_kernel(G2)
    @test length(collect(pairs(C))) == length(C)
    @test length(collect(C)) == length(C)

    # Explicit stage-by-stage path matches collision_kernel(G2)
    ΣW = wigner_transform(SelfEnergy(fourier_transform(G2)); gradient_order=Val(0))
    I = KC.off_shell_collision(KC.kinetic_expression(ΣW))
    SD = KC.spectral_dispersive(I)
    R = KC.reduce_frequencies(SD)
    @test collision_kernel(KC.resolved_only(R)) == C
    @test collision_kernel(KC.quotient_momenta(KC.reduce_occupations(R))) == C

    # linearize, evaluate, and wrapper-free project
    bg = KC.OccupationBackground(_ -> 1.0, Float64)
    lin_bg = KC.linearize(C, bg)
    @test lin_bg == KC.evaluate(KC.linearize(C), bg)
    num_proj = KC.project(C, KC.NumberMoment())
    @test num_proj == KC.number_moment_projection(C)
    eng_proj = KC.project(C, KC.EnergyMoment())
    @test eng_proj == KC.energy_moment_projection(C)

    M = KC.project(
        lin_bg, (:n,), (:n,), (mode, atom) -> 1.0, (mode, sector, atom, resp) -> real(resp)
    )
    @test size(KC.matrix(M)) == (1, 1)

    # LorentzianSpectralModel do-block builder & FixedFrequency evaluation
    fw = KC.finite_width_frequency_collision(SD)
    model = KC.LorentzianSpectralModel(fw) do _
        KC.LorentzianSpectralData(1.0, 0.25)
    end
    ev = KC.evaluate(fw, model, KC.FixedFrequency(1.0))
    ev_res = KC.resolved_only(ev)
    @test isempty(KC.finite_width_unsupported_terms(ev_res.offset))
    @test isempty(KC.finite_width_unsupported_terms(ev_res.distribution_coefficient))

    # NonLocalVertex unified constructors
    V = KC.transfer_kernel(:V, p -> 1.0)
    L_nl = InteractionLagrangian(V, bar(c) * q, bar(q) * c; parameter=:g)
    @test L_nl isa NonLocalVertex
    G_nl = DressedPropagator(L_nl, Val(1), Val(3))
    @test G_nl == KC.fourier_dressed_propagator(L_nl, Val(1), Val(3))
end
