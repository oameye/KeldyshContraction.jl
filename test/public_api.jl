using KeldyshContraction, LinearAlgebra, Test

const EXPECTED_EXPORTS = Set{Symbol}([
    Symbol("@qfields"),
    Symbol("@cfields"),
    Symbol("@params"),
    Symbol("@dims"),
    Symbol("@coords"),
    Symbol("@indices"),
    Symbol("@kernels"),
    :Boson,
    :RealBoson,
    :Fermion,
    :Majorana,
    :Forward,
    :Backward,
    :Matsubara,
    :Classical,
    :Quantum,
    :One,
    :Two,
    :bar,
    :partial,
    :keldysh_action,
    :lindblad_action,
    :influence_action,
    :split_action,
    :change_basis,
    :SymmetricRAK,
    :AsymmetricRAK,
    :ContourPM,
    :KeldyshContour,
    :substitute,
    :simplify,
    :coeff,
    :sector,
    :shift,
    :contract_tensors,
    :correlator,
    :propagator,
    :self_energy,
    :twopi_action,
    :effective_vertex,
    :bethe_salpeter,
    :δ,
    :physical_project,
    :one_point_eom,
    :dyson_resum,
    :G,
    :F,
    :PropagatorRule,
    :fourier_transform,
    :wigner_transform,
    :collision_kernel,
    :evaluate,
    :linearize,
    :project,
    :compile,
    :Lorentzian,
    :WignerJet,
    :ContourGrid,
    :matrix,
    :render,
])

const EXPECTED_QUALIFIED_PUBLIC = Set{Symbol}([
    :ExactScalar,
    :QExpr,
    :Action,
    :DiagramExpr,
    :WignerRep,
    :NambuSelfEnergy,
    :ResummedPropagator,
    :CollisionKernel,
    :FiniteWidthFrequencyCollision,
    :ContourBlock,
    :Quasiparticle,
    :DefaultBasis,
    :Ghost,
    :QuenchedDisorder,
    :MSRField,
    :PopovFedotov,
    :KonstantinovPerelContour,
    :LarkinOvchinnikov,
    :MajoranaRAK,
    :Regularization,
    :Orthogonal,
    :FundamentalSpace,
    :AdjointSpace,
    :LorentzSpace,
    :SpinorSpace,
    :Delta,
    :Metric,
    :Epsilon,
    :Pauli,
    :SUNGenerator,
    :up,
    :down,
    :at_branch,
    :to_contour_basis,
    :nambu_self_energy,
    :bubble,
    :dyson_expand,
    :expand_skeleton,
    :ward_reduce,
    :rewrite,
    :component,
    :emit_code,
    :MomentumGrid,
    :NumberMoment,
    :EnergyMoment,
    :dilute_limit,
    :classical_limit,
    :regular_branch,
    :pinch_branch,
    :moyal_star,
    :kadanoff_baym_lhs,
    :thermal_propagator,
    :restrict_contour,
    :langreth_convolution,
    :collective_mode_poles,
    :AbstractFieldKind,
    :exchange_statistics,
    :kms_statistics,
    :causal_structure,
    :conjugation_structure,
    :CommutingExchange,
    :GrassmannExchange,
    :PeriodicKMS,
    :AntiperiodicKMS,
    :TwistedKMS,
    :ClassicalFDT,
    :NoKMS,
    :DynamicalCausal,
    :StaticDisorderCausal,
    :InstantaneousCausal,
    :RealConjugation,
    :ComplexConjugation,
    :AbstractContour,
    :AbstractContourBasis,
    :Mat2,
    :BasisNormalization,
    :BranchId,
    :BranchKind,
    :branches,
    :branch_sign,
    :contour_order,
    :is_imaginary,
    :default_basis,
    :block_components,
    :unbarred_rotation_matrix,
    :barred_rotation_matrix,
    :basis_normalization,
    :AbstractIndexSpace,
    :IndexSpace,
    :MetricKind,
    :IndexVariance,
    :space_name,
    :space_dim,
    :metric_kind,
    :index_variance,
    :SymIndex,
    :AbstractTensor,
    :TensorAtom,
    :TensorExpr,
    :AbstractTensorRule,
    :apply_tensor_rule!,
    :ContractionContext,
    :fresh_index!,
    :DEFAULT_TENSOR_RULES,
    :AbstractPropagatorRule,
    :can_contract,
    :propagator_spec,
    :edge_index_tensor,
    :Orientation,
    :FieldStatistics,
    :FieldFamily,
    :FieldKindTag,
    :FieldSpec,
    :PropagatorLineSpec,
    :LineRole,
    :CausalDirection,
    :BackgroundStyle,
    :PointwiseBackground,
    :MomentumBackground,
    :background_style,
    :background_value,
    :AbstractSpectralModel,
])

@testset "Minimal Effective Public API Contract" begin
    exported = Set(
        filter(
            s -> s !== :KeldyshContraction && Base.isexported(KeldyshContraction, s),
            names(KeldyshContraction; all=false),
        ),
    )
    all_public = Set(
        filter(
            s -> s !== :KeldyshContraction && Base.ispublic(KeldyshContraction, s),
            names(KeldyshContraction; all=true),
        ),
    )
    qualified_public = setdiff(all_public, exported)

    # Hard quantitative caps preventing future API bloat
    @test length(exported) <= 60
    @test length(all_public) <= 185
    @test exported == EXPECTED_EXPORTS
    @test qualified_public == EXPECTED_QUALIFIED_PUBLIC

    # Zero hollow stubs, zero side-doors, zero legacy containers, American -ize spelling
    for forbidden in (
        :self_energy_diagram,
        :FloquetContour,
        :OTOCStorage,
        :MultiPole,
        :TabulatedSpectral,
        :SelfConsistentSpectral,
        :FrequencyIntegrationStyle,
        :MomentumQuadrature,
        :Regularisation,
        :InteractionLagrangian,
        :ChargedInteractionLagrangian,
        :DressedPropagator,
        :SelfEnergy,
        :TwoPIEffectiveAction,
        :EffectiveVertex,
        :BetheSalpeterKernel,
        :WeightedFourierDiagrams,
        :SymbolicTwoPIAction,
        :MatsubaraKeldyshBlock,
        :ContourBranch,
    )
        @test !isdefined(KeldyshContraction, forbidden)
    end
    @test isdefined(KeldyshContraction, :Regularization)
end

@testset "Verbatim Export-Only User Workflows (Zero Internal Imports)" begin
    # 1. Bosonic contact interaction: action -> self_energy -> collision_kernel -> render
    @qfields ψ::Boson
    @params g::Real γ::Real
    S = keldysh_action(-(g / 2) * bar(ψ)^2 * ψ^2; jump_ops=[ψ^2 => γ])
    Σ = self_energy(S, 1)
    @test !isempty(Σ[:R])
    @test !isempty(Σ[:K])
    @test !isempty(sector(Σ, g))
    @test !isempty(sector(Σ, γ))
    @test size(matrix(Σ)) == (2, 2)
    @test !isempty(String(render(Σ, :latex)))
    @test occursin("<svg", String(render(Σ, :svg)))

    # 2. Loss collision kernel, linearization, and finite-width Lorentzian evaluation
    S_loss = lindblad_action(ψ^2 => γ)
    C_loss = collision_kernel(S_loss, 1)
    lin = linearize(C_loss, 0.5)
    @test !isempty(lin.terms)
    fw = collision_kernel(S_loss, 1; spectral=Lorentzian)
    ev = evaluate(fw, Lorentzian(1.0, 0.25))
    @test !isempty(ev.distribution_coefficient.resolved)

    # 3. 2PI effective action, functional derivative δ, physical_project, Bethe-Salpeter
    @qfields ϕ::RealBoson
    @params λ::Real
    S_phi4 = keldysh_action(-(λ / 24) * ϕ^4)
    Γ2 = twopi_action(S_phi4, 2)
    Σ_2pi = self_energy(Γ2, G(ϕ))
    Σ_dir = self_energy(S_phi4, 2; skeleton=true)
    @test Σ_2pi == Σ_dir
    @test !isempty(physical_project(δ(Γ2, G(ϕ))))
    @test !isempty(bethe_salpeter(Γ2, G(ϕ)))

    # 4. Condensate shift and Gross-Pitaevskii 1-point EOM
    @cfields Φ
    S_shift = shift(keldysh_action(-(g / 2) * bar(ψ)^2 * ψ^2), ψ => Φ)
    eom = one_point_eom(S_shift, Φ)
    @test !iszero(eom)

    # 5. Basis rotation & action splitting
    S_asym = change_basis(keldysh_action(-(g / 2) * bar(ψ)^2 * ψ^2), AsymmetricRAK())
    @test change_basis(S_asym, SymmetricRAK()) == keldysh_action(-(g / 2) * bar(ψ)^2 * ψ^2)
    A = split_action(keldysh_action(bar(ψ) * ψ - (g / 2) * bar(ψ)^2 * ψ^2))
    @test self_energy(A, 1) == self_energy(keldysh_action(-(g / 2) * bar(ψ)^2 * ψ^2), 1)
end
