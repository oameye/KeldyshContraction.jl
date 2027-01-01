using KeldyshContraction, LinearAlgebra, Test
using KeldyshContraction:
    AsymmetricRAK,
    ContourGrid,
    KonstantinovPerelContour,
    Lorentzian,
    SymmetricRAK,
    evaluate,
    linearize,
    render,
    shift,
    thermal_propagator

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
    :Classical,
    :Quantum,
    :Retarded,
    :Advanced,
    :Keldysh,
    :Lesser,
    :Greater,
    :Matsubara,
    :bar,
    :partial,
    :keldysh_action,
    :lindblad_action,
    :influence_action,
    :substitute,
    :simplify,
    :correlator,
    :propagator,
    :self_energy,
    :twopi_action,
    :effective_vertex,
    :bethe_salpeter,
    :bubble,
    :vary,
    :physical_project,
    :one_point_eom,
    :dyson_resum,
    :dyson_expand,
    :Propagator,
    :matrix,
    :fourier_transform,
    :wigner_transform,
    :moyal_star,
    :collision_kernel,
    :free_propagator,
    :thermal,
    :Domain,
    :Residues,
    :OnShell,
    :Quasiparticle,
    :Quadrature,
    :integrate,
    :poles,
    :compile,
    :check_invariants,
    :change_basis,
])

const EXPECTED_QUALIFIED_PUBLIC = Set{Symbol}([
    :ExactScalar,
    :δ,
    :Forward,
    :Backward,
    :KeldyshContour,
    :KonstantinovPerelContour,
    :SymmetricRAK,
    :AsymmetricRAK,
    :at_branch,
    :msrj_action,
    :shift,
    :contract_tensors,
    :nambu_self_energy,
    :Anomalous,
    :PropagatorRule,
    :component,
    :kadanoff_baym_lhs,
    :StrictPinch,
    :RegularPinch,
    :AllPinch,
    :evaluate,
    :linearize,
    :project,
    :Lorentzian,
    :WignerJet,
    :MomentumGrid,
    :ContourGrid,
    :thermal_propagator,
    :langreth_convolution,
    :render,
    :MSRJField,
    :QuenchedDisorder,
    :Ghost,
    :PopovFedotov,
    :DefaultBasis,
    :LarkinOvchinnikov,
    :MajoranaRAK,
    :ContourPM,
    :OTOCContour,
    :AbstractComponent,
    :TimeOrdered,
    :AntiTimeOrdered,
    :RightMixing,
    :LeftMixing,
    :Wightman,
    :Formal,
    :AllComponents,
    :NormalBlock,
    :AnomalousBlock,
    :AnomalousBarBlock,
    :NormalTransposeBlock,
    :OffsetComponent,
    :DistributionComponent,
    :TotalComponent,
    :OccupationComponent,
    :SpectralComponent,
    :AbstractRenderFormat,
    :Plain,
    :LaTeX,
    :Typst,
    :CeTZ,
    :SVG,
    :TikZ,
    :DOT,
    :Rendered,
    :MomentumRep,
    :CoordinateRep,
    :WignerRep,
    :ChannelKind,
    :VariationMode,
    :StochasticCalculus,
    :Ito,
    :Stratonovich,
    :OperatorOrdering,
    :Weyl,
    :NormalOrdered,
    :MetricSignature,
    :SelfEnergyMode,
    :BubbleMode,
    :InvariantKind,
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
    :DiracGamma,
    :SUNGenerator,
    :up,
    :down,
    :map_coefficients,
    :coeff,
    :sector,
    :shift_momentum,
    :momenta,
    :bethe_salpeter_resum,
    :contract_vacuum,
    :expand_skeleton,
    :ward_reduce,
    :fdt_ansatz,
    :terms,
    :edges,
    :weight,
    :loop_order,
    :vertex_order,
    :is_tadpole,
    :is_hartree,
    :is_fock,
    :is_skeleton,
    :is_sunset,
    :group_by_topology,
    :symmetry_factor,
    :moyal_star_jet,
    :collective_mode_poles,
    :radial_momentum_grid,
    :k_convolution,
    :restrict_contour,
    :check_causality,
    :check_fdt,
    :check_kms,
    :check_detailed_balance,
    :check_conservation,
    :QExpr,
    :Action,
    :DiagramExpr,
    :NambuSelfEnergy,
    :NambuPropagator,
    :ResummedPropagator,
    :NambuResummedPropagator,
    :BetheSalpeterResummation,
    :OnePointEOM,
    :FDTAnsatz,
    :WignerGradientExpansion,
    :wigner_gradient_expand,
    :CollisionKernel,
    :NonlocalCollisionKernel,
    :FiniteWidthFrequencyCollision,
    :MultiSectorFiniteWidthCollision,
    :ReducedFrequencyCollision,
    :AffineCollision,
    :LinearizedCollisionKernel,
    :BackgroundLinearizedCollisionKernel,
    :LinearizedCollisionIntegrandKernel,
    :CollisionMomentProjection,
    :ProjectedCollisionMatrix,
    :FiniteWidthLinearization,
    :FiniteWidthEvaluatedCollision,
    :CollectiveModePole,
    :CompiledPlan,
    :CompiledCollision,
    :CompiledContourSelfEnergy,
    :CompiledNonlocalCollision,
    :CompiledFiniteWidthCollision,
    :ContourBlock,
    :Collision,
    :CollisionRHS,
    :LinearizedCollision,
    :ProjectedCollision,
    :spectral_branches,
    :retarded_from_spectral,
    :Line,
    :line_value,
    :AbstractLineModel,
    :PropagatorMatrix,
    :G,
    :G0,
    :F,
    :Fbar,
    :AnomalousBar,
    :MatrixPropagatorRule,
    :keldysh_op,
    :covariant_partial,
    :large_n_order,
    :truncate_large_n,
    :series,
    :momentum,
    :InvariantCheckResult,
    :InvariantReport,
    :rewrite,
    :emit_code,
    :NumberMoment,
    :EnergyMoment,
    :dilute_limit,
    :classical_limit,
    :regular_branch,
    :pinch_branch,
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
    :same_index_label,
    :AbstractTensor,
    :tensor_indices,
    :tensor_name,
    :to_tensor_atom,
    :contract_custom_atom,
    :contract_custom_pair,
    :contract_custom_cluster,
    :TensorAtom,
    :TensorExpr,
    :AbstractTensorRule,
    :DiracTraceRule,
    :apply_tensor_rule!,
    :ContractionContext,
    :fresh_index!,
    :DEFAULT_TENSOR_RULES,
    :AbstractPropagatorRule,
    :can_contract,
    :propagator_spec,
    :edge_index_tensor,
    :Orientation,
    :FieldFamily,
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

@testset "Zero-Orphan Public API Contract" begin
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

    @test exported == EXPECTED_EXPORTS
    @test qualified_public == EXPECTED_QUALIFIED_PUBLIC

    # Dropped colliding / redundant bare exports must not be exported
    for dropped in (:One, :Two, :G, :F)
        @test !(dropped in exported)
    end
    @test Base.ispublic(KeldyshContraction, :G)
    @test Base.ispublic(KeldyshContraction, :F)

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
    @test !isempty(Σ[Retarded])
    @test !isempty(Σ[Keldysh])
    @test !isempty(KeldyshContraction.sector(Σ, g))
    @test !isempty(KeldyshContraction.sector(Σ, :γ))
    @test size(matrix(Σ)) == (2, 2)
    @test !isempty(String(render(Σ, KeldyshContraction.LaTeX)))
    @test occursin("<svg", String(render(Σ, KeldyshContraction.SVG)))

    # 2. Loss collision kernel, linearization, and finite-width Lorentzian evaluation
    S_loss = lindblad_action(ψ^2 => γ)
    C_loss = KeldyshContraction.kinetic_kernel(S_loss, 1)
    lin = linearize(C_loss, 0.5)
    @test !isempty(lin.terms)
    fw = KeldyshContraction.kinetic_kernel(S_loss, 1; spectral=Lorentzian)
    ev = evaluate(fw, Lorentzian(1.0, 0.25))
    @test !isempty(ev[KeldyshContraction.DistributionComponent].resolved)

    # 3. 2PI effective action, functional derivative δ/vary, physical_project, Bethe-Salpeter
    @qfields ϕ::RealBoson
    @params λ::Real
    S_phi4 = keldysh_action(-(λ / 24) * ϕ^4)
    Γ2 = twopi_action(S_phi4, 2)
    Σ_2pi = self_energy(Γ2, Propagator(ϕ))
    @test self_energy(Γ2, ϕ) == Σ_2pi
    Σ_dir = self_energy(S_phi4, 2; skeleton=true)
    @test Σ_2pi == Σ_dir
    @test !isempty(physical_project(vary(Γ2, Propagator(ϕ))))
    @test !isempty(bethe_salpeter(Γ2, Propagator(ϕ)))

    # 4. Condensate shift (both ψ => Φ and ψ => ψ + Φ) and Gross-Pitaevskii 1-point EOM
    @cfields Φ
    S_shift = shift(keldysh_action(-(g / 2) * bar(ψ)^2 * ψ^2), ψ => Φ)
    @test S_shift == shift(keldysh_action(-(g / 2) * bar(ψ)^2 * ψ^2), ψ => ψ + Φ)
    eom = one_point_eom(S_shift, Φ)
    @test !iszero(eom)

    # 5. Basis rotation & action splitting
    S_asym = change_basis(keldysh_action(-(g / 2) * bar(ψ)^2 * ψ^2), AsymmetricRAK())
    @test change_basis(S_asym, SymmetricRAK()) == keldysh_action(-(g / 2) * bar(ψ)^2 * ψ^2)
    A = keldysh_action(bar(ψ) * ψ - (g / 2) * bar(ψ)^2 * ψ^2)
    @test self_energy(A, 1) == self_energy(keldysh_action(-(g / 2) * bar(ψ)^2 * ψ^2), 1)

    # 6. Zero-orphan indexing, contours, bubbles, and invariants with ONLY `using KeldyshContraction`
    @dims N_o
    @indices (a, b) in O(N_o)
    @qfields φ::RealBoson
    S_on = keldysh_action(-(λ / 24) * (φ[a] * φ[a])^2)
    Σ_on = self_energy(S_on, 1)
    @test Bool(check_invariants(Σ_on))

    cg = ContourGrid(KonstantinovPerelContour(1.5); nt=6, dt=0.1, nτ=8)
    G_th = thermal_propagator(cg, Boson; energy=1.2)
    @test Bool(check_invariants(G_th; energy=1.2))
end
