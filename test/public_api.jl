using KeldyshContraction, LinearAlgebra, Test
using KeldyshContraction: physical_project, vary, change_basis, check_invariants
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
    Symbol("@cfields"),
    Symbol("@coords"),
    Symbol("@dims"),
    Symbol("@indices"),
    Symbol("@kernels"),
    Symbol("@params"),
    Symbol("@qfields"),
    :Boson,
    :Fermion,
    :Majorana,
    :QuenchedDisorder,
    :RealBoson,
    :MSRJField,
    :Advanced,
    :Classical,
    :Keldysh,
    :Lesser,
    :Matsubara,
    :Quantum,
    :Retarded,
    :RightMixing,
    :KeldyshContour,
    :KonstantinovPerelContour,
    :AsymmetricRAK,
    :NormalOrdered,
    :Weyl,
    :Ito,
    :Stratonovich,
    :keldysh_action,
    :lindblad_action,
    :msrj_action,
    :bar,
    :coeff,
    :partial,
    :sector,
    :shift,
    :substitute,
    :terms,
    :Propagator,
    :bethe_salpeter,
    :dyson_resum,
    :effective_vertex,
    :one_point_eom,
    :propagator,
    :self_energy,
    :twopi_action,
    :free_propagator,
    :kadanoff_baym_lhs,
    :moyal_star,
    :wigner_transform,
    :NumberMoment,
    :classical_limit,
    :collision_kernel,
    :dilute_limit,
    :linearize,
    :matrix,
    :project,
    :regular_branch,
    :Quasiparticle,
    :thermal,
    :ContourGrid,
    :MomentumGrid,
    :WignerJet,
    :compile,
    :langreth_convolution,
    :restrict_contour,
    :integrate,
    :poles,
    :Domain,
    :Residues,
    :Quadrature,
    :OnShell,
])

const EXPECTED_QUALIFIED_PUBLIC = Set{Symbol}([
    :pinch_branch,
    :Ghost,
    :PopovFedotov,
    :AntiTimeOrdered,
    :Formal,
    :Greater,
    :LeftMixing,
    :TimeOrdered,
    :component,
    :ContourPM,
    :DefaultBasis,
    :LarkinOvchinnikov,
    :MajoranaRAK,
    :SymmetricRAK,
    :Backward,
    :BranchId,
    :CoordinateRep,
    :Forward,
    :MomentumRep,
    :OTOCContour,
    :Wightman,
    :at_branch,
    :ChannelKind,
    :InvariantKind,
    :MetricKind,
    :StochasticCalculus,
    :VariationMode,
    :OperatorOrdering,
    :Delta,
    :DiracGamma,
    :Epsilon,
    :Metric,
    :Pauli,
    :SUNGenerator,
    :contract_tensors,
    :covariant_partial,
    :down,
    :momentum,
    :up,
    :ward_reduce,
    :change_basis,
    :keldysh_op,
    :large_n_order,
    :map_coefficients,
    :rewrite,
    :series,
    :truncate_large_n,
    :bethe_salpeter_resum,
    :bubble,
    :correlator,
    :dyson_expand,
    :expand_skeleton,
    :vary,
    :edges,
    :loop_order,
    :symmetry_factor,
    :weight,
    :topology,
    :Topology,
    :fourier_transform,
    :moyal_star_jet,
    :wigner_gradient_expand,
    :check_invariants,
    :EnergyMoment,
    :emit_code,
    :CeTZ,
    :DOT,
    :LaTeX,
    :SVG,
    :TikZ,
    :Typst,
    :render,
    :Action,
    :ContourBlock,
    :DiagramExpr,
    :InvariantCheckResult,
    :InvariantReport,
    :OnePointEOM,
    :QExpr,
    :WignerGradientExpansion,
    :Line,
    :ResummedLine,
    :PropagatorMatrix,
    :Collision,
    :LinearizedCollision,
    :ProjectedCollision,
    :Integrand,
    :CollisionRHS,
    :AbstractContour,
    :AbstractFieldKind,
    :AbstractPropagatorRule,
    :AbstractTensor,
    :AbstractTensorRule,
    :AntiperiodicKMS,
    :ClassicalFDT,
    :CommutingExchange,
    :ComplexConjugation,
    :DynamicalCausal,
    :GrassmannExchange,
    :NoKMS,
    :PeriodicKMS,
    :RealConjugation,
    :StaticDisorderCausal,
    :TwistedKMS,
    Symbol("apply_tensor_rule!"),
    :block_components,
    :branch_sign,
    :branches,
    :can_contract,
    :causal_structure,
    :conjugation_structure,
    :default_basis,
    :exchange_statistics,
    :is_imaginary,
    :kms_statistics,
    :tensor_indices,
    :AbstractLineModel,
    :line_value,
    :spectral_branches,
    :retarded_from_spectral,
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

# Runnable code of an example or of the manual.
function runnable_code(path::String)::String
    text = read(path, String)
    endswith(path, ".jl") &&
        return join((l for l in split(text, '\n') if !startswith(l, "#")), '\n')
    return join((m[1] for m in eachmatch(r"```@example[^\n]*\n(.*?)```"s, text)), '\n')
end

@testset "Examples and manual need the public names only" begin
    root = pkgdir(KeldyshContraction)
    examples = filter(
        f -> endswith(f, ".jl") && !occursin("make_nb", f),
        readdir(joinpath(root, "examples"); join=true),
    )
    manual = readdir(joinpath(root, "docs", "src", "manual"); join=true)
    for path in examples
        @test !occursin(r"KeldyshContraction[:.]", runnable_code(path))
    end
    # The manual also shows public names that are not exported, and the hooks.
    for path in manual,
        m in eachmatch(
            r"(?:using KeldyshContraction:|KeldyshContraction\.)\s*([\w!]+(?:,\s*[\w!]+)*)",
            runnable_code(path),
        )

        for name in split(m[1], r",\s*")
            @test Symbol(name) in EXPECTED_QUALIFIED_PUBLIC
        end
    end
    code = join(map(runnable_code, [examples; manual; joinpath(root, "docs/src/index.md")]))
    unused = filter(n -> !occursin(Regex("(?<!\\w)$(n)(?!\\w)"), code), EXPECTED_EXPORTS)
    @test isempty(unused)
    @test length(EXPECTED_EXPORTS) <= 72
    @test length(EXPECTED_QUALIFIED_PUBLIC) <= 120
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
