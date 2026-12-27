using KeldyshContraction, LinearAlgebra, Test
import KeldyshContraction as KC
using KeldyshContraction:
    InteractionLagrangian, ChargedInteractionLagrangian, NonLocalVertex

const EXPECTED_EXPORTS = Set{Symbol}([
    Symbol("@qfields"),
    Symbol("@params"),
    Symbol("@cfields"),
    Symbol("@coords"),
    Symbol("@dims"),
    Symbol("@indices"),
    Symbol("@kernels"),
    :expim,
    :FieldFamily,
    :Field,
    :Boson,
    :RealBoson,
    :Fermion,
    :Majorana,
    :Ghost,
    :QuenchedDisorder,
    :MSRField,
    :PopovFedotov,
    :Mixed,
    :Forward,
    :Backward,
    :Matsubara,
    :Classical,
    :Quantum,
    :One,
    :Two,
    :at_branch,
    :up,
    :down,
    :dual,
    :bar,
    :partial,
    :covariant_partial,
    :BilocalKernel,
    :Orthogonal,
    :Unitary,
    :FundamentalSpace,
    :AdjointSpace,
    :LorentzSpace,
    :SpinorSpace,
    :SpinSpace,
    :PauliSpace,
    :IndexSpace,
    :Delta,
    :Metric,
    :Epsilon,
    :Pauli,
    :SUNGenerator,
    :MomVec,
    :MomDot,
    :substitute,
    :simplify,
    :coeff,
    :sector,
    :collect_terms,
    :filter_terms,
    :series,
    :contract_tensors,
    :canonicalize_indices,
    :integrate_by_parts,
    :shift,
    :shift_momentum,
    :large_n_order,
    :keldysh_action,
    :coherent_action,
    :lindblad_action,
    :contour_action,
    :influence_action,
    :split_action,
    :keldysh_rotate,
    :change_basis,
    :to_contour_basis,
    :keldysh_op,
    :is_keldysh_real,
    :is_keldysh_causal,
    :SymmetricRAK,
    :AsymmetricRAK,
    :LarkinOvchinnikov,
    :MajoranaRAK,
    :ContourPM,
    :KeldyshContour,
    :KonstantinovPerelContour,
    :FloquetContour,
    :correlator,
    :propagator,
    :self_energy,
    :twopi_action,
    :nambu_self_energy,
    :bethe_salpeter,
    :effective_vertex,
    :bubble,
    :differentiate,
    :δ,
    :physical_project,
    :one_point_eom,
    :G,
    :G0,
    :F,
    :Fbar,
    :PropagatorRule,
    :dyson_resum,
    :rpa_propagator,
    :tmatrix_propagator,
    :expand_skeleton,
    :dyson_expand,
    :component,
    :matrix,
    :terms,
    :topologies,
    :weight,
    :edges,
    :render,
    :is_tadpole,
    :is_hartree,
    :is_fock,
    :is_skeleton,
    :loop_order,
    :vertex_order,
    :fourier_transform,
    :wigner_transform,
    :collision_kernel,
    :evaluate,
    :linearize,
    :project,
    :filter_large_n,
    :compile,
    :compile_contour,
    :Quasiparticle,
    :Lorentzian,
    :MultiPole,
    :TabulatedSpectral,
    :SelfConsistentSpectral,
    :NumberMoment,
    :EnergyMoment,
    :MomentumGrid,
    :MomentumQuadrature,
    :collective_mode_poles,
    :WignerJet,
    :poisson_bracket,
    :moyal_star,
    :hermitian_part,
    :keldysh_ansatz,
    :kadanoff_baym_lhs,
    :ContourGrid,
    :ContourBlock,
    :thermal_propagator,
    :restrict_contour,
    :langreth_product,
    :langreth_convolution,
    :langreth_convolution_slice,
    :dilute_limit,
    :classical_limit,
    :regular_branch,
    :pinch_branch,
    :DressedPropagator,
    :SelfEnergy,
    :TwoPIEffectiveAction,
    :EffectiveVertex,
    :BetheSalpeterKernel,
    :CollisionKernel,
])

const EXPECTED_PUBLIC = Set{Symbol}([
    :Regularisation,
    :is_self_conjugate,
    :field_family,
    :field_families,
    :field_charge,
    :derivatives,
    :indexed_derivatives,
    :momentum,
    :convert_coefficients,
    :target_family,
    :parameters,
    :order,
    :statistics,
    :Rendered,
    :NambuSelfEnergy,
    :fluctuation_sector,
    :kinetic_expression,
    :off_shell_collision,
    :spectral_dispersive,
    :reduce_frequencies,
    :reduce_occupations,
    :quotient_momenta,
    :BackgroundStyle,
    :PointwiseBackground,
    :MomentumBackground,
    :background_style,
    :background_value,
    :AbstractSpectralModel,
    :FrequencyIntegrationStyle,
    :ExactDeltaFrequency,
    :AnalyticPoleFrequency,
    :AnalyticCustomFrequency,
    :NumericQuadratureFrequency,
    :frequency_integration_style,
    :spectral_density,
    :spectral_poles,
    :spectral_support,
    :diagonalize_bands,
    :resolved_only,
    :CollectiveModePole,
    :ContourBranch,
    :BranchKind,
    :BranchId,
    :AbstractContour,
    :AbstractContourBasis,
    :AbstractKeldyshBasis,
    :DefaultBasis,
    :BasisNormalization,
    :ContourMeta,
    :branches,
    :branch_sign,
    :contour_order,
    :is_imaginary,
    :default_basis,
    :block_components,
    :unbarred_rotation_matrix,
    :barred_rotation_matrix,
    :basis_normalization,
    :KeldyshStorage,
    :KPStorage,
    :OTOCStorage,
    :contour,
    :CompiledPlan,
    :CompiledCollision,
    :CompiledContourSelfEnergy,
    :ext_vars,
    :loop_vars,
    :param_vars,
    :emit_code,
    :AbstractFieldKind,
    :FieldKindTag,
    :ExchangeStatistics,
    :CommutingExchange,
    :GrassmannExchange,
    :KMSStatistics,
    :PeriodicKMS,
    :AntiperiodicKMS,
    :TwistedKMS,
    :ClassicalFDT,
    :NoKMS,
    :CausalStructure,
    :DynamicalCausal,
    :StaticDisorderCausal,
    :InstantaneousCausal,
    :ConjugationStructure,
    :ComplexConjugation,
    :RealConjugation,
    :exchange_statistics,
    :kms_statistics,
    :causal_structure,
    :conjugation_structure,
    :Coeff,
    :ExactNum,
    :scalar_value,
    :exponential_form,
    :trigonometric_form,
    :phase_terms,
    :DimPoly,
    :FactorKey,
    :WeightExpr,
    :AbstractWeightedSum,
    :QExpr,
    :Action,
    :rewrite,
    :AbstractIndexSpace,
    :IndexVariance,
    :MetricKind,
    :SymIndex,
    :can_contract,
    :AbstractTensor,
    :TensorAtom,
    :TensorExpr,
    :AbstractTensorRule,
    :ContractionContext,
    :fresh_index!,
    :to_tensor_atom,
    :contract_custom_atom,
    :contract_custom_pair,
    :contract_custom_cluster,
    :Kernel,
    :KernelAtom,
    :DiagramExpr,
    :DiagramKey,
    :FeynmanGraph,
    :FieldSpec,
    :PropagatorLineSpec,
    :ExternalLeg,
    :PropagatorEdge,
    :IndexSkeleton,
    :MomentumEdgeFlow,
    :MomentumFlowData,
    :ResummedLineDef,
    :ResummedPropagator,
    :AbstractDiagramRep,
    :CoordinateRep,
    :MomentumRep,
    :WignerRep,
    :KineticRep,
    :AbstractDiagramRole,
    :CorrelatorRole,
    :PropagatorRole,
    :SelfEnergyRole,
    :EffectiveActionRole,
    :VertexRole,
    :BetheSalpeterRole,
    :LineRole,
    :CausalDirection,
    :HandleKind,
    :PropagatorHandle,
    :AbstractPropagatorRule,
    :DefaultPropagatorRule,
    :AnomalousPropagatorRule,
    :MatrixPropagatorRule,
    :MixingPropagatorRule,
    :BareCorrelator,
    :propagator_spec,
    :edge_index_tensor,
    :ward_reduce,
    :self_energy_diagram,
    :WeightedFourierDiagrams,
    :SymbolicTwoPIAction,
    :SymbolicTwoPISelfEnergy,
    :SymbolicNambuSelfEnergy,
])

@testset "exact public API manifest" begin
    all_public = Set(names(KC; all=false))
    delete!(all_public, :KeldyshContraction)
    exported = Set(n for n in all_public if Base.isexported(KC, n))
    qualified_public = setdiff(all_public, exported)

    @test exported == EXPECTED_EXPORTS
    @test qualified_public == EXPECTED_PUBLIC
    @test length(all_public) == length(EXPECTED_EXPORTS) + length(EXPECTED_PUBLIC)

    # Legacy model wrappers, internal IR types, and verbose names are strictly private.
    for sym in (
        :InteractionLagrangian,
        :ChargedInteractionLagrangian,
        :NonLocalVertex,
        :VertexKernel,
        :transfer_kernel,
        :ONModel,
        :SUNModel,
        :PauliSpinModel,
        :real_field,
        :KroneckerDelta,
        :LeviCivita,
        :PauliMatrix,
        :contract_indices,
        :BackgroundField,
        :shift_field,
        :classical_lagrangian,
        :set_quantum_background_zero,
        :wick_contraction,
        :skeleton_self_energy,
        :OccupationBackground,
        :LorentzianSpectralData,
        :LorentzianSpectralModel,
        :FixedFrequency,
        :IntegrateExternal,
        :MatsubaraKeldyshBlock,
        :InhomogeneousWignerContext,
        :WignerPhaseSpaceJet,
        :vlasov_drift_term,
        :moyal_star_product,
        :moyal_poisson_bracket,
        :kadanoff_baym_gradient_lhs,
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

    # LorentzianSpectralModel builders, reachable finite-width pipeline, and linearization
    fw = KC.reduce_frequencies(SD, KC.LorentzianSpectralModel)
    @test fw == KC.finite_width_frequency_collision(SD)
    model = KC.LorentzianSpectralModel(fw) do line
        @test KC.field_family(line) == api_k
        @test length(collect(KC.momentum(line))) == length(KC.momentum(line))
        KC.LorentzianSpectralData(1.0, 0.25)
    end
    model_uniform = KC.LorentzianSpectralModel(KC.LorentzianSpectralData(1.0, 0.25), fw)
    @test model == model_uniform
    @test hash(model) == hash(model_uniform)

    ev = KC.evaluate(fw, model, KC.FixedFrequency(1.0))
    ev_ext = KC.evaluate(fw, model, KC.IntegrateExternal())
    @test ev == KC.evaluate(fw, model, KC.FixedFrequency(1.0))
    @test ev_ext == KC.evaluate(fw, model, KC.IntegrateExternal())
    ev_res = KC.resolved_only(ev)
    @test isempty(KC.finite_width_unsupported_terms(ev_res.offset))
    @test isempty(KC.finite_width_unsupported_terms(ev_res.distribution_coefficient))
    occ_fw = KC.reduce_occupations(ev)
    @test occ_fw == KC.finite_width_occupation_collision(ev)

    bg_const = KC.OccupationBackground(1.0)
    bg_mom = KC.OccupationBackground((fam, p) -> 1.0, Float64, Val(:momentum))
    @test bg_const isa KC.OccupationBackground
    @test bg_mom isa KC.OccupationBackground
    @test bg_const == KC.OccupationBackground(Returns(1.0), Float64)
    lin_fw_fixed = KC.linearize(fw, model, bg_const, KC.FixedFrequency(1.0))
    lin_fw_ext = KC.linearize(fw, model, bg_const, KC.IntegrateExternal())
    lin_fw_sc = KC.linearize(
        fw, model, bg_const, (atom, line) -> (0.0, 0.1, 0.0), KC.FixedFrequency(1.0)
    )
    @test lin_fw_fixed == KC.linearize(fw, model, bg_const, 1.0)
    @test lin_fw_ext != lin_fw_fixed
    @test lin_fw_sc isa KC.FiniteWidthCollisionLinearization
    for (term, _) in fw.offset
        nt = NamedTuple(term)
        @test haskey(nt, :target) && haskey(nt, :basis)
        break
    end
    for (sector, _) in C
        nt = NamedTuple(sector)
        @test haskey(nt, :parameter) && haskey(nt, :support)
        break
    end

    # CollectiveModePole protocols and generic real precision
    poles32 = KC.collective_mode_poles(Float32[-2.0 0.0; 0.0 -1.0])
    @test all(p -> p isa KC.CollectiveModePole{Float32}, poles32)
    p0 = first(poles32)
    @test complex(p0) == complex(real(p0), imag(p0))
    @test p0 == deepcopy(p0) && hash(p0) == hash(deepcopy(p0))

    # Value equality across collision IR stages
    @test R == KC.reduce_frequencies(SD)
    @test KC.reduce_occupations(R) == KC.reduce_occupations(R)
    @test KC.quotient_momenta(KC.reduce_occupations(R)) ==
        KC.quotient_momenta(KC.reduce_occupations(R))
    @test M == KC.project(
        lin_bg, (:n,), (:n,), (mode, atom) -> 1.0, (mode, sector, atom, resp) -> real(resp)
    )

    # NonLocalVertex constructor invariant + symmetric convert_coefficients / rationalize
    V = KC.transfer_kernel(:V, p -> 1.0)
    L_nl = NonLocalVertex(V, bar(c) * q, bar(q) * c; parameter=:g)
    @test L_nl isa NonLocalVertex
    G_nl = DressedPropagator(L_nl, Val(1), Val(3))
    @test G_nl == KC.fourier_dressed_propagator(L_nl, Val(1), Val(3))

    L_nl_f = KC.convert_coefficients(Float64, L_nl)
    @test rationalize(L_nl_f) == L_nl
    L_f = KC.convert_coefficients(Float64, L)
    @test rationalize(L_f) == L
    Ls = L + InteractionLagrangian(c * q * bar(c) * bar(q), :λ)
    @test rationalize(KC.convert_coefficients(Float64, Ls)) == Ls
    L_ch = ChargedInteractionLagrangian(c * q * bar(c) * bar(q), api_k => 1; parameter=:h)
    @test rationalize(KC.convert_coefficients(Float64, L_ch)) == L_ch

    # Review regression checks: render(:latex/:typst), project/linearize moment dispatches,
    # non-indexed NonLocal evaluate, component/iterate protocols, value equality, mixed/int FW
    @test !isempty(KC.render(G2, :latex))
    @test !isempty(KC.render(SelfEnergy(G2), :latex))
    @test !isempty(KC.render(C, :latex))
    @test !isempty(KC.render(I, :latex))
    @test !isempty(KC.render(L_ch, :latex))
    @test !isempty(KC.render(L_ch, :typst))

    @test KC.project(KC.linearize(C), KC.NumberMoment()) ==
        KC.number_moment_projection(KC.linearize(C))
    @test KC.project(lin_bg, KC.EnergyMoment()) == KC.energy_moment_projection(lin_bg)
    @test KC.linearize(num_proj, bg) == KC.linearize_collision_moment(num_proj, bg)
    @test KC.project(KC.linearize(C, bg_mom), KC.NumberMoment()) isa
        KC.CollisionMomentProjection
    @test KC.linearize(num_proj, bg_mom) isa KC.CollisionMomentProjection

    _, nl_contribs = first(KC.component(G_nl, :retarded))
    @test KC.evaluate(V, first(nl_contribs), [1.0, 2.0]) isa Number

    @test KC.component(I, :offset) == I.offset
    @test KC.component(I, :distribution) == I.distribution_coefficient
    @test KC.component(lin_fw_sc, :total) == lin_fw_sc.terms
    @test KC.component(lin_fw_sc, :occupation) == lin_fw_sc.occupation
    @test KC.component(lin_fw_sc, :spectral) == lin_fw_sc.spectral
    @test length(collect(pairs(lin_fw_sc))) == length(lin_fw_sc)
    @test length(collect(pairs(ev.offset))) == length(ev.offset)

    @test KC.FixedFrequency(1) == KC.FixedFrequency(1.0)
    @test hash(KC.FixedFrequency(1)) == hash(KC.FixedFrequency(1.0))
    j1 = KC.WignerPhaseSpaceJet(1.0, [1.0, 2.0], [3.0, 4.0])
    j2 = KC.WignerPhaseSpaceJet(1.0, [1.0, 2.0], [3.0, 4.0])
    @test j1 == j2 && isequal(j1, j2) && hash(j1) == hash(j2)

    # Cross-parameter Fourier equality must not StackOverflow
    G1_exact = DressedPropagator(L, Val(1), Val(3))
    G1_float = DressedPropagator(KC.convert_coefficients(Float64, L), Val(1), Val(3))
    @test fourier_transform(G1_exact) == fourier_transform(G1_float)

    # Mixed real subtypes in LorentzianSpectralModel callback & integer-linewidth promotion
    @test promote_type(
        KC.LorentzianSpectralData{Int}, KC.LorentzianSpectralData{Float64}
    ) === KC.LorentzianSpectralData{Float64}
    @test convert(KC.LorentzianSpectralData{Float64}, KC.LorentzianSpectralData(1, 2)) ==
        KC.LorentzianSpectralData(1.0, 2.0)
    toggle = Ref(false)
    model_mixed = KC.LorentzianSpectralModel(
        _ -> begin
            toggle[] = !toggle[]
            return if toggle[]
                KC.LorentzianSpectralData(1, 2)
            else
                KC.LorentzianSpectralData(1.5, 0.5)
            end
        end, fw, Float64
    )
    @test model_mixed isa KC.LorentzianSpectralModel{Float64,Boson}
    @test_throws ArgumentError KC.LorentzianSpectralModel(_ -> 1.0, fw, Float64)
    model_int = KC.LorentzianSpectralModel(KC.LorentzianSpectralData(1, 3), fw)
    ev_int = KC.evaluate(fw, model_int, KC.FixedFrequency(0))
    @test valtype(typeof(ev_int.offset.resolved)) === ComplexF64
end

@testset "v0.2 lowercase verb API and mandatory show contract" begin
    @params g_v4 γ_v4
    @qfields b_v4::Boson
    S_v4 = coherent_action((g_v4 // 2) * bar(b_v4)^2 * b_v4^2)
    S_loss = lindblad_action(b_v4^2, γ_v4)

    # Verbs on QExpr
    G1 = @inferred propagator(S_v4, 1)
    Σ1 = @inferred self_energy(S_v4, 1)
    @test Σ1 == self_energy(G1)
    @test fourier_transform(G1) === G1
    @test fourier_transform(Σ1) === Σ1

    Γ2 = @inferred twopi_action(S_v4, 2)
    Γ2_copy = twopi_action(S_v4, 2)
    @test Γ2 == Γ2_copy && hash(Γ2) == hash(Γ2_copy)
    Σ2 = @inferred self_energy(Γ2, b_v4)
    @test Σ2 == KC.differentiate(Γ2, b_v4) && hash(Σ2) == hash(KC.differentiate(Γ2, b_v4))
    Σ_nambu = @inferred nambu_self_energy(Γ2, b_v4)
    @test KC.component(Σ_nambu, :normal) == Σ2
    @test length(KC.component(Σ_nambu, :normal_transpose)) == length(Σ2)
    @test size(KC.matrix(Σ_nambu)) == (2, 2)
    @test Σ_nambu == nambu_self_energy(Γ2_copy, b_v4) &&
        hash(Σ_nambu) == hash(nambu_self_energy(Γ2_copy, b_v4))
    @test KC.order(Σ_nambu) == 2

    Λ2 = @inferred bethe_salpeter(Γ2, b_v4, b_v4)
    @test length(Λ2) > 0

    V4 = @inferred effective_vertex(S_v4, 1, 4)
    @test length(V4) > 0

    K1 = collision_kernel(S_loss, 1)
    lin1 = linearize(K1, KC.OccupationBackground(1.0))
    proj1 = project(K1, KC.NumberMoment())
    op1 = project(lin1, (:n,), (:n,), (_, _) -> 1.0, (_, _, _, r) -> real(r))
    poles = KC.collective_mode_poles(op1)
    jet = KC.WignerPhaseSpaceJet(1.0, [0.1], [0.2])
    blk_show = KC.MatsubaraKeldyshBlock(
        Boson; retarded=1.0 + 0im, advanced=1.0 - 0im, lesser=0.5im
    )

    # Every public return type must have concise 2-arg show AND formatted 3-arg text/plain show
    # with zero raw Dict{...} or Vector{...} struct dumps.
    for obj in (
        S_v4,
        G1,
        Σ1,
        Γ2,
        Σ2,
        Σ_nambu,
        Λ2,
        V4,
        K1,
        lin1,
        proj1,
        op1,
        first(poles),
        jet,
        blk_show,
    )
        s2 = repr(obj)
        s3 = repr(MIME"text/plain"(), obj)
        @test !isempty(s2)
        @test !isempty(s3)
        @test !occursin("Dict{", s2)
        @test !occursin("Dict{", s3)
        @test !occursin("Vector{", s2)
        @test !occursin("Vector{", s3)
    end
end
