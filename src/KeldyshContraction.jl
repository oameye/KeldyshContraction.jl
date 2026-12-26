"""
    KeldyshContraction

Symbolic Schwinger--Keldysh perturbation theory for bosonic and fermionic fields, from
interaction actions and 1PI self-energies to quantum-kinetic collision kernels.
"""
module KeldyshContraction

using DocStringExtensions: DocStringExtensions
using LinearAlgebra: LinearAlgebra
using EnumX: @enumx

using TermInterface: TermInterface
using SymbolicUtils: SymbolicUtils, arguments
using Combinatorics: Combinatorics
using SmallCollections: SmallCollections, FixedVector
using GraphCombinations:
    GraphCombinations,
    AbstractTransport,
    AnyConnectivity,
    CanonicalizationWorkspace,
    ColoredDiGraph,
    ColoredPortEdge,
    ColoredPortState,
    GraphBuilder,
    MatchingSigns,
    PortMatching,
    PortRelabeling,
    PrunedMultiplicities,
    canonical_permutation,
    canonicalize!,
    generation_statistics,
    group_order,
    port_edges,
    push_vertex!,
    source_port_counts,
    target_port_counts
using DispatchDoctor: @stable

const ComplexRationals = Complex{Rational{Int64}}

@stable default_mode = "disable" default_codegen_level = "min" begin
    # utils
    include("utils.jl")

    # Fields
    include("keldysh_algebra/interface.jl")
    include("keldysh_algebra/derivative_metadata.jl")
    include("keldysh_algebra/keldysh_algebra.jl")
    include("keldysh_algebra/QTerm.jl")
    include("keldysh_algebra/field_math.jl")
    include("keldysh_algebra/hashing.jl")
    include("keldysh_basis.jl")
    include("parameters.jl")
    include("InteractionLagrangian.jl")
    include("charged_interaction_lagrangian.jl")

    # Propagators
    include("propagator_algebra/propagator.jl")
    include("filters.jl")
    include("propagator_algebra/momentum_algebra.jl")
    include("propagator_algebra/momentum_routing.jl")
    include("propagator_algebra/momentum_affine_routing.jl")
    include("propagator_algebra/canonicalize.jl")
    include("propagator_algebra/diagram.jl")
    include("equal_time_regularisation.jl")
    include("propagator_algebra/fourier_diagram.jl")
    include("propagator_algebra/momentum_polynomial.jl")

    # Wick contraction and pruning engines
    include("wick_contractions.jl")
    include("fermionic_keldysh.jl")
    include("gc_wick_backend.jl")
    include("gc_self_energy_pruning.jl")
    include("dressed_propagator.jl")
    include("twopi_effective_action.jl")
    include("self_energy.jl")

    # Statistics extensions and higher-point vertices
    include("direct_self_energy.jl")
    include("fermionic_propagator_dispatch.jl")
    include("twopi_self_energy.jl")
    include("mixed_statistics.jl")
    include("condensate.jl")
    include("effective_vertex.jl")
    include("bethe_salpeter.jl")

    include("propagator_algebra/fourier_transform.jl")
    include("nonlocal_vertex.jl")
    include("twopi_fourier_self_energy.jl")
    include("propagator_algebra/wigner.jl")
    include("composite_response.jl")
    include("skeleton_self_energy.jl")
    include("propagator_algebra/spectral_statistical.jl")
    include("response_aware_kinetics.jl")
    include("response_aware_collision.jl")
    include("response_aware_evaluation.jl")
    include("off_shell_collision.jl")
    include("spectral_dispersive_collision.jl")
    include("frequency_support.jl")
    include("full_rank_frequency_reduction.jl")
    include("finite_width_spectral.jl")
    include("finite_width_convolution.jl")
    include("finite_width_spectral_variation.jl")
    include("finite_width_external_projection.jl")
    include("finite_width_frequency_collision.jl")
    include("finite_width_collision_evaluation.jl")
    include("canonical_frequency_expression.jl")
    include("causal_frequency_integration.jl")
    include("affine_singular_support.jl")
    include("causal_frequency_support_reduction.jl")
    include("exceptional_frequency_classification.jl")
    include("statistical_frequency_algebra.jl")
    include("collision_statistical_algebra.jl")
    include("canonical_frequency_collision.jl")
    include("trotter_frequency_reduction.jl")
    include("trotter_frequency_collision.jl")
    include("collision_frequency_assembly.jl")
    include("finite_width_occupation_reduction.jl")
    include("collision_momentum_quotient.jl")
    include("spectral_self_energy_kernel.jl")
    include("collision_kernel_api.jl")
    include("collision_linear_response.jl")
    include("collision_background_response.jl")
    include("spectral_self_energy_background.jl")
    include("finite_width_collision_response.jl")
    include("finite_width_external_collision_response.jl")
    include("collision_projection_core.jl")
    include("collision_projected_matrix.jl")
    include("occupation_integrands.jl")
    include("collective_mode_poles.jl")
    include("internal_indices.jl")
    include("diagram_internal_indices.jl")

    # show methods
    include("show_methods/latexify_recipes.jl")
    include("show_methods/printing.jl")
    include("show_methods/typst_rendering.jl")
    include("show_methods/kinetic_pipeline.jl")
    include("show_methods/physical_pipeline.jl")
    include("show_methods/physical_compaction.jl")
    include("show_methods/kernel_display_gauge.jl")
    include("matsubara_contour.jl")
    include("diagram_export.jl")

    # Unified public API layer defined after the full representation stack exists.
    include("public_api.jl")
end

# Everyday interactive physics workflow (25 exported symbols).
export @qfields,
    FieldFamily,
    Field,
    Boson,
    Fermion,
    Mixed,
    Classical,
    Quantum,
    One,
    Two,
    bar,
    partial,
    InteractionLagrangian,
    ChargedInteractionLagrangian,
    NonLocalVertex,
    DressedPropagator,
    SelfEnergy,
    TwoPIEffectiveAction,
    EffectiveVertex,
    BetheSalpeterKernel,
    wick_contraction,
    fourier_transform,
    wigner_transform,
    CollisionKernel,
    collision_kernel

# Qualified public API (66 native Julia 1.12 public symbols; 91 total public symbols).
public Regularisation,
    real_field,
    is_self_conjugate,
    field_family,
    field_families,
    field_charge,
    derivatives,
    momentum,
    convert_coefficients,
    target_family,
    parameters,
    order,
    statistics,
    matrix,
    component,
    topologies,
    render,
    NambuSelfEnergy,
    differentiate,
    physical_project,
    skeleton_self_energy,
    BackgroundField,
    shift_field,
    classical_lagrangian,
    fluctuation_sector,
    set_quantum_background_zero,
    one_point_eom,
    VertexKernel,
    transfer_kernel,
    InhomogeneousWignerContext,
    WignerPhaseSpaceJet,
    moyal_star_product,
    moyal_poisson_bracket,
    vlasov_drift_term,
    kadanoff_baym_gradient_lhs,
    kinetic_expression,
    off_shell_collision,
    spectral_dispersive,
    reduce_frequencies,
    reduce_occupations,
    quotient_momenta,
    evaluate,
    linearize,
    project,
    NumberMoment,
    EnergyMoment,
    OccupationBackground,
    LorentzianSpectralData,
    LorentzianSpectralModel,
    FixedFrequency,
    IntegrateExternal,
    resolved_only,
    CollectiveModePole,
    collective_mode_poles,
    ONModel,
    SUNModel,
    PauliSpinModel,
    KroneckerDelta,
    LeviCivita,
    PauliMatrix,
    contract_indices,
    filter_large_n,
    ContourBranch,
    MatsubaraKeldyshBlock,
    langreth_product,
    langreth_convolution

end
