using Preferences: set_preferences!
set_preferences!("KeldyshContraction", "dispatch_doctor_mode" => "error")

using KeldyshContraction
using ParallelTestRunner: ParallelTestRunner

testsuite = ParallelTestRunner.find_tests(@__DIR__)
args = ParallelTestRunner.parse_args(ARGS)

if ParallelTestRunner.filter_tests!(testsuite, args)
    delete!(testsuite, "quality/JET")
end

# ParallelTestRunner executes every test file in an isolated sandbox module. Import the
# implementation-level names exercised by white-box tests into those sandboxes explicitly,
# without making them part of KeldyshContraction's exported or public API.
internal_test_imports = quote
    using KeldyshContraction:
        field_families,
        target_family,
        ParameterMonomial,
        parameter_monomial,
        parameters,
        HomogeneousWignerContext,
        gradient_order,
        external_wigner_momentum,
        wigner_context,
        KineticLineKind,
        KineticRetarded,
        KineticAdvanced,
        KineticSpectral,
        StatisticalWeight,
        NoStatisticalWeight,
        DistributionWeight,
        KineticLine,
        KineticMonomial,
        KineticTerm,
        KineticExpression,
        KineticSelfEnergy,
        kinetic_lines,
        kinetic_line_kind,
        statistical_weight,
        regularization_shift,
        retarded_minus_advanced,
        spectral_self_energy,
        statistical_occupation_coefficients,
        statistical_from_occupation,
        OffShellCollisionExpression,
        collision_offset,
        collision_distribution_coefficient,
        SpectralDispersiveKind,
        CollisionDispersive,
        CollisionSpectral,
        SpectralDispersiveTerm,
        SpectralDispersiveExpression,
        SpectralDispersiveCollision,
        spectral_dispersive_kinds,
        DispersionAtom,
        EnergyForm,
        energy_terms,
        energy_basis_size,
        EnergyShell,
        energy_shell,
        PrincipalValueSupport,
        principal_value_support,
        FrequencySupport,
        FullRankFrequencyReduction,
        loop_frequency_count,
        spectral_frequency_rank,
        full_rank_frequency_reduction,
        loop_frequency_basis_indices,
        loop_frequency_energies,
        spectral_pivot_lines,
        frequency_support,
        frequency_factor,
        ExceptionalFrequencyKind,
        FrequencyUnresolved,
        FrequencyKramersKronigZero,
        FrequencyTrotterRequired,
        ExceptionalFrequencyClassification,
        classify_exceptional_frequency,
        exceptional_frequency_kind,
        exceptional_frequency_term,
        exceptional_frequency_witness_lines,
        exceptional_frequency_loop_basis_index,
        StatisticalAtom,
        StatisticalMonomial,
        StatisticalPolynomial,
        statistical_family,
        OccupationAtom,
        OccupationMonomial,
        OccupationPolynomial,
        occupation_family,
        occupation_statistics_sign,
        occupation_collision_factor,
        occupation_substitute,
        occupation_collision_polynomial,
        ReducedCollisionSector,
        ReducedFrequencyCollision,
        reduced_regular_terms,
        reduced_blocked_terms,
        reduced_trotter_terms,
        OccupationReducedExpression,
        occupation_reduced_terms,
        LoopMomentumTransform,
        loop_transform_matrix,
        external_momentum_index,
        loop_permutation_transform,
        transform_loop_momenta,
        CollisionKernelSector,
        LoopQuotientedExpression,
        loop_quotient_terms,
        collision_kernel_terms
end

ParallelTestRunner.runtests(
    KeldyshContraction, args; testsuite, init_code=internal_test_imports
)
