using KeldyshContraction, Test
using KeldyshContraction: InteractionLagrangian, ChargedInteractionLagrangian
using KeldyshContraction:
    kinetic_expression, off_shell_collision, spectral_dispersive, reduce_frequencies
import KeldyshContraction as KC

@qfields c5_weak_ψ::Boson c5_weak_χ::Boson

const C5WeakCoeff = Complex{Rational{Int}}

function c5_weak_hs_interaction()
    ψc = c5_weak_ψ[Classical]
    ψq = c5_weak_ψ[Quantum]
    χc = c5_weak_χ[Classical]
    χq = c5_weak_χ[Quantum]
    forward = (1 // 2) * ψc^2 * bar(χq) + ψc * ψq * bar(χc) + (1 // 2) * ψq^2 * bar(χq)
    return ChargedInteractionLagrangian(
        -im * (forward + bar(forward)), c5_weak_ψ => 1, c5_weak_χ => 2; parameter=:h
    )
end

function c5_weak_microscopic_interaction()
    c = c5_weak_ψ[Classical]
    q = c5_weak_ψ[Quantum]
    plus = KC.Regularisation.Plus
    minus = KC.Regularisation.Minus
    elastic = -(1 // 2) * ((c^2 + q^2) * bar(c) * bar(q) + c * q * (bar(c)^2 + bar(q)^2))
    loss =
        (1 // 2) *
        im *
        (
            bar(c) * bar(q) * (c(minus)^2 + q(minus)^2) -
            c(plus) * q(plus) * (bar(c)^2 + bar(q)^2) +
            2 * bar(c) * bar(q) * (c(plus) * q(plus) + c(minus) * q(minus))
        )
    return InteractionLagrangian(elastic, :g) + InteractionLagrangian(loss, :γ)
end

function c5_weak_direct_skeleton(parameter)
    G = DressedPropagator(
        c5_weak_microscopic_interaction(),
        Val(2),
        Val(5);
        simplify=true,
        _set_reg_to_zero=false,
    )
    return KC.skeleton_self_energy(fourier_transform(G[parameter]))
end

function c5_weak_component(object, kind::Symbol)
    kind === :K && return KC.keldysh_component(object)
    kind === :R && return KC.retarded_component(object)
    kind === :A && return KC.advanced_component(object)
    return error("unexpected Keldysh component")
end

function c5_weak_component_kind(component::KC.PhysicalComponent.T)
    component === KC.PhysicalComponent.Retarded && return :R
    component === KC.PhysicalComponent.Advanced && return :A
    component === KC.PhysicalComponent.Keldysh && return :K
    return error("unexpected physical 2PI component")
end

function c5_weak_response_kind(kind::KC.PropagatorType.T)
    kind === KC.PropagatorType.Keldysh && return :K
    kind === KC.PropagatorType.Retarded && return :R
    kind === KC.PropagatorType.Advanced && return :A
    return error("unexpected response component")
end

function c5_weak_line_kind(edge)
    KC.is_keldysh(edge) && return :K
    KC.is_retarded(edge) && return :R
    KC.is_advanced(edge) && return :A
    return error("unexpected bosonic propagator type")
end

function c5_weak_cut_terms(Γ2, target)
    records = NamedTuple[]
    derivative_factor = convert(C5WeakCoeff, im)
    for (vacuum, vacuum_coefficient) in Γ2
        contractions = KC.twopi_contractions(vacuum)
        for cut_index in eachindex(contractions)
            cut = contractions[cut_index]
            KC.field_family(cut.out) == target || continue
            component = KC.self_energy_physical_component(
                target, KC.keldysh_index(cut.in), KC.keldysh_index(cut.out)
            )
            component === KC.PhysicalComponent.Zero && continue
            internal = KC.Contraction{Boson}[
                contractions[index] for
                index in eachindex(contractions) if index != cut_index
            ]
            KC._twopi_nambu_internal_is_physical(internal) || continue
            push!(
                records,
                (;
                    cut,
                    internal,
                    kind=c5_weak_component_kind(component),
                    coefficient=derivative_factor *
                                convert(C5WeakCoeff, vacuum_coefficient),
                ),
            )
        end
    end
    return records
end

function c5_weak_outer_carrier_graph(outer)
    component = KC.self_energy_physical_component(
        c5_weak_ψ, KC.keldysh_index(outer.cut.in), KC.keldysh_index(outer.cut.out)
    )
    out_type, in_type, _ = KC.twopi_external_propagator_types(component)
    out_anchor = KC._twopi_fourier_out_anchor(outer.cut, c5_weak_ψ, out_type)
    in_anchor = KC._twopi_fourier_in_anchor(outer.cut, c5_weak_ψ, in_type)
    source = KC.Diagram(
        KC.Contraction{Boson}[outer.internal..., out_anchor, in_anchor], Val(4), Val(1)
    )
    routed, kinematic, _ = KC._canonical_fourier_source(source)
    amputated = KC._amputate_fourier_graph(routed)
    response_index = KC._composite_response_edge_index(amputated, c5_weak_χ)
    return KC.CompositeFourierDiagram(amputated, response_index), kinematic
end

# Numerators of the exact regular response after clearing its denominators QR and QA. They are
# linear in Ω, so the weak response coefficients are read off from the exact function itself.
function c5_weak_linear_numerator(kind::Symbol, g, γ, ΩK, ΩR, ΩA)
    response = KC._two_body_loss_regular_response(g, γ, ΩK, ΩR, ΩA)
    λ = g - im * γ
    λbar = g + im * γ
    QR = 1 + im * λ * ΩR
    QA = 1 + im * λbar * ΩA
    kind === :R && return response.retarded * QR
    kind === :A && return response.advanced * QA
    kind === :K && return response.keldysh * QR * QA + 2γ * (g^2 + γ^2) * ΩR * ΩA
    return error("unexpected response component")
end

function c5_weak_response_coefficient(kind::Symbol, Ωsymbol::Symbol, sector::Symbol)
    # Unit polarization scaled so that QR and QA stay nonzero at the probe couplings.
    scale = 1 // 3
    Ω = (
        ΩK=(Ωsymbol === :ΩK ? scale : 0 // 1),
        ΩR=(Ωsymbol === :ΩR ? scale : 0 // 1),
        ΩA=(Ωsymbol === :ΩA ? scale : 0 // 1),
    )
    numerator(g, γ) =
        convert(C5WeakCoeff, c5_weak_linear_numerator(kind, g, γ, Ω.ΩK, Ω.ΩR, Ω.ΩA) / scale)
    g2 = numerator(1 // 1, 0 // 1)
    γ2 = numerator(0 // 1, 1 // 1)
    sector === :g2 && return g2
    sector === :γ2 && return γ2
    sector === :gγ && return numerator(1 // 1, 1 // 1) - g2 - γ2
    return error("unexpected weak response sector")
end

function c5_weak_response_terms(kind::Symbol, sector::Symbol)
    terms = Tuple{Symbol,C5WeakCoeff}[]
    for Ωsymbol in (:ΩK, :ΩR, :ΩA)
        coefficient = c5_weak_response_coefficient(kind, Ωsymbol, sector)
        iszero(coefficient) || push!(terms, (Ωsymbol, coefficient))
    end
    return terms
end

c5_weak_Ωkind(kind::Symbol) =
    if kind === :ΩK
        :K
    elseif kind === :ΩR
        :R
    elseif kind === :ΩA
        :A
    else
        error("unexpected polarization component")
    end

function c5_weak_reposition(field, row_from, row_to, column_from, column_to)
    position = KC.position(field)
    position == row_from && return field(row_to)
    position == column_from && return field(column_to)
    return error("pair bubble contains an unrelated vertex")
end

function c5_weak_attach_bubble(outer_hs, bubble)
    row_from = KC.position(bubble.cut.in)
    column_from = KC.position(bubble.cut.out)
    row_to = KC.position(outer_hs.out)
    column_to = KC.position(outer_hs.in)
    attached = KC.Contraction{Boson}[]
    for contraction in bubble.internal
        push!(
            attached,
            KC.Contraction(
                c5_weak_reposition(
                    contraction.out, row_from, row_to, column_from, column_to
                ),
                c5_weak_reposition(
                    contraction.in, row_from, row_to, column_from, column_to
                ),
            ),
        )
    end
    return attached
end

function c5_weak_anchored_sunset(outer, contractions)
    component = KC.self_energy_physical_component(
        c5_weak_ψ, KC.keldysh_index(outer.cut.in), KC.keldysh_index(outer.cut.out)
    )
    out_type, in_type, _ = KC.twopi_external_propagator_types(component)
    out_anchor = KC._twopi_fourier_out_anchor(outer.cut, c5_weak_ψ, out_type)
    in_anchor = KC._twopi_fourier_in_anchor(outer.cut, c5_weak_ψ, in_type)
    source = KC.Diagram(
        KC.Contraction{Boson}[contractions..., out_anchor, in_anchor], Val(5), Val(1)
    )
    routed, kinematic, _ = KC._canonical_fourier_source(source)
    return KC._amputate_fourier_graph(routed), kinematic
end

function c5_weak_wigner_graph(component, carrier_graph, carrier_kinematic)
    matches = Tuple[]
    for (graph, contributions) in component
        isequal(graph.composite, carrier_graph) || continue
        any(c -> isequal(c.kinematic, carrier_kinematic), contributions) || continue
        push!(matches, (graph, contributions))
    end
    length(matches) == 1 ||
        error("response-aware Wigner carrier changed anchored outer provenance")
    return only(matches)[1]
end

function c5_weak_expand_component(
    Γ2, response_wigner, component_kind::Symbol, sector::Symbol
)
    result = KC.FourierDiagrams{C5WeakCoeff,Boson}()
    outer_terms = c5_weak_cut_terms(Γ2, c5_weak_ψ)
    bubble_terms = c5_weak_cut_terms(Γ2, c5_weak_χ)
    component = c5_weak_component(response_wigner, component_kind)

    for outer in outer_terms
        outer.kind === component_kind || continue
        carrier_graph, carrier_kinematic = c5_weak_outer_carrier_graph(outer)
        wigner_graph = c5_weak_wigner_graph(component, carrier_graph, carrier_kinematic)
        KC.response_momentum(wigner_graph) == KC.response_momentum(carrier_graph) ||
            error("C5 changed the routed pair-response momentum")

        atomic = only(c for c in outer.internal if KC.field_family(c.out) == c5_weak_ψ)
        hs = only(c for c in outer.internal if KC.field_family(c.out) == c5_weak_χ)
        response_kind = c5_weak_response_kind(KC.response_component(wigner_graph))
        response_kind === c5_weak_line_kind(hs) ||
            error("C5 changed response Keldysh identity")

        for (Ωsymbol, response_coefficient) in c5_weak_response_terms(response_kind, sector)
            Ωkind = c5_weak_Ωkind(Ωsymbol)
            for bubble in bubble_terms
                bubble.kind === Ωkind || continue
                contractions = KC.Contraction{Boson}[atomic]
                append!(contractions, c5_weak_attach_bubble(hs, bubble))
                KC._twopi_nambu_internal_is_physical(contractions) || continue
                sunset, kinematic = c5_weak_anchored_sunset(outer, contractions)
                coefficient = -outer.coefficient * response_coefficient * bubble.coefficient
                KC._push_fourier!(result, sunset, coefficient, kinematic)
            end
        end
    end
    return result
end

function c5_weak_expand_self_energy(Γ2, response_wigner, sector::Symbol, parameter)
    return SelfEnergy(
        c5_weak_expand_component(Γ2, response_wigner, :K, sector),
        c5_weak_expand_component(Γ2, response_wigner, :R, sector),
        c5_weak_expand_component(Γ2, response_wigner, :A, sector),
        Val(2),
        parameter,
        c5_weak_ψ,
    )
end

function c5_weak_canonical_collision(ΣF)
    ΣW = wigner_transform(ΣF; gradient_order=Val(0))
    kinetic = kinetic_expression(ΣW)
    off_shell = off_shell_collision(kinetic)
    return KC.canonical_frequency_collision(spectral_dispersive(off_shell))
end

function c5_weak_expand_kinetic_expression(
    expression::KC.ResponseAwareKineticExpression,
    polarization::KC.ResponseAwareKineticPolarization,
    sector::Symbol,
)
    basis3 = KC.MomentumBasis(3)
    k3 = KC.basis_momentum(basis3, 1)
    q1_3 = KC.basis_momentum(basis3, 2)
    q2_3 = KC.basis_momentum(basis3, 3)
    pair_mom = q1_3 + q2_3
    out = KC.KineticExpression{C5WeakCoeff,Boson,0,KC.HomogeneousWignerContext}(
        KC.wigner_context(expression)
    )

    for (outer_term, outer_coeff) in expression
        ob = KC.momentum_basis(outer_term)
        @assert length(ob) == 2
        o_ext = only(
            i for (i, v) in enumerate(ob) if v == KC.external_wigner_momentum(outer_term)
        )
        o_loop = only(i for i in 1:2 if i != o_ext)

        # Unimodular dummy-loop change of variables: set the routed pair momentum to
        # P = q1 + q2, solving for the outer loop variable in terms of (k, q1 + q2).
        rm = KC.response_momentum(outer_term)
        @assert abs(rm[o_loop]) == 1 // 1
        o_loop_3 = (1 // rm[o_loop]) * (pair_mom - rm[o_ext] * k3)

        outer_line = only(KC.kinetic_lines(outer_term))
        om = KC.momentum(outer_line)
        outer_mom3 = om[o_ext] * k3 + om[o_loop] * o_loop_3
        outer_line3 = KC.KineticLine{Boson}(
            outer_line.family,
            outer_line.out_position,
            outer_line.in_position,
            outer_line.regularisation_shift,
            outer_mom3,
            outer_line.kind,
            outer_line.statistical,
        )
        @assert KC.kinematic_factor(outer_term) == KC._kinematic_identity()
        resp_kind = c5_weak_response_kind(KC.response_component(outer_term))

        for (Ωsymbol, resp_coeff) in c5_weak_response_terms(resp_kind, sector)
            Ω_expr = c5_weak_component(polarization, c5_weak_Ωkind(Ωsymbol))
            for (bubble_term, bubble_coeff) in Ω_expr
                bb = KC.momentum_basis(bubble_term)
                @assert length(bb) == 2
                b_ext = only(
                    i for
                    (i, v) in enumerate(bb) if v == KC.external_wigner_momentum(bubble_term)
                )
                b_loop = only(i for i in 1:2 if i != b_ext)
                @assert KC.kinematic_factor(bubble_term) == KC._kinematic_identity()
                blines = KC.kinetic_lines(bubble_term)
                @assert length(blines) == 2
                # Identify which bubble line is pure loop momentum (b_ext coeff == 0) and
                # map it to q1 (so the partner line maps to ±q2).
                pure_line = only(l for l in blines if iszero(KC.momentum(l)[b_ext]))
                pure_sign = KC.momentum(pure_line)[b_loop]
                @assert abs(pure_sign) == 1 // 1
                b_loop_3 = (1 // pure_sign) * q1_3
                lines3 = KC.KineticLine{Boson}[outer_line3]
                for bline in blines
                    bm = KC.momentum(bline)
                    bm3 = bm[b_ext] * pair_mom + bm[b_loop] * b_loop_3
                    push!(
                        lines3,
                        KC.KineticLine{Boson}(
                            bline.family,
                            bline.out_position,
                            bline.in_position,
                            bline.regularisation_shift,
                            bm3,
                            bline.kind,
                            bline.statistical,
                        ),
                    )
                end
                term3 = KC.KineticTerm{Boson}(
                    KC.KineticMonomial(lines3, Val(3)),
                    outer_term.physical.topology,
                    basis3,
                    basis3[1],
                    KC._kinematic_identity(),
                )
                coeff = -outer_coeff * resp_coeff * bubble_coeff
                push!(out, term3, coeff)
            end
        end
    end
    return out
end

function c5_weak_expand_kinetic_self_energy(
    response_kinetic::KC.ResponseAwareKineticSelfEnergy, sector::Symbol, parameter
)
    pol = KC.response_polarization(response_kinetic)
    return KC.KineticSelfEnergy{C5WeakCoeff,Boson,0,KC.HomogeneousWignerContext}(
        c5_weak_expand_kinetic_expression(
            KC.keldysh_component(response_kinetic), pol, sector
        ),
        c5_weak_expand_kinetic_expression(
            KC.retarded_component(response_kinetic), pol, sector
        ),
        c5_weak_expand_kinetic_expression(
            KC.advanced_component(response_kinetic), pol, sector
        ),
        2,
        parameter,
        KC.target_family(response_kinetic),
        KC.wigner_context(response_kinetic),
    )
end

function c5_weak_expand_collision(
    response_collision::KC.ResponseAwareOffShellCollisionExpression,
    sector::Symbol,
    parameter,
)
    pol = KC.response_polarization(response_collision)
    return KC.OffShellCollisionExpression{C5WeakCoeff,Boson,0,KC.HomogeneousWignerContext}(
        c5_weak_expand_kinetic_expression(
            KC.collision_offset(response_collision), pol, sector
        ),
        c5_weak_expand_kinetic_expression(
            KC.collision_distribution_coefficient(response_collision), pol, sector
        ),
        2,
        KC.target_family(response_collision),
        parameter,
        KC.wigner_context(response_collision),
    )
end

function c5_weak_collision_kernel(off_shell::KC.OffShellCollisionExpression)
    reduced = reduce_frequencies(spectral_dispersive(off_shell))
    @test isempty(KC.reduced_blocked_terms(reduced))
    @test isempty(KC.reduced_trotter_terms(reduced))
    occupation = KC.reduce_occupations(reduced)
    return collision_kernel(KC.quotient_momenta(occupation))
end

@testset "C5 weak response collapses to ordinary KC kinetics" begin
    Γ2 = TwoPIEffectiveAction(c5_weak_hs_interaction(), Val(2), Val(3))
    composite = KC.twopi_composite_fourier_self_energy(
        Γ2, c5_weak_ψ, c5_weak_χ; coherent_parameter=:g, loss_parameter=:γ
    )
    response_wigner = KC.response_aware_wigner_transform(composite)
    response_kinetic = kinetic_expression(response_wigner)
    response_collision = off_shell_collision(response_kinetic)

    @test KC.response_polarization(response_kinetic) ===
        KC.response_polarization(response_collision)
    @test KC.target_family(response_collision) === c5_weak_ψ

    sectors = (
        (:g2, KC.ParameterMonomial(:g)^2),
        (:gγ, KC.ParameterMonomial(:g) * KC.ParameterMonomial(:γ)),
        (:γ2, KC.ParameterMonomial(:γ)^2),
    )
    for (sector, parameter) in sectors
        expanded = c5_weak_expand_self_energy(Γ2, response_wigner, sector, parameter)
        direct = c5_weak_direct_skeleton(parameter)
        direct_offshell = off_shell_collision(
            kinetic_expression(wigner_transform(direct; gradient_order=Val(0)))
        )

        # Direct expansion of the C5 kinetic self-energy and off-shell collision expression
        # (acceptance item 6 of #416): bypasses Γ2 and expands the C5 IR directly, then
        # lowers through KC's full kinetic pipeline to canonical CollisionKernel.
        expanded_kinetic = c5_weak_expand_kinetic_self_energy(
            response_kinetic, sector, parameter
        )
        expanded_offshell_from_kinetic = off_shell_collision(expanded_kinetic)
        expanded_offshell = c5_weak_expand_collision(response_collision, sector, parameter)
        @test expanded_offshell == expanded_offshell_from_kinetic

        c5_kernel = c5_weak_collision_kernel(expanded_offshell)
        direct_kernel = c5_weak_collision_kernel(direct_offshell)
        @test KC.collision_kernel_terms(c5_kernel) ==
            KC.collision_kernel_terms(direct_kernel)

        if sector === :g2
            @test isequal(expanded.keldysh, direct.keldysh)
            @test isequal(expanded.retarded, direct.retarded)
            @test isequal(expanded.advanced, direct.advanced)
        else
            expanded_collision = c5_weak_canonical_collision(expanded)
            direct_collision = c5_weak_canonical_collision(direct)
            @test KC.canonical_frequency_expressions(expanded_collision) ==
                KC.canonical_frequency_expressions(direct_collision)
            if sector === :γ2
                expanded_reduction = KC.reduce_canonical_trotter_frequencies(
                    expanded_collision
                )
                direct_reduction = KC.reduce_canonical_trotter_frequencies(direct_collision)
                @test KC.canonical_trotter_constants(expanded_reduction) ==
                    KC.canonical_trotter_constants(direct_reduction)
                @test KC.canonical_trotter_boundary_expressions(expanded_reduction) ==
                    KC.canonical_trotter_boundary_expressions(direct_reduction)
            end
        end
    end
end
