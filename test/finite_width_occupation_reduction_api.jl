using KeldyshContraction, Test
import KeldyshContraction as KC

@testset "finite-width occupation internals remain non-public" begin
    names = (
        :FiniteWidthOccupationCollision,
        :finite_width_occupation_terms,
        :finite_width_unsupported_offset_terms,
        :finite_width_unsupported_distribution_terms,
        :finite_width_occupation_collision,
    )
    for name in names
        @test !Base.isexported(KC, name)
        @test !Base.ispublic(KC, name)
    end
end
