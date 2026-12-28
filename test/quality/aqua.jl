using Test
using Aqua: Aqua
using KeldyshContraction

@testset "Aqua" begin
    Aqua.test_ambiguities([KeldyshContraction]; broken=false)
    Aqua.test_all(KeldyshContraction; ambiguities=false)
end
