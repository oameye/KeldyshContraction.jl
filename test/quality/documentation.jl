using Documenter: DocMeta, doctest
using KeldyshContraction
using Test

# Documenter evaluates manual-page metadata in the worker's Main module.
Core.eval(Main, :(import KeldyshContraction))

@testset "Documentation" begin
    DocMeta.setdocmeta!(
        KeldyshContraction, :DocTestSetup, :(using KeldyshContraction); recursive=true
    )
    doctest(KeldyshContraction)
end
