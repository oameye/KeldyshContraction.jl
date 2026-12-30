CI = get(ENV, "CI", nothing) == "true" || get(ENV, "GITHUB_TOKEN", nothing) !== nothing

using KeldyshContraction
using Documenter
using DocumenterCitations
using DocumenterCodeBlocks
using DocumenterLandingPage

include("pages.jl")

bib = CitationBibliography("src/refs.bib"; style=:authoryear)

include("make_md_examples.jl")

DocMeta.setdocmeta!(
    KeldyshContraction, :DocTestSetup, :(using KeldyshContraction); recursive=true
)

makedocs(;
    sitename="KeldyshContraction.jl",
    authors="Orjan Ameye",
    modules=[KeldyshContraction],
    format=Documenter.HTML(;
        canonical="https://oameye.github.io/KeldyshContraction.jl",
        assets=[asset("assets/favicon.ico"; class=:ico, islocal=true)],
        mathengine=Documenter.MathJax3(
            Dict(
                :tex => Dict(
                    "inlineMath" => [["\$", "\$"], ["\\(", "\\)"]],
                    "tags" => "ams",
                    "packages" => ["base", "ams", "autoload", "mhchem"],
                    "maxBuffer" => 100 * 1024,
                ),
            ),
        ),
    ),
    pages=pages,
    plugins=[bib, CodeBlocks(), LandingPage()],
    pagesonly=true,
    clean=true,
    linkcheck=false,
    draft=false,
    doctest=false,  # Doctests are run in test/quality/documentation.jl.
    checkdocs=:public,
)

if CI
    deploydocs(;
        repo="github.com/oameye/KeldyshContraction.jl",
        devbranch="main",
        target="build",
        branch="gh-pages",
        push_preview=true,
    )
end
