# Codebase hygiene gate:
# 1. No top-level mutable `Ref` state in `src/`.
# 2. No `DispatchDoctor`, `@stable`, or `@unstable` references in `src/`.
# 3. No em dash (`\u2014`) characters in `src/`, `test/`, `docs/src/`, `examples/`, or `README.md`.
# 4. No runtime Symbol flags (`=== :flag`, `::Symbol = :flag`, `Val(:flag)`, `Val{:flag}`) in `src/`.

using Test

const REPO_ROOT = normpath(joinpath(@__DIR__, "..", ".."))
const REF_PATTERN = r"^(?:const\s+)?[A-Za-z_]\w*\s*=\s*(?:Base\.)?Ref(?:\{|\()"m
const DISPATCH_DOCTOR_PATTERN = r"\bDispatchDoctor\b|@stable\b|@unstable\b"
const SYMBOL_CMP_PATTERN = r"(?:===|!==)\s*:([A-Za-z_\p{L}∈][\w\p{L}]*)"
const SYMBOL_DEFAULT_KW_PATTERN = r"\b([A-Za-z_]\w*)::Symbol\s*=\s*:"
const VAL_SYMBOL_PATTERN = r"Val[\(\{]:(?!raw\b|canonical\b)"

const ALLOWED_SYMBOL_COMPARISONS = Set{String}((
    # Julia macro/AST syntax
    "block",
    "call",
    "kw",
    "tuple",
    "parameters",
    "in",
    "∈",
    # Macro DSL type/spec keywords
    "Real",
    "Complex",
    "O",
    "SU",
    "Adjoint",
    "Lorentz",
    "Spinor",
    "Symmetric",
    "Retarded",
    # Coordinate axis identifiers
    "t",
    "x",
    "y",
    "z",
    # Dirac gamma & Minkowski metric tensor name checks
    "γ",
    "η",
))

const ALLOWED_SYMBOL_DEFAULT_PARAMS = Set{String}((
    "name", "dual_name", "fn_name", "time_axis", "custom_species"
))

function collect_files(root::String, dirs, exts)::Vector{String}
    files = String[]
    for rel in dirs
        dir = joinpath(root, rel)
        isdir(dir) || continue
        for (cur, _, names) in walkdir(dir)
            for name in names
                any(ext -> endswith(name, ext), exts) && push!(files, joinpath(cur, name))
            end
        end
    end
    sort!(files)
    return files
end

@testset "Codebase Hygiene" begin
    src_files = collect_files(REPO_ROOT, ("src",), (".jl",))
    @test !isempty(src_files)

    @testset "No global mutable Ref state" begin
        violations = String[]
        for path in src_files
            text = read(path, String)
            if occursin(REF_PATTERN, text)
                push!(violations, relpath(path, REPO_ROOT))
            end
        end
        if !isempty(violations)
            @error "Found top-level mutable Ref state in src/" violations
        end
        @test isempty(violations)
    end

    @testset "No DispatchDoctor annotations in src/" begin
        violations = String[]
        for path in src_files
            rel = relpath(path, REPO_ROOT)
            for (lineno, line) in enumerate(eachline(path))
                if occursin(DISPATCH_DOCTOR_PATTERN, line)
                    push!(violations, "$rel:$lineno: $(strip(line))")
                end
            end
        end
        if !isempty(violations)
            @error "Found DispatchDoctor / @stable / @unstable in src/" violations
        end
        @test isempty(violations)
    end

    @testset "No em dashes" begin
        text_files = collect_files(
            REPO_ROOT, ("src", "test", "docs/src", "examples"), (".jl", ".md")
        )
        readme = joinpath(REPO_ROOT, "README.md")
        isfile(readme) && push!(text_files, readme)

        violations = String[]
        for path in text_files
            rel = relpath(path, REPO_ROOT)
            for (lineno, line) in enumerate(eachline(path))
                if occursin('\u2014', line)
                    push!(violations, "$rel:$lineno: $(strip(line))")
                end
            end
        end
        if !isempty(violations)
            @error "Found em dash characters" violations
        end
        @test isempty(violations)
    end

    @testset "No runtime Symbol flags in src/" begin
        cmp_violations = String[]
        kw_violations = String[]
        val_violations = String[]

        for path in src_files
            rel = relpath(path, REPO_ROOT)
            for (lineno, line) in enumerate(eachline(path))
                for m in eachmatch(SYMBOL_CMP_PATTERN, line)
                    sym = String(m.captures[1])
                    if !(sym in ALLOWED_SYMBOL_COMPARISONS)
                        push!(cmp_violations, "$rel:$lineno: $(strip(line))")
                    end
                end
                for m in eachmatch(SYMBOL_DEFAULT_KW_PATTERN, line)
                    param = String(m.captures[1])
                    if !(param in ALLOWED_SYMBOL_DEFAULT_PARAMS)
                        push!(kw_violations, "$rel:$lineno: $(strip(line))")
                    end
                end
                if occursin(VAL_SYMBOL_PATTERN, line)
                    push!(val_violations, "$rel:$lineno: $(strip(line))")
                end
            end
        end

        if !isempty(cmp_violations)
            @error "Found disallowed Symbol flag comparisons in src/" cmp_violations
        end
        if !isempty(kw_violations)
            @error "Found disallowed ::Symbol default keyword flags in src/" kw_violations
        end
        if !isempty(val_violations)
            @error "Found disallowed Val(:...) dispatch tags in src/" val_violations
        end
        @test isempty(cmp_violations)
        @test isempty(kw_violations)
        @test isempty(val_violations)
    end
end
