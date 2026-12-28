# Codebase hygiene gate:
# 1. No top-level mutable `Ref` state in `src/`.
# 2. No `DispatchDoctor`, `@stable`, or `@unstable` references in `src/`.
# 3. No em dash (`\u2014`) characters in `src/`, `test/`, `docs/src/`, `examples/`, or `README.md`.

using Test

const REPO_ROOT = normpath(joinpath(@__DIR__, "..", ".."))
const REF_PATTERN = r"^(?:const\s+)?[A-Za-z_]\w*\s*=\s*(?:Base\.)?Ref(?:\{|\()"m
const DISPATCH_DOCTOR_PATTERN = r"\bDispatchDoctor\b|@stable\b|@unstable\b"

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
end
