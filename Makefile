JULIA ?= julia
SHELL := /bin/bash
comma := ,
empty :=
space := $(empty) $(empty)

# Every file in test/quality/ is a CI quality gate.
QUALITY := $(sort $(basename $(notdir $(wildcard test/quality/*.jl))))
ifeq ($(QUALITY),)
$(error no gate files found in test/quality/)
endif

default: help

setup:
	${JULIA} -e 'import Pkg; Pkg.add(["JuliaFormatter", "Changelog", "LiveServer"])'

format:
	${JULIA} -e 'using JuliaFormatter; format(".")'

servedocs:
	${JULIA} --project=docs -e 'using LiveServer; LiveServer.servedocs()'

test:
	${JULIA} --project -e 'using Pkg; Pkg.resolve(); Pkg.test()'

# One gate: `make quality/jet`. CI runs each gate this way.
quality/%:
	@echo "== $*"
	${JULIA} --project=test/quality -e 'using Pkg; Pkg.instantiate()'
	${JULIA} --project=test/quality test/quality/$*.jl

quality:
	@set -e; for f in $(QUALITY); do $(MAKE) --no-print-directory quality/$$f; done

gates:
	@echo 'quality=[$(subst $(space),$(comma),$(patsubst %,"%",$(QUALITY)))]'

docs:
	${JULIA} --project=docs -e 'using Pkg; Pkg.develop(PackageSpec(path=pwd())); Pkg.instantiate()'
	${JULIA} --project=docs docs/make.jl

bench: benchmarks

benchmarks:
	${JULIA} --project=benchmarks -e 'using Pkg; Pkg.develop(PackageSpec(path=pwd())); Pkg.instantiate()'
	${JULIA} --project=benchmarks benchmarks/runbenchmarks.jl

all: setup format test quality docs

help:
	@echo "The following make commands are available:"
	@echo " - make setup: install the dependencies for make command"
	@echo " - make format: format codes with JuliaFormatter"
	@echo " - make test: run the tests"
	@echo " - make quality: run all quality gates in test/quality/ (one: make quality/<name>)"
	@echo " - make gates: print quality gates as a JSON array for CI"
	@echo " - make docs: instantiate and build the documentation"
	@echo " - make servedocs: serve the documentation locally"
	@echo " - make bench: run the benchmarks (alias: make benchmarks)"
	@echo " - make all: run every commands in the above order"

.PHONY: default setup format test quality gates docs servedocs bench benchmarks all help
