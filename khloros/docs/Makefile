# Makefile for khloros project

# Variables
SPHINXBUILD   := sphinx-build
DOCS_SRC      := docs
DOCS_BUILD    := $(DOCS_SRC)/_build/html

.PHONY: all docs wheel clean clean-build clean-docs

all: docs wheel

## Build HTML documentation with Sphinx
docs:
	@echo "Building Sphinx documentation..."
	$(SPHINXBUILD) -b html $(DOCS_SRC) $(DOCS_BUILD)
	@echo "Docs built in $(DOCS_BUILD)"

## Build just the wheel distribution
wheel:
	@echo "Building wheel..."
	python -m build --wheel --outdir dist
	@echo "Wheel(s) in dist/"

## Remove build artifacts: wheel, sdist, egg-info, build/
clean-build:
	@echo "Cleaning build artifacts..."
	rm -rf build/ dist/ *.egg-info

## Remove built documentation
clean-docs:
	@echo "Cleaning documentation build..."
	rm -rf $(DOCS_SRC)/_build

## Clean everything
clean: clean-build clean-docs
	@echo "All cleaned."

docs: FORCE
	@echo "Building Sphinx documentation..."
	$(SPHINXBUILD) -b html $(DOCS_SRC) $(DOCS_BUILD)
	@echo "Docs built in $(DOCS_BUILD)"

.PHONY: FORCE
FORCE:

