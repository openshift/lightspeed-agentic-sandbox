UV := uv

export PATH := $(HOME)/.local/bin:$(PATH)

ARTIFACT_DIR := $(if $(ARTIFACT_DIR),$(ARTIFACT_DIR),tests/test_results)
export ARTIFACT_DIR

CONTAINER_RUNTIME := $(shell command -v podman 2>/dev/null || command -v docker 2>/dev/null)
IMAGE := lightspeed-agentic-sandbox:latest
BUILD_VERSION ?= $(shell git rev-parse --short HEAD 2>/dev/null || echo unknown)
export BUILD_VERSION
SANDBOX_IMAGE ?= $(IMAGE)

ifneq ($(filter e2e,$(MAKECMDGOALS)),)
E2E_EXTRA_TARGETS := $(filter-out e2e,$(MAKECMDGOALS))
ifneq ($(E2E_EXTRA_TARGETS),)
.PHONY: $(E2E_EXTRA_TARGETS)
$(E2E_EXTRA_TARGETS):
	@:
endif
endif

.PHONY: install install-all lock test test-unit lint format mypy verify verify-hermetic-requirements e2e image clean help \
       bump install-uv rpm-lockfile konflux-requirements check-unused-deps update-core

help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-15s\033[0m %s\n", $$1, $$2}'

install: ## Install package with dev dependencies via uv
	$(UV) sync --extra dev

install-all: ## Install all provider, dev, and e2e dependencies via uv
	$(UV) sync --all-extras

lock: ## Refresh uv.lock from pyproject.toml
	$(UV) lock

test: test-unit ## Run unit tests

test-unit: ## Run unit tests and upload the coverage report to codecov.io
	@echo "Running unit tests..."
	@echo "Reports will be written to ${ARTIFACT_DIR}"
	$(UV) run --locked python tests/run_with_core.py tests/unit -v \
		--cov=lightspeed_agentic --cov=lightspeed_agent_core \
		--cov-report term-missing \
		--cov-report "xml:${ARTIFACT_DIR}/coverage_unit.xml" \
		--junit-xml="${ARTIFACT_DIR}/junit_unit.xml"
	scripts/codecov.sh "${ARTIFACT_DIR}/coverage_unit.xml" unit

check-unused-deps: ## Detect potentially unused Python dependencies (no changes)
	$(UV) tool run deptry==0.24.0 .

lint: ## Run ruff linter
	$(UV) run ruff check .

format: ## Auto-format with ruff
	$(UV) run ruff format .
	$(UV) run ruff check . --fix

mypy: ## Run mypy against application package
	$(UV) run --extra dev mypy src/lightspeed_agentic

verify: verify-hermetic-requirements ## Run non-mutating formatting, lint, and type checks
	$(UV) run ruff format . --check
	$(UV) run ruff check .
	$(UV) run --extra dev mypy src/lightspeed_agentic

verify-hermetic-requirements: ## Check hermetic package coverage against uv.lock; warn on version skew
	bash scripts/verify_hermetic_requirements.sh

image: ## Build container image for local development and e2e
	$(CONTAINER_RUNTIME) build --build-arg BUILD_VERSION -t $(IMAGE) .

e2e: image ## Batch cluster E2E BDD (make e2e openai-agents). Needs oc/KUBECONFIG; optional: E2E_ARGS, E2E_SKIP_FIXTURES=1.
	IMAGE="$(IMAGE)" SANDBOX_IMAGE="$(SANDBOX_IMAGE)" E2E_ARGS="$(E2E_ARGS)" bash scripts/e2e-containers.sh $(filter-out e2e,$(MAKECMDGOALS))

install-uv: ## Install uv, required to resolve and lock dependencies
	@command -v uv > /dev/null || { echo >&2 "uv is not installed. Installing..."; curl -LsSf https://astral.sh/uv/install.sh | sh; }
	uv --version

# Single entry point for dependency updates: refreshes the .konflux hermetic
# files and uv.lock together. For a single package (e.g. a CVE bump):
# make bump PKG=<name> VERSION=<minimum>.
bump: install-uv ## Refresh dependencies, or target PKG=<name> VERSION=<minimum>
	@if { [ -n "$(PKG)" ] && [ -z "$(VERSION)" ]; } || { [ -z "$(PKG)" ] && [ -n "$(VERSION)" ]; }; then \
		echo 'Supply PKG and VERSION together: make bump PKG=<name> VERSION=<minimum>' >&2; exit 2; \
	fi
	env -u UV_CONFIG_FILE -u UV_INDEX_URL -u UV_DEFAULT_INDEX -u UV_INDEX \
		-u UV_EXTRA_INDEX_URL -u PIP_INDEX_URL -u PIP_EXTRA_INDEX_URL \
		UV_NO_CONFIG=1 PIP_CONFIG_FILE=/dev/null \
		uv run --no-project --python 3.12 --with packaging --with tomlkit \
		--with pybuild-deps==0.6.1 --with pip-tools --with pip \
		python scripts/konflux_resolve.py --profile cpu \
		$(if $(PKG),--package "$(PKG)" --version "$(VERSION)")
	env -u UV_CONFIG_FILE -u UV_INDEX_URL -u UV_DEFAULT_INDEX -u UV_INDEX \
		-u UV_EXTRA_INDEX_URL -u PIP_INDEX_URL -u PIP_EXTRA_INDEX_URL \
		UV_NO_CONFIG=1 PIP_CONFIG_FILE=/dev/null \
		uv lock $(if $(PKG),-P "$(PKG)>=$(VERSION)",--upgrade)

update-core: export CORE_VERSION = $(VERSION)
update-core: ## Pin a published agent-base release (VERSION=x.y.z)
	@set -eu; \
	version="$${CORE_VERSION:-}"; \
	printf '%s\n' "$$version" | grep -Eq '^[0-9]+\.[0-9]+\.[0-9]+$$' || { echo 'Usage: make update-core VERSION=x.y.z' >&2; exit 2; }; \
	file="lightspeed_agent_base-$$version.tar.gz"; \
	url="https://github.com/openshift/lightspeed-agent-base/releases/download/v$$version/$$file"; \
	tmp=$$(mktemp -d); \
	trap 'rm -rf "$$tmp"' EXIT; \
	curl -fsSL "$$url" -o "$$tmp/$$file"; \
	curl -fsSL "$$url.sha256" -o "$$tmp/$$file.sha256"; \
	if command -v sha256sum >/dev/null 2>&1; then \
		hash=$$(sha256sum "$$tmp/$$file"); \
	else \
		hash=$$(shasum -a 256 "$$tmp/$$file"); \
	fi; \
	hash=$${hash%% *}; \
	[ "$$(cat "$$tmp/$$file.sha256")" = "$$hash  $$file" ] || { echo 'Core release checksum mismatch' >&2; exit 1; }; \
	$(UV) run --locked python tests/run_with_core.py --check-release "$$tmp/$$file"; \
	cp pyproject.toml uv.lock artifacts.lock.yaml "$$tmp/"; \
	trap 'rc=$$?; if [ "$$rc" -ne 0 ]; then cp "$$tmp/pyproject.toml" "$$tmp/uv.lock" "$$tmp/artifacts.lock.yaml" .; fi; rm -rf "$$tmp"; exit "$$rc"' EXIT; \
	CORE_URL="$$url" CORE_HASH="sha256:$$hash" CORE_FILE="$$file" perl -0pi -e 'my $$n = s{(?<=lightspeed-agent-base \@ )https://[^"\s]+}{$$ENV{CORE_URL}}g; die qq(Expected one core dependency\n) unless $$n == 1' pyproject.toml; \
	CORE_URL="$$url" CORE_HASH="sha256:$$hash" CORE_FILE="$$file" perl -0pi -e 'my $$n = s{(download_url: ")https://github\.com/openshift/lightspeed-agent-base/[^"\n]+("\n\s+checksum: ")sha256:[a-f0-9]{64}("\n\s+filename: ")lightspeed_agent_base-[^"\n]+}{$${1}$$ENV{CORE_URL}$${2}$$ENV{CORE_HASH}$${3}$$ENV{CORE_FILE}}g; die qq(Expected one core artifact\n) unless $$n == 1' artifacts.lock.yaml; \
	$(UV) lock; \
	$(UV) run --locked python tests/run_with_core.py --check "$$version"; \
	$(MAKE) verify-hermetic-requirements; \
	$(MAKE) test

konflux-requirements: bump ## Compatibility alias for make bump

rpm-lockfile: .konflux/rpms.in.yaml .konflux/redhat.repo ## Regenerate .konflux/rpms.lock.yaml (requires podman/docker + RH subscription)
	./scripts/generate-rpm-lock.sh -a $${ACTIVATION_KEY} -g $${ORG_ID}

clean: ## Remove build artifacts and caches
	rm -rf dist/ build/ *.egg-info .venv .pytest_cache .mypy_cache .ruff_cache node_modules/
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
