# Sandbox batch architecture

`lightspeed-agent-base` supplies the `lightspeed_agent_core` package. See the
[core architecture](https://github.com/openshift/lightspeed-agent-base/blob/main/ARCHITECTURE.md) for the engine, provider adapters, and model-facing safety boundaries.

## Batch flow

1. `lightspeed_agentic.batch` reads `/input/` and resolves provider settings and
   credentials. Sandbox validates the resolved configuration at startup before
   core constructs any model clients. See [readiness](../what/health-probes.md).
2. Sandbox admits MCP tools and hands the batch request to `AgentExecutor`.
   Core owns agent execution; Sandbox owns the batch deadline and observes
   execution events for usage, metrics, and trace export.
3. Sandbox maps the outcome to the Kubernetes Result CR and termination log.
   See the [batch contract](../what/run-api.md), including OLS-4998 recovery.

## Provider-egress CA bundle [PLANNED: OLS-3042]

The batch startup/configuration path discovers `.crt` and `.pem` files below
`/var/run/secrets/lightspeed/tls/`, combines them with the platform/system
trust store, and exposes one runtime bundle to Python and provider TLS code.
Provider adapters MUST consume the shared bundle and MUST NOT contain
operator Secret names, source-specific CA paths, or per-source trust logic.
The generic TLS values passed by the agentic operator are parsed once at the
runtime boundary; adapters receive configured TLS behavior through shared
configuration rather than independent CA arguments.

## Container Build and Regeneration

- **Release inputs:** `.konflux/build.args` selects RHOAI 3.5 CPU base images and hermetic mode. [PLANNED: OLS-3052] The complete image profile includes a Watsonx provider extra with `langchain-ibm` and its required `ibm-watsonx-ai` dependency. `.konflux/profiles.toml` selects the RHOAI 3.5 CPU package index, Python 3.12, `x86_64`/`aarch64`, extras, and bootstrap packages. Non-hermetic builds use the UBI Python defaults in `Containerfile` and install from `uv.lock`.
- **Independent dependency resolution:** `make bump` (alias `make konflux-requirements`) runs `scripts/konflux_resolve.py --profile cpu` and refreshes `uv.lock` in the same run. Containerized `uv pip compile` resolves `pyproject.toml` independently of `uv.lock`, preferring the RHOAI index over PyPI. RHOAI-sourced packages use wheels. PyPI packages use wheels when listed in `.konflux/pypi_wheel_only.txt` or when no source distribution exists; otherwise they use source distributions. `.konflux/requirements.overrides.txt` supports optional version overrides.
- **Generated Python outputs:** Shared `.konflux/requirements.hashes.wheel.txt`, `.konflux/requirements.hashes.source.txt`, and `.konflux/requirements.hashes.wheel.pypi.txt` contain hashes covering the configured architectures. `.konflux/requirements.hermetic.txt` contains hashed RHOAI wheels for bootstrap tools and source-build dependencies; `.konflux/requirements-build.txt` contains the PyPI build-time dependencies, index-free. Regeneration also patches binary package lists in both `.tekton/` pipelines. Review and commit all generated changes together.
- **Regeneration prerequisites:** A Linux environment, network access, Podman or Docker, access to `quay.io/syedriko/uv:prefer-index`, and network access to the RHOAI index and PyPI. `make bump` provisions Python 3.12 and the resolver's tools (`packaging`, `tomlkit`, `pybuild-deps`, `pip-tools`, `pip`) via `uv run --no-project`. Build-dependency markers follow the host OS; macOS generation omits Linux-only requirements. See [AGENTS.md](../../../AGENTS.md#konflux-hermetic-builds) for contributor instructions.
- **RPM regeneration:** `make rpm-lockfile` runs `scripts/generate-rpm-lock.sh`, reading the base image from `.konflux/build.args`, packages from `.konflux/rpms.in.yaml`, and subscribed RHEL/RHEL AI repositories from `.konflux/redhat.repo`; it writes `.konflux/rpms.lock.yaml`. It requires Podman or Docker and Red Hat subscription credentials (`ACTIVATION_KEY`, `ORG_ID`).
- **Dependency upgrades and verification:** `make bump` refreshes `uv.lock` and regenerates Konflux requirements together; `make bump PKG=<name> VERSION=<minimum>` targets a single package. `make verify-hermetic-requirements` checks runtime package coverage against `uv.lock`, accounting for explicit platform/graph and build-only exceptions. Missing packages, stale allowlist entries, and orphans fail; version skew for either RHOAI or PyPI is nonfatal.

Hermeto prefetches the core PyPI sdist through
`.konflux/requirements.hashes.source.txt`. Its version and SHA-256 must match
`uv.lock`, and the hermetic build installs it with the other Python packages.
Builder-only Rust and LLVM RPMs are pinned separately in
`.konflux/rust/rpms.lock.yaml`. Both pipelines prefetch them as RPMs. The
hermetic runtime explicitly excludes the UBI AppStream repository from DNF
installs and updates. The builder verifies the Red Hat signatures and extracts
the toolchain under `/opt/rust` so it does not replace RHOAI's system LLVM or
enter the runtime image.
