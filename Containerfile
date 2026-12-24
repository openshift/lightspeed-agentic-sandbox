# lightspeed-agentic-sandbox
#
# Multi-provider agent sandbox for OpenShift Lightspeed.
# Matches the production pod layout:
#   /app/skills  — skills mounted as OCI image volume
#   /tmp         — writable workspace for agent operations
#   /home/agent  — writable home directory
#
# Hermetic build: all dependencies are prefetched by Konflux/Hermeto.
# Network access is disabled during build.
#
# Base images are parameterized via build args:
#   Konflux (hermetic): .konflux/build.args selects the trimmed RHOAI base by
#     passing the stage name `rhoai-flat` as BUILDER_BASE_IMAGE/RUNTIME_BASE_IMAGE
#   OpenShift CI / development (non-hermetic): defaults below → UBI Python images;
#     the rhoai-* stages are unreferenced and skipped entirely
# RHOAI_BASE_IMAGE defaults to the builder image so development and OpenShift
# CI builds never need access to the private RHOAI image, even when the
# builder eagerly resolves every stage's base. Hermetic builds set the pinned
# RHOAI image explicitly via .konflux/build.args.
ARG RHOAI_BASE_IMAGE=registry.redhat.io/ubi9/python-312:latest
ARG BUILDER_BASE_IMAGE=registry.redhat.io/ubi9/python-312:latest
ARG RUNTIME_BASE_IMAGE=registry.redhat.io/ubi9/python-312-minimal:latest
ARG RUNTIME_DNF_COMMAND=microdnf

# Build-only toolchain for Rust-backed Python source distributions.
FROM registry.redhat.io/rust-builder-image/rust-rhel9:1.99.1@sha256:064c6dba006564ec348e5e2bf77da09992721e3e9c3406d14db4486e35f379cd AS rust-toolchain

# ---------------------------------------------------------------------------
# Trim RHOAI base content that the sandbox does not use — PROJ cartographic
# datasets, the gcc-toolset-14 parallel toolchain, and software GL drivers,
# roughly 1 GiB installed — and flatten to a single layer so the removed bytes
# do not stay in the base layer. dnf also removes packages that depend on the named
# groups (e.g. the PROJ and GDAL libraries, FFmpeg components, and GL-related
# libraries) — intentional, since nothing else in the image requires them.
# The removal is a no-op on bases without those packages. Referenced only by release builds via the stage-name build args
# (see the selection note at the top of this file).
# ---------------------------------------------------------------------------
FROM ${RHOAI_BASE_IMAGE} AS rhoai-base
USER 0
RUN set -eu; \
    if rpm -q proj-data >/dev/null 2>&1; then \
        # clean_requirements_on_remove=False keeps packages the RPM lockfile
        # assumes are present in the base (e.g. cmake-filesystem); orphaned
        # dependencies of the removed groups stay behind by design.
        dnf remove -y --setopt=clean_requirements_on_remove=False \
            "proj-data*" "gcc-toolset*" mesa-dri-drivers ; \
        dnf clean all ; \
    fi ; \
    # Preload jemalloc via /etc/ld.so.preload only where it exists (the RHOAI \
    # base); developer UBI bases lack it and ENV LD_PRELOAD would warn. \
    if [ -f /usr/lib64/libjemalloc.so.2 ]; then \
        printf '/usr/lib64/libjemalloc.so.2\n' > /etc/ld.so.preload ; \
    fi

FROM scratch AS rhoai-flat
COPY --from=rhoai-base / /
# FROM scratch drops the base image config. Mirror the RHOAI cpu-el9.8
# environment and user minus the removed gcc-toolset paths (this matches the
# cpu:3.5 base the sandbox shipped on previously).
ENV container=oci \
    PYTHON=python3.12 \
    MPI_HOME=/usr/lib64/openmpi \
    APP_ROOT=/opt/app-root \
    HOME=/opt/app-root/src \
    PATH=/opt/app-root/src/bin:/opt/app-root/src/.local/bin:/opt/app-root/bin:/usr/local/sbin:/usr/local/bin:/usr/lib64/openmpi/bin:/usr/sbin:/usr/bin:/sbin:/bin \
    VIRTUAL_ENV=/opt/app-root \
    PIP_NO_CACHE_DIR=off \
    UV_NO_CACHE=true \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONIOENCODING=utf-8 \
    LANG=en_US.UTF-8 \
    LC_ALL=en_US.UTF-8 \
    PS1="(app-root) \w$ " \
    NEMO_TELEMETRY_ENABLED=false \
    CNB_USER_ID=1001 \
    CNB_GROUP_ID=0 \
    PIP_CONFIG_FILE=/opt/app-root/pip.conf
# Restore the base image labels that FROM scratch drops (keep in sync
# with the pinned base image; product stages below override their own).
# Source-revision metadata (vcs-ref, org.opencontainers.image.revision,
# git.commit, git.url, build-date) is deliberately NOT restored: those
# belong to the upstream wheels repo, and the Konflux build stamps the
# product's own revision and build date on release images.
LABEL authoritative-source-url="registry.redhat.io" \
      com.redhat.aiplatform.accelerator="cpu" \
      com.redhat.aiplatform.base_image="registry.redhat.io/rhel9-8-els/rhel:9.8-1795196789" \
      com.redhat.aiplatform.index_url="https://packages.redhat.com/api/pypi/public-rhai/rhoai/3.6/cpu-ubi9/simple/" \
      com.redhat.aiplatform.index_version="3.6" \
      com.redhat.aiplatform.legacy_image_version="3.6.0" \
      com.redhat.aiplatform.python="3.12" \
      com.redhat.aiplatform.repo_version="3.7" \
      com.redhat.component="rhai/base-image-cpu-rhel9-container" \
      com.redhat.license_terms="https://www.redhat.com/en/about/eulas#RHELAI" \
      cpe="cpe:/a:redhat:openshift_ai:3.6::el9" \
      description="Red Hat AI Base Image for CPU with index cpu-ubi9, Python 3.12, and AI repo 3.7" \
      distribution-scope="authoritative-source-only" \
      io.k8s.description="Red Hat AI Base Image for CPU with index cpu-ubi9, Python 3.12, and AI repo 3.7" \
      io.k8s.display-name="Red Hat AI Base Image for CPU" \
      io.openshift.tags="rhel9 cpu rhai/base-image-cpu-rhel9" \
      maintainer="Red Hat, Inc." \
      name="rhai/base-image-cpu-rhel9" \
      release="1797591642" \
      summary="Red Hat AI Base Image for CPU" \
      url="https://gitlab.com/redhat/rhel-ai/wheels/fondue" \
      vendor="Red Hat, Inc." \
      version="9.8"
USER 1001:0
WORKDIR /opt/app-root

# ---------------------------------------------------------------------------
# Builder stage: install Python deps from prefetched requirements
# ---------------------------------------------------------------------------
FROM ${BUILDER_BASE_IMAGE} AS builder

USER 0
WORKDIR /app

COPY pyproject.toml uv.lock README.md ./
COPY src/ src/
COPY .konflux/requirements.hashes.*.txt .konflux/requirements.hermetic.txt ./

# Install Python packages from RHOAI wheels + PyPI sdist.
# In hermetic builds, Konflux injects PIP_* env vars via buildah secret mounts.
# The sed strips --index-url lines because uv rejects multiple index URLs
# when using --no-index --find-links.
ARG HERMETIC_BUILD=false
ENV MATURIN_NO_INSTALL_RUST=1

# The RHEL 9.8 ELS base image ships no Rust toolchain capable of building
# the Rust 2024 meteorjson sdist.
COPY --from=rust-toolchain /usr/local/share/rust/ /usr/local/share/rust/
ENV PATH="/usr/local/share/rust/bin:${PATH}"

RUN if [ "${HERMETIC_BUILD}" = "true" ]; then \
        pip3.12 install --no-cache-dir --no-index --find-links ${PIP_FIND_LINKS} uv && \
        uv venv && \
        for f in requirements.hashes.wheel.txt requirements.hashes.source.txt; do \
            sed -i '/^--index-url /d' "$f"; \
        done && \
        uv pip install --python .venv/bin/python --no-cache --no-index \
            --find-links ${PIP_FIND_LINKS} --no-deps \
            -r requirements.hashes.wheel.txt \
            -r requirements.hashes.source.txt && \
        uv pip check --python .venv/bin/python; \
    else \
        pip3.12 install --no-cache-dir uv && \
        uv sync --extra all --no-dev --locked; \
    fi

# ---------------------------------------------------------------------------
# origincli stage: provides oc (kubectl is a symlink to oc in this image)
# ---------------------------------------------------------------------------
FROM registry.redhat.io/openshift4/ose-cli-rhel9:v4.21 AS origincli

# ---------------------------------------------------------------------------
# podman stage: provides catatonit init binary
# ---------------------------------------------------------------------------
FROM registry.redhat.io/ubi9/podman:9.8 AS podman

# ---------------------------------------------------------------------------
# Runtime stage: minimal image with only what the agent needs
# ---------------------------------------------------------------------------
FROM ${RUNTIME_BASE_IMAGE}

ARG BUILD_VERSION=unknown
ARG RUNTIME_DNF_COMMAND=microdnf

ENV LIGHTSPEED_BUILD_VERSION=${BUILD_VERSION}
LABEL org.opencontainers.image.revision=${BUILD_VERSION}

USER 0
WORKDIR /app

# System packages (resolved from .konflux/rpms.in.yaml via rpm prefetch).
# Split into functional groups for readability.

# Agent runtime requirements
RUN ${RUNTIME_DNF_COMMAND} install -y --nodocs \
    bash git wget jq \
    && ${RUNTIME_DNF_COMMAND} update -y --nodocs \
    && ${RUNTIME_DNF_COMMAND} clean all

# SRE debugging toolkit
# tcpdump is installed separately with || true because it is not
# available in the UBI9 subset repos used by ci-operator builds (OpenShift CI).
# Konflux hermetic builds pre-fetch it via the RPM lockfile so the production
# image still includes tcpdump.
RUN ${RUNTIME_DNF_COMMAND} install -y --nodocs \
    procps-ng iproute bind-utils net-tools openssl \
    lsof strace \
    less vim-minimal findutils file diffutils \
    skopeo unzip tar gzip \
    && (${RUNTIME_DNF_COMMAND} install -y --nodocs tcpdump || true) \
    && ${RUNTIME_DNF_COMMAND} clean all

# Copy Python site-packages from builder
COPY --from=builder /app/.venv/lib/python3.12/site-packages /opt/app-root/lib64/python3.12/site-packages

# oc from the origincli stage; kubectl is a symlink to oc in that image
COPY --from=origincli /usr/bin/oc /usr/bin/oc
RUN ln -s /usr/bin/oc /usr/bin/kubectl

# catatonit init binary from the podman stage
COPY --from=podman /usr/libexec/podman/catatonit /usr/bin/catatonit


# Copy application source outside /app so the agent workspace stays clean.
# The agent's Filesystem/Shell capabilities can see /app/; keeping source
# elsewhere prevents the LLM from reading sandbox internals during analysis.
# Intentionally root-owned and world-readable: the agent user should not modify app code.
COPY --from=builder /app/src /opt/lightspeed/src
COPY --from=builder /app/pyproject.toml /app/README.md /opt/lightspeed/
COPY LICENSE /licenses/LICENSE

RUN mkdir -p /app/skills /tmp/agent-workspace /home/agent && \
    chown -R 1001:0 /app /home/agent /tmp/agent-workspace

ENV SHELL="/bin/bash"
ENV HOME="/home/agent"
ENV LIGHTSPEED_SKILLS_DIR="/app/skills"
ENV PYTHONPATH="/opt/lightspeed/src:/opt/app-root/lib64/python3.12/site-packages"
ENV PATH="/usr/local/bin:${PATH}"

USER 1001:1001

# One-shot batch: no HTTP server and no long-lived process to probe. Readiness runs
# in-process at startup (readiness.py). Kubernetes probes are defined on the Pod
# by the operator, not via image HEALTHCHECK.
HEALTHCHECK NONE

ENTRYPOINT ["/usr/bin/catatonit", "--"]
CMD ["python3.12", "-m", "lightspeed_agentic.batch"]

LABEL name="openshift-lightspeed/lightspeed-agentic-sandbox-rhel9" \
      summary="Multi-provider agent sandbox for OpenShift Lightspeed" \
      description="Python agent with DeepAgents, Gemini, and OpenAI provider support" \
      cpe="cpe:/a:redhat:openshift_lightspeed:2::el9" \
      com.redhat.component="openshift-lightspeed" \
      io.k8s.display-name="OpenShift Lightspeed Agentic Sandbox" \
      io.k8s.description="Python agent with DeepAgents, Gemini, and OpenAI provider support" \
      io.openshift.tags="openshift-lightspeed,ols" \
      konflux.additional-tags="latest"
