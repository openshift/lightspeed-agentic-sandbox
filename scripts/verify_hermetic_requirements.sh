#!/bin/bash
# Verify Konflux hermetic package coverage against uv.lock.
# Missing/stale/orphan packages fail; independently resolved version skew warns.
set -euo pipefail

SOURCE_HASH_FILE=".konflux/requirements.hashes.source.txt"
WHEEL_HASH_FILE=".konflux/requirements.hashes.wheel.txt"

# Packages in uv.lock runtime that are legitimately absent from Linux hash files.
# Keep this list minimal — a growing allowlist is a red flag.
EXPECTED_MISSING=(
    # Windows-only marker dependencies are omitted from Linux prefetch hashes.
    pywin32
    # Emscripten-only marker dependency is omitted from Linux prefetch hashes.
    httpx2-jsfetch
)

log() { echo "==> $*"; }

# PEP 503 normalization: lowercase, collapse [-_.]+ to single underscore
normalize_names() {
    sed 's/ *==.*//' | tr '[:upper:]' '[:lower:]' | sed 's/[-_.]\{1,\}/_/g' | sort -u
}

# Extract normalized name\tversion pairs from pip-requirements-style input.
# Strips trailing continuations (\) and environment markers (; ...).
normalize_pinned() {
    sed -n '/^[a-zA-Z0-9]/p' | sed 's/ *\\.*//; s/ *;.*//' | \
        awk -F'==' '{name=$1; ver=$2; gsub(/[-_.]+/, "_", name); gsub(/ /, "", ver); print tolower(name) "\t" ver}' | \
        sort -u
}

# Validate the actual PipelineRun inputs before checking dependency coverage.
uv run --locked python - <<'PYTHON_PREFETCH'
import json
from pathlib import Path

import yaml

PIPELINES = tuple(
    Path(f".tekton/lightspeed-agentic-sandbox-{trigger}.yaml")
    for trigger in ("pull-request", "push")
)


def missing_inputs(root: Path, pipeline: Path) -> list[Path]:
    """Resolve Hermeto manifest paths relative to each package root."""
    document = yaml.safe_load((root / pipeline).read_text(encoding="utf-8"))
    (value,) = [p["value"] for p in document["spec"]["params"] if p["name"] == "prefetch-input"]
    manifests = []
    packages = json.loads(value)
    if isinstance(packages, dict):
        packages = [packages]
    if not isinstance(packages, list):
        raise ValueError("prefetch-input must be an object or an array of objects")
    for package in packages:
        base = Path(package.get("path", "."))
        match package["type"]:
            case "pip":
                for key in ("requirements_files", "requirements_build_files"):
                    manifests.extend(base / path for path in package.get(key, []))
            case "rpm":
                manifests.append(base / "rpms.lock.yaml")
            case "generic":
                manifests.append(base / "artifacts.lock.yaml")
    return [path for path in manifests if not (root / path).is_file()]


def main() -> int:
    """Report the pipeline and missing paths, without fetching dependencies."""
    root = Path.cwd()
    failed = False
    for pipeline in PIPELINES:
        try:
            missing = missing_inputs(root, pipeline)
        except (OSError, ValueError, KeyError, TypeError, yaml.YAMLError) as exc:
            print(f"{pipeline}: invalid prefetch-input: {exc}")
            failed = True
            continue
        for path in missing:
            print(f"{pipeline}: missing Hermeto prefetch manifest: {path}")
            failed = True
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
PYTHON_PREFETCH

if [[ ${1:-} == --prefetch-only ]]; then
    exit 0
fi

# --- Export runtime deps from uv.lock (with same extras as Konflux) ---
log "Exporting runtime dependencies from uv.lock"
UV_RAW=$(uv export --locked --no-dev --extra all --no-editable --no-header --no-annotate --format requirements.txt)
uv run --locked python tests/run_with_core.py --check
UV_PKGS=$(echo "$UV_RAW" | grep -E '^[a-zA-Z0-9]' | normalize_names)
UV_PINNED=$(echo "$UV_RAW" | normalize_pinned)
UV_COUNT=$(echo "$UV_PKGS" | wc -l | tr -d ' ')

# --- Validate hash files exist ---
for hash_file in "$SOURCE_HASH_FILE" "$WHEEL_HASH_FILE"; do
    if [[ ! -r "$hash_file" ]]; then
        echo "ERROR: required hash file is missing or unreadable: $hash_file" >&2
        exit 1
    fi
done

# --- Extract packages from both hash files ---
log "Parsing hash files"
HASH_RAW=$({ cat "$SOURCE_HASH_FILE"; cat "$WHEEL_HASH_FILE"; })
HASH_PKGS=$(echo "$HASH_RAW" | grep -E '^[a-zA-Z0-9]' | normalize_names)
HASH_PINNED=$(echo "$HASH_RAW" | normalize_pinned)
HASH_COUNT=$(echo "$HASH_PKGS" | grep -c . || true)

# Per-source pinned versions for tiered version checking:
# The resolver selects versions from RHOAI and PyPI independently of uv.lock.
# Report version skew for both sources; package coverage remains mandatory.
PYPI_PINNED=$({ cat "$SOURCE_HASH_FILE"; } | normalize_pinned)
RHOAI_PINNED=$(cat "$WHEEL_HASH_FILE" | normalize_pinned)

# --- Build allowlist set ---
if (( ${#EXPECTED_MISSING[@]} )); then
    ALLOW_SET=$(printf '%s\n' "${EXPECTED_MISSING[@]}" | normalize_names)
else
    ALLOW_SET=""
fi
ALLOW_COUNT=$(echo "$ALLOW_SET" | grep -c . || true)

# --- Compute missing = (uv_pkgs - hash_pkgs - allowlist) ---
MISSING=$(comm -23 <(echo "$UV_PKGS") <(echo "$HASH_PKGS") \
    | comm -23 - <(echo "$ALLOW_SET"))
MISSING_COUNT=$(echo "$MISSING" | grep -c . || true)

# --- Check for stale allowlist entries ---
STALE=$(
    {
        comm -23 <(echo "$ALLOW_SET") <(echo "$UV_PKGS")
        comm -12 <(echo "$ALLOW_SET") <(echo "$HASH_PKGS")
    } | sed '/^$/d' | sort -u
)
STALE_COUNT=$(echo "$STALE" | grep -c . || true)

# --- Check for orphans (in hash files but not in uv.lock) ---
# Build-only deps needed by source distributions (e.g. hatchling → pluggy)
# but not part of the runtime dependency tree.
EXPECTED_BUILD_ONLY=(pluggy)
BUILD_ALLOW=$(printf '%s\n' "${EXPECTED_BUILD_ONLY[@]}" | normalize_names)
ORPHANS=$(comm -23 <(echo "$HASH_PKGS") <(echo "$UV_PKGS") \
    | comm -23 - <(echo "$BUILD_ALLOW"))
ORPHAN_COUNT=$(echo "$ORPHANS" | grep -c . || true)

# --- Check for version mismatches (split by source) ---
# PyPI packages (source.txt) may differ from uv.lock → WARNING
PYPI_MISMATCHED=""
while IFS=$'\t' read -r name uv_ver; do
    hash_versions=$(awk -F'\t' -v n="$name" '$1 == n {print $2}' <<< "$PYPI_PINNED" | paste -sd, -)
    if [[ -n "$hash_versions" ]] &&
        ! awk -F'\t' -v n="$name" -v v="$uv_ver" \
            '$1 == n && $2 == v { found=1 } END { exit !found }' <<< "$PYPI_PINNED"; then
        PYPI_MISMATCHED+="  $name: uv.lock=$uv_ver hash=$hash_versions"$'\n'
    fi
done <<< "$UV_PINNED"
PYPI_MISMATCHED_COUNT=$(echo "$PYPI_MISMATCHED" | grep -c . || true)

# RHOAI packages (wheel.txt) may intentionally differ → WARNING
RHOAI_MISMATCHED=""
while IFS=$'\t' read -r name uv_ver; do
    hash_versions=$(awk -F'\t' -v n="$name" '$1 == n {print $2}' <<< "$RHOAI_PINNED" | paste -sd, -)
    if [[ -n "$hash_versions" ]] &&
        ! awk -F'\t' -v n="$name" -v v="$uv_ver" \
            '$1 == n && $2 == v { found=1 } END { exit !found }' <<< "$RHOAI_PINNED"; then
        RHOAI_MISMATCHED+="  $name: uv.lock=$uv_ver hash=$hash_versions"$'\n'
    fi
done <<< "$UV_PINNED"
RHOAI_MISMATCHED_COUNT=$(echo "$RHOAI_MISMATCHED" | grep -c . || true)

# --- Report ---
log "$UV_COUNT runtime packages in uv.lock, $ALLOW_COUNT allowlisted, $HASH_COUNT in hash files"

EXIT_CODE=0

if [[ $MISSING_COUNT -gt 0 ]]; then
    echo ""
    echo "ERROR: $MISSING_COUNT package(s) in uv.lock but NOT in any hash file or allowlist:"
    echo "$MISSING" | sed 's/^/  - /'
    echo ""
    echo "Fix: run 'make bump' or surgically add the missing packages."
    EXIT_CODE=1
fi

if [[ $PYPI_MISMATCHED_COUNT -gt 0 ]]; then
    echo ""
    echo "WARNING: $PYPI_MISMATCHED_COUNT PyPI package(s) have version skew (Konflux resolves independently of uv.lock):"
    echo "$PYPI_MISMATCHED"
fi

if [[ $RHOAI_MISMATCHED_COUNT -gt 0 ]]; then
    echo ""
    echo "WARNING: $RHOAI_MISMATCHED_COUNT RHOAI package(s) have version skew (expected — RHOAI pins curated versions):"
    echo "$RHOAI_MISMATCHED"
    echo "Investigate: update '.konflux/requirements.overrides.txt' if RHOAI is pinning an incompatible version."
fi

if [[ $STALE_COUNT -gt 0 ]]; then
    echo ""
    echo "ERROR: $STALE_COUNT allowlist entry/entries no longer in uv.lock (stale):"
    echo "$STALE" | sed 's/^/  - /'
    echo ""
    echo "Fix: remove stale entries from EXPECTED_MISSING in this script."
    EXIT_CODE=1
fi

if [[ $ORPHAN_COUNT -gt 0 ]]; then
    echo ""
    echo "ERROR: $ORPHAN_COUNT package(s) in hash files but NOT in uv.lock (orphans):"
    echo "$ORPHANS" | sed 's/^/  - /'
    echo ""
    echo "Fix: re-run 'make bump' to drop stale entries."
    EXIT_CODE=1
fi

if [[ $EXIT_CODE -eq 0 ]]; then
    log "All runtime packages accounted for."
fi

exit $EXIT_CODE
