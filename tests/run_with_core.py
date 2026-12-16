"""Validate the core artifact pin and run Sandbox tests with its verified sources."""

import hashlib
import os
import re
import subprocess
import sys
import tarfile
import tempfile
import tomllib
from pathlib import Path
from urllib.request import urlopen

CORE_REQUIREMENTS = Path(".konflux/requirements.hashes.source.txt")
CORE_REQUIREMENT = re.compile(
    r"^lightspeed-agent-base==([^\s]+) \\\n +--hash=(sha256:[0-9a-f]{64})$", re.MULTILINE
)


def locked_core_pin() -> tuple[str, str, str]:
    """Read the verified-format PyPI sdist coordinates from uv.lock."""
    lock = tomllib.loads(Path("uv.lock").read_text(encoding="utf-8"))
    (core,) = (package for package in lock["package"] if package["name"] == "lightspeed-agent-base")
    version = core["version"]
    if not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", version):
        raise SystemExit("Expected a stable core version")
    filename = f"lightspeed_agent_base-{version}.tar.gz"
    url = core["sdist"]["url"]
    if core["source"].get("registry") != "https://pypi.org/simple" or not re.fullmatch(
        rf"https://files\.pythonhosted\.org/packages/[0-9a-f/]+/{re.escape(filename)}", url
    ):
        raise SystemExit("Expected a PyPI core sdist URL in uv.lock")
    digest = core["sdist"]["hash"]
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", digest):
        raise SystemExit("Invalid core SHA-256 in uv.lock")
    return url, digest, filename


def core_pin(*, sync: bool = False) -> tuple[str, str, str]:
    url, digest, filename = locked_core_pin()
    version = filename.removeprefix("lightspeed_agent_base-").removesuffix(".tar.gz")
    requirements = CORE_REQUIREMENTS.read_text(encoding="utf-8")
    pins = list(CORE_REQUIREMENT.finditer(requirements))
    if len(pins) != 1 or len(re.findall(r"^lightspeed-agent-base==", requirements, re.M)) != 1:
        raise SystemExit("Expected exactly one hashed core pin in Hermeto source requirements")
    pin = pins[0]
    if sync:
        replacement = f"lightspeed-agent-base=={version} \\\n    --hash={digest}"
        CORE_REQUIREMENTS.write_text(
            requirements[: pin.start()] + replacement + requirements[pin.end() :],
            encoding="utf-8",
        )
    elif pin.groups() != (version, digest):
        raise SystemExit("Hermeto core source pin does not match uv.lock")
    return url, digest, filename


def check_release(archive: Path) -> None:
    root = archive.name.removesuffix(".tar.gz")
    required = (
        "src/lightspeed_agent_core/py.typed",
        "tests/conftest.py",
        "tests/helpers.py",
        "tests/unit/execution/test_deepagents.py",
        "tests/unit/execution/test_deepagents_generation_spans.py",
        "tests/unit/providers/test_azure_credentials.py",
        "tests/unit/providers/test_azure_models.py",
        "tests/unit/providers/test_openai_models.py",
    )
    with tarfile.open(archive) as sdist:
        files = {member.name for member in sdist if member.isfile()}
    missing = [name for name in required if f"{root}/{name}" not in files]
    if missing:
        raise SystemExit(f"Core sdist is missing required files: {', '.join(missing)}")


def main() -> int:
    args = sys.argv[1:]
    if args == ["--print-lock-pin"]:
        print(*locked_core_pin())
        return 0
    if len(args) == 2 and args[0] == "--check-release":
        check_release(Path(args[1]))
        return 0
    if args == ["--sync-hermetic-pin"]:
        core_pin(sync=True)
        return 0
    url, digest, filename = core_pin()
    if args[:1] == ["--check"]:
        if args[1:] and args[1:] != [
            filename.removeprefix("lightspeed_agent_base-").removesuffix(".tar.gz")
        ]:
            raise SystemExit("Core lock does not match the requested release version")
        return 0
    with tempfile.TemporaryDirectory(prefix="lightspeed-core-tests-") as tmp:
        directory = Path(tmp)
        local_archive = os.environ.get("LIGHTSPEED_CORE_SDIST")
        if local_archive is not None:
            try:
                data = Path(local_archive).expanduser().read_bytes()
            except OSError as exc:
                raise SystemExit(f"Cannot read LIGHTSPEED_CORE_SDIST: {exc}") from exc
        else:
            with urlopen(url, timeout=60) as response:  # noqa: S310 - fixed HTTPS release URL
                data = response.read()
        if f"sha256:{hashlib.sha256(data).hexdigest()}" != digest:
            source = (
                "LIGHTSPEED_CORE_SDIST" if local_archive is not None else "Downloaded core sdist"
            )
            raise SystemExit(f"{source} does not match uv.lock")
        archive = directory / filename
        archive.write_bytes(data)
        root = directory / filename.removesuffix(".tar.gz")
        with tarfile.open(archive) as sdist:
            prefix = f"{root.name}/tests/"
            members = [m for m in sdist.getmembers() if m.name.startswith(prefix)]
            if any(not (m.isfile() or m.isdir()) for m in members):
                raise SystemExit("Core test sources must contain only files and directories")
            sdist.extractall(directory, members=members, filter="data")
        if not all((root / "tests" / name).is_file() for name in ("helpers.py", "conftest.py")):
            raise SystemExit("Pinned core release lacks test sources; pin the next core release")
        core_mode = args[:1] == ["--core"]
        env = dict(os.environ, LIGHTSPEED_CORE_TEST_SOURCE=str(root))
        return subprocess.run(  # noqa: S603 - fixed Python executable and pytest module
            [sys.executable, "-m", "pytest", *(args[1:] if core_mode else args)],
            cwd=root if core_mode else None,
            env=env,
            check=False,
        ).returncode


if __name__ == "__main__":
    sys.exit(main())
