"""Load shared test support from an unpacked core sdist."""

import os
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import ModuleType

import tests


def load_core_test_module(name: str) -> ModuleType:
    source = os.environ.get("LIGHTSPEED_CORE_TEST_SOURCE")
    if not source:
        raise RuntimeError("Set LIGHTSPEED_CORE_TEST_SOURCE to the unpacked core sdist root")
    directory = Path(source).resolve() / "tests"
    if str(directory) not in tests.__path__:
        tests.__path__.append(str(directory))
    file = directory / f"{name}.py"
    if not file.is_file():
        raise RuntimeError(f"Missing core test support: {file}")
    spec = spec_from_file_location(f"tests._core_{name}", file)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load core test support: {file}")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
