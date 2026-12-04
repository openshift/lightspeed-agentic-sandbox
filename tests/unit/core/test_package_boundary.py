"""The shared core must not depend on the sandbox package."""

import ast
from pathlib import Path


def test_core_does_not_import_sandbox() -> None:
    core = Path(__file__).resolve().parents[3] / "src" / "lightspeed_agent_core"
    files = list(core.rglob("*.py"))
    assert files

    # Parse source rather than importing modules: catch lazy and type-only imports
    # even when the sandbox is installed alongside core.
    violations = []
    for path in files:
        for node in ast.walk(ast.parse(path.read_bytes())):
            if isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module is not None and not node.level:
                modules = [node.module]
            else:
                continue
            if any(module.split(".")[0] == "lightspeed_agentic" for module in modules):
                violations.append(f"{path.relative_to(core)}:{node.lineno}")

    assert not violations, "Sandbox imports in core: " + ", ".join(violations)
