from __future__ import annotations

import ast
import os
import subprocess
import sys
import tempfile

from langchain_core.tools import BaseTool, tool

from .common import require_file, tool_text

FORBIDDEN_IMPORTS = {
    "ctypes",
    "multiprocessing",
    "os",
    "pathlib",
    "requests",
    "shutil",
    "socket",
    "subprocess",
    "urllib",
}
FORBIDDEN_CALLS = {"compile", "eval", "exec", "input", "open", "__import__"}


def _validate_python(source: str) -> list[str]:
    tree = ast.parse(source)
    violations: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".", 1)[0] in FORBIDDEN_IMPORTS:
                    violations.append(f"forbidden import: {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            module = (node.module or "").split(".", 1)[0]
            if module in FORBIDDEN_IMPORTS:
                violations.append(f"forbidden import: {node.module}")
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in FORBIDDEN_CALLS
        ):
            violations.append(f"forbidden call: {node.func.id}")
    return violations


def _limit_process() -> None:
    try:
        import resource

        resource.setrlimit(resource.RLIMIT_CPU, (5, 5))
        resource.setrlimit(resource.RLIMIT_AS, (512 * 1024 * 1024,) * 2)
        resource.setrlimit(resource.RLIMIT_FSIZE, (1 * 1024 * 1024,) * 2)
        resource.setrlimit(resource.RLIMIT_NOFILE, (32, 32))
    except (ImportError, ValueError, OSError):
        pass


def build_code_tools() -> list[BaseTool]:
    @tool
    def read_text_file(file_path: str, max_chars: int = 50_000) -> str:
        """Read a text or Python attachment for static analysis."""
        try:
            path = require_file(file_path)
            text = path.read_text(encoding="utf-8", errors="replace")
            limit = max(1_000, min(int(max_chars), 100_000))
            return tool_text(
                ok=True,
                data={"file": str(path), "content": text[:limit]},
                source=str(path),
            )
        except Exception as exc:
            return tool_text(ok=False, source=file_path, error=str(exc))

    @tool
    def run_python_file(file_path: str, timeout_seconds: int = 8) -> str:
        """Run a trusted challenge Python attachment in a restricted subprocess."""
        try:
            path = require_file(file_path, {".py"})
            source = path.read_text(encoding="utf-8", errors="strict")
            violations = _validate_python(source)
            if violations:
                return tool_text(
                    ok=False,
                    source=str(path),
                    error="; ".join(sorted(set(violations))),
                )
            timeout = max(1, min(int(timeout_seconds), 15))
            with tempfile.TemporaryDirectory(prefix="gaia-code-") as temp_dir:
                clean_env = {"PATH": os.environ.get("PATH", "")}
                result = subprocess.run(
                    [sys.executable, "-I", str(path)],
                    cwd=temp_dir,
                    env=clean_env,
                    capture_output=True,
                    text=True,
                    timeout=timeout,
                    preexec_fn=_limit_process if os.name == "posix" else None,
                    check=False,
                )
            return tool_text(
                ok=result.returncode == 0,
                data={
                    "return_code": result.returncode,
                    "stdout": result.stdout[-20_000:],
                    "stderr": result.stderr[-10_000:],
                },
                source=str(path),
                error="" if result.returncode == 0 else "Python process failed",
            )
        except Exception as exc:
            return tool_text(ok=False, source=file_path, error=str(exc))

    return [read_text_file, run_python_file]
