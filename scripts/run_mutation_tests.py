"""Isolated AST mutation testing runner for Voice Studio.

Copies only tracked text/code files into an ephemeral temporary directory,
verifies ZERO personal voice/audio files (such as my_voice.wav or studio_data/)
enter the sandbox, applies targeted semantic AST mutations across core domain
functions, and asserts that pytest kills every mutant.

Usage:
    uv run python scripts/run_mutation_tests.py
"""

from __future__ import annotations

import argparse
import ast
import copy
import os
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

FORBIDDEN_AUDIO_EXTENSIONS = {
    ".wav",
    ".mp3",
    ".m4a",
    ".caf",
    ".aac",
    ".flac",
    ".ogg",
    ".opus",
    ".aiff",
    ".aif",
    ".webm",
    ".pt",
    ".pth",
    ".safetensors",
}

FORBIDDEN_NAMES = {
    "my_voice.wav",
    "studio_data",
}

TRACKED_TEXT_FILES = (
    "VERSION",
    "pyproject.toml",
    "README.md",
    "CHANGELOG.md",
    "CONTRIBUTING.md",
    "docs/QUICKSTART.md",
    "docs/TUTORIALS.md",
    "frontend/package.json",
)

# High-value domain functions across the 7 core backend modules
TARGET_FUNCTIONS: dict[str, set[str]] = {
    "src/voice_monologue/hardware_limits.py": {"compute_hardware_limits"},
    "src/voice_monologue/speech_native.py": {"partition_speech_clips"},
    "src/voice_monologue/audio_utils.py": {"inspect_audio", "compute_waveform_peaks", "stitch_wav_files"},
    "src/voice_monologue/engine.py": {"get_version", "validate_reference_duration", "validate_edit_regions"},
    "src/voice_monologue/lora.py": {"forward", "inject_lora", "set_lora_scale"},
    "src/voice_monologue/store.py": {"_safe_child_path", "set_default_voice", "split_voice_into_clips"},
    "src/voice_monologue/server.py": {"cancel_job", "health"},
}


@dataclass(frozen=True)
class MutantSpec:
    rel_file: str
    func_name: str
    lineno: int
    description: str
    mutated_source: str


def _ignore_copy(dir_path: str, names: list[str]) -> set[str]:
    ignored: set[str] = set()
    for name in names:
        lower = name.lower()
        if (
            name in FORBIDDEN_NAMES
            or name in {"__pycache__", ".pytest_cache", ".ruff_cache", ".DS_Store"}
            or Path(lower).suffix in FORBIDDEN_AUDIO_EXTENSIONS
        ):
            ignored.add(name)
    return ignored


def prepare_clean_sandbox(dest_root: Path) -> None:
    """Populate dest_root with code, tests, and metadata while strictly excluding audio/checkpoints."""
    shutil.copytree(REPO_ROOT / "src", dest_root / "src", ignore=_ignore_copy)
    shutil.copytree(REPO_ROOT / "tests", dest_root / "tests", ignore=_ignore_copy)
    for rel in TRACKED_TEXT_FILES:
        src = REPO_ROOT / rel
        if src.is_file():
            dst = dest_root / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
    assert_no_personal_audio_in_sandbox(dest_root)


def assert_no_personal_audio_in_sandbox(sandbox_root: Path) -> None:
    """Hard privacy invariant: zero audio recordings, checkpoints, or studio_data may exist in sandbox."""
    violations: list[str] = []
    for path in sandbox_root.rglob("*"):
        if path.name in FORBIDDEN_NAMES or path.suffix.lower() in FORBIDDEN_AUDIO_EXTENSIONS:
            violations.append(str(path.relative_to(sandbox_root)))
    if violations:
        raise RuntimeError(f"Forbidden audio/checkpoint files detected in mutation sandbox: {violations}")


def _swap_cmp_op(op: ast.cmpop) -> tuple[ast.cmpop, str] | None:
    mapping: list[tuple[type[ast.cmpop], ast.cmpop, str]] = [
        (ast.LtE, ast.Lt(), "<= -> <"),
        (ast.Lt, ast.Gt(), "< -> >"),
        (ast.GtE, ast.Gt(), ">= -> >"),
        (ast.Gt, ast.Lt(), "> -> <"),
        (ast.Eq, ast.NotEq(), "== -> !="),
        (ast.NotEq, ast.Eq(), "!= -> =="),
    ]
    for cls, replacement, label in mapping:
        if isinstance(op, cls):
            return replacement, label
    return None


def _swap_bin_op(op: ast.operator) -> tuple[ast.operator, str] | None:
    mapping: list[tuple[type[ast.operator], ast.operator, str]] = [
        (ast.Div, ast.Mult(), "/ -> *"),
        (ast.Add, ast.Sub(), "+ -> -"),
        (ast.Sub, ast.Add(), "- -> +"),
    ]
    for cls, replacement, label in mapping:
        if isinstance(op, cls):
            return replacement, label
    return None


def discover_mutants_for_file(rel_file: str, source: str, allowed_funcs: set[str], max_per_file: int) -> list[MutantSpec]:
    tree = ast.parse(source)
    candidates: list[tuple[str, list[int], str]] = []

    def _walk_with_path(node: ast.AST, path: list[int], active_func: str | None) -> None:
        if isinstance(node, ast.arguments):
            return
        func_ctx = active_func
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            func_ctx = node.name if node.name in allowed_funcs else None

        if func_ctx is not None:
            if isinstance(node, ast.Compare) and len(node.ops) == 1:
                swapped = _swap_cmp_op(node.ops[0])
                if swapped is not None:
                    candidates.append((func_ctx, list(path), f"Compare ({swapped[1]}) at line {node.lineno}"))
            elif isinstance(node, ast.BinOp):
                swapped_bin = _swap_bin_op(node.op)
                if swapped_bin is not None:
                    candidates.append((func_ctx, list(path), f"BinOp ({swapped_bin[1]}) at line {node.lineno}"))
            elif isinstance(node, ast.Constant) and isinstance(node.value, bool):
                candidates.append((func_ctx, list(path), f"Bool flip ({node.value} -> {not node.value}) at line {node.lineno}"))

        for idx, child in enumerate(ast.iter_child_nodes(node)):
            _walk_with_path(child, [*path, idx], func_ctx)

    _walk_with_path(tree, [], None)

    specs: list[MutantSpec] = []
    # Spread selections evenly across discovered sites in the file for broad functional coverage
    if len(candidates) > max_per_file:
        step = len(candidates) / float(max_per_file)
        chosen = [candidates[int(i * step)] for i in range(max_per_file)]
    else:
        chosen = candidates

    for func_name, index_path, desc in chosen:
        cloned = copy.deepcopy(tree)
        target: ast.AST = cloned
        for child_idx in index_path:
            target = list(ast.iter_child_nodes(target))[child_idx]

        lineno = getattr(target, "lineno", 0)
        if isinstance(target, ast.Compare) and len(target.ops) == 1:
            swapped = _swap_cmp_op(target.ops[0])
            if swapped is None:
                continue
            target.ops[0] = swapped[0]
        elif isinstance(target, ast.BinOp):
            swapped_bin = _swap_bin_op(target.op)
            if swapped_bin is None:
                continue
            target.op = swapped_bin[0]
        elif isinstance(target, ast.Constant) and isinstance(target.value, bool):
            target.value = not target.value
        else:
            continue

        ast.fix_missing_locations(cloned)
        specs.append(
            MutantSpec(
                rel_file=rel_file,
                func_name=func_name,
                lineno=lineno,
                description=desc,
                mutated_source=ast.unparse(cloned) + chr(10),
            )
        )
    return specs


def _sandbox_env(sandbox_root: Path) -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(sandbox_root / "src")
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def _run_pytest_in_sandbox(sandbox_root: Path, timeout_sec: float = 45.0) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-x", "--tb=no", "tests/test_studio.py"],
        cwd=str(sandbox_root),
        env=_sandbox_env(sandbox_root),
        capture_output=True,
        text=True,
        timeout=timeout_sec,
        check=False,
    )


def run_suite(*, max_per_file: int = 4) -> int:
    t0 = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="voice_studio_mutants_") as tmp_dir:
        sandbox = Path(tmp_dir)
        prepare_clean_sandbox(sandbox)

        # Verify Python resolves voice_monologue inside the isolated sandbox, NEVER the live working tree
        probe = subprocess.run(
            [sys.executable, "-c", "import pathlib, voice_monologue; print(pathlib.Path(voice_monologue.__file__).resolve())"],
            cwd=str(sandbox),
            env=_sandbox_env(sandbox),
            capture_output=True,
            text=True,
            check=True,
        )
        resolved_pkg = Path(probe.stdout.strip())
        if not resolved_pkg.is_relative_to(sandbox.resolve()):
            raise RuntimeError(f"Sandbox isolation check failed: resolved {resolved_pkg} outside {sandbox}")

        print(f"[mutation] Clean sandbox verified at {sandbox} (0 personal audio files)")
        baseline = _run_pytest_in_sandbox(sandbox)
        if baseline.returncode != 0:
            print("[mutation] Baseline pytest failed inside clean sandbox:")
            print(baseline.stdout)
            print(baseline.stderr)
            return 1

        mutants: list[MutantSpec] = []
        for rel_file, funcs in TARGET_FUNCTIONS.items():
            file_path = sandbox / rel_file
            original = file_path.read_text(encoding="utf-8")
            mutants.extend(discover_mutants_for_file(rel_file, original, funcs, max_per_file=max_per_file))

        killed = 0
        timed_out = 0
        survived: list[MutantSpec] = []

        for idx, mutant in enumerate(mutants, start=1):
            target_path = sandbox / mutant.rel_file
            original_text = target_path.read_text(encoding="utf-8")
            try:
                target_path.write_text(mutant.mutated_source, encoding="utf-8")
                try:
                    res = _run_pytest_in_sandbox(sandbox, timeout_sec=30.0)
                    if res.returncode != 0:
                        killed += 1
                        status = "KILLED"
                    else:
                        survived.append(mutant)
                        status = "SURVIVED"
                except subprocess.TimeoutExpired:
                    timed_out += 1
                    status = "TIMEOUT (KILLED)"
                print(
                    f"  [{idx:02d}/{len(mutants):02d}] {status:<16} "
                    f"{Path(mutant.rel_file).name}:{mutant.func_name} - {mutant.description}"
                )
            finally:
                target_path.write_text(original_text, encoding="utf-8")
                assert_no_personal_audio_in_sandbox(sandbox)

        total = len(mutants)
        effective_killed = killed + timed_out
        score = (100.0 * effective_killed / total) if total else 100.0
        elapsed = time.monotonic() - t0
        print()
        print(
            f"[mutation] Summary: {effective_killed}/{total} killed "
            f"({score:.1f}% mutation score) in {elapsed:.1f}s - 0 personal audio files touched."
        )
        if survived:
            print("[mutation] Surviving mutants requiring stronger assertions:")
            for s in survived:
                print(f"  - {s.rel_file} ({s.func_name}, line {s.lineno}): {s.description}")
            return 1
        return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Run isolated AST mutation tests for Voice Studio.")
    parser.add_argument("--max-per-file", type=int, default=4, help="Maximum mutants sampled per target module.")
    args = parser.parse_args()
    raise SystemExit(run_suite(max_per_file=args.max_per_file))


if __name__ == "__main__":
    main()
