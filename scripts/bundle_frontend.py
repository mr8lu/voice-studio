"""Build, stage, and verify bundled frontend + native assets for wheel packaging."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FRONTEND_DIR = ROOT / "frontend"
DIST_DIR = FRONTEND_DIR / "dist"
PACKAGE_STATIC_DIR = ROOT / "src" / "voice_monologue" / "static"
WHEEL_DIST_DIR = ROOT / "dist"


def bundle_frontend(*, skip_npm_build: bool = False) -> Path:
    if not skip_npm_build:
        npm = shutil.which("npm")
        if not npm:
            raise RuntimeError("npm is required to build the frontend assets.")
        subprocess.run([npm, "--prefix", str(FRONTEND_DIR), "run", "build"], check=True)

    index_html = DIST_DIR / "index.html"
    if not index_html.is_file():
        raise FileNotFoundError(
            f"Built frontend entrypoint not found at {index_html}. Run `npm --prefix frontend run build` first."
        )

    if PACKAGE_STATIC_DIR.exists():
        shutil.rmtree(PACKAGE_STATIC_DIR)
    shutil.copytree(DIST_DIR, PACKAGE_STATIC_DIR)
    return PACKAGE_STATIC_DIR


def verify_built_wheels(dist_dir: Path = WHEEL_DIST_DIR) -> list[Path]:
    wheels = sorted(dist_dir.glob("*.whl"))
    if not wheels:
        raise FileNotFoundError(f"No built wheel (*.whl) found in {dist_dir}")

    required_entries = {
        "voice_monologue/static/index.html",
        "voice_monologue/native/apple_transcribe.swift",
    }
    for wheel_path in wheels:
        with zipfile.ZipFile(wheel_path) as zf:
            names = set(zf.namelist())
        missing = sorted(required_entries - names)
        if missing:
            raise AssertionError(f"Wheel {wheel_path.name} is missing required bundled assets: {missing}")
    return wheels


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage and verify compiled frontend assets for wheel packaging.")
    parser.add_argument(
        "--skip-npm-build",
        action="store_true",
        help="Copy existing frontend/dist without invoking `npm run build`.",
    )
    parser.add_argument(
        "--verify-wheels",
        action="store_true",
        help="Verify built dist/*.whl archives contain static SPA and native Swift assets instead of staging.",
    )
    args = parser.parse_args()
    if args.verify_wheels:
        wheels = verify_built_wheels()
        print(f"Verified bundled assets in {', '.join(w.name for w in wheels)}")
        return

    staged = bundle_frontend(skip_npm_build=args.skip_npm_build)
    print(f"Staged frontend assets into {staged.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
