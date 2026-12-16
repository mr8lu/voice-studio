"""Extract release notes for a specific tag from CHANGELOG.md for GitHub Releases."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHANGELOG_PATH = ROOT / "CHANGELOG.md"
NL = chr(10)


def extract_release_notes(
    tag: str,
    *,
    changelog_path: Path = CHANGELOG_PATH,
    repo: str = "mr8lu/voice-studio",
) -> str:
    version = tag.strip().removeprefix("v")
    lines = changelog_path.read_text(encoding="utf-8").splitlines()
    target_heading = f"## [{version}]"

    captured: list[str] = []
    in_section = False
    for line in lines:
        if line.startswith("## ["):
            if line.startswith(target_heading):
                in_section = True
                continue
            if in_section:
                break
        elif in_section:
            captured.append(line)

    notes = NL.join(captured).strip() or f"Release v{version}"
    wheel_url = f"https://github.com/{repo}/releases/download/v{version}/voice_monologue-{version}-py3-none-any.whl"
    header = NL.join(
        [
            "### Install or Run with `uv`",
            "",
            "```bash",
            f"uv tool install {wheel_url}",
            "voice-studio",
            "```",
            "",
        ]
    )
    return f"{header}{NL}{notes}{NL}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract version release notes from CHANGELOG.md.")
    parser.add_argument("--tag", required=True, help="Release tag (for example v0.3.1).")
    parser.add_argument(
        "--output",
        default=str(ROOT / "dist" / "RELEASE_NOTES.md"),
        help="Destination markdown file for release notes.",
    )
    parser.add_argument(
        "--repo",
        default=os.environ.get("GITHUB_REPOSITORY", "mr8lu/voice-studio"),
        help="GitHub repository slug (owner/name).",
    )
    args = parser.parse_args()
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rendered = extract_release_notes(args.tag, repo=args.repo)
    out_path.write_text(rendered, encoding="utf-8")
    print(f"Wrote release notes for {args.tag} to {out_path}")


if __name__ == "__main__":
    main()
