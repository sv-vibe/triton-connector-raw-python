"""Validate local Markdown links and anchors without network access."""

import argparse
import re
from collections.abc import Iterator, Sequence
from pathlib import Path
from urllib.parse import unquote, urlsplit

_EXCLUDED = frozenset(
    {
        ".git",
        ".venv",
        ".worktrees",
        ".superpowers",
        "node_modules",
        "dist",
        "build",
        "artifacts",
        "model_repository",
        "__pycache__",
    }
)
_INLINE_LINK = re.compile(r"!?\[[^\]\n]*\]\((<[^>]+>|[^)\n]+)\)")
_REFERENCE = re.compile(r"^\s{0,3}\[[^\]]+\]:\s*(<[^>]+>|\S+)")
_HEADING = re.compile(r"^\s{0,3}#{1,6}\s+(.+?)(?:\s+#+)?\s*$")
_HTML_ANCHOR = re.compile(r"<(?:a|h[1-6])\b[^>]*(?:id|name)=[\"']([^\"']+)[\"']", re.IGNORECASE)


def _prose_lines(path: Path) -> Iterator[tuple[int, str]]:
    fence = ""
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        stripped = line.lstrip()
        if stripped.startswith(("```", "~~~")):
            marker = stripped[0]
            if not fence:
                fence = marker
            elif fence == marker:
                fence = ""
            continue
        if not fence:
            yield number, line


def _anchors(path: Path) -> set[str]:
    anchors: set[str] = set()
    counts: dict[str, int] = {}
    for _, line in _prose_lines(path):
        anchors.update(_HTML_ANCHOR.findall(line))
        heading = _HEADING.match(line)
        if heading is None:
            continue
        slug = re.sub(r"[^\w\s-]", "", heading[1].lower()).replace(" ", "-")
        count = counts.get(slug, 0)
        counts[slug] = count + 1
        anchors.add(f"{slug}-{count}" if count else slug)
    return anchors


def _target(raw: str) -> str:
    raw = raw.strip()
    return raw[1:-1] if raw.startswith("<") and raw.endswith(">") else raw.split(maxsplit=1)[0]


def _link_error(document: Path, raw: str, root: Path, anchor_cache: dict[Path, set[str]]) -> str | None:
    target = _target(raw)
    parsed = urlsplit(target)
    if parsed.scheme or parsed.netloc:
        return None
    destination = (
        (
            root / unquote(parsed.path).lstrip("/")
            if parsed.path.startswith("/")
            else document.parent / unquote(parsed.path)
        ).resolve()
        if parsed.path
        else document.resolve()
    )
    if not destination.exists():
        return f"missing local target {target!r}"
    if parsed.fragment and destination.suffix.lower() == ".md":
        if destination not in anchor_cache:
            anchor_cache[destination] = _anchors(destination)
        if unquote(parsed.fragment) not in anchor_cache[destination]:
            return f"missing local anchor {target!r}"
    return None


def check_documents(paths: Sequence[Path], root: Path) -> list[str]:
    """Return file/line diagnostics for local inline/reference targets and anchors."""
    violations: list[str] = []
    anchor_cache: dict[Path, set[str]] = {}
    for document in paths:
        for number, line in _prose_lines(document):
            targets = [match[1] for match in _INLINE_LINK.finditer(line)]
            reference = _REFERENCE.match(line)
            if reference is not None:
                targets.append(reference[1])
            for target in targets:
                error = _link_error(document, target, root, anchor_cache)
                if error is not None:
                    violations.append(f"{document.relative_to(root)}:{number}: {error}")
    return violations


def documentation_paths(root: Path) -> list[Path]:
    """Discover repository Markdown while pruning environments and build outputs."""
    paths: list[Path] = []
    for directory, children, files in root.walk():
        children[:] = [name for name in children if name not in _EXCLUDED]
        paths.extend(directory / name for name in files if name.endswith(".md"))
    return sorted(paths)


def main() -> int:
    """Validate repository documentation or the supplied Markdown paths."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="*", type=Path)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    arguments = parser.parse_args()
    root = Path(arguments.root).resolve()
    supplied = [Path(path).resolve() for path in arguments.paths]
    violations = check_documents(supplied or documentation_paths(root), root)
    for violation in violations:
        print(violation)  # noqa: T201 -- Validation command diagnostics.
    return int(bool(violations))


if __name__ == "__main__":
    raise SystemExit(main())
