"""Portable documentation validation catches broken local links and anchors."""

from pathlib import Path

from scripts.check_docs import check_documents


def test_links_anchors_duplicates_and_reference_definitions(tmp_path: Path) -> None:
    target = tmp_path / "other file.md"
    target.write_text("# Heading one\n\n## Heading one\n", encoding="utf-8")
    document = tmp_path / "README.md"
    document.write_text(
        "[first](other%20file.md#heading-one)\n[second](<other file.md#heading-one-1>)\n"
        "[reference]: other%20file.md#heading-one\n```python\n[ignored](absent.md)\n```\n",
        encoding="utf-8",
    )
    assert not check_documents([document, target], tmp_path)


def test_missing_target_and_anchor_have_actionable_locations(tmp_path: Path) -> None:
    document = tmp_path / "README.md"
    document.write_text("# Existing\n\n[bad](missing.md)\n[bad anchor](#absent)\n", encoding="utf-8")
    violations = check_documents([document], tmp_path)
    assert len(violations) == 2
    assert any("README.md:3" in item and "missing.md" in item for item in violations)
    assert any("README.md:4" in item and "absent" in item for item in violations)


def test_external_urls_are_not_fetched_and_fenced_headings_are_not_anchors(tmp_path: Path) -> None:
    document = tmp_path / "README.md"
    document.write_text("[remote](https://example.test/absent)\n```\n# Hidden\n```\n[bad](#hidden)\n", encoding="utf-8")
    violations = check_documents([document], tmp_path)
    assert len(violations) == 1
    assert "hidden" in violations[0]
