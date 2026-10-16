"""Every built-in emission and generated catalog must agree, including negative cases."""

from pathlib import Path

import pytest
from triton_connector.policy import metric_catalog as catalog

from scripts import check_metrics_catalog
from scripts.check_metrics_catalog import check_sources, main, render_catalog


def test_catalog_matches_runtime_and_document() -> None:
    root = Path(__file__).resolve().parents[2]
    source_root = root / "packages/triton-connector/src/triton_connector"
    sources = {str(path.relative_to(source_root)): path.read_text() for path in source_root.rglob("*.py")}
    assert not check_sources(sources)
    document = (root / "docs/metrics.md").read_text()
    assert render_catalog() in document


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ('recorder.increment("worker", "new_counter")', "uncatalogued"),
        ('recorder.gauge("worker", catalog.RECEIVED.measure, 1)', "kind"),
        ('recorder.increment("worker", catalog.UNKNOWN.measure)', "unknown"),
        ('recorder.increment("worker", measure)', "uncatalogued"),
        ('recorder.increment("worker", catalog.RECEIVED.resolve(reason))', "resolve"),
    ],
)
def test_uncatalogued_or_wrong_kind_emission_is_rejected(source: str, expected: str) -> None:
    assert any(expected in error for error in check_sources({"application/test.py": source}, require_all=False))


def test_stale_definition_is_rejected() -> None:
    assert any("unused" in error for error in check_sources({}))


def test_catalog_kind_change_changes_generated_document() -> None:
    changed = tuple(
        catalog.MetricDefinition(
            item.key, item.component, item.measure, "gauge", item.unit, item.description, item.values
        )
        if item is catalog.RECEIVED
        else item
        for item in catalog.DEFINITIONS
    )
    assert render_catalog(changed) != render_catalog()


def test_finite_family_rejects_new_unlisted_status() -> None:
    with pytest.raises(ValueError, match="unsupported"):
        catalog.OUTCOME.resolve("new-status")


def test_default_checker_is_read_only_and_write_is_explicit(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[2]
    relative = Path("packages/triton-connector/src/triton_connector")
    for source in (root / relative).rglob("*.py"):
        target = tmp_path / relative / source.relative_to(root / relative)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(source.read_text())
    document = tmp_path / "docs/metrics.md"
    document.parent.mkdir()
    original = (root / "docs/metrics.md").read_text().replace("| `metrics`", "| `drifted`", 1)
    document.write_text(original)
    assert main(["--root", str(tmp_path)]) == 1
    assert document.read_text() == original
    assert main(["--root", str(tmp_path), "--write"]) == 0
    assert main(["--root", str(tmp_path), "--check"]) == 0
    assert "| `drifted`" not in document.read_text()


def test_kind_change_is_rejected_against_unchanged_emitter(monkeypatch: pytest.MonkeyPatch) -> None:
    definition = catalog.RECEIVED
    changed = catalog.MetricDefinition(
        definition.key, definition.component, definition.measure, "gauge", definition.unit, definition.description
    )
    monkeypatch.setattr(check_metrics_catalog, "DEFINITIONS", (changed,))
    errors = check_sources(
        {"application/test.py": 'recorder.increment("worker", catalog.RECEIVED.measure)'}, require_all=False
    )
    assert any("kind" in error for error in errors)


@pytest.mark.parametrize(
    "source",
    [
        'recorder.gauge("unexpected", catalog.CPU_PERCENT.measure, 1)',
        'recorder.increment("unexpected", catalog.RECEIVED.measure)',
        'recorder.observe("unexpected", catalog.INFERENCE_MS.measure, 1)',
    ],
)
def test_wrong_component_is_rejected(source: str) -> None:
    assert any("component" in error for error in check_sources({"application/test.py": source}, require_all=False))


def test_histogram_suffix_drift_is_rejected() -> None:
    source = "Metric(component, measure + '_new_suffix', ts_ms, value)"
    assert check_sources({"policy/metrics.py": source}, require_all=False)


def test_histogram_units_are_explicit() -> None:
    assert catalog.ROUTE_MS.unit == "ms"
    assert "| Unit |" in render_catalog()
