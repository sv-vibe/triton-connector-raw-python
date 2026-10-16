"""Check runtime emissions and generated documentation; use --write to regenerate."""

import argparse
import ast
from collections.abc import Mapping, Sequence
from pathlib import Path

from triton_connector.policy.metric_catalog import DEFINITIONS, HISTOGRAM_SUFFIXES, MetricDefinition

_START = "<!-- BEGIN GENERATED METRICS -->"
_END = "<!-- END GENERATED METRICS -->"
_METHOD_KINDS = {"increment": "counter", "gauge": "gauge", "observe": "histogram"}


def _definition_reference(node: ast.expr) -> tuple[str, str] | None:
    if isinstance(node, ast.Call):
        node = node.func
    if not isinstance(node, ast.Attribute) or node.attr not in {"measure", "resolve"}:
        return None
    definition = node.value
    if (
        isinstance(definition, ast.Attribute)
        and isinstance(definition.value, ast.Name)
        and definition.value.id == "catalog"
    ):
        return definition.attr, node.attr
    return None


def _component_error(definition: MetricDefinition, component: ast.expr | None, bindings: set[str]) -> str | None:
    expression = ast.unparse(component) if component is not None else ""
    expected = {
        "configured component": "self.component",
        "configured model alias": "target.model",
        "triton/{endpoint}/{model}/{version}": "component",
        "prometheus/{url}/{sorted labels}": "component",
    }.get(definition.component, repr(definition.component))
    binding = {
        "triton/{endpoint}/{model}/{version}": "f'triton/{endpoint}/{name}/{version}'",
        "prometheus/{url}/{sorted labels}": "f'prometheus/{self.url}/{labels}'",
    }.get(definition.component)
    if expression != expected or (binding is not None and binding not in bindings):
        return f"metric {definition.key} component must match {definition.component}"
    return None


def _emission_error(
    measure: ast.expr, kind: str, used: set[str], *, component: ast.expr | None, bindings: set[str]
) -> str | None:
    reference = _definition_reference(measure)
    if reference is None:
        return "uncatalogued emission: use catalog.NAME.measure or catalog.NAME.resolve(value)"
    key, access = reference
    definitions = {item.key: item for item in DEFINITIONS}
    definition = definitions.get(key)
    if definition is None:
        return f"unknown metric definition {key}"
    used.add(key)
    if definition.kind != kind:
        return f"metric {key} kind is {definition.kind}, emitter uses {kind}"
    dynamic = "{value}" in definition.measure
    if dynamic != (access == "resolve"):
        return f"metric {key} must use {'resolve(value)' if dynamic else 'measure, not resolve(value)'}"
    return _component_error(definition, component, bindings)


def check_sources(sources: Mapping[str, str], *, require_all: bool = True) -> list[str]:
    """Reject raw emissions, wrong recorder methods and unused definitions."""
    errors: list[str] = []
    used: set[str] = set()
    for path, source in sources.items():
        tree = ast.parse(source, filename=path)
        bindings = {
            ast.unparse(node.value)
            for node in ast.walk(tree)
            if isinstance(node, ast.Assign)
            and any(isinstance(target, ast.Name) and target.id == "component" for target in node.targets)
        }
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            kind = _METHOD_KINDS.get(node.func.attr) if isinstance(node.func, ast.Attribute) else None
            direct_metric = isinstance(node.func, ast.Name) and node.func.id == "Metric"
            if kind is None and not direct_metric:
                continue
            measure = (
                node.args[1]
                if len(node.args) > 1
                else next((argument.value for argument in node.keywords if argument.arg == "measure"), None)
            )
            if measure is None:
                errors.append(f"{path}:{node.lineno}: uncatalogued emission without measure")
                continue
            component = (
                node.args[0]
                if node.args
                else next((argument.value for argument in node.keywords if argument.arg == "component"), None)
            )
            # The accumulator expands arbitrary caller-defined names at snapshot time.
            # Only its established passthrough/suffix expressions are exempt; a new
            # literal Metric emission in the accumulator still fails this check.
            if (
                direct_metric
                and path == "policy/metrics.py"
                and component is not None
                and ast.unparse(component) == "component"
                and ast.unparse(measure)
                in {"measure", "measure + '_' + count_suffix", "measure + '_' + sum_suffix", "measure + '_' + suffix"}
            ):
                continue
            error = _emission_error(measure, kind or "gauge", used, component=component, bindings=bindings)
            if error is not None:
                errors.append(f"{path}:{node.lineno}: {error}")
    if require_all:
        errors.extend(f"unused metric definition: {key}" for key in sorted({item.key for item in DEFINITIONS} - used))
    return errors


def render_catalog(definitions: Sequence[MetricDefinition] = DEFINITIONS) -> str:
    """Render every built-in name and dynamic external family deterministically."""
    lines = [
        _START,
        "",
        "| Component | Measure(s) | Kind | Unit | Meaning and emission condition |",
        "| --- | --- | --- | --- | --- |",
    ]
    for definition in definitions:
        measures = (
            [definition.resolve(value) for value in definition.values] if definition.values else [definition.measure]
        )
        if definition.kind == "histogram":
            measures = [f"{measure}_{suffix}" for measure in measures for suffix in HISTOGRAM_SUFFIXES]
        unit = (
            f"count: observations; sum/percentiles: {definition.unit}"
            if definition.kind == "histogram"
            else definition.unit
        )
        names = ", ".join(f"`{measure}`" for measure in measures)
        lines.append(f"| `{definition.component}` | {names} | {definition.kind} | {unit} | {definition.description} |")
    lines.extend(["", _END])
    return "\n".join(lines)


def update_document(document: str) -> str:
    """Replace only the generated catalog, preserving authored usage guidance."""
    if document.count(_START) != 1 or document.count(_END) != 1:
        raise ValueError("metrics document must contain exactly one generated section")
    before, tail = document.split(_START)
    _, after = tail.split(_END)
    return before + render_catalog() + after


def main(argv: Sequence[str] | None = None) -> int:
    """Check by default; regeneration requires an explicit --write flag."""
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Check without writing (default)")
    mode.add_argument("--write", action="store_true", help="Regenerate the documentation catalog")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    arguments = parser.parse_args(argv)
    root = Path(arguments.root).resolve()
    source_root = root / "packages/triton-connector/src/triton_connector"
    sources = {str(path.relative_to(source_root)): path.read_text() for path in sorted(source_root.rglob("*.py"))}
    errors = check_sources(sources)
    path = root / "docs/metrics.md"
    try:
        document = path.read_text()
        expected = update_document(document)
    except (OSError, ValueError) as error:
        errors.append(str(error))
    else:
        if document != expected:
            if arguments.write and not errors:
                path.write_text(expected)
            else:
                errors.append("docs/metrics.md: generated catalog is stale; run with --write")
    for diagnostic in errors:
        print(diagnostic)  # noqa: T201 -- Explicit checker diagnostics.
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
