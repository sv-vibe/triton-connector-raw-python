"""Load explicitly configured extension factories at the composition boundary."""

from importlib import import_module
from inspect import signature
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable

    from triton_contracts.ports import MetricsRecorder


def load_factory(target: str, required_methods: tuple[str, ...], *, metrics: "MetricsRecorder | None" = None) -> object:
    """Instantiate a trusted module:factory and check its structural surface.

    Plugins are opaque external Python interfaces. Runtime structural checks guard
    the cast; type checkers validate built-in implementations independently.
    """
    module_name, separator, attribute = target.partition(":")
    if not separator or not module_name or not attribute.isidentifier():
        raise ValueError("Plugin target must be module:factory")
    module = import_module(module_name)
    factory: object = getattr(module, attribute, None)
    if not callable(factory):
        raise TypeError(f"Plugin factory is not callable: {target}")
    callable_factory: Callable[..., object] = factory
    arguments: dict[str, object] = {}
    if metrics is not None:
        # Check binding before invoking. A TypeError from plugin code must propagate
        # without retrying a constructor that may already have performed effects.
        factory_signature = signature(callable_factory)
        try:
            factory_signature.bind(metrics=metrics)
        except TypeError:
            factory_signature.bind()
        else:
            arguments["metrics"] = metrics
    instance = callable_factory(**arguments)
    for method in required_methods:
        if not callable(getattr(instance, method, None)):
            raise TypeError(f"Plugin {target} must implement {method}()")
    return instance
