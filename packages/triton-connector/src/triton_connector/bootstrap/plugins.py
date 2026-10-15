"""Load explicitly configured extension factories at the composition boundary."""

from importlib import import_module
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from collections.abc import Callable


def load_factory(target: str, required_methods: tuple[str, ...]) -> object:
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
    instance = cast("Callable[[], object]", factory)()
    for method in required_methods:
        if not callable(getattr(instance, method, None)):
            raise TypeError(f"Plugin {target} must implement {method}()")
    return instance
