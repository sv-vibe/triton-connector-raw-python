"""Failure categories understood by the application boundary."""


class RetryableError(RuntimeError):
    """A transient failure which may succeed within the retry budget."""


class PermanentError(ValueError):
    """An invalid input, model contract or terminal request failure."""


class OwnershipLost(RuntimeError):  # noqa: N818 - public transport ownership signal
    """Signal that a process may no longer acknowledge or publish owned work."""
