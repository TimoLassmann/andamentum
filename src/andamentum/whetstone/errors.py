"""The base error of ``andamentum.whetstone``."""


class WhetstoneError(Exception):
    """Base class of every error whetstone raises on purpose."""


class ReviewOutputError(WhetstoneError):
    """A reviewer answer with no finding block and no ``NONE``."""


class InputTooLongError(WhetstoneError):
    """The sources alone are longer than the input limit of one call."""
