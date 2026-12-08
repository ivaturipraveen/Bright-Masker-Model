class PiiMaskerError(Exception):
    pass


class ConfigValidationError(PiiMaskerError):
    pass


class LayerInitError(PiiMaskerError):
    pass


class MaskingError(PiiMaskerError):
    pass


class LayerFailureError(PiiMaskerError):
    """A detection layer failed at request time. The text must not be returned as if it were masked."""
