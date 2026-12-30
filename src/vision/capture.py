"""Acquisition facts shared by the camera adapter and observation tools."""
from dataclasses import asdict, dataclass, field


@dataclass(frozen=True)
class CaptureWarning:
    reason: str
    waited_s: float
    frame_age_s: dict = field(default_factory=dict)
    missing_roles: tuple = ()
    detail: str = ""
    available: bool = field(default=False, init=False)

    def as_dict(self):
        return asdict(self)


class ObservationUnavailable(ValueError):
    """An observation tool could not produce a value for this request."""

    def __init__(self, result: CaptureWarning):
        self.result = result
        super().__init__(result.reason)


def require_capture(cameras):
    """Use at consumers that need new frames and cannot return an old cache."""
    result = cameras.capture()
    if getattr(result, "available", True) is False:
        raise ObservationUnavailable(result)
    return result
