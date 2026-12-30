"""Session dispatch policy. Camera callbacks only publish measurements."""
from dataclasses import dataclass

from src.vision.capture import CaptureWarning


@dataclass
class CameraStatus:
    paused_at_seq: int | None = None
    seen_gap: float = 0.
    warning: dict | None = None
    warning_seq: int | None = None

    @property
    def paused(self):
        return self.paused_at_seq is not None

    def observe(self, serial, warning):
        self.warning = warning.as_dict()
        self.warning_seq = serial
        if warning.reason == "camera_unavailable":
            self.paused_at_seq = serial

    def poll(self, session):
        """Check at action boundaries, including when automatic imaging is off.

        A completed outage between two polls still invalidates the queued plan.
        Only a new synchronized observation can clear the pause.
        """
        store = session.structured.store
        cameras = getattr(session, "cameras", None)
        source = getattr(cameras, "source", None)
        status = source.stream_status() if hasattr(source, "stream_status") else None
        if isinstance(status, dict):
            gap = status["last_gap_at"]
            new_gap = gap > self.seen_gap
            self.seen_gap = max(gap, self.seen_gap)
            if status["missing_roles"] or (new_gap and not self.paused):
                self.observe(store.serial, CaptureWarning("camera_unavailable", 0.,
                             status["frame_age_s"], status["missing_roles"]))
                return
        if self.warning_seq is not None and store.serial > self.warning_seq:
            self.warning_seq = self.warning = None
        if self.paused and store.serial > self.paused_at_seq:
            self.paused_at_seq = None
        warning = getattr(cameras, "last_warning", None)
        if isinstance(warning, CaptureWarning):
            self.observe(store.serial, warning)


def camera_status(session):
    if not hasattr(session, "camera_status"):
        session.camera_status = CameraStatus()
    return session.camera_status
