
"""Isolated, receive-only readiness recording for continuous sweeps.

No JAKA SDK is loaded and no robot/hand command is sent. Camera control writes
are scoped to this probe and restored before closing the stream. Device time is
never assumed to be host time, and receiving several JSON packets in one TCP
read never creates invented sub-packet timestamps.
"""
from __future__ import annotations

CONTROL_METADATA = {"ae": "AUTO_EXPOSURE", "awb": "AUTO_WHITE_BALANCE",
                    "exposure": "EXPOSURE", "gain": "GAIN", "wb": "WHITE_BALANCE"}


def metadata_from_frame(frame, ob):
    result = {}
    for name in list(CONTROL_METADATA.values()) + ["SENSOR_TIMESTAMP", "ACTUAL_FRAME_RATE"]:
        try:
            key = getattr(ob.OBFrameMetadataType, name)
            if frame.has_metadata(key):
                result[name] = int(frame.get_metadata_value(key))
        except (AttributeError, RuntimeError, ob.OBError):
            pass
    return result
