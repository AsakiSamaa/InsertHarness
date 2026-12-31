"""Host bindings for the shared station contact skills on a MuJoCo clock."""

import numpy as np

from skills.decision_contact import ContactLog
from skills.tcp import Contact, REFERENCE_MAX_GAP_S
from src.control.adaptive import check_free
from src.control.primitives import ContactPrimitives, MotionStop
from src.safety.table_guard import fallback_region, guard_wrench
from tools.contact.wrench import tare_delta


class _CircleContact(ContactPrimitives):
    """The 37.5 mm bore allows a short bottom check and up to 6 mm of approach."""

    max_depth_mm = 40.0
    max_seek_mm = max_depth_mm + 6.0


class ContactHost(Contact):
    """Use the station's ContactPrimitives, HeldPoint and pre-unload recorder."""

    record_contact = True

    def __init__(self, port):
        self.port = port
        if port.device.engine == "jaka-finest" and port.device.kind == "circle":
            self.primitive_type = _CircleContact
            self.initial_feed_from_part = True
        self.log = ContactLog()
        self.tolerance = port.cfg["job"]["max_view_disagreement_mm"]
        self.geometry = {}
        self.mouth_mm = self.insertion = self.insert_geometry = None
        self.contact_samples = []
        self.sync()

    def sync(self):
        sample = self.port.read()
        self.holding = sample["holding"]
        return sample

    def check_preserve_grasp(self, name, params):
        if not self.sync()["holding"] or name in ("home", "grasp", "gripper") or params.get("grip") is not None:
            raise MotionStop("contact requires the existing grasp")

    def tare(self, duration_s=None):
        """Collect actual stationary ticks. Polling read() alone never steps MuJoCo."""
        p = self.port
        p.require_motion()
        duration = p.m["tare_duration_s"] if duration_s is None else float(duration_s)
        if not .25 <= duration <= 3:
            raise ValueError("duration_s must be between 0.25 and 3")
        holding = self.sync()["holding"]

        def hold():
            row = p.increment(np.zeros(3))
            guard_wrench(p.m, row["wrench_world"], p.reference, False)
            if row["holding"] != holding:
                raise MotionStop("grasp changed while taking the free-space reference")
            return row

        with p.action(contact=False):
            # Unlike the real station, a paused simulator has no settling time
            # between calls. Let the servo track its last target before sampling.
            for _ in range(int(np.ceil(.25 / p.dt))):
                hold()
            samples = [self.sync()]
            for _ in range(max(9, int(np.ceil(duration / p.dt)))):
                samples.append(hold())
            if samples[-1]["time_s"] - samples[0]["time_s"] < .25:
                samples.append(hold())  # accumulated floating-point timestamp error
        previous = p.reference
        if previous is None:
            previous = np.median([s["wrench_world"] for s in samples[:5]], axis=0)
        mean, sigma = check_free(samples, previous, max_gap_s=REFERENCE_MAX_GAP_S)
        last = samples[-1]
        p.tare_info = dict(
            time_s=last["time_s"], samples=len(samples), holding=last["holding"], std_N_Nm=sigma,
            hand_to_tip_mm=None if p.offset is None else p.offset.copy(),
            jaw_quat_wxyz=last["tcp_quat_wxyz"].copy(),
        )
        p.reference = mean.copy()
        self.log.clear()
        return dict(reference=mean, std=sigma, samples=len(samples),
                    span_s=last["time_s"] - samples[0]["time_s"])

    def seek_limit_mm(self, axis):
        if (self.primitive_type is _CircleContact and self.mouth_mm is not None
                and np.allclose(axis, [0., 0., -1.])):
            return self.primitive_type.max_seek_mm
        return super().seek_limit_mm(axis)

    def contact_limits(self, travel_limit_mm=None, radius_mm=1.0, *, seek=False):
        """Anchor the local region at a measured mouth or the current active TCP.

        No simulator ground truth is consulted. For the deep bore the region
        spans the full permitted depth, even for a short probe near the floor.
        """
        p = self.port
        p.require_motion()
        if tare_delta(p, self.sync()) is None:
            raise ValueError("call tare at rest before contact with the current TCP")
        tip = p.tcp()[:3, 3] * 1000
        origin = tip if self.mouth_mm is None else self.mouth_mm
        cap = self.primitive_type.max_depth_mm
        travel = cap if self.primitive_type is _CircleContact or travel_limit_mm is None else float(travel_limit_mm)
        p.region = fallback_region(origin, radius_mm, travel, self.tolerance, max_depth_mm=cap)
        if self.mouth_mm is not None and not seek and np.linalg.norm((tip - origin)[:2]) > p.region.radius:
            raise ValueError("align above the measured mouth first")
        return min(cap, float(p.region.mouth[2] - p.region.support_z - self.tolerance))
