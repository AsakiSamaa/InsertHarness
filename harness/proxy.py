"""CodeAct proxies only. No station imports in the isolated worker."""
from harness.forwarding import Robot as Arm
from harness.core.robot_proxy import NotExecuted, RobotError  # noqa: F401


class Robot(Arm):
    def goto(self, xyz=None, *, by=None, pitch=None, yaw=None, roll=None, grip=None,
             speed=None, dry_run=False):
        """Move the active TCP in base metres and degrees. The station caps speed in m/s."""
        return super().goto(xyz, by=by, pitch=pitch, yaw=yaw, roll=roll, grip=grip,
                            speed=speed, dry_run=dry_run)

    def arc(self, center, angle, *, axis=(0, 0, 1), grip=None, speed=None, dry_run=False):
        """Swing the active TCP about a base-frame axis within the station's step limits."""
        return super().arc(center, angle, axis=axis, grip=grip, speed=speed, dry_run=dry_run)

    def gripper(self, opening):
        """Use the installed gripper's open/close endpoints. Inspect hand_raw for native feedback."""
        return super().gripper(opening)

    def wait(self, n):
        """Wait n station periods, at most 400."""
        return super().wait(n)

    def image(self, cam):
        """Rectified RGB uint8, using the camera's calibrated resolution."""
        return super().image(cam)

    def depth(self, cam):
        """Registered float32 optical depth in metres, matching image(cam)."""
        return super().depth(cam)

    def find(self, cam, text=None, *, at=None, points=None, labels=None, box=None, method="auto"):
        """Return Masks. For peg/hole, box can map each view to an XYXY crop. See .report."""
        return self._call("find", (cam, text), dict(at=at, points=points, labels=labels,
                                                   box=box, method=method))

    def measure(self, target, *, cams="auto", method="auto", boxes=None):
        """Return a Thing. Inspect .report for per-camera peg/hole measurements in mm."""
        return self._call("measure", (target,), dict(cams=cams, method=method, boxes=boxes))

    def complete_depth(self, cam):
        """Apply LingBot to this frame. robot.depth(cam) then includes filled pixels."""
        return self._call("complete_depth", (cam,), {})

    def grasp(self, peg=None, *, inset_mm=None, lift_mm=20., read_wrench=False):
        """Close around the measured peg from nearby, lift and return evidence."""
        return self._call("grasp", (peg,), dict(inset_mm=inset_mm, lift_mm=lift_mm,
                                               read_wrench=read_wrench))

    def estimate_tip(self):
        """Fit the held shaft from a fresh synchronized pair."""
        return self._call("estimate_tip", (), {})

    def set_tip(self, hand_to_tip_mm):
        """Switch the virtual TCP to a measured hand-frame XYZ offset in mm."""
        return self._call("set_tip", (hand_to_tip_mm,), {})

    def read_wrench(self):
        """Read raw/world wrench and local delta. close_wrench is historical only.

        change_since_close_start compares the current held pose to the pre-close sample
        if still at the same pose. Only reference_valid and delta refer to contact control.
        grip_evidence summarizes recent DM-Tac G openings for DIMM reporting only.
        """
        return self._call("read_wrench", (), {})

    def reference_wrench(self, duration_s=None):
        """Freeze a stationary free-space reference near the mouth."""
        return self._call("reference_wrench", (), {} if duration_s is None else dict(duration_s=duration_s))

    def move_until_contact(self, axis="-z", speed=0.2, force_limit=2., max_dist=3.):
        """Probe along a base axis (legacy mode uses -Z). Units are mm/s, N and mm."""
        return self._call("move_until_contact", (axis, speed, force_limit, max_dist), {})

    def guarded_insert(self, f_down=2., *, search_pattern="spiral", z_target=None,
                       travel_limit_mm=None, radius_mm=1., pitch_mm=0.08, tilt_deg=0., timeout_s=None):
        """Insert along base -Z. z_target=None uses bounded bottom detection. Depth in mm."""
        return self._call("guarded_insert", (f_down,), dict(
            search_pattern=search_pattern, z_target=z_target, travel_limit_mm=travel_limit_mm,
            radius_mm=radius_mm, pitch_mm=pitch_mm, tilt_deg=tilt_deg, timeout_s=timeout_s))

    def measure_insert_depth(self):
        return self._call("measure_insert_depth", (), {})

    def verify(self):
        return self._call("verify", (), {})

    def __repr__(self):
        return (super().__repr__() + " | complete_depth, grasp, estimate_tip, set_tip, read_wrench, "
                "reference_wrench, move_until_contact, guarded_insert, measure_insert_depth, verify")
