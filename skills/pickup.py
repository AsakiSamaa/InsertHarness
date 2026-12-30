"""Grasp evidence, shaft fitting and virtual TCP selection for the flat host."""
import time
from dataclasses import asdict

import numpy as np
from src.vision.capture import require_capture
from src.vision.inhand import base_point, fit_shaft, hand_offset
from src.control.lift_signal import LiftSignal
from src.calibration.rig import array
from src.vision.visual_lift import verify_visual_lift

from src.safety.table_guard import region_for


class Pickup:
    def grasp_plan(self, peg=None, *, inset_mm=None, lift_mm=20.):
        p = self.port
        data = self.geometry.get("peg")
        if peg is not None:
            data = getattr(peg, "report", peg)
        if not isinstance(data, dict) or not {"center_mm", "radius_mm", "support_z_mm"} <= data.keys():
            raise ValueError("measure the peg top, radius and support with circle or SAM first")
        top = array(data["center_mm"], (3,))
        support, radius, lift, inset = array([data["support_z_mm"], data["radius_mm"], lift_mm,
                                             p.m["grasp_inset_mm"] if inset_mm is None else inset_mm], (4,))
        length = float(top[2] - support)
        if not (0 < inset < length and 0 < lift <= p.m["max_step_mm"]
                and 0 < 2*radius < self.finger_stroke_m * 1000):
            raise ValueError("invalid inset, peg diameter or lift")
        s = self.sync()
        target = top.copy()
        target[2] -= inset
        if (self.holding or p.offset is not None or target[2] > 1000*s["tcp_pos_m"][2]
                or np.linalg.norm(target - 1000*s["tcp_pos_m"]) > p.m["max_step_mm"]):
            raise ValueError("start with empty jaws within one step above the peg")
        return dict(data, peg_length_mm=length), s, top, support, target, lift

    def _grasp(self, peg=None, *, inset_mm=None, lift_mm=20., read_wrench=False):
        p = self.port
        p.require_motion()
        data, s, top, support, target, lift = self.grasp_plan(peg, inset_mm=inset_mm, lift_mm=lift_mm)
        self.geometry["peg"] = data
        self.insertion = None
        signal = LiftSignal() if read_wrench else None

        def stationary(phase):
            if signal:
                while len(signal.samples[phase]) < 6:
                    time.sleep(p.dt)
                    sample = p.read()
                    if not signal.samples[phase] or sample["time_s"] > signal.samples[phase][-1][0]:
                        signal.record(phase, sample)

        if not s["open"]:
            self._gripper("open")
        if np.linalg.norm(target[:2] - 1000*s["tcp_pos_m"][:2]) > .1:
            above = np.r_[target[:2]/1000, s["tcp_pos_m"][2]]
            if not self._goto(above).reached:
                raise ValueError("did not align above the peg")
        if not self._goto(target/1000).reached:
            raise ValueError("grasp position not reached")
        stationary("open")
        self.closing = self.sync()
        self.prior = hand_offset(self.closing, np.r_[top[:2], support])
        grip = self._gripper("close")
        stationary("closed")
        result = dict(holding=grip.holding, hand=grip.hand_raw, width_m=grip.width_m,
                      visual_lift=dict(confirmed=False, status="not_held"), force_delta=None)
        if not grip.holding:
            self.closing = self.prior = None
            if signal:
                result["force_delta"] = signal.summary()
            return dict(result, status="empty_close")
        goal = self._tcp().copy()
        goal[2, 3] += lift/1000
        moved = self.move(goal, observe=(lambda row: signal.record("rising", row)) if signal else None)
        stationary("settled")
        lifted = self.sync()
        if signal:
            result["force_delta"] = signal.summary()
        result.update(holding=lifted["holding"], lifted_hand=lifted["hand"], reached=moved.reached)
        if not lifted["holding"]:
            return dict(result, status="lost_grasp")
        tip = self._estimate_tip()
        visual = verify_visual_lift(self.closing, lifted, top, support, tip,
                                    frames=self.cameras.frames, lifted_at=lifted["time_s"])
        return dict(result, status=visual["status"], visual_lift=visual, tip=tip)

    def _estimate_tip(self, *, peg=None, prior=None):
        state = self.sync()
        if peg is None:
            peg = self.geometry.get("peg")
        if prior is None:
            prior = self.prior
        if not peg or prior is None or not state["holding"]:
            raise ValueError("estimate_tip needs a measured peg held after grasp")
        previous = getattr(self.cameras, "seq", None)
        require_capture(self.cameras)
        exposure = getattr(self.cameras, "capture_info", None)
        if exposure is not None:
            if self.cameras.seq == previous or exposure["seq"] != self.cameras.seq:
                raise ValueError("fresh_exposure_required")
            jaw = exposure["jaw_at_wrist_exposure"]
            prior = jaw[:3, 3] * 1000 + jaw[:3, :3] @ prior
        else:
            prior = base_point(state, prior)
        length = None if peg.get("prior_origin") == "cap" else peg.get("peg_length_mm")
        views, rejected = {}, {}
        for role, frame in self.cameras.frames.items():
            try:
                views[role] = asdict(fit_shaft(frame, prior, length, peg["radius_mm"]))
            except ValueError as exc:
                rejected[role] = str(exc)
        report = dict(views=views, rejected=rejected, prior_mm=prior, tip_mm=None, hand_to_tip_mm=None)
        if exposure is not None:
            report["observation_seq"] = self.cameras.seq
        tips = [v["tip_mm"] for v in views.values() if v.get("tip_mm") is not None]
        if tips:
            tip = np.mean(tips, axis=0)
            lever = jaw[:3, :3].T @ (tip - jaw[:3, 3] * 1000) if exposure is not None else hand_offset(state, tip)
            report.update(tip_mm=tip, hand_to_tip_mm=lever)
            if len(tips) == 2:
                report["difference_mm"] = float(np.linalg.norm(np.subtract(*tips)))
        return report

    def _set_tip(self, hand_to_tip_mm):
        self.sync()
        if not self.holding:
            raise ValueError("set_tip requires held-object feedback from the gripper")
        offset = array(hand_to_tip_mm, (3,)).copy()
        self.port.region = None
        if self.port.m.get("motion_profile") != "insertion":
            self.port.region = region_for(self.geometry.get("hole"), self.geometry.get("peg"), self.tolerance)
        self.port.offset = offset
        self.port.reference = self.port.tare_info = None
        return self._state()
