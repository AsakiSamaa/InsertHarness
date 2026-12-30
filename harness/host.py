"""Flat one-arm Fast-RUA host. All device state stays on this side of the kernel."""
from __future__ import annotations

import time

import numpy as np
from src.common.safety import SafetyError
from src.control.primitives import MotionStop
from src.drivers.native_sdk import TelemetryError
from src.control.unload import UnloadStop
from scipy.spatial.transform import Rotation

from harness.core import results as R
from harness.core.armhost import ARM_CALLS, ArmHost, axis_of, camera_checker, number, opening_of, point_of, vector_of
from harness.core.pose import angles_of, rotation_of
from harness.kernel.host import CallFailed, Stop
from harness.core import robot_results as RR
from tools.vision.rgbd import DepthScene
from src.drivers.cameras import ROLES, Segmenter
from src.control.controller import MotionDisabled
from skills.pickup import Pickup
from src.safety.table_guard import region_for
from src.vision.capture import ObservationUnavailable, require_capture
from skills.tcp import Contact
from src.planning.tcp_path import path, waypoints


class JakaHost(Pickup, Contact, ArmHost):
    public = ARM_CALLS + ("complete_depth", "grasp", "estimate_tip", "set_tip", "read_wrench",
                          "reference_wrench", "move_until_contact", "guarded_insert", "verify_bottom",
                          "measure_insert_depth", "verify")
    cams = ("over_shoulder", "wrist")
    aliases = {"external": "over_shoulder", "head": "over_shoulder", "hand": "wrist"}
    writes = {"goto", "arc", "move_path", "gripper", "home", "grasp", "move_until_contact", "guarded_insert",
              "verify_bottom", "unload_contact"}
    camera_reads = {"look", "image", "depth", "camera", "find", "measure", "to_world", "to_pixel",
                    "complete_depth", "estimate_tip", "measure_insert_depth", "verify"}

    def __init__(self, port, cameras, instruction, sam_url, attach, *, task="peg_in_hole"):
        self.port, self.cameras = port, cameras
        self.step_s = port.dt
        self.hosted_turn = None
        self.finger_stroke_m = port.m["stroke_m"]
        self.geometry = {}
        self.closing = self.prior = self.insertion = self.insert_geometry = self.depth_report = None
        self.tolerance = port.cfg["job"]["max_view_disagreement_mm"]
        initial = self.sync()
        scene = DepthScene(sam_url, cams=list(self.cams), check_cam=camera_checker(self.cams, self.aliases),
                           client=Segmenter(sam_url, cameras.vision), log=port.rec.event)
        opened = dict(start=self.proprio, level=1 - 2*self.grip_goal,
                      facts=dict(instruction=instruction, task=task))
        super().__init__(port, opened, scene=scene, log=port.rec.event, attach=attach)
        self.asked = angles_of(self.start_tcp[:3, :3])
        self.holding = initial["holding"]

    def check_preserve_grasp(self, name, params):
        if self.port.keep_held and (name in ("home", "grasp", "gripper") or
                                    (name in ("goto", "arc") and params.get("grip") is not None)):
            raise CallFailed("NotExecuted", "Keep the current grip. No home, release, regrasp or combined grip command.")

    def dispatch(self, name, args, kwargs):
        try:
            self.check_preserve_grasp(name, kwargs)
            preview = name in ("goto", "arc", "move_path") and kwargs.get("dry_run") is True
            if name in self.writes and not preview:
                if self.hosted_turn == self.port.turn:
                    raise MotionDisabled("Hosted-tool turn. Reobserve and preview locally, then act in a new turn.")
                self.port.require_motion()
            if name == "unload_contact":
                value = self._unload_contact(*args, **kwargs)
            elif name == "move_path":
                # Internal plan objective, never a public command on the legacy robot proxy.
                if not preview and getattr(self, "motion_watch", None) is None:
                    raise MotionDisabled("Use the active four-point plan runner with motion monitoring")
                value = self._move_path(*args, **kwargs)
            else:
                value = super().dispatch(name, args, kwargs)
            if name in self.writes or name not in ARM_CALLS:
                self.log(dict(kind="jaka", method=name, step=self.port.step, cell=self.port.cell,
                              result=value if isinstance(value, dict) else str(value)))
            return value
        except MotionDisabled as exc:
            raise CallFailed("NotExecuted", str(exc)) from None
        except (ObservationUnavailable, UnloadStop, SafetyError, TelemetryError):
            raise
        except (ValueError, RuntimeError, KeyError, OSError) as exc:
            # Unload preflight can lose feedback before the supervised segment latches a fault.
            if isinstance(exc, MotionStop) and (name in self.camera_reads or name in ("read_wrench", "unload_contact")):
                raise
            if isinstance(exc, OSError) and name in self.writes | {"read_wrench", "reference_wrench"}:
                raise MotionStop(str(exc)) from exc
            if self.port.stopped or self.port.fault:
                raise Stop(self.port.over_reason()) from exc
            raise CallFailed("RobotError", str(exc)) from None

    def sync(self):
        try:
            s = self.port.read()
        except OSError as exc:
            raise MotionStop(str(exc)) from exc
        opened, closed = self.port.m["hand_raw"]
        self.holding = s["holding"]
        hand = s["hand"]
        if hand.get("driver") == "dm_tac_g":
            self.grip_goal = hand["requested_opening_permille"] / 1000
            width = self.finger_stroke_m * hand["opening_permille"] / 1000
        else:
            # A stopped HAND-E can echo the measured byte instead of an endpoint request.
            goal = s["requested_position_raw"] if hand["gGTO"] else s["position_raw"]
            self.grip_goal = float(np.clip((closed - goal) / (closed-opened), 0, 1))
            width = self.finger_stroke_m * np.clip((closed - s["position_raw"]) / (closed-opened), 0, 1)
        self.proprio = dict(tcp=self.port.tcp(), width=float(width))
        self.grasp_width = width if self.holding else None
        return s

    def _state(self):
        s = self.sync()
        result = super()._state()
        result.hand_raw = s["hand"]
        result.q_rad = s["qpos_rad"]
        result.hand_to_tip_mm = self.port.offset
        result.time_s = s["time_s"]
        return result

    def views(self, cams=None):
        cache = self.cameras.cache
        if (not cache or cache[self.cams[0]].step != self.port.step
                or getattr(self.cameras, "last_warning", None) is not None):
            return require_capture(self.cameras)
        return cache

    def _look(self, cams="all", **kwargs):
        require_capture(self.cameras)
        return super()._look(cams, **kwargs)

    def _complete_depth(self, cam):
        self.views()
        return self.cameras.complete(self.check_cam(cam))

    def _find(self, cam, text=None, *, at=None, points=None, labels=None, box=None, method="auto"):
        if box is None:
            if method not in ("auto", "sam", "sam3"):
                raise ValueError("supply an XYXY box for this method")
            return super()._find(cam, text, at=at, points=points, labels=labels)
        self.views()
        boxes = ({self.check_cam(k): v for k, v in box.items()} if isinstance(box, dict)
                 else {self.check_cam(cam): box})
        return self.cameras.locate(self.scene, text or "object", boxes, method)

    def _measure(self, target, *, cams="auto", method="auto", boxes=None):
        masks = [target] if isinstance(target, RR.Mask) else target
        given = isinstance(masks, (list, tuple)) and masks and all(isinstance(m, RR.Mask) for m in masks)
        report = None
        if given:
            masks = RR.MaskList(self.scene.known(m)[0] for m in masks)
            label = masks[0].label
            if method == "auto" and boxes is None and hasattr(masks[0], "report"):
                report = masks[0].report
                if any(getattr(m, "report", None) is not report for m in masks[1:]):
                    method = report["method"]
                    report = None
            if method != "auto" and boxes is None:
                self.views()
                if any(m.frame_id != self.cameras.cache[m.cam].frame_id for m in masks):
                    raise ValueError("refresh the boxes for the current pair")
                boxes = {m.cam: m.prompt.get("box", m.box) for m in masks}
        else:
            label = target.label if isinstance(target, RR.Thing) else target
        if boxes is not None:
            cam = cams if isinstance(cams, str) else cams[0]
            masks = self._find(cam, label, method=method, box=boxes)
            report = masks.report
        if report is None:
            if method not in ("auto", "sam", "sam3"):
                raise ValueError("supply boxes or Masks for the requested method")
            return super()._measure(target, cams=cams)
        if masks:
            thing = self.scene.measure(masks, cams=cams)
        else:
            thing = RR.Thing(0, label, False)
        thing.report = report
        thing.overlays = getattr(masks, "overlays", {ROLES[m.cam]: m.overlay for m in masks
                                                     if hasattr(m, "overlay")})
        thing.warning = ", ".join(report["issues"]) or None
        thing.err_mm = report.get("difference_mm")
        if "center_mm" in report:
            center = np.asarray(report["center_mm"]) / 1000
            thing.found, thing.center_xyz, thing.top = True, tuple(center), float(center[2])
            thing.why_missing = None
            thing.masks = {m.cam: m for m in masks}
            thing.views = list(thing.masks)
            if "radius_mm" in report:
                d = report["radius_mm"] / 500
                thing.size = (d, d, report.get("peg_length_mm", 0.) / 1000)
                thing.round = True
                if label in ("peg", "hole"):
                    self.geometry[label] = report
                    self.port.reference = self.port.tare_info = None
        return thing

    def _goto(self, xyz=None, *, by=None, pitch=None, yaw=None, roll=None, grip=None, speed=None,
              dry_run=False):
        self.sync()
        goal = self._tcp().copy()
        if xyz is not None:
            goal[:3, 3] = point_of(xyz)
        if by is not None:
            goal[:3, 3] += vector_of(by, "by")
        rotating = any(v is not None for v in (pitch, yaw, roll))
        if rotating:
            values = number(pitch, "pitch"), number(yaw, "yaw"), number(roll, "roll")
            goal[:3, :3] = rotation_of(*(a if v is None else v for a, v in zip(self.asked, values)))
        action = "rotate" if rotating and xyz is None and by is None else "goto"
        return self.move(goal, speed=speed, grip=grip, dry_run=dry_run, action=action)

    def _arc(self, center, angle, *, axis=(0., 0., 1.), grip=None, speed=None, dry_run=False):
        self.sync()
        c, a = point_of(center), number(angle, "angle")
        if abs(a) > self.port.m["max_turn_deg"]:
            raise ValueError("arc angle exceeds the single-step limit")
        r = Rotation.from_rotvec(a * axis_of(axis), degrees=True).as_matrix()
        goal = self._tcp().copy()
        goal[:3, 3] = c + r @ (goal[:3, 3] - c)
        goal[:3, :3] = r @ goal[:3, :3]
        return self.move(goal, center=c, speed=speed, grip=grip, dry_run=dry_run, action="arc")

    def _move_path(self, *, via_1, via_2, target, dry_run=False):
        # MotionWatch sampled the live TCP before this call.
        tcp = self._tcp().copy()
        poses = waypoints(tcp, via_1, via_2, target)
        return self.move(poses[-1], via=poses[:-1], dry_run=dry_run, action="move_path")

    def move(self, goal, *, center=None, speed=None, grip=None, dry_run=False, home=False, observe=None,
             via=(), action="goto"):
        p = self.port
        before = p.step
        if type(dry_run) is not bool:
            raise ValueError("dry_run must be a bool")
        if not dry_run:
            p.require_motion()
        if grip is not None and (p.offset is not None or p.resumed_hold):
            raise ValueError("use a separate gripper call to release a held TCP")
        opening = None if grip is None else self.opening(grip)
        previous_region = p.region
        try:
            if p.offset is not None:
                # At the insertion station only contact primitives use a measured aperture.
                if p.m.get("motion_profile") == "insertion":
                    p.region = None
                else:
                    p.region = region_for(self.geometry.get("hole"), self.geometry.get("peg"), self.tolerance)
            plan, lifting = path(p, self._tcp(), goal, number(speed, "speed"), center=center,
                                 home=home, via=via, action=action)
        except (MotionStop, ValueError) as exc:
            p.region = previous_region
            if not dry_run:
                raise CallFailed("NotExecuted", str(exc)) from None
            return self.result(goal, before, True, str(exc))
        if dry_run:
            p.region = previous_region
        else:
            if opening is not None:
                self._gripper(opening)
            watch = getattr(self, "motion_watch", None)
            p.follow(plan, lifting, observe if observe is not None else watch)
            self.sync()
            if watch is not None and watch.event:
                self.asked = angles_of(self._tcp()[:3, :3])
                return self.result(goal, before, False, "paused: " + watch.event["cause"])
            self.asked = angles_of(goal[:3, :3])
        return self.result(goal, before, dry_run)

    def result(self, goal, before, dry, why=""):
        return R.Move.from_poses(goal, self._tcp(), steps=self.port.step - before, steps_left=self._left(),
                                 dry_run=dry, why=why)

    def _home(self):
        self.sync()
        if self.holding or self.port.offset is not None:
            raise ValueError("release the part and clear the path before home")
        moved = self.move(self.start_tcp, home=True)
        return R.Homing(*self.home_offset(), steps=moved.steps, blocked=not moved.reached,
                        steps_left=self._left())

    @staticmethod
    def opening(opening):
        value = opening_of(opening)
        if value not in (0., 1.):
            raise ValueError("gripper accepts open or close endpoints")
        return value

    def _gripper(self, opening):
        opening = self.opening(opening)
        before = self.port.step
        s = self.port.grip(opening)
        if opening:
            self.closing = self.prior = None
        self.sync()
        result = R.Grip(self._width() / self.finger_stroke_m, self._width(), self.holding, opening,
                        steps=self.port.step - before, steps_left=self._left())
        result.hand_raw = s["hand"]
        return result

    def _wait(self, n):
        if type(n) is not int or not 1 <= n <= min(400, self._left()):
            raise ValueError("wait requires 1 to 400 remaining steps")
        for _ in range(n):
            time.sleep(self.step_s)
            self.sync()
            self.port.wait_steps += 1
        return R.Waited(n, self.step_s, self._left())
