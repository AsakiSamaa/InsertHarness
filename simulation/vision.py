"""Sensor-only observations for the MuJoCo backends.

The port's TCP is the raw pinch centre (FINEST) or fixed tip (JAKA).
Only an explicit set_tcp installs a measured tip after startup.
"""

from __future__ import annotations

import time
from dataclasses import replace

import numpy as np

from harness.observation_store import Archive, Observation
from harness.runtime.records import _plain
from tools.contact.structured_feedback import alignment
from tools.vision.measurements import MeasurementTools
from tools.vision.scene_geometry import CAM
from tools.vision.shape_fit import measure_scene
from tools.vision.vision_evidence import check_frames, coarse_detect, measure_feature, render

from .port import PICK_ENGINES


def _labels(frames, center_mm):
    """Mark a projected point only. A fitted centre is not a measured bounding box."""
    boxes = {}
    for role, frame in frames.items():
        pose = frame["T_world_camera"]
        ray = pose[:3, :3].T @ (np.asarray(center_mm) * 0.001 - pose[:3, 3])
        if ray[2] <= 0:
            continue
        u, v = np.rint((frame["K"] @ ray)[:2] / ray[2]).astype(int)
        h, w = frame["rgb"].shape[:2]
        if 0 <= u < w and 0 <= v < h:
            boxes[role] = [int(u), int(v), int(u + 1), int(v + 1)]
    return boxes


def _orange(frame):
    """Positive orange chroma in the JAKA renderer, independent of position."""
    r, g, b = frame["rgb"].astype(np.int16).transpose(2, 0, 1)
    color = np.minimum(r - g, g - b)
    return (color > 0.5 * np.maximum(color.max(), b)) & frame["valid_mask"]


def _pick_cap(frames):
    """Find the orange cylinder's upper face in registered RGB-D before closing.

    Estimate the upper plane from the brightest orange returns, using the
    optical pixel footprint for the crop. The real circle and support fitters
    then measure the object. No nominal position, radius or length is supplied.
    """
    boxes = {}
    for role, frame in frames.items():
        y, x = np.nonzero(_orange(frame))
        if not len(x):
            continue
        pose, K = frame["T_world_camera"], frame["K"]
        depth = frame["measured_depth_m"][y, x] * 1000
        z = pose[2, 3] * 1000 + depth * (np.c_[x, y, np.ones(len(x))] @ np.linalg.solve(K.T, pose[2, :3]))
        level = np.median(z[z >= np.percentile(z, 95)])
        upper = np.abs(z - level) <= np.median(depth) / K[0, 0]
        if upper.any():
            a, b = x[upper], y[upper]
            boxes[role] = [int(a.min()), int(b.min()), int(a.max()) + 1, int(b.max()) + 1]
    if not boxes:
        return None
    report = measure_feature(frames, dict(target="peg", boxes=boxes), "top_face_and_support")
    return dict(target="peg", boxes=boxes, confidence={"xy_difference_mm": report.get("xy_difference_mm")},
                **{k: report.get(k) for k in ("source", "center_mm", "radius_mm", "support_z_mm", "peg_length_mm")})


class SimVision(MeasurementTools):
    def __init__(self, port, store: Archive):
        super().__init__(store)
        self.port = port
        self.calibration = dict(engine=port.engine, task_id=store.task_id)
        self.grasp_number = 0
        self.pick = port.engine in PICK_ENGINES
        self.holding = bool(self.session.controller.holding)
        self._closing_jaw = None
        self.tip_offset_mm = np.zeros(3) if port.engine == "jaka" else None
        self.contact = lambda: {"issues": ["no_completed_contact_observation"]}

    @property
    def contact_frame(self):
        return bool(getattr(self.session, "possible_contact", False) or self.history_ref)

    def tcp_key(self):
        offset = self.session.controller.offset
        grasp_id = f"{self.store.task_id}-g{self.grasp_number}" if self.holding else None
        return grasp_id, None if offset is None else tuple(np.asarray(offset).ravel())

    def active_tcp(self):
        grasp_id, offset = self.tcp_key()
        return dict(origin="peg_tip" if offset is not None or self.port.engine == "jaka" else "jaw_center",
                    hand_to_tip_mm=offset, grasp_id=grasp_id, obs_id=(self.grasp or {}).get("obs_id"),
                    measurement_id=(self.grasp or {}).get("candidate_id"))

    def reconcile(self):
        row = self.port.read()
        if self.holding and not self.session.controller.holding:
            self.invalidate("peg", "grip_changed")
        self.holding = bool(self.session.controller.holding)
        hand = (dict(source="jaw_position", gap_mm=self.port.jaw_gap_mm()) if self.pick
                else dict(source="fixed_attachment"))
        return dict(time_s=row["time_s"], holding=self.holding, hand=hand)

    def after_gripper(self, closing):
        """Record the closing pose even if the cap has not yet been selected."""
        if self.holding and not self.session.controller.holding:
            self._remember_release(self.port.tcp())
        elif self.session.controller.holding:
            self._released_visual = None
        self.reconcile()
        self.forget_tips()
        self.grasp_number += 1
        self.grasp = self.tip_offset_mm = self._closing_jaw = None
        if not self.holding:
            return
        peg = self.active.pop("peg", {})
        self._closing_jaw = self.port.tcp().copy()
        self.grasp = dict(grasp_id=self.tcp_key()[0], peg_id=peg.get("id"),
                          before_close=self.store.latest.id if self.store.latest else None,
                          axis=None, hand_to_tip_mm=None, source="preclose_cap")

    def invalidate(self, kind, why):
        self.active.pop(kind, None)
        if kind == "peg":
            self.forget_tips()
            self.grasp = self.tip_offset_mm = self._closing_jaw = None
            self.session.controller.set_offset(None)
        self._retire_contact()
        self.store.bump(why)

    def _pick_fit(self, obs, jaw, peg):
        from src.vision.inhand import HeldViewMissing, estimate_held

        fit = dict(source="fit_shaft", hand_to_tip_mm=None, axis=None, obs_id=obs.id)
        if self._closing_jaw is None or not peg or peg.get("center_mm") is None or not peg.get("radius_mm"):
            return dict(fit, issues=["no_held_cap_measurement"])
        closing = self._closing_jaw
        cap = closing[:3, :3].T @ (np.asarray(peg["center_mm"]) - closing[:3, 3] * 1000)
        up = closing[:3, :3].T[:, 2]
        length = peg.get("peg_length_mm")
        prior = cap if length is None else cap - length * up
        prior_mm = jaw[:3, 3] * 1000 + jaw[:3, :3] @ prior
        # Exclude the fingers from the wall fit. Keep background returns below
        # the expected lower edge so the real endpoint test can inspect them.
        frames = {}
        for role, f in obs.frames.items():
            pose = f["T_world_camera"]
            ray = pose[2, :3] @ np.linalg.inv(f["K"])
            d = f["measured_depth_m"]
            v, u = np.ogrid[:d.shape[0], :d.shape[1]]
            z = 1000 * (pose[2, 3] + d * (ray[0] * u + ray[1] * v + ray[2]))
            mask = _orange(f)
            if length is not None:
                mask |= z < prior_mm[2]
            frames[role] = dict(f, measured_depth_m=np.where(mask, d, 0))
        try:
            best, views, rejected = estimate_held(frames, prior_mm, length, peg["radius_mm"])
        except HeldViewMissing as exc:
            return dict(fit, issues=[str(exc)])
        fit.update(peg_id=peg["id"], hand_to_tip_mm=jaw[:3, :3].T @ (best.tip_mm - jaw[:3, 3] * 1000),
                   axis=jaw[:3, :3].T @ best.axis_down, views=list(views), rejected=rejected,
                   radial_rms_mm=best.radial_rms_mm, end_spread_mm=best.end_spread_mm)
        return fit

    def capture(self):
        """Archive a new exposure. Stationary renders can share a physics timestamp."""
        start = time.monotonic()
        store = self.store
        self.reconcile()
        try:
            frames = self.port.observe()
            jaw = self.port.tcp()
            for f in frames.values():
                z = f["depth_mm"] / 1000.0
                f.update(depth_m=z, measured_depth_m=z, valid_mask=np.isfinite(z) & (z > 0))
            check_frames(frames)
            serial = store.serial + 1
            key = f"{store.task_id}-o{serial}"
            files = {}
            for role, frame in frames.items():
                files[role] = f"observations/{key}-{role}.npz"
                np.savez(store.rec.dir / files[role], **{k: v for k, v in frame.items() if k not in ("depth_mm", "depth_m")})
                for value in frame.values():
                    if isinstance(value, np.ndarray):
                        value.flags.writeable = False
            meta = dict(
                obs_id=key, seq=serial, files=files, holding=self.holding, jaw_at_wrist_exposure=jaw,
                calibration=self.calibration.copy(),
                tcp_at_exposure_mm=self.session.controller.tcp()[:3, 3] * 1000,
                time_s=frames["wrist"]["time_s"], seconds=time.monotonic() - start,
            )
            obs = Observation(meta, frames)
            # Fit against synchronous telemetry now. Historical reads never sample a new pose.
            if self.port.engine == "finest":
                t0 = time.monotonic()
                obs.measurements["shape"] = measure_scene(self.port, frames)
                store.stats.fitting_s += time.monotonic() - t0
            store.rec.write_json(f"observations/{key}.json", meta)
        except Exception as exc:
            self.capture_error = str(exc)[:180]
            raise
        self.capture_error = None
        store.serial, store.latest = serial, obs
        store.observations[key] = replace(obs, frames={})
        store.stats.pairs += 1
        store.stats.capture_s += meta["seconds"]
        store.rec.event(dict(kind="vision_capture", obs_id=key, seconds=meta["seconds"]))
        return obs

    def _fit(self, obs):
        jaw = obs.meta["jaw_at_wrist_exposure"]
        if self.port.engine == "jaka":
            return dict(source="fixed_tip_tcp", hand_to_tip_mm=[0., 0., 0.], axis=[0., 0., 1.], obs_id=obs.id)
        shape = obs.measurements["shape"]
        held, tip = shape["held"], shape["tip"]
        # shape_fit.lever_mm uses the *reference attitude*, not physical jaw axes.
        lever = jaw[:3, :3].T @ (tip["tip_mm"] - jaw[:3, 3] * 1000) if tip else None
        axis = -jaw[:3, :3].T @ held["axis"] if held else None  # cap -> tip
        return dict(source="wrist_rgbd", hand_to_tip_mm=lever, axis=axis, obs_id=obs.id,
                    tip_support=(tip or {}).get("support"))

    def _tip_observation(self, peg_id):
        if not self.holding:
            raise ValueError("no_current_grasp")
        peg_id = peg_id or (self.grasp or {}).get("peg_id") or self.active.get("peg", {}).get("id")
        before_close = (self.grasp or {}).get("before_close")
        before = self.store.observations.get(before_close)
        if self.pick and not peg_id and before:
            candidates = [i for i, obj in before.objects.items() if obj["target"] == "peg"]
            if len(candidates) != 1:
                raise ValueError("select_peg_from_before_close")
            peg_id = candidates[0]
        peg = None
        if peg_id:
            source = self.store.observations.get(peg_id.rsplit("-", 1)[0])
            peg = source.objects.get(peg_id) if source else None
            if not peg or peg["target"] != "peg" or source.meta["calibration"] != self.calibration:
                raise ValueError("unknown_grasp")
            if self.pick and (not before or source.meta["holding"] or source.meta["seq"] > before.meta["seq"]):
                raise ValueError("select_peg_from_before_close")
        grasp_id = self.tcp_key()[0]
        obs = self._shared_or_capture()
        if not self.holding or self.tcp_key()[0] != grasp_id:
            raise ValueError("unbound_tip_observation")
        if self.pick:
            fit = self._pick_fit(obs, obs.meta["jaw_at_wrist_exposure"], peg)
            fit["before_close"] = before_close
        else:
            fit = self._fit(obs)
        fit.update(grasp_id=grasp_id, peg_id=peg_id, frame="jaw")
        return fit, {}

    def _install_tip(self, candidate, rid, changed):
        self.tip_offset_mm = np.asarray(candidate.fit["hand_to_tip_mm"], dtype=float).copy()
        if changed:
            self.session.controller.set_offset(self.tip_offset_mm)
            self.session.controller.reference = self.session.controller.tare_info = None
        self.grasp = dict(candidate.fit, candidate_id=rid)

    def _remember_hole(self, result):
        data = result["data"]
        hole = self.active.get("hole")
        if hole and hole["id"] != data["id"]:
            if self.contact_frame:
                self.archive_alignment()
            self.invalidate("hole", "deselected_hole")
        self.active["hole"] = dict(data, result_id=result["result_id"])
        self.session.host.geometry["hole"] = self.active["hole"]
        self.session.host.mouth_mm = np.asarray(data["center_mm"], dtype=float)
        self.store.bump("measured_hole")

    def detect(self, obs):
        if obs.detection:
            return
        start = time.monotonic()
        items, issues = [], []
        if self.port.engine == "finest":
            shape = obs.measurements["shape"]
            issues.extend(f"{k}: {v}" for k, v in shape["issues"].items())
            if shape["socket"]:
                items.append(dict(target="hole", source="wrist_rgbd", **shape["socket"]))
            if shape["held"]:
                held = shape["held"]
                items.append(dict(target="peg", source="wrist_rgbd", center_mm=held["cap_mm"],
                                  span_mm=held["span_mm"], yaw_deg=held["yaw_deg"]))
        else:
            if self.pick and not obs.meta["holding"]:
                cap = _pick_cap(obs.frames)
                if cap is not None:
                    items.append(cap)
            # The real RGB-D circle detector ranks the dark bore and any other
            # round features. Preserve its other candidates for inspection by id.
            for candidate in coarse_detect(obs.frames, ("hole",)):
                items.append(dict(target="hole", source=candidate["source"], center_mm=candidate["center_mm"],
                                  confidence={"contour_score": candidate["score"]}, boxes=candidate["boxes"]))
        for index, item in enumerate(items, 1):
            item.update(id=f"{obs.id}-{item['target'][0]}{index}", obs_id=obs.id)
            if "boxes" not in item:
                item["boxes"] = _labels(obs.frames, item["center_mm"])
            obs.objects[item["id"]] = item
        if not items:
            issues.append("target_not_found")
        elapsed = time.monotonic() - start
        self.store.stats.detection_s += elapsed
        data = dict(obs_id=obs.id, candidates=items, shape=obs.measurements.get("shape"))
        obs.detection.update(self.store.put("locate", "partial" if issues else "ok", data, issues, seconds=elapsed))
        if obs is self.store.latest:
            if self.grasp is None and self.port.engine == "jaka":
                # The fixed-tool backend's hardware TCP is already the tip.
                self.grasp = dict(self._fit(obs), grasp_id=self.tcp_key()[0], frame="jaw")
            self.store.bump("observation")

    @staticmethod
    def _rim(obs, item):
        if "radius_mm" in item:
            return
        report = measure_feature(obs.frames, dict(item), "rim")
        if report.get("center_mm") is not None:
            item.update({k: report.get(k) for k in ("center_mm", "source", "radius_mm")})
            item["confidence"]["xy_difference_mm"] = report.get("xy_difference_mm")

    def _alignment(self):
        return alignment(self.port.tcp(), self.grasp, self.current_hole)

    def _current(self, obs):
        return (obs is self.store.latest and not self.capture_error and obs.meta["calibration"] == self.calibration
                and obs.meta["time_s"] == self.port.read()["time_s"])

    def state(self):
        obs = self.store.latest
        datum = self.active_datum()
        items = list(obs.objects.values()) if obs else []
        hand = self.reconcile()["hand"]
        return _plain(dict(
            phase="contact_possible" if self.contact_frame else "held" if self.holding else "before_grasp", obs_id=obs.id if obs else None,
            frame="base mm", camera_roles=CAM, gripper=dict(holding=self.holding, **hand),
            holding_at_capture=obs.meta["holding"] if obs else None, capture_error=self.capture_error,
            observation_current=bool(obs and self._current(obs)),
            tcp_at_exposure_mm=obs.meta["tcp_at_exposure_mm"] if obs else None,
            objects=items[:8], counts={kind: sum(x["target"] == kind for x in items) for kind in ("hole", "peg")},
            detection_result=obs.detection.get("result_id") if obs else None,
            measurements=self.active, grasp=self.grasp, active_tcp=self.active_tcp(),
            latest_tip_id=self.latest_tip_id, hole_measurement_failed=self.hole_measurement_failed,
            latest_hole_id=self.latest_hole_id, latest_datum_id=self.latest_datum_id, active_datum=datum,
            shape=obs.measurements.get("shape") if obs else None,
            last_verification_id=(self.verification or {}).get("result_id"), alignment=self._alignment(),
            depths=dict(target_insert_depth_mm=self.target_depth,
                        rim_datum_z_mm=datum["rim_z_mm"] if datum else None),
            history_ref=self.history_ref,
            previous_alignment_id=self.previous_alignment_id,
        ))

    def _lookup(self, skill, args, issues):
        default = args["id"].rsplit("-", 1)[0] if "id" in args else (
            self.store.latest.id if self.store.latest else None)
        obs = self.store.get(args.get("obs_id", default))
        self.detect(obs)
        if "camera" in args:
            role = "external" if args["camera"] == "over_shoulder" else "wrist"
            frame = obs.frames[role]
            if skill == "inspect":
                visible = [key for key, obj in obs.objects.items() if role in obj["boxes"]]
                ids = args.get("ids", visible[:8])
                if not set(ids) <= set(visible):
                    raise ValueError("object_not_in_view")
                labels = [(key, obs.objects[key]["boxes"][role]) for key in ids]
                rgb, area = render(frame, labels, crop="ids" in args)
                data = dict(obs_id=obs.id, camera=args["camera"], ids=ids, full_xyxy=area, scale=1,
                            label_to_id={i.rsplit("-", 1)[-1]: i for i in ids}, full_wh=list(frame["rgb"].shape[1::-1]))
                self.attachment = (rgb, data)
                return data
            u, v = args["pixel_xy"]
            z = frame["measured_depth_m"]
            if not (0 <= u < z.shape[1] and 0 <= v < z.shape[0]):
                raise ValueError("pixel_out_of_bounds")
            xyz = None
            if z[v, u] > 0 and np.isfinite(z[v, u]):
                ray = np.linalg.solve(frame["K"], [u, v, 1])
                xyz = (frame["T_world_camera"] @ np.r_[ray * z[v, u], 1])[:3] * 1000
            else:
                issues.append("missing_raw_depth")
            return dict(args, obs_id=obs.id, frame="base", source="raw", valid=xyz is not None, xyz_mm=xyz)
        kind = args.get("target", "peg" if args.get("feature", "").startswith(("top", "support")) else "hole")
        if "id" in args:
            matches = [obs.objects[args["id"]]] if args["id"] in obs.objects else []
        else:
            matches = [obj for obj in obs.objects.values() if obj["target"] == kind]
        if len(matches) != 1:
            issues.append("target_ambiguous" if matches else "target_not_found")
            return dict(obs_id=obs.id, target=kind, count=len(matches),
                        candidate_ids=[item["id"] for item in matches[:8]])
        obj = matches[0]
        kind = obj["target"]
        feature = args.get("feature", "rim" if kind == "hole" else "top_face")
        if args.get("target", kind) != kind or (kind == "hole") != (feature in ("rim", "depth")):
            raise ValueError("category_feature_conflict")
        if self.port.engine != "finest" and kind == "hole":
            self._rim(obs, obj)
            if not obj.get("radius_mm"):
                issues.append("rim_unobserved")
                return dict(obs_id=obs.id, target=kind, id=obj["id"], feature=feature)
        current = self._current(obs)
        data = dict(obj, historical=not current, feature=feature)
        if feature == "depth":
            if obj.get("radius_mm") and obj.get("center_mm") is not None:
                from src.vision.hole_depth import visible_depth
                depth = visible_depth(obs.frames, obj["center_mm"], obj["radius_mm"])
                data.update(hole_depth_mm=depth["depth_mm"], bottom_confirmed=None, source=depth["source"])
            if data.get("hole_depth_mm") is None:
                issues.append("no_visible_interior")
        if "support" in feature and obj.get("support_z_mm") is None:
            issues.append("support_unobserved")
        if obj.get("center_mm") is None:
            issues.append("center_unobserved")
        elif kind == "peg" and current and not issues and not self.contact_frame and self.active.get(kind) is not obj:
            self.active[kind] = obj
            self.store.bump("selected_" + kind)
        return data

    def _query(self, skill, args):
        start = time.monotonic()
        issues = []
        if skill == "locate" and not args:
            obs = self._shared_or_capture()
            self.detect(obs)
            return obs.detection
        if skill == "inspect" and "result_id" in args:
            data = self.store.read(args["result_id"], args["fields"])
        elif skill in ("inspect", "locate"):
            data = self._lookup(skill, args, issues)
        elif skill == "get_contact_response":
            data = self.contact()
            issues.extend(data.get("issues") or [])
            if data.get("status") == "unavailable":
                issues.append(data.get("reason", "unavailable"))
        elif skill == "check_alignment":
            self.reconcile()
            visual = self._verify_evidence()
            data = self._alignment()
            issues.extend(data["issues"])
            data.update(active_tcp=self.active_tcp(), previous_alignment_id=self.previous_alignment_id,
                        holding=self.holding, history_ref=self.history_ref, contact=self.contact(),
                        visual_evidence=visual, visual_depth_mm=visual["visual_depth_mm"],
                        visual_issue=next(iter(visual["issues"]), None), cap_center_mm=visual["cap_center_mm"],
                        confidence=visual["confidence"])
            if getattr(self.session, "verify_bottom_enabled", True):
                data["bottom_check"] = self.session.contact_log.bottom
        else:
            raise ValueError("unknown_read")
        return self.store.put(skill, "partial" if issues else "ok", data, issues, inputs=args,
                              seconds=time.monotonic() - start)
