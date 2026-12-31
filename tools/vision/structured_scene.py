"""Local measurements for the peg task. Motion targets come only from the Agent."""

from __future__ import annotations

import time
from types import SimpleNamespace

import numpy as np
from src.vision.inhand import hand_offset
from src.vision.section_fit import measure_section
from src.vision.capture import ObservationUnavailable

from harness.observation_store import Archive
from tools.vision.measurements import MeasurementTools
from tools.vision.scene_depth import SceneDepth
from tools.vision.scene_geometry import CAM
from tools.contact.structured_feedback import alignment, jaw_pose, shaft_evidence, verification
from tools.vision.vision_evidence import FEATURES, coarse_detect, measure_feature, render


def _candidate(item):
    """Expose both estimates side by side when the center is an average."""
    return dict(
        id=item["id"],
        target=item["target"],
        center_mm=item["center_mm"],
        source=item["source"],
        confidence=dict(
            contour_score=item["score"],
            xy_difference_mm=item["xy_difference_mm"],
            views={
                role: dict(center_mm=v["center_mm"], height_mad_mm=v.get("height_mad_mm"), source=v["source"])
                for role, v in item["views"].items()
            },
        ),
    )


class StructuredScene(MeasurementTools):
    def __init__(self, s, rec):
        self.s, self.h, self.c = s, s.host, s.cameras
        super().__init__(Archive(s, rec))
        self.depth = SceneDepth()
        self.active_tip = self.calibration = None
        self.c.structured_capture = True
        self.c.on_observation = self.store.save_pair
        self.reconcile()
        warning = getattr(self.c, "last_warning", None)
        if warning is not None:
            self.capture_error = warning.reason
        if getattr(self.c, "frames", None) and getattr(self.c, "capture_info", None):
            self.store.save_pair(self.c)
            self.detect(self.store.latest)

    @property
    def contact_frame(self):
        return self.s.possible_contact or self.s.contact_log.state is not None

    def tcp_key(self):
        """Identify the actual motion origin, independent of image quality."""
        offset = self.h.port.offset
        return (self.grasp or {}).get("grasp_id"), None if offset is None else tuple(np.asarray(offset).ravel())

    def active_tcp(self):
        grasp_id, offset = self.tcp_key()
        return dict(origin="peg_tip" if offset is not None else "jaw_center",
                    hand_to_tip_mm=offset, grasp_id=grasp_id, obs_id=(self.active_tip or {}).get("obs_id"),
                    measurement_id=(self.active_tip or {}).get("candidate_id"))

    def clear_tip(self):
        """Retire the lever, its tare and contact data without discarding the physical grip."""
        p = self.h.port
        changed = p.offset is not None or self.s.tip_report is not None
        p.offset = p.region = p.reference = p.tare_info = None
        self.tool = tuple(np.asarray(p.tip).ravel()), None
        self.active_tip = self.s.tip_report = None
        peg = self.h.geometry.get("peg", {})
        if peg.get("length_source") == "grasp_top_to_held_tip":
            peg.pop("length_source")
            peg.pop("peg_length_mm", None)
        if self.grasp:
            self.grasp = {k: self.grasp.get(k) for k in ("grasp_id", "peg_id", "before_close")}
            self.grasp.update(status="unmeasured", axis=None, hand_to_tip_mm=None)
        if changed:
            self._retire_contact()
            self.store.bump("tip_detached")

    def invalidate(self, kind, why):
        self.active.pop(kind, None)
        self.h.geometry.pop(kind, None)
        if kind == "peg":
            self.forget_tips()
            self.clear_tip()
            self.grasp = self.s.tip_report = self.h.prior = self.h.closing = None
        else:
            self.h.depth_report = None
        self._retire_contact()
        self.store.bump(why)

    def reconcile(self):
        row = self.h.sync()
        cal = self.c.vision_calibration()
        tool = (
            tuple(np.asarray(self.h.port.tip).ravel()),
            tuple(np.asarray(self.h.port.offset).ravel()) if self.h.port.offset is not None else None,
        )
        held = bool(row["holding"])
        if self.calibration is not None:
            if cal != self.calibration or tool != self.tool:
                for kind in FEATURES:
                    self.invalidate(kind, "calibration_or_tool_changed")
            elif held != self.holding or (row["hand"].get("dm_grasp") == 3 and self.grasp):
                self.invalidate("peg", "grip_changed")
        self.calibration, self.tool, self.holding = cal, (tool[0], self.tcp_key()[1]), held
        hand = row["hand"]
        self.gripper = dict(
            holding=held,
            open=row.get("open"),
            **{
                k: hand[k]
                for k in ("driver", "dm_init", "dm_grasp", "opening_permille", "position_raw")
                if k in hand
            },
        )
        return row

    def after_gripper(self, closing):
        """Record only the measured jaw pose and the selected observation."""
        row = self.h.sync()
        if self.holding and not row["holding"]:
            self._remember_release(jaw_pose(row))
        elif row["holding"]:
            self._released_visual = None
        self.holding = bool(row["holding"])
        if closing is not None and closing["holding"] and self.holding:
            return
        self.forget_tips()
        self.clear_tip()
        self.grasp = self.s.tip_report = self.h.prior = None
        self.h.closing = closing if self.holding else None
        if self.h.closing is None:
            if "peg" not in self.active:
                self.h.geometry.pop("peg", None)
            return
        selected = self.active.pop("peg", {})
        self.grasp = dict(
            grasp_id=f"{self.store.task_id}-g{self.store.rev}",
            status="unmeasured",
            peg_id=selected.get("id"),
            before_close=self.store.latest.id if self.store.latest else None,
        )

    def prepare_tip(self, peg_id=None):
        """Anchor the shaft search at the pre-close cap. Support is optional."""
        if not self.grasp or not self.holding:
            raise ValueError("no_current_grasp")
        if not self.grasp.get("before_close"):
            raise ValueError("no_preclose_observation")
        peg_id = peg_id or self.grasp.get("peg_id")
        if not peg_id:
            before = self.store.get(self.grasp["before_close"])
            candidates = [k for k, obj in before.objects.items() if obj["target"] == "peg"]
            if len(candidates) != 1:
                raise ValueError("select_peg_from_before_close")
            peg_id = candidates[0]
        if self.h.prior is not None and self.grasp.get("peg_id") == peg_id:
            return self.h.geometry["peg"], self.h.prior
        obs = self.store.get(peg_id.rsplit("-", 1)[0])
        item = obs.objects.get(peg_id)
        if (
            not item
            or item["target"] != "peg"
            or obs.meta["holding"]
            or obs.meta["seq"] > self.store.observations[self.grasp["before_close"]].meta["seq"]
            or obs.meta["calibration"] != self.calibration
        ):
            raise ValueError("select_peg_from_before_close")
        peg = self.h.geometry.get("peg", {})
        if peg.get("id") != peg_id or peg.get("center_mm") is None or peg.get("radius_mm") is None:
            peg = dict(self._feature(obs, item, "top_face"), id=peg_id)
        if peg.get("center_mm") is None or peg.get("radius_mm") is None:
            raise ValueError("shaft_fit_needs_cap_center_and_radius")
        return dict(peg, prior_origin="cap"), hand_offset(self.h.closing, np.asarray(peg["center_mm"]))

    def _feature(self, obs, item, feature):
        """Circle or cap fit, plus the declared polygon section where there is one."""
        report = measure_feature(obs.frames, item, feature)
        part = self.h.workpiece
        if part is None or part.outline_mm is None or feature == "support" or report.get("center_mm") is None:
            return report
        try:
            section = measure_section(obs.frames, report, part)
        except (ValueError, np.linalg.LinAlgError) as exc:
            section = dict(issues=[str(exc)[:120]])
        report = dict(report, section=section)
        if section["issues"]:
            report["issues"] = [*report["issues"], *(f"section: {x}" for x in section["issues"])]
        else:
            report.update(center_mm=[*section["center_mm"][:2], report["center_mm"][2]], yaw_deg=section["yaw_deg"])
        return report

    def section_yaw(self):
        """Yaw left between the held section and the hole. Read only, the agent decides the turn."""
        part, closing = self.h.workpiece, self.h.closing
        if part is None or part.outline_mm is None:
            return None
        hole = (self.current_hole or {}).get("yaw_deg")
        peg = self.h.geometry.get("peg", {}).get("yaw_deg")
        out = dict(hole_yaw_deg=hole, peg_yaw_deg=None, turn_about_base_z_deg=None, period_deg=part.yaw_period_deg,
                   basis="cap before closing, carried by the jaw")
        if peg is not None and closing is not None and self.grasp:
            turn = jaw_pose(self.h.sync())[:3, :3] @ jaw_pose(closing)[:3, :3].T
            out["peg_yaw_deg"] = float(peg + np.rad2deg(np.arctan2(turn[1, 0], turn[0, 0])))
            if hole is not None:
                out["turn_about_base_z_deg"] = part.yaw_error_deg(out["peg_yaw_deg"], hole)
        return out

    def _alignment(self):
        return alignment(jaw_pose(self.h.sync()), self.grasp, self.current_hole)

    def _tip_observation(self, peg_id):
        """Measure using the pre-close anchor without replacing any physical reference."""
        peg, prior = self.prepare_tip(peg_id)
        grasp = self.grasp
        try:
            report = self.h._estimate_tip(peg=peg, prior=prior)
        except ObservationUnavailable as exc:
            self.capture_error = exc.result.reason
            raise
        finally:
            self.reconcile()
        if self.grasp is not grasp:
            raise ValueError("unbound_tip_observation")
        self.capture_error = None
        fit = self.bind_tip(report, peg=peg)
        return fit, dict(report=report, peg=peg, prior=prior)

    def _install_tip(self, candidate, rid, changed):
        fit = dict(candidate.fit, candidate_id=rid)
        if changed:
            try:
                self.h._set_tip(fit["hand_to_tip_mm"])
            except Exception:
                # Never associate an old tare or history with a partially installed transform.
                self.reconcile()
                raise
            self.tool = self.tool[0], self.tcp_key()[1]
        self.active_tip = self.grasp = fit
        self.s.tip_report = candidate.details["report"]
        peg = self.h.geometry["peg"] = candidate.details["peg"]
        self.h.prior = candidate.details["prior"]
        if peg.get("prior_origin") == "cap" and peg.get("support_z_mm") is None:
            peg.update(peg_length_mm=float(np.linalg.norm(self.h.prior - fit["hand_to_tip_mm"])),
                       length_source="grasp_top_to_held_tip")

    def capture(self):
        before = self.store.serial
        try:
            result = self.c.capture()
            if getattr(result, "available", True) is False:
                raise ObservationUnavailable(result)
            obs = self.store.latest
            if before == self.store.serial:
                raise ValueError("fresh_exposure_required")
        except Exception as exc:
            self.capture_error = str(exc)[:180]
            raise
        self.capture_error = None
        self.reconcile()
        return obs

    def detect(self, obs):
        if obs.detection:
            return
        start = time.monotonic()

        def assist():
            t0 = time.monotonic()
            source = SimpleNamespace(frames=obs.frames, vision=self.c.vision)
            completed, diagnostic = self.depth.prepare(source, self.contact_frame)
            self.store.rec.event(dict(kind="depth_completion", obs_id=obs.id, **diagnostic))
            self.store.stats.depth_s += time.monotonic() - t0
            return completed

        kinds = ("hole",) if obs.meta["holding"] else tuple(FEATURES)
        candidates = coarse_detect(obs.frames, kinds, on_missing_depth=assist)
        for n, item in enumerate(candidates, 1):
            item["id"] = f"{obs.id}-{item['target'][0]}{n}"
            obs.objects[item["id"]] = item
        elapsed = time.monotonic() - start
        self.store.stats.detection_s += elapsed
        obs.detection.update(
            self.store.put(
                "locate", "ok", dict(obs_id=obs.id, candidates=list(obs.objects.values())), seconds=elapsed
            )
        )
        if obs is self.store.latest:
            self.store.bump("observation")

    def state(self):
        obs = self.store.latest
        datum = self.active_datum()
        objects = obs.objects.values() if obs else ()
        grouped = {k: [i for i in objects if i["target"] == k] for k in FEATURES}
        # Eight is a display page size, never a candidate limit.
        previous = (self.s.contact_log.response or {}).get("previous_insertion") or {}
        hole = self.current_hole
        return dict(
            phase="contact_possible" if self.s.possible_contact else "held" if self.holding else "before_grasp",
            obs_id=obs.id if obs else None,
            frame="base mm",
            camera_roles=CAM,
            gripper=self.gripper,
            holding_at_capture=obs.meta["holding"] if obs else None,
            observation_current=bool(obs and self._current(obs)),
            capture_error=self.capture_error,
            tcp_at_exposure_mm=obs.meta["tcp_at_exposure_mm"] if obs else None,
            objects=[_candidate(item) for group in grouped.values() for item in group[:8]],
            counts={k: len(group) for k, group in grouped.items()},
            detection_result=obs.detection["result_id"] if obs and obs.detection else None,
            latest_tip_id=self.latest_tip_id,
            latest_hole_id=self.latest_hole_id,
            latest_datum_id=self.latest_datum_id,
            active_datum=datum,
            hole_measurement_failed=self.hole_measurement_failed,
            measurements=self.active,
            grasp=self.grasp,
            active_tcp=self.active_tcp(),
            last_verification_id=(self.verification or {}).get("result_id"),
            alignment=self._alignment() if self.grasp and not self.s.over else None,
            section_yaw=None if self.s.over else self.section_yaw(),
            depths=dict(
                rim_datum_z_mm=datum["rim_z_mm"] if datum else None,
                hole_depth_mm=(self.h.depth_report or {}).get("depth_mm") if hole else None,
                target_insert_depth_mm=self.target_depth,
                last_feed_depth_mm=(self.h.insertion or {}).get("inserted_depth"),
                last_axial_progress_H_mm=previous.get("actual_depth_mm"),
            ),
            history_ref=self.history_ref,
            previous_alignment_id=self.previous_alignment_id,
        )

    def _current(self, obs):
        return (
            obs is self.store.latest
            and not self.capture_error
            and obs.meta["step"] == self.h.port.step
            and obs.meta["calibration"] == self.calibration
        )

    def _remember_hole(self, result):
        self._remember("hole", result)

    def _remember(self, kind, result):
        report = result["data"]
        if report.get("center_mm") is None and report.get("support_z_mm") is None:
            return
        # Retire the former binding only after the requested fit actually succeeded.
        if kind in self.active and self.active[kind]["id"] != report["id"]:
            if result["status"] != "ok":
                return
            if kind == "hole":
                if self.contact_frame:
                    self.archive_alignment()
            self.invalidate(kind, "deselected_" + kind)
        values = self.h.geometry.setdefault(kind, {})
        values.update({k: v for k, v in report.items() if v is not None})
        if kind == "peg" and values.get("center_mm") is not None and values.get("support_z_mm") is not None:
            values["peg_length_mm"] = values["center_mm"][2] - values["support_z_mm"]
        self.active[kind] = {
            k: values[k]
            for k in ("id", "obs_id", "center_mm", "radius_mm", "support_z_mm", "peg_length_mm", "yaw_deg")
            if k in values
        }
        self.active[kind].update(
            result_id=result["result_id"], source=report["source"], confidence=report["confidence"]
        )
        self.store.bump("measured_" + kind)

    def measure(self, args):
        obs = self.store.get(args["obs_id"])
        self.detect(obs)
        feature = args["feature"]
        kind = "peg" if feature in FEATURES["peg"] else "hole"
        matches = [
            i for i in obs.objects.values() if i["target"] == kind and ("id" not in args or i["id"] == args["id"])
        ]
        if args.get("target", kind) != kind:
            raise ValueError("category_feature_conflict")
        current = self._current(obs)
        bind = current and kind == "peg" and not self.contact_frame and not self.holding
        if len(matches) != 1:
            return self.store.put(
                "locate",
                "partial",
                dict(obs_id=obs.id, target=kind, count=len(matches), candidate_ids=[i["id"] for i in matches[:8]]),
                ["target_ambiguous" if matches else "target_not_found"],
                inputs=args,
            )
        item = matches[0]
        key = (item["id"], feature)
        if key not in obs.measurements:
            start = time.monotonic()
            report = self._feature(obs, item, feature)
            elapsed = time.monotonic() - start
            self.store.stats.fitting_s += elapsed
            obs.measurements[key] = report
        else:
            report, elapsed = obs.measurements[key], 0.0
        data = dict(
            report,
            id=item["id"],
            obs_id=obs.id,
            target=kind,
            feature=feature,
            historical=not current,
        )
        data["confidence"] = dict(
            report.get("confidence", {}),
            xy_difference_mm=data["xy_difference_mm"],
            difference_mm=data["difference_mm"],
            views={
                r: {k: v[k] for k in ("center_mm", "rms_mm", "height_mad_mm", "support_mad_mm") if k in v}
                for r, v in data["views"].items()
            },
        )
        value = "support_z_mm" if feature in ("support", "top_face_and_support") else "center_mm"
        result = self.store.put(
            "locate",
            "ok" if data.get(value) is not None else "partial",
            data,
            data.pop("issues", []),
            inputs=args,
            seconds=elapsed,
        )
        if bind:
            self._remember(kind, result)
        return result

    def _query(self, skill, args):
        start = time.monotonic()
        local = None
        issues = []
        if skill == "locate" and not args:
            obs = self._shared_or_capture()
            self.detect(obs)
            return obs.detection
        if skill == "inspect" and "result_id" in args:
            data = self.store.read(args["result_id"], args["fields"])
        elif skill in ("inspect", "locate"):
            default = args["id"].rsplit("-", 1)[0] if "id" in args else (
                self.store.latest.id if self.store.latest else None)
            obs = self.store.get(args.get("obs_id", default))
            if skill == "locate" and "camera" not in args:
                self.detect(obs)
                obj = obs.objects.get(args.get("id"), {})
                kind = args.get("target", obj.get("target"))
                feature = args.get("feature", "rim" if kind == "hole" else "top_face")
                request = dict(args, obs_id=obs.id, feature=feature)
                if feature != "depth":
                    return self.measure(request)
                from src.vision.hole_depth import visible_depth

                rim = self.measure(dict(request, feature="rim"))
                hole = rim["data"]
                if hole.get("center_mm") is None:
                    return rim
                local = visible_depth(obs.frames, hole["center_mm"], hole["radius_mm"])
                if local["depth_mm"] is None:
                    issues.append("no_visible_interior")
                data = dict(obs_id=obs.id, id=hole["id"], hole_depth_mm=local["depth_mm"],
                            source=local["source"], bottom_confirmed=None,
                            confidence=dict(views=local["views"], difference_mm=local["difference_mm"]))
                if (self._current(obs) and not self.contact_frame and local["depth_mm"] is not None
                        and self.active.get("hole", {}).get("id") == hole["id"]):
                    self.h.depth_report = local
            else:
                role = "external" if args["camera"] == "over_shoulder" else "wrist"
                f = obs.frames[role]
                if skill == "inspect":
                    labels = []
                    visible = [
                        i
                        for t in FEATURES
                        for i in [k for k, c in obs.objects.items() if c["target"] == t and role in c["boxes"]][:8]
                    ]
                    for i in args.get("ids", visible):
                        if i not in obs.objects or role not in obs.objects[i]["boxes"]:
                            raise ValueError("object_not_in_view")
                        labels.append((i, obs.objects[i]["boxes"][role]))
                    rgb, area = render(f, labels, crop="ids" in args)
                    data = dict(
                        obs_id=obs.id,
                        camera=args["camera"],
                        ids=[i for i, _ in labels],
                        label_to_id={i.rsplit("-", 1)[-1]: i for i, _ in labels},
                        full_xyxy=area,
                        full_wh=list(f["rgb"].shape[1::-1]),
                        scale=1,
                    )
                    self.attachment = (rgb, data)
                else:
                    u, v = args["pixel_xy"]
                    z = f["measured_depth_m"]
                    if not (0 <= u < z.shape[1] and 0 <= v < z.shape[0]):
                        raise ValueError("pixel_out_of_bounds")
                    p = None
                    if z[v, u] > 0:
                        p = (f["T_world_camera"] @ np.r_[np.linalg.solve(f["K"], [u, v, 1]) * z[v, u], 1])[
                            :3
                        ] * 1000
                    else:
                        issues.append("missing_raw_depth")
                    data = dict(**args, frame="base", source="raw", valid=p is not None, xyz_mm=p)
        elif skill == "check_alignment":
            self.verification = None
            self.reconcile()
            visual = self._verify_evidence()
            row = self.reconcile()
            local = dict(hand=row["hand"], holding=row["holding"],
                         insertion=self.h.insertion if self.h.insert_geometry is not None else None,
                         cap=dict(center_mm=visual["cap_center_mm"], confidence=visual["confidence"]),
                         visual_depth_mm=visual["visual_depth_mm"],
                         visual_issue=next(iter(visual["issues"]), None))
            data = verification(local)
            data.update(visual_evidence=visual, bottom_check=self.s.contact_log.bottom)
            issues = data["issues"]
        elif skill == "get_contact_response":
            data = dict(history_ref=self.history_ref, response=self.s.contact_log.query(skill))
            if self.s.contact_log.state:
                from tools.contact.structured_feedback import contact_report

                data = contact_report(self.h, self.s.contact_log, self.history_ref)
                data["state"] = self.s.contact_log.state
            else:
                issues.append("unavailable")
        else:
            raise ValueError("unknown_read")
        return self.store.put(
            skill,
            "partial" if issues else "ok",
            data,
            issues,
            inputs=args,
            local=local,
            seconds=time.monotonic() - start,
        )

    def bind_tip(self, report, *, peg=None):
        """Attach the fitted evidence to the identity and pose of its exposure."""
        obs = next(
            (o for o in self.store.observations.values() if o.meta["seq"] == report.get("observation_seq")), None
        )
        if not self.grasp or obs is None or obs.meta["calibration"] != self.calibration or not obs.meta["holding"]:
            raise ValueError("unbound_tip_observation")
        jaw = np.asarray(obs.meta["jaw_at_wrist_exposure"])
        data = shaft_evidence(report, jaw[:3, :3])
        selected = peg["id"] if peg is not None else self.grasp["peg_id"]
        data.update(grasp_id=self.grasp["grasp_id"], peg_id=selected, obs_id=obs.id)
        data["before_close"] = self.grasp.get("before_close")
        return data
