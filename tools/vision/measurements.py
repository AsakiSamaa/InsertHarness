"""Shared measurement receipts and explicit selection of physical references."""

from __future__ import annotations

import time
from copy import deepcopy
from dataclasses import dataclass

import numpy as np

from src.planning.tcp_path import active_pose


@dataclass(frozen=True)
class TipCandidate:
    fit: dict
    calibration: dict
    details: dict


def tip_transforms(base_T_jaw, lever_mm):
    """The commanded TCP retains RUA axes. Shaft direction is a separate observation."""
    jaw = np.asarray(base_T_jaw, dtype=float)
    tip = None
    if lever_mm is not None:
        lever = np.asarray(lever_mm, dtype=float)
        if lever.shape != (3,) or not np.isfinite(lever).all():
            raise ValueError("invalid_hand_to_tip")
        tip = active_pose(np.eye(4), lever)
    return dict(base_T_jaw=jaw, jaw_T_tip=tip, base_T_tip=None if tip is None else jaw @ tip,
                transform_translation_unit="m", tip_axes="RUA", hand_to_tip_mm=lever_mm)


class MeasurementTools:
    """Shared public operations. Each backend supplies its own sensor and installation hooks."""

    def __init__(self, store):
        self.store = store
        self.session = store.session
        self.active = {}
        self.grasp = self.history_ref = self.target_depth = self.verification = None
        self.previous_alignment_id = self.capture_error = self.attachment = None
        self.latest_tip_id = self.latest_hole_id = self.latest_datum_id = None
        self._tips = {}
        self._holes = {}
        self._datums = {}
        self.hole_measurement_failed = False

    def forget_tips(self):
        self.latest_tip_id = None
        self._tips.clear()
        self._forget_datums()

    def _forget_datums(self):
        self.latest_datum_id = None
        self._datums.clear()
        self.session.host.datum = None

    def _retire_contact(self, *, forget_datums=True):
        h = self.session.host
        self.verification = h.insertion = h.insert_geometry = None
        if forget_datums:
            self._forget_datums()
            self.session.controller.region = None
        self.history_ref = self.target_depth = None
        self.session.contact_log.clear()

    def archive_alignment(self):
        """Snapshot the old frame before an explicit switch. Archives cannot activate a TCP."""
        h, p, log = self.session.host, self.session.controller, self.session.contact_log
        snapshot = dict(
            source="before_reference_change",
            previous_alignment_id=self.previous_alignment_id,
            calibration=self.calibration,
            active_tcp=self.active_tcp(),
            grasp=self.grasp,
            fit=getattr(self.session, "tip_report", None),
            measurements={**self.active, **h.geometry},
            tare=dict(origin="jaw_center", axes="base", reference_N_Nm=p.reference, sample=p.tare_info),
            contact=dict(history_ref=self.history_ref, revision=log.revision,
                         state=log.state, response=log.response, history=log.history, probes=log.probes,
                         last_seek=log.last_seek, bottom=log.bottom),
            depths=dict(target_insert_depth_mm=self.target_depth, last_feed=h.insertion,
                        rim_datum=getattr(h, "datum", None),
                        hole_depth=getattr(h, "depth_report", None)),
            verification=self.verification,
        )
        self.previous_alignment_id = self.store.put("alignment_history", "ok", snapshot)["result_id"]

    def _measure_tip(self, skill, args):
        start = time.monotonic()
        # Even a failed exposure supersedes the convenience alias. Explicit IDs remain addressable.
        if self.latest_tip_id is not None:
            self.store.bump("tip_measurement_superseded")
        self.latest_tip_id = None
        self.reconcile()
        self._check_ids(args, measuring=True)
        fit, details = self._tip_observation(args.get("peg_id"))
        obs = self.store.observations[fit["obs_id"]]
        lever = fit["hand_to_tip_mm"]
        valid = lever is not None
        issues = list(fit.get("issues", ()))
        if not valid and not issues:
            issues.append("tip_unobserved")
        transforms = tip_transforms(obs.meta["jaw_at_wrist_exposure"], lever)
        data = dict(candidate_id=None, obs_id=obs.id, grasp_id=fit["grasp_id"], peg_id=fit.get("peg_id"),
                    calibration=obs.meta["calibration"], fit=fit, active_tcp=self.active_tcp(),
                    previous_alignment_id=self.previous_alignment_id, **transforms)
        self.store.bump("tip_observed")
        receipt = self.store.put(skill, "ok" if valid else "partial", data, issues, inputs=args,
                                 local=details, seconds=time.monotonic() - start, candidate=valid)
        if valid:
            rid = receipt["result_id"]
            self._tips[rid] = deepcopy(TipCandidate(fit, obs.meta["calibration"], details))
            self.latest_tip_id = rid
        return receipt

    def _set_tcp(self, measurement_id):
        self.reconcile()
        rid = self.latest_tip_id if measurement_id == "latest" else measurement_id
        candidate = self._tips.get(rid)
        if candidate is None:
            raise ValueError("unknown_tip_measurement")
        fit = candidate.fit
        if (not self.holding or fit["grasp_id"] != self.tcp_key()[0]
                or candidate.calibration != self.calibration):
            raise ValueError("stale_tip_measurement")
        changed = (not np.array_equal(fit["hand_to_tip_mm"], self.session.controller.offset)
                   or fit.get("peg_id") != (self.grasp or {}).get("peg_id"))
        if changed:
            self.archive_alignment()
        self._install_tip(deepcopy(candidate), rid, changed)
        if changed:
            self._retire_contact()
        self.store.bump("tcp_selected")
        return dict(measurement_id=rid, changed=changed, active_tcp=self.active_tcp(),
                    previous_alignment_id=self.previous_alignment_id)

    def _select_hole(self, measurement_id):
        self.reconcile()
        if measurement_id == "latest":
            measurement_id = self.latest_hole_id
        result = self._holes.get(measurement_id)
        if result is None:
            raise ValueError("unknown_hole_measurement")
        obs = self.store.observations[result["data"]["obs_id"]]
        if obs.meta["calibration"] != self.calibration:
            raise ValueError("stale_hole_measurement")
        self._remember_hole(deepcopy(result))
        return dict(measurement_id=measurement_id, hole=self.active["hole"], active_datum=self.active_datum())

    def active_datum(self):
        """The selected depth origin. The aperture measurement stays in the visual frame."""
        h = self.session.host
        hole = self.active.get("hole")
        if not hole or hole.get("center_mm") is None:
            return None
        z = h.datum_height_mm()
        if z is None:
            return dict(source="visual", measurement_id=hole["result_id"], hole_id=hole["id"],
                        rim_z_mm=hole["center_mm"][2])
        return dict(source="contact", measurement_id=h.datum["measurement_id"], hole_id=hole["id"], rim_z_mm=z)

    def _datum_context(self):
        grasp_id, offset = self.tcp_key()
        return dict(hole_id=self.active.get("hole", {}).get("id"), grasp_id=grasp_id,
                    hand_to_tip_mm=offset, peg_id=(self.grasp or {}).get("peg_id"), calibration=self.calibration)

    def record_datum(self, receipt, completed):
        """Register only a confirmed side touch, using the pre-unload jaw pose."""
        self.latest_datum_id = None
        if (receipt["skill"] != "move_to_contact" or receipt["status"] != "ok" or not completed
                or not completed.get("contacted") or completed.get("abort") or not completed.get("datum")):
            return
        context = self._datum_context()
        if not self.holding or any(context[k] is None for k in ("hole_id", "grasp_id", "hand_to_tip_mm")):
            return
        rid = receipt["result_id"]
        self._datums[rid] = deepcopy((context, dict(completed["datum"], measurement_id=rid)))
        self.latest_datum_id = rid

    def _select_datum(self, measurement_id):
        self.reconcile()
        if measurement_id == "latest":
            measurement_id = self.latest_datum_id
        current = self.active_datum()
        if not current:
            raise ValueError("no_selected_hole")
        if measurement_id == self.active["hole"]["result_id"]:
            selected = None
        else:
            candidate = self._datums.get(measurement_id)
            if candidate is None:
                raise ValueError("unknown_datum_measurement")
            context, selected = candidate
            if not self.holding or context != self._datum_context():
                raise ValueError("stale_datum_measurement")
        changed = current["measurement_id"] != measurement_id
        if changed:
            self.archive_alignment()
            self._retire_contact(forget_datums=False)
            self.session.host.datum = deepcopy(selected)
            self.store.bump("datum_selected")
        return dict(measurement_id=measurement_id, changed=changed, active_datum=self.active_datum(),
                    previous_alignment_id=self.previous_alignment_id)

    def _check_ids(self, args, *, measuring=False):
        if "hole_id" in args and args["hole_id"] != self.active.get("hole", {}).get("id"):
            raise ValueError("unknown_hole")
        if not measuring and "peg_id" in args and args["peg_id"] != (self.grasp or {}).get("peg_id"):
            raise ValueError("unknown_grasp")

    @property
    def current_hole(self):
        """Project from the selected plane without editing the original visual measurement."""
        hole = self.session.host.geometry.get("hole")
        datum = self.active_datum()
        if hole and datum and datum["source"] == "contact":
            return dict(hole, center_mm=[*hole["center_mm"][:2], datum["rim_z_mm"]])
        return hole

    def _rim_failed(self):
        if not self.hole_measurement_failed:
            self.hole_measurement_failed = True
            self.store.bump("hole_measurement_failed")

    def _locate(self, args):
        # A pixel or interior-depth query has no bearing on the selected rim.
        item_id = args.get("id", "")
        obs_id = args.get("obs_id", item_id.rsplit("-", 1)[0])
        obs = self.store.observations.get(obs_id)
        target = args.get("target") or (obs.objects.get(item_id, {}).get("target") if obs else None)
        rim = args.get("feature", "rim" if target == "hole" else None) == "rim"
        if rim:
            self.latest_hole_id = None
        try:
            receipt = self._query("locate", args)
        except Exception:
            if rim:
                self._rim_failed()
            raise
        data = receipt["data"]
        if rim and (receipt["status"] != "ok" or data.get("center_mm") is None):
            self._rim_failed()
        elif data.get("feature") == "rim" and data.get("center_mm") is not None and receipt["status"] == "ok":
            self.latest_hole_id = receipt["result_id"]
            self._holes[self.latest_hole_id] = deepcopy(receipt)
            self.hole_measurement_failed = False
            self.store.bump("rim_observed")
        return receipt

    def query(self, skill, args):
        start = time.monotonic()
        if skill == "locate":
            return self._locate(args)
        if skill == "measure_tip" or (skill == "check_alignment" and args.get("mode") == "refresh"):
            return self._measure_tip(skill, args)
        if skill == "set_tcp":
            data = self._set_tcp(args["measurement_id"])
        elif skill == "select_hole":
            data = self._select_hole(args["measurement_id"])
        elif skill == "select_datum":
            data = self._select_datum(args["measurement_id"])
        elif skill in ("check_alignment", "measure_alignment"):
            self._check_ids(args)
            if skill == "check_alignment" and args.get("mode") == "verify":
                return self._query(skill, args)
            data = dict(self._alignment(), active_tcp=self.active_tcp(), active_datum=self.active_datum(),
                        hole_measurement_failed=self.hole_measurement_failed,
                        previous_alignment_id=self.previous_alignment_id)
        else:
            return self._query(skill, args)
        issues = data.get("issues", ())
        return self.store.put(skill, "partial" if issues else "ok", data, issues,
                              inputs=args, seconds=time.monotonic() - start)
