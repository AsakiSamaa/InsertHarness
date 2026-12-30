"""Immutable RGB-D on disk. Keep only the current full-resolution pair resident."""

from __future__ import annotations

import json
import time
from copy import deepcopy
from dataclasses import dataclass, field, replace
from types import SimpleNamespace
from uuid import uuid4

import numpy as np

from harness.runtime.records import _plain
from tools.vision.scene_geometry import ROLES
from tools.vision.vision_evidence import check_frames


@dataclass
class Observation:
    meta: dict
    frames: dict
    objects: dict = field(default_factory=dict)
    detection: dict = field(default_factory=dict)
    measurements: dict = field(default_factory=dict)

    @property
    def id(self):
        return self.meta["obs_id"]


def agent_receipt(item):
    """Use the same explicit release summary for live replies and archived reads."""
    if not item or item["skill"] != "unload_contact" or "data" not in item:
        return item
    raw = item["data"]
    report = raw.get("unload") or {}
    if item["status"] == "interrupted":
        status = "stopped"
    elif item["status"] == "blocked" or raw.get("abort"):
        status = "aborted"
    else:
        status = report.get("status", "partial")
    issues = list(item["issues"])
    for reason in ((raw.get("abort") or {}).get("reason"), raw.get("detail"), raw.get("stop_reason")):
        if reason and reason not in issues:
            issues.append(reason)
    return dict(item, issues=issues, data=dict(
        force_reduction_N=report.get("force_reduction_N"),
        force_after_N=report.get("force_after_N"),
        status=status,
    ))


class Archive:
    """Names and paths are issued locally and scoped to this task."""

    def __init__(self, session, rec):
        self.session, self.rec = session, rec
        self.task_id = "T" + uuid4().hex[:12]
        self.rev = 0
        self.observations = {}
        self.plans = set()
        self.count = 0
        self.serial = 0
        self.latest = None
        self.last = None
        self.issued = set()
        self.stats = CounterStats()
        self.folder = rec.dir / "observations"
        self.folder.mkdir(exist_ok=False)
        (rec.dir / "results").mkdir(exist_ok=False)

    def bump(self, why):
        self.rev += 1
        self.rec.event(dict(kind="vision_revision", state_rev=self.rev, reason=why))

    def save_pair(self, cameras):
        """Called only for already synchronized stationary pairs, never inside servo."""
        if self.latest and self.latest.meta["seq"] == cameras.seq:
            return self.latest
        details = deepcopy(cameras.capture_info)
        if details["calibration"] != cameras.vision_calibration():
            raise ValueError("wrong_exposure_calibration")
        if self.latest and (
            cameras.seq <= self.latest.meta["seq"]
            or any(details["exposure"][role][0] <= self.latest.meta["exposure"][role][0] for role in ROLES)
        ):
            raise ValueError("nonmonotonic_observation")
        if details["seq"] != cameras.seq or details["synchronized"] is not True:
            raise ValueError("unsynchronized_observation")
        check_frames(cameras.frames)
        key = f"{self.task_id}-o{self.serial + 1}"
        data, files, counts = {}, {}, {}
        times = []
        for role in ROLES:
            frame = cameras.frames[role]
            if frame.get("seq", cameras.seq) != cameras.seq or frame.get("role", role) != role:
                raise ValueError("frame_identity_changed")
            stamps = details["exposure"][role]
            if not np.isfinite(stamps).all() or stamps[0] != frame["time_s"] or not details["calibration"][role]:
                raise ValueError("invalid_pair_metadata")
            times.extend(stamps)
        if np.ptp(times) > self.session.controller.cfg["max_pair_skew_s"]:
            raise ValueError("pair_time_skew")
        for role in ROLES:
            frame = cameras.frames[role]
            stamps = details["exposure"][role]
            f = {k: np.array(frame[k], copy=True) for k in ("rgb", "K", "T_world_camera", "measured_depth_m")}
            z = f["measured_depth_m"]
            valid = (z > 0) & np.isfinite(z)
            if "valid_mask" in frame:
                valid &= frame["valid_mask"]
            if "filled_mask" in frame:
                valid &= ~frame["filled_mask"]
            f.update(valid_mask=valid, time_s=float(stamps[0]))
            files[role] = f"observations/{key}-{role}.npz"
            np.savez(self.rec.dir / files[role], **f)
            if not valid.all():
                z = np.where(valid, z, 0)
            f["depth_m"] = f["measured_depth_m"] = z
            for arr in f.values():
                if isinstance(arr, np.ndarray):
                    arr.flags.writeable = False
            data[role] = f
            counts[role] = int(valid.sum())
        state = self.session.host.sync()
        jaw = np.asarray(details["jaw_at_wrist_exposure"])
        offset = self.session.controller.offset
        tip = jaw[:3, 3] * 1000 + (jaw[:3, :3] @ offset if offset is not None else 0)
        details.update(
            task_id=self.task_id,
            obs_id=key,
            files=files,
            cameras=["over_shoulder", "wrist"],
            processing="rectified RGB, registered optical Z in m",
            valid_depth_pixels=counts,
            holding=bool(state["holding"]),
            hand=deepcopy(state["hand"]),
            hand_sample_s=state["time_s"],
            q_sample_rad=deepcopy(state.get("qpos_rad")),
            flange_T_hand_m=np.array(self.session.controller.tip, copy=True),
            tcp_at_exposure_mm=tip,
            hand_to_tip_mm=deepcopy(offset),
            step=self.session.controller.step,
        )
        alignment = getattr(cameras, "nominal_from_fitted", np.eye(4)).copy()
        self.rec.write_json(f"observations/{key}.json", dict(details, nominal_from_fitted=alignment))
        self.serial += 1
        self.stats.pairs += 1
        self.stats.capture_s += details["seconds"]
        self.latest = Observation(details, data)
        self.observations[key] = replace(self.latest, frames={})
        self.rec.event(dict(kind="vision_capture", obs_id=key, seconds=details["seconds"]))
        return self.latest

    def get(self, obs_id):
        if self.latest and self.latest.id == obs_id:
            return self.latest
        obs = self.observations.get(obs_id)
        if obs is None:
            raise ValueError("unknown_or_foreign_observation")
        frames = {}
        for role, file in obs.meta["files"].items():
            with np.load(self.rec.dir / file, allow_pickle=False) as source:
                f = dict(source)
            z = np.where(f["valid_mask"], f["measured_depth_m"], 0)
            f["depth_m"] = f["measured_depth_m"] = z
            frames[role] = f
        return replace(obs, frames=frames)

    def put(self, skill, status, data, issues=(), *, local=None, inputs=None, seconds=None, candidate=False):
        self.count += 1
        rid = f"{self.task_id}-r{self.count}"
        if candidate:
            data = dict(data, candidate_id=rid)
        item = dict(result_id=rid, skill=skill, status=status, data=_plain(data), issues=list(issues))
        record = dict(
            public=agent_receipt(item),
            task_id=self.task_id,
            state_rev=self.rev,
            inputs=inputs,
            recorded_monotonic_s=time.monotonic(),
            seconds=seconds,
            details=local,
        )
        self.rec.write_json(f"results/{rid}.json", record)
        self.issued.add(rid)
        self.last = item
        self.rec.event(dict(kind="structured_result", skill=skill, result_id=rid, status=status, seconds=seconds))
        return item

    def read(self, rid, fields):
        if rid not in self.issued:
            raise ValueError("unknown_or_foreign_result")
        # Read from the public projection only. Reject paths, private fields and recursive reads.
        record = json.loads((self.rec.dir / f"results/{rid}.json").read_text())
        item = record["public"]
        if item["data"].get("historical_only") or not fields or not set(fields) <= item["data"].keys():
            raise ValueError("field_unavailable")
        return dict(
            item,
            data={k: item["data"][k] for k in fields},
            state_rev=record["state_rev"],
            recorded_monotonic_s=record["recorded_monotonic_s"],
            source=item["data"].get("source"),
            historical_only=True,
            seconds=record["seconds"],
        )


class CounterStats(SimpleNamespace):
    def __init__(self):
        super().__init__(pairs=0, capture_s=0.0, detection_s=0.0, fitting_s=0.0, depth_s=0.0)
