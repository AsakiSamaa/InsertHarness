"""Offline analysis of PEG01 teleoperation records. See reports/teleop/README.md."""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from src.calibration.reflection import WrenchModel
from src.control.adaptive import check_free
from src.control.primitives import MotionStop
from tools.contact.recording import base_wrench

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config/jaka.peg.local.json"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def rows(path):
    read = gzip.open if path.suffix == ".gz" else open
    with read(path, "rt", encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def dump_table(path, data):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)


class Calibration:
    """Reuse the static model and the controller's jaw-centre reference."""

    def __init__(self):
        config = json.loads(CONFIG.read_bytes())
        profile = CONFIG.parent / config["wrench_profile"]
        fit = json.loads(profile.read_bytes())
        self.profile = profile.name
        self.setup = fit["force_setup"]
        self.jaw = np.asarray(config["flange_T_hand"])
        self.sensor = np.array(fit.get("flange_T_reference", fit.get("flange_from_sensor_used_for_rotation")), float)
        self.sensor[:3, 3] = config["raw_moment_origin_flange_m"]
        self.model = WrenchModel(
            flange_from_sensor=self.sensor, channel="raw", unit_scale=fit["raw_unit_scale"],
            environment_sign=fit["environment_sign"], bias=fit["bias_reported_si"],
            payload_mass_kg=fit["mass_kg"], payload_com_sensor_m=fit["com_wrench_reference_m"],
            gravity_base_m_s2=fit["gravity_base_m_s2"], force_gravity_gain_kg=fit.get("force_gravity_gain_kg"),
        )

    def corrected(self, flange, raw):
        sensor = flange @ self.sensor
        jaw = (flange @ self.jaw)[:, :3, 3]
        wrench = []
        for pose, point, sample in zip(sensor, jaw, raw, strict=True):
            # Sensor status and setup are validated in raw_samples.
            corrected = self.model.correct(dict(working=True, error=0, raw=sample), pose)[0]
            wrench.append(base_wrench(corrected, pose, point))
        return np.asarray(wrench)


def raw_samples(path, expected, setup):
    digest = hashlib.sha256()
    samples = []
    with path.open("rb") as stream:
        for line in stream:
            digest.update(line)
            row = json.loads(line)
            t = row["state_sample_time"]
            obs = row["observation"]
            f = obs["force"]
            require(obs["telemetry_time"] == t and f["working"] and f["error"] == 0
                    and f["setup"] == setup and any(f["raw"]), f"invalid telemetry in {path.parent.name}")
            samples.append((t, row["gripper"]["dm_grasp"] == 2, *f["raw"]))
    require(digest.hexdigest() == expected, f"raw file changed in {path.parent.name}")
    return np.array(samples)


def episodes(root, phases, calibration):
    export = root / "derived/peg01_tcp_world_v1"
    phase_meta = {r["id"]: r for r in rows(phases / "episodes.csv")}
    annotations = defaultdict(list)
    for r in rows(phases / "frames.csv.gz"):
        annotations[r["id"]].append(r)
    for info in rows(export / "episodes.csv"):
        name = info["episode"]
        key = name.rsplit("_", 1)[-1]
        path = root / "datasets" / name
        meta = json.loads((path / "episode.json").read_bytes())
        complete = info["recording_complete"] == "True"
        require(complete == meta["recording_complete"], name)
        if not complete:
            yield dict(id=key, excluded="incomplete" if int(info["frames"]) else "empty")
            continue
        peg = meta["peg_insertion"]
        require(peg["source"] == "manual" and peg["tracking_point"] == "tcp"
                and peg["tilt_mode"] == "upright" and peg["settings"]["depth_mm"] == 22, name)
        raw = raw_samples(path / "robot.jsonl", info["source_sha256"], calibration.setup)
        labels = annotations.pop(key)
        ix = np.flatnonzero(raw[:, 1])
        require(len(ix) and (np.diff(ix) == 1).all(), name)
        ix = ix[np.r_[True, np.diff(raw[ix, 0]) > 0]]
        require(np.array_equal(ix, [int(x["frame_index"]) for x in labels]), name)
        with np.load(export / info["directory"] / "robot.npz", allow_pickle=False) as data:
            times = data["state_sample_time"]
            fresh = np.r_[True, np.diff(times) > 0]
            require(np.all(np.diff(times) >= 0) and np.array_equal(times, raw[:, 0])
                    and np.array_equal(data["wrench_sensor_raw_si"], raw[:, 2:])
                    and np.array_equal(data["is_new_sample"], fresh)
                    and np.array_equal(times[ix], [float(x["state_sample_time"]) for x in labels]), name)
            flange = data["T_world_flange"]
            xyz = (flange @ calibration.jaw)[:, :3, 3] * 1000
            ref_xyz = np.array([[r[f"tcp_{axis}_mm"] for axis in "xyz"] for r in labels], float)
            require(np.allclose(xyz[ix], ref_xyz, atol=1e-6, rtol=0), name)
            old = data["wrench_tcp_world_si"][ix]
            cols = ("Fx_N", "Fy_N", "Fz_N", "Mx_Nm", "My_Nm", "Mz_Nm")
            require(np.allclose(old, np.array([[r[c] for c in cols] for r in labels], float),
                                atol=1e-8, rtol=0), name)
            need = fresh.copy()
            need[ix] = True
            w = np.empty_like(raw[:, 2:])
            w[need] = calibration.corrected(flange[need], raw[need, 2:])
        yield dict(id=key, original_rows=len(times), unique=int(fresh.sum()), frame=ix,
                   t=times[ix], xyz=xyz[ix], rotation=flange[ix, :3, :3], all_w=w[fresh], w=w[ix], old=old,
                   phase=np.array([x["phase"] for x in labels]), mode=np.array([x["mode"] for x in labels]),
                   loaded=np.array([x["loaded"] == "1" for x in labels]),
                   following=np.array([x["following"] == "1" for x in labels]),
                   **{k: phase_meta[key][k] for k in ("trace_check", "height_above_seat_mm",
                                                     "loaded_xy_end_frame", "down1_frame", "past6_frame")})
    require(not annotations, "unexpected phase labels")

def phase_masks(s):
    """Use geometry and archived event times, independent of candidate thresholds."""
    t, frame, pos = s["t"], s["frame"], s["xyz"]
    offset = pos - np.median(pos[-5:], axis=0)
    height = offset[:, 2]
    radius = np.linalg.norm(offset[:, :2], axis=1)
    after_peak = np.arange(len(t)) > np.argmax(height)
    reliable = s["trace_check"] == "ok"
    plane = float(s["height_above_seat_mm"]) if reliable else 22.
    dt = np.diff(t)
    speed = np.zeros(len(t))
    speed[1:-1] = np.linalg.norm(pos[2:] - pos[:-2], axis=1) / (t[2:] - t[:-2])
    speed[1:-1][np.maximum(dt[1:], dt[:-1]) > .2] = 0.
    # Avoid pickup and final seating even for records without a pressure anchor.
    high = height > max(plane, 22.) + 5.
    near = after_peak & (radius <= 12.)
    mid = near & (height >= 6.) & (height <= 16.)
    free = high & (speed > 1.) & s["following"]
    masks = dict(held=np.ones(len(frame), bool), free=free, free_slow=free & (speed <= 20.),
                 free_fast=free & (speed > 20.),
                 mid_height=mid, **{("mid_ok" if reliable else "mid_other"): mid})
    if not reliable:
        return masks
    anchor, down, past = (int(s[k]) for k in ("loaded_xy_end_frame", "down1_frame", "past6_frame"))
    require(anchor < down < past, s["id"])
    depth = plane - height
    approach = near & (frame <= anchor)
    window = approach & (abs(depth) <= 2.)
    press = window & s["loaded"]
    search = window & np.maximum.accumulate(press) & (s["mode"] == "XY")
    early = np.isin(s["phase"], ["partial_descent", "partial_xy_motion"])
    require(np.array_equal(early, (frame >= down) & (frame < past) & (depth >= 1) & (depth <= 6)), s["id"])
    last = (frame >= past) & (depth > 6.)
    terminal = np.maximum.accumulate((frame >= past) & (height <= 1.))
    deep = last & ~terminal
    masks.update(
        press=press, press_z=press & (s["mode"] == "Z"), press_xy=press & (s["mode"] == "XY"),
        plane_window=approach & (abs(depth) <= 1.), search=search,
        transition=(frame > anchor) & (frame < down), at_1mm=frame == down,
        early=early, deep=deep, insert=early | deep, terminal=terminal,
        deep_cut3=last & ~np.maximum.accumulate((frame >= past) & (height <= 3.)),
    )
    return masks


def reference(s, quantile=.85, model="w"):
    z = s["xyz"][:, 2]
    return np.median(s[model][z >= np.quantile(z, quantile)], axis=0)


def measures(w):
    return dict(force_N=np.linalg.norm(w[:, :3], axis=1), lateral_N=np.linalg.norm(w[:, :2], axis=1),
                axial_N=w[:, 2], moment_Nm=np.linalg.norm(w[:, 3:], axis=1))


def comparisons(v, absolute):
    f, side, m = v["force_N"], v["lateral_N"], v["moment_Nm"]
    hard_f = np.maximum(f, absolute["force_N"])
    hard_m = np.maximum(m, absolute["moment_Nm"])
    # Upright PEG01 only. These candidate limits are offline comparisons, never setpoints.
    shared = (side > 30) | (m > 5)
    total = (f > 50) | shared
    axial = (np.abs(v["axial_N"]) > 50) | shared
    return dict(
        low=(f <= 5) & (m <= 1), residual=(f <= 10) & (m <= 2.5),
        low_current=(f <= .35) & (m <= .04), residual_current=(f <= 2) & (m <= .75),
        force_gt5=f > 5, force_gt10=f > 10, lateral_gt5=side > 5,
        moment_gt1=m > 1, moment_gt2=m > 2, moment_gt2p5=m > 2.5, moment_gt5=m > 5,
        local=(f > 10) | (side > 5) | (m > 5), local_current=(f > 10) | (side > 5) | (m > 2),
        total50_side30=total, axial50_side30=axial, disagree50=total ^ axial,
        total50_feed10=total | (f > 10), lateral_gt30=side > 30,
        hard=(hard_f >= 80) | (hard_m >= 8), hard_current=(hard_f >= 10) | (hard_m >= 8),
        axial_near_zero=np.abs(v["axial_N"]) <= .100001, force_le0p1=f <= .100001,
    )


def runs(t, mask):
    ix = np.flatnonzero(mask)
    if len(ix):
        breaks = (np.diff(ix) != 1) | (np.diff(t[ix]) > .2)
        yield from np.split(ix, np.flatnonzero(breaks) + 1)


def max_drop_from_run_start(t, z_mm, mask):
    """Observed downward travel within each run, never across separate XY bouts."""
    return max((float(z_mm[ix[0]] - z_mm[ix].min()) for ix in runs(t, mask)), default=None)


def has_quiet_reference(s):
    """Optimistic data-coverage check. Does not validate an actual robot tare."""
    t, xyz, w = s["t"], s["xyz"], s["w"]
    high = xyz[:, 2] >= min(np.quantile(xyz[:, 2], .85), np.median(xyz[-5:, 2]) + 35.)
    for i in np.flatnonzero(high):
        j = np.searchsorted(t, t[i] + 1.)
        window = slice(i, j + 1)
        if (j == len(t) or not high[window].all() or np.ptp(xyz[window], axis=0).max() > .1
                or np.max(np.abs(s["rotation"][window] - s["rotation"][i])) > .001):
            continue
        samples = [dict(time_s=t[k], tcp_pos_m=xyz[k] / 1000, wrench_world=w[k], limited=False)
                   for k in range(i, j + 1)]
        try:
            check_free(samples, np.median(w[i:i+5], axis=0), max_gap_s=.08)
            return True
        except MotionStop:
            pass
    return False


def quantiles(values):
    percentiles = (5, 10, 25, 50, 75, 90, 95, 99, 100)
    return {f"p{q}": round(float(x), 5) for q, x in zip(percentiles, np.percentile(values, percentiles))}


def contiguous_duration(t, mask):
    return max((t[ix[-1]] - t[ix[0]] for ix in runs(t, mask)), default=-1.)


def summarize_phase(name, parts):
    """No interpolation of missing observations. Each part is one demonstration."""
    n = sum(np.count_nonzero(mask) for _, mask, _, _ in parts)
    base = dict(phase=name, demos=len(parts), samples=n)
    stats, thresholds, duration, per_demo = [], [], [], []
    for model, fraction, label in (
        ("w", .85, "relative"), ("w", None, "static"), ("w", .90, "top10"),
        ("w", .80, "top20"), ("old", .85, "archive"),
    ):
        xs = []
        for s, mask, v, _ in parts:
            if label == "relative":
                xs.append({key: value[mask] for key, value in v.items()})
            else:
                baseline = reference(s, fraction, model) if fraction else 0.
                xs.append(measures(s[model][mask] - baseline))
        for metric in xs[0]:
            values = [x[metric] for x in xs]
            stats.append(dict(**base, baseline=label, metric=metric, **quantiles(np.concatenate(values)),
                              median_of_medians=round(float(np.median([np.median(x) for x in values])), 5)))
    for key in parts[0][3]:
        hits = [np.count_nonzero(mask & c[key]) for _, mask, _, c in parts]
        sustained = [contiguous_duration(s["t"], mask & c[key]) for s, mask, _, c in parts]
        thresholds.append(dict(**base, rule=key, hits=sum(hits), percent=round(100 * sum(hits) / n, 4),
                               any_demo=np.count_nonzero(hits), span_150ms=np.count_nonzero(np.array(sustained) >= .15)))
    if name in ("search", "early", "free_slow", "deep"):
        for limit in (.5, 1., 2., 3., 4.):
            # The raw sensor has 0.1 N steps. Round sub-micronewton rotation noise at the boundary.
            spans = np.array([contiguous_duration(s["t"], mask & (v["axial_N"] < limit - 1e-6))
                              for s, mask, v, _ in parts])
            duration.append(dict(**base, axial_below_N=limit, **{
                f"span_{ms}ms": np.count_nonzero(spans >= ms / 1000.) for ms in (0, 150, 300, 500)
            }))
    for s, mask, v, c in parts:
        detail = dict(id=s["id"], phase=name, samples=np.count_nonzero(mask))
        for key, x in v.items():
            for p in (10, 50, 90, 95, 100):
                detail[f"{key}_p{p}"] = round(float(np.percentile(x[mask], p)), 5)
        for key in ("low", "residual", "force_gt10", "lateral_gt5", "local", "hard",
                    "total50_side30", "axial50_side30", "disagree50", "total50_feed10"):
            detail[f"{key}_samples"] = np.count_nonzero(mask & c[key])
        detail["xy_drop_mm"] = ""
        if name in ("search", "press_xy"):
            detail["xy_drop_mm"] = max_drop_from_run_start(s["t"], s["xyz"][:, 2], mask)
        per_demo.append(detail)
    return stats, thresholds, duration, per_demo


def analyze(records, out, profile):
    groups = defaultdict(list)
    excluded, quiet, peak, counts = {}, [], [], defaultdict(int)
    gaps, max_static, min_height = [], [], []
    for s in records:
        key = s["id"]
        if "excluded" in s:
            excluded[key] = s["excluded"]
            continue
        counts[s["trace_check"]] += 1
        counts["original_rows"] += s["original_rows"]
        counts["unique"] += s["unique"]
        counts["held"] += len(s["t"])
        gaps.extend(np.diff(s["t"]) * 1000)
        min_height.append(np.quantile(s["xyz"][:, 2], .85) - np.median(s["xyz"][-5:, 2])
                          - float(s["height_above_seat_mm"]))
        if has_quiet_reference(s):
            quiet.append(key)
        all_static = measures(s["all_w"])
        max_static.append([all_static[m].max() for m in ("force_N", "moment_Nm")])
        v = measures(s["w"] - reference(s))
        a = measures(s["w"])
        c = comparisons(v, a)
        for name, mask in phase_masks(s).items():
            if mask.any():
                groups[name].append((s, mask, v, c))
        for i in np.flatnonzero(c["hard"]):
            for j in range(max(0, i - 3), min(len(s["t"]), i + 4)):
                peak.append(dict(id=key, peak_frame=int(s["frame"][i]), frame=int(s["frame"][j]),
                                 dt_ms=round(float(s["t"][j] - s["t"][i]) * 1000, 2),
                                 static_force_N=round(float(a["force_N"][j]), 4),
                                 **{k: round(float(x[j]), 4) for k, x in v.items()}))
    require(groups, "no complete demonstrations")
    metadata = dict(profile=profile, excluded=excluded, counts=dict(counts), gap_ms=quantiles(gaps),
                    min_top15_height_over_reference_mm=round(float(min(min_height)), 4),
                    quiet_window_ids=quiet, max_all_static_N_Nm=np.max(max_static, axis=0).round(5).tolist(),
                    hard_peak_neighbours=peak)
    out.mkdir(exist_ok=True, parents=True)
    (out / "summary.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")
    tables = ([], [], [], [])
    for name, parts in groups.items():
        for table, result in zip(tables, summarize_phase(name, parts), strict=True):
            table.extend(result)
    for name, table in zip(("distribution", "thresholds", "duration", "by_demo"), tables):
        if table:
            dump_table(out / f"{name}.csv", table)
    plot = Path(__file__).with_name("teleop_plot.html").read_text(encoding="utf-8")
    chart_data = {}
    for row in tables[0]:
        if row["baseline"] == "relative":
            chart_data.setdefault(row["phase"], {})[row["metric"]] = [
                row[q] for q in ("p10", "p50", "p95", "p99", "p100")
            ]
    for row in tables[1]:
        chart_data[row["phase"]][row["rule"]] = [
            row[q] for q in ("percent", "any_demo", "span_150ms", "demos", "samples")
        ]
    payload = json.dumps(chart_data, default=int, allow_nan=False, separators=(",", ":"))
    (out / "index.html").write_text(plot.replace("/* DATA */", payload), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, required=True, help="directory containing datasets/ and derived/")
    ap.add_argument("--phases", type=Path, required=True, help="PEG01 contact_phases directory")
    ap.add_argument("--out", type=Path, required=True, help="output directory for aggregate results")
    args = ap.parse_args()
    calibration = Calibration()
    analyze(episodes(args.root, args.phases, calibration), args.out, calibration.profile)


if __name__ == "__main__":
    main()
