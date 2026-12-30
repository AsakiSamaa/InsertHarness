"""Fit the FINEST wrist image from public RGB-D and gripper telemetry only.

Adapted from Fast-RUA experiments/servo_insertion/perception.py. The original
1280 x 960 renderer, colour ranges, pixel regions and a horizontal table are
assumptions of this algorithm. Lengths use mm except the camera transform (m).
The original observe() returns the numerical fit for offline comparisons.
measure() reports each visible feature separately, without commanding motion.
"""

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from . import shape_axis as af

UP = af.UP


def level(vec):
    cross = np.cross(vec, UP)
    if np.linalg.norm(cross) < 1e-10:
        return np.eye(3)
    return Rotation.from_rotvec(af.unit(cross) * np.arccos(np.clip(vec[2], -1, 1))).as_matrix()


def radians_mod(theta, period):
    return (theta + 0.5 * period) % period - 0.5 * period


def contours(mask, tree=cv2.RETR_EXTERNAL):
    return cv2.findContours(mask.astype("uint8"), tree, cv2.CHAIN_APPROX_NONE)[0]


def centroid(poly):
    m = cv2.moments(np.ascontiguousarray(poly, dtype="float32"))
    if m["m00"] < 0.1:
        raise ValueError("tiny contour")
    return np.array([m["m10"], m["m01"]]) / m["m00"]


def line_orientation(xy):
    pts = xy - xy.mean(0)
    # Take the major axis of the minimum area bounding rectangle.
    box = cv2.boxPoints(cv2.minAreaRect(np.ascontiguousarray(pts, dtype="float32")))
    d = np.diff(box, axis=0)
    lengths = np.linalg.norm(d, axis=1)
    long = d[lengths.argmax()]
    return float(np.arctan2(long[1], long[0])), lengths.max() / lengths.min()


def polygon(pts):
    """Estimate section symmetry and outward normal, without a known radius."""
    q = pts - centroid(pts)
    a = np.arctan2(q[:, 1], q[:, 0])
    r = np.linalg.norm(q, axis=1)
    trials = [(np.std(r), 0, 0.0, r.mean())]
    for n in (3, 4, 5, 6, 8):
        grid = np.linspace(-np.pi / n, np.pi / n, 181)[:-1]
        d = r[:, None] * np.cos(radians_mod(a[:, None] - grid, 2 * np.pi / n))
        err = d.std(axis=0)
        i = err.argmin()
        trials.append((err[i], n, grid[i], d[:, i].mean()))
    return min(trials)


class View:
    def __init__(self, f, hand):
        if f["depth_mm"].shape != (960, 1280) or f["rgb"].shape != (960, 1280, 3):
            raise ValueError("FINEST wrist fit expects aligned 1280 x 960 RGB and optical depth")
        self.K = np.asarray(f["K"])
        self.d = f["depth_mm"].astype(float)
        self.img = cv2.cvtColor(f["rgb"], cv2.COLOR_RGB2BGR)
        self.grip = np.array(hand["grip_mm"])
        self.hand = Rotation.from_rotvec(hand["hand_delta_deg"], degrees=True).as_matrix()
        self.camera = f["T_world_camera"][:3, 3] * 1000
        self.rot = af.align_camera(
            self.img, self.d, dict(K=self.K, right_down_forward=f["T_world_camera"][:3, :3].T), hand
        )[-1]
        self.proj = self.rot @ np.linalg.inv(self.K)
        self.gold = af.stripe(self.img)
        self.channel = cv2.split(self.img.astype(np.int16))

    def rays(self, uv):
        return np.c_[uv, np.ones(len(uv))] @ self.proj.T

    def project(self, uv, normal, h):
        rays = self.rays(uv)
        return self.camera + rays * ((h - self.camera @ normal) / (rays @ normal))[:, None]

    def points(self, uv):
        z = self.d[uv[:, 1], uv[:, 0]]
        ok = z > 0
        return self.camera + self.rays(uv[ok]) * z[ok, None]

    def heights(self, box):
        x0, y0, x1, y1 = box
        v, u = np.mgrid[y0:y1, x0:x1]
        return self.camera[2] + self.d[y0:y1, x0:x1] * (u * self.proj[2, 0] + v * self.proj[2, 1] + self.proj[2, 2])


def refine_opening(view, uv, z):
    # Split the dominant rim colours from the interior. Reject contour merges at shadows.
    x, y, w, h = cv2.boundingRect(uv.astype("int32"))
    pad = 8
    x -= pad
    y -= pad
    if x < 0 or y < 0 or y + h + 2 * pad > view.img.shape[0] or x + w + 2 * pad > view.img.shape[1]:
        return view.project(uv, UP, z)[:, :2]
    patch = view.img[y : y + h + 2 * pad, x : x + w + 2 * pad]
    filled = np.zeros(patch.shape[:2], "uint8")
    cv2.fillPoly(filled, [(uv - [x, y]).astype("int32")], 1)
    ring = cv2.dilate(filled, np.ones((13, 13), "uint8")) - cv2.dilate(filled, np.ones((5, 5), "uint8"))
    samples = patch[ring == 1].astype(float)
    rest = np.ones(len(samples), bool)
    rim = np.zeros(filled.shape, bool)
    for _ in range(3):
        if rest.sum() < len(samples) * 0.06:
            break
        hist, nn = np.unique(samples[rest], axis=0, return_counts=True)
        color = hist[nn.argmax()]
        if nn.max() < len(samples) * 0.025:
            break
        rest &= abs(samples - color).max(1) > 1
        rim |= abs(patch - color).max(2) <= 1
    for c in sorted(contours(~rim), key=cv2.contourArea, reverse=True):
        xx, yy, ww, hh = cv2.boundingRect(c)
        if (
            min(xx, yy) > 0
            and xx + ww < filled.shape[1]
            and yy + hh < filled.shape[0]
            and 0.45 < cv2.contourArea(c) / max(1, cv2.contourArea(uv)) < 1.6
        ):
            uv = c[:, 0] + [x, y]
            break
    return view.project(uv, UP, z)[:, :2]


def estimate_socket_pose(view):
    # Detect enclosed depth discontinuities within planar, elevated regions.
    x0, y0 = 120, 450
    z = view.heights((x0, y0, 1120, 955))
    zz = cv2.medianBlur(z.astype("float32"), 5)
    heights = zz[::3, ::3].reshape(-1)
    heights = heights[(heights < view.grip[2]) & (heights > view.grip[2] - 350)]
    hist, edges = np.histogram(heights, np.arange(np.floor(view.grip[2]) - 350, np.ceil(view.grip[2]) + 1))
    modes = []
    for idx in np.argsort(-hist):
        if hist[idx] < 240:
            break
        h = edges[idx] + 0.5
        if any(abs(h - a) < 2.5 for a in modes):
            continue
        modes.append(h)
        top = abs(zz - h) < 1.0
        height = float(np.median(zz[top]))
        flat = (abs(zz - height) < 0.70).astype("uint8")
        flat = cv2.morphologyEx(flat, cv2.MORPH_CLOSE, np.ones((3, 3), "uint8"))
        cs, hierarchy = cv2.findContours(flat, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
        for idx in sorted(range(len(cs)), key=lambda i: -cv2.contourArea(cs[i])):
            face = cs[idx]
            if cv2.contourArea(face) < 3000 or hierarchy[0, idx, 2] < 0:
                continue
            x, y, w, height_px = cv2.boundingRect(face)
            if min(x, y) < 1 or x + w >= zz.shape[1] or y + height_px >= zz.shape[0]:
                continue
            openings = []
            for i, c in enumerate(cs):
                if hierarchy[0, i, 3] != idx or cv2.contourArea(c) < 45:
                    continue
                pt = np.rint(centroid(c[:, 0])).astype(int)
                if np.linalg.norm((pt - [x + w / 2, y + height_px / 2]) / [w, height_px]) > 0.37:
                    continue
                if zz[pt[1], pt[0]] >= height - 0.2:
                    continue
                openings.append(c[:, 0] + np.int32([x0, y0]))
            if len(openings) not in (1, 2):
                continue
            outlines = [refine_opening(view, c, height) for c in openings]
            depths = [view.project(c, UP, height)[:, :2] for c in openings]
            centers = np.array([centroid(poly) for poly in depths])
            rgb_xy = np.mean([centroid(poly) for poly in outlines], axis=0)
            xy = centers.mean(axis=0)
            rim = view.project(face[:, 0] + [x0, y0], UP, height)[:, :2]
            edge, _ = line_orientation(rim)
            # A depth threshold moves the contour inward on the wall facing the camera.
            # Empirical subpixel correction in this renderer, scaled by the measured plane depth.
            centre_px = np.mean(openings[0], axis=0)
            correction = np.diff(view.project([centre_px, centre_px - [0.3, 0.8]], UP, height), axis=0)[0, :2]
            xy = xy + correction
            if np.linalg.norm(rgb_xy - xy) < 0.35:
                xy = 0.5 * (xy + rgb_xy)
            if len(openings) == 2:
                v = centers[1] - centers[0]
                angle = np.arctan2(v[1], v[0]) + np.pi / 2
                n = 2
            elif view.gold is None:
                angle, _ = line_orientation(outlines[0])
                n = 2
            else:
                _, n, angle, _ = polygon(depths[0])
            # Snap to a measured fixture edge only if it agrees with the measured opening.
            if n:
                step = radians_mod(edge - angle, np.pi / 2)
                if abs(step) < np.deg2rad(4):
                    angle += step
            return dict(
                rim=rim,
                depth_xy=depths,
                center=np.r_[xy, height],
                sides=n,
                yaw=float(angle),
                outlines=outlines,
                fixture_yaw=edge,
            )
    raise ValueError("No enclosed opening")


def cap(view, axis):
    """Find a plane parallel to the held end surface using appearance and optical depth."""
    b, g, r = view.channel
    masks = (
        [(r > 1.3 * b) & (g > 1.2 * b) & (r > 60)]
        if view.gold
        else [(b >= 45) & (b < 60) & (b > r * 1.16), (b > 145) & (b < 190) & (b > r + 2)]
    )
    for mask in masks:
        crop = mask[230:395, 650:1000]
        for c in sorted(contours(crop), key=cv2.contourArea, reverse=True):
            x, y, w, h = cv2.boundingRect(c)
            if cv2.contourArea(c) < 400 or not 75 < x + w / 2 < 240 or y < 1:
                continue
            # A flat top has nearly uniform colour, unlike the front and bevels.
            v, u = np.where(crop)
            sel = (u > x + 0.23 * w) & (u < x + 0.77 * w) & (v >= y) & (v < y + min(20, 0.55 * h))
            pts = np.c_[u[sel] + 650, v[sel] + 230]
            if len(pts) < 80:
                continue
            col, count = np.unique(view.img[pts[:, 1], pts[:, 0]].astype(float), axis=0, return_counts=True)
            color = col[count.argmax()]
            ok = (abs(view.img[230:395, 650:1000].astype(float) - color).max(2) <= 1) & crop
            va, ua = np.mgrid[230:395, 650:1000]
            rays = np.stack([ua, va, np.ones_like(va)], -1) @ view.proj.T
            heights = (rays @ axis) * view.d[230:395, 650:1000]
            local = cv2.medianBlur(heights.astype("float32"), 5)
            hm = np.median(local[ok & (va < 230 + np.where(ok)[0].min() + 16)])
            ok &= abs(local - hm) < 1.0
            ok = cv2.morphologyEx(ok.astype("uint8"), cv2.MORPH_CLOSE, np.ones((3, 3), "uint8")) > 0
            for t in sorted(contours(ok), key=cv2.contourArea, reverse=True):
                x, y, w, h = cv2.boundingRect(t)
                if cv2.contourArea(t) < 360 or not 75 < x + w / 2 < 240 or y < 1:
                    continue
                inside = np.zeros_like(crop, dtype="uint8")
                cv2.drawContours(inside, [t], -1, 1, -1)
                iv, iu = np.where(cv2.erode(inside, np.ones((3, 3), "uint8")) & ok)
                pts = view.points(np.c_[iu + 650, iv + 230])
                hh = pts @ axis
                if len(hh) < 100 or np.median(abs(hh - np.median(hh))) > 0.65:
                    continue
                height = np.median(hh)
                poly = view.project(t[:, 0] + [650, 230], axis, height)
                return poly
    raise ValueError("No cap")


def side_heading(view, vec):
    # Estimate the tangent in the most populated constant-albedo face.
    rows, bounds = view.gold
    lo = int(np.quantile(rows, 0.18))
    hi = rows[-1]
    b, g, r = view.channel
    vv, uu = np.where((r[lo:hi] > 1.3 * b[lo:hi]) & (g[lo:hi] > 1.2 * b[lo:hi]) & (r[lo:hi] > 60))
    vv += lo
    if not len(vv):
        raise ValueError("no visible planar side")
    col, cnt = np.unique(view.img[vv, uu].astype(float), axis=0, return_counts=True)
    color = col[cnt.argmax()]
    keep = abs(view.img[vv, uu] - color).max(1) < 2
    u, v = uu[keep], vv[keep]
    if len(v) < 160:
        raise ValueError("no visible planar side")
    ok = view.d[v, u] > 0
    uv = np.c_[u[ok], v[ok]]
    rays = view.rays(uv) @ level(vec).T
    # On a planar side, the inverse depth is linear in the transverse rays.
    inv = 1 / view.d[v[ok], u[ok]]
    mask = np.ones(len(inv), bool)
    for _ in range(4):
        normal = np.linalg.lstsq(rays[mask, :2], inv[mask], rcond=None)[0]
        mask = abs(1 / (rays[:, :2] @ normal) - 1 / inv) < 1.7
    if mask.sum() < 150:
        raise ValueError("too few side samples")
    return float(np.arctan2(-normal[1], -normal[0]))


def _shaft(view):
    region = view.gold or af.casing(view.img)
    vec = af.unit(view.rot @ af.axis(view.d, view.K, *region))
    if vec[2] < 0.90:
        raise ValueError("inconsistent shaft fit")
    top = cap(view, vec)
    leveled = top @ level(vec).T
    flat = leveled[:, :2]
    point = level(vec).T @ np.r_[centroid(flat), leveled[:, 2].mean()]
    anchor = point + vec * (view.grip[2] - point[2]) / vec[2]
    return dict(axis=vec, anchor=anchor, cap=point, span=float(np.mean(np.ptp(flat, 0)))), flat


def _heading(view, held, flat, n):
    vec = held["axis"]
    if n == 2:
        heading, _ = line_orientation(flat)
    elif n in (3, 4, 5, 6, 8):
        heading = side_heading(view, vec)
    else:
        heading = 0.0
    return heading


def estimate_in_hand_pose(view, socket):
    held, flat = _shaft(view)
    n = socket["sides"]
    return dict(held, heading=_heading(view, held, flat, n), sides=n)


def estimate_tip_pose(view, held):
    """Intersect the reconstructed axis with a visible terminal cross section."""
    b, g, r = view.channel
    gold = (r > 1.30 * b) & (g > 1.2 * b) & (r > 50)
    if view.gold or held["span"] > 25:
        mask = gold
    else:
        mask = (b > 70) & (b < 180) & (b > r * 1.07) & (g > r)
    cut = mask[456:740, 690:925]
    count, labels, stats, _ = cv2.connectedComponentsWithStats(cut.astype("uint8"))
    candidates = [i for i in range(1, count) if stats[i, 0] > 1 and stats[i, 4] > 6]
    candidates = sorted(candidates, key=lambda i: -stats[i, 4])[: 2 if held["span"] > 25 else 1]
    y, x = np.where(np.isin(labels, candidates))
    x += 690
    y += 456
    pts = view.points(np.c_[x, y])
    anchor = held["anchor"]
    vec = held["axis"]
    q = pts - anchor
    height = -q @ vec
    support = (np.linalg.norm(q + height[:, None] * vec, axis=1) < held["span"] * 1.25) & (height > 0)
    if support.sum() < 2:
        raise ValueError("tip obscured")
    extent = height[support]
    length = np.percentile(extent, 99.4)
    # Use the last visible edge rather than the noisiest single depth sample.
    if not 7 < length < 110:
        raise ValueError("implausible visible tip extent")
    tip = anchor - vec * length
    if held["span"] > 25 and len(candidates) == 2:
        # Both pin centres constrain the component perpendicular to the view.
        centres = []
        for i in candidates:
            v, u = np.where(labels == i)
            centres.append([690 + np.mean(u), 456 + np.mean(v)])
        xy = view.project(centres, UP, tip[2]).mean(axis=0)
        lateral = af.unit(np.cross(UP, view.rot[:, 2]))
        tip += 0.5 * lateral * ((xy - tip) @ lateral)
    return dict(tip=tip, length=float(length), support=int(len(extent)))


def estimate_relative_pose(view, socket, held, tip):
    n = socket["sides"]
    turn = radians_mod(socket["yaw"] - held["heading"], 2 * np.pi / n) if n else 0.0
    align = Rotation.from_euler("z", turn).as_matrix() @ level(held["axis"])
    lever = tip["tip"] - view.grip
    grip_target = socket["center"] - align @ lever
    desired = align @ view.hand
    return dict(
        tip_mm=tip["tip"],
        opening_mm=socket["center"],
        axis=held["axis"],
        section=n,
        socket_yaw_deg=float(np.rad2deg(socket["yaw"])),
        part_yaw_deg=float(np.rad2deg(held["heading"])),
        correction_deg=Rotation.from_matrix(desired).as_rotvec(degrees=True),
        lever_mm=view.hand.T @ lever,
        goal_mm=grip_target,
        support=tip["support"],
        span_mm=held["span"],
        shift_mm=socket["center"] - tip["tip"],
    )


def observe(f, hand):
    v = View(f, hand)
    socket = estimate_socket_pose(v)
    held = estimate_in_hand_pose(v, socket)
    tip = estimate_tip_pose(v, held)
    result = estimate_relative_pose(v, socket, held, tip)
    if np.linalg.norm(result["correction_deg"][:2]) > 13 or abs(result["correction_deg"][2]) > 30:
        raise ValueError("uncertain rotation")
    return result


def measure(wrist, hand):
    """Return JSON-ready measurements, retaining usable parts of incomplete fits.

    Coordinates are world XYZ. The lever uses the reference hand attitude.
    Section is rotational symmetry order (0 round, 2 connector or twin opening).
    Yaw is only meaningful modulo section symmetry. The visible extent is a
    sensor estimate, which may be shorter than the physical shaft at contact.
    """
    issues = {}
    out = dict(socket=None, held=None, tip=None, relative=None, issues=issues)

    def fit(field, func, *args):
        try:
            with np.errstate(divide="raise", invalid="raise", over="raise"):
                return func(*args)
        except (ValueError, np.linalg.LinAlgError, FloatingPointError, cv2.error) as exc:
            issues[field] = str(exc)
            return None

    view = fit("view", View, wrist, hand)
    if view is None:
        return out
    socket = fit("socket", estimate_socket_pose, view)
    if socket is not None:
        n = socket["sides"]
        out["socket"] = dict(
            center_mm=socket["center"].tolist(), section=int(n), openings=len(socket["depth_xy"]),
            yaw_deg=float(np.rad2deg(socket["yaw"])) if n else None,
        )
    shaft = fit("held", _shaft, view)
    if shaft is None:
        return out
    held, flat = shaft
    info = out["held"] = dict(
        axis=held["axis"].tolist(), anchor_mm=held["anchor"].tolist(),
        cap_mm=held["cap"].tolist(), span_mm=held["span"], yaw_deg=None,
    )
    if socket is not None and n:
        heading = fit("held_yaw", _heading, view, held, flat, n)
        if heading is not None:
            info["yaw_deg"] = float(np.rad2deg(heading))
    tip = fit("tip", estimate_tip_pose, view, held)
    if tip is not None:
        xyz = tip["tip"]
        out["tip"] = dict(
            tip_mm=xyz.tolist(), length_mm=tip["length"], support=tip["support"],
            lever_mm=(view.hand.T @ (xyz - view.grip)).tolist(),
        )
        if socket is not None:
            out["relative"] = dict(shift_mm=(socket["center"] - xyz).tolist())
    return out


def measure_scene(scene, frames=None):
    """Use one measured frame pair and simultaneous public gripper telemetry.

    Pass frames only when already acquired at this pose. Never requests clean
    rendering, evaluates success or looks up the fixture or held object state.
    """
    if frames is None:
        frames = scene.sense()
    rot = scene.rot
    hand = dict(
        grip_mm=(scene.pos * 1000).round(4).tolist(),
        hand_delta_deg=(rot * scene.rest.inv()).as_rotvec(degrees=True).round(4).tolist(),
        grip_axes=rot.as_matrix().T.round(6).tolist(),
    )
    return measure(frames["wrist"], hand)
