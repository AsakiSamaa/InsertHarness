"""Synchronized, rectified Gemini RGB-D pairs in the JAKA base frame."""
import time
from argparse import Namespace
from contextlib import ExitStack, contextmanager

import cv2
import numpy as np
from src.vision import bbox, circle_fit, lingbot
from src.control.jaka import GeminiBuffer, PoseHistoryUnavailable
from src.vision.station_vision import StationCameras, StationVision
from src.vision.capture import CaptureWarning

from harness.core.robot_results import MaskList
from tools.vision.cameras import Camera
from tools.vision.rgbd import DepthView
from tools.vision.sam3_client import Sam3Client

NAMES = {"external": "over_shoulder", "wrist": "wrist"}
ROLES = {name: role for role, name in NAMES.items()}


@contextmanager
def open_streams(calibration, rec):
    """Use GelloJaka stream initialization and the station's synchronized RGB-D buffers."""
    import pyorbbecsdk as ob
    from src.drivers.camera.check_cameras import Capture
    from src.drivers.camera.recording import camera_metadata
    from src.drivers.camera.metadata import metadata_from_frame

    ob.Context.set_logger_to_file(ob.OBLogLevel.INFO, str(rec.dir.resolve()) + "/")
    context = ob.Context()
    devices = context.query_devices()
    indices = {devices.get_device_serial_number_by_index(i): i for i in range(devices.get_count())
               if devices.get_device_pid_by_index(i) == 0x0840}
    streams, buffers = {}, {}
    with ExitStack() as stack:
        for role, serial in calibration.cfg["cameras"].items():
            if serial not in indices:
                raise RuntimeError(f"missing configured {role} Gemini {serial}")
            device = devices.get_device_by_index(indices[serial])
            if not device.is_global_timestamp_supported():
                raise RuntimeError(f"{role} has no Gemini global clock")
            device.enable_global_timestamp(True)
            stack.callback(device.enable_global_timestamp, False)
            w, h, fps = calibration.eyes[role].profile
            cam = Capture(device, Namespace(width=w, height=h, fps=fps))
            # Capture.start waits for 10 real RGB frames, applies the per-serial
            # wrist_color_lock.json and discards 5 settling frames before returning.
            stack.callback(cam.stop)
            cam.start()
            streams[role] = cam

        time.sleep(1)  # Preserve the station's global-clock warmup.
        for role, cam in streams.items():
            meta = camera_metadata(cam)
            if role == "wrist":
                with cam.lock:
                    frame = cam.frames.get("color")
                rec.event(dict(kind="wrist_color", serial=meta["serial"],
                               readback=meta.get("manual_color_controls"),
                               frame=metadata_from_frame(frame, ob) if frame is not None else {}))
            buffers[role] = GeminiBuffer(meta, lambda _, received: received, None)
            cam.record_sink = buffers[role]
            stack.callback(setattr, cam, "record_sink", None)
        yield buffers
        for cam in streams.values():
            if cam.errors:
                raise RuntimeError(cam.errors[0])


class Segmenter:
    """Fast-RUA text/point SAM is lazy, independent of station box segmentation."""
    def __init__(self, url, vision):
        self.url, self.vision, self.remote = url, vision, None

    def health(self):
        return {"ok": self.vision is not None, "backend": "station"}

    def segment(self, image, **prompt):
        if self.remote is None:
            self.remote = Sam3Client(self.url)
        return self.remote.segment(image, **prompt)

    def service_box(self, image, box):
        x, y, r, b = box
        items = self.segment(image, box=(x, y, r - 1, b - 1))
        if not items:
            raise ValueError("no SAM mask")
        item = max(items, key=lambda seg: seg.score)
        return item.mask.astype(bool), item.score

    def close(self):
        if self.remote is not None:
            self.remote.close()


class CalibratedCameras:
    def __init__(self, stack, calibration, controller, rec, attach, buffers):
        self.port, self.rec, self.attach = controller, rec, attach
        self.eyes = calibration.eyes
        self.observation = calibration.observation
        self.job = calibration.cfg["job"]
        self.source = StationCameras(buffers, calibration.cfg, controller.pose_at)
        self.vision = StationVision(rec.dir, controller.guard)
        stack.callback(self.vision.close)
        self.frames, self.cache = {}, {}
        self.seq = self.annotation = 0
        self.last_warning = None

    def diagnose(self):
        """When robot packets are missing, check wrist optics in flange coordinates only."""
        report = {}
        deadline = time.monotonic() + 2
        for role, buf in self.source.items():
            try:
                while buf.pair is None and time.monotonic() < deadline:
                    time.sleep(.01)
                # Identity means output in the calibration's parent frame, never a base estimate.
                buf.pose_at = lambda stamp: (stamp, np.eye(4))
                frame = buf.view().frame(self.eyes[role])
                z = frame["depth_m"]
                v, u = np.nonzero(z > 0)
                i = len(v) // 2
                camera = Camera.from_cv(role, frame["K"], frame["T_world_camera"], *z.shape[::-1])
                origin, ray = camera.ray((u[i], v[i]))
                uv = camera.pixel(origin + ray * z[v[i], u[i]])
                self.rec.frames("diagnostic", {role: frame["rgb"]})
                report[role] = dict(valid_depth=len(u), shape=frame["rgb"].shape,
                                    frame="base" if role == "external" else "flange",
                                    roundtrip_px=float(np.linalg.norm(np.asarray(uv) - [u[i], v[i]])))
            except Exception as exc:
                report[role] = dict(error=str(exc))
        return report

    def capture(self):
        started = time.monotonic()
        views = self.source.synchronized_views(self.port.guard)
        if isinstance(views, CaptureWarning):
            return self._warning(views)
        try:
            frames = {r: view.frame(self.eyes[r]) for r, view in views.items()}
            self.nominal_from_fitted = np.eye(4)
            if getattr(self, "observation", None) is not None:
                alignment = self.observation.align(views, frames, self.port.joints_at)
                self.nominal_from_fitted = alignment["nominal_from_fitted"]
                self.rec.event(dict(kind="camera_alignment", seq=self.seq + 1, **alignment))
        except (PoseHistoryUnavailable, cv2.error) as exc:
            return self._warning(CaptureWarning("exposure_unavailable", time.monotonic() - started,
                                                detail=str(exc)[:180]))
        self.seq += 1
        cache = {}
        for role, frame in frames.items():
            cam = NAMES[role]
            z = frame["depth_m"]
            h, w = z.shape
            camera = Camera.from_cv(cam, frame["K"], frame["T_world_camera"], w, h)
            cache[cam] = DepthView(cam, frame["rgb"], z, camera, np.zeros_like(z, bool),
                                   step=self.port.step, frame_id=f"pair-{self.seq}-{cam}")
        self.frames, self.cache = frames, cache
        self.last_warning = None
        if getattr(self, "structured_capture", False):
            self.capture_info = dict(
                seconds=time.monotonic() - started, seq=self.seq, synchronized=True,
                calibration=self.vision_calibration(),
                exposure={k: [v.rgb_time, v.depth_time, v.pose_time] for k, v in views.items()},
                jaw_at_wrist_exposure=views["wrist"].base_T_flange @ self.port.tip,
            )
            if getattr(self, "on_observation", None) is not None:
                self.on_observation(self)
        self.rec.frames(f"pair-{self.seq}", {k: v.image for k, v in cache.items()})
        self.rec.event(dict(kind="pair", seq=self.seq, cell=self.port.cell, turn=self.port.turn,
                            views={r: dict(time_s=f["time_s"], K=f["K"], pose=f["T_world_camera"],
                                           mean_gray=float(cv2.cvtColor(f["rgb"], cv2.COLOR_RGB2GRAY).mean()),
                                           valid=int((f["depth_m"] > 0).sum())) for r, f in frames.items()}))
        return cache

    def _warning(self, warning):
        self.last_warning = warning
        self.rec.event(dict(kind="capture_warning", **warning.as_dict()))
        return warning

    def vision_calibration(self):
        versions = {k: eye.sha256 for k, eye in self.eyes.items()}
        if getattr(self, "observation", None) is not None:
            versions["observation_model"] = self.observation.sha256
        return versions

    def tracking_views(self):
        """Static-scene reprojections need a common base across wrist poses."""
        from dataclasses import replace

        tracked = dict(self.cache)
        for role, frame in self.frames.items():
            if "fitted_base_T_camera" in frame:
                name = NAMES[role]
                view = tracked[name]
                height, width = view.depth.shape
                camera = Camera.from_cv(name, frame["K"], frame["fitted_base_T_camera"], width, height)
                tracked[name] = replace(view, camera=camera)
        return tracked

    def complete(self, cam):
        frame = self.frames[ROLES[cam]]
        stats = lingbot.complete(frame, self.vision.predict)
        self.cache[cam].depth = frame["depth_m"]
        return dict(stats, cam=cam, measured=int((frame["measured_depth_m"] > 0).sum()),
                    frame_id=self.cache[cam].frame_id)

    def overlay(self, role, box, mask, item, label, *, images=None):
        image = self.frames[role]["rgb"].copy()
        left, t, r, b = box
        cv2.rectangle(image, (left, t), (r-1, b-1), (255, 200, 20), 2)
        if mask is not None:
            edges, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(image, edges, -1, (0, 255, 220), 2)
        if item:
            xy = tuple(np.rint(item["center_px"]).astype(int))
            cv2.drawMarker(image, xy, (255, 30, 90), cv2.MARKER_CROSS, 19, 2)
        self.annotation += 1
        name = f"fit-{self.annotation}"
        if images is not None:
            images[role] = image
        self.rec.frames(name, {role: image})
        self.attach(name, image, f"{role} {label}, {item.get('measured_pixels', 0)} measured pixels")
        return f"frames/{name}_{role}.jpg"

    def locate(self, scene, label, boxes, method):
        """Keep per-view evidence even when the upstream consensus is negative."""
        method = {"auto": "sam2", "circle_fit": "circle", "coarse": "bbox", "box": "bbox",
                  "sam2.1": "sam2", "sam3": "sam"}.get(method, method)
        if method not in ("sam2", "sam", "circle", "bbox") or not boxes:
            raise ValueError("specify boxes and method sam2, sam, circle or bbox")
        if method == "circle" and label not in ("peg", "hole"):
            raise ValueError("circle requires peg or hole")
        views, masks, issues, overlays, counts = {}, MaskList(), [], {}, {}
        masks.overlays = {}
        for cam, values in boxes.items():
            role, view = ROLES[cam], self.cache[cam]
            frame = self.frames[role]
            h, w = view.depth.shape
            left, t, r, b = box = tuple(map(int, values))
            if not (0 <= left < r <= w and 0 <= t < b <= h):
                raise ValueError(f"{cam} box must be within {w}x{h}")
            counts[role] = int((frame["measured_depth_m"][t:b, left:r] > 0).sum())
            pixels = {}
            try:
                if method == "circle":
                    item = circle_fit.measure_circle(frame, box, label)
                    disk = np.zeros((h, w), np.uint8)
                    directions = circle_fit._DIRECTIONS
                    ring = item["center_mm"] + np.column_stack(
                        (directions * item["radius_mm"], np.zeros(len(directions))))
                    outline = np.rint(circle_fit._project(frame, ring)).astype(np.int32)
                    cv2.fillConvexPoly(disk, outline, 1)
                    pixels[role] = disk.astype(bool)
                else:
                    segment = {"sam2": self.vision.segment, "sam": scene.sam.service_box,
                               "bbox": None}[method]
                    item = bbox._measure(frame, box, label, segment, pixels, role)
                views[role] = item
            except (ValueError, RuntimeError) as exc:
                issues.append(f"{role}: {exc}")
            item = views.get(role, {})
            mask = pixels.get(role)
            overlays[role] = self.overlay(role, box, mask, item, label, images=masks.overlays)
            if mask is not None and mask.any():
                masks.append(scene.register(view, mask, label, item.get("score") or 1.,
                                            dict(box=box, method=method)))
                masks[-1].overlay = masks.overlays[role]
        if method != "bbox" and label in ("peg", "hole"):
            report = bbox.compare_views(views, issues, label, self.job)
        else:
            report = dict(views=views, issues=issues, accepted=False)
            if len(views) == 2:
                a, b = views.values()
                d = a["center_mm"] - b["center_mm"]
                report.update(difference_mm=np.linalg.norm(d), xy_difference_mm=np.linalg.norm(d[:2]))
        report.update(method=method, label=label, overlays=overlays, valid_depth_pixels=counts,
                      pair=self.seq)
        if views:
            # A diagnostic estimate remains available for a single view or disagreement.
            for key in ("center_mm", "radius_mm", "support_z_mm"):
                if all(key in v for v in views.values()):
                    report.setdefault(key, np.mean([v[key] for v in views.values()], axis=0))
            if "support_z_mm" in report:
                report.setdefault("peg_length_mm", report["center_mm"][2] - report["support_z_mm"])
        self.rec.event(dict(kind="localize", **report))
        masks.report = report
        for mask in masks:
            mask.report = report
        return masks
