"""Gemini capture and per-serial color controls."""
import threading
import time

import cv2
import numpy as np
import pyorbbecsdk as ob


def selected_devices(devices, model):
    """Select this workspace's USB models without opening other cameras."""
    if model == 'all':
        return selected_devices(devices, '336L') + selected_devices(devices, '305')
    pid, expected = {'336L': (0x0807, 2), '305': (0x0840, 1)}[model]
    indices = [i for i in range(devices.get_count())
               if devices.get_device_pid_by_index(i) == pid]
    if len(indices) != expected:
        raise RuntimeError(f'expected {expected} Gemini {model} camera(s), found {len(indices)}')
    return indices


def profile_description(profile):
    return dict(width=profile.get_width(), height=profile.get_height(),
                fps=profile.get_fps(), format=str(profile.get_format()))


def color_to_bgr(color):
    raw = np.asanyarray(color.get_data())
    fmt = color.get_format()
    h, w = color.get_height(), color.get_width()
    if fmt == ob.OBFormat.MJPG:
        bgr = cv2.imdecode(raw.reshape(-1), cv2.IMREAD_COLOR)
    elif fmt == ob.OBFormat.RGB:
        bgr = cv2.cvtColor(raw.reshape(h, w, 3), cv2.COLOR_RGB2BGR)
    elif fmt == ob.OBFormat.YUYV:
        bgr = cv2.cvtColor(raw.reshape(h, w, 2), cv2.COLOR_YUV2BGR_YUY2)
    else:
        raise RuntimeError(f'unsupported color format: {fmt}')
    if bgr is None or bgr.shape != (h, w, 3):
        raise RuntimeError('color frame decoding failed')
    return bgr


def select_profile(pipeline, sensor, width, height, fps):
    formats = ([ob.OBFormat.MJPG, ob.OBFormat.RGB, ob.OBFormat.YUYV]
               if sensor == ob.OBSensorType.COLOR_SENSOR else [ob.OBFormat.Y16])
    profiles = pipeline.get_stream_profile_list(sensor)
    for fmt in formats:
        try:
            return profiles.get_video_stream_profile(width, height, fmt, fps)
        except ob.OBError:
            pass
    raise RuntimeError(f'{sensor}: requested {width}x{height}@{fps} profile unavailable')


class Capture:
    def __init__(self, device, args):
        self.device = device
        info = device.get_device_info()
        self.report = dict(name=info.get_name(), serial=info.get_serial_number(),
                           uid=info.get_uid(), firmware=info.get_firmware_version(),
                           connection=info.get_connection_type())
        self.pipeline = ob.Pipeline(device)
        self.config = ob.Config()
        self.report['profiles'] = {}
        for sensor, name in [(ob.OBSensorType.COLOR_SENSOR, 'color'),
                             (ob.OBSensorType.DEPTH_SENSOR, 'depth')]:
            profile = select_profile(self.pipeline, sensor, args.width, args.height, args.fps)
            self.config.enable_stream(profile)
            self.report['profiles'][name] = profile_description(profile)
        self.config.set_frame_aggregate_output_mode(ob.OBFrameAggregateOutputMode.FULL_FRAME_REQUIRE)
        self.lock = threading.Lock()
        self.measuring = False
        self.started = False
        self.frames = {}
        self.stats = {}
        self.errors = []
        self.record_sink = None
        self.sync_sink = None  # Optional sync trial; consumes this existing SDK owner.

    def callback(self, frames):
        sync_sink = self.sync_sink
        sync_stamp_ns = time.monotonic_ns() if sync_sink is not None else None
        try:
            now = time.monotonic()
            with self.lock:
                for name, frame in [('color', frames.get_color_frame()),
                                    ('depth', frames.get_depth_frame())]:
                    if frame is None:
                        continue
                    self.frames[name] = frame
                    if not self.measuring:
                        continue
                    stat = self.stats.setdefault(name, dict(frames=0, first=now, last=now,
                                                           max_gap_seconds=0, repeated_frame_ids=0))
                    frame_id = (frame.get_index(), frame.get_timestamp_us())
                    if stat.get('last_id') == frame_id:
                        stat['repeated_frame_ids'] += 1
                        continue
                    stat['max_gap_seconds'] = max(stat['max_gap_seconds'], now - stat['last'])
                    stat['last'], stat['last_id'] = now, frame_id
                    stat['frames'] += 1
            sink = self.record_sink
            if sink is not None:
                sink.submit(frames, now)
            if sync_sink is not None:
                sync_sink.submit(frames, sync_stamp_ns)
        except Exception as error:
            with self.lock:
                if len(self.errors) < 10:
                    self.errors.append(str(error))

    def wait_color_frames(self, count):
        seen = set()
        deadline = time.monotonic() + 5.0
        while len(seen) < count:
            if time.monotonic() > deadline:
                raise TimeoutError('waiting for RGB frames before/after manual control lock')
            with self.lock:
                frame = self.frames.get('color')
                if frame is not None:
                    seen.add((frame.get_index(), frame.get_timestamp_us()))
            time.sleep(.005)
        return frame

    def start(self, *, warmup=False):
        with self.lock:
            self.frames.clear()
        self.pipeline.start(self.config, self.callback)
        self.started = True
        from src.drivers.camera.color_controls import apply_saved_color_controls, saved_color_controls
        try:
            use_lock = saved_color_controls(self.device) is not None
            if warmup or use_lock:
                # Gemini305 accepts early writes but stream initialization can
                # overwrite their physical effect while readback stays cached.
                # Wait for real frames before applying; discard settling frames.
                self.wait_color_frames(10)
            controls = apply_saved_color_controls(self.device)
            if controls is not None:
                self.wait_color_frames(5)
                self.report['manual_color_controls'] = controls
        except Exception:
            self.stop()
            raise

    def stop(self):
        if self.started:
            self.pipeline.stop()
            self.started = False
