"""Bounded recorder tapped into the existing JAKA receiver, without another socket.

The receiver only enqueues decoded packets. FK and disk I/O run in a separate
thread. Coalesced packets preserve their common receive time and are flagged;
timestamps are never fabricated to imply a higher acquisition frequency.
"""
from __future__ import annotations

import json
from pathlib import Path
import queue
from threading import Event, Lock, Thread
import time

from src.drivers.camera.metadata import FKPoseAdapter, packet_record, timestamp_statistics


class TelemetryTap:
    def __init__(self, directory, *, pose_adapter=None, capacity=256):
        self.directory = Path(directory).resolve(strict=True)
        if not self.directory.is_dir():
            raise ValueError('sync capture output must be an existing directory')
        if type(capacity) is not int or capacity < 1:
            raise ValueError('capture queue capacity must be a positive integer')
        self.output = self.directory / 'robot_states.jsonl'
        self.report_path = self.directory / 'robot_sync_capture.json'
        if self.report_path.exists():
            raise FileExistsError(self.report_path)
        self.adapter = pose_adapter if pose_adapter is not None else FKPoseAdapter()
        self.stream = self.output.open('x')
        self.queue = queue.Queue(capacity)
        self.lock, self.stopping = Lock(), Event()
        self.accepting = True
        self.armed = False
        self.marker_stopped = False
        self.closed_report = None
        self.error = None
        self.batch_id = self.accepted = self.written = 0
        self.coalesced = self.invalid_pose = 0
        self.stamps = []
        self.tool_ids, self.user_ids = set(), set()
        self.started_ns = time.monotonic_ns()
        self.finished_ns = None
        self.thread = Thread(target=self._run, name='sweep-raw-status-writer', daemon=True)
        self.thread.start()

    def check_health(self):
        if self.error:
            raise RuntimeError(f'raw JAKA sync recording failed: {self.error}')

    def submit_batch(self, packets, stamp_ns):
        """Receiver thread: only reference packaging and put_nowait, never FK/I/O."""
        if not packets:
            return
        with self.lock:
            self.check_health()
            if not self.accepting or not self.armed:
                return  # A callback fetched immediately before detach may finish.
            if type(stamp_ns) is not int or stamp_ns < 0:
                self.error = 'invalid raw receive monotonic timestamp'
                raise RuntimeError(self.error)
            batch = self.batch_id
            try:
                self.queue.put_nowait((batch, stamp_ns, tuple(packets)))
            except queue.Full as error:
                self.error = 'raw status queue full; recording incomplete'
                raise RuntimeError(self.error) from error
            self.batch_id += 1
            self.accepted += len(packets)

    def _run(self):
        try:
            previous = None
            while not self.stopping.is_set() or not self.queue.empty():
                # Filesystem work stays off the socket/motion threads. Markers
                # are shared with the camera process and sampled at 50 Hz.
                if not self.marker_stopped:
                    if (self.directory / 'record.stop').exists():
                        with self.lock:
                            self.armed, self.marker_stopped = False, True
                    elif not self.armed and (self.directory / 'record.request').exists():
                        with self.lock:
                            self.armed = True
                try:
                    batch, stamp, packets = self.queue.get(timeout=.02)
                except queue.Empty:
                    continue
                count = len(packets)
                for index, (status, raw) in enumerate(packets):
                    row = packet_record(status, raw, stamp, batch, index, count, self.adapter)
                    row['capture_source'] = 'existing_NativeRC_receiver_observer'
                    row['timestamp_source'] = 'host_monotonic_ns_immediately_after_socket_recv'
                    row['speed_mm_s'] = None
                    if row.get('valid') and row.get('pose_frame_verified'):
                        if previous is not None and stamp > previous['t_mono_ns']:
                            import numpy as np
                            dt = (stamp - previous['t_mono_ns']) * 1e-9
                            row['speed_mm_s'] = float(np.linalg.norm(
                                np.asarray(row['tcp_pose_base']['xyz_mm']) -
                                np.asarray(previous['tcp_pose_base']['xyz_mm'])) / dt)
                        previous = row
                    self.stream.write(json.dumps(row, allow_nan=False) + '\n')
                    with self.lock:
                        self.written += 1
                        self.stamps.append(stamp)
                        self.coalesced += int(count > 1)
                        self.invalid_pose += int(not row.get('valid') or not row.get('pose_frame_verified'))
                        self.tool_ids.add(row.get('tool_id'))
                        self.user_ids.add(row.get('user_id'))
                    if not row.get('valid') or not row.get('pose_frame_verified'):
                        raise RuntimeError('raw packet cannot produce a verified finite FK TCP pose')
                self.stream.flush()  # Off receive/motion threads; permit inspection during trial.
        except BaseException as error:
            with self.lock:
                self.error = f'{type(error).__name__}: {error}'
        finally:
            self.stream.close()

    def health_snapshot(self):
        """Constant-time guard check; no quantiles, file I/O or FK on the servo loop."""
        self.check_health()
        with self.lock:
            return dict(armed=self.armed, stopped=self.marker_stopped,
                        accepted_packets=self.accepted, written_packets=self.written,
                        last_written_mono_ns=self.stamps[-1] if self.stamps else None,
                        errors=[self.error] if self.error else [])

    def snapshot(self):
        with self.lock:
            stamps = list(self.stamps)
            result = dict(accepted_packets=self.accepted, written_packets=self.written,
                          coalesced_packets=self.coalesced, invalid_pose_packets=self.invalid_pose,
                          errors=[self.error] if self.error else [],
                          tool_ids=sorted(self.tool_ids, key=str), user_ids=sorted(self.user_ids, key=str),
                          started_mono_ns=self.started_ns, finished_mono_ns=self.finished_ns)
            result.update(armed=self.armed, stopped=self.marker_stopped)
        result.update(timestamp_statistics(stamps))
        result.update(pose_provenance=self.adapter.provenance,
                      timestamp_source='host_monotonic_ns_immediately_after_socket_recv',
                      timestamp_is_controller_sample_time=False,
                      source='existing_NativeRC_receiver_observer', extra_sockets_opened=0,
                      complete=(self.finished_ns is not None and not self.error
                                and self.written == self.accepted and self.written > 0))
        return result

    def close(self):
        if self.closed_report is not None:
            self.check_health()
            return self.closed_report
        with self.lock:
            self.accepting = False
        self.stopping.set()
        self.thread.join(5)
        if self.thread.is_alive():
            self.error = 'raw status writer did not flush within 5 seconds'
        self.finished_ns = time.monotonic_ns()
        report = self.snapshot()
        temporary = self.report_path.with_suffix('.json.tmp')
        temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
        temporary.replace(self.report_path)
        self.closed_report = report
        self.check_health()
        return report
