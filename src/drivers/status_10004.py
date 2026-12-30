"""Primary or auxiliary JAKA data_request stream. Independent of the SDK and motion commands."""
import json
import socket
from threading import Event, Lock, Thread, current_thread
from time import monotonic
import zlib

from src.drivers.status_stream import LatestTelemetry, _copy_metrics


class StatusDecoder:
    """One independent zlib member per JSON reply, regardless of TCP boundaries."""

    def __init__(self):
        self._stream = None
        self._data = bytearray()

    @property
    def pending(self):
        return self._stream is not None

    def read_chunk(self, sock, observer=None):
        if not self.pending:
            sock.sendall(b'{"cmdName":"data_request"}')
        chunk = sock.recv(16384)
        stamp = monotonic()
        if not chunk:
            raise EOFError("JAKA 10004 disconnected")
        captured = [] if observer else None
        frames = self.feed(chunk, captured)
        if captured:
            observer(captured, round(stamp * 1e9))
        return frames, stamp, len(chunk)

    def feed(self, chunk, captured=None):
        frames = []
        while chunk:
            if self._stream is None:
                self._stream = zlib.decompressobj()
            # Same JSON buffer bound as the existing telemetry reader.
            self._data.extend(self._stream.decompress(chunk, 131073 - len(self._data)))
            if len(self._data) > 131072:
                raise ValueError("oversized JAKA status frame")
            if not self._stream.eof:
                break
            status = json.loads(self._data)
            if not isinstance(status, dict) or status.get("len") != len(self._data):
                raise ValueError("invalid JAKA status length")
            if captured is not None:
                captured.append((status, self._data.decode("utf-8")))
            frames.append(status)
            chunk = self._stream.unused_data
            self._stream = None
            self._data.clear()
        return frames


class Latest10004(LatestTelemetry):
    """Primary monitor. Share the original snapshot, error latch and socket lifetime."""

    PORT = 10004

    def __init__(self, ip, derive=None, raw_packet_observer=None):
        self.decoder = StatusDecoder()
        super().__init__(ip, derive=derive, raw_packet_observer=raw_packet_observer)

    def _poll(self, started):
        parser = self.parser
        if not hasattr(parser, 'telemetry_metrics'):
            parser.telemetry_metrics = dict(port=self.PORT, last_poll=started, last_receive=None,
                                            received_bytes=0, parsed_frames=0, parse_error=None,
                                            recent_receive_gaps_ms=[])
        metrics = parser.telemetry_metrics
        metrics["poll_gap_ms"] = (started - metrics["last_poll"]) * 1000
        metrics["last_poll"] = started
        while True:
            try:
                frames, stamp, size = self.decoder.read_chunk(parser.telemetry, parser.raw_packet_observer)
            except (EOFError, zlib.error) as error:
                raise RuntimeError(f"JAKA 10004 telemetry failed: {error}") from error
            metrics["received_bytes"] += size
            if metrics["last_receive"] is not None:
                gaps = metrics["recent_receive_gaps_ms"]
                gaps.append((stamp - metrics["last_receive"]) * 1000)
                del gaps[:-32]
            metrics["last_receive"] = stamp
            if stamp - (parser.status_time if parser.status is not None else started) > self.MAX_AGE:
                raise parser._telemetry_error("JAKA 10004 telemetry is stale", started, 0)
            if frames:
                break
        # Every member passes the same safety hook. Coalesced replies share
        # one recv timestamp and count as one new control observation.
        for frame in frames:
            if "errcode" not in frame:
                raise ValueError("invalid JAKA 10004 status")
            parser.status, parser.status_time = frame, stamp
            metrics["parsed_frames"] += 1
            derived = self.derive(frame, stamp) if self.derive else None
        metrics["read_call_ms"] = (stamp - started) * 1000
        metrics["pending_json_bytes"] = len(self.decoder._data)
        return _copy_metrics(metrics), derived


class Status10004:
    """One outstanding read request. The callback runs on the receiver thread."""

    def __init__(self, ip, on_packet):
        self.ip, self.on_packet = ip, on_packet
        self._sock = self.error = None
        self._stop, self._lock = Event(), Lock()
        self._thread = Thread(target=self._run, name="jaka-status-10004", daemon=True)
        self._first = self._last = self._joints = self._raw = None
        self._packets = self._joint_changes = self._raw_changes = 0

    def start(self):
        if self._thread.ident is None and not self._stop.is_set():
            self._thread.start()
        return self

    def close(self):
        self._stop.set()
        sock = self._sock
        if sock is not None:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
        if self._thread.ident is not None and current_thread() is not self._thread:
            self._thread.join()

    def _record(self, status, stamp):
        q = tuple(status["joint_actual_position"])
        raw = tuple(status["torqsensor"][1][3])
        with self._lock:
            if self._packets:
                self._joint_changes += q != self._joints
                self._raw_changes += raw != self._raw
            else:
                self._first = stamp
            self._joints, self._raw, self._last = q, raw, stamp
            self._packets += 1

    def stats(self):
        """Host reception and changes of values, not sensor sampling frequencies."""
        with self._lock:
            seconds = self._last - self._first if self._packets else 0.0
            return dict(packets=self._packets, duration_s=seconds,
                        receive_hz=(self._packets - 1) / seconds if seconds else None,
                        joint_changes=self._joint_changes,
                        joint_change_hz=self._joint_changes / seconds if seconds else None,
                        raw_changes=self._raw_changes,
                        raw_change_hz=self._raw_changes / seconds if seconds else None)

    def _run(self):
        decoder = StatusDecoder()
        try:
            with socket.create_connection((self.ip, 10004), timeout=.2) as sock:
                self._sock = sock
                while not self._stop.is_set():
                    frames, stamp, _ = decoder.read_chunk(sock)
                    for frame in frames:
                        if self._stop.is_set():
                            return
                        self._record(frame, stamp)
                        self.on_packet(frame, stamp)
        except Exception as exc:
            if not self._stop.is_set():
                self.error = exc
        finally:
            self._sock = None
