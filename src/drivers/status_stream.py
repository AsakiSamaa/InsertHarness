"""Receive JAKA status independently of SDK sends, without calling the SDK.

A single thread owns the TCP parser. Consumers receive the latest complete
packet and its original receive time; failures permanently latch for this
stream. No reconnect or motion command is performed here.
"""
from copy import deepcopy
import select
import socket
from threading import Event, Lock, Thread
import time


def _copy_metrics(metrics):
    # Only the gap list is mutated in place by the parser; other values are
    # scalars or replaced wholesale.
    result = dict(metrics)
    result['recent_receive_gaps_ms'] = list(metrics.get('recent_receive_gaps_ms', ()))
    return result


# The receiver's own latch: consumers apply stricter per-phase limits
# (input_timeout, or graded hold/stop ages while following).
STREAM_MAX_AGE = .4


class LatestTelemetry:
    PORT = 10000
    MAX_AGE = STREAM_MAX_AGE
    FIRST_READ_TIMEOUT = .5

    def __init__(self, ip, parser=None, derive=None, raw_packet_observer=None):
        # NativeRC.__init__ loads the SDK. This receive-only parser must not.
        if parser is None:
            from src.drivers.native_sdk import NativeRC
            parser = NativeRC.__new__(NativeRC)
            parser.ip = ip
            parser.telemetry = None
            parser.buffer, parser.status, parser.status_time = '', None, 0
        self.parser = parser
        self.parser.raw_packet_observer = raw_packet_observer
        self.ip = ip
        self.parser.quickack = True
        self.lock, self.ready, self.stop = Lock(), Event(), Event()
        self.latest = self.error = None
        # Optional per-packet processing run in THIS receiver thread right
        # after parsing, before publication: derive(status, stamp) -> value.
        # Its result travels with the packet; an exception is returned as the
        # value (never latched into the stream) for the consumer to raise.
        self.derive = derive
        self.last_read_derived = None
        self.closed = False
        self.last_consumer = None
        self.thread = Thread(target=self._run, name='jaka-status-receive', daemon=True)
        self.thread.start()

    def set_raw_packet_observer(self, observer):
        """Attach/detach an opt-in nonblocking recorder on the sole parser owner."""
        self.parser.raw_packet_observer = observer

    @staticmethod
    def _diagnostic(metrics, stamp, now, consumer_gap=0):
        received = metrics.get('last_receive')
        result = dict(metrics)
        result.update(receiver_thread=True,
                      status_age_ms=(now-stamp)*1000 if stamp is not None else None,
                      last_receive_age_ms=(now-received)*1000 if received is not None else None,
                      pending_json_bytes=metrics.get('pending_json_bytes', 0),
                      poll_gap_ms=metrics.get('poll_gap_ms', 0),
                      consumer_poll_gap_ms=consumer_gap*1000)
        return result

    def _error_from_snapshot(self, message, now, consumer_gap=0):
        from src.drivers.native_sdk import TelemetryError
        _, stamp, metrics, _ = self.latest if self.latest is not None else (None, None, {}, None)
        return TelemetryError(message, self._diagnostic(metrics, stamp, now, consumer_gap))

    def _shutdown_socket(self):
        # shutdown wakes recv/select immediately; the receiver closes the fd.
        sock = self.parser.telemetry
        if sock is not None:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except (OSError, AttributeError):
                pass

    def _poll(self, started):
        """Read one update from the pushed JSON stream."""
        parser = self.parser
        previous_poll = getattr(parser, 'telemetry_metrics', {}).get('last_poll', started)
        parser._poll_robot_status()
        now = time.monotonic()
        metrics = _copy_metrics(parser.telemetry_metrics)
        metrics.update(pending_json_bytes=len(parser.buffer.encode('utf-8')),
                       poll_gap_ms=(started-previous_poll)*1000,
                       read_call_ms=(now-started)*1000)
        derived = None
        if self.derive is not None and parser.status_time != getattr(self, '_derived_stamp', None):
            self._derived_stamp = parser.status_time
            try:
                derived = self.derive(parser.status, parser.status_time)
            except Exception as error:
                derived = error
        elif self.latest is not None and self.latest[1] == parser.status_time:
            derived = self.latest[3]
        return metrics, derived

    def _run(self):
        parser = self.parser
        try:
            if parser.telemetry is None:
                parser.telemetry = socket.create_connection((self.ip, self.PORT), timeout=.2)
                parser.telemetry.settimeout(.2)
            if self.stop.is_set():
                return
            while not self.stop.is_set():
                started = time.monotonic()
                # Check BEFORE receiving: a packet arriving after an expired
                # interval must never revive a stream whose data were stale.
                if parser.status is not None and started-parser.status_time > self.MAX_AGE:
                    raise parser._telemetry_error('JAKA telemetry is stale', started, 0)
                metrics, derived = self._poll(started)
                with self.lock:
                    if self.error is not None or self.closed:
                        return
                    # Each decoded packet is a new object that the parser never
                    # mutates (it only rebinds parser.status), so publish the
                    # reference itself; consumers treat it as read-only.
                    self.latest = (parser.status, parser.status_time, metrics, derived)
                self.ready.set()
                remaining = self.MAX_AGE-(time.monotonic()-parser.status_time)
                if self.PORT == 10000 and remaining > 0:
                    # Wake as soon as bytes arrive, even while the control
                    # consumer is blocked inside a synchronous SDK send.
                    select.select([parser.telemetry], [], [], min(.02, remaining))
        except BaseException as error:
            if not self.stop.is_set():
                # Collect kernel evidence only at failure, not on every frame.
                if not hasattr(error, 'diagnostics') and hasattr(parser, 'telemetry_metrics'):
                    try:
                        error.diagnostics = parser._telemetry_error(str(error), time.monotonic(), 0).diagnostics
                    except Exception:
                        pass
                if hasattr(error, 'diagnostics'):
                    error.diagnostics.update(receiver_thread=True)
                with self.lock:
                    if self.error is None:
                        self.error = error
                self.stop.set()
        finally:
            if parser.telemetry is not None:
                try:
                    parser.telemetry.close()
                except OSError:
                    pass
            self.ready.set()

    def read(self):
        initial_ready = self.ready.wait(self.FIRST_READ_TIMEOUT)
        with self.lock:
            # Take the consumer time after acquiring the snapshot lock. A
            # packet published while this reader was scheduled out must not
            # look as though it arrived in the future.
            now = time.monotonic()
            gap = 0 if self.last_consumer is None else now-self.last_consumer
            self.last_consumer = now
            if self.error is None and not self.closed:
                if not initial_ready or self.latest is None:
                    self.error = self._error_from_snapshot('JAKA initial telemetry timed out', now, gap)
                elif now-self.latest[1] > self.MAX_AGE:
                    self.error = self._error_from_snapshot('JAKA telemetry is stale', now, gap)
            error = self.error
            if error is not None:
                if hasattr(error, 'diagnostics'):
                    error.diagnostics['consumer_poll_gap_ms'] = gap*1000
            elif self.closed:
                raise RuntimeError('JAKA telemetry receiver is closed')
            else:
                status, stamp, metrics, self.last_read_derived = self.latest
                # One copy per consumer read keeps callers from altering the
                # shared snapshot; the receiver thread itself no longer copies.
                return deepcopy(status), stamp, self._diagnostic(_copy_metrics(metrics), stamp, now, gap)
        self.stop.set()
        self._shutdown_socket()
        raise error

    def latest_stamp(self):
        """Last published frame, after the receiver hook. Never refresh on a read."""
        with self.lock:
            if self.error is not None:
                raise self.error
            if self.closed:
                raise RuntimeError('JAKA telemetry receiver is closed')
            return self.latest[1] if self.latest is not None else 0.

    def check_health(self):
        """Reject a latched failure without replacing a consumer's pinned frame."""
        self.latest_stamp()

    def close(self):
        with self.lock:
            self.closed = True
        self.stop.set()
        self.ready.set()
        self._shutdown_socket()
        self.thread.join(.25)
        if self.thread.is_alive():
            raise RuntimeError('JAKA telemetry receiver did not stop within 250 ms')
