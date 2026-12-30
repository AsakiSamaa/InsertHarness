"""Replay the controller capture offline. No SDK login, network or motion."""
import json
from pathlib import Path
from threading import Event
from unittest.mock import MagicMock, Mock
import zlib

import pytest
from src.drivers import status_10004 as telemetry
from src.drivers.native_sdk import joints_from_status, observation_from_status


REPLY = (Path(__file__).parent / "data/jaka10004.zlib").read_bytes()


def test_real_status_frames_split_and_joined():
    decoder = telemetry.StatusDecoder()
    assert len(REPLY) == 758
    for byte in REPLY[:-1]:
        assert decoder.feed(bytes([byte])) == []
    assert decoder.pending
    first, second = decoder.feed(REPLY[-1:] + REPLY + REPLY[:1])
    assert first == second and decoder.pending
    assert decoder.feed(REPLY[1:]) == [first] and not decoder.pending
    assert first["len"] == 3525
    assert len(joints_from_status(first)) == 6
    obs = observation_from_status(first, 10.)
    assert obs["force"]["raw"] == [-2., -.7, 16.6, .1, 0., 0.]
    assert obs["force"]["contact"] != obs["force"]["raw"]


def test_bad_stream_and_bad_json_length():
    with pytest.raises(zlib.error):
        telemetry.StatusDecoder().feed(REPLY[:-1] + bytes([REPLY[-1] ^ 1]))
    with pytest.raises(ValueError, match="length"):
        telemetry.StatusDecoder().feed(zlib.compress(b'{"len":1}'))


def fake_stream(monkeypatch):
    sock = MagicMock()
    sock.__enter__.return_value = sock
    connect = Mock(return_value=sock)
    monkeypatch.setattr(telemetry.socket, "create_connection", connect)
    return connect, sock


def test_request_per_reply_and_actual_value_changes(monkeypatch):
    connect, sock = fake_stream(monkeypatch)
    status = json.loads(zlib.decompress(REPLY))
    status["torqsensor"][1][3][0] = -3.
    changed = zlib.compress(json.dumps(status).encode())
    sock.recv.side_effect = [REPLY[:20], REPLY[20:], REPLY, changed, b""]
    monkeypatch.setattr(telemetry, "monotonic", iter([0., 1., 1.5, 2., 3.]).__next__)
    seen = []
    reader = telemetry.Status10004("offline", lambda frame, stamp: seen.append(stamp))
    connect.assert_not_called()
    assert reader.stats()["receive_hz"] is None
    reader.start()
    reader._thread.join(2)
    assert isinstance(reader.error, EOFError)
    reader.close()
    connect.assert_called_once_with(("offline", 10004), timeout=.2)
    assert seen == [1., 1.5, 2.]
    assert [c.args[0] for c in sock.sendall.call_args_list] == [b'{"cmdName":"data_request"}'] * 4
    assert reader.stats() == dict(packets=3, duration_s=1., receive_hz=2., joint_changes=0,
                                  joint_change_hz=0., raw_changes=1, raw_change_hz=1.)


def test_close_unblocks_receive_without_reconnecting(monkeypatch):
    connect, sock = fake_stream(monkeypatch)
    waiting, done = Event(), Event()

    def receive(size):
        waiting.set()
        assert done.wait(2)
        return b""

    sock.recv.side_effect = receive
    sock.shutdown.side_effect = lambda how: done.set()
    reader = telemetry.Status10004("offline", Mock()).start()
    assert waiting.wait(2)
    reader.close()
    reader.close()
    assert not reader._thread.is_alive() and reader.error is None
    reader.on_packet.assert_not_called()
    connect.assert_called_once()


def test_real_frame_through_peg_compensation_and_expiring_window(monkeypatch):
    import numpy as np
    from test_jaka import CONFIG
    from src.calibration.calibration import load_calibration
    from src.control.controller import JakaController, packet
    from skills.tcp import ContactPeaks

    monkeypatch.setenv("JAKA_SERVO_HZ", "20")  # Secondary 10004 belongs to the slow profile.
    calibration = load_calibration(CONFIG.with_name("jaka.peg.local.json"))
    port = JakaController(calibration, None, None, None, None, None, live=False)
    assert not port.m["status_10004"] and port.m["seek_mm_s"] == port.m["feed_mm_s"] == 1.
    frame, = telemetry.StatusDecoder().feed(REPLY)
    wrench = port.wrench_of(packet(frame, 1.))
    assert wrench == pytest.approx([.313962, -.300167, .262433, -.015533, .023874, -.019738], abs=1e-6)
    port.reference = wrench - np.array([0., 0., 1.2, 0., 0., 0.])
    port.contact = True
    peaks = ContactPeaks(port, np.array([0., 0., -1.]))
    monkeypatch.setattr("time.monotonic", lambda: 1.)
    peaks.receive(frame, .9)
    assert not peaks.hold(1.)
    peaks.receive(frame, .99)
    assert peaks.hold(1.) and not peaks.hold(1.)
    assert not port.history and not port.raw_updates and not port.wrench_packets
    port.reference[2] -= 11.
    with pytest.raises(RuntimeError, match="wrench hard stop"):
        peaks.receive(frame, 1.)
    assert "wrench hard stop" in port.fault


def test_secondary_packet_keeps_bottom_check_at_the_free_stop(monkeypatch):
    import numpy as np
    from test_jaka import CONFIG
    from src.calibration.calibration import load_calibration
    from src.control.controller import JakaController, packet
    from skills.tcp import ContactPeaks

    monkeypatch.setenv("JAKA_SERVO_HZ", "20")
    cal = load_calibration(CONFIG.with_name("jaka.peg.local.json"), motion_profile="insertion")
    port = JakaController(cal, None, None, None, None, None, live=False)
    frame, = telemetry.StatusDecoder().feed(REPLY)
    axis = np.array([0., 0., -1.])
    port.reference = port.wrench_of(packet(frame, 1.)) - np.array([0., 0., 11., 0., 0., 0.])
    port.contact = True
    ContactPeaks(port, axis).receive(frame, 1.)
    assert port.fault is None
    with pytest.raises(RuntimeError, match="wrench hard stop"):
        ContactPeaks(port, axis, conservative=True).receive(frame, 1.05)
    assert "10 N" in port.fault
