"""Synthetic paired RGB-D through the real structured planner. Never start a station."""

import json
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest
import test_jaka_decisions as fake
from src.vision.station_vision import OptionalVisionUnavailable
from scipy.spatial.transform import Rotation
from test_jaka import NAMES, Camera, DepthView

from tools.vision.vision_evidence import check_frames


def pair(
    *, tilt=8.0, radius=0.011, shift=0.0, noisy=False, multi=False, empty=False, blind=False, board=0.0, peg_y=0.4
):
    """Intersect independently positioned pinhole rays with a cap, ground, plate and dark bore."""
    out = {}
    v, u = np.indices((480, 640))
    k = np.array([[640.0, 0, 320], [0, 640.0, 240], [0, 0, 1.0]])
    for role, angle in (("external", 0.0), ("wrist", tilt)):
        T = np.diag([1.0, -1.0, -1.0, 1.0])
        T[:3, :3] = T[:3, :3] @ Rotation.from_euler("y", angle, degrees=True).as_matrix()
        T[:3, 3] = [-0.48 * np.tan(np.deg2rad(angle)), 0.4, 0.55]
        rays = np.stack(((u - 320) / 640, (v - 240) / 640, np.ones_like(u)), axis=-1) @ T[:3, :3].T

        def plane(z, T=T, rays=rays):
            d = (z - T[2, 3]) / rays[..., 2]
            return T[0, 3] + d * rays[..., 0], T[1, 3] + d * rays[..., 1], d

        rgb = np.full((480, 640, 3), 38, np.uint8)
        _, _, depth = plane(0.03)
        if noisy:
            depth += np.random.default_rng(12).normal(0, 0.008, depth.shape)
        if not empty and not (blind and role == "wrist"):
            x, y, d = plane(0.05)
            plate = (abs(x - 0.065 - board) < 0.042) & (abs(y - 0.4) < 0.042)
            depth[plate] = d[plate]
            rgb[plate] = 219
            hole = np.hypot(x - 0.065 - board, y - 0.4) < 0.012
            depth[hole] = 0
            rgb[hole] = 42
            x, y, d = plane(0.08)
            for cy in [0.4, 0.48] if multi else [peg_y]:
                cap = np.hypot(x + 0.055 - shift, y - cy) < radius
                depth[cap] = d[cap]
                rgb[cap] = 224
        z = depth.astype(np.float32)
        out[role] = dict(rgb=rgb, depth_m=z, measured_depth_m=z.copy(), K=k.copy(), T_world_camera=T, time_s=2.0)
    return out


@pytest.fixture
def station():
    b = fake.Decisions()
    b.setUp()
    try:
        s, c, p = b.s, b.s.cameras, b.p
        s.event_driven = True
        s.peg_from_empty = True
        s.vision_mode = "structured"
        s.motion_profile = "insertion"
        s.execution_mode = "agent"
        p.m = dict(p.m, motion_profile="insertion")
        c.eyes = {r: SimpleNamespace(sha256="synthetic") for r in NAMES}
        c.vision.predict.side_effect = OptionalVisionUnavailable("offline mock")
        c.rec = b.ep.rec
        c.attach = b.ep._attach
        b.scene = pair()
        b.count = 0

        def capture():
            c.seq += 1
            c.frames = {r: dict(f, time_s=float(c.seq), seq=c.seq, role=r) for r, f in b.scene.items()}
            c.capture_info = dict(
                seconds=0.0,
                seq=c.seq,
                synchronized=True,
                calibration={k: x.sha256 for k, x in c.eyes.items()},
                exposure={r: [float(c.seq)] * 3 for r in c.frames},
                jaw_at_wrist_exposure=p.pose.copy(),
            )
            for r, cam in NAMES.items():
                f = c.frames[r]
                size = f["depth_m"].shape
                camera = Camera.from_cv(cam, f["K"], f["T_world_camera"], size[1], size[0])
                c.cache[cam] = DepthView(
                    cam,
                    f["rgb"],
                    f["depth_m"],
                    camera,
                    np.zeros(size, bool),
                    step=p.step,
                    frame_id=f"{cam}-{c.seq}",
                )
            if hasattr(c, "on_observation"):
                c.on_observation(c)
            return c.cache

        c.capture.side_effect = capture
        c.capture()
        with patch.object(fake.session.JakaSession, "open", return_value=None):
            # Only hardware provisioning is replaced. Use the real decision-session mode selection.
            s.open(b.ep.s, b.ep.rec, b.ep._attach)
        assert s.prompt_folder() == "jaka_structured" and s.images_on_request
        b.ep.tools = s.tools()
        b.v = s.structured
        b.store = b.v.store
        b.h = s.host
        b.h._reference_wrench = Mock(side_effect=AssertionError("implicit tare"))
        b.h.contact_action = Mock(side_effect=AssertionError("implicit contact"))

        def plan(*steps, **kw):
            b.count += 1
            plan = dict(task_id=b.store.task_id, plan_id=f"p{b.count}", based_on_rev=b.store.rev)
            if steps and steps[-1]["skill"] not in ("locate", "get_contact_response"):
                plan["action"] = steps[-1]
                steps = steps[:-1]
            if steps:
                plan["reads"] = list(steps)
            return dict(plan, **kw)

        b.plan = plan
        b.send = lambda *steps, **kw: json.loads(b.submit("run_plan", **plan(*steps, **kw)))

        def measure(kind, feature):
            obs = b.store.latest
            target = next(i for i, item in obs.objects.items() if item["target"] == kind)
            return b.send(dict(skill="locate", obs_id=obs.id, id=target, feature=feature))

        b.measure = measure
        yield b
        if getattr(b, "virtual_dispatch", False):
            p.follow.assert_called_once()
        else:
            p.follow.assert_not_called()
        if not getattr(b, "virtual_grip", False):
            p.grip.assert_not_called()
        for m in (b.h._reference_wrench, b.h.contact_action):
            m.assert_not_called()
        if not getattr(b, "explicit_review", False):
            p.require_motion.assert_not_called()
    finally:
        b.doCleanups()


def protect(monkeypatch):
    import socket

    import httpx

    from src.drivers import cameras
    from src.control import controller
    from harness import session

    def blocked(*args, **kwargs):
        pytest.fail("external access attempted")

    for mod, key in (
        (socket.socket, "connect"),
        (socket, "getaddrinfo"),
        (httpx.Client, "send"),
        (controller, "connect"),
        (cameras, "open_streams"),
        (session, "open_monitor"),
    ):
        monkeypatch.setattr(mod, key, blocked)
    for key in ("connect", "open_streams", "StationVision"):
        if hasattr(session, key):
            monkeypatch.setattr(session, key, blocked)


@pytest.fixture(autouse=True)
def isolate(monkeypatch):
    protect(monkeypatch)


def events(b):
    return [json.loads(r) for r in (b.ep.rec.dir / "events.jsonl").read_text().splitlines()]


@pytest.mark.parametrize("provider", ["chat", "responses", "anthropic"])
def test_wire(station, monkeypatch, provider):
    from dataclasses import replace

    b = station
    ep = b.ep
    b.s.open = Mock()
    ep.s = replace(
        ep.s,
        api="anthropic" if provider == "anthropic" else "openai",
        responses=provider == "responses",
        api_base="https://offline.invalid/v1",
        stream=provider == "anthropic",
        max_turns=9,
        nudges=1,
    )
    monkeypatch.setattr(fake.Settings, "api_key", lambda *_: "offline")
    ep._setup()
    requests = []
    calls = []

    def post(payload, timeout):
        requests.append(payload)
        n = len(requests)
        obs = b.store.latest
        if n == 1:
            assert not b.v.active and b.s.cameras.capture.call_count == 1
            steps = [
                dict(skill="locate", target="peg", feature="top_face", obs_id=obs.id),
                dict(skill="locate", target="hole", feature="rim", obs_id=obs.id),
            ]
        elif n == 2:
            b.scene = pair(noisy=True, multi=True)
            steps = [dict(skill="locate")]
        elif n == 3:
            steps = [
                dict(
                    skill="inspect",
                    camera="wrist",
                    obs_id=obs.id,
                    ids=[oid for oid, item in obs.objects.items() if item["target"] == "peg"],
                )
            ]
        elif n == 4:
            return 200, dict(choices=[dict(message=dict(content=""), finish_reason="stop")]), None
        elif n == 5:
            steps = [dict(skill="locate", camera="over_shoulder", obs_id=obs.id, pixel_xy=[245, 240])]
        else:
            steps = []
        if n == 3:
            call = fake.call("run_plan", action=steps[0])
        elif steps:
            call = fake.call("run_plan", reads=steps)
        else:
            call = fake.call("finish", status="keep_partial")
        call.update(type="function", id=f"t{n}")
        calls.append(json.loads(call["function"]["arguments"]))
        message = dict(
            content="", tool_calls=[call], _response_output=[{"type": "input_image", "image_url": "never_replay"}]
        )
        return 200, dict(choices=[dict(message=message, finish_reason="tool_calls")], usage={}), None

    monkeypatch.setattr(ep.gateway.gateway, "_post", post)
    try:
        ep._loop()
    finally:
        ep.gateway.close()
    assert len(requests) == 6
    for i, body in enumerate(requests):
        assert b"never_replay" not in body and b"previous_response_id" not in body
        assert b"file_id" not in body and b"attachment_id" not in body
        if i == 3:
            assert body.count(b"base64") == 1
            assert b"full_xyxy" in body
        else:
            for tag in (b"base64", b"image_url", b"input_image", b"data:image/", b'"type": "image"'):
                assert tag not in body
    rows = events(b)
    stats = [r for r in rows if r["kind"] == "request"]
    assert [r["new_images"] for r in stats] == [0, 0, 0, 1, 0, 0]
    assert all(r["history_images"] == 0 and r["bytes"] == len(req) for r, req in zip(stats, requests, strict=True))
    assert stats[3]["image_bytes"] > 0
    assert sum(r["image_bytes"] > 0 for r in stats) == 1
    if provider == "responses":
        wire = [json.loads(r)["input"] for r in requests]
        first = json.loads(wire[0][-1]["content"].split("Initial event\n\n")[1].split("\n")[0])
        partial = json.loads(wire[2][-1]["output"])
        inspected = json.loads(wire[3][-2]["output"])
        assert first["event"] == "scene_ready" and partial["event"] == "segment_complete"
        assert partial["state"]["counts"]["peg"] >= 2 and len(inspected["images"][0]["ids"]) >= 2
        assert inspected["images"][0]["camera"] == "wrist"
        counts = dict(
            follow=b.p.follow.call_count,
            grip=b.p.grip.call_count,
            contact=b.h.contact_action.call_count,
            tare=b.h._reference_wrench.call_count,
        )
        assert sum(counts.values()) == 0


def test_contact_and_wrench(station, monkeypatch):
    """One run_plan mapped into the existing numerical VirtualPeg contact primitive."""
    from tools.contact.structured_feedback import contact_report, wrench_report
    from tools.contact.wrench import active_tcp_wrench, tared_wrench
    from harness.runtime.responses import ResponsesGateway

    f = fake.ContactDecisions()
    f.setUp()
    b, p = station, f.p
    v = b.v
    b.measure("peg", "top_face_and_support")
    b.s.contact_log = f.log
    b.s.possible_contact = True
    b.h.geometry = f.host.geometry
    v.holding = b.h.holding = True
    v.grasp = dict(
        peg_id=v.active.pop("peg")["id"],
        grasp_id="virtual-grasp",
        status="valid",
        hand_to_tip_mm=p.offset,
        axis=np.array([0.0, 0.0, 1.0]),
    )
    b.p.offset = p.offset
    b.p.region = p.region
    b.p.reference = p.reference
    v.tool = (v.tool[0], tuple(p.offset))
    b.h.sync = lambda: dict(p.read(), hand=dict(dm_grasp=2))
    b.p.tcp = lambda: p.pose
    b.scene = pair(empty=True)
    v.capture()
    b.p.tcp = p.tcp
    v.active["hole"] = dict(id="virtual-mouth", obs_id=None, step=0, source="VirtualPeg fixture")
    p.tare_info = None

    def read(name, args, kwargs):
        assert name == "read_wrench"
        row = p.read()
        tared = tared_wrench(p, row)
        return dict(
            time_s=row["time_s"],
            world=row["wrench_world"],
            raw=None,
            tared=tared,
            active_tcp=active_tcp_wrench(p, row, tared),
            reference_valid=True,
        )

    b.s.dispatch = read
    counter = []

    def execute(name, args, reason, plan_step):
        assert name == "probe_contact" and args == {"axis": "ry_mrad"}
        obj = b.ep.objective = fake.Objective(f.s, name, args)
        action = obj.proposal()
        c = obj.cycle
        op, params = c.parse("peg_in_hole", action)
        obj.validate(f.host, op, params)
        counter.append(c)
        obj.started = True
        obj.completed = c.execute(f.host)
        obj.phase = "returned"
        b.h.contact_samples = f.host.contact_samples
        f.log.record(f.host, name, obj.completed, c)
        return "VirtualPeg"

    monkeypatch.setattr(b.ep, "_skill", execute)
    r = b.send(dict(skill="probe_contact", axis="ry_mrad"))
    assert r["event"] == "contact_feedback", r.get("last_result")
    assert len(counter) == 1
    receipt = r["last_result"]
    assert receipt["status"] == "ok" and receipt["data"]["validity"] == "paired"
    legs = receipt["data"]["legs"]
    assert [x["command"] for x in legs] == [1.0, -1.0]
    assert r["wrench"]["origin"] == "peg_tip" and r["wrench"]["tared"] is not None
    assert r["wrench"]["torque_Nmm"] == wrench_report(read("read_wrench", (), {}))["torque_Nmm"]
    for leg, item in zip(legs, f.log.probes, strict=True):
        assert leg["actual_delta_pose"] == item["actual_H_mm_mrad"]
        assert leg["delta_wrench"] == item["response"]["delta_wrench_H_N_Nmm"]
        assert leg["start"]["timestamp"] < leg["end"]["timestamp"] < leg["back"]["timestamp"]
    plan = b.plan(dict(skill="get_contact_response"))
    call = fake.call("run_plan", **plan)
    conv = b.ep.conv
    conv.user("VirtualPeg, signed probe response")
    conv.assistant(
        "",
        [
            fake.call(
                "run_plan",
                **dict(
                    task_id=r["task_id"],
                    plan_id=r["reply_to"],
                    based_on_rev=r["state_rev"] - 1,
                    action=dict(skill="probe_contact", axis="ry_mrad"),
                ),
            )
        ],
    )
    conv.tool("test", json.dumps(r))
    gateway = ResponsesGateway("https://offline.invalid", "offline", "offline", stream=False)
    gateway.images_on_request = True
    wire = []

    def capture(payload, timeout):
        wire.append(payload)
        return 200, {"choices": [{"message": {"content": "", "tool_calls": [call]}}]}, None

    monkeypatch.setattr(gateway, "_post", capture)
    try:
        reply = gateway.ask(conv.wire(), b.ep.tools, deadline=b.ep.deadline)
    finally:
        gateway.close()
    result = json.loads(b.ep._answer(reply.calls[0]))
    assert result["last_result"]["status"] == "ok" and len(counter) == 1
    assert b"base64" not in wire[0] and b"image_url" not in wire[0]
    c = counter[0]
    c.legs = [(*c.legs[0][:3], None)]
    interrupted = contact_report(f.host, f.log, "replay", c, dict(executed=True, reason="interrupted"))
    assert interrupted["validity"] == "not_comparable"
    assert interrupted["legs"][0]["back"] is None
    assert interrupted["legs"][0]["return_error"] is None
    assert interrupted["response"]["local_response"]["J"] is None
    c.legs = []
    denied = contact_report(f.host, f.log, "replay", c, dict(executed=False, reason="insufficient_axial_preload"))
    assert not denied["executed"] and not denied["observation_available"]


def test_instant_units_and_missing_reference():
    from tools.contact.structured_feedback import wrench_report

    active = dict(force_N=[1.0, 2.0, 3.0], moment_Nm=[0.002, 0.003, -0.008], about="peg_tip", tared=None)
    raw = [-8.0, 10.0, 0.0, 0.01, 0.0, 0.0]
    got = wrench_report(dict(raw=raw, time_s=3.0, active_tcp=active, world=[8.0] * 6))
    assert got["raw_sensor"] == raw and got["force_N"] == active["force_N"]
    assert got["torque_Nmm"] == [2.0, 3.0, -8.0] and got["origin"] == "peg_tip"
    assert got["tared"] is None and not got["reference_valid"]
    empty = wrench_report(dict(raw=raw))
    assert not empty["valid"] and empty["origin"] is None


def test_shaft_at_limit_and_verification():
    from tools.contact.structured_feedback import alignment, shaft_evidence, verification

    def shaft(tilt):
        a = np.deg2rad(tilt)
        v = dict(
            axis_down=[np.sin(a), 0, -np.cos(a)],
            tip_mm=[0, 0, 0],
            endpoint="lower_edge",
            visible_span_mm=10,
            radial_rms_mm=0.1,
        )
        return dict(views=dict(external=v, wrist=v.copy()), difference_mm=0.2, hand_to_tip_mm=[1, 2, -5])

    good = shaft_evidence(shaft(4.0), np.eye(3), 1.0)
    assert good["status"] == "measured"
    displayed = shaft_evidence(shaft(5.0), np.eye(3), 1.0)
    # Presentation reports the measured tilt without enforcing a task angle.
    assert displayed["views"]["wrist"]["tilt_from_vertical_deg"] == pytest.approx(5.0)
    for key in ["endpoint", "axis_down", "tip_mm"]:
        view = shaft(3.0)
        view["views"]["external"].pop(key)
        evidence = shaft_evidence(view, np.eye(3), 1.0)
        assert evidence["status"] == "measured" and evidence["axis"] is not None
    align = alignment(np.eye(4), good, dict(accepted=True, center_mm=[0.0, 0.0, 0.0]))
    assert align["tilt_deg"] == pytest.approx(4)
    assert not align["issues"] and align["engagement_issues"]
    assert align["signed_tip_s_mm"] == 5 and align["insert_depth_mm"] is None and align["engaged"] is None
    assert align["tip_offset_xy_mm"][0] != align["axis_at_mouth_xy_mm"][0]
    assert "need_axis" in alignment(np.eye(4), None, None)["issues"]
    v = verification(dict(holding=True, verified=False, insertion=dict(success=True)))
    assert v["holding"] and v["insert_depth_mm"] is None and "goal_met" not in v
    assert not verification(dict(holding=False, verified=True))["holding"]


def test_history_and_new_frame_integrity(station):
    b = station
    obs = b.store.latest
    b.measure("peg", "top_face")
    prior = b.h.geometry["peg"]
    seq = b.s.cameras.seq
    c = b.s.cameras
    c.capture.side_effect = lambda: c.cache
    failed = b.send(dict(skill="locate"))
    assert "fresh_exposure_required" in failed["last_result"]["issues"]
    assert b.h.geometry["peg"] is prior and failed["state"]["capture_error"] == "fresh_exposure_required"
    assert seq == c.seq
    with pytest.raises(ValueError, match="wrong_camera"):
        check_frames(dict(external=obs.frames["wrist"] | dict(role="wrist"), wrist=obs.frames["external"]))
    with pytest.raises(ValueError, match="wrong_pair"):
        check_frames(dict(external=obs.frames["external"] | dict(seq=2), wrist=obs.frames["wrist"] | dict(seq=3)))
    c.seq += 1
    c.capture_info.update(seq=c.seq)
    with pytest.raises(ValueError, match="nonmonotonic"):
        b.store.save_pair(c)


def test_no_image_error_retry(station, monkeypatch):
    from harness.runtime.responses import ResponsesGateway

    b = station
    g = ResponsesGateway("https://offline.invalid", "offline", "offline", stream=False)
    g.images_on_request = True
    sent = []

    def send(payload, timeout):
        sent.append(payload)
        if len(sent) == 1:
            return 503, {}, "synthetic"
        return 200, {"choices": [{"message": {"content": ""}}]}, None

    monkeypatch.setattr(g, "_post", send)
    monkeypatch.setattr(g, "_sleep", lambda *a: None)
    r = b.send(dict(skill="inspect", camera="wrist", obs_id=b.store.latest.id, ids=["wrong"]))
    assert r["last_result"]["status"] == "failed" and not r["images"]
    b.ep.conv.user(json.dumps(r))
    try:
        g.ask(b.ep.conv.wire(), b.ep.tools, deadline=b.ep.deadline)
    finally:
        g.close()
    assert len(sent) == 2 and sent[0] == sent[1] and b"base64" not in sent[0]


def test_held_geometry_uses_real_fit_exposure(station, monkeypatch):
    b = station
    v = b.v
    b.measure("peg", "top_face")
    state = b.h.sync()
    state["holding"] = True
    monkeypatch.setattr(b.h, "sync", lambda: state)
    v.holding = True
    v.grasp = dict(grasp_id="trial1", peg_id=v.active.pop("peg")["id"])
    frame = v.capture()
    newer = v.capture()
    fit = dict(axis_down=[0.0, 0.0, -1.0], tip_mm=[0.0, 0.0, 0.0], endpoint="lower_edge")
    report = dict(
        views=dict(external=fit, wrist=fit.copy()),
        difference_mm=0.1,
        hand_to_tip_mm=[0.0, 0.0, 45.0],
        observation_seq=frame.meta["seq"],
    )
    tip = v.bind_tip(report)
    assert tip["status"] == "measured" and tip["obs_id"] == frame.id != newer.id
    state["holding"] = False
    v.reconcile()
    assert not v.grasp and b.s.tip_report is None and not v.active
    state["holding"] = True
    v.reconcile()
    assert v.grasp is None
    with pytest.raises(ValueError):
        v.query("check_alignment", dict(mode="refresh", peg_id=tip["peg_id"]))


def test_station_capture_on_synthetic_buffers(station):
    """Run the installed frame registration boundary with fake, already registered View objects."""
    from src.drivers.cameras import CalibratedCameras

    b = station
    c = b.s.cameras
    frames = pair()
    jaw = b.p.tcp()
    views = {
        role: SimpleNamespace(
            frame=Mock(return_value=dict(f, time_s=4.0)),
            base_T_flange=jaw @ np.linalg.inv(b.p.tip),
            rgb_time=4.0,
            depth_time=4.001,
            pose_time=4.0,
        )
        for role, f in frames.items()
    }
    c.source = SimpleNamespace(synchronized_views=Mock(return_value=views))
    c.structured_capture = True
    CalibratedCameras.capture(c)
    obs = b.store.latest
    np.testing.assert_allclose(obs.meta["tcp_at_exposure_mm"], jaw[:3, 3] * 1000)
    assert obs.meta["exposure"]["wrist"] == [4.0, 4.001, 4.0]
    assert c.source.synchronized_views.call_count == 1
    with np.load(b.ep.rec.dir / obs.meta["files"]["external"], allow_pickle=False) as local:
        assert local["valid_mask"].dtype == bool
        np.testing.assert_array_equal(local["rgb"], frames["external"]["rgb"])
    for camera in views.values():
        camera.rgb_time = 5.0
        camera.frame.return_value["time_s"] = 5.0
    with pytest.raises(ValueError, match="pair_time_skew"):
        CalibratedCameras.capture(c)


@pytest.mark.parametrize("angle", [0.0, 4.0, 4.01, 4.062, 5.0, -5.0])
def test_real_shaft_fit_with_synthetic_returns(angle, monkeypatch):
    from src.vision import inhand

    a, z = np.mgrid[0 : 2 * np.pi : 90j, 0.1:35:62j]
    # Rotate a rigid cylinder about its tip. A shear would change its radius.
    rotation = Rotation.from_euler("y", angle, degrees=True)
    pts = rotation.apply(np.stack((6 * np.cos(a), 6 * np.sin(a), z), axis=-1).reshape(-1, 3))
    monkeypatch.setattr(inhand, "_returns", lambda *x: pts)
    fit = inhand.fit_shaft({}, np.zeros(3), 50.0, 6.0)
    np.testing.assert_allclose(fit.axis_down, rotation.apply([0, 0, -1]), atol=1e-6)
    assert np.linalg.norm(fit.tip_mm) < 0.2
