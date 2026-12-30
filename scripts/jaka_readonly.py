# %%
import numpy as np

inputs_ok = False
s = robot.state()
print(s, "q_rad", s.q_rad, s.hand_raw.get("driver", "hande"), s.hand_raw)
assert np.isfinite(s.q_rad).all() and len(s.q_rad) == 6
assert 0 <= s.hand_raw["position_raw"] <= 255 and s.step == 0
if s.hand_raw.get("driver") == "dm_tac_g":
    assert 0 <= s.hand_raw["opening_permille"] <= 1000
    print("DM-Tac G initialized", s.hand_raw["dm_init"] == 1, "grasp", s.hand_raw["dm_grasp"])
wrench = robot.read_wrench()
print("wrist", wrench)
assert len(wrench["raw"]) == 6 and np.isfinite(wrench["raw"]).all()
assert wrench["wrench_packets"] >= 2, "missing distinct JAKA packets with valid wrench data"
if wrench["world"] is None:
    assert wrench["payload"] == "uncalibrated"
    print("Raw force only. Missing payload_fit for this gripper. Motion disabled.")
else:
    assert len(wrench["world"]) == 6 and np.isfinite(wrench["world"]).all()
assert s.hand_raw["gFLT"] == 0, s.hand_raw["fault"]
inputs_ok = True

# %%
robot.look("all", marks=[("world", s.at, "TCP")])
for cam in ("over_shoulder", "wrist"):
    rgb, depth = robot.image(cam), robot.depth(cam)
    assert rgb.shape == depth.shape + (3,) and rgb.dtype == np.uint8 and rgb.any()
    y, x = np.nonzero(np.isfinite(depth) & (depth > 0))
    assert len(x) > 0
    h, w = depth.shape
    i = np.argmin((x-w/2)**2 + (y-h/2)**2)
    xy = int(x[i]), int(y[i])
    spot = robot.to_world(cam, xy)
    assert spot.xyz is not None and np.isfinite(spot.xyz).all()
    uv = robot.to_pixel(spot.xyz, cam)
    assert uv is not None and np.linalg.norm(np.array(uv)-xy) < 2
    print(cam, rgb.shape, len(x), "valid depths", xy, spot.xyz, uv, robot.camera(cam))
if inputs_ok:
    print("JAKA_READONLY_OK")
