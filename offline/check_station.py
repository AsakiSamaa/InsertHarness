"""Verify the local station files and export the actual structured API. No transport is created."""
import json
import tempfile
from pathlib import Path

from src.vision.lingbot import verify_weights
from src.calibration.calibration import load_calibration
from harness.decisions import decision_tools
from src.safety.peg_readiness import prepare_peg
from harness.structured_plan import tools

root = Path(__file__).resolve().parents[1]
harness = root
out = root / "reports"
from harness.runtime.card import system_prompt
assert (root / "skills/peg_in_hole/SKILL.md").read_text().strip() == system_prompt("jaka_structured").strip()
verify_weights(root / "assets/models/lingbot-v0.5.pt")
menu = tools(decision_tools("peg_in_hole", False))
by_step = menu[0]["function"]["parameters"]["properties"]["steps"]["items"]["anyOf"]
steps = sorted({v["properties"]["skill"]["enum"][0] for v in by_step})
assert {"measure_tip", "measure_alignment", "set_tcp", "select_hole", "select_datum", "unload_contact", "move_path", "verify_bottom"} <= set(steps)
(out / "api_tools.json").write_text(json.dumps(menu, indent=2, ensure_ascii=False) + "\n")
cal = load_calibration(harness / "config/jaka.peg.local.json", motion_profile="insertion")
m = cal.cfg["motion"]
legacy = load_calibration(harness / "config/jaka.peg.local.json", motion_profile="legacy").cfg["motion"]
shared = ("free_stop_N", "moment_stop_Nm", "speed_mm_s",
          "max_step_mm", "max_turn_deg", "seek_mm_s", "feed_mm_s", "period_s")
assert all(m[k] == legacy[k] for k in shared)
with tempfile.TemporaryDirectory() as tmp:
    result = prepare_peg(cal, Path(tmp))
    if not result["fit_passed"] or not result["holdout_passed"]:
        raise ValueError(result.get("error", "static calibration mismatch"))
info = dict(offline=True, static={k: result[k] for k in
            ("fit_passed","fit_poses","holdout_passed","holdout_poses","max_holdout_force_N","max_holdout_moment_Nm")},
            steps=steps, settings={k: m[k] for k in ("period_s", "force_stop_N", "free_stop_N", "contact_stop_N",
            "moment_stop_Nm", "contact_limits", "unload_limits", "probe_rcm", "tare_duration_s", "rotation_speed_deg_s",
            "speed_mm_s", "free_joint_rad_s", "bundled_calibration")})
info["motion_profiles"] = {
    name: {k: profile.get(k) for k in (*shared, "rotation_speed_deg_s", "free_joint_rad_s",
                                      "tare_duration_s", "contact_limits", "unload_limits", "force_stop_N", "contact_stop_N", "probe_rcm")}
    for name, profile in (("legacy", legacy), ("insertion", m))
}
print(json.dumps(info, indent=2, ensure_ascii=False))
