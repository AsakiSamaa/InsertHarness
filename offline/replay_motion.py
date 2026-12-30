"""Offline test from an archived q. Runs no controller. Run from the InsertHarness root."""
import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from scipy.spatial.transform import Rotation
from src.calibration.calibration import load_calibration
from src.planning import tcp_path

folder = Path("tests/data/shadow")
with (folder / 'events.jsonl').open() as stream:
    row = next(r for r in map(json.loads, stream) if r['kind'] == 'camera_alignment')
q0 = np.array(row['observation_q_rad'])
out = []
for hz in (20,125):
    os.environ['JAKA_SERVO_HZ'] = str(hz)
    cal = load_calibration("config/jaka.peg.local.json", motion_profile="insertion")
    m = cal.cfg['motion']
    for action, dx, angle in (("move_path", [120,-170,20],14), ("rotate", [0,0,0],12)):
        p = SimpleNamespace(chain=cal.chain, m=m, tip=np.array(m['flange_T_hand']), q=q0, step=0,
                            step_limit=cal.cfg['step_limit'],dt=m['period_s'],guard=lambda: None,
                            offset=np.array([1., -1., 30.]), region=None)
        start = tcp_path.active_pose(cal.chain.flange_pose(q0) @ p.tip, p.offset)
        target = start.copy()
        target[:3,3] += np.asarray(dx)/1000
        target[:3,:3] = Rotation.from_rotvec([0,0,angle],degrees=True).as_matrix() @ start[:3,:3]
        with patch.object(tcp_path, 'step_ik', wraps=tcp_path.step_ik) as ik:
            plan,_ = tcp_path.path(p, start, target, action=action)
        q = q0.copy()
        q_commands = [q]
        for hand,_ in plan:
            q = tcp_path.step_ik(cal.chain,q,p.tip,hand,min(p.dt,tcp_path.IK_DT_S),m['joint_limits_rad'])
            q_commands.append(q)
        rate = np.abs(np.diff(q_commands,axis=0))/p.dt
        assert rate.max() <= m['free_joint_rad_s']
        last = tcp_path.active_pose(cal.chain.flange_pose(q) @ p.tip,p.offset)
        out.append(dict(hz=hz, travel_mm=np.linalg.norm(dx), rotation_deg=angle, ik_calls=ik.call_count,
                        ticks=len(plan), planned_s=len(plan)*p.dt, max_joint_rad_s=rate.max(),
                        avg_turn_deg_s=angle/(len(plan)*p.dt), end_error_mm=np.linalg.norm(last[:3,3]-target[:3,3])*1000))
print(json.dumps(dict(note="Nominal kinematics only, perfect tracking; no I/O to station", trials=out),indent=2))
