"""Refit the empty-gripper payload from saved captures and explain what limits it.

Reads files only: no robot connection, no change to the selected configuration.
  python -m offline.calibrate_payload --train DIR --holdout DIR [--repeat DIR ...] [--write]
Exit code 0 only when both fit and independent holdout meet the original limits.
"""
import argparse
import hashlib
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

from src.calibration import payload_quality as quality
from src.calibration.workflow import (fit_payload_session, load_payload_capture, payload_model,
                                      validate_payload_session)
from src.common.safety import SafetyError
from src.paths import ROOT

CALIBRATION = ROOT / 'config/teleop/calibration'
FORCE_N, MOMENT_NM = .5, .03


def read(directory, chain, mount, gravity, scale, sign):
    manifest, poses = load_payload_capture(directory, minimum_poses=1)
    rows = []
    for i, pose in enumerate(poses, 1):
        q = np.asarray(pose['joint_mean_rad'])
        rows.append(dict(name=f'{Path(directory).name}/pose_{i:03d}', time=pose['first_timestamp'], q=q,
                         gravity=chain.sensor_pose(q, mount)[:3, :3].T @ gravity,
                         wrench=np.asarray(pose['raw_mean']) * scale * sign, setup=pose['force_setup'],
                         raw=np.array([f['observation']['force']['raw'] for f in pose['frames']])))
    return manifest, rows


def analyse(train, holdout, repeats=(), *, profile=CALIBRATION / 'haptic.yaml', model='auto',
            scale=np.ones(6), sign=1):
    data, chain, mount = payload_model(profile)
    gravity = np.asarray(data['wrench']['gravity_base_m_s2'], dtype=float)
    load = lambda d: read(d, chain, mount, gravity, scale, sign)
    (_, a), (paired, b) = load(train), load(holdout)
    # Captures may be read from a copy. The holdout names the session it was held out from.
    declared = paired['metadata'].get('training_session')
    if not declared or Path(declared).name != Path(train).resolve().name:
        raise SafetyError('留出会话不是为这组拟合姿态采集的')
    g, w = (np.array([p[k] for p in a]) for k in ('gravity', 'wrench'))
    step = quality.reading_step(np.vstack([p['raw'] for p in a + b])) * np.asarray(scale)
    selection = quality.select_model(g, w)
    chosen = selection['selected'] if model == 'auto' else model
    fit = fit_payload_session(train, profile, unit_scale=list(scale), environment_sign=sign,
                              contact_free_confirmed=True, max_force_residual_n=FORCE_N,
                              max_moment_residual_nm=MOMENT_NM, enforce_residual_limits=False,
                              gravity_model=chosen)
    fit['source'] = declared
    pool, seen = list(a) + list(b), set()
    for directory in repeats:
        pool += load(directory)[1]
    # Resumed captures copy earlier poses. The same instant is not a repeat.
    pool = [p for p in sorted(pool, key=lambda p: p['time'])
            if not (p['time'] in seen or seen.add(p['time'])) and p['setup'] == a[0]['setup']]
    turns = [np.degrees([p['q'][5] for p in rows]) for rows in (a, b)]
    return fit, dict(
        limits=dict(force_n=FORCE_N, moment_nm=MOMENT_NM), selection=selection, model=chosen,
        reading_step=list(map(float, step)),
        rounding_floor=quality.rounding_floor(g, w, step, (FORCE_N, MOMENT_NM)),
        repeats=quality.repeat_pairs(pool, fit['mass_kg']),
        joint6_deg=dict(train=[float(turns[0].min()), float(turns[0].max())],
                        holdout=[float(turns[1].min()), float(turns[1].max())],
                        train_poses_within_5_deg_of_median=int(np.sum(abs(turns[0] - np.median(turns[0])) <= 5)))), step


def explain(report):
    """Findings the numbers support; causes that need the hardware stay open."""
    lines, floor = [], report['rounding_floor']
    if floor and not floor['moment_limit_reachable']:
        lines.append(f"力矩读数步长 {max(report['reading_step'][3:]):g} N·m。模型完全正确时，仅取整就会留下约 "
                     f"{floor['moment_max_nm']:.3f} N·m 的最大残差，力矩限值 {MOMENT_NM} N·m 无法用这路信号达到。")
    # A standing arm only proves that the reading is still, so any large change counts.
    worst = max(report['repeats'], key=lambda p: p['force_change_n'], default=None)
    if worst is None:
        lines.append('没有重复姿态，无法区分模型误差与零漂、迟滞。请补采重复姿态。')
    elif worst['force_change_n'] > FORCE_N:
        lines.append(f"相同关节角间隔 {worst['seconds']:.0f} s 再测，力相差 {worst['force_change_n']:.2f} N，"
                     '只依赖姿态的模型都无法消除。先查线缆、紧固件和预热。')
    turn = report['joint6_deg']
    if turn['holdout'][0] < turn['train'][0] - 5 or turn['holdout'][1] > turn['train'][1] + 5 \
            or turn['train_poses_within_5_deg_of_median'] > .7 * report['train_poses']:
        lines.append(f"拟合姿态的 J6 过于集中：{turn['train_poses_within_5_deg_of_median']}/{report['train_poses']} "
                     '个在中位数 ±5° 内。换 J6 会改变线缆受力，拟合时应覆盖。')
    return lines


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument('--train', type=Path, required=True)
    cli.add_argument('--holdout', type=Path, required=True)
    cli.add_argument('--repeat', type=Path, nargs='*', default=[], help='extra captures used only for repeatability')
    cli.add_argument('--model', choices=('auto', quality.RIGID, quality.LINEAR), default='auto')
    cli.add_argument('--write', action='store_true', help='save new fit/validation files; never overwrites or selects')
    cli.add_argument('--output', type=Path, help='report directory; default prints only')
    args = cli.parse_args(argv)
    profile = CALIBRATION / 'haptic.yaml'
    fit, report, step = analyse(args.train, args.holdout, args.repeat, model=args.model)
    report['train_poses'] = fit['fit']['samples']
    text = json.dumps(fit, ensure_ascii=False, indent=2, allow_nan=False) + '\n'
    name = hashlib.sha256(text.encode()).hexdigest()[:12]
    folder = args.output or (CALIBRATION / 'results' if args.write else None)
    with tempfile.TemporaryDirectory() as scratch:
        path = Path(scratch) / f'payload_fit_{name}.json'
        path.write_text(text)
        check = validate_payload_session(path, args.holdout, profile, contact_free_confirmed=True,
                                         max_force_error_n=FORCE_N, max_moment_error_nm=MOMENT_NM)
        left = np.array([p['compensated_wrench_si'] for p in check['pose_residuals']])
        extra = quality.beyond_rounding(left, step)
        report.update(
            fit=dict(force_max_n=fit['fit']['force_max_n'], moment_max_nm=fit['fit']['moment_max_nm'],
                     passed=fit['residual_acceptance']['passed']),
            holdout=dict(poses=len(left), force_max_n=max(check['force_errors_n']),
                         moment_max_nm=max(check['moment_errors_nm']), passed=check['passed']),
            holdout_beyond_rounding=dict(force_max_n=float(np.linalg.norm(extra[:, :3], axis=1).max()),
                                         moment_max_nm=float(np.linalg.norm(extra[:, 3:], axis=1).max()),
                                         note='诊断值，不参与验收'))
        report['passed'] = report['fit']['passed'] and report['holdout']['passed']
        report['findings'] = explain(report)
        if folder:
            folder.mkdir(parents=True, exist_ok=True)
            validation = path.with_name(f'payload_validation_{name}.json')
            validation.write_text(json.dumps(check, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
            summary = path.with_name(f'payload_quality_{name}.json')
            summary.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
            for item in (path, validation, summary):
                target = folder / item.name
                if target.exists():
                    if target.read_bytes() != item.read_bytes():
                        raise SystemExit(f'已有同名文件且内容不同，未覆盖：{target}')
                    continue
                shutil.copyfile(item, target)
            report['files'] = [str(folder / f'payload_{k}_{name}.json') for k in ('fit', 'validation', 'quality')]
    if args.write:
        for source in (args.train, args.holdout):
            local = CALIBRATION / 'sessions' / source.resolve().name
            if not local.exists():
                shutil.copytree(source, local)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    try:
        sys.exit(main())
    except SafetyError as error:
        sys.exit(f'标定失败：{error}')
