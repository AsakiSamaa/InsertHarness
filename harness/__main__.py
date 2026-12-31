"""InsertHarness entry point. The selected backend owns its devices and clock."""
import argparse
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TASK = "选择指定的销和孔，完成抓取和插入，插入后保持夹持。报告入孔及触底证据。"
HELD = "工件已经夹持，请完成插入，保持夹持并报告入孔及触底证据。"
FINEST_PICK = ("从空夹爪开始抓取桌上的 FINEST 圆销，将其插入配套孔座直至触底。"
               "松爪后向上撤离，使两指底面高出销顶至少 10 mm。用双相机和力觉记录抓取、入底及撤离后留孔的证据。")


def main(argv=None):
    cli = argparse.ArgumentParser(prog="insert", description="InsertHarness · 统一装配实验工作区",
                                  epilog="运行 ./insert verify 可离线验证两个后端。")
    modes = cli.add_subparsers(dest="mode", required=True)
    sim = modes.add_parser("sim", help="MuJoCo，默认离线观测")
    sim.add_argument("--engine", choices=("finest", "jaka", "jaka-pick", "jaka-finest"), default="finest")
    sim.add_argument("--camera-profile", type=Path, help="JAKA 双相机标定所在的机器人配置。jaka-finest 默认使用本机配置")
    sim.add_argument("--layout-xy-mm", type=float, nargs=2, metavar=("X", "Y"), help="JAKA 工位整体平移，单位 mm")
    sim.add_argument("--part", choices=("usb_a", "type_c", "charger", "circle", "triangle", "square",
                                        "pentagon", "octagon"))
    sim.add_argument("--seed", type=int, default=1)
    sim.add_argument("--tilt", type=float, help="degrees (FINEST in-hand angle, JAKA tool angle)")
    sim.add_argument("--yaw", type=float, default=0.)
    sim.add_argument("--azimuth", type=float, default=0.)
    source = sim.add_mutually_exclusive_group()
    source.add_argument("--plan", type=Path, help="离线运行本地 JSON 计划，路径相对于项目根目录")
    source.add_argument("--agent", action="store_true", help="调用付费 API Agent")
    sim.add_argument("--compare-verify-bottom", action="store_true",
                     help="与 --agent 配合，分别提供和隐藏可选触底核验，调用两次独立的在线实验")
    real = modes.add_parser("real", help="JAKA 实机，默认只读预检")
    real.add_argument("--check", action="store_true", help="只读，优先于环境中的运动授权")
    real.add_argument("--robot-config", type=Path, default=ROOT / "config/jaka.peg.local.json")
    for cmd in (sim, real):
        cmd.add_argument("--task", default=os.getenv("TASK"))
        cmd.add_argument("--results", type=Path)
        cmd.add_argument("--workpiece", type=Path, help="工件描述 JSON，示例见 config/parts")
        cmd.add_argument("--config", type=Path, default=ROOT / "config/jaka.settings.local.json")
    args = cli.parse_args(argv)
    if args.mode == "sim" and args.engine == "jaka-finest" and args.workpiece is None:
        args.workpiece = ROOT / "config/parts/finest_circle.json"
    from harness.session import station_main
    from src.planning.workpiece import Workpiece
    try:
        part = None if args.workpiece is None else Workpiece.load(args.workpiece)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        cli.error(f"工件描述无效: {exc}")
    if args.mode == "real":
        return station_main(robot_config=args.robot_config, config=args.config,
                            task=args.task or TASK, results=args.results or ROOT / "results/real",
                            live=not args.check and os.getenv("ALLOW_MOTION") == "1", workpiece=part)

    if args.engine != "finest" and args.part not in (None, "circle"):
        sim.error("JAKA 仿真目前仅支持 circle")
    if args.engine == "finest" and (args.camera_profile or args.layout_xy_mm):
        sim.error("相机配置和工位平移仅适用于 JAKA 仿真")
    if args.compare_verify_bottom and not args.agent:
        sim.error("--compare-verify-bottom 需要显式指定 --agent")
    os.environ["ALLOW_MOTION"] = "0"
    from harness.runtime.episode import Settings
    from simulation.session import SimEpisode, SimSession
    scene = dict(engine=args.engine, kind=args.part or ("usb_a" if args.engine == "finest" else "circle"),
                 seed=args.seed, tilt=args.tilt if args.tilt is not None else (4. if args.engine == "finest" else 0.),
                 yaw=args.yaw, azimuth=args.azimuth)
    if args.camera_profile:
        scene["camera_profile"] = str(args.camera_profile)
    if args.layout_xy_mm:
        scene["layout_xy_mm"] = args.layout_xy_mm
    plan = None if args.agent else args.plan or ROOT / "config/plans/observe.json"
    settings = Settings.from_config(json.loads(args.config.read_text()))
    settings.api_key_file = settings.script = ""
    if args.agent and not args.compare_verify_bottom and not os.environ.get("OPENAI_API_KEY", "").strip():
        sim.error("使用 --agent 时需要设置 OPENAI_API_KEY")
    default_task = {"jaka-finest": FINEST_PICK, "jaka-pick": TASK}.get(args.engine, HELD)
    if args.compare_verify_bottom:
        from harness.session import prepare_live_api
        from simulation.probe_comparison import run_comparison

        try:
            settings = prepare_live_api(settings, label="仿真对照")
        except (ValueError, RuntimeError) as exc:
            sim.error(str(exc))
        return run_comparison(scene, args.task or default_task, part, settings,
                              args.results or ROOT / "results/sim-comparison")
    session = SimSession(scene, args.task or default_task, plan)
    session.workpiece = part
    print(f"[{args.engine}] {scene['kind']} · " + (f"{settings.model} / {settings.reasoning_effort}" if args.agent else "离线计划，无 API"))
    episode = SimEpisode(session, settings, args.results or ROOT / "results/sim")
    episode.run()
    print(episode.rec.dir)
    for error in session.errors + episode.errors:
        print(error)
    return int(bool(session.errors or episode.errors or session.over
                    or episode.end in ("error", "gateway_error", "episode_over")))


if __name__ == "__main__":
    raise SystemExit(main())
