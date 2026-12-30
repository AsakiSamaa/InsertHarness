"""Offline plan replay. No hardware or model client."""
import argparse
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent


def offline(event, args):
    if event in {"socket.connect", "socket.getaddrinfo", "socket.bind"}:
        raise RuntimeError("Network disabled in preview")


def main():
    os.environ["ALLOW_MOTION"] = "0"
    os.environ.setdefault("MUJOCO_GL", "osmesa")
    os.environ.setdefault("PYOPENGL_PLATFORM", os.environ["MUJOCO_GL"])
    sys.addaudithook(offline)
    from harness.runtime.episode import Settings
    from simulation.session import SimEpisode, SimSession

    parser = argparse.ArgumentParser(description=__doc__)
    engines = ["finest"]
    if (ROOT / "assets/peginhole/workcell.xml").is_file():
        engines.extend(["jaka", "jaka-pick"])
    parser.add_argument("--engine", choices=engines, default="finest")
    parser.add_argument("--part", default="usb_a", help="FINEST task")
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    finest = args.engine == "finest"
    scenario = dict(engine=args.engine, kind=args.part if finest else "circle",
                    seed=1, tilt=4. if finest else 0., yaw=0., azimuth=0.)
    default = "finest.json" if finest else "observe.json"
    session = SimSession(scenario, "离线仿真", args.plan or ROOT / "config/plans" / default)
    episode = SimEpisode(session, Settings(api_key_file="", model="offline"), args.results)
    episode.run()
    print(episode.end, episode.rec.dir)
    for message in episode.errors + session.errors:
        print(message, file=sys.stderr)
    return int(bool(episode.errors or session.errors or episode.end != "finish"))


if __name__ == "__main__":
    raise SystemExit(main())
