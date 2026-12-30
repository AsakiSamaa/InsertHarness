"""Read-only JAKA log monitor. Run with python3 harness/scripts/view_jaka.py."""
from __future__ import annotations

import argparse
import errno
import hashlib
import json
import math
import mimetypes
import os
import re
import subprocess
import sys
import time
from http.client import HTTPConnection, HTTPException
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from view_results import ROOT, Handler, inside, read_json, read_lines

WEB = ROOT / "web/jaka_monitor"
RUN = re.compile(r"jaka-[\w.-]+-(\d{8}T\d{6})(?:-(\d+))?")
FRAME = re.compile(r"(?:pair-\d+_(?:over_shoulder|wrist)|(?:diagnostic|fit-\d+)_(?:external|wrist))\.jpg")
META = ("events.jsonl", "cells.jsonl", "result.json", "active_cell.json", "controller-audit.json")
SECRET = re.compile(r"sk-[\w-]{12,}|Bearer\s+\S+|(?:api[_-]?key|token|password)\s*['\"]?\s*[:=]\s*['\"]?[^\s,'\"}]+", re.I)


def clean(text):
    return SECRET.sub("[REDACTED]", str(text or ""))[:24000]


def number(x):
    return isinstance(x, (int, float)) and math.isfinite(x)


def six(values):
    if isinstance(values, list) and len(values) == 6 and all(map(number, values)):
        return values
    return None


def signature(path):
    try:
        s = path.stat()
        return s.st_ino, s.st_mtime_ns, s.st_size
    except FileNotFoundError:
        return 0, 0, 0


def samples(path, offset):
    """Tail append-only telemetry. Never acknowledge a partially flushed line."""
    out = []
    if not path.is_file():
        return out, 0
    with path.open("rb") as f:
        f.seek(offset)
        while len(out) < 4096:
            line = f.readline()
            if not line.endswith(b"\n"):
                break
            offset = f.tell()
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if not isinstance(row, dict) or not number(row.get("time_s")):
                continue
            hand = row.get("hand")
            dm = None
            if isinstance(hand, dict) and hand.get("driver") == "dm_tac_g":
                dm = dict(init=hand.get("dm_init"), grasp=hand.get("dm_grasp"),
                          opening=hand.get("opening_permille"), t=hand.get("status_time"))
            unchanged = row.get("raw_unchanged_s")
            out.append(dict(t=row["time_s"], world=six(row.get("world")), raw=six(row.get("raw")),
                            delta=six(row.get("delta")), q=six(row.get("q")),
                            contact=row.get("contact_mode") is True, step=row.get("step"),
                            rawUnchangedS=unchanged if number(unchanged) and unchanged >= 0 else None,
                            rawFrozen=row.get("raw_frozen") is True, dm=dm, fault=clean(row.get("fault"))))
    return out, offset


def photo(seq, record):
    views = record.get("views", {})
    return dict(seq=seq, t=record.get("t"), turn=record.get("turn"),
                files={"external": f"pair-{seq}_over_shoulder.jpg", "wrist": f"pair-{seq}_wrist.jpg"},
                valid={k: v.get("valid") for k, v in views.items()}, fits=[])


def fit(e):
    return dict(t=e.get("t"), label=clean(e.get("label")), method=clean(e.get("method")),
                accepted=e.get("accepted"), difference=e.get("difference_mm"),
                xy=e.get("xy_difference_mm"), valid=e.get("valid_depth_pixels"),
                issues=[clean(x) for x in e.get("issues", [])],
                files={cam: Path(name).name for cam, name in e.get("overlays", {}).items()
                       if name and FRAME.fullmatch(Path(name).name)})


def cell(row, replies):
    reply = replies.get(row.get("turn"), {})
    return dict(id=row.get("cell"), turn=row.get("turn"), t=row.get("t"), seconds=row.get("seconds"),
                code=clean(row.get("code")), output=clean(row.get("output")), error=clean(row.get("error")),
                status=row.get("status"), stopped=row.get("stopped"),
                calls=[clean(c.get("name")) for c in row.get("calls", [])],
                reply=clean(reply.get("text")), latency=reply.get("seconds"))


def details(run, config):
    """Only publish monitor fields. Settings, prompts and private reasoning stay off the wire."""
    result = read_json(inside(run, "result.json"), {})
    audit = read_json(inside(run, "controller-audit.json"), {})
    active = read_json(inside(run, "active_cell.json"), {})
    pairs, replies, reviews, decisions, timings = {}, {}, {}, {}, {}
    station = start = operator = hard_stop = {}
    history_prefix = False
    operator_wait = 0.
    hand_startup = None
    hand = {}
    fault = ""
    for e in read_lines(inside(run, "events.jsonl")):
        kind = e.get("kind")
        if kind == "station":
            station = e
        elif kind in ("gripper_waiting_for_clearance", "gripper_activating", "gripper_ready",
                      "gripper_waiting_for_recheck", "gripper_waiting_for_hold"):
            hand_startup = kind
            hand = e.get("hand") or {}
        elif kind in ("passive_inputs", "gripper_observed", "gripper_result"):
            hand = e.get("hand") or {}
        elif kind == "start":
            start = e
        elif kind == "history":
            history_prefix = bool(e.get("history_prefix"))
        elif kind == "history_fallback":
            history_prefix = False
        elif kind == "operator_wait" and number(e.get("total_s")):
            operator_wait = e["total_s"]
            if e.get("turn") in decisions and number(e.get("seconds")):
                decisions[e["turn"]]["wait"] += e["seconds"]
        elif kind == "pair":
            pairs[e["seq"]] = photo(e["seq"], e)
        elif kind == "localize" and e.get("pair") in pairs:
            pairs[e["pair"]]["fits"].append(fit(e))
        elif kind == "reply":
            replies[e["turn"]] = e
        elif kind == "decision" and isinstance(e.get("turn"), int):
            turn = e["turn"]
            latency = replies.get(turn, {}).get("seconds")
            decisions[turn] = dict(turn=turn, t=e.get("t"), tool=clean(e.get("tool")),
                                   reason=clean(e.get("reason")), roadmap=clean(e.get("roadmap")), wait=0.,
                                   latency=latency if number(latency) else None)
        elif kind == "plan_event" and e.get("turn") in decisions:
            decisions[e["turn"]].update(event=clean(e.get("event")), steps=e.get("steps"),
                                        discarded=e.get("discarded_steps"))
        elif kind == "tool_call_timing" and e.get("turn") in decisions and number(e.get("s")):
            item = decisions[e["turn"]]
            item["local"] = max(0., e["s"] - item["wait"])
        elif kind == "review" and isinstance(e.get("turn"), int):
            step = e.get("plan_step")
            review_id = e["turn"], step
            if e["turn"] in decisions:
                item = decisions[e["turn"]]
                for key in ("preflight_s", "execution_s"):
                    if number(e.get(key)):
                        previous = timings.get((review_id, key), 0.)
                        item[key] = item.get(key, 0.) + e[key] - previous
                        timings[review_id, key] = e[key]
            reviews[review_id] = dict(planStep=step,
                turn=e["turn"], t=e.get("t"), phase=clean(e.get("phase")), allowText=e.get("allow_text") is True,
                method=clean(e.get("method")), call=clean(e.get("call")), reason=clean(e.get("reason")),
                description=clean(e.get("description")), pair=e.get("pair"),
                result=clean(e.get("result") or e.get("error")))
        elif kind == "operator_stop":
            operator = e
        elif kind == "hard_stop":
            hard_stop = e
        elif kind in ("error", "shutdown_error"):
            fault = clean(e.get("error") or e.get("traceback"))
    if not pairs:
        files = {k: f"diagnostic_{k}.jpg" for k in ("external", "wrist")
                 if inside(run, f"frames/diagnostic_{k}.jpg").is_file()}
        if files:
            pairs[0] = dict(seq=0, files=files, valid={}, fits=[])
    cells = [cell(r, replies) for r in read_lines(inside(run, "cells.jsonl"))]
    if active.get("status") in ("running", "operator_interrupted") and not any(
            c["id"] == active.get("cell") for c in cells):
        cells.append(cell(active, replies))
    settings = result.get("settings") or start.get("settings") or {}
    card = result.get("card") or start.get("card") or {}
    stopped_at = operator.get("t") or hard_stop.get("t")
    operator = result.get("operator_stop") or operator
    stop = operator.get("arm") or audit.get("stop") or hard_stop
    errors = result.get("errors") or []
    limits = station.get("limits") or read_json(config, {})
    limits = {k: limits.get(k) for k in ("free_stop_N", "contact_stop_N", "moment_stop_Nm")}
    residuals, holdout = station.get("fit_residuals") or {}, station.get("holdout") or {}
    return dict(task=result.get("task") or card.get("task"), instruction=clean(result.get("instruction")),
                resumedFrom=clean(card.get("resumed_from")), historyPrefix=history_prefix,
                freeSpeed=station.get("speed_mm_s") if number(station.get("speed_mm_s")) else None,
                readOnly=result.get("read_only", card.get("read_only", station.get("motion") is False)),
                model=clean(settings.get("model")), effort=clean(settings.get("reasoning_effort")),
                turns=result.get("turns", len(replies)), seconds=result.get("seconds"),
                operatorWait=result.get("operator_wait_s", operator_wait),
                end=result.get("end"), summary=clean((result.get("finish") or {}).get("summary")),
                reason=clean(operator.get("reason")), confirmed=stop.get("confirmed"), stoppedAt=stopped_at,
                handWarning=operator.get("gripper_command_may_continue"), handStartup=hand_startup,
                gripper=station.get("gripper_driver") or hand.get("driver") or audit.get("gripper_driver"),
                stroke=station.get("stroke_m"), gripPercent=station.get("gripper_force_percent"),
                opening=hand.get("opening_permille"), dmInit=hand.get("dm_init"), dmGrasp=hand.get("dm_grasp"),
                fault=clean(result.get("fault") or audit.get("fault") or hard_stop.get("reason")
                            or fault or (errors[0] if errors else "")),
                payload=audit.get("payload") or station.get("payload"), commands=audit.get("servo_commands"),
                massKg=station.get("mass_kg"), fitPassed=residuals.get("passed"),
                fitForce=residuals.get("force_max_n"), fitMoment=residuals.get("moment_max_nm"),
                holdoutPassed=holdout.get("passed"), holdoutCount=holdout.get("poses"),
                limits=limits, recordedLimits=bool(station.get("limits")), scale=six(station.get("raw_unit_scale")),
                pairs=list(pairs.values()), cells=cells, reviews=list(reviews.values()),
                decisions=list(decisions.values()))


class Monitor:
    def __init__(self, root, config=ROOT / "config/jaka.peg.local.json"):
        self.root = Path(root).resolve()
        self.config = Path(config)
        self.stop = Path(os.environ.get("XDG_RUNTIME_DIR", "/tmp")) / f"gello-jaka-{os.getuid()}" / "STOP"

    def identity(self):
        # Reuse only a server that understands startup events for this station.
        paths = [str(self.root), str(self.config.resolve()), str(self.stop)]
        return {"service": "fast-rua-jaka", "schema": 9,
                "source": hashlib.sha256(json.dumps(paths).encode()).hexdigest()}

    def runs(self):
        names = []
        for path in self.root.glob("jaka-*"):
            match = RUN.fullmatch(path.name)
            if match and not path.is_symlink() and path.is_dir():
                names.append((match[1], int(match[2] or 0), path.name))
        return [name for _, _, name in sorted(names, reverse=True)]

    def frame(self, run, name):
        if not RUN.fullmatch(run) or not FRAME.fullmatch(name):
            raise ValueError("Invalid image")
        folder = inside(self.root, run)
        if (folder / "frames").is_symlink() or (folder / "frames" / name).is_symlink():
            raise ValueError("Invalid image")
        return inside(folder, "frames/" + name).read_bytes()

    def state(self, selected="", previous="", revision="", offset=0, inode=""):
        runs = self.runs()
        if selected and selected not in runs:
            raise FileNotFoundError
        data = dict(runs=runs, stopFile=self.stop.exists())
        if not runs:
            return data
        name = selected or runs[0]
        run = inside(self.root, name)
        path = inside(run, "wrench.jsonl")
        ident, stamp, size = signature(path)
        meta = [signature(inside(run, p)) for p in META]
        key = hashlib.sha256(repr((name, meta, signature(self.config))).encode()).hexdigest()[:20]
        if name != previous or revision != key:
            data["detail"] = details(run, self.config)
        reset = name != previous or str(ident) != inode or not 0 <= offset <= size
        rows, cursor = samples(path, 0 if reset else offset)
        if meta[2][2] or meta[4][2]:
            phase = "history"
        elif stamp:
            phase = "live" if time.time() - stamp / 1e9 < 2 else "stale"
        else:
            phase = "waiting" if time.time() - run.stat().st_mtime < 30 else "stale"
        data.update(run=name, phase=phase, revision=key, reset=reset, samples=rows,
                    offset=cursor, inode=str(ident), more=len(rows) == 4096 and cursor < size)
        return data


class JakaHandler(Handler):
    def end_headers(self):
        self.send_header("Content-Security-Policy", "default-src 'self'; frame-ancestors 'none'; object-src 'none'")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        super().end_headers()

    def do_GET(self):
        host = self.headers.get("Host", "").split(":")[0]
        if host not in ("127.0.0.1", "localhost"):
            return self.send({"error": "Local access only"}, status=403)
        url = urlparse(self.path)
        query = parse_qs(url.query)
        def get(key):
            return query.get(key, [""])[0]

        monitor = self.server.results
        try:
            if url.path == "/favicon.ico":
                return self.send(b"", "image/x-icon", status=204)
            if url.path == "/api/health":
                return self.send(monitor.identity())
            if url.path == "/api/state":
                return self.send(monitor.state(get("run"), get("previous"), get("revision"),
                                               int(get("offset") or 0), get("inode")))
            if url.path == "/api/frame":
                return self.send(monitor.frame(get("run"), get("name")), "image/jpeg")
            if url.path in ("/", "/index.html", "/style.css", "/app.js"):
                path = WEB / (url.path[1:] or "index.html")
                return self.send(path.read_bytes(), mimetypes.guess_type(path)[0])
            raise FileNotFoundError
        except (BrokenPipeError, ConnectionResetError):
            pass
        except FileNotFoundError:
            self.send({"error": "Not found"}, status=404)
        except ValueError:
            self.send({"error": "Invalid data"}, status=400)
        except (KeyError, TypeError, OSError):
            self.send({"error": "Log unavailable"}, status=503)


def matching_monitor(port, monitor):
    conn = HTTPConnection("127.0.0.1", port, timeout=.4)
    try:
        conn.request("GET", "/api/health")
        response = conn.getresponse()
        return response.status == 200 and json.loads(response.read(1024)) == monitor.identity()
    except (HTTPException, OSError, ValueError):
        return False
    finally:
        conn.close()


def bind_monitor(port, monitor):
    for candidate in range(port, min(port + 8, 65536)):
        try:
            server = ThreadingHTTPServer(("127.0.0.1", candidate), JakaHandler)
        except OSError as exc:
            if exc.errno != errno.EADDRINUSE:
                raise
            if matching_monitor(candidate, monitor):
                return None, candidate
            continue
        server.results = monitor
        return server, server.server_port
    raise OSError(f"No available local monitoring port starting at {port}")


def open_browser(url):
    if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        print("没有图形桌面，请在工位浏览器打开上方地址。", file=sys.stderr)
        return
    try:
        subprocess.Popen(["xdg-open", url], start_new_session=True, stdin=subprocess.DEVNULL,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except OSError as exc:
        print(f"浏览器未启动，请手动打开 {url} ({exc})", file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=os.getenv("OUT_DIR", ROOT / "results/real"))
    parser.add_argument("--robot-config", type=Path, default=os.getenv("ROBOT_CONFIG", ROOT / "config/jaka.peg.local.json"))
    parser.add_argument("--port", type=int, default=8877)
    parser.add_argument("--open", action="store_true", help="Open the local monitor in the desktop browser")
    args = parser.parse_args()
    try:
        server, port = bind_monitor(args.port, Monitor(args.results, args.robot_config))
    except (OSError, OverflowError) as exc:
        parser.exit(1, f"JAKA monitor unavailable: {exc}\n")
    url = f"http://127.0.0.1:{port}/"
    print("JAKA monitor" if server else "JAKA monitor (already running)", url, flush=True)
    if args.open:
        open_browser(url)
    if server is None:
        return
    with server:
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
