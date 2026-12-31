"""Paired independent simulation episodes with and without the optional bottom probe."""
from dataclasses import replace
from datetime import datetime
import json

from .session import SimEpisode, SimSession


class _ComparisonEpisode(SimEpisode):
    def _setup(self):
        super()._setup()
        # The two groups share one account. A new episode cannot fix exhausted credit.
        self.gateway.stop_on_empty_balance = True


def _summary(folder, group, enabled):
    result = json.loads((folder / "result.json").read_text())
    verdict = result["verdict"]
    probes = []
    with (folder / "events.jsonl").open() as events:
        for event in map(json.loads, events):
            if event["kind"] != "plan_event":
                continue
            for step in event["attempted_steps"]:
                if step["skill"] == "verify_bottom":
                    data = (step if "data" in step else event["last_result"])["data"]
                    if data.get("started"):
                        probes.append(data.get("bottom", {}).get("elapsed_s"))
    return dict(group=group, verify_bottom_enabled=enabled, path=f"{group}/{folder.name}",
                end=result["end"], finish=(result["finish"] or {}).get("status"),
                success=result["success"] if verdict else None, turns=result["turns"],
                tokens=result["tokens"], elapsed_s=result["seconds"], probe_times_s=probes,
                **{k: verdict.get(k) for k in ("time_s", "depth_mm", "lifted", "seated_in_grasp",
                                              "released", "withdrawn", "bottom_contact", "native")})


def _report(root, scene, settings, rows):
    summary = dict(scene=scene, model=settings.model, reasoning_effort=settings.reasoning_effort,
                   max_turns=settings.max_turns, budget_s=settings.budget_s, runs=rows)
    (root / "comparison.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    lines = ["# 可选触底核验对照", "",
             f"{scene['engine']} · {scene['kind']} · seed {scene['seed']} · {settings.model} · {settings.reasoning_effort}",
             "", "A 组可自主调用触底核验。B 组隐藏该工具。两组都在接触后自动采图。", "",
             "| 组别 | 结束原因 | 任务通过 | 夹持时触底 | 已松爪 | 已撤离 | 最终接触孔底 | 最终深度 mm | 核验次数 | 决策轮数 | 仿真 s | 总耗时 s | 输入 token | 其中缓存 | 输出 token |",
             "|---|---|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    def show(value):
        if isinstance(value, bool):
            return "是" if value else "否"
        if isinstance(value, float):
            return f"{value:.3f}"
        return str(value) if value is not None else "—"

    for row in rows:
        tokens = row["tokens"]
        cells = [f"[{row['group']}]({row['path']}/result.json)", row["end"], row["success"],
                 row["seated_in_grasp"], row["released"], row["withdrawn"], row["bottom_contact"],
                 row["depth_mm"], len(row["probe_times_s"]), row["turns"], row["time_s"], row["elapsed_s"],
                 tokens["prompt"], tokens["cached"], tokens["completion"]]
        lines.append("| " + " | ".join(map(show, cells)) + " |")
    if len(rows) < 2 or any(r["end"] in ("error", "gateway_error") for r in rows):
        lines += ["", "实验未完整运行，两组无法比较。"]
    elif not rows[0]["probe_times_s"]:
        lines += ["", "A 组未执行触底核验。本轮只比较了工具是否可用，无法估计执行该动作的效果。"]
    lines += ["", "每组独立决策一次。仿真时间只随物理步进增加，总耗时包含推理、观测和初始化。"]
    path = root / "comparison.md"
    path.write_text("\n".join(lines) + "\n")
    print(f"对照报告 {path}", flush=True)


def run_comparison(scene, instruction, part, settings, results):
    """Start each group from a new scene, conversation, gateway and observation archive."""
    settings = replace(settings, auto_capture=True)
    root = results / datetime.now().strftime("%Y%m%dT%H%M%S-%f")
    root.mkdir(parents=True)
    print(f"对照实验目录 {root}", flush=True)
    rows = []
    for group, enabled in (("A", True), ("B", False)):
        print(f"[{group}] 触底核验{'可选' if enabled else '隐藏'}", flush=True)
        session = SimSession(scene.copy(), instruction, verify_bottom=enabled)
        session.workpiece = part
        episode = _ComparisonEpisode(session, settings, root / group)
        episode.run()
        rows.append(_summary(episode.rec.dir, group, enabled))
        print(f"[{group}] {episode.end} · {episode.turns} 轮 · {episode.rec.dir}", flush=True)
        if episode.end in ("error", "gateway_error") or session.errors or episode.errors:
            print(f"[{group}] 运行异常，请查看本组 result.json 的 errors。")
            _report(root, scene, settings, rows)
            return 1
    _report(root, scene, settings, rows)
    return 0
