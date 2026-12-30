"use strict";

const $ = id => document.getElementById(id);
const set = (id, value) => { $(id).textContent = value ?? "—"; };
const fixed = (n, digits = 2) => Number.isFinite(n) ? n.toFixed(digits) : "—";
const fmt = n => Number.isFinite(n) ? n.toLocaleString("en-US") : "—";
const target = name => ({peg:"销", hole:"孔"}[name] || name);
const method = name => ({bbox:"粗框", circle:"圆拟合", sam2:"SAM 2"}[name] || name);
const last = a => a[a.length - 1];
function el(tag, text, cls) {
  const node = document.createElement(tag);
  if (text != null) node.textContent = text;
  if (cls) node.className = cls;
  return node;
}
function stamp(name) {
  const m = name.match(/(\d{4})(\d\d)(\d\d)T(\d\d)(\d\d)(\d\d)(?:-(\d+))?$/);
  return m ? `${m[1]}-${m[2]}-${m[3]}  ${m[4]}:${m[5]}:${m[6]}${m[7] ? " #" + m[7] : ""}` : "—";
}
function duration(s) {
  if (!Number.isFinite(s)) return "—";
  const ms = Math.round(10 * s);
  return String(Math.floor(ms / 600)).padStart(2,"0") + ":" + (ms % 600 / 10).toFixed(1).padStart(4, "0");
}
function show(title, sections, picture) {
  set("detailTitle", title);
  const body = $("detailBody");
  body.replaceChildren();
  $("detail").classList.toggle("wide", !!picture);
  if (picture) body.append(picture.cloneNode());
  for (const [label, text, code] of sections) {
    if (text == null || text === "") continue;
    if (label) body.append(el("h3", label));
    body.append(el(code ? "pre" : "p", text));
  }
  $("detail").showModal();
  $("detail").scrollTop = 0;
}
$("dismiss").onclick = () => $("detail").close();
$("detail").onclick = e => {
  const b = $("detail").getBoundingClientRect();
  if (e.clientX < b.left || e.clientX > b.right || e.clientY < b.top || e.clientY > b.bottom) $("detail").close();
};
$("fullscreen").hidden = !document.fullscreenEnabled;
$("fullscreen").onclick = async () => {
  if (document.fullscreenElement) await document.exitFullscreen();
  else await document.documentElement.requestFullscreen();
};

let state = {}, info = {}, trace = [], selectedPair = null, reverse = true;
let runList = "", pollTimer, pending;
const phases = {
  history:["历史记录", ""], live:["日志更新中","good"], stale:["数据已中断","warn"],
  waiting:["等待采样",""], offline:["监控断开","bad"], empty:["暂无记录",""]
};
function badge(id, label, tone) {
  set(id, label);
  $(id).className = "badge " + (tone || "");
}
function result() {
  if (info.fault || ["error", "gateway_error"].includes(info.end)) return ["运行异常","bad"];
  if (info.end === "operator_stop" || info.reason) return ["人工中止", "warn"];
  if (info.end === "finish") return ["已结束",""];
  if (info.end) return [info.end, "warn"];
  if (state.phase !== "history" && !state.stopFile && info.handStartup === "gripper_waiting_for_recheck")
    return ["掉落报警，等待复查","bad"];
  if (state.phase === "live" && !state.stopFile) {
    if (info.handStartup === "gripper_waiting_for_hold") return ["等待带件确认","warn"];
    if (info.handStartup === "gripper_waiting_for_clearance") return ["等待夹爪确认","warn"];
    if (info.handStartup === "gripper_activating") return ["夹爪自检中","warn"];
    if (last(info.reviews || [])?.phase === "waiting") return ["等待现场判断","warn"];
  }
  return {live:["记录中","good"], history:["记录结束",""], stale:["状态未知","warn"]}[state.phase] || ["等待中",""];
}
function taskName() {
  return {peg_in_hole:"圆柱销插孔", insert_dimm:"台式机 DIMM 垂直插装", inspect:"工位只读检查"}[info.task] || info.task || "等待任务";
}
function commandReason() {
  return {ctrl_c:"Ctrl+C", q:"按键 Q"}[info.reason] || info.reason || "";
}
function taskDetails() {
  const confirmation = info.confirmed === true ? "停止请求已确认" : info.confirmed === false ? "停止请求未确认" : "";
  show(taskName(), [
    ["运行记录", state.run], ["任务指令", info.instruction], ["模型", info.readOnly ? "只读脚本" : [info.model, info.effort].join("  ")],
    ["续接来源", info.resumedFrom ? info.resumedFrom + (info.historyPrefix ? " · 摘要和加密上下文" : " · 摘要与近期观测") : ""],
    ["自由移动限速", info.freeSpeed == null ? "" : info.freeSpeed + " mm/s"],
    ["已扣除的现场等待时间", info.operatorWait ? duration(info.operatorWait) : ""],
    ["运行结果", [result()[0],commandReason(),confirmation].filter(Boolean).join(" · ")],
    ["夹爪", info.handWarning ? "停止请求后夹爪指令可能仍在执行" : $("gripperState").textContent],
    ["夹力设定", info.gripPercent == null ? "" : info.gripPercent + "%（设备设定百分比，无法换算为牛顿）"],
    ["空载拟合", info.fitPassed == null ? "" : fixed(info.massKg, 3) + " kg · " +
      (info.fitPassed ? "通过" : "超差") + " · 最大残差 " + fixed(info.fitForce, 3) + " N / " + fixed(info.fitMoment, 3) + " N·m"],
    ["独立静态验证", info.holdoutPassed == null ? "" : info.holdoutCount + " 个姿态 · " +
      (info.holdoutPassed ? "通过" : "超差")],
    ["总结", info.summary], ["异常", info.fault, true],
  ]);
}
$("taskInfo").onclick = taskDetails;
function limits() {
  const l = info.limits || {};
  set("limitLabel", info.recordedLimits ? "当次保护" : "当前配置");
  set("limitFree", "自由 " + (l.free_stop_N ?? "—") + " N");
  set("limitContact", "接触 " + (l.contact_stop_N ?? "—") + " N");
  set("profile", {uncalibrated:"未标定 · 仅原始值", provisional:"负载标定 · 暂定", verified:"负载标定 · 已验证"}[info.payload] || "");
}
$("guide").onclick = () => {
  const l = info.limits || {};
  const steady = last(trace)?.rawUnchangedS;
  show("六维力与停止判定", [
    [info.recordedLimits ? "本次记录的阈值" : "当前配置参考值",
     [`自由运动 ${l.free_stop_N ?? "—"} N`, `接触运动 ${l.contact_stop_N ?? "—"} N`, l.moment_stop_Nm && `力矩 ${l.moment_stop_Nm} N·m`].filter(Boolean).join("  ·  ")],
    ["", info.recordedLimits ? "" : "这次日志未记录生效阈值。页面显示本机配置文件中的值，实际运行时可能不同。"],
    ["原始六维读数", Number.isFinite(steady) ?
      `截至最新状态包，六个分量已连续 ${fixed(steady, 3)} s 不变。该时长仅供排查。控制柜持续发包不能单独证明腕部传感器在更新。` : ""],
    ["补偿后合力", "原始信号经标定偏置和负载重力补偿，转换到基座坐标系。动作前和执行期间检查 √(Fx² + Fy² + Fz²)，达到或超过阈值即触发保护。力矩独立检查。残余漂移会计入合力。"],
    ["局部力差", "建立局部参考后，控制器还会检查当前六维力与参考的矢量差。自由路径运动会清除局部参考。"],
    ["闭爪前后腕力差", "同一姿态下，用当前补偿后的腕力减去闭爪前的腕力。X、Y、Z 分量沿机械臂基座轴。这个差值不能换算为两指夹紧力，也不能单独判定板条滑移。"],
    ["夹爪状态", "dm_init=1 表示初始化完成。dm_grasp=1 表示到位且未检测到物体，2 表示检测到夹物，3 是设备掉落报警。报警时需停机核实实物。开度或腕力变化不能单独判定掉落。"],
    ["读图", "横轴从第一条力采样开始计时，均值与峰值基于所选时段的合量。移动指针可查看单个样本。原始值包含负载，不能与保护阈值直接比较。监控仅显示日志，停止状态以控制器为准。"]
  ]);
};

function renderTask() {
  if (state.more) badge("phase", "加载历史采样");
  else badge("phase", ...phases[state.phase || "empty"]);
  set("stamp", stamp(state.run || ""));
  set("runId", state.run);
  const latest = last(trace);
  const dm = info.gripper === "dm_tac_g" || !!latest?.dm;
  set("gripper", state.run ? (dm ? "+ DM-Tac G" : "+ HAND-E") : "");
  const h = latest?.dm || {init:info.dmInit, grasp:info.dmGrasp, opening:info.opening};
  const grip = h.grasp === 3 ? "掉落报警" : h.init === 1 ? ["移动中","到位 · 未检测到物体","检测到夹物"][h.grasp] :
      h.init === 2 ? "初始化中" : "未初始化";
  const gap = info.stroke && h.init === 1 && Number.isFinite(h.opening) ?
      " · 约 " + fixed(h.opening * info.stroke, 1) + " mm" : "";
  set("gripperState", dm && (Number.isFinite(h.init) || h.grasp === 3) ? "最近反馈 · " + grip + gap : "");
  $("stopFile").hidden = !state.stopFile;
  const fault = info.fault || latest?.fault;
  let warning = info.handWarning ? "停止请求后夹爪指令可能仍在执行" :
      info.confirmed === false ? "停止请求未确认" : fault?.trim().split("\n").pop();
  if (!warning && state.phase !== "history" && !state.stopFile && !info.reason && !info.end &&
      info.handStartup === "gripper_waiting_for_recheck")
    warning = "夹爪返回掉落报警（dm_grasp=3）。已取下工件请在终端按 q 退出，恢复空载到位后重新开始。带件接续需要 dm_grasp=2。小写 s 只复查反馈，不会清报警或执行运动。";
  if (!warning && state.phase === "live" && !state.stopFile && !info.reason && !info.end) {
    if (info.handStartup === "gripper_waiting_for_hold")
      warning = "请核实物件夹持稳定、人员已离开工作区。启动终端按小写 s 从当前位姿带件接续，n 或 q 退出。";
    if (info.handStartup === "gripper_waiting_for_clearance")
      warning = (dm ? "DM-Tac G 将单向张开回零，须备好独立停机手段。" : "HAND-E 自检会开合夹指。") +
        "请确认夹爪空载、人员和障碍物已远离夹爪，再到启动终端按大写 S。按 q 或 Ctrl+C 中止任务。";
    if (info.handStartup === "gripper_activating")
      warning = dm ? "DM-Tac G 正在张开回零，软件无法保证停爪。" : "HAND-E 正在自检，请保持夹爪周围清空。";
    const review = last(info.reviews || []);
    if (!warning && review?.phase === "waiting") {
      const keys = review.method === "field_check" ?
        "现场核查不授权运动。s 确认描述属实，n 表示不符或无法核实。" :
        "核对本次动作。s 确认一次，n 拒绝并重新推理。";
      const textHint = review.allowText ? "按 t 输入建议，回车发给模型，不授权运动。" : "";
      warning = "推理计时暂停。请在启动终端操作。" + keys + textHint +
        "q / Ctrl+C 随时中止。图像 #" + review.pair + " · " + review.description;
    }
  }
  $("notice").hidden = !warning;
  set("notice", warning?.slice(0, 220));
  badge("outcome", ...result());
  set("taskName", taskName());
  set("model", info.readOnly ? "本地只读脚本" : info.model || "—");
  set("effort", info.readOnly ? "" : info.effort || "");
  const span = trace.length ? latest.t - trace[0].t : null;
  set("seconds", duration(info.seconds ?? span));
  $("seconds").title = info.seconds == null ? "力采样时长" : "任务运行时长";
  set("turns", info.turns);
  set("countLabel", info.commands == null ? "执行步数" : "伺服指令");
  set("count", fmt(info.commands ?? latest?.step));
  $("angles").replaceChildren(...Array.from({length:6}, (_, i) => {
    const node = el("span", "J" + (i + 1));
    node.append(el("b", latest?.q ? fixed(latest.q[i] * 180 / Math.PI, 1) + "°" : "—"));
    return node;
  }));
  limits();
}

function renderEvents() {
  const list = $("events"), entries = [];
  const add = (title, desc, t, tone, action) => {
    const b = el("button", null, "entry " + tone);
    const text = el("div");
    text.append(el("strong", title), el("small", desc));
    b.append(text, el("time", Number.isFinite(t) ? "+" + fixed(t, 1) + " s" : ""));
    b.append($("nextPair").firstElementChild.cloneNode(true));
    b.onclick = action;
    entries.push(b);
  };
  const events = [...(info.cells || []), ...(info.reviews || []), ...(info.decisions || [])].sort((a,b) => a.t - b.t);
  for (const c of events) {
    if (c.tool) {
      const title = "第 " + c.turn + " 轮 · " + c.tool + (c.event ? " · " + c.event : "");
      const elapsed = v => v == null ? "" : fixed(v, 3) + " s";
      add(title, c.reason, c.t, "", () => show(title, [
        ["观测与目标", c.reason],
        ...(c.roadmap ? [["任务计划", c.roadmap]] : []),
        ...(c.event ? [["触发事件", c.event], ["本地步骤", String(c.steps)], ["已撤销的后续步骤", String(c.discarded)]] : []),
        ["模型请求", elapsed(c.latency)],
        ["现场确认等待", elapsed(c.wait)], ["本地工具合计（不含等待）", elapsed(c.local)],
        ["其中预检", elapsed(c.preflight_s)], ["其中执行", elapsed(c.execution_s)]
      ]));
      continue;
    }
    if (c.phase) {
      const phase = {requested:"待补充原动作", waiting:"等待现场判断", confirmed:"现场已确认",
        declined:"现场拒绝", returned:"已返回执行结果", observed:"仅复查", checked:"现场回复", invalid:"方案无效",
        guidance:"现场文字 · 未授权动作",
        error:"执行或复检异常", interrupted:"已中止", stopped:"已停止"}[c.phase] || c.phase;
      const title = (c.planStep ? "步骤 " + c.planStep + " · " : "") + (c.method ? phase + " · " + c.method : phase);
      add(title, "第 " + c.turn + " 轮 · " + (c.description || c.reason), c.t,
        c.phase === "returned" ? "good" : "warn", () => show(title, [
          ["提交依据", c.reason], ["候选动作", c.description], ["调用参数", c.call, true],
          [c.phase === "guidance" ? "给模型的文字" : "执行反馈", c.result, true]
        ]));
      continue;
    }
    const title = c.calls.length ? "robot." + c.calls[0] + (c.calls.length > 1 ? "  +" + (c.calls.length - 1) : "") : "Python";
    const loc = c.code.match(/robot\.(?:find|measure)\(\s*['"](peg|hole)['"]/);
    const met = c.code.match(/method\s*=\s*['"]([\w-]+)['"]/);
    const desc = [`第 ${c.turn ?? "—"} 轮`, loc && target(loc[1]), met && method(met[1]),
      c.error ? "异常" : c.status === "running" ? "执行中" : c.stopped ? "中止" : ""].filter(Boolean);
    add(title, desc.join(" · "), c.t, c.error ? "bad" : c.stopped ? "warn" : "good", () => {
      show(`第 ${c.turn ?? "—"} 轮 · ${title}`, [
        ["", [c.latency != null && `模型 ${fixed(c.latency)} s`, c.seconds != null && `代码执行 ${fixed(c.seconds)} s`].filter(Boolean).join("  ·  ")],
        ["模型回复", c.reply], ["Python", c.code, true], ["标准输出", c.output, true], ["错误", c.error, true]
      ]);
    });
  }
  if (info.end || info.fault || info.reason) {
    const [label, tone] = result();
    const desc = info.confirmed === true ? "停止请求已确认" : info.confirmed === false ? "停止请求未确认" :
      info.fault ? "查看错误详情" : "查看任务详情";
    add([label,commandReason()].filter(Boolean).join(" · "), desc, info.stoppedAt ?? info.seconds, tone, taskDetails);
  }
  if (reverse) entries.reverse();
  const top = list.scrollTop;
  list.replaceChildren(...entries);
  if (!entries.length) list.append(el("div", "等待执行记录", "empty"));
  list.scrollTop = top;
}
$("sort").onclick = () => {
  reverse = !reverse;
  set("sort", reverse ? "最新在前" : "最早在前");
  renderEvents();
  $("events").scrollTop = 0;
};

const cams = ["external","wrist"];
function choosePair() {
  const pairs = info.pairs || [];
  return pairs.find(p => p.seq === selectedPair) || last(pairs);
}
function movePair(change) {
  const pairs = info.pairs || [];
  const index = pairs.indexOf(choosePair()) + change;
  selectedPair = index < pairs.length - 1 ? pairs[index]?.seq : null;
  renderPhotos(true);
}
$("prev").onclick = () => movePair(-1);
$("nextPair").onclick = () => movePair(1);
$("overlay").onchange = () => renderPhotos();
$("brighten").onclick = () => {
  const on = $("wrist").querySelector("img").classList.toggle("brightened");
  $("brighten").setAttribute("aria-pressed", String(on));
};
for (const cam of cams) {
  const btn = $(cam), img = btn.querySelector("img");
  btn.onclick = () => show(img.alt + "  ·  " + $("captured").textContent, [], img);
  img.onload = () => {
    img.hidden = false;
    btn.querySelector(".empty").hidden = true;
    btn.disabled = false;
    set(cam + "Size", img.naturalWidth + " × " + img.naturalHeight);
  };
  img.onerror = () => {
    img.hidden = true;
    btn.disabled = true;
    btn.querySelector(".empty").textContent = "快照不可用";
  };
}
function renderPhotos(reset = false) {
  const pairs = info.pairs || [], pair = choosePair(), index = pairs.indexOf(pair);
  $("prev").disabled = index <= 0;
  $("nextPair").disabled = index < 0 || index >= pairs.length - 1;
  set("pair", pair ? `${index + 1} / ${pairs.length}` : "0 / 0");
  const overlay = $("overlay");
  const fits = pair?.fits || [];
  const old = reset || overlay.dataset.pair !== String(pair?.seq) ? "" : overlay.value;
  overlay.dataset.pair = String(pair?.seq);
  overlay.replaceChildren(new Option("原始画面",""));
  fits.forEach((f,i) => overlay.add(new Option(target(f.label) + " · " + method(f.method) + "  #" + (i+1), String(i))));
  overlay.disabled = !fits.length;
  overlay.value = old;
  const f = fits[overlay.value];
  for (const cam of cams) {
    const btn = $(cam), img = btn.querySelector("img");
    const file = (f || pair)?.files?.[cam];
    const url = file ? "/api/frame?" + new URLSearchParams({run:state.run, name:file}) : "";
    if (url !== img.getAttribute("src")) {
      img.hidden = true;
      btn.disabled = true;
      btn.querySelector(".empty").hidden = false;
      btn.querySelector(".empty").textContent = file ? "加载中…" : "暂无快照";
      set(cam + "Size", "");
      if (file) img.src = url;
      else img.removeAttribute("src");
    }
    set(cam + "Valid", fmt((f || pair)?.valid?.[cam]));
  }
  set("captured", !pair ? "暂无双机快照" : pair.seq ? `快照 #${pair.seq}  ·  采集于 +${fixed(pair.t)} s` : "诊断快照");
  set("fitInfo", f ? [f.accepted === true ? "已采纳" : "未采纳", f.difference != null && `双机偏差 ${fixed(f.difference)} mm`,
      f.xy != null && `XY ${fixed(f.xy)} mm`, f.issues.length && "查看原因"].filter(Boolean).join(" · ") :
      fits.length ? `${fits.length} 组定位标注` : "");
  $("fitInfo").className = f && !f.accepted ? "warn" : "";
  $("fitInfo").title = f?.issues.join("\n") || "";
  $("fitInfo").disabled = !f?.issues.length;
  $("fitInfo").onclick = f?.issues.length ? () => show("定位反馈", [["",f.issues.join("\n")]]) : null;
}

/* Wrench data use monotonic sample times, independent of the event timestamps. */
const canvas = $("graph"), ctx = canvas.getContext("2d");
const axes = [0,1,2,3];
const enabled = new Set(axes);
let startAxis = 0, hover = null, plot = null;
const legend = axes.map(i => {
  const b = el("button");
  b.dataset.axis = String(i);
  b.setAttribute("aria-pressed","true");
  b.append(el("i"), el("span"), el("b"));
  $("legend").append(b);
  b.onclick = () => {
    if (enabled.has(i) && enabled.size > 1) enabled.delete(i);
    else enabled.add(i);
    b.setAttribute("aria-pressed", String(enabled.has(i)));
    draw();
  };
  return b;
});
const colors = legend.map(b => getComputedStyle(b).getPropertyValue("--line").trim());
function plotData() {
  const src = $("source").value;
  const unit = src === "raw" && !info.scale ? "原始单位" : startAxis ? "N·m" : "N";
  const digits = startAxis ? 3 : 2;
  const windowS = Number($("range").value);
  const first = trace[0]?.t || 0, end = (last(trace)?.t ?? first) - first;
  const begin = windowS ? Math.max(0, end - windowS) : 0;
  const points = [];
  let sum = 0, peak = 0, count = 0;
  for (const s of trace) {
    const t = s.t - first;
    if (t < begin) continue;
    const v = s[src];
    const values = v ? [0,1,2].map(j => {
      const i = startAxis + j;
      return v[i] * (src === "raw" ? info.scale?.[i] ?? 1 : 1);
    }) : null;
    if (values) {
      const mag = Math.hypot(...values);
      values.push(mag);
      sum += mag;
      peak = Math.max(peak, mag);
      count++;
    }
    points.push({t, values});
  }
  plot = {begin, end: Math.max(end, begin + .05), points, digits, count, unit};
  set("unit", unit);
  set("quantity", $("source").selectedOptions[0].text + (startAxis ? " · 合力矩" : " · 合力"));
  set("avg", count ? fixed(sum/count,digits) : "—");
  set("peak", count ? fixed(peak,digits) : "—");
  set("noTrace", src === "delta" ? "所选时段没有局部力参考" : "暂无力采样");
  $("noTrace").hidden = !!count;
  const symbol = startAxis ? "M" : "F";
  axes.forEach(i => legend[i].children[1].textContent = i === 3 ? "|" + symbol + "|" : symbol + "xyz"[i]);
  draw();
}
function draw() {
  if (!plot) return;
  const {begin, end, points, digits, count} = plot;
  const w = canvas.clientWidth, h = canvas.clientHeight;
  const r = window.devicePixelRatio || 1;
  if (canvas.width !== Math.round(w*r) || canvas.height !== Math.round(h*r)) {
    canvas.width = Math.round(w*r);
    canvas.height = Math.round(h*r);
  }
  ctx.setTransform(r,0,0,r,0,0);
  ctx.clearRect(0,0,w,h);
  const left = 47, right = w-16, top = 12, bottom = h-24;
  const x = t => left + (t-begin)/(end-begin)*(right-left);
  let sample = last(points);
  if (hover != null) {
    const t = begin + Math.min(1, Math.max(0,(hover-left)/(right-left)))*(end-begin);
    sample = points.reduce((a,p) => Math.abs(p.t-t) < Math.abs(a.t-t) ? p : a, sample);
  }
  set("norm", fixed(sample?.values?.[3],digits));
  for (const i of axes) legend[i].lastChild.textContent = fixed(sample?.values?.[i],digits);
  if (!count || right <= left) return;
  let lo = Infinity, hi = -Infinity;
  for (const p of points) {
    if (p.values) for (const i of enabled) {
      lo = Math.min(lo,p.values[i]);
      hi = Math.max(hi,p.values[i]);
    }
  }
  const margin = Math.max((hi-lo)*.10, 10 ** -digits);
  hi += margin;
  lo -= margin;
  const y = v => bottom - (v-lo)/(hi-lo)*(bottom-top);
  const line = (a,b,c,d,color) => {
    ctx.beginPath(); ctx.moveTo(a,b); ctx.lineTo(c,d); ctx.strokeStyle = color; ctx.stroke();
  };
  ctx.font = "11px monospace";
  ctx.lineWidth = 1;
  ctx.fillStyle = "#8999af";
  ctx.textAlign = "right";
  for (let i=0;i<=4;i++) {
    const val = lo + i*(hi-lo)/4;
    const py = y(val);
    line(left,py,right,py,"#293342");
    ctx.fillText(fixed(val, hi-lo >= 4 ? 1 : digits),left-8,py+4);
  }
  ctx.textAlign = "center";
  const ticks = Math.max(2, Math.min(6,Math.floor((right-left)/85)));
  for (let i=0;i<=ticks;i++) {
    const t = begin + i*(end-begin)/ticks;
    line(x(t),top,x(t),bottom,"#202b39");
    const label = fixed(t, end-begin < 1 ? 2 : end-begin < 60 ? 1 : 0) + "s";
    ctx.fillText(label,Math.min(w-20,x(t)),h-5);
  }
  if (lo < 0 && hi > 0) line(left,y(0),right,y(0),"#455163");
  ctx.lineJoin = "round";
  ctx.lineWidth = 1.5;
  for (const i of enabled) {
    ctx.strokeStyle = colors[i];
    ctx.beginPath();
    let previous;
    for (const p of points) {
      if (p.values) {
        if (!previous?.values || p.t - previous.t > .20) ctx.moveTo(x(p.t),y(p.values[i]));
        else ctx.lineTo(x(p.t),y(p.values[i]));
      }
      previous = p;
    }
    ctx.stroke();
  }
  const cx = x(sample.t);
  if (hover != null) {
    ctx.lineWidth = 1;
    line(cx,top,cx,bottom,"#a1aec7");
    ctx.fillStyle = "#364660";
    const bx = Math.max(left,Math.min(cx-36,w-74));
    ctx.fillRect(bx,bottom+3,72,21);
    ctx.fillStyle = "#ffffff";
    ctx.fillText(fixed(sample.t)+" s",bx+36,h-6);
  }
  if (sample.values) for (const i of enabled) {
    ctx.beginPath();
    ctx.fillStyle = colors[i];
    ctx.arc(cx,y(sample.values[i]),3,0,2*Math.PI);
    ctx.fill();
  }
}
$("source").onchange = $("range").onchange = plotData;
$("units").onclick = e => {
  if (!e.target.matches("button")) return;
  startAxis = Number(e.target.dataset.val);
  for (const btn of $("units").children) btn.setAttribute("aria-pressed", String(btn === e.target));
  plotData();
};
new ResizeObserver(draw).observe(canvas);
canvas.onpointermove = e => { hover = e.offsetX; draw(); };
canvas.onpointerleave = () => { hover = null; draw(); };

function update(data) {
  const changed = data.run !== state.run;
  const names = data.runs.join(",");
  if (names !== runList) {
    runList = names;
    const previous = $("run").value;
    $("run").replaceChildren(new Option("自动跟随最新记录", ""));
    for (const run of data.runs) {
      const label = run.includes("-inspect-") ? "只读" : "实机";
      $("run").add(new Option(stamp(run) + " · " + label,run));
    }
    if (data.runs.includes(previous)) $("run").value = previous;
  }
  if (changed || data.reset) {
    selectedPair = null;
    hover = null;
    trace = [];
    $("events").scrollTop = 0;
  }
  if (!data.run) info = {};
  if (data.detail) {
    if (data.detail.payload === "uncalibrated" && (changed || info.payload !== data.detail.payload))
      $("source").value = "raw";
    else if (changed && info.payload === "uncalibrated") $("source").value = "world";
    info = data.detail;
  }
  trace.push(...(data.samples || []));
  state = data;
  renderTask();
  if (changed || data.detail || !data.run) {
    renderPhotos(changed);
    renderEvents();
  }
  if (changed || data.reset || data.samples?.length || data.detail || !data.run) plotData();
}
async function poll() {
  clearTimeout(pollTimer);
  pending?.abort();
  const request = pending = new AbortController();
  const timeout = setTimeout(() => request.abort(), 4500);
  let next = 1000;
  try {
    const query = new URLSearchParams({run:$("run").value, previous:state.run || "",
      revision:state.revision || "", offset:state.offset || 0, inode:state.inode || ""});
    const response = await fetch("/api/state?" + query, {signal:request.signal});
    if (response.status === 404 && $("run").value) {
      $("run").value = "";
      runList = "";
      next = 0;
      return;
    }
    if (!response.ok) throw Error("Log unavailable");
    const data = await response.json();
    if (pending !== request) return;
    update(data);
    next = data.more ? 0 : data.phase === "live" ? 400 : 1000;
  } catch (err) {
    if (pending === request) {
      badge("phase", ...phases.offline);
      set("notice","无法读取监控日志，保留上次画面。正在重连…");
      $("notice").hidden = false;
    }
  } finally {
    clearTimeout(timeout);
    if (pending === request) pollTimer = setTimeout(poll,next);
  }
}
$("run").onchange = poll;
document.addEventListener("visibilitychange", () => { if (!document.hidden) poll(); });
poll();
