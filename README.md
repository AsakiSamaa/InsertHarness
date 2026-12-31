# InsertHarness

InsertHarness 让 Agent 通过同一套接口，在 MuJoCo 仿真和 JAKA 工位上观察、规划并执行装配任务。视觉模块输出测量，Agent 选择孔位、TCP 和动作，控制层执行轨迹并检查物理保护。动作中止、运动权限和任务结束分别记录。

[任务卡](skills/peg_in_hole/SKILL.md) · [工具参数](reports/api_tools.json) · [仿真视觉](docs/仿真视觉.md) · [孔形测量演示](docs/孔形测量演示.html) · [上游声明](NOTICE)

## 离线运行

以下命令从仓库根目录运行，使用 Linux、Python 3.11 和系统 OSMesa。Ubuntu 上可通过 `sudo apt install libosmesa6` 安装 OSMesa。首次安装 Python 依赖需要网络或本地 wheel。仿真回放和测试无需机器人、API 密钥或模型服务。

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements/sim.txt
export INSERTHARNESS_PYTHON="$VIRTUAL_ENV/bin/python"
./insert verify
./insert sim --engine finest --part usb_a --plan config/plans/finest.json
./insert sim --engine finest --part usb_a --tilt 4 --azimuth 0 --seed 1 --plan config/plans/finest_relief.json
```

第一条回放测量并选择孔口和销尖，随后读取对齐结果。第二条回放包含四点路径、自由空间去皮、寻触和显式卸载。固定点位只适用于示例中的 USB-A 仿真初态。查看 `results/sim/` 下每次运行的 `events.jsonl` 和 `results/*.json`，可核对每一步的实际反馈。回放结束不代表插入成功。

FINEST 可选 `usb_a`、`type_c`、`charger`、`triangle`、`square`、`pentagon`、`octagon` 和 `circle`。工件已固定在仿真手中。可用 `--seed`、`--tilt`、`--azimuth` 和 `--yaw` 改变初始状态。切换场景后需要重新测量并规划路径。

## 代码和运行条件

| 目录 | 内容 |
|---|---|
| [harness](harness/) | 决策循环、工具调用、动作回执、图像和会话状态 |
| [skills](skills/) 与 [tools](tools/) | 任务卡、接触技能、视觉测量和力觉工具 |
| [src](src/) | 标定、轨迹规划、控制器、工位保护和实机适配 |
| [simulation](simulation/) | FINEST 及 JAKA 仿真适配，评分与 Agent 可见测量分离 |
| [offline](offline/) 与 [tests](tests/) | 离线复算及测试源码。默认验证只运行公开数据可复现的部分 |
| [web](web/) 与 [scripts](scripts/) | 工位监视和回放工具 |

### 可选的模型和硬件

- `./insert sim --agent` 会调用模型服务并可能产生费用。按自己的服务配置 `--config`，使用环境变量 `OPENAI_API_KEY`。API 模式与离线 `--plan` 互斥。
- 公开版包含 JAKA 实机及仿真适配源码。JAKA 运动学模型、控制器 SDK 和真实工位标定须自行取得，未随仓库提供。`jaka` 和 `jaka-pick` 仿真入口需另备 `assets/peginhole/` 下的场景、机器人与夹爪模型。可选深度补全权重也未随附。
- [工位示例](config/jaka.yaml) 默认禁用实机运动。配置中的 `REPLACE_*`、单位变换和仿真参数不能直接控制设备。实机部署需独立配置设备、夹爪、工作空间、限位、工具坐标、手眼标定、载荷补偿与验证数据。实机依赖参考 [station.txt](requirements/station.txt)，深度环境见 [depth.txt](requirements/depth.txt)。使用私有配置目录保存这些文件，通过 `--robot-config` 传入校准配置，并将 `INSERT_CAMERA_STATION` 指向私有的工位 YAML，不要把标定、访问凭据或运行日志提交到仓库。
- `./insert verify` 只运行不依赖硬件、模型服务和本地数据的检查。私有工位回放、设备测试及 JAKA 仿真测试还需要相应的设备样本、模型及标定。未公开实拍照片、遥操记录或测试采集包。

## 一次决策如何执行

```text
双机观测、TCP、六维力、历史回执
            ↓
Agent 使用 skills/peg_in_hole/SKILL.md
            ↓
run_plan.steps 有序步骤                         finish 提交结论
            ↓
harness/structured_plan.py 分派并记录每一步
    ├─ 视觉和力觉读取  → tools/vision、tools/contact
    ├─ 抓取、接触技能  → skills/pickup.py、tcp.py、decision_contact.py
    └─ 路径和接触控制  → src/planning、src/control
            ↓
实机驱动 src/drivers 或仿真适配 simulation
            ↓
实际执行回执、未执行步骤、下一轮观测
```

- [统一入口](harness/__main__.py)选择后端。[仿真会话](simulation/session.py)与[实机决策](harness/decisions.py)共用系统提示词、工具定义生成器、回复解析、计划调度和动作参数转换。预夹持工况会按设备能力裁剪夹爪动作。离线计划只替换模型回复，仍通过同一执行器。实机只读检查单独使用本地检查脚本。
- Agent 选择步骤顺序、路径和试探轴、修正方向。可一次下发多个已确定的步骤。观察后需要重新决策时读取回执中的 `attempted_steps`、`discarded_steps` 和 `actual_tcp`。实验模式不执行模型编写的 Python。
- `move_path` 从实时活动 TCP 出发，沿两个中间点到终点。位置用基座坐标的毫米，姿态可用绝对 RPY 度数。共享[四点路径](src/planning/tcp_path.py)和姿态插值。实机负责工位工作区、逆解、伺服和保护，仿真适配器负责步进、反馈和模拟夹爪。两者的时间与动力学不同。
- 接触共用[寻触与进给](src/control/primitives.py)、[正反试探和 RCM 修正](skills/decision_contact.py)、[卸载和接触记录](skills/tcp.py)。详细反馈由 `get_contact_response` 返回。几何刷新会保留历史。传感器观测和最终仿真评分分开，评分真值不作为工具输入。
- `src/vision` 放实机几何、深度等算法，`tools/vision` 和 `tools/contact` 对外组织测量与响应。`src/calibration`、`src/safety`、`src/drivers` 分别管理标定、保护和设备。`simulation/finest` 与 `simulation/jaka` 只放对应仿真环境。`offline` 放诊断回放，`tests` 放测试及日志样本，`assets` 放模型、网格和 SDK，`licenses` 保留第三方说明。

### 动作、权限与会话

[执行状态](harness/execution_state.py)分三项记录。每次计划回执带有当前状态，结束时也写入 `result.json`。可选的 `run_plan.contact_state` 由 Agent 填写，[六种名称](skills/peg_in_hole/SKILL.md)只用于记录。动作参数 `act_on_contact(state="unresolved_jam")` 仍会执行受保护的接触恢复。

| 场景 | action_status | motion_permission | session_status |
| --- | --- | --- | --- |
| 接触动作碰到局部上限，保护处理完成 | aborted | enabled | active |
| 运动完成后相机断流 | completed | paused | active |
| 运动中控制器严重故障 | interrupted | locked | read_only |
| 运动完成后采图时控制器故障 | completed | locked | read_only |
| 主动结束、人工停止或会话预算耗尽 | 保留动作结果，未完成的动作记录中断 | locked | finished |

严重保护会丢弃余下步骤。实机执行原有停止与关闭流程，`incident` 和控制器审计记录保留停止确认情况。只有 `stop_confirmed=true` 表示收到了停止确认。分析期只可调用 `inspect(result_id, fields)` 查阅本任务已归档的公开字段，以及 `finish`。没有重新使能、实时采集或排队重试。仿真仍在最终结束时独立评分。操作员取消始终结束会话。

### 测量与运动的边界

| 接口 | 返回结果与作用 |
| --- | --- |
| `measure_tip` | 采图后保存尖端候选，返回本次抓取标识、分视角拟合、`jaw_T_tip`、`base_T_jaw` 和 `base_T_tip`。矩阵平移用 m，`hand_to_tip_mm` 用 mm。尖端坐标轴沿用 RUA，观测到的销轴方向单列。活动 TCP 不变 |
| `set_tcp(measurement_id)` | Agent 传入上一步选中的 `result_id`。校验抓取和标定，直接采用已保存的偏移。参考点改变时归档旧基准，清除关联的去皮、孔口触测和接触历史。原计划中按旧 TCP 编写的后续绝对路径不执行 |
| `measure_alignment` | 读取活动坐标系下的对齐几何，不采图。兼容调用 `check_alignment(current)` 与 `check_alignment(refresh)` 分别对应读取几何和测量尖端。旧计划中的 `refresh` 不再切换 TCP。`check_alignment(verify)` 仍读取插入证据 |
| `locate`、`select_hole` | 空参数采集新帧，指定目标后拟合对应特征。测量只保存候选。凭孔口测量的 `result_id` 选孔，新孔位的初始深度零点取视觉孔口高度。重测成功或失败均不切换孔位 |
| `move_to_contact(datum=true)`、`select_datum` | 触测回执保存卸载前接触点。选择该回执的 `result_id` 后使用接触零点，选择当前孔口测量的编号恢复视觉零点。换孔、抓取改变、切换 TCP 或标定变化会使旧触测失效。当前基准见 `state.active_datum` |
| `move_path`、`rotate` | 先记录执行情况 `execution`，目标位姿 `target`、实测位姿 `actual` 和位置、姿态误差 `error`。轨迹执行完成与目标残差分开报告，位置用 mm，角度用度 |

在线选择使用本轮之前签发的测量编号。固定离线计划可用 `latest` 指代相应工具的最新候选。读取历史或测量失败时，已给出绝对点位的独立路径仍可执行。接触动作需要持件、活动尖端、接触区域和有效力觉参考。试探和微调会各自在受限行程内测量预载，无需先做指定顺序的试探。两种计划格式 `steps` 和 `reads/action` 使用同一分派逻辑。

路径、旋转、夹爪开闭、接触和卸载默认在执行后返回双机图像，局部中止也保留观测，严重锁定除外。相邻自由路径合并采图。`observations[].after_result_id` 对应运动回执，`obs_id` 和 `exposure_s` 标明帧与采集时间。`inspect` 默认只读取当前有效帧，按编号可以读取历史画面。采图失败不覆盖运动结果。可设置 `auto_capture: false` 或环境变量 `RUA_HARNESS_AUTO_CAPTURE=0` 关闭自动采图。

实机和仿真共用[销顶视觉测量](tools/vision/cap_evidence.py)。`observations[].visual` 和 `check_alignment(mode="verify")` 的 `visual_evidence` 给出销顶测量、视觉孔口引用、测得的销长和可见高度。近似竖直时，视觉深度为销长减去销顶与孔口的高度差。运动学预测只确定图像搜索范围，遮挡和缺测返回空值与原因。该测量不激活 TCP、孔位或基准，也不能单独证明孔底承载。

实机双机同步和断流有两个独立计时器，见[相机配置](config/jaka.yaml)与[会话处理](harness/observation_policy.py)。

- 持续收到新帧，但一次请求在 `sync_timeout_s`（默认 2 秒）内找不到满足时间条件的双机帧时，返回 `camera_warning.reason=sync_timeout`。会话继续，独立运动不暂停。
- 任一路连续 `no_new_frame_timeout_s`（默认 2 秒）没有新 RGB-D 帧，按最后一次有效回调计时。当前动作仍受控制器监管，会话在动作边界暂停后续运动，置 `motion_paused=true` 并丢弃排队动作。取得新同步帧后恢复，须重新提交计划。关闭自动采图仍会检查断流。两类相机告警均不直接退出任务。

## 接触控制

### 接触动作怎样结束

[控制器](src/control/primitives.py)在轴向反力达到进给阻力阈值的 80% 时，把前进速度限制在 0.1 mm/s 以内。达到阈值后停止增加轴向压入，仍保留横向顺应。力下降时可继续原进给，不按力差主动回抽或追踪恒力。

进给回执、只读查询与历史记录向 Agent 提供实际停止条件及测量。受载停止时，`contact_evidence.stop_observation` 包含窗口时长、深度变化及力和力矩。窗口依据包括目标附近的小位移、进给后的低速受载、目标附近停滞和其他推进停滞。具体字段见[接口说明](skills/peg_in_hole/SKILL.md)。控制器内部判定保留在本地动作详情，接触状态由 Agent 选择，物理评分在仿真结束后独立计算。

工件公称孔深、显式进给目标和物理上限分别处理。Agent 可指定超过公称孔深的目标，不能越过工位、支撑面、夹持净空和工作区的限制。实机进给上限为 25 mm，具体可用深度可能更小。JAKA-FINEST 圆销的 40 mm 上限仅适用于该仿真。首次进给起点最多高于当前孔口基准 6 mm。

省略 `target_depth_mm` 时，[实机首次进给](harness/decisions.py)按接触条件和可用行程停止，即使提供了带公称孔深的工件文件也不自动设定首轮目标。回执中目标和目标差值均为 `null`。[JAKA-FINEST 圆销](simulation/contact.py)首次进给默认使用工件文件中已声明的孔深。续进或孔口搜索省略目标时，依次沿用上一次目标、工件公称孔深，均缺失时使用可用行程。视觉孔深不自动转为运动目标。

[普通寻触、进给和单向微调](skills/contact_end.py)在当前位置结束。单向微调寻触后保持轴向指令，允许反力变化。双向试探、孔旁基准触测和底检可撤销诊断预载。局部越限时结束当前动作，保留测量，取消同计划后续运动。严重保护仍锁定运动并保留只读分析。实机退出伺服后不向机器人发送保持指令，收到的新力觉报文继续按该次接触的冻结参考检查硬停。下一次自由运动在清除旧参考前按自由运动上限复查。

### 显式卸载

[卸载控制](src/control/unload.py)沿用同一持件力觉参考，按环境对工件的反力向量确定一次退让方向。即使上一个动作退出伺服后目标与实测 TCP 重合，也可以减载。默认模式分别去掉孔轴和横向的微弱分量，去除向孔内推进的分量，再将剩余向量归一化。纯横向减载保持轴向指令位置。可选 `axial` 和 `lateral` 只保留上一次接近轴上的分量或其垂直分量，若选中方向会加深插入就不发指令。全程保持夹持，不旋转。

[工位配置](config/jaka.peg.local.json)初始设置为单次最多 0.1 mm（`relief_stroke_mm`），速度上限 0.4 mm/s，方向死区 0.35 N（`direction_deadband_N`）。按固定方向逐步执行，投影反力回落至死区或反向便结束。合力较本次最低值反升超过死区时提前中止，不反复试探或补压。每周期检查反馈、夹持、力和力矩、区域、实测位移、指令行程与时间。参数只经离线测试，实机效果待工位实验核验。

Agent 的显式卸载回执 `last_result.data` 只含三项。多步计划和 `inspect` 读取相同字段。

| 字段 | 含义 |
|---|---|
| `force_reduction_N` | 首个有效采样的去皮合力减去结束采样的去皮合力，负值表示合力增加 |
| `force_after_N` | 结束采样的去皮三维力向量模长，单位 N |
| `status` | `completed` 动作结束，`unchanged` 无可用退让方向，`partial` 提前中止，`aborted` 局部保护或请求被拒，`stopped` 严重保护 |

缺少有效结束读数时两个数值为 `null`。动作完成只描述执行过程，合力是否下降由读数体现。通用事件、保护原因、运动权限和任务状态独立记录。完整轨迹和载荷明细保留在本地日志。低载（合力 ≤5 N 且力矩 ≤1 N·m）和残余范围（合力 ≤10 N 且力矩 ≤2.5 N·m）用于记录，不作为卸载目标或下次运动的许可条件。

### 工件描述与触底核验

遥操工件 [PEG01](config/parts/peg01.json) 的历史记录为销径 11.5 mm、孔径 11.7 mm、单边间隙 0.1 mm、公称孔深 22 mm。该文件按直径差填写 0.2 mm，只提供几何参数，通过 `--workpiece config/parts/peg01.json` 显式指定。`./insert real --check` 检查空夹工位与传感器。当前工件尺寸、夹持后伸出量和可用行程需另行复核。

工件的 `max_target_force_N` 限制请求目标。旧字段 `max_force_N` 兼容为目标上限。实测保护使用独立的 `contact_limits`，由工位和工件逐项取小，见回执 `effective_contact_limits`。例如[圆销示例](config/parts/round_peg.example.json)显式收紧至 6 N、2.5 N、0.75 N·m。两种约束均无法放宽工位硬停。

`--workpiece` 接受一个 [JSON 工件描述](config/parts)，写明截面（圆、正多边形、矩形或自定义轮廓）、间隙、孔深和力上限。它只会收紧上限或补充目标。声明了异形截面后，[截面拟合](src/vision/section_fit.py)在孔口和销顶上求中心与偏航，拟合不可靠时给出 issue，不替换原测量。目前只在合成图像上核对过，三角形和细长截面（长宽比约 2 以上）会被标记为不可靠，手内尖端估计仍按圆柱拟合。

[`verify_bottom`](src/control/bottom_check.py) 是可选测量动作。保持夹持，沿负 Z 触测两次，两次共享至多 2 mm 的向下边界。每次触及阻力后沿正 Z 有限撤销下压偏差，指令行程最多 0.40 mm。随后沿夹爪开合轴在水平面的投影向正负两个方向各横移一次并分别返回，单向指令行程上限为 0.10 mm。开合轴取夹爪局部 Y 轴，横移不改变爪宽。触测和横移采用至多 1 N 的阻力停止阈值，不做恒力追踪。保留原有保护，局部中止时不强制补完动作。

`bottom` 返回分段测量和执行状态。初始轴向阻力已达到阈值时，用当前点作为首次接触点，记录 `already_loaded`。未独立复触时第二次深度和差值为空。`expected_depth_mm` 仅作参考。可动夹爪通过显式 `gripper(open)` 松开，触底核验、视觉深度和任务评分均不授权或触发松爪。保持夹持任务、运动锁定和设备保护仍然有效。

## 许可

[MIT 许可](LICENSE) 只覆盖贡献者有权按 MIT 授权的新增代码。上游代码、模型和资产沿用各自条款，详见 [NOTICE](NOTICE) 和 [第三方声明](licenses/)。
