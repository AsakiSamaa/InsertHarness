# 装配工具接口

每轮调用一次 `run_plan(evidence, intent, steps, contact_state?)` 或 `finish(evidence, intent, status)`。evidence 和 intent 分别用简短中文描述观测事实和本次目的。steps 是有序数组，每项包含 skill 和对应参数。finish 结束会话，无运动，status 取 done、stuck 或 keep_partial。

回包中 attempted_steps 记录已尝试的步骤，discarded_steps 是未执行的剩余步数。每步有 result_id、status 和 issues。actual_tcp 是当前活动 TCP 的实测位姿。顶层 workpiece 是工件声明，可为 null。effective_contact_limits 是工位与工件逐项取小的实测接触上限。camera_warning 记录相机告警，motion_paused 表示运动是否暂停。

三个状态分别记录最近一次物理动作、运动权限和会话。只读查询保留上次动作状态。

| 字段 | 含义 |
| --- | --- |
| action_status | idle 尚无动作，running 执行中，completed 已返回，rejected 被拒，aborted 局部中止，interrupted 执行中断 |
| motion_permission | enabled 可提交，paused 暂停，locked 锁定 |
| session_status | active 运行，read_only 仅支持读取已归档字段和 finish，finished 已结束 |

发生严重保护时，incident 记录原因，stop_confirmed 为 null 表示无停止确认信息。锁定后没有实时 TCP、力觉和新图像。原计划未执行的步骤不会自动重放。

可选的 contact_state 记录 Agent 对接触的判断，随回执以 agent_contact_state 返回。该字段不触发动作，也不改变运动权限。

| 状态 | 含义 |
| --- | --- |
| rim_blocked | 工件在孔口受阻 |
| entered | 工件已进入孔内 |
| tilt_jam | 与轴线倾斜有关的卡滞 |
| lateral_jam | 与横向偏移有关的卡滞 |
| unresolved_jam | 已卡滞，原因未确定 |
| bottomed | 疑似触底 |

## 观测与参考系

- `locate()` 采集新帧，state.objects 列出候选。指定 id 或 target 时在对应帧拟合目标，可传 obs_id。销的 feature 有 top_face、support、top_face_and_support，孔的 feature 有 rim、depth。depth 是孔内可见回波深度。传 camera 和 pixel_xy 可读单像素的三维坐标。
- `inspect(camera, ids)` 读取 RGB。默认读取当前有效帧，历史帧须指定 obs_id。ids 可省略，camera 取 wrist 或 over_shoulder。`inspect(result_id, fields)` 读取历史结果的指定字段。
- `measure_tip(peg_id)` 测量当前夹持工件的尖端，peg_id 可指定抓取前的销顶候选，省略时使用当前关联。回执提供预计算的 jaw_T_tip 候选及 result_id，活动 TCP 保持不变。变换矩阵的平移单位为 m，hand_to_tip_mm 单位为 mm，尖端坐标轴采用 RUA 约定。
- `set_tcp(measurement_id)` 使用尖端测量回执的 result_id 激活该候选，要求抓取与标定仍匹配。切换参考点后，原参考系下的去皮和接触记录失效。
- `select_hole(measurement_id)` 使用孔口测量的 result_id 激活孔位。新孔位以视觉孔口为深度零点。再次测量成功或失败均保留已选孔位。
- `select_datum(measurement_id)` 传入当前孔口的 result_id 选用视觉零点，或传入当前孔位、抓取、TCP 和标定下有效的触测 result_id 选用触测零点。state.active_datum 记录来源和 rim_z_mm。在线选择只接受提交本轮计划前已签发的测量编号。
- `measure_alignment()` 读取当前对齐几何，不采集新帧，可指定 peg_id 和 hole_id。`check_alignment(mode="verify")` 读取夹持、接触和视觉证据，复用当前有效帧，缺少当前帧时采图。visual_evidence 单独返回视觉测量。这两个接口均无运动。

## 运动与回执

`move_path(via_1, via_2, target)` 从实时活动 TCP 出发，依次通过两个中间点到达目标。三个点均可传 [x,y,z]，或传含 xyz_mm 和 rpy_deg 的对象。位置是基座系绝对坐标，单位 mm。姿态是 RUA 绝对角度 [roll,pitch,yaw]，单位度，旋转顺序 Rz(yaw) Ry(pitch) Rx(roll)。仅传位置时沿用上一点的姿态。底层不做环境避障。

路径回执的 data.execution 包含 started、trajectory_completed、stop_reason。data.target 和 data.actual 各含 xyz_mm、rpy_deg。data.error 以 position_mm 和 rotation_deg 给出末端位置与姿态误差。

路径、旋转、夹爪开闭、接触和卸载动作默认在执行后采集双相机画面。相邻自由路径可以合并采图。局部中止仍可取得观测，严重锁定除外。observations[].after_result_id 关联动作，obs_id 标识画面，exposure_s 是分视角采集时间。auto_capture 可关闭自动采图。采图失败保留运动回执。

observations[].visual 中 cap_center_mm 来自本帧销顶测量，rim_center_mm 引用已选视觉孔口。visible_length_mm 为销顶与孔口的竖直高度差，visual_depth_mm 为测得的销长减去该高度差，适用于近似竖直的销。缺测字段为 null，issues 记录原因。自动测量不改变 TCP、孔位或深度基准。

`rotate(roll, pitch, yaw)` 指定绝对姿态，单位度。`gripper(opening)` 在可动夹爪上执行 open 或 close。松爪由 Agent 显式请求，不要求触底核验、视觉测量或特定插入深度。夹持约束、运动锁定和设备保护仍生效。

## 接触与力觉

H 系各轴沿基座 +X、−Y、−Z，位移和转角单位为 mm、mrad。接触力是环境作用于工件的力，单位 N，尖端力矩单位 N·mm。卸载回执中以 _N_Nm 结尾的六维向量单位为 N、N·m。孔深从孔口向下为正。

- `reference_wrench()` 在自由空间静止时采集力觉参考，接触中禁用。首次寻触或直接进给缺少参考时可自动去皮，回执标记 auto_tare。
- `move_to_contact(max_dist_mm, direction, datum)` 沿基座系方向寻触。direction 为非零三维向量，默认负 Z。travel_mm 和 peak_axial_N 按寻触方向计算，横向保护始终相对竖直孔轴。普通寻触在触点结束。datum 默认 false。设为 true 时沿负 Z 触测孔旁平面，尖端到孔心的水平距离须在 1.5 倍孔半径至 25 mm 之间。datum.rim_z_mm 来自卸载前触点，成功触测只保存候选。
- `act_on_contact()` 执行受控进给。可选参数有 target_depth_mm、force_N、search、search_radius_mm、align_deg 和 state。force_N 是轴向进给阻力阈值，默认 2 N，范围为 0.4 至 5 N，受工位和工件上限约束。达到阻力阈值时暂停向前进给，不主动回抽或追踪恒力。孔口与孔内共用该规则。search 取 straight、spiral 或 wiggle。align_deg 是入孔后的顺应调姿上限，默认 1 度，0 关闭。state 取 rim_blocked、entered 或 unresolved_jam，分别对应孔口搜索、续进和重建接触。
  首次进给时，尖端相对当前基准的起始深度范围为 −6 mm 至 min(2.5 mm, 0.45 × 本次目标或行程上限)，向下为正。工件 hole_depth_mm 是公称孔深。显式 target_depth_mm 可大于公称孔深，仍受实测净空和物理行程限制。
  省略 target_depth_mm 时，实机首次进给无深度目标，按接触条件和可用行程停止。JAKA-FINEST 圆销首次进给可用工件声明的公称孔深。entered 和 rim_blocked 省略目标时沿用此前目标，其次取声明的公称孔深。均缺失时按可用行程执行。视觉孔深只作测量。
  stop_reason 记录运动停止条件。target_window 表示目标附近受载且位移变化小，quiet_stop 表示进给后受载且位移变化小，near_target_stall 和 advance_stall 表示目标附近或其他位置的推进停滞。contact_evidence.stop_observation 记录窗口时长、样本数、起止深度、深度变化、停止时的轴向阻力与横向合力（N）和夹爪原点力矩模（N·m）。target_gap_mm 为目标减实测深度。无对应窗口时为 null。接触状态由 Agent 填写。
- `probe_contact(axis)` 对单轴做正负试探并分别回程，轴取 x_mm、y_mm、rx_mrad 或 ry_mrad。`apply_correction(direction, amount)` 沿指定 H 轴做单向微调，direction 为带正负号的 x、y、rx 或 ry。两者均在有限行程内寻触，接触后保持轴向指令位置，允许载荷自然变化。双向试探保留配对测量窗口。amount 可省略，平移最大 0.2 mm，旋转最大 10 mrad，仍受工位上限约束。
- `unload_contact()` 按实测反力做一次有限平移，保持夹持，不向孔内推进。需要有效的持件尖端、力觉参考和运动区域。默认 combined。兼容可选 mode 为 axial、lateral 或 combined，分别沿接近轴、垂直于接近轴或两者结合。
- `get_contact_response()` 读取卸载前的接触历史。paired 表示正反试探可比较，J 是局部响应矩阵，缺测时可为 null。
- `verify_bottom(expected_depth_mm)` 可选测量，保持夹持。限程下压两次并分别轴向卸载，起始阻力已达阈值时记录当前位置作为第一次接触点。随后沿夹爪开合轴的水平投影 +jaw_y、−jaw_y 分别横移并返回。expected_depth_mm 可省略，仅作记录。bottom.execution_status 描述动作执行，presses、releases、shifts 记录各段行程和停止原因。direction_base 是基座系单位方向，resistance_N 是反向阻力。first_contact_depth_mm 和 second_contact_depth_mm 由活动 TCP 相对当前孔口基准估算，depth_difference_mm 为第二次减第一次。无独立复触时第二次深度和差值为 null。峰值力单位 N，力矩单位 N·m。check_alignment 的 bottom_check 返回最近的核验测量，不输出触底判定。

局部接触中止时，abort 记录原因、测值和上限，无自动退让。replan_required 为 true 时，本计划中剩余物理动作不执行。严重保护锁定运动，保留记录与分析。

显式卸载的 data 只含 force_reduction_N、force_after_N 和 status。force_reduction_N 等于卸载前合力减去卸载后合力，负值表示合力上升。force_after_N 为卸载后合力。两者均使用同一去皮参考，单位 N，缺测为 null。status 取 completed、unchanged、partial、aborted 或 stopped。completed 只表示动作执行完毕。

其他接触动作的 unload.trigger 取 none 或 diagnostic_preload。status 取 position、unchanged、preload_removed、partial、aborted 或 stopped。preload_removed 表示选定方向的指令偏差已撤销，unchanged 表示没有可撤销的偏差。preload_release_verified 为 null 表示未验证实物卸载完成。target_gap_before_mm、target_gap_after_mm 是目标减实测。axial_N 与 lateral_N 使用 protection_axis_base，approach_base 为动作方向，力矩参考点为夹爪中心。load_level、force_status、moment_status 取 low_load、residual、above_limit 或 unknown，分别表示总载荷、力、力矩的测量等级。
