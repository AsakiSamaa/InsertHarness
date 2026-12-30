# 桌面 DIMM 的视觉与运动

先读 `robot.state()`，用 `robot.look("all", grid=True)` 获取同步图像。相机名为 `over_shoulder` 和 `wrist`。在同一帧用 `robot.image(cam)` 读取 RGB、`robot.depth(cam)` 读取米制深度。记录内存条和插槽各自的两个端点、防呆缺口和凸键。按缺口消除长轴的 180° 歧义。

可用 `robot.find(cam, "DIMM")` 或 `robot.find(cam, at=(u,v))` 分割，再用 `robot.measure(masks)` 粗测。也可用 NumPy、OpenCV 对局部图像或 `mask.pixels` 拟合两条长边。沿长边取多个有实测深度的点，通过 `robot.to_world(cam, (u,v)).xyz` 转到基座坐标。薄边或反光处可用 `pair=(另一相机名, 对应像素)` 三角定位同一特征，用 `robot.to_pixel(xyz, cam)` 在两图复核。先保存原始深度，再按需 `robot.complete_depth(cam)`。框中心、槽底深度和补全像素均不足以定出装配面。

每轮自行决定原地复看、换算法、换视角或靠近。根据扫掠空间和下一次测量位置选择长移或短移。计入内存条伸出夹爪的两端、锁扣、散热片和主板元件。平移、转动或持物后重测。打印两端的横向误差、高差、长轴夹角、缺口偏差和测量不确定度。若误差加不确定度超出实测配合间隙，先改善观测。

对每个 `robot.goto` 或 `robot.arc` 用相同参数先做 `dry_run=True` 并打印结果。只有预检成功、全程无障碍、起点和夹持状态未变时才在下一次决策执行。一次只做一个实体动作。自由运动到接触面前结束。每次执行后检查反馈，再用双视图复测。
