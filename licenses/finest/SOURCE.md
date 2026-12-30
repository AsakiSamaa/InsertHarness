# FINEST 单臂 CPU 仿真子集

本工作区的 `simulation/finest/envs/` 和 `assets/finest/` 源自
[FINEST](https://github.com/Awilekong/FINEST) 1.0.0，
提交 `bbdb5e2bd195f8e58ed43138a3cea207394fc19c`。上游 MIT 许可和第三方声明原文保存在本目录。
其中仅引入单臂 Panda、台面、支架、相机预设和八种插入任务使用的模型与元数据。
Panda 的 Apache-2.0 许可及来源说明随 `assets/finest/mujoco/franka_emika_panda/` 保存。
台面纹理的授权、来源和原始清单随 `assets/finest/mujoco/table_arena/` 保存。
上游第三方声明覆盖整个上游仓库，未引用的策略、训练框架及其他机器人模型均未收录。

本地适配使用相对导入和本工作区的资源根目录，移除其他机器人、任务注册与缓存依赖。
每个环境独立生成临时 XML，编译完成自动清理，无需更改模块搜索路径或写入资源目录。

`simulation/finest/plant.py` 与 `scene.py` 对应 Fast-RUA 的
`experiments/finest/plant.py` 和 `experiments/uncertain_insertion/scene.py`。
前者建立已夹持的工件并记录运动、腕部力及评分，后者增加工件相对夹爪的偏移、夹具位置变化、
相机外参扰动和深度噪声。场景真值与评分用于离线评估。
`scene.cases()` 是八个固定的启动检查用例，每件取相同随机种子 1 和正向 Ry 4°。
它们不代表历史统计批次。
