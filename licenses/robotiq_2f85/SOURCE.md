# Robotiq 2F-85 模型来源

目录内 8 个 STL 及 [BSD-2-Clause 许可证](LICENSE) 来自本机 MNetV2 仿真环境的 `sim/vendor/ur3_gello_mujoco/models/robotiq_2f85/`。模型上游是 [MuJoCo Menagerie 的 Robotiq 2F-85](https://github.com/google-deepmind/mujoco_menagerie/tree/7f0684e0d2f6c9d75174d1a51e4924b7519119f9/robotiq_2f85)，对应 GELLO 提交 `fa0407bb15be5c220f0696823dbc3803a657c9c7` 固定的版本。

网格保持原样。手部树和 MJCF 默认项来自相邻项目的 JAKA 适配版。本项目在 [夹爪 XML](../jaka_zu5/robotiq_2f85_body.xml) 中使用固定持销构型，用于预夹持对照。抓插模式在内存中将两侧手指改为短行程平移关节，并用可提供滚动与扭转摩擦的指垫模拟夹持。
