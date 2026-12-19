# R1 HomeService 的模型来源与接口核查

本项目把 R1 EDU 的 26 个机身关节与 4 个夹指滑块分开控制。官方仓库里名为 R1 的三个模型，关节数和电机映射各不相同。选择依据是运动链、关节名和限位。

## 离线复核

在项目根目录内运行以下命令。检查只编译机器人模型，在独立的 MuJoCo 数据对象上做静态前向运动学，不启动 ROS、真实电机通信或上游部署脚本。

```bash
source ./env.sh
python -B third_party/research/check_models.py
python -B third_party/research/check_models.py | cmp - third_party/research/models.json
```

[检查程序](third_party/research/check_models.py)实测通过。[保存的报告](third_party/research/models.json)列出执行器顺序、质量、指爪间隙和策略映射。最后一行比较本机复核结果与保存结果，版本不同可能导致差异。自碰撞检查仅指无地面机器人在初始位姿下的接触数。静态结果不能证明运动中稳定站立、握持或无碰撞。

### 配置依据

| 机器人来源 | MuJoCo 的 nq / nv / nu | 模型总质量 | 接口差异 |
| --- | --- | ---: | --- |
| [Unitree MuJoCo R1_C++.xml](https://github.com/unitreerobotics/unitree_mujoco/blob/1eb6642e3f3fdfb7fb13a9794fd6a2dd93ea0e7d/unitree_robots/r1/R1_C%2B%2B.xml) | 36 / 35 / 29 | 28.936924 kg | 24 个实际运动链关节，另有 5 个孤立占位关节，头部固定 |
| [Unitree RL MJLab 原始 XML](https://github.com/unitreerobotics/unitree_rl_mjlab/blob/9a8e1313c762e7f21ca9543950c8323a7d24e230/src/assets/robots/unitree_r1/xmls/r1.xml) | 31 / 30 / 0 | 28.931924 kg | 原始 XML 含 24 个转动关节，框架在[配置代码](third_party/research/unitree_rl_mjlab/src/assets/robots/unitree_r1/r1_constants.py)中添加执行器 |
| [SONIC R1 适配版](https://github.com/Jay-Ye/GR00T-WholeBodyControl-R1/blob/9acf090c028c576f760997643f7082b3bc54c65a/gear_sonic/data/assets/robot_description/mjcf/r1.xml) | 33 / 32 / 26 | 28.835659 kg | 提供含头部的浮动基座运动链与惯量，机身执行器顺序与 R1 URDF 相符 |
| [本项目裸机](assets/robots/r1/bare.xml) | 33 / 32 / 26 | 28.835659 kg | 逐轴对齐官方 URDF 的关节范围和力矩上限，更新双脚接触和关节阻尼 |
| [本项目双爪 R1](assets/robots/r1/r1.xml) | 37 / 36 / 30 | 29.542556 kg | 26 转动轴、4 滑动轴，保留自由基座。无等式约束、无显式身体碰撞排除对 |

表中 nq 表示广义位置维度，nv 表示速度维度，nu 表示控制通道数。质量为单独加载的机器人总质量，不含场景和饮料。官方 MuJoCo 模型的 5 个占位轴对应腰部 pitch 和左右腕的 pitch、yaw。各自挂在世界坐标 (0, 0, 20) m 的独立 1 g 刚体上，无几何体。不能据此增加可用手臂自由度。部分官方 MJCF 与 URDF 的力矩上限亦不同，例如膝轴分别为 139 和 60 N·m。

[官方 R1 URDF](https://github.com/unitreerobotics/unitree_ros/blob/37e8cf528f1e2bded0cd615b63b7b66b6881b3cc/robots/r1_description/R1.urdf) 与 [Dex1-1 URDF](https://github.com/unitreerobotics/unitree_ros/blob/37e8cf528f1e2bded0cd615b63b7b66b6881b3cc/robots/dexterous_hand_description/dex1_1/dex1_1.urdf) 与本地建模时采用的 [Unitree ROS 版本](https://github.com/unitreerobotics/unitree_ros/tree/42af0795621533717003885bdcbe1c88266a1ce4) 中对应文件逐字节相同。机身 26 轴的名称、位置范围、力矩上限和配置记录的额定速度逐一核查。速度值是配置基准，不代表对仿真中的速度做硬截断。SONIC 源文件中头部 yaw 的关节力矩范围为 ±33 N·m，本项目按 URDF 改为 ±0.86 N·m。

### 关节与夹爪

详见[关节表](configs/robot.yaml)和[夹爪参数](configs/gripper.yaml)。控制通道从零计数，左腿 0–5，右腿 6–11，腰部 roll、yaw 为 12–13，左右臂依次为 14–18、19–23，头部 pitch、yaw 为 24–25。每侧手臂为肩 pitch、roll、yaw，肘，腕 roll。左右夹指依次为 26–27、28–29。由于 MuJoCo 按树遍历，手指在 qpos 中的下标分别是 26–27、33–34，头部是 35–36。控制器应通过传动目标关节和关节地址映射访问状态。

- 原腕部手掌在局部 +X 66 mm 处裁切，保留壳体按几何体积比估算质量。单只 Dex1-1 的基座 0.3649 kg，两指各 0.092189 kg，合计 0.549278 kg。未计入 URDF 另列的 0.021494 kg 固定相机。视觉组件不另加质量。镜头和 TCP 随腕运动，TCP 位于腕部局部 +X 181 mm。
- 指尖碰撞片尺寸 52 × 12 × 29 mm，滑动摩擦系数 1.55。两指沿局部 ±Y 反向平移。将 URDF 的单指 41 mm 行程调至 42.5 mm 并对齐夹持面，左右两爪均在独立几何测试中复现 0、66、85 mm 间距。
- 指关节 URDF 的 effort、velocity 均为零。项目采用仿真标定参数，默认单指闭合力指令 16 N，指令可设上限 27 N，单指电机限幅 ±30 N。未验证完整 5–120 N 硬件夹持力范围。测试的静态间距不等于动态夹持能力。

## 步态、上肢与依赖选择

[Unitree RL MJLab](https://github.com/unitreerobotics/unitree_rl_mjlab/tree/9a8e1313c762e7f21ca9543950c8323a7d24e230) 的[任务注册代码](third_party/research/unitree_rl_mjlab/src/tasks/velocity/config/r1/__init__.py)提供 `Unitree-R1-Flat` 和 `Unitree-R1-Rough`。从[部署文件](third_party/research/unitree_rl_mjlab/deploy/robots/r1/config/policy/velocity/v0/params/deploy.yaml)读取到控制周期 0.02 s，速度指令为前后、左右与偏航角速度。83 维观测包括角速度 3、投影重力 3、速度指令 3、步相 2、关节位置和速度各 24、前一动作 24。24 个位置动作覆盖腿、腰和双臂，映射到官方 MuJoCo 的控制下标为 0–13、15–19、22–26，正好跳过 5 个占位轴。

在该固定提交的全部 552 条 Git 树记录中未发现扩展名为 `.pt`、`.pth`、`.onnx`、`.jit` 的权重。这个结论仅涵盖所查的仓库树，不代表其他分支、发布附件或第三方没有权重。未将 24 维策略作为 26 轴策略推理。直接截取前 12 维动作还会丢失对腰臂的反馈闭环。本项目采用[自有腿部残差控制接口](training/policy.py)，保留上肢 IK、夹爪与[全身力矩控制](controllers/whole_body.py)。[MJLab 适配器](training/mjlab_bridge.py)使用管理器和原生 MuJoCo 状态。模型下发的腿部残差维度与机身执行器总数不同。

| 参考实现 | 实查依赖 | 本项目选择 |
| --- | --- | --- |
| [Unitree RL MJLab 依赖清单](third_party/research/unitree_rl_mjlab/requirements/runtime.in) | MJLab 1.6.0、MuJoCo 3.11.0、Torch 2.9.1 | 当前环境实查为 CPython 3.10.12、MJLab 1.6.0、MuJoCo 3.17.0、Torch 2.8.0+cpu。使用项目自己的环境清单，没有直接安装上游整套部署栈 |
| [Mink 1.4.0 源码](https://github.com/kevinzakka/mink/tree/185051823b456c483e76c5ab295ff9c45773a538) | [元数据](third_party/research/mink/pyproject.toml)要求 Python ≥3.11、MuJoCo ≥3.10.0、qpsolvers[daqp] ≥4.12.0 | 检查了 [solve_ik](third_party/research/mink/src/mink/solve_ik.py) 的速度式接口。当前 3.10 环境使用允许的[阻尼最小二乘替代实现](controllers/arm_ik.py)，约束 TCP 三维位置与两个方向分量，放松偏航，不调用 Mink |
| [RoboCasa 源码](https://github.com/robocasa/robocasa/tree/8471065f52d088a0070d310c0d6ed599d099089e) | [setup.py](third_party/research/robocasa/setup.py)固定 MuJoCo 3.3.1 与 NumPy 2.2.5 | 检查了[冰箱类](third_party/research/robocasa/robocasa/models/fixtures/fridge.py)对门关节、抽屉和分层区域的划分，以及[资产下载脚本](third_party/research/robocasa/robocasa/scripts/download_kitchen_assets.py)。项目直接复用部分家具资源，交互关节由[住宅场景](environments/scene.py)独立构建 |

## 资产和许可

- Unitree ROS 的本体与夹爪资源见 [BSD-3-Clause](third_party/unitree_ros/LICENSE)。Unitree MuJoCo 的[许可](third_party/research/unitree_mujoco/LICENSE)为 BSD-3-Clause，Unitree RL MJLab 的[许可](third_party/research/unitree_rl_mjlab/LICENSE)为 Apache-2.0。模型比对不执行真机通信。SONIC 仓库的[双许可声明](third_party/sonic/LICENSE)区分源码和权重，本项目只参考 R1 模型，不使用 SONIC 权重。
- [LeRobot 参考项目](https://huggingface.co/lerobot/unitree-g1-mujoco/tree/b00f8b114c3d5d98b44b7ad0285d631af73f4bc5)提供夹指布置对照，不采用 G1 机身。参考目录保留了 HIW500 部分的 [LICENSE](third_party/lerobot/LICENSE) 和 [NOTICE](third_party/lerobot/NOTICE)。Mink 的[许可](third_party/research/mink/LICENSE)为 Apache-2.0。RoboCasa 的[许可文本](third_party/research/robocasa/LICENSE)标明 MIT，另列 MuJoCo 组件声明。
- [NERV](https://github.com/Yanshi-Robotics/nerv-assets/tree/cb90a9398b30c5750b50e0f715b925f75cad3355)的住宅材质和转换资源保留[源码许可](assets/furniture/nerv_LICENSE)。[家具清单](assets/furniture/library.json)列出作者、资源 ID 和各零件摘要。RoboCasa / Lightwheel 的 Kitchen MJCF 电器来自 [NVIDIA 公共镜像](https://huggingface.co/datasets/nvidia/PhysicalAI-Robotics-Manipulation-Objects-Kitchen-MJCF)，按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 署名。资料库保留 Refrigerator031、RangeHood002、Sink001、Stove001 的转换结果，包括坐标、网格分组、纹理和放置调整。展示厨房使用其中的灶台、抽油烟机和水槽，任务冰箱的开合组件采用项目自建几何。
- [家具和装饰署名](assets/furniture/nerv_decor_ATTRIBUTION.md)与[住宅纹理署名](assets/furniture/nerv_textures_house3_ATTRIBUTION.md)分别列明素材许可。[Poly Haven 木地板](https://polyhaven.com/a/wooden_floor_01)为 CC0，Charlotte Baglioni 扫描，Rico Cilliers 处理。项目复用了先前住宅仿真转换的本地资产、机器人和控制代码的独立副本。红罐造型与标签由[可乐模型脚本](simulation/cola.py)生成。

## 如何重查上游来源

`third_party/research/` 的五份 `.ref` 记录远端默认分支和提交，`.tree` 记录对应 Git 文件路径、模式和对象 ID。联网复查时运行下方命令。脚本只拉取固定提交的树和选定的 28 个小文件或网格，不执行上游代码，不更改已存在的源文件。项目正常运行无需这一步。

```bash
source ./env.sh
python -B third_party/research/audit_sources.py
```

[来源检查脚本](third_party/research/audit_sources.py)核对 Git blob ID。两份官方机器人 XML 需要的网格通过对象 ID 匹配已有素材，只有比本地 R1 网格多出的头部与腰部 yaw 两份不同版本单独下载。项目内模型原料另按 [SHA-256 清单](assets/robots/source_hashes.json)验证。

## 再分发说明

`assets/robots/r1/bare.xml` 和 `assets/robots/r1/r1.xml` 是基于 SONIC R1 适配模型修改的衍生文件，修改包括关节范围、力矩、接触与双爪安装。请一并参阅 [SONIC 许可](third_party/sonic/LICENSE) 与 [Unitree 许可](third_party/unitree_ros/LICENSE)。项目只分发运行需要的转换版住宅素材和署名记录，未重复打包 NERV 全套原始纹理。使用或再分发各项素材时，请查阅上文对应条款。
