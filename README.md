# R1 HomeService

**让 Unitree R1 EDU 从冰箱取出一罐可乐，走回客厅，放到低茶几上。** 这是一个可交互的 MuJoCo 居家服务仿真项目。仓库包含双 Dex1-1 夹爪模型、住宅场景、控制代码、训练脚本、策略权重和实验记录。

[下载完整演示 · 1080p / 92 秒](https://github.com/zhangyulai/R1_HomeService/releases/download/v1.0.0/R1_HomeService.mp4) · [固定全景](https://github.com/zhangyulai/R1_HomeService/releases/download/v1.0.0/global_19121600.mp4) · [桌面抓取短片](https://github.com/zhangyulai/R1_HomeService/releases/download/v1.0.0/tabletop_demo.mp4) · [实验数据 CSV](outputs/logs/portable20/trials.csv)

![从客厅出发、打开饮料舱、抓取可乐、关门、持罐行走、屈膝放置和站起的十二帧实拍仿真画面](outputs/screenshots/storyboard.png)

R1 空手步行约 4 m 到厨房，左手抓住把手拉开冰箱下翻式饮料舱，右手取罐，撤臂后左手关门。机器人携带饮料转身走回客厅，屈膝降低身体，将罐子放到 0.50 m 高的茶几上，再松爪、起身、后退。

**实验范围**　使用固定住宅、已知地图和仿真真值。相机用于观察，控制不依赖图像。20 个小扰动初态全部完成配送，平均放置误差 7.62 mm。结果只覆盖文中测试条件。项目仅用于仿真。

## 快速开始

已在 Ubuntu 22.04 x86-64、CPython 3.10 和 MuJoCo 3.17.0 上验证。准备 Git、Bash 和 Python 3.10。实时窗口需要可用的图形桌面与 OpenGL。物理仿真使用 CPU，运行演示不需要 CUDA、ROS 或预先训练。

```bash
git clone https://github.com/zhangyulai/R1_HomeService.git
cd R1_HomeService
bash scripts/setup.sh --runtime
bash run_live.sh
```

首次安装会联网下载 14 个运行依赖，在仓库内创建独立的 `.venv`。若 Python 3.10 安装在其他位置，可以使用 `PYTHON310=/path/to/python3.10 bash scripts/setup.sh --runtime`。以后在项目根目录运行 `bash run_live.sh` 即可。脚本自动选择本项目的 Python。

![MuJoCo 实时窗口，顶部显示任务阶段与仿真时间，底部可切换速度和相机](outputs/screenshots/live.png)

### 窗口操作

| 操作 | 功能 |
| --- | --- |
| 空格 / 右方向键 | 暂停或继续 / 暂停时前进一个控制周期，约 20 ms |
| `-` / `+` | 调整速度，支持 0.25、0.5、1、2、4 倍和 MAX |
| `0` 至 `4` | 自动取景、全景、跟随、头部、右腕 |
| `5` 至 `9` | 舱内、放置、把手、厨房、室内 |
| Tab | 循环切换机位，也可点击底部按钮 |
| 鼠标左键拖动 / 右键拖动 / 滚轮 | 旋转、平移、缩放。按 `0` 返回自动取景 |
| Esc | 关闭窗口。中途关闭会取消本轮，完成时已先保存结果 |

默认按 1 倍速度运行。想快速看完整流程可运行 `bash run_live.sh --speed max`。加上 `--paused` 从初始姿态开始暂停。

## 选择任务

以下命令从仓库根目录执行。实时入口 `bash run_live.sh` 等效于 `python3 run.py --live`。可把下表中的模式用于任一入口。

| 模式 | 任务 |
| --- | --- |
| `scene` | 开窗浏览住宅。离屏模式会重新生成场景 XML 和九张截图 |
| `stand` | 站立、双夹爪独立开合与双臂定位 |
| `grasp` | 桌面抓取并抬高 11.2 cm，保持约 5 秒 |
| `walk` / `carry` | 空手行走 / 从桌面实际抓取后持罐行走 |
| `table_to_table` / `low_table` | 普通桌间搬运 / 普通桌到低茶几 |
| `fridge` | 在冰箱前开门、取罐、撤臂、关门 |
| `full_task` | 完整居家配送，默认模式 |
| `evaluate` | 批量无窗口评测 |

```bash
# 浏览住宅，或单独观察冰箱操作
bash run_live.sh --mode scene
bash run_live.sh --mode fridge --camera door

# 无窗口运行完整任务
bash run.sh --mode full_task

# 先仿真，再录制 1920 × 1080、30 FPS 的 MP4
bash run.sh --mode full_task --record --name my_delivery

# 查看同一评测种子，使用固定全景相机
bash run_live.sh --seed 19121600 --camera global
```

**输出位置**　单次任务的结果在 `outputs/logs/<名称>.json`，物理轨迹在 `outputs/traces/<名称>.npz`，视频在 `outputs/videos/<名称>.mp4`。同名实验会自动追加编号。单独执行 `bash run.sh` 默认录制完整任务。录像需要 EGL、FFmpeg、ffprobe 和 DejaVu 字体。详见[机位与录像说明](VIDEO.md)。

## 复现实验

```bash
# 从头运行 20 次完整配送。内存不足时将 workers 改为 1
bash run.sh --mode evaluate --episodes 20 --workers 4 --name my_eval

# 独立检查已发布的结果，再用电机命令重新积分主片轨迹
(
  source ./env.sh
  python -m unittest tests.test_service -v
  python -m scripts.verify --no-video
  python -m scripts.replay outputs/traces/R1_HomeService.npz --detail --stdout
)
```

| 固定场景指标 | 结果 |
| --- | ---: |
| 独立测试 | 20 / 20 通过 |
| 持罐平均净位移 | 4.001 m |
| 罐心三维放置误差，平均 / 最大 | 7.622 / 7.629 mm |
| 饮料舱最大开角 | 约 82.69° |
| 单次仿真时长 | 92.06 s |

测试种子为 19121600–19121619。每轮重新初始化，罐体和骨盆水平位置各轴分别扰动 ±3 mm 和 ±0.5 mm，同时改变指垫与地面摩擦。验收检查站立、接触、掉落、门角、夹爪释放、放置误差和最后 3 秒的独立稳定支撑。复跑相同种子不增加样本数。查看[实验计划](outputs/logs/portable20/plan.json)、[总报告](outputs/logs/portable20/summary.json)和[逐项判定](tasks/experiment.py)。

## 控制方法与训练

- **机器人**　浮动基座 R1 EDU 本体 26 轴，双爪另有 4 个滑动关节。可乐是自由刚体，门使用被动铰链。开关门和抓取由接触驱动。
- **全身协调**　A* 路径规划、步态预览、双臂五轴阻尼逆运动学、逆动力学与 PD 控制。物理积分 500 Hz，策略更新 50 Hz。状态机检查动作完成条件，并对超时和意外接触做出处理。
- **策略**　MJLab 和 RSL-RL PPO 学习 12 个腿部关节的残差。仓库内附[默认策略](checkpoints/leg_policy.npz)和[微调 48 轮的候选策略](policies/ppo_service48/leg_0048.npz)。两者在配对短路线中均通过 20 次，默认策略的平均终点误差更小。

仅训练时需要安装完整依赖。以下示例使用 CPU，从两轮训练续到累计四轮。重跑时请给新实验换一个名称。

```bash
bash scripts/setup.sh
bash scripts/train_ppo.sh train --run trial01 --profile cpu --iterations 2
bash scripts/train_ppo.sh resume --run trial01 --iterations 4
bash scripts/train_ppo.sh export --run trial01
bash scripts/train_ppo.sh evaluate --run trial01 --episodes 8
```

## 常见问题

- **没有弹窗**　实时查看请运行 `bash run_live.sh`。无图形桌面时可用 `bash run.sh --mode full_task` 计算物理结果。
- **录像时 EGL 报错**　检查驱动能否提供 EGL 上下文。实时窗口使用 GLFW，可单独启动。NVENC 不可用时录像工具会尝试 libx264 编码。
- **找不到 MuJoCo**　重新执行 `bash scripts/setup.sh --runtime`。直接运行 `python -m` 工具前在项目根目录加载 `source ./env.sh`，建议放在子 shell 中。
- **只想看视频**　直接从 [GitHub Releases](https://github.com/zhangyulai/R1_HomeService/releases/tag/v1.0.0) 下载成片，无需安装仿真环境。

## 延伸阅读

[八阶段实测、算法与文件索引](EXPERIMENTS.md) · [训练与断点恢复](TRAINING.md) · [视频与相机](VIDEO.md) · [开发记录](PROGRESS.md) · [模型、资产与许可](SOURCES.md)

模型、网格、材质与上游代码保留各自的许可和署名，详见 [SOURCES.md](SOURCES.md)。使用或再分发前请核对对应条款。
