# R1 下肢残差策略的训练与复核

本工程把[步态预览](controllers/locomotion.py)、[全身动力学控制器](controllers/whole_body.py)与小幅学习修正叠加。训练目标是携带饮料时也能跟踪步态、保持平衡和抑制手部晃动。家务任务的导航、手臂 IK、夹爪动作与冰箱门交互由上层控制器执行。

## 使用方法

在工程根目录运行。先执行 `bash scripts/setup.sh` 从运行环境升级到完整训练环境，确认主环境的 PyTorch、MuJoCo 和独立目录 `.venv/mjlab` 下的 MJLab、RSL-RL 已安装。脚本自动加载 `env.sh`。以下命令按顺序执行，首次训练请用一个尚未使用的 `--run` 名称。

```bash
bash scripts/train_ppo.sh train --run trial01 --profile cpu --iterations 2
bash scripts/train_ppo.sh resume --run trial01 --iterations 4
bash scripts/train_ppo.sh export --run trial01
bash scripts/train_ppo.sh evaluate --run trial01 --episodes 8
```

- `train` 默认从现有 `checkpoints/leg_policy.npz` 初始化执行网络，价值网络随机初始化。若要全部随机初始化，追加 `--scratch`。
- `resume` 的 `--iterations` 指累计目标轮数。中断后从最近一次完整更新恢复，继承原配置、执行网络、价值网络、优化器、随机数状态、每路 MuJoCo 积分状态、动作滤波器和当前路线进度。工作目录和输入必须与训练时一致。
- `export` 从 `policies/ppo_trial01/latest.pt` 导出 `policies/ppo_trial01/leg_0004.npz`，在真实观测和随机输入上比较 PyTorch 与 NumPy 的动作。误差超过 `1e-5` 时导出失败。训练不会替换主任务的已有权重。
- `evaluate` 对新的测试种子逐个运行导出策略和已有策略。原地站立、直行、横移、后退、转向以及三条真实持罐路线每八个案例轮换一次。到达条件包括无跌倒、无掉落、无意外碰撞、末端平移跟踪误差小于 3 cm、航向误差小于 5°。此处的末端指路线终点。它是短程步态测试，独立于主任务 20 次居家配送验收。
- 查看 `outputs/logs/ppo_trial01/details.json` 获取版本、输入摘要、观测索引、执行器顺序、超参数与设备信息。每轮更新写入同目录的 `iterations.json` 与 `tensorboard/`。导出与评测分别记录在 `leg_0004_export.json` 与 `leg_0004_evaluation_8.json`。

## 计算配置

[configs/ppo.yaml](configs/ppo.yaml) 指定批量规模。物理仿真使用多个独立的原生 MuJoCo 模型和状态，CPU 依次积分。MJLab 管理动作、观测、奖励和终止条件。训练使用 MJLab 的 `MjlabOnPolicyRunner` 构建 RSL-RL 的 `PPO`，在[训练循环](training/train.py)中完成随机动作采样、GAE、裁剪策略更新、日志与保存。显卡仅用于学习器和策略网络。这个小网络的耗时主要来自物理积分，增加学习器显存不保证缩短用时。

| 档位 | 模拟实例 | 每路每轮控制步 | 学习设备 |
| --- | ---: | ---: | --- |
| `cpu` | 4 | 64 | CPU |
| `low_vram` | 8 | 96 | CUDA 可用时选 CUDA，其余使用 CPU |
| `rtx4090` | 32 | 128 | CUDA。缺少 CUDA PyTorch 时主动报错 |

默认依赖使用 CPU PyTorch。若希望尝试 CUDA，先确认可用驱动和磁盘空间，在本项目内单独安装 [PyTorch 2.8.0 对应的 cu128 版本](https://pytorch.org/get-started/previous-versions/)。以下命令只在目标目录尚不存在时执行。可选安装需要额外数 GB 下载量，在本机未执行。

```bash
(
  set -eu
  source ./env.sh
  test ! -e .runtime/ppo_cuda
  .venv/bin/python -m pip install --only-binary=:all: --target .runtime/ppo_cuda \
    --index-url https://download.pytorch.org/whl/cu128 torch==2.8.0
)
USE_PPO_CUDA=1 bash scripts/train_ppo.sh train --run gpu01 --profile rtx4090 --iterations 2
USE_PPO_CUDA=1 bash scripts/train_ppo.sh resume --run gpu01 --iterations 48
```

## 控制与数据边界

- 策略有 145 个观测，涵盖基座速度、倾斜、期望 `vx/vy/yaw_rate/height`、高度误差、26 个本体关节的位置、速度、跟踪目标和误差、4 指开度、双足接触、右夹爪法向接触、负载状态、指垫与手腕推导的罐体特征、上一时刻动作。训练和部署使用同样的指垫估计。独立评分读取仿真物体真值。
- [执行器顺序](training/policy.py)来自 MJCF 传动关系。前 12 轴为腿部，接着是 14 轴腰、双臂和头部，最后 4 轴为双 Dex1-1 滑动关节。策略只能输出 12 个腿部关节的微调量。动作按 0.42 滤波、限幅 ±0.006 rad，再与全身参考姿态共同换算成电机力矩。每个 50 Hz 观察周期执行 10 次 0.002 秒物理积分。
- [训练场地](training/env.py)单独使用无家具练习区和主项目相同的机器人、地面与可乐接触参数。空手路线变化上肢角度、夹爪质量和手腕等效负载，负载含 0、0.5 kg 端点和区间内随机值。持罐路线直接使用 freejoint 动态物体，质量在 0.31–0.39 kg 内随机。另有地面摩擦系数、初始扰动、腿部增益、力矩限幅和一拍时延随机化。
- [持物初态](training/carry_reset.npz)来自先前 R1_HomeManipulation V6 的三帧已抓稳状态，分别对应后退、转向和前行。它们仅用于初始化短程训练与评测，每次重置都检查双指物理接触。步进期间只下发电机命令。重载检查点可恢复中断前积分状态。主任务从空手出发，不使用这些快照完成抓取。
- [奖励函数](training/rewards.py)包含速度跟踪、平衡、脚底滑移、能耗、限位、上肢跟踪、手部晃动、倾斜和失稳。真实罐体相对 TCP 距离过大、倾角过大或连续三个 50 Hz 周期无有效双侧接触均判掉落。轨迹从步态预览产生，策略不能直接修改根节点、物体或关节位置。

## 本次实际运行

本机软件和设备见 [service48 运行信息](outputs/logs/ppo_service48/details.json)。Ubuntu 22.04，Python 3.10，MuJoCo 3.17.0，MJLab 1.6.0，RSL-RL 5.4.2，PyTorch 2.8.0+cpu。主机的 RTX 4060 Laptop 有 8 GiB 显存，本次 PPO 未分配 CUDA 张量。未实测 RTX 4090 或 GPU 训练速度。

初次尝试在恢复持罐初态时发现双指几何接触存在，但接触力只有约 0.3 N，低于 1.2 N 的抓稳门槛。原因是重置瞬间电机控制仍为 0。已在首次前向计算前调用夹爪控制器下发闭合指令，复测初始法向力每侧约 16 N，抓稳检查通过。保留[失败日志节选](outputs/logs/ppo_reset_excerpt.txt)。下面是已执行命令，重跑请更换实验名，已有同名检查点不会被 `train` 覆盖。

```bash
bash scripts/train_ppo.sh train --run smoke --profile cpu --iterations 2
bash scripts/train_ppo.sh resume --run smoke --iterations 4
bash scripts/train_ppo.sh export --run smoke
bash scripts/train_ppo.sh evaluate --run smoke --episodes 4

bash scripts/train_ppo.sh train --run uninterrupted --profile cpu --iterations 4
(source ./env.sh && .venv/bin/python -B -m training.restart_check smoke uninterrupted)

bash scripts/train_ppo.sh train --run service48 --profile cpu --iterations 48
bash scripts/train_ppo.sh export --run service48
bash scripts/train_ppo.sh evaluate --run service48 --episodes 20
(source ./env.sh && .venv/bin/python -B -m training.carry_check --run service48 --iteration 48)

bash scripts/train_ppo.sh train --run lowmem --profile low_vram --iterations 2
bash scripts/train_ppo.sh export --run lowmem
```

| 测试 | 结果 | 原始数据 |
| --- | --- | --- |
| 短程与断点恢复 | 2 轮后续至 4 轮，1,024 次决策，10,240 个物理步。与独立连续 4 轮的检查点对比，69 个张量逐项相同，运行时长不计入比较 | [恢复检查](outputs/logs/ppo_smoke/restart_test.json) |
| 短程推理 | 导出动作最大绝对误差 8.94 × 10⁻⁸，配对测试均为 4/4 | [导出](outputs/logs/ppo_smoke/leg_0004_export.json) · [评测](outputs/logs/ppo_smoke/leg_0004_evaluation_4.json) |
| 低显存配置 | 自动选用 CPU，8 个环境、2 轮、1,536 次决策，导出误差 1.19 × 10⁻⁷ | [低显存训练](outputs/logs/ppo_lowmem/iterations.json) · [导出](outputs/logs/ppo_lowmem/leg_0002_export.json) |
| 48 轮微调 | 12,288 次决策，122,880 个物理步。54 次走完训练路线，其中 20 次持罐。训练经历的附加腕部负载含 0 和 0.5 kg | [逐轮日志](outputs/logs/ppo_service48/iterations.json) · [导出检查](outputs/logs/ppo_service48/leg_0048_export.json) |

[20 组配对实验](outputs/logs/ppo_service48/leg_0048_evaluation_20.json)使用与训练不同的种子 510001–510020。每组两份策略的初态和扰动一致，其中 8 组从双指已夹住罐体的状态开始。[额外的 4 m 持物测试](outputs/logs/ppo_service48/leg_0048_carry.json)使用正式住宅里的 `carry` 模式，初始空手，按任务流程伸臂、夹起 0.35 kg 可乐、后退、转身并前行。每个策略各执行一次。

| 指标 | [48 轮微调策略](policies/ppo_service48/leg_0048.npz) | [默认策略](checkpoints/leg_policy.npz) |
| --- | ---: | ---: |
| 测试短路线到达 | 20/20 | 20/20 |
| 短路线平均终点跟踪误差 | 0.518 mm | 0.244 mm |
| 8 组持罐中的最大倾斜 | 5.319° | 5.316° |
| 住宅实抓后持罐距离 | 4.00093 m | 4.00062 m |
| 住宅持罐相对夹爪最大滑移 | 7.476 mm | 7.484 mm |

两者在短路线上的到达次数相同，已有权重的平均终点误差更小，主任务继续沿用已有权重。微调策略独立保留，方便复测和继续训练。此表不包含任何冰箱和完整配送的成功率。
