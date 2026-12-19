# R1 HomeService 实验与控制说明

[返回项目首页](README.md) · [训练](TRAINING.md) · [视频](VIDEO.md) · [资产来源](SOURCES.md)

## 八阶段实测

| 阶段 | 模式与实际动作 | 结果和证据 |
| --- | --- | --- |
| 1 | `scene` 编译两套住宅与双夹爪 R1 | [通过](outputs/logs/stage1.json)。两套模型共享 75 个参与碰撞的几何体，精细版有 594 个几何体、140 个网格、27 张纹理 |
| 2 | `stand` 站立、独立开合、左右臂预抓取 | [通过](outputs/logs/stage2.json)。静立 5 秒，分别实现 84、4、38 mm 开度，预靠近误差均小于 0.03 mm |
| 3 | `grasp` 从普通桌面空手起抓 | [通过](outputs/logs/stage3.json)。抬升约 112.07 mm，保持 5.06 秒，指垫各约 16 N |
| 4 | `walk`、`carry` 空手和持物行走、转向与停止 | [空手](outputs/logs/stage4_walk.json) 4.0004 m，[实抓后持罐](outputs/logs/stage4_carry.json) 4.0006 m，含后退与 180° 转向 |
| 5 | `table_to_table` 普通桌 A 到普通桌 B | [通过](outputs/logs/stage5.json)。放置误差 7.82 mm，脱离夹爪后独立稳定 3 秒 |
| 6 | `low_table` 普通桌到 0.50 m 茶几 | [通过](outputs/logs/stage6.json)。骨盆最低约 0.489 m，放置误差 7.45 mm |
| 7 | `fridge` 左手开门、右手取罐、撤臂、左手关门 | [通过](outputs/logs/stage7.json)。门最大打开约 82.69°，闭合后角度约 −0.0026°，结束时右手持罐 |
| 8 | `full_task` 从客厅空手出发，经冰箱回客厅并恢复站立 | [演示单次结果](outputs/logs/R1_HomeService.json)和[正式 20 次评测](outputs/logs/portable20/summary.json)均通过 |

桌面抓取单测留出了 10 cm 以上的举升空间。冰箱内需避开上沿，取罐动作先抬高约 33 mm 再退出。两者使用相同的自由罐体和物理夹爪，动作高度分开计算。

## 评测如何复核

[固定实验计划](outputs/logs/portable20/plan.json)在运行前记录 20 个种子、判定标准和控制代码、模型、权重摘要。每个种子创建新的 MuJoCo 模型、状态、随机数生成器和控制器。全部从客厅空手站立开始，不读已抓稳的初态。相同种子的复跑、调试与录像均不额外计入成功次数。

| 完整配送指标 | 正式批次实测 |
| --- | ---: |
| 通过次数 | 20 / 20，失败 0 次 |
| 空手、持罐平均净位移 | 4.0004 m、4.0010 m |
| 罐心到目标的三维距离，平均 / 最大 | 7.622 mm / 7.629 mm |
| 落稳后最大倾斜 | 0.000764° 以内 |
| 持罐相对夹爪最大位移 | 7.865 mm 以内 |
| 每轮物理时长 | 92.06 s |

持物距离以携带开始至对齐茶几前的双脚中点净位移计算，包含从冰箱前退出与转身。放置误差来自最终罐心与目标点 `(-2.302, 0.200, 0.5575)` 的三维欧氏距离。倾角统计取任务结束时，搬运中的罐体会倾斜。

**适用范围**　种子为 19121600 至 19121619。罐体初始水平位置每轴 ±3 mm，骨盆初始水平位置每轴 ±0.5 mm，四个指垫的滑动摩擦系数分别在 1.49–1.61 之间采样，地面在 0.97–1.03 之间采样。户型、障碍物、把手和目标固定。这一批结果不能推断换户型、未知饮料位置、大扰动或真实硬件的成功率。

[判定实现](tasks/experiment.py)同时检查状态完成、站稳、接触、双指夹持、持物距离、滑移、位置、倾斜、释放、独立支撑、开门、关门与数值警告。持物净位移至少 3.94 m，罐心误差小于 5 cm、末态倾角小于 10°，右爪打开超过 80 mm 且 TCP 离罐心超过 18 cm。最后 3 秒需持续由茶几支撑，夹指无载荷，罐心漂移小于 2 mm。门要打开超过 1.37 rad，最终绝对角度小于 0.035 rad。详见[协议](configs/service_protocol.json)、[首例原始记录](outputs/logs/portable20/case_19121600.json)和[汇总 CSV](outputs/logs/portable20/trials.csv)。

```bash
(
  source ./env.sh
  python -m unittest tests.test_service -v
  python -m tests.workspace
  python -m tests.velocity
  python -m scripts.replay outputs/traces/R1_HomeService.npz --detail
  python -m scripts.verify --no-video
)
```

- `tests.test_service` 包含模型映射、自由物体、障碍目标、越界速度、不可达 IK、路径保护与超时恢复测试。
- `tests.workspace` 在独立运动学状态中采样 30 个把手角度，并比较[站立与屈膝放置](outputs/logs/workspace.json)。直立姿态在该停靠点求解失败，屈膝后能到达。动态结果以阶段记录为准。
- `tests.velocity` 实测前进、左右横移、后退、转向与停止，结果见[速度指令测试](outputs/logs/velocity.json)。
- `scripts.replay` 从第一次状态和摩擦参数开始，只按顺序输入 500 Hz 电机命令，重新积分。去掉 `--detail` 使用轻量场景。它不依赖任务状态机或保存的成功标志。主片两种场景各有 4,605 个采样点与轨迹逐项相同，含末态记录。
- `scripts.verify --no-video` 复核交付批次的文件摘要、逐次结果、11 份精细模型回放记录、26 轴采样速度。去掉该参数并下载三段 MP4 后，还可复核解码帧和时间戳。[校验报告](outputs/logs/portable20/verification.json)与代码和原始输出对应。改动默认权重或控制器后，原批次摘要会失配，应给新评测使用新的 `--name`。

## 场景与控制原理

![住宅与厨房的整体布局](outputs/screenshots/global.png)

[住宅生成器](environments/scene.py)与[室内布置](simulation/interior.py)构建约 8 × 6 m 的单层空间，客厅、过道、餐区和开放式厨房相连。住宅包含沙发、地毯、阅读灯、绿植、电视柜与电视、装饰画、窗户、餐桌椅、微波炉、水槽、灶台和餐具。交互区域采用简化碰撞体，细小装饰主要用于渲染。

- [train.xml](assets/scenes/train.xml) 是轻量接触场景，[home.xml](assets/scenes/home.xml) 是带材质的展示场景。两者复用碰撞体、惯量、关节和执行器参数。另有用于 PPO 短路线训练的无家具练习区。直接加载 XML 能查看模型，任务的起始姿态、步态与力矩由程序初始化。
- [R1 双爪模型](assets/robots/r1/r1.xml)采用含头部的 R1 运动链，对照 Unitree URDF 校准关节范围和力矩。整机约 29.54 kg。有 12 个腿关节、2 个腰关节、双臂各 5 轴和 2 个头关节。双 Dex1-1 各有两个滑动指关节，总计 30 个控制通道。机身、夹爪、罐体、门共用同一物理世界，完整世界 `nq=45, nv=43, nu=30`。
- 单只 Dex1-1 约 0.549 kg，指间距可达 85 mm。常用打开值 84 mm，右爪抓罐单指指令 16 N，左爪握把手 24 N。单指电机指令限幅 ±30 N，瞬态接触力可超过这个值。夹爪采用 URDF 网格配合简化指垫，未验证全硬件夹持力范围。详见[模型核查](SOURCES.md)。
- 冰箱高 1.50 m，0.85 m 隔板前设置下翻式饮料舱。1.02 kg 舱门绕水平铰链运动，有限位、阻尼、轴摩擦和预紧扭簧。左爪夹住球形把手，跟随把手圆弧往返。右臂先举起避让开门轨迹，取饮料后将罐体移出关门扫过的区域。门没有执行器。
- 可乐直径 66 mm、高 115 mm、质量 0.35 kg，采用自由关节。支撑从隔板转移到双指，再由双指转移到茶几。程序检测桌面接触后才卸载夹持力。主片中左爪指垫对开门和关门做功分别约 0.363 J、0.693 J，右爪连续悬空持罐 45.36 秒，片尾连续 15.392 秒只有茶几支撑罐体。

### 运动与协调

1. [地图规划](planning/grid.py)在 4 cm 栅格上运行八连通 A*。对家具边界增加 19 cm 余量，合并可直达的路段。当前两处停靠点位于通道两端，路径可以直行。目标和障碍物从已知地图获取，定位及物体姿态来自仿真。
2. [速度指令](planning/velocity.py)支持机体坐标下的前进、后退、横移、转向和停止。短时 `vx, vy, yaw_rate` 请求先积分为目标，再由[步态预览](controllers/locomotion.py)选择可行落脚点并重排步时。导航按路径点生成步态和速度参考，足端误差、姿态和实际停靠位置参与反馈。指令时长与实际完成时间可能不同。
3. [手臂 IK](controllers/arm_ik.py)使用 MuJoCo 雅可比和阻尼最小二乘。约束 TCP 三维位置及两个方向分量，允许绕竖直方向调整偏航。每步限制关节增量、预留限位余量。采用五次平滑插值、按场景设计的避障中间点以及意外接触检测。这里使用了允许的等效实现，所查 Mink 版本需要 Python 3.11 以上。
4. [全身控制器](controllers/whole_body.py)集成负载前馈、逆动力学、PD、足底支撑分配和有界腿部残差。上半身由 IK 和姿态参考控制，抓取后按流程渐增 0.35 kg 负载补偿。下蹲时保持双足参考位置，根据骨盆高度重求腿部关节角。支撑力只参与力矩计算，最终仅向机器人执行器发送命令。
5. [夹爪](controllers/gripper.py)有独立的 `open`、`close`、`grasp`、`release` 接口。[物理监测](tasks/plant.py)逐物理步核查意外碰撞和外力，记录指尖接触、开度和相对位置。初始状态建立后，机器人浮动基座、门和饮料都由 MuJoCo 积分。世界中没有焊接、等式约束或 mocap 驱动。

### 任务状态机

[Mission](tasks/mission.py)为每个动作记录开始、期限、结束、双足位置、罐体位置、夹爪接触力和门角。动作有进入条件、完成条件和运行监控。超时、不可达、跌倒、意外碰撞或掉罐会转入 `RECOVERY`。仍稳定且没有意外接触时短暂保持现有姿态和夹持，然后记录 `FAILED`。失败不会被自动重置成成功。

| 动作段 | 状态顺序 | 主要通行条件 |
| --- | --- | --- |
| 去厨房 | `IDLE → NAVIGATE_TO_FRIDGE → ALIGN_FRIDGE` | 站稳、实际行走距离、停靠与航向误差达标 |
| 开门 | `REACH_HANDLE → GRASP_HANDLE → OPEN_FRIDGE` | 左爪接近把手、双指接触、实测门角超过阈值 |
| 取饮料 | `REACH_CAN → GRASP_CAN → RETRACT_ARM → CLOSE_FRIDGE` | 右手抓稳并离开隔板、撤出舱口、关门后仍持罐 |
| 返回客厅 | `TURN_AROUND → CARRY_DRINK → ALIGN_TABLE` | 转向约 180°、持物距离、夹持与平衡达标 |
| 放置 | `LOWER_BODY → PLACE_CAN → RELEASE_CAN → STAND_UP → SUCCESS` | 屈膝到位、桌面承重、手爪分离、稳定站立与饮料独立稳定 |

## 视频与相机

主片为一次连续任务，自动切换机位，没有跳过动作区间。固定全景版使用首个正式种子的另一次完整运行。两部均为 1920 × 1080、30 FPS、H.264、2,763 帧。容器时长 92.10 秒，保留了最后的终止姿态。

| 主片时间 | 观察内容 |
| --- | --- |
| 00:00–00:19 | 客厅出发，行走到厨房并对齐 |
| 00:19–00:27 | 左手伸向把手、合爪、拉开饮料舱 |
| 00:27–00:42 | 右手取罐、撤臂，左手关门 |
| 00:42–01:11 | 后退、转身、持罐走回客厅 |
| 01:11–01:18 | 对齐茶几、下蹲、放置、松爪 |
| 01:18–01:32 | 收臂、起立、退开与独立支撑检查 |

[全局](outputs/screenshots/global.png) · [第三人称](outputs/screenshots/follow.png) · [第一人称](outputs/screenshots/head_camera.png) · [右腕](outputs/screenshots/right_wrist_camera.png) · [冰箱内部](outputs/screenshots/inside.png) · [茶几](outputs/screenshots/place.png) · [左手把手](outputs/screenshots/door.png)

用同一物理记录重拍只需离线渲染。下面的输出名要保持未使用。完整机位、插值办法、画面遮挡与故障排查见 [VIDEO.md](VIDEO.md)。

```bash
(
  source ./env.sh
  python -m scripts.film outputs/traces/R1_HomeService.npz outputs/videos/right_hand.mp4 --camera right_wrist_camera
)
```

## PPO 训练和模型选择

训练前需要在仓库根目录执行 `bash scripts/setup.sh` 安装完整依赖。

官方速度任务覆盖 24 轴，包含腰部和双臂。这里保留上肢操作控制权，使用 [12 轴腿部残差策略](training/policy.py)。MJLab 管理观测、动作、奖励与终止，RSL-RL 执行 PPO。仿真积分 500 Hz，策略 50 Hz，动作滤波后限幅 ±0.006 rad。训练包含负载、夹爪质量、上肢姿态、地面摩擦和动作时延变化。

```bash
bash scripts/train_ppo.sh train --run trial01 --profile cpu --iterations 2
bash scripts/train_ppo.sh resume --run trial01 --iterations 4
bash scripts/train_ppo.sh export --run trial01
bash scripts/train_ppo.sh evaluate --run trial01 --episodes 8
bash run.sh --mode full_task --policy policies/ppo_service48/leg_0048.npz --name candidate48
```

`resume` 使用累计目标轮数。新训练请用尚未占用的实验名。已实测断点恢复、导出、低显存配置的 CPU 回退和 48 轮微调。微调策略和已有策略在 20 组独立短路线上各通过 20 次，平均终点误差分别为 0.518 mm、0.244 mm。正式配送采用精度更高的[已有权重](checkpoints/leg_policy.npz)，另存[48 轮候选权重](policies/ppo_service48/leg_0048.npz)。短路线成绩单独统计。训练配置见 [ppo.yaml](configs/ppo.yaml)，`configs/training.yaml` 仅记录旧权重来源配置。RTX 4090 档位已提供，实际训练使用 CPU。详见 [TRAINING.md](TRAINING.md)。

## 文件索引

| 路径 | 内容 |
| --- | --- |
| `assets/`、`third_party/` | 机器人、夹爪、家具、纹理、XML、固定版本来源和许可 |
| `configs/` | 关节映射、夹爪、步态、PPO 与验收协议 |
| `environments/`、`simulation/` | 场景构建、几何、物理执行与日志采样 |
| `controllers/`、`planning/`、`tasks/` | IK、全身与夹爪控制、路径、速度、任务状态机和评测 |
| `training/`、`checkpoints/`、`policies/` | 训练环境、初始权重、可续训检查点与导出权重 |
| `scripts/`、`tests/` | 安装、渲染、独立物理回放、校验与测试 |
| `outputs/` | 轨迹 NPZ、逐次 JSON、汇总 CSV、截图和 MP4 |
| [PROGRESS.md](PROGRESS.md) | 分阶段调试、修正、执行记录与尚未验证的范围 |
