# R1_HomeService 实验记录

实验使用项目目录内的独立环境。主机为 Ubuntu 22.04、Python 3.10、RTX 4060 Laptop 8 GiB。控制和物理积分在 CPU，离屏渲染优先 EGL。

## 准备
- 复用同机 R1_HomeManipulation 的 R1 EDU、双 Dex1-1、住宅资产、可乐网格、步态预览和已有 12 轴腿部残差权重。采用独立副本，未修改原工程。
- 在独立 .venv 验证 MuJoCo 3.17.0、torch 2.8.0+cpu。官方速度任务接口有 24 个控制轴，不能直接控制本模型的 26+4 轴。
- 初步空间扫描验证站姿可触及 0.85 m 隔板上的罐心。站立夹爪无法水平够到 0.50 m 茶几，低位动作需要屈膝。拟采用冰箱下翻式饮料舱门以免和髋部干涉。
- 准备阶段完成后按顺序进行以下八阶段实验。

## 阶段 1–3
1. python -m scripts.scenes 成功，加载两个模型并核对碰撞与惯性，九机位已渲染。依据上游模型审查选择双夹爪模型和等效阻尼最小二乘。
2. python -m tests.stand 成功。首次右手直线接近撞到下柜，增加收臂中间点并退到门前 19 cm。独立实测开度 84 / 4 / 38 mm，静止五秒，双臂预靠近误差均小于 0.03 mm。
3. 运行开发入口 grasp，双侧指垫各约 16 N，抬升 112.07 mm 并保持 5.06 秒。全程 5780 个物理步，最大相对位移约 0.18 mm。见 outputs/logs/stage3.json。

## 阶段 4–5
- 修正 A* 路径压缩后仍回走栅格点的错误。空手 4.0004 m，持罐 4.0006 m，持罐含后退和转身，停止后均稳定。见 stage4_walk.json 和 stage4_carry.json。
- 等高桌任务首次在放下后直接垂臂擦到桌边，调整为收臂、后退再垂臂，结果成功。误差 7.82 mm，静置 3 s。见 stage5.json。
- MJLab PPO 先执行 2 轮训练和续训到 4 轮，随后执行 48 轮短路线训练。20 对短程测试的原策略精度更高，保留为默认。见 TRAINING.md。这些短程测试不计入居家服务成功率。

## 阶段 6–7
- 低茶几任务成功。锚定步态参考的足底，腿部 IK 计算屈膝姿态，实际骨盆最低 0.489 m，在 0.5 m 茶几放置误差 7.45 mm，放置后静置 3 s，见 stage6.json。
- 饮料舱取出任务已实测。左手夹住球形把手下拉，右手从 0.85 m 隔板抬起 33 mm，撤到舱口右侧后再由左手推回关门。第一次关门后铰链有 0.028 rad 残余，调整扭簧预紧与推回余量后，最大打开 1.443 rad，终值约 -0.000045 rad。取出后仍双指持物。见 stage7.json。

## 阶段 8 与交付复核

全部八阶段均有独立记录。最终控制器通过了单次完整配送和固定住宅连续 20 个独立种子的测试。可按下列命令重跑。当前目录已有同名结果时，主入口自动使用新编号。

```bash
bash scripts/setup.sh
python run.py --mode scene
python run.py --mode stand
python run.py --mode grasp
python run.py --mode walk
python run.py --mode carry
python run.py --mode table_to_table
python run.py --mode low_table
python run.py --mode fridge
python run.py --mode full_task
python run.py --mode evaluate --episodes 20
python run.py --mode evaluate --episodes 20 --workers 4 --name benchmark20
python run.py --mode full_task --record --name R1_HomeService
bash run.sh --mode full_task --seed 19121600 --record --camera global --name global_19121600
python run.py --mode grasp --record --name tabletop_demo
```

- [正式评测](outputs/logs/benchmark20/summary.json)为 20/20，失败原因表为空。逐次记录保留在 [CSV](outputs/logs/benchmark20/trials.csv) 和同目录的 20 份 JSON。持罐净位移平均 4.00105 m，三维放置误差平均 7.622 mm，最大 7.629 mm，最大末态倾角约 0.000763°。
- 首次批次的外层进程在输出汇总后返回了 143。保留其[原始结果](outputs/logs/evaluate/summary.json)。对代码整理、独立支撑秒数浮点尾差做处理后，用同一组 20 个种子重跑了正式批次并正常结束。逐种子的关键指标相同。复跑的目的是确认可重复性，样本量保持 20。
- [单次主片](outputs/logs/R1_HomeService.json)是无扰动的另一次执行。开关门实测有接触力矩，最大打开 82.69°。右爪持罐返回，放置误差 7.624 mm，稳定后爪心离罐心约 0.444 m。独立支撑连续 15.392 秒，末 3 秒相对终点最大位移约 0.56 微米。500 Hz 复算中仅起始落稳时有一个积分步双足未接触地面。
- [轻量场景回放](outputs/logs/replay_R1_HomeService.json)及[高保真回放](outputs/logs/replay_R1_HomeService_detail.json)均只给初态和电机历史，46,030 个积分步的 4,605 份采样逐项一致，意外碰撞、指令越界和 MuJoCo 警告均为 0。对 26 个本体关节的 50 Hz 采样复核，最大绝对速度 4.4154 rad/s，各自均未超 URDF 标称值。
- [独立工作空间测试](outputs/logs/workspace.json)复核 30 个把手角度和取罐、放置姿态。直立时低茶几目标未解出，屈膝后可解。额外完成[速度测试](outputs/logs/velocity.json)和[七项正反例测试](outputs/logs/tests.log)，包括不可达目标与超时后的失败路径。
- [录像清单](outputs/logs/verification.json)包括自动机位 2,763 帧、固定全景 2,763 帧和桌面抓取 348 帧。三段均可完整解码，呈现时间戳与 30 FPS 一致。全景使用种子 19121600，单次报告与同种子的正式评测数据逐项一致。
- [训练记录](TRAINING.md)保留了初次接触力不足的错误、短程训练、断点恢复、48 轮微调、导出与对照。正式配送使用已有 12 轴腿部残差权重。使用 CPU 完成训练，低显存配置实测走 CPU 回退，RTX 4090 配置未实机计时。

- 主片首次导出报告完成后，外层进程曾返回 143。用 `bash run.sh --mode full_task --record --name auto_recheck` 完整重跑，退出码 0，结果、轨迹和 H.264 成片各自与主片一致。保留了[核对记录](outputs/logs/auto_recheck_proof.json)和[控制台日志](outputs/logs/auto_recheck.log)，清理了字节完全相同的临时副本。

## 适用边界

目前验证了已知地图、固定停靠位置和小扰动范围内的单户型配送。采用下翻式饮料舱、简化夹指和等效阻尼 IK。臂部避障基于预选中间点、关节限位和接触监测。没有验证侧开整扇冰箱门、动态障碍、其他户型、图像识别或真实硬件。失败时会记录并进入有时限的保持状态，未实现从跌倒或掉罐后重新抓取。

## 实时可视化

- 已加入 `bash run_live.sh` 与 `python run.py --live`。用 GLFW 窗口直接绘制高保真物理世界。保留了原有 500 Hz 执行器与碰撞监测，以及离屏模式和正式评测摘要。
- 首次窗口测试检测到上、下控制栏受场景视口裁剪，已独立绘制工具栏。按本机 MuJoCo 3.17.0 的接口修正了鼠标控制。运行 `python -m tests.live` 验证十机位切换、鼠标操作、暂停、单步与退出。[实际窗口截图](outputs/screenshots/live.png)保留了启动暂停时的状态。
- 运行 `bash run_live.sh --speed max --exit-on-finish --name live_final` 完成[全程配送](outputs/logs/live_final.json)。现场计算的轨迹与原无扰动主片的 NPZ 文件 SHA-256 相同。另一次[实时窗口回放核查](outputs/logs/replay_live_check_detail.json)共 46,030 步，4,605 个采样点完全一致。窗口测试不计入正式成功率。
- 实测静态浏览、站立、抓取、完成时保留窗口并保存报告，以及 `--live --record` 的 348 帧短片导出。交互切换视角只作用于实时窗口，录制机位从命令行读取。

## GitHub 发布前复测

移除了对开发机绝对路径的依赖，保留项目内路径与链接安全检查。使用发布版执行 `python run.py --mode evaluate --episodes 20 --workers 4 --name portable20`，再次跑完[相同的 20 个种子](outputs/logs/portable20/summary.json)，与最初正式批次逐次关键指标一致。原始计划和记录仍保留在 `benchmark20/`，发布版的代码摘要与报告位于 `portable20/`。独立样本数仍为 20。

从待提交文件导出到另一个目录，用独立的 Python 3.10 虚拟环境安装 14 个运行依赖。7 个单元测试与 11 份回放校验均通过。完整配送任务产生的轨迹与演示的 SHA-256 相同。训练环境仍使用单独的安装命令。
