# 回放与录像

在项目根目录执行。主任务的 `--record` 会先运行物理仿真，再从记录的轨迹离屏渲染。

```bash
source ./env.sh
python run.py --mode full_task --record
```

要用另一台相机查看同一次任务，可把带有 `qpos`、`time`、`phase`、`fridge` 和 `low` 的轨迹路径传给回放程序。以下命令将读取输入的项目内相对路径，输出文件名应当尚未使用。

```bash
TRACE=outputs/traces/R1_HomeService.npz
python -m scripts.film "$TRACE" outputs/videos/overview.mp4 --camera global
python -m scripts.film "$TRACE" outputs/videos/onboard.mp4 --camera head_camera
python -m scripts.film "$TRACE" outputs/videos/can.mp4 --camera inside
```

| `--camera` | 机位 |
| --- | --- |
| `auto` | 按任务状态切换镜头。行走时跟随全身，开门时从左侧看到把手，冰箱内抓取时切到内部视角，转身时镜头随实际偏航角升高，从右手侧观察放置，起身后拉远以保留后退和桌面 |
| `global` | 从住宅南侧俯看客厅、通道、餐厅和厨房 |
| `room` | 从厨房一角斜看室内空间 |
| `follow` | 跟随骨盆位置的第三人称摄像机 |
| `head_camera` | 头部第一人称，相机姿态随头部关节变化 |
| `right_wrist_camera` | 固定在右腕，随右臂和腕部旋转 |
| `door` | 把手与左手近景 |
| `kitchen` | 厨房工作区近景 |
| `inside` | 冰箱饮料隔层内部。桌面任务改为从源桌对面看抓取 |
| `place` | 目标桌面近景 |

操作特写主要展示主动手和接触部位，脚部或另一只手可能离开画框。要全程看全身，可以用 `global`。固定机位会保留真实遮挡。当机器人离开厨房时，冰箱内部机位不会跟随机器人。每帧左上方显示状态和仿真时间。切换镜头不跳过仿真区间，也不拼接不同回合的动作。

## 时间与数据

- 使用独立的 MuJoCo 渲染模型，按每 1/30 秒取样。渲染时通过 `mj_differentiatePos` 与 `mj_integratePos` 在相邻姿态之间插值，四元数按旋转插值。只在离线渲染副本上操作，原始仿真的控制和物理状态不受影响。
- 跟拍镜头平滑处理的是摄像机目标点和观察角度。物体与机器人直接按记录的时间播放。时间相同的最后两条记录保留后一条，便于在最后一帧显示终态。
- 首尾姿态都进入视频。帧数为仿真时间跨度乘以 30 并取整后加 1，最后一帧显示真实终止时刻，所以容器时长会比轨迹时间跨度多约一帧。对不足一个帧间隔的非零短记录也保留两个端点。
- MP4 采用 1920 × 1080、30 FPS、H.264、YUV 4:2:0。导出时先查询 FFmpeg 能否实际编码一帧 NVENC 视频，如不可用则改用 CPU 上的 libx264。录像完成后由 ffprobe 解码并核对帧数、尺寸和编码，再发布到目标路径。
- `python -m scripts.film` 输出的 JSON 包含 `source_sha256` 和 `sha256`，分别对应输入 NPZ 和输出 MP4。可用 `sha256sum` 比较原件。任务成绩需要看物理测试报告，录像校验只说明视频内容来自所选轨迹。

## 本机检查与排错

对一次 92.06 秒的完整开发轨迹，按成片的 30 FPS 检查了 2,763 帧 MuJoCo 分割画面，分辨率为 320 × 180。自动机位下，开关门时左指和把手逐帧可见，取罐至片尾饮料逐帧可见。最后起身及后退的 410 帧和终态帧中，双脚、双手、头部和饮料均在画内，机器人与最近画框边缘至少相隔 29 像素。这里按可见几何体有像素判定，局部遮挡仍然存在。这次检查只用于调整机位。

本机的桌面单手抓取开发轨迹持续 11.56 秒，用 NVENC 实际导出 348 帧，ffprobe 解码通过。另用一个短片段单独验证了 libx264 编码路径。渲染速度取决于机器负载，不改变成片播放速度。

```bash
ffmpeg -hide_banner -encoders | grep -E 'h264_nvenc|libx264'
ffprobe -v error -count_frames -select_streams v:0 \
  -show_entries stream=codec_name,width,height,r_frame_rate,nb_read_frames,pix_fmt \
  outputs/videos/overview.mp4
```

如果 EGL 初始化失败，先在同一个终端加载 `env.sh`，检查显卡驱动是否提供 EGL 上下文。如果提示找不到字体，确认 `/usr/share/fonts/truetype/dejavu/` 下存在 DejaVu Sans 和 DejaVu Sans Mono。若目标视频已经存在，换一个新文件名，录制工具不会覆盖已有视频。

## 下载原始录像并验证

仓库内保留原始物理轨迹，三个 MP4 随 [v1.0.0](https://github.com/zhangyulai/R1_HomeService/releases/tag/v1.0.0) 发布。需要逐帧验证时，在安装运行依赖后，从仓库根目录执行下列命令。脚本会跳过已有同名文件。

```bash
(
  set -e
  mkdir -p outputs/videos
  base=https://github.com/zhangyulai/R1_HomeService/releases/download/v1.0.0
  for name in R1_HomeService global_19121600 tabletop_demo; do
    target="outputs/videos/$name.mp4"
    if [ ! -e "$target" ]; then
      curl -fL --retry 3 -o "$target.part" "$base/$name.mp4"
      mv -n "$target.part" "$target"
    fi
  done
  source ./env.sh
  python -m scripts.verify
)
```

## 交付录像复查

[主片](https://github.com/zhangyulai/R1_HomeService/releases/download/v1.0.0/R1_HomeService.mp4)使用无扰动的完整任务记录。[全景片](https://github.com/zhangyulai/R1_HomeService/releases/download/v1.0.0/global_19121600.mp4)从住宅上方的固定机位观察种子 19121600 的完整配送。[桌面抓取短片](https://github.com/zhangyulai/R1_HomeService/releases/download/v1.0.0/tabletop_demo.mp4)对应阶段三。三段录像的输入与成片摘要、帧数、时长见[校验报告](outputs/logs/verification.json)。

通过以下命令可以复查主片的低分辨率分割统计。脚本在原始时间戳上重新渲染物体 ID，不需要视频识别模型。[逐段结果](outputs/logs/visibility.json)中的 `hidden_frames` 表示该部件完全不可见的帧数，`minimum_pixels.margin` 是机器人可见部分到最近画面边缘的最小间隔。局部特写中边距为 0 很常见。

```bash
(source ./env.sh && python -m scripts.visibility)
```
