"""Offline MJCF camera director. Replays an immutable trace in a separate MjData."""

from argparse import ArgumentParser
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from time import monotonic

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter1d

from environments.scene import model
from scripts.safety import ROOT, inside

WIDTH, HEIGHT, FPS = 1920, 1080, 30
CAMERAS = (
    "auto",
    "global",
    "follow",
    "head_camera",
    "right_wrist_camera",
    "inside",
    "place",
    "door",
    "kitchen",
    "room",
)
CUES = {
    "INIT": "Standing by",
    "IDLE": "Standing by",
    "NAVIGATE_TO_FRIDGE": "Approach the kitchen",
    "ALIGN_FRIDGE": "Align at the counter",
    "REACH_HANDLE": "Reach for the handle",
    "GRASP_HANDLE": "Grasp the handle",
    "OPEN_FRIDGE": "Open the fridge",
    "REACH_CAN": "Reach for the can",
    "GRASP_CAN": "Grasp and lift",
    "RETRACT_ARM": "Retract the arm",
    "CLOSE_FRIDGE": "Close the fridge",
    "TURN_AROUND": "Turn around",
    "CARRY_DRINK": "Carry to the lounge",
    "ALIGN_TABLE": "Align at the table",
    "LOWER_BODY": "Bend the knees",
    "PLACE_CAN": "Place the can",
    "RELEASE_CAN": "Release the can",
    "STAND_UP": "Return to standing",
    "SUCCESS": "Complete",
    "RECOVERY": "Recovery",
    "FAILED": "Failed",
}


def digest(path):
    h = sha256()
    with path.open("rb") as f:
        for buf in iter(lambda: f.read(1024 * 1024), b""):
            h.update(buf)
    return h.hexdigest()


class Replay:
    """Interpolate positions on the model's configuration manifold, never the live simulation."""

    def __init__(self, path):
        with np.load(path, allow_pickle=False) as rec:
            self.time = np.asarray(rec["time"], dtype=float)
            self.q = np.asarray(rec["qpos"], dtype=float, order="C")
            self.phase = rec["phase"].astype(str)
            self.fridge = bool(rec["fridge"].item())
            self.low = bool(rec["low"].item())
        self.m = m = model(self.fridge, self.low, True)
        if (
            self.q.shape != (self.time.size, m.nq)
            or self.phase.shape != self.time.shape
            or self.time.ndim != 1
        ):
            raise ValueError("Trace shape is inconsistent with scene model")
        if (
            not self.time.size
            or not np.isfinite(self.time).all()
            or not np.isfinite(self.q).all()
            or np.any(np.diff(self.time) < -1e-7)
        ):
            raise ValueError("Expected nondecreasing timestamps and finite positions")
        # An end-of-episode event can occupy the last physics timestamp.
        if np.any(np.diff(self.time) <= 1e-7):
            keep = np.r_[np.diff(self.time) > 1e-7, True]
            self.time, self.q, self.phase = self.time[keep], self.q[keep], self.phase[keep]
        t0, t1 = self.time[0], self.time[-1]
        n = max(1 if t1 > t0 else 0, round((t1 - t0) * FPS))
        self.frames = t0 + np.arange(n + 1) / FPS
        self.frames[-1] = t1
        self.at = np.searchsorted(self.time, self.frames + 1e-8, side="right") - 1
        starts = np.flatnonzero(np.r_[True, self.phase[1:] != self.phase[:-1]])
        self.cues = {}
        for j in starts:
            self.cues.setdefault(self.phase[j], self.time[j])
        self.base = gaussian_filter1d(
            np.array([np.interp(self.frames, self.time, a) for a in self.q[:, :2].T]).T,
            0.18 * FPS,
            axis=0,
            mode="nearest",
        )
        heading = np.unwrap(2 * np.arctan2(self.q[:, 6], self.q[:, 3]))
        self.heading = np.degrees(
            gaussian_filter1d(
                np.interp(self.frames, self.time, heading), 0.245 * FPS, mode="nearest"
            )
        )
        self.vel = np.empty(m.nv)
        self.d = mj.MjData(m)

    def pose(self, i):
        d, m = self.d, self.m
        j, t = self.at[i], self.frames[i]
        d.time = t
        d.qpos[:] = self.q[j]
        if j + 1 < len(self.time) and t > self.time[j]:
            dt = self.time[j + 1] - self.time[j]
            mj.mj_differentiatePos(m, self.vel, dt, self.q[j], self.q[j + 1])
            mj.mj_integratePos(m, d.qpos, self.vel, t - self.time[j])
        mj.mj_forward(m, d)
        return self.phase[j]


def view(x, y, z, distance, angle, elevation):
    c = mj.MjvCamera()
    mj.mjv_defaultCamera(c)
    c.lookat[:] = [x, y, z]
    c.distance = distance
    c.azimuth = angle
    c.elevation = elevation
    return c


def ease(t):
    u = np.clip(t, 0.0, 1.0)
    return u * u * (3 - 2 * u)


def shot(r, i, mode):
    if mode != "auto":
        return mode
    x, y = r.base[i]
    phase = r.phase[r.at[i]]
    if phase in ("SUCCESS", "FAILED") and i:
        phase = r.phase[r.at[i - 1]]
    sec = r.frames[i] - r.frames[0]
    if phase in ("INIT", "IDLE", "NAVIGATE_TO_FRIDGE", "ALIGN_FRIDGE"):
        if sec < 1.85 and "NAVIGATE_TO_FRIDGE" in r.cues:
            return "global"
        # Track horizontally over the open side of the apartment. Suppress gait bob
        # only for this virtual camera, leaving robot movement untouched.
        u = np.clip((x + 1.9) / 3.9, 0.0, 1.0)
        return view(x + 0.16, y, 0.62, 2.14 - 0.10 * u, 112 - 42 * u, -13 - 13 * u**3)
    if phase in ("REACH_HANDLE", "GRASP_HANDLE", "OPEN_FRIDGE"):
        # Dolly towards the left fingers and follow the downward arc of the latch.
        u = ease((r.frames[i] - r.cues.get("REACH_HANDLE", r.frames[0])) / 3.6)
        v = ease((r.frames[i] - r.cues.get("OPEN_FRIDGE", r.frames[-1])) / 2.5)
        return view(
            2.15 + 0.044 * u,
            0.13 + 0.066 * u,
            0.859 + 0.051 * u - 0.065 * v,
            1.19 - 0.20 * u,
            -66 + 11 * u,
            -18 + 5 * u + 4 * v,
        )
    if phase == "CLOSE_FRIDGE":
        u = ease((r.frames[i] - r.cues[phase]) / 5.8)
        return view(2.165, 0.09, 0.86, 1.11, -72 - 3 * u, -14 - 3 * u)
    if phase == "GRASP_CAN" and r.fridge:
        return "inside"
    if phase in ("REACH_CAN", "GRASP_CAN", "RETRACT_ARM"):
        if r.fridge:
            if phase == "REACH_CAN":
                u = ease((r.frames[i] - r.cues[phase]) / 2.8)
                return view(
                    2.267 + 0.024 * u,
                    -0.074 - 0.008 * u,
                    0.874 + 0.037 * u,
                    1.035 - 0.04 * u,
                    54 - 6 * u,
                    -14 + u,
                )
            return view(2.267, -0.074, 0.874, 1.07, 54, -16)
        return view(2.294, -0.139, 0.818, 1.104, 107, -16)
    if phase == "TURN_AROUND":
        # Crane up while circling the outside of the turn. This follows the
        # measured yaw and keeps the can visible as the torso turns away.
        u = ease((r.heading[i] - 12) / 145)
        return view(
            x + 0.05, y, 0.675, 2.0, 90 + 150 * u, -16 - 35 * np.sin(u * math.pi) ** 0.78 - 17 * u
        )
    if phase == "STAND_UP":
        # Open out to hold both the can on the table and the retreating feet.
        u = ease((r.frames[i] - r.cues[phase]) / 10.0)
        return view(
            x - 0.17 - 0.18 * u, y + 0.04, 0.591, 1.91 + 0.16 * u, -101 - 12 * u, -28 + 2 * u
        )
    if phase in ("CARRY_DRINK", "ALIGN_TABLE", "LOWER_BODY"):
        # The right gripper travels on the north side of the corridor on return.
        # A low oblique view keeps it clear of the nearer shoulder and furniture.
        u = ease((-0.25 - x) / 1.50)
        return view(x - 0.113, y + 0.04, 0.594, 1.916, -29 - 71 * u, -18 - 11 * u)
    if phase in ("PLACE_CAN", "RELEASE_CAN"):
        return view(-2.19, 0.126, 0.636 if r.low else 0.817, 1.08, -111, -14)
    return view(x, y, 0.61, 2.17, 78, -16)


class Caption:
    """Draw only in a small title-safe rectangle, preserving the image elsewhere."""

    def __init__(self):
        font = Path("/usr/share/fonts/truetype/dejavu")
        self.title = ImageFont.truetype(str(font / "DejaVuSans.ttf"), 25)
        self.clock = ImageFont.truetype(str(font / "DejaVuSansMono.ttf"), 23)
        self.bold = ImageFont.truetype(str(font / "DejaVuSans-Bold.ttf"), 18)

    def draw(self, frame, t, phase):
        label = CUES.get(phase, phase.replace("_", " ").title())
        minutes, hundredths = divmod(round(t * 100), 6000)
        clock = f"{minutes:02d}:{hundredths/100:05.2f}"
        ink = "#f3f7f8"
        accent = "#a0ead5" if phase not in ("RECOVERY", "FAILED") else "#ff937c"
        w = round(self.title.getlength(label)) + 228
        region = frame[42:104, 48 : 48 + w]
        hud = Image.fromarray(region)
        p = ImageDraw.Draw(hud, "RGBA")
        p.rounded_rectangle((0, 0, w - 1, 61), radius=13, fill=(12, 28, 36, 212))
        p.text((20, 31), "R1", accent, font=self.bold, anchor="lm")
        p.text((65, 31), label, ink, font=self.title, anchor="lm")
        p.line((w - 151, 18, w - 151, 44), fill=(211, 235, 238, 88))
        p.text((w - 22, 31), clock, accent, font=self.clock, anchor="rm")
        region[:] = hud


def encoder():
    nv = ["-c:v", "h264_nvenc", "-preset", "p4", "-rc", "vbr", "-cq", "18", "-b:v", "0"]
    check = subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"color=size={WIDTH}x{HEIGHT}:rate={FPS}",
            "-frames:v",
            "1",
            *nv,
            "-f",
            "null",
            "-",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    if not check.returncode:
        return nv
    return ["-c:v", "libx264", "-preset", "veryfast", "-crf", "17", "-threads", "4"]


def encode(r, path, camera, codec):
    command = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-nostdin",
        "-n",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{WIDTH}x{HEIGHT}",
        "-r",
        str(FPS),
        "-i",
        "pipe:0",
        "-an",
        "-vf",
        "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
        "-colorspace",
        "bt709",
        "-color_primaries",
        "bt709",
        "-color_trc",
        "bt709",
        *codec,
        "-movflags",
        "+faststart",
        str(path),
    ]
    hud = Caption()
    frame = np.empty((HEIGHT, WIDTH, 3), dtype=np.uint8)
    start = monotonic()
    with mj.Renderer(r.m, height=HEIGHT, width=WIDTH, max_geom=5000) as renderer, subprocess.Popen(
        command, stdin=subprocess.PIPE
    ) as ff:
        for i, t in enumerate(r.frames):
            phase = r.pose(i)
            camera_pos = shot(r, i, camera)
            renderer.update_scene(r.d, camera=camera_pos)
            renderer.render(out=frame)
            hud.draw(frame, t, phase)
            ff.stdin.write(memoryview(frame))
            if (i + 1) % 300 == 0 or i + 1 == len(r.frames):
                print(
                    f"Frames {i+1}/{len(r.frames)}, {(i+1)/(monotonic()-start):.1f} fps",
                    flush=True,
                )
        ff.stdin.close()
        if ff.wait():
            raise RuntimeError("FFmpeg failed to finish export")


def render(trace, video, camera="auto"):
    src = inside(trace)
    dst = inside(video)
    if camera not in CAMERAS or dst.suffix.lower() != ".mp4":
        raise ValueError("Expected a known camera and an .mp4 output")
    if dst.exists():
        raise FileExistsError(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    source_hash = digest(src)
    r = Replay(src)
    codec = encoder()
    print(f"Exporting {len(r.frames)} frames using {codec[1]}", flush=True)
    with TemporaryDirectory(prefix=".render-", dir=dst.parent) as temp:
        out = Path(temp) / "render.mp4"
        encode(r, out, camera, codec)
        probe = subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-count_frames",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=codec_name,width,height,r_frame_rate,nb_read_frames,pix_fmt,duration",
                "-of",
                "json",
                str(out),
            ]
        )
        info = json.loads(probe)["streams"][0]
        if (
            info["codec_name"] != "h264"
            or int(info["nb_read_frames"]) != len(r.frames)
            or (info["width"], info["height"]) != (WIDTH, HEIGHT)
            or info["r_frame_rate"] != f"{FPS}/1"
            or info["pix_fmt"] != "yuv420p"
            or digest(src) != source_hash
        ):
            raise RuntimeError("Encoded stream mismatch or input trace changed")
        report = dict(
            file=str(dst.relative_to(ROOT)),
            trace=str(src.relative_to(ROOT)),
            sha256=digest(out),
            source_sha256=source_hash,
            frames=len(r.frames),
            fps=FPS,
            width=WIDTH,
            height=HEIGHT,
            duration=float(info["duration"]),
            sim_seconds=float(r.time[-1] - r.time[0]),
            codec=codec[1],
            camera=camera,
        )
        os.link(out, dst)  # Same-directory atomic publication, never replaces a file.
        out.unlink()
    return report


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("trace", type=Path)
    p.add_argument("video", type=Path)
    p.add_argument("--camera", choices=CAMERAS, default="auto")
    a = p.parse_args()
    print(json.dumps(render(a.trace, a.video, a.camera), indent=2))
