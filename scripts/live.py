"""Interactive MuJoCo viewport. Control input affects the viewer and wall clock only."""

from contextlib import contextmanager
from math import atan2, degrees, hypot
from time import monotonic

import glfw
from OpenGL import GL
import mujoco as mj
import numpy as np

from environments.scene import PICK, model
from scripts.film import CAMERAS, shot, view
from scripts.live_bar import Bar, TOP, BOTTOM
from tasks.experiment import check, mu, save_trace, sha
from tasks.mission import Mission
from tasks.plant import init

SPEEDS = (0.25, 0.5, 1.0, 2.0, 4.0, float("inf"))


class Closed(Exception):
    """The operator closed the viewport before the last control tick."""


class DesktopError(Exception):
    pass


@contextmanager
def desktop():
    if not glfw.init():
        raise DesktopError("GLFW 无法连接图形桌面。请在本机图形终端运行 --live。")
    window = None
    try:
        glfw.default_window_hints()
        glfw.window_hint(glfw.VISIBLE, glfw.TRUE)
        glfw.window_hint(glfw.SAMPLES, 4)
        monitor = glfw.get_primary_monitor()
        sw, sh = glfw.get_monitor_workarea(monitor)[2:] if monitor else (1600, 1000)
        width = min(1440, max(960, int(min(sw * 0.86, (sh - 184) * 16 / 9))))
        height = min(sh - 45, round(width * 9 / 16) + TOP + BOTTOM)
        window = glfw.create_window(width, height, "R1 HomeService  |  MuJoCo", None, None)
        if not window:
            raise DesktopError("无法创建 OpenGL 窗口。请检查本地图形会话。")
        glfw.set_window_size_limits(window, 960, 540, glfw.DONT_CARE, glfw.DONT_CARE)
        glfw.make_context_current(window)
        glfw.swap_interval(0)
        yield window
    finally:
        if window:
            glfw.destroy_window(window)
        glfw.terminate()


class Director:
    """Use the film's camera rules causally, based only on observations so far."""

    def __init__(self, robot, mode, low):
        self.fridge, self.low = robot.fridge, low
        self.at = (0, 1)
        self.frames = [0.0, 0.0]
        self.phase = ["INIT", "INIT"]
        self.cues = {"NAVIGATE_TO_FRIDGE": 0.0} if mode in ("walk", "full_task") else {}
        self.base = np.tile(robot.d.qpos[:2], (2, 1))
        self.heading = [0.0, 0.0]

    def observe(self, r):
        if self.phase[1] != r.phase:
            self.phase[:] = [self.phase[1], r.phase]
        t = r.d.time
        self.cues.setdefault(r.phase, t)
        dt = max(0.0, t - self.frames[1])
        self.frames[1] = t
        self.base[1] += (1 - np.exp(-dt / 0.10)) * (r.d.qpos[:2] - self.base[1])
        delta = (degrees(r.yaw) - self.heading[1] + 180.0) % 360.0 - 180.0
        self.heading[1] += delta


class Viewport:
    def __init__(self, window, robot, low, args):
        self.window, self.r, self.mode = window, robot, args.mode
        self.m, self.d = robot.m, robot.d
        self.options = mj.MjvOption()
        self.scene = mj.MjvScene(self.m, maxgeom=4000)
        self.bar = Bar()
        self.director = Director(robot, self.mode, low)
        self.camera = args.camera
        self.cam = mj.MjvCamera()
        mj.mjv_defaultCamera(self.cam)
        self.status = "scene" if args.mode == "scene" else "paused" if args.paused else "running"
        self.speed = SPEEDS.index(float("inf") if args.speed == "max" else float(args.speed))
        self.drag = None
        self.dirty = True
        self.step_once = False
        self.deadline = self.last_draw = self.last_sim = 0.0
        self.context = mj.MjrContext(self.m, mj.mjtFontScale.mjFONTSCALE_100)
        mj.mjr_setBuffer(mj.mjtFramebuffer.mjFB_WINDOW, self.context)
        glfw.set_key_callback(window, self.key)
        glfw.set_mouse_button_callback(window, self.button)
        glfw.set_cursor_pos_callback(window, self.motion)
        glfw.set_scroll_callback(window, self.scroll)
        glfw.set_framebuffer_size_callback(window, self.resize)

    def resize(self, *_):
        self.dirty = True

    def action(self, action):
        if action in CAMERAS:
            self.camera = action
        elif self.status in ("paused", "running"):
            if action == "toggle":
                self.status = "paused" if self.status == "running" else "running"
            elif action == "step" and self.status == "paused":
                self.step_once = True
            elif action in ("slower", "faster"):
                self.speed = max(
                    0, min(len(SPEEDS) - 1, self.speed + (1 if action == "faster" else -1))
                )
            self.deadline = monotonic()
        self.dirty = True

    def key(self, window, key, scancode, action, mods):
        if action != glfw.PRESS and not (key == glfw.KEY_RIGHT and action == glfw.REPEAT):
            return
        if key == glfw.KEY_ESCAPE:
            glfw.set_window_should_close(window, True)
        elif glfw.KEY_0 <= key <= glfw.KEY_9:
            self.action(CAMERAS[key - glfw.KEY_0])
        elif key in (glfw.KEY_EQUAL, glfw.KEY_KP_ADD):
            self.action("faster")
        elif key in (glfw.KEY_MINUS, glfw.KEY_KP_SUBTRACT):
            self.action("slower")
        elif key == glfw.KEY_SPACE:
            self.action("toggle")
        elif key == glfw.KEY_RIGHT:
            self.action("step")
        elif key == glfw.KEY_TAB:
            i = CAMERAS.index(self.camera) if self.camera in CAMERAS else -1
            self.action(CAMERAS[(i + 1) % len(CAMERAS)])

    def point(self):
        x, y = glfw.get_cursor_pos(self.window)
        w, h = glfw.get_window_size(self.window)
        fw, fh = glfw.get_framebuffer_size(self.window)
        return int(x * fw / max(1, w)), int(y * fh / max(1, h))

    def button(self, window, button, state, mods):
        self.drag = None
        if state != glfw.PRESS:
            return
        x, y = self.point()
        h = glfw.get_framebuffer_size(window)[1]
        if y >= h - BOTTOM:
            if button == glfw.MOUSE_BUTTON_LEFT:
                cmd = self.bar.hit(x, y - h + BOTTOM)
                if cmd:
                    self.action(cmd)
        elif y >= TOP:
            self.drag = (button, x, y)

    def free(self):
        if self.cam.type == mj.mjtCamera.mjCAMERA_FIXED:
            index = self.cam.fixedcamid
            eye = self.d.cam_xpos[index]
            fwd = -self.d.cam_xmat[index].reshape(3, 3)[:, 2]
            dist = np.clip(np.linalg.norm(self.d.qpos[:3] - eye), 0.25, 10.0)
            self.cam = view(
                *(eye + dist * fwd),
                dist,
                degrees(atan2(fwd[1], fwd[0])),
                degrees(atan2(fwd[2], hypot(*fwd[:2]))),
            )
        self.camera = "free"
        self.dirty = True

    def motion(self, window, *_):
        x, y = self.point()
        h = glfw.get_framebuffer_size(window)[1]
        if not self.drag:
            self.dirty = True
            return
        b, x0, y0 = self.drag
        self.drag = (b, x, y)
        self.free()
        buttons = {
            glfw.MOUSE_BUTTON_LEFT: mj.mjtMouse.mjMOUSE_ROTATE_V,
            glfw.MOUSE_BUTTON_RIGHT: mj.mjtMouse.mjMOUSE_MOVE_V,
        }
        scale = max(1, h - TOP - BOTTOM)
        mj.mjv_moveCamera(
            self.m,
            buttons.get(b, mj.mjtMouse.mjMOUSE_ZOOM),
            (x - x0) / scale,
            (y - y0) / scale,
            self.cam,
        )

    def scroll(self, window, dx, dy):
        self.free()
        mj.mjv_moveCamera(self.m, mj.mjtMouse.mjMOUSE_ZOOM, 0, -0.065 * dy, self.cam)

    def update_camera(self):
        if self.camera == "free":
            return
        mode = self.camera
        if mode == "auto" and self.mode == "scene":
            mode = "global"
        cam = shot(self.director, 1, mode)
        if isinstance(cam, str):
            self.cam.type = mj.mjtCamera.mjCAMERA_FIXED
            self.cam.fixedcamid = self.m.camera(cam).id
        else:
            self.cam = cam

    def draw(self):
        w, h = glfw.get_framebuffer_size(self.window)
        if w < 1 or h <= TOP + BOTTOM:
            return
        self.update_camera()
        mj.mjv_updateScene(
            self.m, self.d, self.options, None, self.cam, mj.mjtCatBit.mjCAT_ALL, self.scene
        )
        mj.mjr_render(mj.MjrRect(0, BOTTOM, w, h - TOP - BOTTOM), self.scene, self.context)
        x, y = self.point()
        rate = SPEEDS[self.speed]
        label = "MAX" if rate == float("inf") else f"{rate:g}x"
        top, bottom = self.bar.draw(
            w,
            self.mode,
            self.r.phase,
            self.d.time,
            self.status,
            label,
            self.camera,
            (x, y - h + BOTTOM),
        )
        # The MuJoCo viewport is scissored to the area between the controls.
        GL.glPushAttrib(GL.GL_ALL_ATTRIB_BITS)
        GL.glPushClientAttrib(GL.GL_CLIENT_PIXEL_STORE_BIT)
        try:
            for flag in (
                GL.GL_SCISSOR_TEST,
                GL.GL_DEPTH_TEST,
                GL.GL_LIGHTING,
                GL.GL_BLEND,
                GL.GL_TEXTURE_2D,
                GL.GL_ALPHA_TEST,
            ):
                GL.glDisable(flag)
            GL.glPixelStorei(GL.GL_UNPACK_ALIGNMENT, 1)
            for pixels, offset in ((top, h - TOP), (bottom, 0)):
                GL.glWindowPos2i(0, offset)
                GL.glDrawPixels(
                    w, len(pixels), GL.GL_RGB, GL.GL_UNSIGNED_BYTE, np.ascontiguousarray(pixels[::-1])
                )
        finally:
            GL.glPopClientAttrib()
            GL.glPopAttrib()
        glfw.swap_buffers(self.window)
        self.last_draw = monotonic()
        self.dirty = False

    def pump(self, wait=False):
        """Pace wall time, never skipping or re-integrating a physics tick."""
        self.director.observe(self.r)
        now = monotonic()
        if self.deadline == 0:
            self.deadline = now
        dt = self.d.time - self.last_sim
        self.deadline = max(now - 0.04, self.deadline + dt / SPEEDS[self.speed])
        self.last_sim = self.d.time
        while True:
            glfw.poll_events()
            if glfw.window_should_close(self.window):
                raise Closed()
            now = monotonic()
            if self.dirty or now - self.last_draw >= (1 / 60 if self.status == "running" else 0.25):
                self.draw()
            if self.step_once:
                self.step_once = False
                self.deadline = monotonic()
                self.dirty = True
                return
            if not wait and self.status == "running":
                delay = self.deadline - monotonic()
                if delay <= 0:
                    return
                glfw.wait_events_timeout(min(0.020, delay))
            else:
                glfw.wait_events_timeout(0.04)

    def attach(self):
        original_monitor = self.r.monitor

        def after_tick():
            original_monitor()
            self.pump()

        self.r.monitor = after_tick
        self.pump()
        self.deadline = monotonic()


def live(args, trace, on_complete):
    """Run the furnished scene and publish the result before waiting for window close."""
    print("正在加载 MuJoCo 住宅模型…", flush=True)
    fridge = args.mode in ("scene", "stand", "fridge", "full_task")
    low = fridge or args.mode == "low_table"
    m = model(fridge, low, True)
    if args.mode in ("stand", "scene"):
        r = init(m, PICK, policy=args.policy)
    else:
        mission = Mission(m, args.mode, args.seed, args.policy, verbose=True)
        r = mission.r
    with desktop() as window:
        viewer = Viewport(window, r, low, args)
        try:
            print("空格 暂停/继续   → 单步   +/- 速度   0–9 切换机位   Esc 关闭", flush=True)
            if args.mode == "scene":
                viewer.pump(wait=True)
                return None
            viewer.attach()
            if args.mode == "stand":
                from tests.stand import stand

                r, out = stand(m, r)
                r.sample()
                out.update(mode=args.mode, sim_s=r.d.time, steps=r.nsteps)
            else:
                out = mission.run()
                if args.mode == "full_task":
                    out["checks"] = {k: bool(v) for k, v in check(out, r).items()}
                    failed = [k for k, v in out["checks"].items() if not v]
                    if failed:
                        out["passed"] = False
                        out.setdefault("failure", ", ".join(failed))
            save_trace(r, low, trace)
            out.update(geom_mu=mu(m), policy=args.policy, trace=trace, trace_sha256=sha(trace))
            on_complete(out)
            viewer.status = "success" if out["passed"] else "failed"
            viewer.dirty = True
            viewer.director.observe(r)
            viewer.draw()
            if not args.exit_on_finish and not args.record:
                print("已结束，可继续查看场景。按 Esc 关闭窗口。", flush=True)
                try:
                    viewer.pump(wait=True)
                except Closed:
                    pass
            return out
        except Closed:
            if args.mode != "scene":
                print("窗口已关闭，本次仿真已取消。", flush=True)
            return None
        finally:
            viewer.context.free()
