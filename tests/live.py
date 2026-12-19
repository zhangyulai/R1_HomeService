"""Desktop integration check using a native, non-focus-stealing GLFW window."""

import os

os.environ["MUJOCO_GL"] = "glfw"

from types import SimpleNamespace
from unittest.mock import patch
import glfw
import mujoco as mj
import numpy as np
from PIL import Image
from scripts.live import desktop, Viewport, init, model, PICK, CAMERAS, TOP, BOTTOM, Closed
from scripts.safety import inside


def test_window():
    create = glfw.create_window

    def unfocused(*args):
        glfw.window_hint(glfw.FOCUSED, glfw.FALSE)
        return create(*args)

    with patch.object(glfw, "create_window", unfocused), desktop() as w:
        r = init(model(True, True, True), PICK)
        app = Viewport(
            w, r, True, SimpleNamespace(mode="fridge", camera="auto", paused=True, speed="1")
        )
        q = r.d.qpos.copy()
        try:
            app.director.observe(r)

            def capture(window):
                width, height = glfw.get_framebuffer_size(window)
                rgb = np.empty((height, width, 3), dtype=np.uint8)
                mj.mjr_readPixels(rgb, None, mj.MjrRect(0, 0, width, height), app.context)
                frame = rgb[::-1]
                assert frame[:TOP].std() > 15 and frame[-BOTTOM:].std() > 15
                assert frame[TOP:-BOTTOM].std() > 20
                dst = inside("outputs/screenshots/live.png")
                if not dst.exists():
                    with dst.open("xb") as stream:
                        Image.fromarray(frame).save(stream, format="PNG")

            with patch.object(glfw, "swap_buffers", capture):
                app.draw()
            for i, camera in enumerate(CAMERAS):
                app.key(w, glfw.KEY_0 + i, 0, glfw.PRESS, 0)
                app.draw()
                assert app.camera == camera
                app.scroll(w, 0, 1)
                app.draw()
                assert app.camera == "free"
            width, height = glfw.get_framebuffer_size(w)
            for camera in CAMERAS:
                left, right = app.bar._boxes[camera]
                point = ((left + right) // 2, height - BOTTOM // 2)
                with patch.object(app, "point", return_value=point):
                    app.button(w, glfw.MOUSE_BUTTON_LEFT, glfw.PRESS, 0)
                    assert app.camera == camera
            app.draw()
            app.drag = (glfw.MOUSE_BUTTON_LEFT, 500, 400)
            with patch.object(app, "point", return_value=(515, 410)):
                app.motion(w, 515, 410)
            assert app.camera == "free"
            np.testing.assert_array_equal(q, r.d.qpos)
            assert r.d.time == 0
            app.action("step")
            app.attach()
            app.action("step")
            r.wait(0.02)
            assert abs(r.d.time - 0.02) < 1e-8 and app.status == "paused"
            app.action("toggle")
            app.action("faster")
            r.wait(0.04)
            assert abs(r.d.time - 0.06) < 1e-8 and app.status == "running"
            app.key(w, glfw.KEY_ESCAPE, 0, glfw.PRESS, 0)
            try:
                app.pump()
            except Closed:
                pass
            else:
                raise AssertionError("Escape did not close the window")
        finally:
            app.context.free()
    print("GLFW rendering, 10 cameras, zoom, pause, step, resume and exit OK")


if __name__ == "__main__":
    test_window()
