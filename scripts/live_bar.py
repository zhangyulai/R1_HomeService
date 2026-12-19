"""Lightweight RGB control strips for the native MuJoCo window."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

TOP, BOTTOM = 48, 66
_CJK = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc")
_DEJAVU = Path("/usr/share/fonts/truetype/dejavu")

_INK = "#10232b"
_PANEL = "#203942"
_LINE = "#35505a"
_HOVER = "#33555f"
_MINT = "#9defcf"
_TEXT = "#edf7f8"
_MUTED = "#a9c0c8"

# Keep this order in sync with scripts.film.CAMERAS and the number keys.
_CAMERAS = {
    "auto": ("自动", "Auto"),
    "global": ("全景", "Wide"),
    "follow": ("跟随", "Track"),
    "head_camera": ("头部", "Head"),
    "right_wrist_camera": ("右腕", "Wrist"),
    "inside": ("舱内", "Inside"),
    "place": ("放置", "Place"),
    "door": ("把手", "Door"),
    "kitchen": ("厨房", "Cook"),
    "room": ("室内", "Room"),
}
_MODES = {
    "full_task": ("饮料配送", "Delivery"),
    "scene": ("住宅场景", "Apartment"),
    "stand": ("站立测试", "Stand"),
    "grasp": ("桌面抓取", "Grasp"),
    "walk": ("空手行走", "Walk"),
    "carry": ("持物行走", "Carry"),
    "table_to_table": ("桌间搬运", "Transport"),
    "low_table": ("低茶几放置", "Low table"),
    "fridge": ("冰箱取物", "Fridge"),
}
_PHASES = {
    "INIT": "准备就绪",
    "IDLE": "原地站稳",
    "STAND": "站立与夹爪测试",
    "NAVIGATE_TO_FRIDGE": "前往厨房",
    "ALIGN_FRIDGE": "对齐取物位置",
    "REACH_HANDLE": "伸向把手",
    "GRASP_HANDLE": "握住把手",
    "OPEN_FRIDGE": "打开饮料舱",
    "REACH_CAN": "伸向可乐",
    "GRASP_CAN": "夹起可乐",
    "RETRACT_ARM": "收回右臂",
    "CLOSE_FRIDGE": "关闭饮料舱",
    "TURN_AROUND": "后退转身",
    "CARRY_DRINK": "持罐返回客厅",
    "ALIGN_TABLE": "对齐桌面",
    "LOWER_BODY": "屈膝下蹲",
    "PLACE_CAN": "放置可乐",
    "RELEASE_CAN": "松开夹爪",
    "STAND_UP": "起身站稳",
    "SUCCESS": "任务完成",
    "RECOVERY": "保持姿态",
    "FAILED": "任务失败",
    "SCENE": "场景浏览",
    "LOADING": "加载模型",
}
_STATUS = {
    "running": ("运行中", "Live", _MINT),
    "paused": ("已暂停", "Paused", "#ffd295"),
    "success": ("已完成", "Done", _MINT),
    "failed": ("失败", "Failed", "#ff9c8c"),
    "scene": ("浏览中", "View", "#a2d5ff"),
    "loading": ("加载中", "Loading", _MUTED),
}


def _font(file, size, index=0):
    return ImageFont.truetype(str(file), size, index=index, layout_engine=ImageFont.Layout.BASIC)


def _label(draw, x, y, text, font, color, center=False):
    """Align by visible ink, including when mixing ideographs and Latin type."""
    left, top, right, bottom = font.getbbox(text)
    if center:
        x -= (right - left) // 2
    draw.text((x - left, y - (top + bottom) // 2), text, font=font, fill=color)
    return x + right - left


class Bar:
    def __init__(self):
        self.lang = 0 if _CJK.exists() else 1
        face = _DEJAVU / "DejaVuSans.ttf"
        self.title = _font(_DEJAVU / "DejaVuSans-Bold.ttf", 17)
        self.brand = _font(_DEJAVU / "DejaVuSans-Bold.ttf", 15)
        self.digit = _font(_DEJAVU / "DejaVuSansMono-Bold.ttf", 12)
        self.clock = _font(_DEJAVU / "DejaVuSansMono.ttf", 18)
        self.body = _font(face, 15) if self.lang else _font(_CJK, 16, 2)
        self.small = _font(face, 12) if self.lang else _font(_CJK, 14, 2)
        self.compact = _font(face, 11) if self.lang else _font(_CJK, 13, 2)
        self._head = self._controls = self._layout = None
        self._boxes = {}

    def hit(self, x, y):
        if 13 <= y < BOTTOM - 13:
            for action, (left, right) in self._boxes.items():
                if left <= x < right:
                    return action
        return None

    def _arrange(self, width, enabled):
        # Keep controls together on ultra-wide monitors.
        self.pad = max(14, (width - 1660) // 2)
        self._boxes = {}
        px = self.pad
        self.toggle_width = 86 if width < 1150 else 100
        self.speed_x = px + self.toggle_width + 10
        if enabled:
            self._boxes.update(
                toggle=(px, px + self.toggle_width),
                slower=(self.speed_x, self.speed_x + 32),
                faster=(self.speed_x + 88, self.speed_x + 120),
            )
        start = self.speed_x + 146
        span = width - self.pad - start
        gap = 4 if width < 1150 else 6
        for i, camera in enumerate(_CAMERAS):
            left = start + round(i * (span + gap) / 10)
            right = start + round((i + 1) * (span + gap) / 10) - gap
            self._boxes[camera] = left, right

    def _header(self, width, mode, phase, status, camera):
        img = Image.new("RGB", (width, TOP), _INK)
        d = ImageDraw.Draw(img)
        mid, x = TOP // 2, self.pad
        d.rounded_rectangle((x, 10, x + 37, 37), 7, _MINT)
        _label(d, x + 19, mid, "R1", self.brand, _INK, True)
        x = _label(d, x + 48, mid, "HomeService", self.title, _TEXT)
        d.line((x + 20, 13, x + 20, 35), _LINE)
        text = _MODES.get(mode, (mode, mode))[self.lang]
        x = _label(d, x + 40, mid, text, self.small, _MUTED)
        if status != "scene":
            phase = "LOADING" if status == "loading" else phase
            title = phase.replace("_", " ").title()
            if not self.lang:
                title = _PHASES.get(phase, title)
            d.line((x + 13, mid - 4, x + 17, mid, x + 13, mid + 4), _MUTED, 2)
            _label(d, x + 30, mid, title, self.body, _TEXT)
        self.time_x = width - self.pad - 90
        label = ("仿真时间", "SIM TIME")[self.lang]
        _label(d, self.time_x - 73, mid, label, self.small, _MUTED)
        right = self.time_x - 94
        zh, en, accent = _STATUS[status]
        d.rounded_rectangle((right - 88, 10, right, 38), 14, _PANEL)
        d.ellipse((right - 73, 21, right - 67, 27), accent)
        _label(d, right - 36, mid, (zh, en)[self.lang], self.small, accent, True)
        if camera == "free":
            _label(
                d, right - 158, mid, ("自由视角", "Free view")[self.lang], self.small, _MINT, True
            )
        d.line((0, TOP - 1, width, TOP - 1), _LINE)
        return img

    def _toolbar(self, width, status, speed, camera, hover):
        img = Image.new("RGB", (width, BOTTOM), _INK)
        d = ImageDraw.Draw(img)
        d.line((0, 0, width, 0), _LINE)
        mid = BOTTOM // 2
        left, right = self.pad, self.pad + self.toggle_width
        enabled = "toggle" in self._boxes
        active = "#c6ffe9" if hover == "toggle" else _MINT
        d.rounded_rectangle((left, 13, right - 1, BOTTOM - 14), 9, active if enabled else _PANEL)
        if enabled:
            if status == "running":
                for x in (left + 15, left + 22):
                    d.rounded_rectangle((x, mid - 6, x + 3, mid + 6), 1, _INK)
                title = ("暂停", "Pause")
            else:
                d.polygon([(left + 16, mid - 7), (left + 16, mid + 7), (left + 27, mid)], _INK)
                title = ("继续", "Play")
            _label(d, (left + right) // 2 + 10, mid, title[self.lang], self.small, _INK, True)
        else:
            _label(
                d, (left + right) // 2, mid, _STATUS[status][self.lang], self.small, _MUTED, True
            )

        x = self.speed_x
        d.rounded_rectangle((x, 13, x + 119, BOTTOM - 14), 9, _PANEL)
        color = _TEXT if enabled else "#7d949c"
        for action, cx in [("slower", x + 16), ("faster", x + 104)]:
            if action == hover:
                d.rounded_rectangle((cx - 13, mid - 16, cx + 13, mid + 15), 6, _HOVER)
            d.line((cx - 5, mid, cx + 5, mid), color, 2)
            if action == "faster":
                d.line((cx, mid - 5, cx, mid + 5), color, 2)
        _label(d, x + 60, mid, speed, self.digit, color, True)
        d.line((x + 133, 19, x + 133, 47), _LINE)
        for i, (name, labels) in enumerate(_CAMERAS.items()):
            a, b = self._boxes[name]
            selected = name == camera
            fill = "#244b47" if selected else (_HOVER if name == hover else _PANEL)
            d.rounded_rectangle(
                (a, 13, b - 1, BOTTOM - 14), 8, fill, outline=_MINT if selected else None
            )
            font = self.small if b - a >= 79 else self.compact
            text = labels[self.lang]
            cx = (a + b) // 2 - (font.getbbox(text)[2] + 6) // 2
            d.rounded_rectangle((cx - 8, mid - 10, cx + 8, mid + 9), 4, _MINT if selected else _INK)
            _label(d, cx, mid, str(i), self.digit, _INK if selected else _MUTED, True)
            _label(d, cx + 15, mid, text, font, _MINT if selected else _TEXT)
        return np.asarray(img)

    def draw(self, width, mode, phase, seconds, status, speed, camera, mouse):
        """Return top-down RGB strips. Mouse coordinates are local to the bottom bar."""
        layout = width, status in ("running", "paused")
        if self._layout != layout:
            self._arrange(*layout)
            self._layout = layout
        head = width, mode, phase, status, camera
        if head != self._head:
            self._background = self._header(*head)
            self._head = head
        top = self._background.copy()
        minutes, hundredths = divmod(round(seconds * 100), 6000)
        label = f"{minutes:02d}:{hundredths//100:02d}.{hundredths%100:02d}"
        _label(ImageDraw.Draw(top), self.time_x, TOP // 2, label, self.clock, _TEXT)
        controls = width, status, speed, camera, self.hit(*mouse)
        if self._controls != controls:
            self._bottom = self._toolbar(*controls)
            self._controls = controls
        return np.asarray(top), self._bottom
