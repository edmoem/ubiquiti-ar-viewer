"""
AR 3D просмотрщик — модель в руке поверх камеры.

Щипок → схватить. Двигай руку → двигай модель. Наклоняй кисть → вращай.
R — сброс | ESC — выход

python hand_viewer.py
"""

import math
import os
import sys
import threading
import time

import cv2
import mediapipe as mp
import numpy as np
from direct.showbase.ShowBase import ShowBase
from direct.task import Task
from panda3d.core import (
    AmbientLight,
    CardMaker,
    Camera,
    ClockObject,
    DirectionalLight,
    Filename,
    NodePath,
    OrthographicLens,
    Texture,
    TransparencyAttrib,
    loadPrcFileData,
)

HAND_MODEL_PATH = "hand_landmarker.task"
HAND_MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"

# ── Камера ──
RENDER_W, RENDER_H = 1280, 720
# Не нужно угадывать FOV и размер руки — MediaPipe world_landmarks даёт метры

# ── Grab thresholds (гистерезис) ──
PINCH_GRAB = 0.045     # расстояние для захвата (палцы ближе → grab)
PINCH_RELEASE = 0.075  # расстояние для отпускания (пальцы дальше → release)

# ── EMA фильтр (сглаживание без лага) ──
EMA_POS = 0.6     # 0=нет сглаживания, 1=максимальный лаг
EMA_ROT = 0.5
EMA_SCALE = 0.4


def pinch_dist(lm) -> float:
    return math.hypot(lm[4].x - lm[8].x, lm[4].y - lm[8].y)


def is_pinch(lm) -> bool:
    return pinch_dist(lm) < 0.055


def fingers_up(lm) -> list[bool]:
    """Какие пальцы подняты [thumb, index, middle, ring, pinky]."""
    # Thumb: кончик (4) правее/левее сустава (2) зависит от руки,
    # упрощённо: кончик дальше от ладони чем сустав
    thumb = lm[4].x < lm[3].x  # для правой руки в зеркальной камере
    # Остальные: кончик выше сустава (y меньше = выше)
    index = lm[8].y < lm[6].y
    middle = lm[12].y < lm[10].y
    ring = lm[16].y < lm[14].y
    pinky = lm[20].y < lm[18].y
    return [thumb, index, middle, ring, pinky]


def is_peace(lm) -> bool:
    """✌️ Peace — указательный и средний подняты, остальные сжаты."""
    f = fingers_up(lm)
    return f[1] and f[2] and not f[3] and not f[4]


def index_tip_px(lm, w: int, h: int) -> tuple[int, int]:
    """Кончик указательного пальца в пикселях."""
    return int(lm[8].x * w), int(lm[8].y * h)


class EMAFilter:
    """Exponential Moving Average — убирает jitter, сохраняет отзывчивость."""
    def __init__(self, alpha: float, dims: int = 1):
        self.alpha = alpha
        self.value = None

    def update(self, new_val):
        if self.value is None:
            self.value = np.array(new_val, dtype=np.float64)
        else:
            self.value = self.alpha * self.value + (1 - self.alpha) * np.array(new_val)
        return self.value.copy()

    def reset(self):
        self.value = None


class ARViewer(ShowBase):
    def __init__(self):
        loadPrcFileData("", f"win-size {RENDER_W} {RENDER_H}")
        loadPrcFileData("", "window-title AR Hand Viewer")
        loadPrcFileData("", "sync-video #f")
        super().__init__()
        self.disableMouse()

        self._init_bg()
        self._init_3d_cam()
        self._init_lights()
        self._init_model()
        self._init_state()

        # Потоки
        self.hand_lm = None
        self.hand_wlm = None
        self.cam_frame = None
        self.lock = threading.Lock()
        self.alive = True
        threading.Thread(target=self._cam_loop, daemon=True).start()

        self.taskMgr.add(self._tick, "tick")
        self.accept("escape", self._quit)
        self.accept("r", self._reset)
        self.accept("v", self._toggle_mode)
        self.accept("arrow_right", self._next_model)
        self.accept("arrow_left", self._prev_model)
        self.accept("arrow_up", self._menu_up)
        self.accept("arrow_down", self._menu_down)
        self.accept("m", self._toggle_menu)
        self.accept("enter", self._menu_select)

        # Режимы: 0=AR+кости, 1=AR без костей, 2=только камера+кости
        self.mode = 0
        self.mode_names = ["AR + кости", "AR чисто", "Камера + кости"]

        print("\n=== AR Каталог Ubiquiti ===")
        print(f"  {len(self.catalog)} моделей")
        print("  Щипок — двигать | Отпустил — автоповорот")
        print("  ← → — переключить модель")
        print("  M — каталог | ↑↓ — выбрать | Enter — применить")
        print("  V — режим | R — сброс | ESC — выход\n")

    # ── Background camera feed ──
    def _init_bg(self):
        self.cam_tex = Texture("cam")
        self.cam_tex.setup2dTexture(RENDER_W, RENDER_H, Texture.TUnsignedByte, Texture.FRgb)

        bg = NodePath("bg")
        cm = CardMaker("c")
        cm.setFrame(-1, 1, -1, 1)
        bg.attachNewNode(cm.generate()).setTexture(self.cam_tex)

        bg_cam = Camera("bg_cam")
        lens = OrthographicLens()
        lens.setFilmSize(2, 2)
        lens.setNearFar(-1, 1)
        bg_cam.setLens(lens)
        bg_np = bg.attachNewNode(bg_cam)

        dr = self.win.makeDisplayRegion()
        dr.setSort(-10)
        dr.setCamera(bg_np)
        dr.setClearColorActive(True)
        dr.setClearDepthActive(True)

        for i in range(self.win.getNumDisplayRegions()):
            d = self.win.getDisplayRegion(i)
            c = str(d.getCamera())
            if "render/camera" in c and "2d" not in c:
                d.setClearColorActive(False)
                d.setClearDepthActive(True)

    # ── 3D camera matching webcam ──
    def _init_3d_cam(self):
        self.cam.setPos(0, 0, 0)
        self.cam.setHpr(0, 0, 0)
        lens = self.cam.node().getLens()
        # Универсальная оценка: focal_length ≈ image_width (работает для 55-70° камер)
        self.fx = float(RENDER_W)
        self.fy = self.fx
        self.cx = RENDER_W / 2
        self.cy = RENDER_H / 2
        # FOV из focal length
        hfov = 2 * math.degrees(math.atan(RENDER_W / (2 * self.fx)))
        vfov = 2 * math.degrees(math.atan(RENDER_H / (2 * self.fy)))
        lens.setFov(hfov, vfov)
        lens.setNearFar(0.01, 50)
        print(f"  Camera: hfov={hfov:.1f}° fx={self.fx:.0f}")

    # ── Lights ──
    def _init_lights(self):
        # Полный ambient — текстура видна как есть
        al = AmbientLight("amb")
        al.setColor((1, 1, 1, 1))
        self.render.setLight(self.render.attachNewNode(al))

    # ── Каталог моделей ──
    def _init_model(self):
        import json as _json

        self.pivot = self.render.attachNewNode("pivot")
        self.mdl = None

        # Загружаем каталог
        catalog_path = os.path.join("models", "catalog.json")
        if os.path.exists(catalog_path):
            with open(catalog_path) as f:
                raw = _json.load(f)
            # Оставляем только те, у кого есть BAM
            self.catalog = []
            for item in raw:
                bam = os.path.join("models", f"{item['slug']}.bam")
                if os.path.exists(bam):
                    self.catalog.append({
                        "slug": item["slug"],
                        "name": item.get("name", item["slug"]),
                        "bam": os.path.abspath(bam),
                    })
            # Убираем дубли по slug
            seen = set()
            deduped = []
            for item in self.catalog:
                if item["slug"] not in seen:
                    seen.add(item["slug"])
                    deduped.append(item)
            self.catalog = sorted(deduped, key=lambda x: x["slug"])
        else:
            # Фоллбэк на старую модель
            bam = os.path.abspath("accessories/ubiquiti.bam")
            self.catalog = [{"slug": "e7", "name": "Access Point E7", "bam": bam}] if os.path.exists(bam) else []

        if not self.catalog:
            print("Моделей не найдено! Запусти convert_models.py")
            sys.exit(1)

        self.model_idx = 0
        self._load_model(0)
        self.pivot.hide()
        print(f"  Каталог: {len(self.catalog)} моделей")

    def _load_model(self, idx: int):
        """Загружает модель по индексу из каталога."""
        from panda3d.core import Material

        if self.mdl:
            self.mdl.removeNode()

        item = self.catalog[idx]
        self.mdl = self.loader.loadModel(Filename.fromOsSpecific(item["bam"]))
        self.mdl.reparentTo(self.pivot)
        self.mdl.setTwoSided(True)

        # Текстура видна через полный ambient (нормали не совместимы с направленным светом)

        # Центрируем, нормализуем, низ на origin
        b = self.mdl.getTightBounds()
        if b:
            c = (b[0] + b[1]) / 2
            s = max(b[1] - b[0])
            if s > 0:
                self.mdl.setPos(-c[0] / s, -c[1] / s, -b[0][2] / s)
                self.mdl.setScale(1.0 / s)

        self.model_idx = idx
        self.menu_visible = False  # скрываем меню при смене модели
        print(f"  Модель: {item['name']} ({item['slug']})")

    def _next_model(self):
        idx = (self.model_idx + 1) % len(self.catalog)
        self._load_model(idx)

    def _prev_model(self):
        idx = (self.model_idx - 1) % len(self.catalog)
        self._load_model(idx)

    # ── AR Меню (управление рукой) ──
    def _toggle_menu(self):
        self.menu_visible = not self.menu_visible
        if self.menu_visible:
            self.menu_cursor = self.model_idx

    def _menu_up(self):
        if self.menu_visible:
            self.menu_cursor = (self.menu_cursor - 1) % len(self.catalog)
        else:
            self._prev_model()

    def _menu_down(self):
        if self.menu_visible:
            self.menu_cursor = (self.menu_cursor + 1) % len(self.catalog)
        else:
            self._next_model()

    def _menu_select(self):
        if self.menu_visible:
            self._load_model(self.menu_cursor)

    def _update_menu_gesture(self, lm):
        """Управление меню жестами руки."""
        # ✌️ Peace → toggle меню
        peace = is_peace(lm)
        if peace:
            self.palm_frames += 1
            if self.palm_frames == 15:  # ~0.5с удержания
                self.menu_visible = not self.menu_visible
                if self.menu_visible:
                    self.menu_cursor = self.model_idx
        else:
            self.palm_frames = 0

        if not self.menu_visible:
            return

        # Указательный палец — курсор по Y → номер в списке
        ix, iy = index_tip_px(lm, RENDER_W, RENDER_H)

        # Маппим Y палца на каталог (зона меню: 120..H-60)
        menu_top = 120
        menu_bot = RENDER_H - 60
        if menu_top < iy < menu_bot:
            ratio = (iy - menu_top) / (menu_bot - menu_top)
            self.menu_cursor = int(ratio * (len(self.catalog) - 1))
            self.menu_cursor = max(0, min(len(self.catalog) - 1, self.menu_cursor))

        # Щипок в меню → выбрать и закрыть
        pinch = pinch_dist(lm) < PINCH_GRAB
        if pinch and not self._menu_was_pinch:
            self._load_model(self.menu_cursor)
            self.menu_visible = False
        self._menu_was_pinch = pinch

    def _draw_menu(self, frame, lm=None):
        """Рисуем AR-каталог поверх кадра камеры."""
        h, w = frame.shape[:2]

        # Полупрозрачная панель справа
        panel_w = 340
        panel_x = w - panel_w - 10
        overlay = frame.copy()
        cv2.rectangle(overlay, (panel_x, 40), (w - 10, h - 40), (15, 15, 25), -1)
        cv2.addWeighted(overlay, 0.82, frame, 0.18, 0, frame)

        # Заголовок
        cv2.putText(frame, "UBIQUITI CATALOG", (panel_x + 15, 75),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2, cv2.LINE_AA)
        cv2.putText(frame, f"{len(self.catalog)} models  |  pinch = select  |  peace = close",
                    (panel_x + 15, 98),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.3, (150, 150, 170), 1, cv2.LINE_AA)

        # Указатель пальца на панели
        if lm:
            ix, iy = index_tip_px(lm, w, h)
            cv2.circle(frame, (ix, iy), 8, (0, 255, 200), 2, cv2.LINE_AA)
            cv2.circle(frame, (ix, iy), 3, (0, 255, 200), -1, cv2.LINE_AA)

        # Список моделей (видимое окно вокруг курсора)
        visible_rows = (h - 160) // 28
        start = max(0, self.menu_cursor - visible_rows // 2)
        start = min(start, max(0, len(self.catalog) - visible_rows))

        for i in range(start, min(start + visible_rows, len(self.catalog))):
            item = self.catalog[i]
            y = 125 + (i - start) * 28
            is_cursor = i == self.menu_cursor
            is_current = i == self.model_idx

            # Подсветка
            if is_cursor:
                cv2.rectangle(frame, (panel_x + 5, y - 16), (w - 15, y + 8),
                              (0, 150, 200), -1)
            elif is_current:
                cv2.rectangle(frame, (panel_x + 5, y - 16), (w - 15, y + 8),
                              (40, 60, 50), -1)

            # Текст
            color = (255, 255, 255) if is_cursor else (0, 200, 100) if is_current else (180, 180, 190)
            prefix = ">" if is_cursor else " "
            name = item["name"] if len(item["name"]) < 28 else item["slug"]
            cv2.putText(frame, f"{prefix} {name}", (panel_x + 10, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1, cv2.LINE_AA)

            # Номер
            cv2.putText(frame, f"{i+1}", (w - 45, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.3, (100, 100, 120), 1, cv2.LINE_AA)

        # Скроллбар
        if len(self.catalog) > visible_rows:
            sb_h = h - 160
            sb_y = 120
            ratio = start / max(1, len(self.catalog) - visible_rows)
            thumb_h = max(20, int(sb_h * visible_rows / len(self.catalog)))
            thumb_y = int(sb_y + ratio * (sb_h - thumb_h))
            cv2.rectangle(frame, (w - 15, sb_y), (w - 12, sb_y + sb_h), (50, 50, 60), -1)
            cv2.rectangle(frame, (w - 15, thumb_y), (w - 12, thumb_y + thumb_h), (0, 180, 220), -1)

    # ── State ──
    def _init_state(self):
        self.grab = False
        self.offset = np.zeros(3)
        self.pos = np.array([0.0, 0.8, 0.0])
        self.rot_h = 0.0
        self.rot_p = 0.0
        self.scale = 0.15
        self.visible = False

        # EMA фильтры
        self.f_pos = EMAFilter(EMA_POS)
        self.f_rot_h = EMAFilter(EMA_ROT)
        self.f_rot_p = EMAFilter(EMA_ROT)

        # Для отслеживания "рука пропала"
        self.frames_no_hand = 0

        # Меню
        self.menu_visible = False
        self.menu_cursor = 0
        self.palm_frames = 0
        self._menu_was_pinch = False

        self.rot_p = 25.0
        self.grab_prev_angle = None

    def _toggle_mode(self):
        self.mode = (self.mode + 1) % 3
        print(f"Режим: {self.mode_names[self.mode]}")

    def _reset(self):
        self._init_state()
        self.pivot.hide()

    def _quit(self):
        self.alive = False
        time.sleep(0.1)
        sys.exit()

    # ── Camera thread ──
    def _cam_loop(self):
        if not os.path.exists(HAND_MODEL_PATH):
            import urllib.request
            print("Скачиваю hand model...")
            urllib.request.urlretrieve(HAND_MODEL_URL, HAND_MODEL_PATH)

        latest = {"lm": None, "wlm": None}

        def on_hand(result, _a, _b):
            latest["lm"] = result.hand_landmarks[0] if result.hand_landmarks else None
            latest["wlm"] = result.hand_world_landmarks[0] if result.hand_world_landmarks else None

        opts = mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=HAND_MODEL_PATH),
            running_mode=mp.tasks.vision.RunningMode.LIVE_STREAM,
            num_hands=1,
            min_hand_detection_confidence=0.5,
            min_tracking_confidence=0.5,
            result_callback=on_hand,
        )
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("Камера не найдена!")
            return
        print("  Камера ОК")
        ts = 0
        try:
            with mp.tasks.vision.HandLandmarker.create_from_options(opts) as hlm:
                while self.alive:
                    ok, frame = cap.read()
                    if not ok:
                        time.sleep(0.01)
                        continue
                    ts += 33
                    frame = cv2.flip(frame, 1)
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    hlm.detect_async(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts)
                    with self.lock:
                        self.hand_lm = latest["lm"]
                        self.hand_wlm = latest["wlm"]
                        self.cam_frame = cv2.resize(frame, (RENDER_W, RENDER_H))
                    time.sleep(0.005)
        finally:
            cap.release()

    # ── Unproject ──
    def _to_world(self, px: float, py: float, depth: float) -> np.ndarray:
        return np.array([
            (px - self.cx) / self.fx * depth,
            depth,
            -(py - self.cy) / self.fy * depth,
        ])

    # ── Скелет руки на кадре ──
    HAND_CONNS = [
        (0,1),(1,2),(2,3),(3,4),          # thumb
        (0,5),(5,6),(6,7),(7,8),          # index
        (0,9),(9,10),(10,11),(11,12),     # middle
        (0,13),(13,14),(14,15),(15,16),   # ring
        (0,17),(17,18),(18,19),(19,20),   # pinky
        (5,9),(9,13),(13,17),             # palm
    ]

    def _draw_skeleton(self, frame, lm):
        """Рисуем кости и суставы руки на кадре OpenCV."""
        h, w = frame.shape[:2]
        pts = [(int(l.x * w), int(l.y * h)) for l in lm]

        # Линии
        for a, b in self.HAND_CONNS:
            color = (0, 255, 150) if self.grab else (0, 200, 255)
            cv2.line(frame, pts[a], pts[b], color, 2, cv2.LINE_AA)

        # Суставы
        for i, pt in enumerate(pts):
            r = 5 if i in (4, 8, 12, 16, 20) else 3  # кончики крупнее
            cv2.circle(frame, pt, r, (255, 255, 255), -1, cv2.LINE_AA)

        # Точка щипка
        grip = ((pts[4][0] + pts[8][0]) // 2, (pts[4][1] + pts[8][1]) // 2)
        grip_color = (0, 255, 0) if self.grab else (100, 100, 255)
        cv2.circle(frame, grip, 8, grip_color, 2, cv2.LINE_AA)
        if self.grab:
            cv2.circle(frame, grip, 12, (0, 255, 0), 2, cv2.LINE_AA)

        # Статус
        status = "GRAB" if self.grab else "OPEN"
        pd_val = math.hypot(lm[4].x - lm[8].x, lm[4].y - lm[8].y)
        cv2.putText(frame, f"{status} d={pd_val:.3f}", (10, h - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

    # ── Tick ──
    def _tick(self, task):
        with self.lock:
            frame = self.cam_frame.copy() if self.cam_frame is not None else None
            lm = self.hand_lm
            wlm = self.hand_wlm

        # Рисуем скелет на кадре (режим 0 и 2)
        show_bones = self.mode in (0, 2)
        show_model = self.mode in (0, 1)

        if frame is not None and lm is not None and show_bones:
            self._draw_skeleton(frame, lm)

        # Меню жесты (до отрисовки)
        if lm is not None:
            self._update_menu_gesture(lm)

        # HUD
        if frame is not None:
            # Режим + подсказки
            hint = "pinch=grab | peace=menu" if not self.menu_visible else "pinch=select"
            cv2.putText(frame, f"[V] {self.mode_names[self.mode]}  |  {hint}", (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 200, 255), 1, cv2.LINE_AA)
            # Текущая модель
            item = self.catalog[self.model_idx]
            label = f"{item['name']}  ({self.model_idx + 1}/{len(self.catalog)})"
            cv2.putText(frame, label, (10, RENDER_H - 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
            # Grab статус
            if self.grab:
                cv2.circle(frame, (RENDER_W - 30, 25), 10, (0, 255, 100), -1, cv2.LINE_AA)

            # AR меню
            if self.menu_visible:
                self._draw_menu(frame, lm)

        # Фон
        if frame is not None:
            self.cam_tex.setRamImageAs(
                np.ascontiguousarray(np.flipud(frame)).tobytes(), "BGR"
            )

        # Видимость 3D модели по режиму
        if show_model:
            if self.visible:
                self.pivot.show()
        else:
            self.pivot.hide()

        if lm is None or wlm is None:
            self.frames_no_hand += 1
            if self.frames_no_hand > 10:
                self.grab = False
            return Task.cont

        self.frames_no_hand = 0

        # Когда меню открыто — не двигаем модель
        if self.menu_visible:
            return Task.cont

        # ── Рука найдена ──
        # world_landmarks (wlm) даёт XYZ в метрах от центра руки
        # screen landmarks (lm) даёт нормализованные 0..1 координаты на экране

        # Точка щипка на экране (пиксели)
        gx = (lm[4].x + lm[8].x) / 2 * RENDER_W
        gy = (lm[4].y + lm[8].y) / 2 * RENDER_H

        # Глубина из world_landmarks (метры)
        # wlm[0] = запястье, wlm[9] = средний палец MCP
        # Размер ладони в метрах (автокалибровка!)
        palm_m = math.sqrt(
            (wlm[0].x - wlm[9].x)**2 +
            (wlm[0].y - wlm[9].y)**2 +
            (wlm[0].z - wlm[9].z)**2
        )
        # Размер ладони в пикселях
        palm_px = math.hypot(
            (lm[0].x - lm[9].x) * RENDER_W,
            (lm[0].y - lm[9].y) * RENDER_H,
        )
        # Глубина = (реальный размер * focal_length) / пиксельный размер
        depth = (palm_m * self.fx) / max(palm_px, 30)

        # 3D позиция grip
        grip = self._to_world(gx, gy, depth)

        # Расстояние между пальцами
        pd = math.hypot(lm[4].x - lm[8].x, lm[4].y - lm[8].y)

        # ── Гистерезис grab/release ──
        was_grab = self.grab
        if not self.grab and pd < PINCH_GRAB:
            self.grab = True
            self.offset = self.pos - grip
            self.f_pos.reset()
        elif self.grab and pd > PINCH_RELEASE:
            self.grab = False

        if self.grab:
            # ── Позиция ──
            raw_pos = grip + self.offset
            self.pos = self.f_pos.update(raw_pos)
            self.scale = 0.22

            # ── Вращение (проверенный подход из реальных проектов) ──
            # Roll (twist кисти): 2D угол линии index_MCP → pinky_MCP
            ix, iy = lm[5].x, lm[5].y  # index MCP
            px, py = lm[17].x, lm[17].y  # pinky MCP
            roll = math.degrees(math.atan2(py - iy, px - ix))

            # Pitch/Yaw: вектор запястье → средний палец (world landmarks)
            direction = np.array([
                wlm[9].x - wlm[0].x,
                wlm[9].y - wlm[0].y,
                np.clip(wlm[9].z - wlm[0].z, -0.15, 0.15),
            ])
            dn = np.linalg.norm(direction)
            if dn > 0.001:
                direction /= dn
            pitch = math.degrees(math.atan2(
                np.clip(direction[2], -0.8, 0.8),
                np.clip(direction[1], 0.1, 1.0),
            ))

            if self.grab_prev_angle is None:
                self.grab_prev_angle = (roll, pitch)
            else:
                dr = roll - self.grab_prev_angle[0]
                dp = pitch - self.grab_prev_angle[1]
                # Нормализуем
                if dr > 180: dr -= 360
                if dr < -180: dr += 360
                # Dead zone — игнорируем мелкий шум
                DEAD = 0.8
                if abs(dr) > DEAD and abs(dr) < 40:
                    self.rot_h += dr * 2.0
                if abs(dp) > DEAD and abs(dp) < 40:
                    self.rot_p += dp * 1.5
                    self.rot_p = max(-80, min(80, self.rot_p))
                self.grab_prev_angle = (roll, pitch)

            if not self.visible:
                self.pivot.show()
                self.visible = True
        else:
            if was_grab:
                self.f_pos.reset()
            self.grab_prev_angle = None

            # Автоповорот когда не держим
            dt = ClockObject.getGlobalClock().getDt()
            self.rot_h += 15.0 * dt

        # ── Применяем ──
        self.pivot.setPos(self.pos[0], self.pos[1], self.pos[2])
        self.pivot.setScale(self.scale)
        self.pivot.setHpr(self.rot_h, self.rot_p, 0)

        return Task.cont


if __name__ == "__main__":
    app = ARViewer()
    app.run()
