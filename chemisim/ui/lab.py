"""Химическая лаборатория: физика в отдельном потоке, рендер — Vulkan.

Управление:
  ЛКМ-драг — орбита камеры; ПКМ-драг — сдвиг; колесо — зум (Макро→Атом→Квант);
  клик по частице — квантовый паспорт; в квантовом режиме Q — β-распад,
  E — фотонный переход 2→1;
  1-9 — приборы; t/p/h/w/s — датчики; [ ] — ускорение времени; Space — пауза;
  R — сброс; S/L — сохранить/загрузить сосуд; Esc — выход.
"""
from __future__ import annotations
import math
import os
import random
import threading
import time

import numpy as np

from ..engine.world import World
from ..engine.kernels import HAS_NUMBA
from ..engine.lods import Mode
from .context import RenderContext
from .renderer import SceneRenderer
from .camera import OrbitCamera
from .instruments import build_instrument_set
from .inspector import atom_passport, quark_passport, photon_passport
from .catalog import CATALOG, ION_SOLUTIONS, fill_formula


class PhysicsThread(threading.Thread):
    """МД-поток: World.step пакетами; рендер читает мир под тем же замком."""

    def __init__(self, app: "LabApp"):
        super().__init__(daemon=True)
        self.app = app
        self._stop = False
        self.lock = threading.Lock()

    def stop(self):
        self._stop = True

    def run(self):
        app = self.app
        while not self._stop:
            if app.paused:
                time.sleep(0.02)
                continue
            t0 = time.perf_counter()
            with self.lock:
                app.update_lod()
            # физика МЕЛКИМИ батчами (≤20 шагов): замок отпускается между
            # батчами — рендер и события мыши/клавиш не голодают (раньше
            # замок держался 500 шагов подряд → интерфейс «люто тормозил»)
            total = max(1, app.steps_per_frame)
            done = 0
            while done < total and not self._stop:
                with self.lock:
                    m = min(20, total - done)
                    for _ in range(m):
                        app.world.step(app.sim_dt)
                    done += m
                time.sleep(0.0)          # отдать GIL рендеру/событиям
            # ограничение загрузки CPU: дать рендеру кадры
            dt_c = time.perf_counter() - t0
            time.sleep(max(0.0, min(0.004, 0.016 - dt_c) * 0.5))


class LabApp:
    """Связывает мир, приборы, камеру и GPU-рендер."""

    def __init__(self, headless: bool = False, width: int = 1280, height: int = 720,
                 demo: bool = True, seed: int = 42, name: str = "Колба"):
        self.headless = headless
        self.width, self.height = width, height
        self.world = self._build_world(demo, seed, name)
        self.sim_dt = 2e-15
        self.steps_per_frame = 120    # время симуляции на кадр (0.24 пс);
                                      # 120 × 98 мкс ≈ 12 мс физики — 60 FPS
        self.paused = False
        self.instruments = build_instrument_set()
        self.ctx = RenderContext(width, height, headless=headless)
        self.renderer = SceneRenderer(self.ctx)
        half = self.world.box[0] * 1e9 / 2
        self.renderer.set_lab_scene(self.instruments, half)
        self.camera = OrbitCamera(target_nm=self.world.box * 1e9 / 2,
                                  dist_nm=self.world.box[0] * 1e9 * 1.1)
        self.physics = PhysicsThread(self)
        self.lock = self.physics.lock
        self.selected = None             # ("atom"|"quark", idx)
        self.fps = 0.0
        self.frame_i = 0
        self._fps_t0 = time.perf_counter()
        self._fps_n = 0
        self._last_mouse = (0, 0)
        self._dragging = 0
        self._hotkeys = {ins.hotkey: ins for ins in self.instruments
                         if ins.hotkey}
        self._msg = "Сцена готова"
        self._bind_events()

    # ── мир ─────────────────────────────────────────────────────────────────
    def _build_world(self, demo: bool, seed: int, name: str) -> World:
        w = World(box_nm=(30, 30, 30), t_k=300.0, name=name, seed=seed)
        if demo:
            self._fill_demo(w)
        else:
            w.fill("H2O", 8)
            w.fill_ions("Na+", 6)
            w.fill_ions("Cl-", 6)
        return w

    def _fill_demo(self, w: World):
        w.add_molecule("H2O", center_nm=(15, 15, 15))       # точка отсчёта
        for k in range(3):                                   # гремучая смесь
            w.add_molecule("H2", center_nm=(10 + k * 2.5, 22, 15))
        w.add_molecule("O2", center_nm=(13.5, 24, 15))
        w.fill_ions("Na+", 10, region_nm=((4, 4, 4), (26, 12, 26)))
        w.fill_ions("Cl-", 10, region_nm=((4, 4, 4), (26, 12, 26)))
        for k in range(3):                                   # натрий в воде
            w.add_atom("Na", (16 + k * 2, 6 + k, 16 + k))
        from ..materials import CrystalLattice, FCC         # ГЦК-кристалл аргона
        lat = CrystalLattice(FCC, math.sqrt(2) * 0.188)
        # 2×2×2 блока = 32 атома: компактный кристаллик для демо (3×3×3=108
        # давал 5.8k пар внутри отсечки ЛДж — ядро физики съедало кадр)
        for p in lat.build_positions(2, 2, 2):
            w.add_atom("Ar", (3 + p[0], 3 + p[1], 3 + p[2]))
        w._thermalize_indices(list(range(w.soa.n)), 300.0)

    # ── LOD ─────────────────────────────────────────────────────────────────
    def update_lod(self):
        lod = self.world.lod
        lod.set_roi(self.camera.target, self.world.box[0] * 1e9 / 2,
                    self.camera.zoom_scale_nm_per_px)
        lod.update(self.world)

    # ── события ────────────────────────────────────────────────────────────
    def _bind_events(self):
        if self.headless:
            return
        cv = self.ctx.canvas
        cv.add_event_handler(self._on_key, "key_down")
        cv.add_event_handler(self._on_ptr_down, "pointer_down")
        cv.add_event_handler(self._on_ptr_up, "pointer_up")
        cv.add_event_handler(self._on_ptr_move, "pointer_move")
        cv.add_event_handler(self._on_wheel, "wheel")
        cv.add_event_handler(self._on_resize, "resize")
        cv.add_event_handler(lambda e: self._stop(), "close")

    def _stop(self):
        self.physics.stop()

    def _on_resize(self, ev):
        self.width = int(ev.get("width", self.width))
        self.height = int(ev.get("height", self.height))
        self.ctx.resize(self.width, self.height)

    def _on_key(self, ev):
        key = ev.get("key", "")
        ins = self._hotkeys.get(key.lower())
        if ins is not None:
            self._toggle(ins)
        elif key in (" ", "Space"):
            self.paused = not self.paused
            self._msg = "пауза" if self.paused else "пуск"
        elif key in ("[", "]"):
            self.steps_per_frame = int(np.clip(
                self.steps_per_frame * (10 if key == "]" else 0.1), 10, 5000))
            self._msg = f"ускорение времени: {self.steps_per_frame} шагов/кадр"
        elif key in ("r", "R"):
            with self.lock:
                self.world = self._build_world(True, 42, self.world.name)
                self.renderer.set_lab_scene(self.instruments,
                                            self.world.box[0] * 1e9 / 2)
            self.selected = None
            self._msg = "сосуд перезаполнен"
        elif key in ("s", "S"):
            from ..serialize import save_world
            path = os.path.join(os.getcwd(), "chemisim_lab.json")
            with self.lock:
                save_world(self.world, path)
            self._msg = f"сохранено: {path}"
        elif key in ("l", "L"):
            from ..serialize import load_world
            path = os.path.join(os.getcwd(), "chemisim_lab.json")
            if os.path.exists(path):
                with self.lock:
                    self.world = load_world(path)
                self.selected = None
                self._msg = f"загружено: {path}"
        elif key in ("q", "Q"):
            scope = self.world.lod.scope
            if scope is not None:
                with self.lock:
                    ev2 = scope.beta_decay(0, random.Random(self.frame_i))
                if ev2:
                    self._msg = "β-распад: d → u + W⁻ → e⁻ + ν̄e ✓"
        elif key in ("e", "E"):
            scope = self.world.lod.scope
            if scope is not None:
                with self.lock:
                    scope.emit_electron_photon(2, 1)
                self._msg = "переход 2p → 1s: фотон Lyman-α (121.57 нм)"
        elif key == "Escape":
            self._stop()
        elif key == "c":
            self._msg = self._catalog_cycle()

    def _toggle(self, ins):
        ins.enabled = not ins.enabled
        if not ins.enabled:
            ins.turn_off_effect(self.world)
        self.renderer.set_lab_scene(self.instruments, self.world.box[0] * 1e9 / 2)
        self._msg = f"{ins.name}: {'вкл' if ins.enabled else 'выкл'} — {ins.desc}"

    def _catalog_cycle(self) -> str:
        """Клавиша C: добавляет вещество из каталога по кругу."""
        all_f = [row[0] for row in CATALOG] + [row[0] for row in ION_SOLUTIONS]
        i = (self.frame_i // 40) % len(all_f)
        f = all_f[i]
        with self.lock:
            msg = fill_formula(self.world, f, 6)
        return "каталог → " + msg

    def _on_ptr_down(self, ev):
        self._dragging = 1 if ev.get("button", 1) == 1 else 2
        self._last_mouse = (ev["x"], ev["y"])

    def _on_ptr_up(self, ev):
        if self._dragging == 1:
            self._pick(ev["x"], ev["y"])
        self._dragging = 0

    def _on_ptr_move(self, ev):
        x, y = ev["x"], ev["y"]
        dx = x - self._last_mouse[0]
        dy = y - self._last_mouse[1]
        self._last_mouse = (x, y)
        if self._dragging == 1:
            self.camera.orbit(dx, dy)
        elif self._dragging == 2:
            self.camera.pan(dx, dy)

    def _on_wheel(self, ev):
        factor = 0.82 if ev.get("dy", 0) > 0 else 1.22
        self.camera.zoom(factor)

    # ── пикинг ──────────────────────────────────────────────────────────────
    def _pick(self, px, py):
        with self.lock:
            hit, _ = self.renderer.pick(self.world, self.world.lod, self.camera,
                                        px, self.height - py, self.width, self.height)
        if hit is None:
            self.selected = None
            return
        kind, idx = hit
        self.selected = (kind, idx)
        if kind == "atom":
            self._msg = f"выбран атом #{idx}"

    # ── HUD ─────────────────────────────────────────────────────────────────
    def _status(self) -> str:
        lod = self.world.lod
        n = self.world.soa.n
        t = self.world.temperature_K()
        backend = self.ctx.backend_name
        numba = "numba" if HAS_NUMBA else "numpy"
        return (f"{backend} | {lod.mode_name} | N={n} | T={t:.0f} K | "
                f"{self.fps:.0f} FPS | {numba} | {self.steps_per_frame} шаг/кадр"
                + (" | ПАУЗА" if self.paused else ""))

    def _panel(self) -> list:
        rows = [self._msg if self._msg else " "]
        for ins in self.instruments:
            rows.append(f"[{ins.hotkey}] {ins.name}: {ins.readout(self.world)}")
        rows.append("Мышь: ЛКМ-орбита, ПКМ-сдвиг, колесо-зум, клик-паспорт")
        return rows

    def _passport(self) -> list:
        if self.selected is None:
            return None
        kind, idx = self.selected
        if kind == "atom":
            return atom_passport(self.world, idx)
        if kind == "quark":
            scope = self.world.lod.scope
            if scope is not None and idx < len(scope.quarks):
                return quark_passport(scope.quarks[idx])
        return None

    # ── цикл ────────────────────────────────────────────────────────────────
    def _frame(self):
        self.frame_i += 1
        now = time.perf_counter()
        self._fps_n += 1
        if now - self._fps_t0 > 0.5:
            self.fps = self._fps_n / (now - self._fps_t0)
            self._fps_n = 0
            self._fps_t0 = now
        with self.lock:
            for ins in self.instruments:
                ins.apply(self.world, 1.0 / max(self.fps, 1.0))
            status = self._status()
            panel = self._panel()
            passport = self._passport()
            lod = self.world.lod
            # при входе в квантовый режим — цель на ближайший атом
            if lod.mode == Mode.QUANTUM and lod.scope is not None and \
                    lod.scope.target_index is not None:
                self.camera.target = \
                    self.world.soa.pos[lod.scope.target_index] * 1e9
                self.camera._update_eye()
            self.renderer.draw(self.world, lod, self.camera,
                               status=status, panel=panel, passport=passport)
        # диагностика производительности — раз в 2 секунды в лог
        if self.frame_i % 120 == 0:
            print(f"[lab] FPS={self.fps:5.1f} N={self.world.soa.n} "
                  f"mode={self.world.lod.mode_name} "
                  f"T={self.world.temperature_K():.0f}K "
                  f"steps/frame={self.steps_per_frame}", flush=True)

    def run(self, frames: int = None):
        """frames=None — бесконечный цикл (окно); иначе — N кадров и выход."""
        self.physics.start()
        try:
            if self.headless:
                for _ in range(frames or 60):
                    self._frame()
            else:
                cv = self.ctx.canvas

                def draw():
                    if cv.is_closed():
                        return
                    self._frame()
                    cv.request_draw()

                cv.request_draw(draw)
                # цикл событий wgpu/glfw (завершается при закрытии окна)
                from wgpu.gui.glfw import run as glfw_run
                glfw_run()
        finally:
            self.physics.stop()
            self.ctx.close()
