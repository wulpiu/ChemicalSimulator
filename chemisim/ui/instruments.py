"""Лабораторные приборы: посуда и инструменты с физическими эффектами.

Каждый прибор — объект Instrument: состояние, apply(world, dt) (эффект на
мир), readout(world) (показание для панели), mesh() (статичная геометрия).
Вся геометрия — процедурная (цилиндры/боксы/конусы), собирается один раз.
"""
from __future__ import annotations
import math
import random
import numpy as np


# ── генераторы мешей (единицы: нм) ─────────────────────────────────────────
def _mesh_cylinder(base, r, h, color, alpha=1.0, n=20, cap=True):
    """Цилиндр вдоль +y от base. Возвращает (verts (M,3), cols (M,4))."""
    verts, cols = [], []
    col = (*color, alpha)
    top = (base[0], base[1] + h, base[2])
    for i in range(n):
        a0 = 2 * math.pi * i / n
        a1 = 2 * math.pi * (i + 1) / n
        p0 = (base[0] + r * math.cos(a0), base[1], base[2] + r * math.sin(a0))
        p1 = (base[0] + r * math.cos(a1), base[1], base[2] + r * math.sin(a1))
        q0 = (base[0] + r * math.cos(a0), base[1] + h, base[2] + r * math.sin(a0))
        q1 = (base[0] + r * math.cos(a1), base[1] + h, base[2] + r * math.sin(a1))
        verts += [p0, p1, q0, q0, p1, q1]
        cols += [col] * 6
        if cap:
            c0 = (base[0], base[1], base[2])
            c1 = top
            verts += [p0, p1, c0, q0, q1, c1]
            cols += [col] * 6
    return np.array(verts, dtype=np.float32), np.array(cols, dtype=np.float32)


def _mesh_box(center, size, color, alpha=1.0):
    cx, cy, cz = center
    sx, sy, sz = [s / 2 for s in size]
    corners = np.array([[cx - sx, cy - sy, cz - sz], [cx + sx, cy - sy, cz - sz],
                        [cx + sx, cy + sy, cz - sz], [cx - sx, cy + sy, cz - sz],
                        [cx - sx, cy - sy, cz + sz], [cx + sx, cy - sy, cz + sz],
                        [cx + sx, cy + sy, cz + sz], [cx - sx, cy + sy, cz + sz]],
                       dtype=np.float32)
    faces = [(0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 5, 4),
             (2, 3, 7, 6), (1, 2, 6, 5), (0, 3, 7, 4)]
    verts, cols = [], []
    col = (*color, alpha)
    for a, b, c, d in faces:
        verts += [corners[a], corners[b], corners[c],
                  corners[a], corners[c], corners[d]]
        cols += [col] * 6
    return np.array(verts, dtype=np.float32), np.array(cols, dtype=np.float32)


def _mesh_cone(base, r, h, color, alpha=1.0, n=20):
    verts, cols = [], []
    col = (*color, alpha)
    tip = (base[0], base[1] + h, base[2])
    for i in range(n):
        a0 = 2 * math.pi * i / n
        a1 = 2 * math.pi * (i + 1) / n
        p0 = (base[0] + r * math.cos(a0), base[1], base[2] + r * math.sin(a0))
        p1 = (base[0] + r * math.cos(a1), base[1], base[2] + r * math.sin(a1))
        verts += [p0, p1, tip, p0, p1, base]
        cols += [col] * 6
    return np.array(verts, dtype=np.float32), np.array(cols, dtype=np.float32)


def _mesh_rod(p0, p1, r, color, alpha=1.0, n=10):
    """Стержень между двумя точками."""
    p0, p1 = np.array(p0, dtype=float), np.array(p1, dtype=float)
    axis = p1 - p0
    L = np.linalg.norm(axis)
    if L < 1e-9:
        return _mesh_cylinder(p0, r, 0.5, color, alpha, n)
    u = axis / L
    w = np.array([0.0, 1.0, 0.0]) if abs(u[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
    v1 = np.cross(u, w)
    v1 /= np.linalg.norm(v1)
    v2 = np.cross(u, v1)
    verts, cols = [], []
    col = (*color, alpha)
    for i in range(n):
        a0 = 2 * math.pi * i / n
        a1 = 2 * math.pi * (i + 1) / n
        d0 = (v1 * math.cos(a0) + v2 * math.sin(a0)) * r
        d1 = (v1 * math.cos(a1) + v2 * math.sin(a1)) * r
        q0, q1 = p0 + d0, p0 + d1
        s0, s1 = p1 + d0, p1 + d1
        verts += [q0, q1, s0, s0, q1, s1]
        cols += [col] * 6
    return np.array(verts, dtype=np.float32), np.array(cols, dtype=np.float32)


# ── приборы ─────────────────────────────────────────────────────────────────
class Instrument:
    """Один прибор лаборатории."""

    def __init__(self, key: str, name: str, desc: str, hotkey: str = None,
                 power_w: float = 0.0):
        self.key = key
        self.name = name
        self.desc = desc
        self.hotkey = hotkey
        self.power_w = power_w        # тепловая мощность (Вт, если >0 — нагрев)
        self.enabled = False
        self._laser_cooldown = 0.0
        self._pump_rng = random.Random(7)

    # эффект на мир (реальный dt кадра, с)
    def apply(self, world, dt_real: float):
        if not self.enabled:
            return
        if self.power_w != 0:
            world.heat_flux_W = self.power_w
        elif self.key == "stirrer":
            world.stir_omega = 12.0
            if world.soa.n:
                # тангенциальный толчок атомам вокруг оси — видимое перемешивание
                p = world.soa.pos[:world.soa.n] * 1e9
                c = world.box * 1e9 / 2
                r = p - c
                tang = np.cross(np.array([0.0, 1.0, 0.0]), r)
                tn = np.linalg.norm(tang, axis=1)
                sel = (tn > 0.5) & (tn < world.box[0] * 1e9 / 2)
                if sel.any():
                    world.soa.vel[:world.soa.n][sel] += \
                        tang[sel] / np.maximum(tn[sel], 1e-9)[:, None] * 0.5
        elif self.key == "centrifuge":
            if world.soa.n:
                p = world.soa.pos[:world.soa.n] * 1e9
                c = world.box * 1e9 / 2
                r = p - c
                tang = np.cross(np.array([0.0, 1.0, 0.0]), r)
                tn = np.linalg.norm(tang, axis=1)
                if tn.max() > 0:
                    world.soa.vel[:world.soa.n] += tang / np.maximum(tn, 1e-9)[:, None] * 1.5
        elif self.key == "vacuum":
            # откачка: случайно удаляем свободные (несвязанные) атомы газа
            if world.soa.n > 4 and self._pump_rng.random() < 0.02:
                bonded = set()
                for i, j in world.bond_ij:
                    bonded.add(int(i))
                    bonded.add(int(j))
                free = [k for k in range(world.soa.n)
                        if k not in bonded and world.soa.kind[k] == 0]
                if free:
                    world.replace_molecules([self._pump_rng.choice(free)], [])
        elif self.key == "electrodes":
            world.electrodes.update({"voltage": 4.0, "current_A": 1.0})
        elif self.key == "laser":
            self._laser_cooldown -= dt_real
            if self._laser_cooldown <= 0:
                self._laser_cooldown = 0.25
                ang = self._pump_rng.uniform(0, 2 * math.pi)
                world.emit_photon(532.0, pos_nm=(world.box[0] * 1e9 * 0.95,
                                                 world.box[1] * 1e9 * 0.5,
                                                 world.box[2] * 1e9 * 0.5),
                                  direction=(-math.cos(ang) * 0.3 - 0.7,
                                             math.sin(ang) * 0.2, 0.0))

    def turn_off_effect(self, world):
        """Сброс эффекта при выключении."""
        if self.key == "stirrer":
            world.stir_omega = 0.0
        elif self.key == "electrodes":
            if world.electrodes.get("voltage", 0) == 4.0:
                world.electrodes.update({"voltage": 0.0, "current_A": 0.0})

    # показание для панели
    def readout(self, world) -> str:
        if not self.enabled:
            return "выкл"
        if self.power_w > 0:
            return f"{self.power_w:+g} Вт"
        if self.key == "thermometer":
            return f"T = {world.temperature_K():.1f} K"
        if self.key == "manometer":
            return f"P = {world.pressure_Pa() / 1e3:.1f} кПа"
        if self.key == "phmeter":
            return f"pH = {world.ph():.2f}"
        if self.key == "scales":
            g = world.soa.mass[:world.soa.n].sum() * 1e3
            return f"m = {g:.2e} г"
        if self.key == "spectrometer":
            if not world.photon_log:
                return "нет линий"
            lam = [round(x[0], 1) for x in world.photon_log[-6:]]
            return "λ: " + ", ".join(f"{x}" for x in lam) + " нм"
        if self.key == "vacuum":
            return "откачка…"
        if self.key == "laser":
            return "532 нм"
        if self.key == "electrodes":
            return f"U={world.electrodes['voltage']:.1f} В"
        if self.key == "stirrer":
            return "ω=12 рад/с"
        if self.key == "centrifuge":
            return "3000 об/мин"
        return "вкл"

    # статичная геометрия прибора (в нм, вокруг сосуда)
    def mesh(self, vessel_half: float):
        y = -vessel_half - 1.0
        x = vessel_half * 0.6
        if self.key == "burner_alcohol":
            v, c = _mesh_cylinder((x, y, 0), 2.0, 3.0, (0.75, 0.35, 0.15))
            v2, c2 = _mesh_cone((x, y + 3.0, 0), 0.8, 2.5, (1.0, 0.55, 0.1),
                                0.9 if self.enabled else 0.15)
            return np.vstack([v, v2]), np.vstack([c, c2])
        if self.key == "burner_bunsen":
            v, c = _mesh_cylinder((x, y, 0), 1.2, 4.5, (0.35, 0.35, 0.42))
            v2, c2 = _mesh_cone((x, y + 4.5, 0), 0.7, 3.5, (0.35, 0.6, 1.0),
                                0.9 if self.enabled else 0.15)
            return np.vstack([v, v2]), np.vstack([c, c2])
        if self.key == "furnace":
            v, c = _mesh_box((x, y + 2, 0), (5, 4, 5), (0.5, 0.2, 0.15))
            if self.enabled:
                v2, c2 = _mesh_box((x, y + 1.2, 0), (3, 1, 3), (1.0, 0.5, 0.1), 0.95)
                v, c = np.vstack([v, v2]), np.vstack([c, c2])
            return v, c
        if self.key == "cryostat":
            v, c = _mesh_box((x, y + 2, 0), (5, 4, 5), (0.7, 0.85, 1.0))
            if self.enabled:
                v2, c2 = _mesh_box((x, y + 2, 0), (5, 4, 5), (0.4, 0.7, 1.0), 0.35)
                v, c = np.vstack([v, v2]), np.vstack([c, c2])
            return v, c
        if self.key == "stirrer":
            v, c = _mesh_box((x, y + 1.5, 0), (4, 2, 3), (0.3, 0.3, 0.35))
            v2, c2 = _mesh_rod((x, y + 2.5, 0), (0, -vessel_half + 2, 0), 0.4,
                               (0.25, 0.25, 0.3))
            return np.vstack([v, v2]), np.vstack([c, c2])
        if self.key == "centrifuge":
            v, c = _mesh_cylinder((x, y, 0), 2.5, 5.0, (0.2, 0.5, 0.3))
            v2, c2 = _mesh_cylinder((x, y + 5, 0), 1.6, 1.0, (0.6, 0.6, 0.65))
            return np.vstack([v, v2]), np.vstack([c, c2])
        if self.key == "vacuum":
            v, c = _mesh_cylinder((x, y, 0), 2.0, 4.0, (0.55, 0.55, 0.6))
            v2, c2 = _mesh_rod((x, y + 4, 0), (0, -vessel_half + 1, 0), 0.5,
                               (0.6, 0.6, 0.65))
            return np.vstack([v, v2]), np.vstack([c, c2])
        if self.key == "electrodes":
            v1, c1 = _mesh_rod((-2, -vessel_half - 0.5, 0), (-2, vessel_half * 0.7, 0),
                               0.5, (0.8, 0.2, 0.2))
            v2, c2 = _mesh_rod((2, -vessel_half - 0.5, 0), (2, vessel_half * 0.7, 0),
                               0.5, (0.2, 0.2, 0.9))
            v3, c3 = _mesh_box((-4, -vessel_half - 1, 0), (3, 1.5, 2), (0.4, 0.4, 0.45))
            v4, c4 = _mesh_box((4, -vessel_half - 1, 0), (3, 1.5, 2), (0.4, 0.4, 0.45))
            return np.vstack([v1, v2, v3, v4]), np.vstack([c1, c2, c3, c4])
        if self.key == "laser":
            v, c = _mesh_box((vessel_half * 0.95, 0, 0), (2.5, 2, 2.5), (0.9, 0.1, 0.2))
            v2, c2 = _mesh_cylinder((vessel_half * 0.95, 0.9, 0), 0.4, 1.2,
                                    (0.2, 0.2, 0.25))
            return np.vstack([v, v2]), np.vstack([c, c2])
        if self.key == "thermometer":
            return _mesh_rod((-vessel_half * 0.8, -vessel_half - 1, 0),
                             (-vessel_half * 0.8, vessel_half * 0.6, 0),
                             0.4, (0.9, 0.9, 0.95))
        if self.key == "manometer":
            v, c = _mesh_box((-vessel_half * 0.9, -vessel_half - 1, 2), (3, 2, 2),
                             (0.5, 0.5, 0.55))
            v2, c2 = _mesh_cylinder((-vessel_half * 0.9, -vessel_half - 1, 2), 0.9, 0.5,
                                    (0.85, 0.85, 0.9))
            return np.vstack([v, v2]), np.vstack([c, c2])
        if self.key == "phmeter":
            v, c = _mesh_box((-vessel_half * 0.9, -vessel_half - 1, -2), (2.5, 2.5, 2),
                             (0.5, 0.55, 0.3))
            v2, c2 = _mesh_rod((-vessel_half * 0.9, -vessel_half - 1, -2),
                               (-2, -vessel_half * 0.3, 0), 0.3, (0.3, 0.3, 0.32))
            return np.vstack([v, v2]), np.vstack([c, c2])
        if self.key == "scales":
            return _mesh_box((-vessel_half - 1.5, -vessel_half, 0), (2, 0.8, 5),
                             (0.75, 0.75, 0.8))
        if self.key == "spectrometer":
            v, c = _mesh_box((vessel_half * 0.9, -vessel_half - 1, 0), (2.5, 2.5, 3),
                             (0.25, 0.3, 0.5))
            v2, c2 = _mesh_cone((vessel_half * 0.9, -vessel_half - 1, 0), 0.8, 1.0,
                                (0.2, 0.25, 0.45))
            return np.vstack([v, v2]), np.vstack([c, c2])
        return np.zeros((0, 3), np.float32), np.zeros((0, 4), np.float32)


# ── набор приборов ──────────────────────────────────────────────────────────
def build_instrument_set() -> list:
    return [
        Instrument("burner_alcohol", "Спиртовка", "мягкий нагрев (~30 Вт)", "1", 30.0),
        Instrument("burner_bunsen", "Горелка Бунзена", "сильный нагрев (~250 Вт)", "2", 250.0),
        Instrument("furnace", "Муфельная печь", "прокаливание (~1 кВт)", "3", 1000.0),
        Instrument("cryostat", "Криостат", "охлаждение (−200 Вт)", "4", -200.0),
        Instrument("stirrer", "Мешалка", "перемешивание раствора", "5"),
        Instrument("centrifuge", "Центрифуга", "раскрутка содержимого", "6"),
        Instrument("vacuum", "Вакуумный насос", "откачка газов", "7"),
        Instrument("electrodes", "Электроды", "электролиз, U=4 В", "8"),
        Instrument("laser", "Лазер 532 нм", "зелёный луч, фотоны", "9"),
        Instrument("thermometer", "Термометр", "температура сосуда", "t"),
        Instrument("manometer", "Манометр", "давление в сосуде", "p"),
        Instrument("phmeter", "pH-метр", "кислотность раствора", "h"),
        Instrument("scales", "Весы", "масса содержимого", "w"),
        Instrument("spectrometer", "Спектрометр", "спектр фотонов (журнал)", "s"),
    ]
