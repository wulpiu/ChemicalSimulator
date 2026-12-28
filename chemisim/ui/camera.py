"""Орбитальная камера с многоуровневым зумом (Макро ↔ Атомный ↔ Субатомный).

Перспективная проекция; zoom_scale (нм на экранный пиксель) считается из
расстояния до цели — по нему LODManager выбирает режим детализации.
"""
from __future__ import annotations
import math
import numpy as np


def _persp(fovy_rad: float, aspect: float, near: float, far: float) -> np.ndarray:
    f = 1.0 / math.tan(fovy_rad / 2)
    m = np.zeros((4, 4), dtype=np.float32)
    m[0, 0] = f / aspect
    m[1, 1] = f
    m[2, 2] = (far + near) / (near - far)
    m[2, 3] = (2 * far * near) / (near - far)
    m[3, 2] = -1.0
    return m


def _look_at(eye: np.ndarray, target: np.ndarray, up=(0, 1, 0)) -> np.ndarray:
    fwd = target - eye
    fwd = fwd / np.linalg.norm(fwd)
    right = np.cross(fwd, np.array(up, dtype=float))
    right = right / (np.linalg.norm(right) + 1e-30)
    up2 = np.cross(right, fwd)
    m = np.eye(4, dtype=np.float32)
    m[0, :3] = right
    m[1, :3] = up2
    m[2, :3] = -fwd
    m[0, 3] = -np.dot(right, eye)
    m[1, 3] = -np.dot(up2, eye)
    m[2, 3] = np.dot(fwd, eye)
    return m


class OrbitCamera:
    """Орбита вокруг цели; масштаб задаёт LOD-режим."""

    def __init__(self, target_nm=(10, 10, 10), dist_nm: float = 30.0,
                 fov_deg: float = 45.0, near_frac: float = 1e-3):
        self.target = np.array(target_nm, dtype=np.float64)
        self.dist_nm = float(dist_nm)
        self.yaw = 0.6
        self.pitch = 0.35
        self.fov_deg = fov_deg
        self.near_frac = near_frac   # near = dist·frac (многомасштабность)
        self.far_frac = 100.0        # far  = dist·100
        self._eye = None
        self._update_eye()

    def _update_eye(self):
        cp, sp = math.cos(self.pitch), math.sin(self.pitch)
        cy, sy = math.cos(self.yaw), math.sin(self.yaw)
        d = np.array([cp * cy, sp, cp * sy], dtype=np.float64)
        self._eye = self.target + d * self.dist_nm
        return self._eye

    @property
    def eye_nm(self) -> np.ndarray:
        return self._eye

    def orbit(self, dx: float, dy: float):
        self.yaw -= dx * 0.01
        self.pitch = min(1.5, max(-1.5, self.pitch + dy * 0.01))
        self._update_eye()

    def pan(self, dx: float, dy: float):
        fwd = self.target - self._eye
        fwd /= np.linalg.norm(fwd) + 1e-30
        right = np.cross(fwd, np.array([0.0, 1.0, 0.0]))
        right /= np.linalg.norm(right) + 1e-30
        up = np.cross(right, fwd)
        s = self.dist_nm * 0.002
        self.target = self.target - right * dx * s + up * dy * s
        self._update_eye()

    def zoom(self, factor: float):
        """factor < 1 — приближение (уменьшение dist)."""
        self.dist_nm = float(np.clip(self.dist_nm * factor, 1e-8, 1e9))
        self._update_eye()

    # ── матрицы (единицы: нанометры) ────────────────────────────────────────
    def view(self) -> np.ndarray:
        return _look_at(self._eye, self.target).astype(np.float32)

    def proj(self, aspect: float) -> np.ndarray:
        near = max(self.dist_nm * self.near_frac, 1e-7)
        far = max(self.dist_nm * self.far_frac, near * 10)
        return _persp(math.radians(self.fov_deg), aspect, near, far)

    @property
    def zoom_scale_nm_per_px(self) -> float:
        """Размер мира (нм), приходящийся на пиксель экрана у цели."""
        return 2.0 * self.dist_nm * math.tan(math.radians(self.fov_deg) / 2) / 720.0

    # ── луч для пикинга ─────────────────────────────────────────────────────
    def ray_from_pixel(self, px: float, py: float, width: int, height: int):
        """Мировой луч (origin, dir) в нм из пикселя экрана."""
        aspect = width / max(1, height)
        t = math.tan(math.radians(self.fov_deg) / 2)
        x = (2.0 * px / width - 1.0) * t * aspect
        y = (1.0 - 2.0 * py / height) * t
        fwd = self.target - self._eye
        fwd = fwd / np.linalg.norm(fwd)
        right = np.cross(fwd, np.array([0.0, 1.0, 0.0]))
        right = right / (np.linalg.norm(right) + 1e-30)
        up = np.cross(right, fwd)
        d = fwd + right * x + up * y
        return self._eye.copy(), d / np.linalg.norm(d)
