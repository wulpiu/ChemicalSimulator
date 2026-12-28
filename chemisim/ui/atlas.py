"""Текстовый атлас: Pillow-растеризация глифов (DejaVu, кириллица) →
одна GPU-текстура; draw_text возвращает экранные квады для QUAD-конвейера.
"""
from __future__ import annotations
import numpy as np
import wgpu
from PIL import Image, ImageDraw, ImageFont

_FONT_PATHS = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
]


class TextAtlas:
    """Моноширинный атлас глифов; квады — в экранных координатах [0..1]²
    (y снизу вверх, как в NDC)."""

    def __init__(self, device, font_size: int = 20, atlas_size: int = 512):
        self.device = device
        self.font_size = font_size
        self.atlas_size = atlas_size
        self.font = None
        for path in _FONT_PATHS:
            try:
                self.font = ImageFont.truetype(path, font_size)
                break
            except OSError:
                continue
        if self.font is None:
            self.font = ImageFont.load_default()
        self.chars = (" !\"#$%&'()*+,-./0123456789:;<=>?@"
                      "ABCDEFGHIJKLMNOPQRSTUVWXYZ[\\]^_`abcdefghijklmnopqrstuvwxyz{|}~"
                      "АБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯабвгдеёжзийклмнопрстуфхцчшщъыьэюя"
                      "→←↑↓·°±≈≤≥×÷αβγνλσΔΔ−⁻⁺²³ᵀ½Σπħω")
        self._build()

    # ── растеризация ────────────────────────────────────────────────────────
    def _build(self):
        # сетка: сколько глифов помещается
        size = self.font_size
        pad = 2
        cell = size + 2 * pad
        cols = max(1, self.atlas_size // cell)
        rows = max(1, (len(self.chars) + cols - 1) // cols)
        img = Image.new("L", (cols * cell, rows * cell), 0)
        dr = ImageDraw.Draw(img)
        self.glyphs = {}
        for k, ch in enumerate(self.chars):
            cx = (k % cols) * cell
            cy = (k // cols) * cell
            dr.text((cx + pad, cy + pad), ch, fill=255, font=self.font)
            self.glyphs[ch] = (cx / img.width, cy / img.height,
                               size / img.width, size / img.height)
        data = np.asarray(img).astype(np.float32) / 255.0
        self.tex = self.device.create_texture(
            size=(img.width, img.height, 1), format="r8unorm",
            usage=wgpu.TextureUsage.TEXTURE_BINDING | wgpu.TextureUsage.COPY_DST,
            label="font-atlas")
        self.device.queue.write_texture(
            {"texture": self.tex, "mip_level": 0, "origin": (0, 0, 0)},
            data.tobytes(), {"bytes_per_row": img.width, "rows_per_image": img.height},
            (img.width, img.height, 1))
        self.sampler = self.device.create_sampler(mag_filter="linear",
                                                  min_filter="linear")
        self.cols, self.rows = cols, rows

    # ── квады ───────────────────────────────────────────────────────────────
    def text_size(self, text: str, scale: float = 1.0) -> tuple[float, float]:
        """Размер строки в экранных координатах (доля экрана)."""
        return (len(text) * self.font_size * scale, self.font_size * scale)

    def draw_text(self, x: float, y: float, text: str, color=(1, 1, 1, 1),
                  scale: float = 1.0, screen_w: int = 1280, screen_h: int = 720,
                  out_verts=None, out_idx=None):
        """Квады для строки, начиная с (x, y) — левый НИЖНИЙ угол в [0..1]².

        Возвращает (vertices, indices) или дописывает в out_verts/out_idx.
        vertices: x, y, u, v, r, g, b, a (float32, 8 компонент).
        """
        if out_verts is None:
            out_verts = []
        if out_idx is None:
            out_idx = []
        cw = self.font_size / screen_w          # ширина глифа в долях экрана
        ch_h = self.font_size / screen_h
        u0 = x
        base = len(out_verts)
        for ch in text:
            if ch not in self.glyphs:
                u0 += cw * scale
                continue
            gu, gv, gw, gh = self.glyphs[ch]
            w, h = cw * scale, ch_h * scale
            # два треугольника
            out_verts += [u0, y, gu, gv + gh, *color,
                          u0 + w, y, gu + gw, gv + gh, *color,
                          u0, y + h, gu, gv, *color,
                          u0 + w, y + h, gu + gw, gv, *color]
            out_idx += [base, base + 1, base + 2,
                        base + 2, base + 1, base + 3]
            base += 4
            u0 += cw * scale
        return out_verts, out_idx
