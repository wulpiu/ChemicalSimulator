"""Контекст рендера: окно GLFW + wgpu (Vulkan) или offscreen-цель.

Оконный режим: swapchain через canvas (glfw), 60 FPS.
Headless/bench/тесты: рендер в текстуру без окна (readback пикселей).
"""
from __future__ import annotations
import numpy as np
import wgpu


class RenderContext:
    """Единая точка входа в GPU: адаптер, устройство, цель рендера."""

    def __init__(self, width: int = 1280, height: int = 720,
                 title: str = "ChemiSim — химическая лаборатория",
                 headless: bool = False):
        self.headless = headless
        self.adapter = wgpu.gpu.request_adapter(power_preference="high-performance")
        if self.adapter is None:
            self.adapter = wgpu.gpu.request_adapter(power_preference="low-power")
        if self.adapter is None:
            raise RuntimeError("Не найден GPU-адаптер (Vulkan/GTX)")
        self.device = self.adapter.request_device()
        self.width, self.height = width, height
        self.canvas = None
        self._offscreen_tex = None
        self._depth = None
        self.format = "bgra8unorm-srgb"
        if headless:
            self._init_offscreen()
        else:
            self._init_window(title)

    # ── окно ────────────────────────────────────────────────────────────────
    def _init_window(self, title: str):
        from wgpu.gui.auto import WgpuCanvas
        self.canvas = WgpuCanvas(title=title, size=(self.width, self.height),
                                 max_fps=60)
        self._ctx = self.canvas.get_context()
        fmt = self._ctx.get_preferred_format(self.adapter)
        self.format = fmt or "bgra8unorm-srgb"
        self._ctx.configure(device=self.device, format=self.format)
        self._depth = self._make_depth()

    def _init_offscreen(self):
        self._offscreen_tex = self.device.create_texture(
            size=(self.width, self.height, 1),
            format="bgra8unorm-srgb",
            usage=wgpu.TextureUsage.RENDER_ATTACHMENT | wgpu.TextureUsage.COPY_SRC,
            label="offscreen")
        self._depth = self._make_depth()

    def _make_depth(self):
        return self.device.create_texture(
            size=(self.width, self.height, 1),
            format=wgpu.TextureFormat.depth24plus,
            usage=wgpu.TextureUsage.RENDER_ATTACHMENT,
            label="depth")

    def resize(self, w: int, h: int):
        w, h = int(w), int(h)
        if w <= 0 or h <= 0 or (w, h) == (self.width, self.height):
            return
        self.width, self.height = w, h
        self._depth = self._make_depth()
        if self.headless:
            self._offscreen_tex = self.device.create_texture(
                size=(w, h, 1), format=self.format,
                usage=wgpu.TextureUsage.RENDER_ATTACHMENT | wgpu.TextureUsage.COPY_SRC)

    # ── кадр ────────────────────────────────────────────────────────────────
    @property
    def target_view(self):
        """Текущая цветовая цель (swapchain-текстура или offscreen)."""
        if self.headless:
            return self._offscreen_tex.create_view()
        return self._ctx.get_current_texture().create_view()

    @property
    def depth_view(self):
        return self._depth.create_view()

    def present(self):
        if not self.headless:
            self._ctx.present()

    def readback_rgba(self) -> np.ndarray:
        """Чтение пикселей (headless: для тестов/бенчмарка)."""
        assert self.headless
        bpp = 4
        buf = self.device.create_buffer(
            size=self.width * self.height * bpp,
            usage=wgpu.BufferUsage.COPY_DST | wgpu.BufferUsage.MAP_READ)
        enc = self.device.create_command_encoder()
        enc.copy_texture_to_buffer(
            {"texture": self._offscreen_tex, "mip_level": 0, "origin": (0, 0, 0)},
            {"buffer": buf, "offset": 0,
             "bytes_per_row": self.width * bpp, "rows_per_image": self.height},
            (self.width, self.height, 1))
        self.device.queue.submit([enc.finish()])
        buf.map("read")
        data = buf.read_mapped()          # wgpu 0.18: map() → None, данные тут
        arr = np.frombuffer(data, dtype=np.uint8).reshape(self.height, self.width, bpp)
        buf.unmap()
        return arr

    @property
    def backend_name(self) -> str:
        info = self.device.adapter.info
        backend = info.get("backend_type") or info.get("adapter_type") or "?"
        name = info.get("device") or info.get("name") or "GPU"
        return f"{backend} · {name}"

    def close(self):
        if self.canvas is not None:
            self.canvas.close()
        self._offscreen_tex = None
