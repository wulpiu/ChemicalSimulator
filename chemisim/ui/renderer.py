"""Сценарный рендерер: GPU instancing через wgpu/Vulkan.

- АТОМЫ/ИОНЫ/ФОТОНЫ/КВАРКИ — billboard-сферы: ОДИН draw call на все
  (instance_count = N; сотни тысяч частиц без нагрузки на CPU).
- СВЯЗИ и оболочки Бора — line-list (один draw call).
- ПОСУДА/ПРИБОРЫ — статичные меши (треугольники, alpha-blend для стекла).
- HUD — текстовый атлас (квады).
- ПИКИНГ — CPU-рейкаст по сферам (numpy, точный).
"""
from __future__ import annotations
import math
import numpy as np
import wgpu

from . import shaders as S
from .atlas import TextAtlas
from .camera import OrbitCamera, _look_at
from ..elements import ELEMENTS, Z_TO_SYM
from ..engine.lods import Mode

# ── цвета ───────────────────────────────────────────────────────────────────
def _hex_rgb(h: str) -> tuple:
    h = h.lstrip("#")
    return (int(h[0:2], 16) / 255, int(h[2:4], 16) / 255, int(h[4:6], 16) / 255)


BOND_COLOR = (0.85, 0.85, 0.9)
SHELL_COLOR = (0.5, 0.8, 1.0)
ION_GLOW = {"H": (1.0, 0.3, 0.3), "O": (0.3, 0.5, 1.0), "Cl": (0.4, 0.9, 0.4),
            "Na": (1.0, 0.8, 0.3), "Ag": (0.8, 0.8, 0.9), "Cu": (0.8, 0.5, 0.3),
            "Ca": (0.5, 0.8, 0.6), "Mg": (0.6, 0.9, 0.5), "Fe": (0.7, 0.4, 0.3),
            "Al": (0.6, 0.7, 0.8), "K": (0.7, 0.5, 0.8)}

QUARK_COLORS = {"u": (0.9, 0.3, 0.2), "d": (0.3, 0.5, 0.95),
                "s": (0.3, 0.8, 0.4), "c": (0.5, 0.7, 0.9),
                "b": (0.6, 0.4, 0.9), "t": (0.9, 0.6, 0.2)}
COLOR_CHARGE = {"R": (0.95, 0.25, 0.25), "G": (0.25, 0.9, 0.35), "B": (0.3, 0.45, 0.95)}

QUAD_CORNERS = np.array([[-1, -1], [1, -1], [-1, 1], [1, 1]], dtype=np.float32)

# таблицы CPK-цветов/радиусов по Z (векторизация инстансов без цикла по атомам)
_MAXZ = max(ELEMENTS)
_ELEM_COLORS = np.zeros((_MAXZ + 1, 3), np.float32)
_ELEM_RADII = np.full(_MAXZ + 1, 0.12, np.float32)
for _z, _el in ELEMENTS.items():
    _ELEM_COLORS[_z] = _hex_rgb(_el.color)
    _ELEM_RADII[_z] = (_el.r_cov_pm or 120) * 1e-3
_ION_GLOW_Z = {z: ION_GLOW[el.symbol]
               for z, el in ELEMENTS.items() if el.symbol in ION_GLOW}


def wavelength_rgb(lam_nm: float) -> tuple:
    """Грубое приближение видимого спектра → RGB."""
    lam = min(max(lam_nm, 380), 780)
    if lam < 440:
        r, g, b = -(lam - 440) / 60, 0.0, 1.0
    elif lam < 490:
        r, g, b = 0.0, (lam - 440) / 50, 1.0
    elif lam < 510:
        r, g, b = 0.0, 1.0, -(lam - 510) / 20
    elif lam < 580:
        r, g, b = (lam - 510) / 70, 1.0, 0.0
    elif lam < 645:
        r, g, b = 1.0, -(lam - 645) / 65, 0.0
    else:
        r, g, b = 1.0, 0.0, 0.0
    f = 1.0 if lam < 420 else 1.0 - 0.4 * (lam - 420) / 360
    return (r * f, g * f, b * f)


class SceneRenderer:
    """GPU-конвейеры и отрисовка одного кадра."""

    def __init__(self, ctx):
        self.ctx = ctx
        self.device = ctx.device
        self.atlas = TextAtlas(self.device)
        self._make_pipelines()
        self._make_static_buffers()

    # ── конвейеры ───────────────────────────────────────────────────────────
    def _pipeline(self, vs, fs, layouts, topology="triangle-list",
                  blend=False, depth=True):
        fmt = self.ctx.format
        topo = {"triangle-list": wgpu.PrimitiveTopology.triangle_list,
                "line-list": wgpu.PrimitiveTopology.line_list,
                "line-strip": wgpu.PrimitiveTopology.line_strip}[topology]
        frag = {"module": self.device.create_shader_module(code=fs),
                "entry_point": "fs_main"}
        if blend:
            frag["targets"] = [{"format": fmt, "blend": {
                "color": {"src_factor": wgpu.BlendFactor.src_alpha,
                          "dst_factor": wgpu.BlendFactor.one_minus_src_alpha,
                          "operation": wgpu.BlendOperation.add},
                "alpha": {"src_factor": wgpu.BlendFactor.one,
                          "dst_factor": wgpu.BlendFactor.one_minus_src_alpha,
                          "operation": wgpu.BlendOperation.add}}}]
        else:
            frag["targets"] = [{"format": fmt}]
        ds = None
        if depth:
            ds = {"format": wgpu.TextureFormat.depth24plus,
                  "depth_write_enabled": True,
                  "depth_compare": wgpu.CompareFunction.less}
        return self.device.create_render_pipeline(
            layout="auto",
            vertex={"module": self.device.create_shader_module(code=vs),
                    "entry_point": "vs_main", "buffers": layouts},
            primitive={"topology": topo},
            fragment=frag, depth_stencil=ds,
            multisample={"count": 1, "mask": 0xFFFFFFFF, "alpha_to_coverage_enabled": False})

    def _make_pipelines(self):
        # сферы: 1 статический квад + инстанс-данные (pos, r, color, emissive)
        self.pl_sphere = self._pipeline(S.SPHERE_VS, S.SPHERE_FS, [
            {"array_stride": 8, "step_mode": wgpu.VertexStepMode.vertex,
             "attributes": [{"format": "float32x2", "offset": 0, "shader_location": 0}]},
            {"array_stride": 32, "step_mode": wgpu.VertexStepMode.instance,
             "attributes": [
                 {"format": "float32x4", "offset": 0, "shader_location": 1},
                 {"format": "float32x4", "offset": 16, "shader_location": 2}]},
        ], depth=True)
        # линии (связи, оболочки)
        self.pl_line = self._pipeline(S.LINE_VS, S.LINE_FS, [
            {"array_stride": 28, "step_mode": wgpu.VertexStepMode.vertex,
             "attributes": [
                 {"format": "float32x3", "offset": 0, "shader_location": 0},
                 {"format": "float32x4", "offset": 12, "shader_location": 1}]},
        ], topology="line-list", depth=True)
        # меши (посуда/приборы)
        self.pl_mesh = self._pipeline(S.MESH_VS, S.MESH_FS, [
            {"array_stride": 28, "step_mode": wgpu.VertexStepMode.vertex,
             "attributes": [
                 {"format": "float32x3", "offset": 0, "shader_location": 0},
                 {"format": "float32x4", "offset": 12, "shader_location": 1}]},
        ], depth=True)
        self.pl_mesh_alpha = self._pipeline(S.MESH_VS, S.MESH_FS, [
            {"array_stride": 28, "step_mode": wgpu.VertexStepMode.vertex,
             "attributes": [
                 {"format": "float32x3", "offset": 0, "shader_location": 0},
                 {"format": "float32x4", "offset": 12, "shader_location": 1}]},
        ], blend=True, depth=True)
        # HUD-квады
        self.pl_quad = self._pipeline(S.QUAD_VS, S.QUAD_FS, [
            {"array_stride": 32, "step_mode": wgpu.VertexStepMode.vertex,
             "attributes": [
                 {"format": "float32x2", "offset": 0, "shader_location": 0},
                 {"format": "float32x2", "offset": 8, "shader_location": 1},
                 {"format": "float32x4", "offset": 16, "shader_location": 2}]},
        ], blend=True, depth=False)
        self.bind_quad = self.device.create_bind_group(
            layout=self.pl_quad.get_bind_group_layout(0), entries=[
                {"binding": 0, "resource": self.atlas.tex.create_view()},
                {"binding": 1, "resource": self.atlas.sampler}])

    def _make_static_buffers(self):
        # квад для сфер
        quad = np.array([[-1, -1], [1, -1], [-1, 1],
                         [-1, 1], [1, -1], [1, 1]], dtype=np.float32)
        self.buf_quad = self.device.create_buffer_with_data(
            data=quad.tobytes(), usage=wgpu.BufferUsage.VERTEX)
        self.n_quad = 6
        # камера
        self.buf_cam = self.device.create_buffer(
            size=144, usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST)
        self._cam_bg = {}
        for pl in (self.pl_sphere, self.pl_line, self.pl_mesh, self.pl_mesh_alpha):
            self._cam_bg[pl] = self.device.create_bind_group(
                layout=pl.get_bind_group_layout(0), entries=[
                    {"binding": 0, "resource":
                        {"buffer": self.buf_cam, "offset": 0, "size": 144}}])
        # динамические (перезаписываются каждый кадр)
        self.buf_inst = self.device.create_buffer(
            size=1 << 22, usage=wgpu.BufferUsage.VERTEX | wgpu.BufferUsage.COPY_DST)
        self.buf_lines = self.device.create_buffer(
            size=1 << 22, usage=wgpu.BufferUsage.VERTEX | wgpu.BufferUsage.COPY_DST)
        self.buf_quads = self.device.create_buffer(
            size=1 << 20, usage=wgpu.BufferUsage.VERTEX | wgpu.BufferUsage.COPY_DST)
        # статичные меши приборов — заполняются в set_lab_scene
        self.buf_mesh_op = None
        self.buf_mesh_alpha = None
        self.n_mesh_op = 0
        self.n_mesh_alpha = 0

    # ── меши приборов ───────────────────────────────────────────────────────
    def set_lab_scene(self, instruments, vessel_half_nm: float):
        v_op, c_op, v_al, c_al = [], [], [], []
        for ins in instruments:
            v, c = ins.mesh(vessel_half_nm)
            if len(v) == 0:
                continue
            sel_op = c[:, 3] >= 0.99
            sel_al = ~sel_op
            if sel_op.any():
                v_op.append(np.hstack([v[sel_op], c[sel_op]]).astype(np.float32))
            if sel_al.any():
                v_al.append(np.hstack([v[sel_al], c[sel_al]]).astype(np.float32))

        def upload(parts):
            if not parts:
                return None, 0
            arr = np.vstack(parts)
            buf = self.device.create_buffer_with_data(
                data=arr.tobytes(), usage=wgpu.BufferUsage.VERTEX)
            return buf, len(arr)

        self.buf_mesh_op, self.n_mesh_op = upload(v_op)
        self.buf_mesh_alpha, self.n_mesh_alpha = upload(v_al)

    # ── сборка инстансов ────────────────────────────────────────────────────
    def build_instances(self, world, lod, cam) -> tuple:
        """(inst_array (N,8) f32, line_array (M,7) f32).

        ATOMIC/MESO — ПОЛНОСТЬЮ ВЕКТОРИЗОВАНО (numpy-таблицы цветов/радиусов,
        без Python-цикла по атомам): 100k атомов собираются за микросекунды.
        QUANTUM — единичные кварки/нуклоны/оболочки (списками)."""
        n = world.soa.n
        mode = lod.mode
        center = world.box * 1e9 / 2
        inst_parts = []
        line_parts = []
        if mode in (Mode.ATOMIC, Mode.MESO):
            pos_nm = world.soa.pos[:n] * 1e9 - center
            charges = world.soa.charge[:n]
            kinds = world.soa.kind[:n]
            elem = np.clip(world.soa.elem[:n].astype(np.int64), 0, _MAXZ)
            col = _ELEM_COLORS[elem].astype(np.float32)
            r_nm = np.maximum(_ELEM_RADII[elem], 0.05)
            emiss = np.zeros(n, np.float32)
            ion_mask = np.abs(charges) > 1e-9
            if ion_mask.any():
                for z, rgb in _ION_GLOW_Z.items():
                    m = ion_mask & (elem == z)
                    if m.any():
                        col[m] = rgb
                        r_nm[m] = np.maximum(r_nm[m] * 0.7, 0.05)
                        emiss[m] = 0.35
            emask = kinds == 2                      # свободные электроны
            if emask.any():
                col[emask] = (0.5, 0.9, 1.0)
                r_nm[emask] = 0.03
                emiss[emask] = 0.8
            inst = np.empty((n, 8), np.float32)
            inst[:, 0:3] = pos_nm
            inst[:, 3] = r_nm
            inst[:, 4:7] = col
            inst[:, 7] = emiss
            inst_parts.append(inst)
            # связи — векторно
            if len(world.bond_ij):
                a = pos_nm[world.bond_ij[:, 0]]
                b = pos_nm[world.bond_ij[:, 1]]
                lab = np.empty((2 * len(a), 7), np.float32)
                lab[0::2, 0:3] = a
                lab[1::2, 0:3] = b
                lab[:, 3:7] = (*BOND_COLOR, 1.0)
                line_parts.append(lab)
            # рамка сосуда (12 рёбер)
            bx, by, bz = world.box * 1e9 / 2
            corners = np.array([(-bx, -by, -bz), (bx, -by, -bz), (bx, -by, bz),
                                (-bx, -by, bz), (-bx, by, -bz), (bx, by, -bz),
                                (bx, by, bz), (-bx, by, bz)], np.float32)
            edges = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7),
                     (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]
            fr = np.empty((24, 7), np.float32)
            for k, (p, q) in enumerate(edges):
                fr[2 * k, 0:3] = corners[p]
                fr[2 * k + 1, 0:3] = corners[q]
            fr[:, 3:7] = (0.35, 0.4, 0.5, 0.6)
            line_parts.append(fr)
            # фотоны мира (макромасштаб) — объектов немного
            if world.photons:
                ph_arr = np.empty((len(world.photons), 8), np.float32)
                for k, ph in enumerate(world.photons):
                    rgb = wavelength_rgb(ph.wavelength_nm)
                    p = np.array(ph.pos) * 1e9 - center
                    ph_arr[k] = [*p, 0.15, *rgb, 1.0]
                inst_parts.append(ph_arr)
        else:   # QUANTUM: кварки, нуклоны, оболочки Бора
            scope = lod.scope
            inst, lines = [], []
            if scope is not None:
                base = world.soa.pos[scope.target_index] * 1e9 - center \
                    if scope.target_index is not None else np.zeros(3)
                # электронные оболочки (боровские круги)
                for sh in scope.shells:
                    r_nm = sh["r_m"] * 1e9
                    ang = sh["angle"]
                    prev = None
                    for k in range(41):
                        a = ang + 2 * math.pi * k / 40
                        p = base + np.array([math.cos(a), math.sin(a) * 0.3, 0.0]) * r_nm
                        if prev is not None:
                            lines.append([*prev, *SHELL_COLOR, 1.0])
                            lines.append([*p, *SHELL_COLOR, 1.0])
                        prev = p
                # нуклоны: бледные сферы на границе ядра
                r_nuc = 1.2 * scope.A ** (1 / 3) * 1e-6
                for ni, c in scope.nuc_pos.items():
                    nuc = scope.nucleons[ni]
                    col = (0.85, 0.4, 0.35) if nuc.__class__.__name__ == "Proton" \
                        else (0.55, 0.55, 0.6)
                    inst.append([*(base + c * 1e9), r_nuc * 0.9, *col, 0.15])
                # кварки
                for q in scope.quarks:
                    qn = q.qn()
                    flav = qn.get("flavor", "u")
                    col = QUARK_COLORS.get(flav, (0.9, 0.9, 0.9))
                    ci = qn.get("color")
                    if ci in COLOR_CHARGE:
                        col = tuple(0.5 * np.array(col) + 0.5 * np.array(COLOR_CHARGE[ci]))
                    inst.append([*(base + np.array(q.pos) * 1e9), 0.4e-6, *col, 0.9])
                # фотоны переходов (квантовый режим)
                for ph in getattr(scope, "photons", []):
                    rgb = wavelength_rgb(ph.wavelength_nm)
                    inst.append([*base, 0.5e-6, *rgb, 1.0])
            if inst:
                inst_parts.append(np.array(inst, np.float32).reshape(-1, 8))
            if lines:
                line_parts.append(np.array(lines, np.float32).reshape(-1, 7))
        inst_arr = np.vstack(inst_parts) if inst_parts else np.zeros((0, 8), np.float32)
        line_arr = np.vstack(line_parts) if line_parts else np.zeros((0, 7), np.float32)
        return inst_arr, line_arr

    # ── кадр ────────────────────────────────────────────────────────────────
    def draw(self, world, lod, cam: OrbitCamera, hud_lines=None, status="",
             passport=None, panel=None, pick_xy=None):
        dev, ctx = self.device, self.ctx
        aspect = ctx.width / max(1, ctx.height)
        # камера: мир GPU в нм с ЦЕНТРОМ СОСУДА В НУЛЕ — view из
        # центрированных eye/target (вершины сдвинуты на box/2 в build_instances)
        half = world.box * 1e9 / 2
        eye_c = cam.eye_nm - half
        tgt_c = cam.target - half
        view = _look_at(eye_c, tgt_c).astype(np.float32)
        proj = cam.proj(aspect)
        cam_data = np.zeros(36, dtype=np.float32)
        cam_data[0:16] = view.T.ravel()
        cam_data[16:32] = proj.T.ravel()
        eye = eye_c
        cam_data[32:35] = eye.astype(np.float32)
        dev.queue.write_buffer(self.buf_cam, 0, cam_data.tobytes())

        inst, lines = self.build_instances(world, lod, cam)
        if len(inst):
            dev.queue.write_buffer(self.buf_inst, 0, inst.tobytes())
        if len(lines):
            dev.queue.write_buffer(self.buf_lines, 0, lines.tobytes())

        # HUD-квады
        qv, qi = [], []
        if status:
            self.atlas.draw_text(0.008, 0.972, status, (0.2, 0.95, 0.4, 1.0),
                                 screen_w=ctx.width, screen_h=ctx.height,
                                 out_verts=qv, out_idx=qi)
        if panel:
            y = 0.90
            for row in panel:
                self.atlas.draw_text(0.008, y, row, (0.9, 0.9, 0.95, 1.0),
                                     screen_w=ctx.width, screen_h=ctx.height,
                                     out_verts=qv, out_idx=qi)
                y -= 0.030
        if passport:
            y = 0.94
            for row in passport:          # выравнивание вправо
                w = len(row) * self.atlas.font_size / ctx.width
                self.atlas.draw_text(0.995 - w, y, row, (1.0, 0.85, 0.4, 1.0),
                                     screen_w=ctx.width, screen_h=ctx.height,
                                     out_verts=qv, out_idx=qi)
                y -= 0.030
        if hud_lines:
            y = 0.30
            for row in hud_lines:
                self.atlas.draw_text(0.008, y, row, (0.75, 0.8, 0.9, 1.0),
                                     screen_w=ctx.width, screen_h=ctx.height,
                                     out_verts=qv, out_idx=qi)
                y -= 0.028
        quads = np.array(qv, dtype=np.float32) if qv else np.zeros((0, 8), np.float32)
        if len(quads):
            dev.queue.write_buffer(self.buf_quads, 0, quads.tobytes())

        enc = dev.create_command_encoder()
        color_view = ctx.target_view
        pass3d = enc.begin_render_pass(
            color_attachments=[{"view": color_view, "load_op": "clear",
                                "store_op": "store",
                                "clear_value": (0.015, 0.02, 0.035, 1)}],
            depth_stencil_attachment={"view": ctx.depth_view,
                                      "depth_clear_value": 1.0,
                                      "depth_load_op": "clear",
                                      "depth_store_op": "store",
                                      "stencil_load_op": "clear",
                                      "stencil_store_op": "store"})
        # 1. меши (непрозрачные)
        if self.buf_mesh_op is not None:
            pass3d.set_pipeline(self.pl_mesh)
            pass3d.set_bind_group(0, self._cam_bg[self.pl_mesh], [], 0, 0)
            pass3d.set_vertex_buffer(0, self.buf_mesh_op)
            pass3d.draw(self.n_mesh_op, 1)
        # 2. линии (связи/оболочки/рамка)
        if len(lines):
            pass3d.set_pipeline(self.pl_line)
            pass3d.set_bind_group(0, self._cam_bg[self.pl_line], [], 0, 0)
            pass3d.set_vertex_buffer(0, self.buf_lines)
            pass3d.draw(len(lines), 1)
        # 3. сферы — ОДИН draw call с GPU instancing
        if len(inst):
            pass3d.set_pipeline(self.pl_sphere)
            pass3d.set_bind_group(0, self._cam_bg[self.pl_sphere], [], 0, 0)
            pass3d.set_vertex_buffer(0, self.buf_quad)
            pass3d.set_vertex_buffer(1, self.buf_inst)
            pass3d.draw(self.n_quad, len(inst))
        # 4. стекло (alpha)
        if self.buf_mesh_alpha is not None:
            pass3d.set_pipeline(self.pl_mesh_alpha)
            pass3d.set_bind_group(0, self._cam_bg[self.pl_mesh_alpha], [], 0, 0)
            pass3d.set_vertex_buffer(0, self.buf_mesh_alpha)
            pass3d.draw(self.n_mesh_alpha, 1)
        pass3d.end()

        # HUD
        pass2d = enc.begin_render_pass(
            color_attachments=[{"view": color_view, "load_op": "load",
                                "store_op": "store"}])
        if len(quads):
            pass2d.set_pipeline(self.pl_quad)
            pass2d.set_bind_group(0, self.bind_quad, [], 0, 0)
            pass2d.set_vertex_buffer(0, self.buf_quads)
            pass2d.draw(len(quads), 1)
        pass2d.end()

        dev.queue.submit([enc.finish()])
        ctx.present()

    # ── пикинг (CPU-рейкаст, точный) ────────────────────────────────────────
    def pick(self, world, lod, cam, px, py, width, height):
        """Возвращает (kind, index) — атом/кварк/фотон под курсором."""
        origin, d = cam.ray_from_pixel(px, py, width, height)
        origin = origin - world.box * 1e9 / 2
        best, best_t = None, 1e18
        n = world.soa.n
        if lod.mode in (Mode.ATOMIC, Mode.MESO) and n:
            pos = world.soa.pos[:n] * 1e9 - world.box * 1e9 / 2
            radii = np.array([max((ELEMENTS[int(world.soa.elem[k])].r_cov_pm
                                   if 0 < int(world.soa.elem[k]) < 119 else 120) * 1e-3, 0.08)
                              for k in range(n)])
            oc = pos - origin
            t = oc @ d
            perp2 = np.einsum("ij,ij->i", oc, oc) - t * t
            hit = (t > 0) & (perp2 < radii ** 2)
            if hit.any():
                tt = t[hit]
                k = int(np.nonzero(hit)[0][np.argmin(tt)])
                best, best_t = ("atom", k), tt.min()
        elif lod.mode == Mode.QUANTUM and lod.scope is not None:
            scope = lod.scope
            base = world.soa.pos[scope.target_index] * 1e9 - world.box * 1e9 / 2
            for qi, q in enumerate(scope.quarks):
                p = base + np.array(q.pos) * 1e9
                oc = p - origin
                t = float(oc @ d)
                if 0 < t < best_t and np.linalg.norm(oc - t * d) < 0.6e-6:
                    best, best_t = ("quark", qi), t
        return best, best_t
