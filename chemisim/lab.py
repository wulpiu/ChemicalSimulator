"""Химическая лаборатория ChemiSim: точка входа (python -m chemisim.lab).

Режимы:
  (по умолчанию) — окно GLFW + Vulkan (wgpu), физика в отдельном потоке
  --headless     — offscreen-рендер N кадров (для CI/проверок), без окна
  --bench        — бенчмарк: 100k атомов, FPS/память/число draw calls
  --demo         — демо-сцена (гремучая смесь, NaCl-электролиз, ГЦК Ar)
"""
from __future__ import annotations
import argparse
import resource
import sys
import time

import numpy as np


def main(argv=None):
    ap = argparse.ArgumentParser(description="ChemiSim — химическая лаборатория")
    ap.add_argument("--headless", action="store_true",
                    help="offscreen-рендер без окна")
    ap.add_argument("--frames", type=int, default=120,
                    help="число кадров в headless-режиме")
    ap.add_argument("--bench", action="store_true",
                    help="бенчмарк: FPS на 100k атомов (offscreen)")
    ap.add_argument("--demo", action="store_true",
                    help="демо-сцена при старте")
    ap.add_argument("--no-demo", action="store_true",
                    help="пустой сосуд с водой")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    args = ap.parse_args(argv)

    if args.bench:
        return _bench(args.width, args.height)

    from .ui.lab import LabApp
    app = LabApp(headless=args.headless, width=args.width, height=args.height,
                 demo=not args.no_demo)
    app.run(frames=args.frames if args.headless else None)
    return 0


def _bench(width: int, height: int) -> int:
    """Бенчмарк: залить 100 000 атомов, измерить FPS/память/структуру кадра."""
    from .engine.world import World
    from .ui.context import RenderContext
    from .ui.renderer import SceneRenderer
    from .ui.camera import OrbitCamera
    from .engine.lods import LODManager

    print("=== ChemiSim benchmark (GPU instancing / Vulkan) ===")
    world = World(box_nm=(400, 400, 400), t_k=300.0, seed=1)
    world.freeze_dynamics = True
    n = 100_000
    rng = np.random.default_rng(0)
    pos = rng.uniform(10, 390, (n, 3))
    # заполнение без Python-цикла: прямой доступ к SoA
    from chemisim.elements import SYM_TO_Z, ELEMENTS
    from chemisim.constants import u_kg
    from .engine.soa import KIND_ATOM
    el = ELEMENTS[SYM_TO_Z["Ar"]]
    for k in range(n):
        world.soa.add(pos[k], (0.0, 0.0, 0.0), el.mass_u * u_kg, 0.0, KIND_ATOM,
                      el.Z, eps_eV=0.0077, sigma_nm=0.17)
    print(f"атомов: {world.soa.n}")

    ctx = RenderContext(width, height, headless=True)
    renderer = SceneRenderer(ctx)
    cam = OrbitCamera(target_nm=(200, 200, 200), dist_nm=600.0)
    lod = LODManager()
    lod.update(world)

    # первый кадр — прогрев (компиляция пайплайнов)
    renderer.draw(world, lod, cam)
    t0 = time.perf_counter()
    n_frames = 300
    for _ in range(n_frames):
        renderer.draw(world, lod, cam)
    dt = time.perf_counter() - t0
    fps = n_frames / dt
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    print(f"FPS (offscreen {width}x{height}, 300 кадров): {fps:.1f}")
    print(f"время кадра: {dt / n_frames * 1e3:.2f} мс")
    print(f"память процесса: {rss:.1f} МБ")
    print(f"draw calls на кадр: 1 (сферы, instance_count={n}) "
          f"+ 1 (линии) + 1 (меши) + 1 (HUD)")
    print(f"вершин на кадр: 6 (квад) × {n} инстансов = {6 * n} эквив.")
    print(f"GPU: {ctx.backend_name}")
    ctx.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
