"""Тесты Шага 3 (UI): offscreen-рендер Vulkan, LOD-зум, паспорта, каталог,
приборы, пикинг. GPU-тесты пропускаются без адаптера (wgpu)."""
import math
import numpy as np
import pytest

from chemisim.engine.world import World
from chemisim.engine.lods import LODManager, Mode

try:
    from chemisim.ui.context import RenderContext
    from chemisim.ui.renderer import SceneRenderer
    from chemisim.ui.camera import OrbitCamera
    _WGPU = True
except Exception:                       # pragma: no cover
    _WGPU = False


def _demo_world() -> World:
    w = World(box_nm=(20, 20, 20), t_k=300.0, seed=5)
    w.add_molecule("H2O", center_nm=(10, 10, 10))
    w.fill_ions("Na+", 3, region_nm=((8, 8, 8), (12, 12, 12)))
    w.fill_ions("Cl-", 3, region_nm=((8, 8, 8), (12, 12, 12)))
    return w


# ── Рендер (GPU) ────────────────────────────────────────────────────────────
@pytest.mark.skipif(not _WGPU, reason="нет wgpu")
def test_offscreen_render_nonempty():
    # одна молекула: камера на 1.5 нм — атомы видны, но не заливают кадр
    w = World(box_nm=(20, 20, 20), t_k=300.0, seed=5)
    w.add_molecule("H2O", center_nm=(10, 10, 10))
    ctx = RenderContext(320, 240, headless=True)
    try:
        r = SceneRenderer(ctx)
        lod = LODManager()
        lod.set_roi((10, 10, 10), 5.0, 1.0)
        lod.update(w)
        # камера в АБСОЛЮТНЫХ нм (draw/pick вычитают box/2 сами)
        cam = OrbitCamera(target_nm=(10, 10, 10), dist_nm=1.5)
        r.draw(w, lod, cam, status="ТЕСТ 60 FPS", panel=["приборы: горелка"])
        img = ctx.readback_rgba()
        assert img.shape == (240, 320, 4)
        lum = img[..., :3].astype(np.float32).sum(axis=-1)
        # фон sRGB(34,41,51) → lum≈126; текст/атомы заметно ярче
        assert (lum > 200).sum() > 50, "кадр пустой (нет ярких пикселей)"
        center = img[100:140, 140:180, :3].astype(np.float32).mean()
        corner = img[60:90, 240:290, :3].astype(np.float32).mean()
        assert center > corner, "в центре кадра (атомы) не ярче фона"
    finally:
        ctx.close()


@pytest.mark.skipif(not _WGPU, reason="нет wgpu")
def test_pick_atom_near_center():
    w = _demo_world()
    ctx = RenderContext(320, 240, headless=True)
    try:
        r = SceneRenderer(ctx)
        lod = LODManager()
        lod.set_roi((10, 10, 10), 5.0, 1.0)
        lod.update(w)
        cam = OrbitCamera(target_nm=(10, 10, 10), dist_nm=2.0)
        # атом O (H2O) в цели камеры; пиксель чуть в стороне — луч проходит
        # рядом с центром сферы (t > 0) и попадает в неё
        (kind, k), _ = r.pick(w, lod, cam, 162, 120, 320, 240)
        assert kind == "atom"
        assert 0 <= k < w.soa.n
    finally:
        ctx.close()


# ── LOD-менеджер ────────────────────────────────────────────────────────────
def test_lod_quantum_zoom():
    w = World(box_nm=(20, 20, 20))
    w.add_molecule("H2", center_nm=(10, 10, 10))
    lod = LODManager()
    lod.set_roi((10, 10, 10), 2.0, zoom_scale=1e-4)
    lod.update(w)
    assert lod.mode == Mode.QUANTUM
    assert lod.scope is not None
    assert len(lod.scope.quarks) >= 3     # протон: uud


def test_lod_meso_reservoir():
    w = World(box_nm=(400, 400, 400), t_k=300.0)
    rng = np.random.default_rng(0)
    for _ in range(20_001):
        w.soa.add(rng.uniform(0, 400, 3), (0.0, 0.0, 0.0), 6.6e-26, 0.0, 0, 18,
                  eps_eV=0.0077, sigma_nm=0.17)
    lod = LODManager()
    lod.set_roi((200, 200, 200), 5.0, 1.0)
    lod.update(w)
    assert lod.mode == Mode.MESO
    d = np.linalg.norm(w.soa.pos[:w.soa.n] * 1e9 - [200, 200, 200], axis=1)
    far = d > 5.0
    assert far.any()
    assert (w.soa.eps_eV[:w.soa.n][far] == 0.0).all()   # резервуар без сил


# ── Квантовые паспорта ──────────────────────────────────────────────────────
def test_atom_passport():
    from chemisim.ui.inspector import atom_passport
    w = _demo_world()
    lines = atom_passport(w, 0)          # O (корень H2O)
    text = " ".join(lines)
    assert "O" in text
    assert "конфигурация" in text


def test_quark_and_photon_passports():
    from chemisim.ui.inspector import quark_passport, photon_passport
    from chemisim.particles import Photon
    w = World(box_nm=(20, 20, 20))
    w.add_molecule("H2", center_nm=(10, 10, 10))
    lod = LODManager()
    lod.set_roi((10, 10, 10), 2.0, 1e-4)
    lod.update(w)
    q = lod.scope.quarks[0]
    text = " ".join(quark_passport(q))
    assert "кварк" in text or "u" in text or "d" in text
    ph = Photon.from_wavelength_nm(589.0, pos=(0, 0, 0), direction=(1, 0, 0))
    text = " ".join(photon_passport(ph))
    assert "589" in text


# ── Каталог веществ ─────────────────────────────────────────────────────────
def test_fill_formula_and_catalog():
    from chemisim.ui.catalog import fill_formula, catalog_entry, CATALOG
    w = World(box_nm=(20, 20, 20))
    n0 = w.soa.n
    fill_formula(w, "H2O", 3)
    assert w.soa.n == n0 + 9
    n1 = w.soa.n
    fill_formula(w, "NaCl", 2)
    assert w.soa.n == n1 + 4
    assert (np.abs(w.soa.charge[n1:w.soa.n]) > 0.9).all()    # Na+ и Cl-
    e = catalog_entry("H2O")
    assert e["name"]
    assert len(CATALOG) >= 16


# ── Приборы ─────────────────────────────────────────────────────────────────
def test_instruments_apply_and_readout():
    from chemisim.ui.instruments import build_instrument_set
    w = World(box_nm=(20, 20, 20), t_k=300.0)
    w.add_molecule("H2O", center_nm=(10, 10, 10))
    ins = build_instrument_set()
    assert len(ins) >= 14
    by_key = {i.key: i for i in ins}
    # горелка Бунзена — нагрев
    bunsen = by_key["burner_bunsen"]
    bunsen.enabled = True
    bunsen.apply(w, 1e-12)
    assert w.heat_flux_W > 0
    assert "Вт" in bunsen.readout(w)
    bunsen.turn_off_effect(w)
    # лазер — фотоны 532 нм
    laser = by_key["laser"]
    laser.enabled = True
    n0 = len(w.photons)
    laser.apply(w, 0.3)
    assert len(w.photons) > n0
    assert w.photons[-1].wavelength_nm == pytest.approx(532.0)
    # электроды — напряжение
    elec = by_key["electrodes"]
    elec.enabled = True
    elec.apply(w, 1e-12)
    assert w.electrodes["voltage"] == 4.0
    # меши приборов непустые
    v, c = bunsen.mesh(10.0)
    assert len(v) > 0 and v.shape[1] == 3 and c.shape[1] == 4
