"""Тест кристаллизации: ЛДж-самосборка, РДФ, координация, плотность ГЦК."""
import math
import numpy as np
import pytest

from chemisim.engine.world import World
from chemisim.materials import CrystalLattice, FCC, BCC, HCP, GRAPHITE, DIAMOND
from chemisim.engine.kernels import build_neighbor_pairs


def test_fcc_lattice_geometry():
    lat = CrystalLattice(FCC, 0.3615, None, ("Cu",))
    assert lat.coordination == 12
    assert len(lat.unit_positions()) == 4
    assert lat.density_gcm3() == pytest.approx(8.93, rel=1e-2)   # реальная Cu 8.96


def test_all_lattice_densities():
    assert CrystalLattice(BCC, 0.2866, None, ("Fe",)).density_gcm3() == \
        pytest.approx(7.87, rel=2e-2)
    assert CrystalLattice(HCP, 0.3209, 0.5211, ("Mg",)).density_gcm3() == \
        pytest.approx(1.74, rel=3e-2)
    assert CrystalLattice(DIAMOND, 0.3567, None, ("C",)).density_gcm3() == \
        pytest.approx(3.52, rel=2e-2)     # алмаз
    assert CrystalLattice(GRAPHITE, 0.246, None, ("C",)).density_gcm3() == \
        pytest.approx(2.27, rel=1e-1)     # графит


def test_allotropy_diamond_vs_graphite():
    from chemisim.materials import allotrope_info
    d = allotrope_info("C")
    assert d["алмаз"] > d["графит"] * 1.4


def test_alloys():
    from chemisim.materials import ALLOYS, alloy_density
    assert alloy_density(ALLOYS["сталь"]) == pytest.approx(7.85, rel=6e-2)
    assert alloy_density(ALLOYS["латунь"]) == pytest.approx(8.44, rel=8e-2)
    assert alloy_density(ALLOYS["бронза"]) == pytest.approx(8.7, rel=8e-2)


def test_lj_fcc_relaxation_rdf():
    """ГЦК-решётка ЛДж-частиц остаётся упорядоченной: пик РДФ на r_min,
    координация — как в идеальном конечном блоке 3×3×3 (8.33: поверхность
    теряет соседей; 12 — только у объёмного кристалла)."""
    r_min = 0.188          # нм (Ar-подобная ЛДж-частица)
    a = math.sqrt(2) * r_min
    lat = CrystalLattice(FCC, a)
    pos0 = np.array(lat.build_positions(3, 3, 3))      # 108 атомов
    # эталон: координация идеального блока (не «12»!)
    pairs0 = build_neighbor_pairs(pos0, r_min * 1.15)
    coord0 = 2.0 * len(pairs0) / len(pos0)
    assert coord0 == pytest.approx(8.33333, abs=1e-3)
    # сосуд точно по размеру блока: плотность мира = плотность упаковки
    w = World(box_nm=(3 * a,) * 3, t_k=20.0)
    for p in pos0:
        w.add_atom("Ar", p)
    # начальные тепловые скорости при 20 К
    for i in range(w.soa.n):
        w.soa.vel[i] = [w.rng.gauss(0, 40.0) for _ in range(3)]
    for _ in range(800):
        w.step(2e-15)
    r, g = w.rdf(rmax_nm=0.5, nbins=80)
    i_peak = int(np.argmax(g))
    assert r[i_peak] == pytest.approx(r_min, abs=0.012), f"пик на {r[i_peak]}"
    assert g[i_peak] > 2.0     # упорядоченность: при этой плотности g≈2.5-7
    coord = w.coordination_number(cutoff_nm=r_min * 1.15)
    assert coord == pytest.approx(coord0, abs=1.0), f"координация {coord}"
    # плотность ГЦК-упаковки: 4 атома/ячейку, V = a³
    rho = w.density_gcm3()
    m_ar_g = 39.948 * 1.66053906660e-24           # масса атома Ar, г
    rho_exp = 4 * m_ar_g / (a * 1e-7) ** 3        # г/см³
    assert rho == pytest.approx(rho_exp, rel=3e-2)


def test_melting_destroys_order():
    """Нагрев плавит решётку: дальние пики РДФ (кристаллический порядок)
    резко падают, координация уменьшается. Капля в вакууме (108 атомов) —
    сравниваем относительный контраст твёрдое/жидкое."""
    r_min = 0.188
    a = math.sqrt(2) * r_min
    lat = CrystalLattice(FCC, a)
    # твёрдое тело: 20 К
    ws = World(box_nm=(3 * a + 1.0,) * 3, t_k=20.0)
    for p in lat.build_positions(3, 3, 3):
        ws.add_atom("Ar", p)
    ws._thermalize_indices(list(range(ws.soa.n)), 20.0)
    for _ in range(800):
        ws.step(2e-15)
    _, g_solid = ws.rdf(rmax_nm=0.5, nbins=80)
    # расплав: 150 К — выше точки плавления ЛДж (≈0.7·ε/k_B ≈ 62 К)
    wm = World(box_nm=(3 * a + 1.0,) * 3, t_k=150.0)
    for p in lat.build_positions(3, 3, 3):
        wm.add_atom("Ar", p)
    wm._thermalize_indices(list(range(wm.soa.n)), 150.0)
    for _ in range(6000):      # идеальный кристалл плавится с задержкой нуклеации
        wm.step(2e-15)
    _, g_melt = wm.rdf(rmax_nm=0.5, nbins=80)
    # в жидкости нет дальних кристаллических пиков: высоты упали вдвое
    assert g_melt[30:].max() < 0.5 * g_solid[30:].max()
    coord_s = ws.coordination_number(cutoff_nm=r_min * 1.15)
    coord_m = wm.coordination_number(cutoff_nm=r_min * 1.15)
    assert coord_m < coord_s - 1.0
    assert coord_m < 12.0
