"""Тесты движка: spatial hash, консервация энергии, реакции в World, LOD."""
import math
import numpy as np
import pytest

from chemisim.engine.world import World
from chemisim.engine.kernels import build_neighbor_pairs
from chemisim.engine.lods import LODManager, Mode, QuantumScope
from chemisim.constants import c, e_charge, N_A


# ── Spatial hash ────────────────────────────────────────────────────────────
def test_spatial_hash_matches_bruteforce():
    rng = np.random.default_rng(7)
    pos = rng.uniform(0, 20, (300, 3))
    cutoff = 3.0
    pairs = build_neighbor_pairs(pos, cutoff)
    brute = set()
    for i in range(len(pos)):
        for j in range(i + 1, len(pos)):
            if np.sum((pos[i] - pos[j]) ** 2) < cutoff ** 2:
                brute.add((i, j))
    got = {tuple(sorted(p)) for p in pairs}
    assert got == brute


# ── Консервация энергии (NVE, интегратор Верле) ────────────────────────────
def test_energy_conservation_verlet():
    from chemisim.engine.soa import SoAState, KIND_ATOM
    from chemisim.engine.kernels import (lj_force_accum, vv_position_update,
                                         vv_velocity_update)
    rng = np.random.default_rng(3)
    s = SoAState()
    for _ in range(50):
        s.add(rng.uniform(0, 10e-9, 3), rng.normal(0, 50, 3), 6.6e-26, 0.0,
              KIND_ATOM, eps_eV=0.01, sigma_nm=0.35)
    cutoff = 3.5 * 0.35e-9
    dt = 2e-15

    def energy():
        e_kin = s.kinetic_energy_J()
        pairs = build_neighbor_pairs(s.pos[:s.n], cutoff)
        d = s.pos[pairs[:, 0]] - s.pos[pairs[:, 1]]
        r = np.linalg.norm(d, axis=1)
        r = np.maximum(r, 1e-12)
        eps = 0.01 * e_charge
        sigma = 0.35e-9
        sr6 = (sigma / r) ** 6
        sr6c = (sigma / cutoff) ** 6
        u = 4 * eps * (sr6 ** 2 - sr6)                      # 4ε[(σ/r)¹²−(σ/r)⁶]
        u_rc = 4 * eps * (sr6c ** 2 - sr6c)
        g_rc = 24 * eps * (2 * sr6c ** 2 - sr6c) / cutoff   # |F(rc)|·rc
        # сдвинутый потенциал: U(r) − U(rc) + F_r(rc)·(r − rc)
        e_pot = np.sum(u - u_rc + g_rc * (r - cutoff))
        return e_kin + e_pot

    e0 = energy()
    for _ in range(500):
        # правильный скоростной Верле: сила пересчитывается ПОСЛЕ сдвига
        pairs = build_neighbor_pairs(s.pos[:s.n], cutoff)
        lj_force_accum(s.pos[:s.n], s.acc[:s.n], s.eps_eV[:s.n],
                       s.sigma_nm[:s.n], pairs, cutoff=cutoff)
        vv_position_update(s.pos[:s.n], s.vel[:s.n], s.acc[:s.n],
                           dt, mass=s.mass[:s.n])
        pairs = build_neighbor_pairs(s.pos[:s.n], cutoff)
        s.old_acc[:s.n] = 0.0                    # буфер второй силы — с нуля
        lj_force_accum(s.pos[:s.n], s.old_acc[:s.n], s.eps_eV[:s.n],
                       s.sigma_nm[:s.n], pairs, cutoff=cutoff)
        vv_velocity_update(s.vel[:s.n], s.acc[:s.n], s.old_acc[:s.n],
                           dt, mass=s.mass[:s.n])
        s.acc[:s.n] = 0.0
    assert abs(energy() - e0) / abs(e0) < 0.005


# ── Синтез H2O в World (2H2 + O2 → 2H2O) ───────────────────────────────────
# ── Стабильность реальной динамики (регрессии: интегратор, 1-2 исключение,
#    глобальные индексы связей, BFS-геометрия) ───────────────────────────────
def test_h2_bond_stable_real_dynamics():
    """Изолированный H2: 2000 шагов реальной динамики — без взрыва/диссоциации."""
    w = World(box_nm=(20, 20, 20), t_k=300.0, seed=1)
    idx = w.add_molecule("H2", center_nm=(10, 10, 10))
    w._thermalize_indices(idx, 300.0)
    ke0 = w.soa.kinetic_energy_J() / e_charge
    for _ in range(2000):
        w.step(2e-15)
    ke = w.soa.kinetic_energy_J() / e_charge
    assert np.isfinite(ke), "NaN в кинетической энергии"
    assert ke < max(20 * ke0 + 2.0, 2.0), f"впрыск энергии: {ke:.2f} эВ"
    r = np.linalg.norm(w.soa.pos[idx[0]] - w.soa.pos[idx[1]]) * 1e9
    assert 0.05 < r < 0.2, f"связь H-H порвана/схлопнулась: r={r:.3f} нм"
    assert any(m["formula"] == "H2" for m in w.molecules())


def test_add_molecule_bond_indices_global():
    """Связи каждой молекулы замыкаются на ЕЁ атомы (не (0,1) для всех)."""
    w = World(box_nm=(20, 20, 20), t_k=300.0)
    w.add_molecule("H2", center_nm=(4, 10, 10))
    w.add_molecule("H2O", center_nm=(10, 10, 10))
    w.add_molecule("H2", center_nm=(16, 10, 10))
    comps = w.molecules()
    assert sorted(m["formula"] for m in comps) == ["H2", "H2", "H2O"]
    for c in comps:
        idxs = set(c["indices"])
        for i, j in w.bond_ij:
            if int(i) in idxs or int(j) in idxs:
                assert int(i) in idxs and int(j) in idxs, \
                    f"связь ({i},{j}) выходит за пределы молекулы {idxs}"


def test_ch4_geometry_tetrahedral():
    """BFS-размещение: рёбра H···H в CH4 — тетраэдрические ≈ 0.182 нм."""
    w = World(box_nm=(20, 20, 20), t_k=300.0)
    idx = w.add_molecule("CH4", center_nm=(10, 10, 10))
    edge = 0.109 * 1.02 * 2 * math.sin(math.radians(109.47) / 2)
    for i in range(1, 5):
        for j in range(i + 1, 5):
            d = np.linalg.norm(w.soa.pos[idx[i]] - w.soa.pos[idx[j]]) * 1e9
            assert d == pytest.approx(edge, abs=0.02), f"H···H = {d:.3f} нм"


def test_world_h2_synthesis():
    w = World(box_nm=(20, 20, 20), t_k=1200.0, seed=1)
    w.freeze_dynamics = True
    for k in range(4):
        w.add_molecule("H2", center_nm=(3 + k * 3, 10, 10))
    for k in range(2):
        w.add_molecule("O2", center_nm=(8 + k * 3, 14, 10))
    # термализация выше порога самовоспламенения H2 (850 К):
    # при 900 К флуктуация 12 атомов давала T≈639 К и реакция не шла
    w._thermalize_indices(list(range(w.soa.n)), 1200.0)
    for _ in range(4000):
        w.step(1e-12)
    comps = {m["formula"]: m for m in w.molecules()}
    assert "H2O" in comps, f"Нет H2O: {list(comps)}"
    assert w.stats["reactions"] > 0
    assert w.stats["photons_emitted"] > 0
    assert w.photon_log                     # реальные полосы пламени
    # заряд сохраняется
    assert w.soa.total_charge_e() == pytest.approx(0.0, abs=1e-9)
    # энергия: ΔH реакции частично в фотонах/кинетике (кинетика при 900 К растёт)
    assert w.temperature_K() > 400


# ── Нейтрализация HCl + NaOH → NaCl + H2O ──────────────────────────────────
def test_world_neutralization():
    w = World(box_nm=(20, 20, 20), t_k=300.0, seed=2)
    w.freeze_dynamics = True
    w.fill_ions("H+", 6, region_nm=((2, 2, 2), (8, 8, 8)))
    w.fill_ions("OH-", 6, region_nm=((2, 2, 2), (8, 8, 8)))
    w.fill_ions("Cl-", 6, region_nm=((2, 2, 2), (8, 8, 8)))
    w.fill_ions("Na+", 6, region_nm=((2, 2, 2), (8, 8, 8)))
    ph0 = w.ph()
    for _ in range(2000):
        w.step(1e-12)
    # H+ соединились с OH- → H2O: pH вырос (ионов H+ меньше)
    assert w.ph() > ph0
    comps = [m["formula"] for m in w.molecules()]
    assert "H2O" in comps
    assert w.soa.total_charge_e() == pytest.approx(0.0, abs=1e-9)


# ── Электролиз: закон Фарадея в микромире ──────────────────────────────────
def test_world_electrolysis_faraday():
    w = World(box_nm=(20, 20, 20), t_k=300.0, seed=5)
    w.freeze_dynamics = True
    w.fill_ions("H+", 40, region_nm=((2, 2, 2), (18, 18, 18)))
    w.fill_ions("Cl-", 40, region_nm=((2, 2, 2), (18, 18, 18)))
    w.electrodes = {"anode": (18, 10, 10), "cathode": (2, 10, 10),
                    "voltage": 4.0, "current_A": 1.0, "charge_C": 0.0}
    for _ in range(3000):
        w.step(1e-12)
    comps = {}
    for m in w.molecules():
        comps[m["formula"]] = comps.get(m["formula"], 0) + 1
    # 2H+ + 2e⁻ → H2; 2Cl⁻ − 2e⁻ → Cl2 (лимит — 20 пар ионов)
    assert comps.get("H2", 0) == 20
    assert comps.get("Cl2", 0) == 20
    # электроны ушли в провод: Q = 2e × 20
    assert w.free_charge == pytest.approx(40 * e_charge, rel=1e-9)
    assert w.electrodes["charge_C"] == pytest.approx(3.0e-9, rel=1e-6)


# ── Фотоны ──────────────────────────────────────────────────────────────────
def test_photon_moves_at_c():
    w = World(box_nm=(20, 20, 20), seed=0)
    w.add_atom("Ar", (2, 10, 10))       # далеко от пути фотона
    w.emit_photon(589.0, pos_nm=(10, 10, 10), direction=(1, 0, 0))
    dt = 1e-17
    w.step(dt)
    assert w.photons, "фотон должен остаться в сосуде"
    dx = w.photons[0].pos[0] - 10e-9
    assert dx == pytest.approx(c * dt, rel=1e-9)


def test_photon_absorption_by_atom():
    w = World(box_nm=(20, 20, 20), seed=0)
    w.add_atom("Na", (10, 10, 10))
    w.emit_photon(589.0, pos_nm=(9.0, 10, 10), direction=(1, 0, 0))
    for _ in range(12000):
        w.step(1e-19)          # 0.03 нм/шаг — фотон не «перепрыгивает» атом
        if not w.photons:
            break
    assert w.stats["photons_absorbed"] >= 1
    assert w.photon_log


# ── LOD и квантовый микроскоп ───────────────────────────────────────────────
def test_lod_mode_switching():
    w = World(box_nm=(20, 20, 20))
    w.add_atom("C", (10, 10, 10))
    lod = w.lod
    lod.set_roi((10, 10, 10), 5.0, zoom_scale=1.0)
    w.step(1e-15)
    assert lod.mode == Mode.ATOMIC
    lod.set_roi((10, 10, 10), 5.0, zoom_scale=1e-4)   # зум до ядра
    w.step(1e-15)
    assert lod.mode == Mode.QUANTUM
    assert lod.scope is not None
    d = lod.scope.describe()
    assert d["Z"] == 6 and d["A"] == 12
    assert d["n_quarks"] == 36
    assert d["u_quarks"] == 18 and d["d_quarks"] == 18


def test_quantum_scope_beta_decay():
    from chemisim.nucleus import Nucleus
    nuc = Nucleus(6, 8)                  # ¹⁴C: 6p + 8n
    scope = QuantumScope(6, 14)
    assert scope.A - scope.Z == 8
    d0 = scope.describe()
    # ¹⁴C: 6p(2u+1d) + 8n(1u+2d) = 20u + 22d
    assert d0["u_quarks"] == 20 and d0["d_quarks"] == 22
    ev = scope.beta_decay(6, __import__("random").Random(1))
    assert len(ev) == 2
    kinds = {p.qn()["symbol"] for p in ev}
    assert kinds == {"e-", "nu_e_bar"}
    assert scope.events[-1]["conservation_ok"], scope.events[-1]["violations"]
    # кварковый состав изменился: n → p (d → u)
    d1 = scope.describe()
    assert d1["d_quarks"] == 21 and d1["u_quarks"] == 21


def test_quantum_scope_quark_dynamics_stable():
    scope = QuantumScope(2, 4)           # ⁴He
    for _ in range(50):
        scope.step()
    for q in scope.quarks:
        r = np.linalg.norm(q.pos)
        assert np.isfinite(r) and r < 5e-15   # кварк удержан в ядре


# ── Сериализация ────────────────────────────────────────────────────────────
def test_serialization_roundtrip(tmp_path):
    from chemisim.serialize import save_world, load_world
    w = World(box_nm=(20, 20, 20), t_k=300.0, name="Тест")
    for k in range(3):
        w.add_molecule("H2O", center_nm=(4 + 3 * k, 8, 8))
    w.emit_photon(656.47, pos_nm=(10, 10, 10))
    p = tmp_path / "lab.json"
    save_world(w, str(p))
    w2 = load_world(str(p))
    assert w2.soa.n == w.soa.n
    assert w2.name == "Тест"
    assert len(w2.bond_ij) == len(w.bond_ij)
    assert np.allclose(w2.soa.pos[:w2.soa.n], w.soa.pos[:w.soa.n])
    assert len(w2.photons) == 1
