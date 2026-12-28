"""Тесты Уровня 2: ядра — Вайцзеккер, массы, распады, консервация."""
import math
import pytest

from chemisim.nucleus import (Nucleus, nuclear_mass_u, weizsaecker_be_MeV,
                              ISOTOPE_MASSES, DECAY_TABLE, Proton, Neutron)
from chemisim.constants import u_kg, m_p_kg, m_n_kg, m_e_kg, MEV_TO_J, c, e_charge


def test_weizsaecker_fit_accuracy():
    """Калибровка МНК: для тяжёлых/средних ядер ≈1%;
    лёгкие (A≤20) — до 3.5%. Исключение — ⁴He (известная аномалия
    альфа-кластеризации: формула систематически завышает BE на ~7%);
    его точную энергию связи даёт таблица (test_tabulated_masses_exact)."""
    for Z, N, be_real, tol in [
        (2, 2, 28.2957, 0.08), (6, 6, 92.1618, 0.035), (8, 8, 127.6193, 0.035),
        (20, 20, 342.0522, 0.02), (26, 30, 492.2585, 0.015),
        (82, 126, 1636.4454, 0.01), (92, 146, 1801.6950, 0.01)]:
        be = weizsaecker_be_MeV(Z, N)
        assert be == pytest.approx(be_real, rel=tol), f"({Z},{N}): {be} vs {be_real}"


def test_tabulated_masses_exact():
    """Табличные массы дают ТОЧНУЮ энергию связи лёгких ядер."""
    assert Nucleus(2, 2).BE_MeV == pytest.approx(28.2957, rel=1e-4)
    assert Nucleus(6, 6).BE_MeV == pytest.approx(92.1618, rel=1e-4)
    assert Nucleus(8, 8).BE_MeV == pytest.approx(127.6193, rel=1e-4)


def test_carbon12_mass_definition():
    """¹²C = 12.0000 u ПО ОПРЕДЕЛЕНИЮ (исправление бага 12.0033)."""
    assert nuclear_mass_u(6, 12) == pytest.approx(12.0, abs=1e-9)


def test_isotope_masses_real():
    assert ISOTOPE_MASSES[(92, 238)] == pytest.approx(238.0507882, rel=1e-9)
    assert ISOTOPE_MASSES[(8, 16)] == pytest.approx(15.99491462, rel=1e-9)
    assert ISOTOPE_MASSES[(1, 1)] == pytest.approx(1.007825032, rel=1e-9)


def test_mass_defect_energy():
    """Дефект массы ¹⁶O → энергия связи 127.62 МэВ (E=mc²).
    Атомная масса включает Z электронов — они входят в m_free."""
    nuc = Nucleus(8, 8)
    m_free = 8 * (m_p_kg + m_n_kg + m_e_kg) / u_kg
    be = (m_free - nuc.mass_u) * 931.49410242
    assert be == pytest.approx(127.6193, rel=1e-3)
    assert nuc.BE_MeV == pytest.approx(127.6193, rel=1e-3)


def test_binding_per_nucleon_peak_iron():
    fe = Nucleus(26, 30)
    he = Nucleus(2, 2)
    u238 = Nucleus(92, 146)
    assert fe.binding_per_nucleon_MeV > he.binding_per_nucleon_MeV
    assert fe.binding_per_nucleon_MeV > u238.binding_per_nucleon_MeV
    assert fe.binding_per_nucleon_MeV == pytest.approx(8.79, rel=0.02)


def test_alpha_decay_conservation():
    """²³⁸U → ²³⁴Th + α: Z, A и Q сохраняются; Eα = Q·(A−4)/A."""
    u238 = Nucleus(92, 146)
    ev = u238.decay()
    assert ev["mode"] == "alpha"
    d = ev["daughter"]
    assert (d.Z, d.A) == (90, 234)
    alpha = ev["products"][0]
    q_mev = ev["Q_MeV"]
    assert q_mev == pytest.approx(4.270, rel=1e-2)
    assert alpha.e_kin_eV / 1e6 == pytest.approx(q_mev * 234 / 238, rel=1e-2)
    assert alpha.qn()["baryon"] == 4 and alpha.qn()["charge_e"] == 2
    assert ev["conservation_ok"], ev["violations"]


def test_beta_minus_decay():
    """¹⁴C → ¹⁴N + e⁻ + ν̄e, Q = 0.156 МэВ; энергии распределены."""
    c14 = Nucleus(6, 8)
    assert c14.decay_mode == "beta-"
    assert c14.half_life_s == pytest.approx(5730 * 3.1558e7, rel=1e-2)
    ev = c14.decay()
    assert ev["daughter"].Z == 7 and ev["daughter"].A == 14
    kinds = sorted(p.qn()["symbol"] for p in ev["products"])
    assert kinds == ["e-", "nu_e_bar"]
    e_sum = sum(p.e_kin_eV for p in ev["products"]) / 1e6
    assert e_sum == pytest.approx(ev["Q_MeV"], rel=1e-6)
    assert ev["conservation_ok"], ev["violations"]


def test_beta_plus_and_ec():
    na22 = Nucleus(11, 11)
    assert na22.decay_mode == "beta+"
    ev = na22.decay()
    assert ev["daughter"].Z == 10
    assert sorted(p.qn()["symbol"] for p in ev["products"]) == ["e+", "nu_e"]
    assert ev["conservation_ok"]


def test_co60_gamma_cascade():
    """⁶⁰Co → ⁶⁰Ni* → γ 1.17 + 1.33 МэВ."""
    co = Nucleus(27, 33)
    ev = co.decay()
    assert ev["daughter"].Z == 28
    e_g = sorted(g.e_kin_eV / 1e6 for g in ev["gammas"])
    assert e_g == pytest.approx([1.1732, 1.3325], rel=1e-3)


def test_neutron_free_decay():
    """Свободный нейтрон n → p + e⁻ + ν̄e, τ = 879.4 с."""
    n = Neutron()
    assert n.lifetime_s == pytest.approx(879.4, rel=1e-3)
    p = Proton()
    from chemisim.particles import make_particle, check_conservation
    ok, viol = check_conservation([p, make_particle("e-"),
                                   make_particle("nu_e_bar")], [n])
    assert ok, viol


def test_quark_content():
    p = Proton()
    q = p.build_valence_quarks()
    from chemisim.particles import UpQuark, DownQuark
    assert sum(isinstance(x, UpQuark) for x in q) == 2
    assert sum(isinstance(x, DownQuark) for x in q) == 1
    assert {x.qn()["color"] for x in q} == {"R", "G", "B"}   # синглет
    n = Neutron()
    qn = n.build_valence_quarks()
    assert sum(isinstance(x, DownQuark) for x in qn) == 2
