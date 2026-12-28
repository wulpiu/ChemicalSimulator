"""Тесты спектроскопии: серии Лаймана/Бальмера, D-линия Na, цвета пламени."""
import math
import pytest

from chemisim.atom import Atom
from chemisim.constants import R_H, R_inf, HC_EV_NM, N_AIR


def test_rydberg_constants():
    """R_H = R∞/(1 + m_e/m_p) — учёт приведённой массы."""
    assert R_inf == pytest.approx(10973731.568, rel=1e-8)
    assert R_H == pytest.approx(10967757.66, rel=1e-6)
    assert R_H < R_inf


def test_lyman_alpha():
    """Ly-α: 2→1 = 121.567 нм (вакуум)."""
    h = Atom(1)
    de = h.transition_energy_eV(2, 1, 1, 0)
    lam = HC_EV_NM / de
    assert lam == pytest.approx(121.567, rel=2e-4)


def test_balmer_series():
    """Hα, Hβ, Hγ — совпадение с экспериментом в вакууме."""
    h = Atom(1)
    lines = {}
    for n in (3, 4, 5):
        de = h.transition_energy_eV(n, 1, 2, 0)
        lines[n] = HC_EV_NM / de
    assert lines[3] == pytest.approx(656.47, rel=3e-4)   # Hα (вакуум)
    assert lines[4] == pytest.approx(486.27, rel=3e-4)   # Hβ
    assert lines[5] == pytest.approx(434.17, rel=3e-4)   # Hγ
    # в стандартном воздухе — знаменитые 656.28 нм (n = 1.000277)
    assert lines[3] / N_AIR == pytest.approx(656.28, rel=3e-4)


def test_sodium_d_line():
    """Na D-дублет 589.0/589.6 нм из реальных термов 3p→3s."""
    na = Atom(11)
    de = na.transition_energy_eV(3, 1, 3, 0)
    lam = HC_EV_NM / de
    assert lam == pytest.approx(589.3, rel=1e-2)
    # энергии термов NIST
    assert na.level_energy_eV(3, 0) == pytest.approx(-5.139077, rel=1e-4)
    assert na.level_energy_eV(3, 1) == pytest.approx(-3.035447, rel=1e-4)


def test_flame_colors_real_lines():
    """Цвет пламени — реальные резонансные линии металлов."""
    from chemisim.elements import SPECTRAL_LINES
    assert SPECTRAL_LINES["Li"][0][0] == pytest.approx(670.79, rel=1e-3)
    assert SPECTRAL_LINES["Na"][0][0] == pytest.approx(588.995, rel=1e-3)
    assert SPECTRAL_LINES["K"][0][0] == pytest.approx(766.49, rel=1e-3)
    assert SPECTRAL_LINES["Cu"][0][0] == pytest.approx(510.55, rel=1e-3)
    assert SPECTRAL_LINES["Sr"][0][0] == pytest.approx(460.73, rel=1e-3)


def test_photon_wavelength_medium_conversion():
    from chemisim.constants import photon_wavelength_nm, photon_energy_eV
    e = photon_energy_eV(656.47)
    assert photon_wavelength_nm(e, "air") == pytest.approx(656.28, rel=3e-4)
    assert photon_wavelength_nm(e, "vacuum") == pytest.approx(656.47, rel=3e-4)


def test_visible_spectrum_energy_range():
    """Видимый диапазон 380–780 нм ↔ 3.26–1.59 эВ."""
    from chemisim.constants import photon_energy_eV
    assert photon_energy_eV(380) == pytest.approx(3.263, rel=1e-3)
    assert photon_energy_eV(780) == pytest.approx(1.590, rel=1e-3)
