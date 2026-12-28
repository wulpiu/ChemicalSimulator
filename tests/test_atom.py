"""Тесты Уровня 3: атомы (118 элементов), оболочки, спектры, ионизация."""
import math
import pytest

from chemisim.atom import Atom, Electron, ORBITAL_SYM
from chemisim.elements import ELEMENTS, SYM_TO_Z, Z_TO_SYM
from chemisim.constants import (E_ryd_H_eV, HC_EV_NM, photon_wavelength_nm,
                                photon_energy_eV)


def test_all_118_elements_build():
    for Z in range(1, 119):
        el = ELEMENTS[Z]
        a = Atom(Z)
        assert a.Z == Z
        assert len(a.electrons) == Z          # нейтральный атом
        assert a.nucleus.Z == Z
        assert a.mass_kg > 0
        assert a.symbol == el.symbol


def test_hydrogen_config():
    h = Atom(1)
    assert h.electron_config_str() == "1s1"
    e = h.electrons[0]
    assert (e.n, e.l, e.m_l, e.m_s) == (1, 0, 0, 0.5)
    assert h.nucleus.A == 1


def test_oxygen_config():
    o = Atom(8)
    assert o.electron_config_str() == "1s2 2s2 2p4"
    # правило Хунда: сначала спин-вверх
    p_elec = [e for e in o.electrons if e.n == 2 and e.l == 1]
    assert sum(1 for e in p_elec if e.m_s > 0) == 3


def test_iron_config():
    fe = Atom(26)
    cfg = fe.electron_config_str()
    assert "3d6" in cfg and "4s2" in cfg


def test_hydrogen_levels_bohr():
    """Точная боровская модель с приведённой массой."""
    h = Atom(1)
    for n in (1, 2, 3, 4, 5):
        assert h.level_energy_eV(n, 0) == pytest.approx(-E_ryd_H_eV / n ** 2,
                                                       rel=1e-9)


def test_ionization_energy_hydrogen_exact():
    h = Atom(1)
    assert h.IE1_eV == pytest.approx(13.5984, rel=2e-4)
    assert h.element.IE1_kJmol == pytest.approx(1312.0, rel=1e-4)


def test_ie1_sodium_exact():
    na = Atom(11)
    assert na.IE1_eV == pytest.approx(5.13908, rel=1e-3)   # 495.8 кДж/моль


def test_carbon_ie_fixed():
    """Исправление бага: 1086.5 кДж/моль, не 2339."""
    c = Atom(6)
    assert c.IE1_eV == pytest.approx(11.2603, rel=1e-3)


def test_electron_transition_photon():
    """Электрон перескакивает с испусканием фотона E = hc/λ, Δl = ±1."""
    h = Atom(1)
    ph = h.emit_photon(2, 1, 1, 0)     # 2p → 1s (Ly-α)
    assert ph.e_kin_eV == pytest.approx(10.1988, rel=1e-3)
    assert ph.wavelength_nm == pytest.approx(121.57, rel=5e-4)


def test_selection_rule():
    h = Atom(1)
    with pytest.raises(AssertionError):
        h.emit_photon(2, 0, 1, 0)      # Δl = 0 запрещено


def test_photon_absorption_resonance():
    h = Atom(1)
    from chemisim.particles import Photon
    ph = Photon.from_wavelength_nm(121.567)
    assert h.absorb_photon(ph, 1, 0, 2, 1)
    off = Photon.from_wavelength_nm(500.0)
    assert not h.absorb_photon(off, 1, 0, 2, 1)


def test_ionize_add_electron():
    na = Atom(11)
    e = na.ionize()
    assert e is not None and len(na.electrons) == 10
    assert na.oxidation_state == 1
    na.add_electron(3, 0)
    assert len(na.electrons) == 11 and na.oxidation_state == 0
