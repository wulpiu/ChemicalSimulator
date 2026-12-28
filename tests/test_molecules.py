"""Тесты Уровня 4: молекулы, VSEPR, энергии связей, ΔH образования."""
import pytest

from chemisim.bonds import Molecule, Bond, bond_params, bond_kind_for, K_IONIC
from chemisim.atom import Atom
from chemisim.chemistry import enthalpy_formation_kJmol, reaction_enthalpy_kJmol


def test_h2o_geometry_bonds():
    m = Molecule.from_formula("H2O")
    assert len(m.atoms) == 3 and len(m.bonds) == 2
    # центральный атом — кислород, обе связи O–H
    o_idx = m._central()
    assert m.atoms[o_idx].symbol == "O"
    e, r0 = bond_params("H", "O", 1)
    assert e == 463 and r0 == pytest.approx(96)


def test_h2o_mass_and_enthalpy():
    m = Molecule.from_formula("H2O")
    assert m.molar_mass_gmol == pytest.approx(18.015, rel=1e-3)
    dhf = enthalpy_formation_kJmol("H2O", "g")
    # 436 + ½·498 − 2·463 = −241 (реал. −241.8)
    assert dhf == pytest.approx(-241.8, abs=8.0)


def test_o2_double_n2_triple():
    o2 = Molecule.from_formula("O2")
    n2 = Molecule.from_formula("N2")
    assert o2.bonds[0].order == 2 and o2.bonds[0].e_kJmol == 498
    assert n2.bonds[0].order == 3 and n2.bonds[0].e_kJmol == 945


def test_enthalpy_formation_reference():
    """ΔHf(HCl) = 218 + 121.3 − 432 ≈ −92.3 кДж/моль (реал. −92.3)."""
    assert enthalpy_formation_kJmol("HCl") == pytest.approx(-92.3, abs=3.0)
    assert enthalpy_formation_kJmol("CO2") == pytest.approx(-393.5, abs=15.0)
    assert enthalpy_formation_kJmol("CH4") == pytest.approx(-74.9, abs=12.0)


def test_vsepr_angles_data():
    from chemisim.bonds import MOLECULE_ANGLES, VSEPR
    assert MOLECULE_ANGLES["H2O"] == pytest.approx(104.45)
    assert MOLECULE_ANGLES["CH4"] == pytest.approx(109.47)
    assert MOLECULE_ANGLES["CO2"] == pytest.approx(180.0)
    assert VSEPR[4][0] == "sp3" and VSEPR[2][0] == "sp"
    assert VSEPR[3][0] == "sp2"


def test_hybridization_by_steric():
    from chemisim.bonds import VSEPR
    m = Molecule.from_formula("CH4")
    c = m._central()
    n_neighbors = sum(1 for b in m.bonds if c in (b.a, b.b))
    assert VSEPR[n_neighbors][0] == "sp3"


def test_ionic_bond_kind():
    na, cl = Atom(11), Atom(17)
    assert bond_kind_for(na, cl) == K_IONIC
    h, o = Atom(1), Atom(8)
    assert bond_kind_for(h, o) != K_IONIC


def test_ethanol_structure():
    m = Molecule.from_formula("C2H5OH")
    assert m.hill_formula() == "C2H6O"
    assert m.molar_mass_gmol == pytest.approx(46.069, rel=2e-3)
    assert len(m.bonds) == 8     # C–C, C–O, 5 C–H, O–H


def test_morse_potential_minimum():
    """Морзе имеет минимум в r0 с глубиной D_e."""
    b = Bond(0, 1, 1, 0, e_kJmol=436.0, r0_pm=74.0)
    r0 = 74e-12
    assert b.morse_energy_J(r0) == pytest.approx(-436.0 * 1000 / 6.02214076e23,
                                                 rel=1e-9)
    assert b.morse_energy_J(2 * r0) > b.morse_energy_J(r0)


def test_reaction_enthalpy_h2o_synthesis():
    """2H2 + O2 → 2H2O, ΔH = 2·(−241.8) = −483.6 кДж/моль (реал.)."""
    dh = reaction_enthalpy_kJmol({"H2": 2, "O2": 1}, {"H2O": 2}, "g")
    assert dh == pytest.approx(-483.6, abs=16.0)
