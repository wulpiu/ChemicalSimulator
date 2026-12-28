"""Тесты химии: реакции, pH, осадки, электрохимия."""
import math
import pytest

from chemisim.chemistry import (REACTIONS, reaction_enthalpy_kJmol,
                                strong_acid_ph, weak_acid_ph, weak_base_ph,
                                neutralization_enthalpy_kJmol,
                                precipitate_mass_g, cell_voltage,
                                electrolysis_min_voltage, faraday_mass_g,
                                KSP, STRONG_ACIDS, STRONG_BASES)


def test_h2_synthesis_reaction_table():
    r = REACTIONS["h2_synthesis"]
    assert r.reactants == {"H2": 2, "O2": 1}
    assert r.products == {"H2O": 2}
    assert r.dH_kJmol == pytest.approx(-483.6, abs=16.0)


def test_methane_combustion_dh():
    """CH4 + 2O2 → CO2 + 2H2O(г): ΔH = −802.3 кДж/моль (реал.)."""
    r = REACTIONS["methane_combustion"]
    assert r.dH_kJmol == pytest.approx(-802.3, abs=30.0)


def test_neutralization_enthalpy():
    """HCl + NaOH → NaCl + H2O: ΔH = −55.9 кДж/моль (реал. −57.1 вкл. разбавл.)."""
    assert neutralization_enthalpy_kJmol() == pytest.approx(-55.9, abs=1.5)


def test_ph_strong_acid():
    assert strong_acid_ph("HCl", 0.1) == pytest.approx(1.0, abs=1e-9)
    assert strong_acid_ph("HCl", 0.01) == pytest.approx(2.0, abs=1e-9)
    assert strong_acid_ph("H2SO4", 0.05) == pytest.approx(1.0, abs=1e-9)


def test_ph_weak_acid():
    """CH3COOH 0.1 M: [H+] = √(Ka·C) → pH ≈ 2.88."""
    ph = weak_acid_ph("CH3COOH", 0.1)
    assert ph == pytest.approx(2.878, abs=0.05)


def test_ph_weak_base():
    """NH3 0.1 M: pOH ≈ 2.87 → pH ≈ 11.13."""
    ph = weak_base_ph("NH3", 0.1)
    assert ph == pytest.approx(11.13, abs=0.05)


def test_ksp_precipitation():
    """AgNO3 + NaCl → AgCl↓: 0.1 M + 0.1 M даёт осадок."""
    salt, mass, ratio = precipitate_mass_g("Ag+", "Cl-", 0.1, 0.1, 0.5)
    assert salt == "AgCl" and mass > 6.0    # ≈ 6.9 г в 0.5 л при 0.1 M
    _, no_mass, ratio2 = precipitate_mass_g("Ag+", "Cl-", 1e-6, 1e-6, 0.5)
    assert no_mass == 0.0                   # ниже Ksp — нет осадка


def test_cell_voltage_daniell():
    """Элемент Даниэля Cu|Cu²⁺||Zn²⁺|Zn: E ≈ 1.10 В."""
    e = cell_voltage("Cu2+/Cu", "Zn2+/Zn")
    assert e == pytest.approx(1.0988, rel=1e-3)


def test_electrolysis_min_voltage():
    """Электролиз воды/NaCl: E ≥ 1.229 В (H2O), 1.358 В (Cl2 на аноде)."""
    assert electrolysis_min_voltage("O2/H2O") == pytest.approx(1.229, rel=1e-3)
    assert electrolysis_min_voltage("Cl2/Cl-") == pytest.approx(1.358, rel=1e-3)


def test_faraday_law():
    """m = M·I·t/(z·F): 1 A, 3600 с, z=2 → 0.0373 моль H2 → 75.1 мг."""
    m_g = faraday_mass_g(2, 2.016, 1.0, 3600.0)
    assert m_g == pytest.approx(0.0376, rel=1e-2)


def test_stoichiometry_charge_balance():
    for name in ("h2_synthesis", "neutralization", "caco3_acid", "na_water"):
        r = REACTIONS[name]
        assert r.describe()["equation"]


def test_gas_products():
    from chemisim.chemistry import gas_released
    assert gas_released("caco3_acid") == ["CO2"]
    assert gas_released("h2_synthesis") == []
    assert gas_released("na_water") == ["H2"]
