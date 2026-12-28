"""Тесты Уровня 1: 13 классов частиц, квантовые числа, консервация."""
import math
import pytest

from chemisim.particles import (FUNDAMENTAL_13, Particle, UP, DOWN, STRANGE,
                                CHARM, BOTTOM, TOP, ELECTRON, MUON, TAU,
                                NU_E, NU_MU, NU_TAU, PHOTON, make_particle,
                                check_conservation, check_hypercharge,
                                PARTICLE_SPECIES)
from chemisim.constants import c, e_charge, m_e_kg


def test_13_fundamental_classes():
    assert len(FUNDAMENTAL_13) == 13
    names = {cls.__name__ for cls in FUNDAMENTAL_13}
    assert {"UpQuark", "DownQuark", "StrangeQuark", "CharmQuark",
            "BottomQuark", "TopQuark", "Electron", "Muon", "Tau",
            "ElectronNeutrino", "MuonNeutrino", "TauNeutrino",
            "Photon"} == names
    for cls in FUNDAMENTAL_13:
        assert cls.__slots__ == (), "У каждого класса свои __slots__"


def test_all_particles_use_slots():
    p = ELECTRON.clone()
    with pytest.raises(AttributeError):
        p.some_new_attr = 1      # __slots__ запрещает произвольные атрибуты


def test_quark_quantum_numbers():
    # заряды кварков
    assert UP.charge_e == pytest.approx(2 / 3)
    assert DOWN.charge_e == pytest.approx(-1 / 3)
    assert STRANGE.charge_e == pytest.approx(-1 / 3)
    assert CHARM.charge_e == pytest.approx(2 / 3)
    assert BOTTOM.charge_e == pytest.approx(-1 / 3)
    assert TOP.charge_e == pytest.approx(2 / 3)
    # барионное число и спин
    for q in (UP, DOWN, STRANGE, CHARM, BOTTOM, TOP):
        assert q.baryon == pytest.approx(1 / 3)
        assert q.spin == 0.5
        assert q.strong
    # ароматы (исправление бага: у top должен быть topness=+1)
    assert STRANGE.strangeness == -1 and STRANGE.isospin_z == 0.0
    assert CHARM.charm == +1 and CHARM.isospin_z == 0.0
    assert BOTTOM.bottomness == -1
    assert TOP.topness == +1 and TOP.bottomness == 0
    # проверка Гелл-Манн–Нисидзимы Q = I₃ + Y/2
    for q in (UP, DOWN, STRANGE, CHARM, BOTTOM, TOP):
        assert check_hypercharge(q), f"G-M-N нарушено для {q.symbol}"
    assert STRANGE.hypercharge == pytest.approx(-2 / 3)
    assert CHARM.hypercharge == pytest.approx(4 / 3)
    assert UP.hypercharge == pytest.approx(1 / 3)


def test_lepton_quantum_numbers():
    assert ELECTRON.charge_e == -1 and ELECTRON.lepton == 1
    assert ELECTRON.lepton_flavor == {"e": 1}
    assert MUON.lepton_flavor == {"mu": 1}
    assert TAU.lepton_flavor == {"tau": 1}
    assert NU_E.lepton_flavor == {"e": 1} and NU_E.em is False
    assert ELECTRON.mass_kg == pytest.approx(m_e_kg)
    assert MUON.lifetime_s == pytest.approx(2.1969811e-6)
    assert not MUON.stable and not TAU.stable
    assert PHOTON.mass_kg == 0 and PHOTON.spin == 1.0
    assert PHOTON.isospin == 0.0      # исправление: у фотона I=0


def test_antiparticles():
    pos = make_particle("e+")
    assert pos.anti and pos.qn()["charge_e"] == pytest.approx(+1)
    assert pos.qn()["lepton"] == -1
    assert pos.qn()["lepton_flavor"]["e"] == -1
    nub = make_particle("nu_e_bar")
    assert nub.anti and nub.qn()["lepton_flavor"]["e"] == -1
    assert nub.qn()["charge_e"] == 0


def test_photon_energy_wavelength():
    ph = PHOTON.from_wavelength_nm(589.0)
    assert ph.e_kin_eV == pytest.approx(2.1045, rel=1e-3)
    assert ph.wavelength_nm == pytest.approx(589.0)
    # p = E/c
    p = math.sqrt(sum(v * v for v in ph.momentum))
    assert p == pytest.approx(ph.e_kin_eV * e_charge / c)


def test_beta_decay_conservation():
    """n → p + e⁻ + ν̄e: сохраняются Q, B, L, L_e."""
    from chemisim.nucleus import Neutron, Proton
    n = Neutron()
    p = Proton()
    e = make_particle("e-")
    nu = make_particle("nu_e_bar")
    ok, viol = check_conservation([p, e, nu], [n])
    assert ok, f"Нарушены законы сохранения: {viol}"


def test_muon_decay_conservation():
    """μ⁻ → e⁻ + ν̄e + νμ."""
    mu = MUON.clone()
    e = make_particle("e-")
    nub_e = make_particle("nu_e_bar")
    nu_mu = make_particle("nu_mu")
    ok, viol = check_conservation([e, nub_e, nu_mu], [mu])
    assert ok, viol


def test_charge_conservation_violation_detected():
    e = make_particle("e-")
    ok, viol = check_conservation([PHOTON.clone()], [e])
    assert not ok and any("charge_e" in v for v in viol)


def test_composite_registry():
    assert "p" not in PARTICLE_SPECIES or PARTICLE_SPECIES.get("p") is not None
    assert set(PARTICLE_SPECIES) >= {"u", "d", "s", "c", "b", "t", "e-", "mu-",
                                    "tau-", "nu_e", "nu_mu", "nu_tau", "gamma",
                                    "g", "W+", "W-", "Z0", "H0"}


def test_gauge_boson_masses():
    from chemisim.particles import W_PLUS, Z0, HIGGS
    assert W_PLUS.mass_MeV == pytest.approx(80379, rel=2e-3)
    assert Z0.mass_MeV == pytest.approx(91187.6, rel=2e-3)
    assert HIGGS.mass_MeV == pytest.approx(125100, rel=2e-3)
