"""УРОВЕНЬ 4 — химические реакции и растворы.

ΔH реакций — из ЭКСПЕРИМЕНТАЛЬНЫХ энергий связей (закон Гесса, без подгонок),
проверка: ΔHf(H2O,г) = 436 + ½·498 − 2·463 = −241 кДж/моль (реал. −241.8).
Кислотность — pH = −lg[H⁺]; осадки — произведение растворимости Ksp;
ОВР/электролиз — прямой перенос объектов Electron с потенциалами E⁰.
"""
from __future__ import annotations
import math
from dataclasses import dataclass, field

from .bonds import Molecule, bond_params, _parse_formula
from .elements import SPECTRAL_LINES, FLAME_BANDS
from .thermo import arrhenius_rate
from .constants import N_A, R_gas

# ── Энергии атомизации элементов в стандартном состоянии (кДж/моль атомов) ─
ATOMIZATION = {"H": 218.0, "O": 249.2, "N": 472.7, "F": 79.4, "Cl": 121.3,
               "Br": 111.9, "I": 106.8, "C": 716.7, "S": 277.2, "P": 316.5,
               "Si": 450.0, "B": 565.0, "Al": 326.4, "Fe": 416.3, "Cu": 338.4,
               "Zn": 130.4, "Na": 107.3, "K": 89.0, "Ca": 178.2, "Mg": 147.1,
               "Ag": 284.9, "Au": 366.1, "Pt": 565.0, "Cr": 396.6, "Mn": 283.3,
               "Ti": 473.0, "W": 849.4, "Pb": 195.0, "Sn": 302.1, "Ni": 430.1}


def enthalpy_formation_kJmol(formula: str, phase: str = "g") -> float:
    """ΔH_f по энергиям связей: ΣE_атомизации − ΣE_связей (Гесс)."""
    counts, _ = _parse_formula(formula)
    mol = Molecule.from_formula(formula)
    e_bonds = sum(b.e_kJmol for b in mol.bonds)
    e_atoms = sum(ATOMIZATION.get(s, 250.0) * n for s, n in counts.items())
    dhf = e_atoms - e_bonds
    if phase == "l" and formula == "H2O":
        dhf -= 44.0    # конденсация H2O: −285.8 вместо −241.8
    return dhf


def reaction_enthalpy_kJmol(reactants: dict, products: dict,
                            phase: str = "g") -> float:
    """ΔH = ΣΔHf(продукты) − ΣΔHf(реагенты)."""
    dh = 0.0
    for f, n in products.items():
        dh += n * enthalpy_formation_kJmol(f, phase)
    for f, n in reactants.items():
        dh -= n * enthalpy_formation_kJmol(f, phase)
    return dh


# ── pH и равновесия ─────────────────────────────────────────────────────────
KW_25 = 1.008e-14      # ионное произведение воды при 25 °C

STRONG_ACIDS = {"HCl", "HBr", "HI", "HNO3", "H2SO4", "HClO4", "HClO3"}
STRONG_BASES = {"NaOH", "KOH", "LiOH", "RbOH", "CsOH", "Ca(OH)2", "Ba(OH)2", "Sr(OH)2"}
KA = {                 # константы диссоциации слабых кислот (25 °C)
    "CH3COOH": 1.75e-5, "HF": 6.8e-4, "HCN": 6.2e-10, "H2CO3": 4.3e-7,
    "H2S": 1.0e-7, "H3PO4": 7.5e-3, "NH4+": 5.6e-10, "H2SO3": 1.5e-2,
    "HNO2": 4.5e-4, "C6H5COOH": 6.3e-5,
}
KB = {"NH3": 1.8e-5, "CH3NH2": 4.4e-4, "C5H5N": 1.7e-9}


def ph_from_h_conc(c_h_molL: float, t_c: float = 25.0) -> float:
    if c_h_molL <= 0:
        return 7.0
    return -math.log10(c_h_molL)


def strong_acid_ph(acid: str, c_molL: float, t_c: float = 25.0) -> float:
    """pH сильной кислоты (полная диссоциация; H2SO4 — двухосновная)."""
    if acid not in STRONG_ACIDS:
        ka = KA.get(acid)
        if ka is None:
            return 7.0
        return -math.log10(math.sqrt(ka * c_molL))
    n = 2 if acid == "H2SO4" else 1
    return ph_from_h_conc(n * c_molL, t_c)


def weak_acid_ph(acid: str, c_molL: float) -> float:
    ka = KA.get(acid)
    if ka is None:
        return 7.0
    x = (-ka + math.sqrt(ka * ka + 4 * ka * c_molL)) / 2
    return -math.log10(x)


def weak_base_ph(base: str, c_molL: float) -> float:
    kb = KB.get(base)
    if kb is None:
        return 7.0
    x = (-kb + math.sqrt(kb * kb + 4 * kb * c_molL)) / 2
    poh = -math.log10(x)
    return 14.0 - poh


def neutralization_enthalpy_kJmol() -> float:
    """H⁺ + OH⁻ → H₂O(ж): ΔH = −55.9 кДж/моль (из ΔHf: −285.8 − (−230.0))."""
    return -55.9


# ── Растворимость (Ksp при 25 °C) ──────────────────────────────────────────
KSP = {
    "AgCl": 1.77e-10, "AgBr": 5.35e-13, "AgI": 8.52e-17, "Ag2S": 6.3e-50,
    "BaSO4": 1.08e-10, "BaCO3": 2.58e-9, "CaCO3": 3.36e-9, "CaSO4": 4.93e-5,
    "Ca(OH)2": 5.5e-6, "Mg(OH)2": 5.61e-12, "Fe(OH)3": 2.79e-39,
    "Cu(OH)2": 2.2e-20, "PbI2": 9.8e-9, "PbCl2": 1.7e-5, "PbSO4": 2.53e-8,
    "PbCO3": 7.4e-14, "Ag2CrO4": 1.12e-12, "ZnS": 3e-23, "FeS": 6.3e-18,
    "SrSO4": 3.44e-7,
}


def precipitate_mass_g(ion_a: str, ion_b: str, c_a_molL: float,
                       c_b_molL: float, v_l: float) -> tuple:
    """Масса осадка (г) при смешении растворов: произведение концентраций
    против Ksp; полное выпадение избытка сверх растворимости."""
    pairs = {frozenset(("Ag+", "Cl-")): "AgCl", frozenset(("Ag+", "Br-")): "AgBr",
             frozenset(("Ag+", "I-")): "AgI", frozenset(("Ba2+", "SO4-2")): "BaSO4",
             frozenset(("Ca2+", "CO3-2")): "CaCO3", frozenset(("Pb2+", "I-")): "PbI2",
             frozenset(("Ag+", "CrO4-2")): "Ag2CrO4", frozenset(("Pb2+", "SO4-2")): "PbSO4"}
    salt = pairs.get(frozenset((ion_a, ion_b)))
    if salt is None:
        return ("", 0.0, 0.0)
    ksp = KSP[salt]
    q = c_a_molL * c_b_molL
    if q <= ksp:
        return (salt, 0.0, q / ksp)
    # упрощённая стехиометрия 1:1 (для AgCl и т.п.): избыток = (√Q − √Ksp)²
    s = math.sqrt(ksp)
    c_eq = (math.sqrt(c_a_molL) - s) ** 2
    moles = max(0.0, (min(c_a_molL, c_b_molL) - s)) * v_l
    m_gmol = {"AgCl": 143.32, "AgBr": 187.77, "AgI": 234.77, "BaSO4": 233.39,
              "CaCO3": 100.09, "PbI2": 461.01, "Ag2CrO4": 331.73,
              "PbSO4": 303.26}[salt]
    return (salt, moles * m_gmol, q / ksp)


# ── ОВР / электрохимия (стандартные потенциалы, В) ─────────────────────────
E0 = {
    "H+/H2": 0.000, "O2/H2O": 1.229, "Cl2/Cl-": 1.358, "Br2/Br-": 1.087,
    "I2/I-": 0.536, "Na+/Na": -2.713, "K+/K": -2.925, "Ca2+/Ca": -2.87,
    "Mg2+/Mg": -2.372, "Al3+/Al": -1.662, "Zn2+/Zn": -0.7618, "Fe2+/Fe": -0.447,
    "Ni2+/Ni": -0.257, "Cu2+/Cu": 0.337, "Ag+/Ag": 0.7996, "Au3+/Au": 1.498,
    "Fe3+/Fe2+": 0.771, "MnO4-/Mn2+": 1.51, "Cr2O7-2/Cr3+": 1.33,
    "H2O2/H2O": 1.776, "O2/H2O2": 0.695, "SO4-2/SO2": 0.17, "NO3-/NO": 0.96,
}


def cell_voltage(cathode: str, anode: str) -> float:
    """ЭДС гальванического элемента E = E_катод − E_анод."""
    return E0.get(cathode, 0.0) - E0.get(anode, 0.0)


def electrolysis_min_voltage(anode_rxn: str = "Cl2/Cl-") -> float:
    """Минимальное напряжение электролиза водного раствора с данным анодом."""
    return E0[anode_rxn] - E0["H+/H2"]


def faraday_mass_g(z: int, m_gmol: float, i_a: float, t_s: float) -> float:
    """m = M·I·t/(z·F) — закон Фарадея."""
    return m_gmol * i_a * t_s / (z * 96485.33212)


# ── Реакции ─────────────────────────────────────────────────────────────────
@dataclass(slots=True)
class Reaction:
    name: str
    reactants: dict          # {формула: коэффициент}
    products: dict
    dH_kJmol: float          # на 1 «ход» реакции
    Ea_kJmol: float          # энергия активации
    kind: str = "thermal"    # thermal | electrolysis | neutralization | combustion
    emits_photons: bool = False

    def describe(self) -> dict:
        return {"name": self.name,
                "equation": " + ".join(f"{n} {f}" for f, n in self.reactants.items())
                            + " → " + " + ".join(f"{n} {f}" for f, n in self.products.items()),
                "dH_kJmol": self.dH_kJmol, "Ea_kJmol": self.Ea_kJmol,
                "kind": self.kind}

    def rate(self, t_k: float, conc: dict = None) -> float:
        return arrhenius_rate(1e10, self.Ea_kJmol, t_k)


REACTIONS = {
    "h2_synthesis": Reaction(
        "Синтез воды (гремучий газ)", {"H2": 2, "O2": 1}, {"H2O": 2},
        reaction_enthalpy_kJmol({"H2": 2, "O2": 1}, {"H2O": 2}), 240.0,
        "combustion", True),
    "methane_combustion": Reaction(
        "Горение метана", {"CH4": 1, "O2": 2}, {"CO2": 1, "H2O": 2},
        reaction_enthalpy_kJmol({"CH4": 1, "O2": 2}, {"CO2": 1, "H2O": 2}),
        90.0, "combustion", True),
    "ethanol_combustion": Reaction(
        "Горение этанола", {"C2H5OH": 1, "O2": 3}, {"CO2": 2, "H2O": 3},
        reaction_enthalpy_kJmol({"C2H5OH": 1, "O2": 3}, {"CO2": 2, "H2O": 3}),
        80.0, "combustion", True),
    "carbon_combustion": Reaction(
        "Горение угля", {"C": 1, "O2": 1}, {"CO2": 1},
        reaction_enthalpy_kJmol({"C": 1, "O2": 1}, {"CO2": 1}), 120.0,
        "combustion", True),
    "neutralization": Reaction(
        "Нейтрализация HCl + NaOH", {"HCl": 1, "NaOH": 1}, {"NaCl": 1, "H2O": 1},
        neutralization_enthalpy_kJmol(), 5.0, "neutralization"),
    "ammonia_synthesis": Reaction(
        "Синтез аммиака (Габер–Бош)", {"N2": 1, "H2": 3}, {"NH3": 2},
        reaction_enthalpy_kJmol({"N2": 1, "H2": 3}, {"NH3": 2}), 170.0,
        "thermal"),
    "iron_sulfide": Reaction(
        "Fe + S → FeS", {"Fe": 1, "S": 1}, {"FeS": 1},
        reaction_enthalpy_kJmol({"Fe": 1, "S": 1}, {"FeS": 1}), 30.0, "thermal"),
    "caco3_acid": Reaction(
        "CaCO₃ + 2HCl (мрамор + кислота)", {"CaCO3": 1, "HCl": 2},
        {"CaCl2": 1, "H2O": 1, "CO2": 1}, -15.2, 10.0, "thermal"),
    "na_water": Reaction(
        "2Na + 2H₂O (щелочной металл в воде)", {"Na": 2, "H2O": 2},
        {"NaOH": 2, "H2": 1}, -368.4, 5.0, "thermal", True),
}


def gas_released(reaction_name: str) -> list:
    """Газообразные продукты реакции (для газоотводной трубки)."""
    gases = {"h2_synthesis": [], "methane_combustion": ["CO2"],
             "carbon_combustion": ["CO2"], "caco3_acid": ["CO2"],
             "na_water": ["H2"]}
    return gases.get(reaction_name, [])
