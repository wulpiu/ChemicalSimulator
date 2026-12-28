"""УРОВЕНЬ 4 — термодинамика ансамбля.

Температура — из кинетической энергии частиц (теорема о равнораспределении),
давление — идеальный газ P = nRT/V либо вириальное P = (2/3)·E_kin/V + ⅓Σr·F/V,
фазы — по реальным T_melt/T_boil, кинетика — Аррениус k = A·exp(−Ea/RT).
"""
from __future__ import annotations
import math
from dataclasses import dataclass, field

from .constants import k_B, R_gas, N_A, e_charge, EV_TO_KJ_MOL
from .elements import ELEMENTS, SYM_TO_Z

# ── Теплота плавления/испарения (кДж/моль) для распространённых веществ ────
LATENT_HEAT = {
    "H2O": (6.01, 40.65), "C2H5OH": (4.9, 38.56), "NH3": (5.66, 23.35),
    "CH4": (0.94, 8.17), "O2": (0.44, 6.82), "N2": (0.72, 5.58),
    "H2": (0.117, 0.904), "CO2": (9.0, 15.3), "NaCl": (28.8, 170.0),
    "Fe": (13.81, 340.0), "Cu": (13.26, 300.4), "Al": (10.71, 294.0),
    "Hg": (2.29, 59.11), "S": (1.72, 45.0),
}
# Молярная теплоёмкость C_p (Дж/(моль·К))
HEAT_CAPACITY = {
    "H2O": 75.3, "C2H5OH": 112.0, "NH3": 37.0, "CH4": 35.7, "CO2": 37.1,
    "O2": 29.4, "N2": 29.1, "H2": 28.8, "NaCl": 50.5, "Fe": 25.1,
    "Cu": 24.4, "Al": 24.2, "Au": 25.4, "C": 8.5, "Si": 19.8, "S": 22.8,
    "Hg": 28.0, "He": 20.8, "Ar": 20.8,
}
# Температуры плавления/кипения веществ (К)
SUBSTANCE_TPTS = {
    "H2O": (273.15, 373.15), "C2H5OH": (159.0, 351.4), "NH3": (195.4, 239.8),
    "CH4": (90.7, 111.7), "CO2": (216.6, 194.7), "O2": (54.4, 90.2),
    "N2": (63.2, 77.4), "H2": (14.0, 20.3), "NaCl": (1074.0, 1738.0),
    "S": (388.4, 717.8), "Hg": (234.3, 629.9), "HCl": (158.0, 188.0),
    "NaOH": (591.0, 1661.0), "Cl2": (172.2, 239.1), "H2SO4": (283.5, 610.0),
    "C6H6": (278.7, 353.2), "C3H8O3": (291.0, 563.0),
}


@dataclass(slots=True)
class ThermoState:
    """Макро-агрегат термодинамических величин ансамбля."""
    T_K: float = 298.15
    P_Pa: float = 101325.0
    V_m3: float = 1e-3
    n_mol: float = 0.0
    E_kin_J: float = 0.0
    E_pot_J: float = 0.0
    N_particles: int = 0

    @classmethod
    def from_kinetic(cls, e_kin_j: float, n_particles: int, v_m3: float,
                     virial: float = 0.0) -> "ThermoState":
        """T = 2·E_kin/(3·N·k_B) (равнораспределение); P — вириал."""
        t = 2 * e_kin_j / (3 * n_particles * k_B) if n_particles else 0.0
        p = (2 * e_kin_j / 3 + virial / 3) / v_m3 if v_m3 > 0 else 0.0
        return cls(T_K=t, P_Pa=p, V_m3=v_m3, E_kin_J=e_kin_j, N_particles=n_particles)

    @classmethod
    def ideal_gas(cls, t_k: float, n_mol: float, v_m3: float) -> "ThermoState":
        return cls(T_K=t_k, P_Pa=n_mol * R_gas * t_k / v_m3 if v_m3 > 0 else 0.0,
                   V_m3=v_m3, n_mol=n_mol)

    @property
    def T_C(self) -> float:
        return self.T_K - 273.15

    @property
    def density_gcm3(self) -> float:
        if self.n_mol <= 0:
            return 0.0
        # требует массы; заполняется движком (см. World.update_thermo)
        return 0.0

    def describe(self) -> dict:
        return {"T_K": self.T_K, "T_C": self.T_C, "P_kPa": self.P_Pa / 1000.0,
                "P_atm": self.P_Pa / 101325.0, "V_m3": self.V_m3,
                "n_mol": self.n_mol}


def arrhenius_rate(a_pre: float, ea_kjmol: float, t_k: float) -> float:
    """k = A·exp(−Ea/RT), 1/с (или 1/с·M^(1−n) для n-го порядка)."""
    if t_k <= 0:
        return 0.0
    return a_pre * math.exp(-ea_kjmol * 1000.0 / (R_gas * t_k))


def phase_of_substance(formula: str, t_k: float) -> str:
    if formula in SUBSTANCE_TPTS:
        tm, tb = SUBSTANCE_TPTS[formula]
        if t_k >= tb:
            return "gas"
        if t_k >= tm:
            return "liquid"
        return "solid"
    # чистое вещество-элемент
    if formula in SYM_TO_Z:
        from .materials import phase_at
        return phase_at(formula, t_k)
    return "unknown"


def evaporate_energy(formula: str, n_mol: float) -> float:
    """Энергия, забираемая на испарение n моль (Дж)."""
    return n_mol * 1000.0 * LATENT_HEAT.get(formula, (10.0, 40.0))[1]


def melt_energy(formula: str, n_mol: float) -> float:
    return n_mol * 1000.0 * LATENT_HEAT.get(formula, (10.0, 40.0))[0]


def heat_capacity_jmol(formula: str) -> float:
    if formula in HEAT_CAPACITY:
        return HEAT_CAPACITY[formula]
    if formula in SYM_TO_Z:
        return 3 * R_gas     # закон Дюлонга–Пти для твёрдых элементов
    return 75.0


def kT_eV(t_k: float) -> float:
    return k_B * t_k / e_charge
