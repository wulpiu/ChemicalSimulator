# physics_core.py
# Стандартная модель + ключевые композиты + физико-химические константы
# Импорт: from physics_core import electron, proton, hbar, N_A

import math
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Tuple

# =============================================================================
# ⚛️ КОНСТАНТЫ (СИ + естественные единицы)
# =============================================================================
c          = 299792458.0          # скорость света, м/с
h          = 6.62607015e-34       # постоянная Планка, Дж·с
hbar       = h / (2 * math.pi)    # приведённая, Дж·с
e_charge   = 1.602176634e-19      # элементарный заряд, Кл
eV         = e_charge             # электронвольт в Дж
m_e_kg     = 9.1093837015e-31     # масса электрона, кг
m_p_kg     = 1.67262192369e-27    # масса протона, кг
u          = 1.66053906660e-27    # атомная единица массы, кг
k_B        = 1.380649e-23         # постоянная Больцмана, Дж/К
N_A        = 6.02214076e23        # число Авогадро, моль⁻¹
R          = k_B * N_A            # универсальная газовая, Дж/(моль·К)
F          = e_charge * N_A       # постоянная Фарадея, Кл/моль
eps0       = 8.8541878128e-12     # диэлектрическая проницаемость вакуума, Ф/м
mu0        = 4e-7 * math.pi       # магнитная проницаемость вакуума, Н/А²
alpha      = 0.0072973525693      # постоянная тонкой структуры
mu_B       = e_charge * hbar / (2 * m_e_kg)  # магнетон Бора, Дж/Тл
mu_N       = e_charge * hbar / (2 * m_p_kg)  # ядерный магнетон, Дж/Тл
G          = 6.67430e-11          # гравитационная постоянная, м³/(кг·с²)
a0         = 5.29177210903e-11    # радиус Бора, м
E_h        = 4.3597447222071e-18  # энергия Хартри, Дж
R_inf      = 10973731.568160      # постоянная Ридберга, м⁻¹
sigma_SB   = 5.670374419e-8       # постоянная Стефана-Больцмана, Вт/(м²·К⁴)

# =============================================================================
# 📦 КЛАСС ЧАСТИЦЫ
# =============================================================================
@dataclass
class Particle:
    name: str
    symbol: str
    mass_kg: float
    mass_MeV: float
    charge_e: float
    charge_C: float
    spin: float
    lifetime_s: float
    is_stable: bool
    magnetic_moment: float  # Дж/Тл
    g_factor: float
    parity: int             # +1/-1
    baryon_number: int
    lepton_number: int
    strangeness: int
    charm: int
    bottomness: int
    topness: int
    isospin: float
    isospin_z: float
    hypercharge: float
    color_charge: Optional[str]  # 'R','G','B','antiR',...
    interacts_EM: bool
    interacts_weak: bool
    interacts_strong: bool
    interacts_gravity: bool
    decay_channels: List[str] = field(default_factory=list)
    antiparticle: Optional['Particle'] = None
    quantum_numbers: Dict[str, float] = field(default_factory=dict)

    @property
    def compton_wavelength(self) -> float:
        return h / (self.mass_kg * c)

    @property
    def de_broglie_velocity(self, momentum_kgm_s: float) -> float:
        return h / (self.mass_kg * momentum_kgm_s) if momentum_kgm_s != 0 else float('inf')

# =============================================================================
# 🌌 ФУНДАМЕНТАЛЬНЫЕ ЧАСТИЦЫ (готовые экземпляры)
# =============================================================================
electron = Particle("электрон", "e⁻", m_e_kg, 0.510998950, -1.0, -e_charge,
                    0.5, float('inf'), True, -9.2847647043e-24, -2.00231930436256,
                    -1, 0, 1, 0, 0, 0, 0, 0.5, -0.5, -1.0, None,
                    True, True, False, True, [])
positron = Particle("позитрон", "e⁺", m_e_kg, 0.510998950, 1.0, e_charge,
                    0.5, float('inf'), True, 9.2847647043e-24, 2.00231930436256,
                    -1, 0, -1, 0, 0, 0, 0, 0.5, 0.5, 1.0, None,
                    True, True, False, True, ["e⁻ + γ → γγ"])
electron.antiparticle = positron
positron.antiparticle = electron

muon = Particle("мюон", "μ⁻", 1.883531627e-28, 105.6583755, -1.0, -e_charge,
                0.5, 2.1969811e-6, False, -4.49044848e-26, -2.0023318418,
                -1, 0, 1, 0, 0, 0, 0, 0.5, -0.5, -1.0, None,
                True, True, False, True, ["e⁻ + νμ + ν̄e"])

tau = Particle("тау-лептон", "τ⁻", 3.16747e-27, 1776.86, -1.0, -e_charge,
               0.5, 2.903e-13, False, -8.56e-27, -2.0023318418,
               -1, 0, 1, 0, 0, 0, 0, 0.5, -0.5, -1.0, None,
               True, True, False, True, ["e⁻/μ⁻ + ντ + ν̄e/μ"])

nu_e   = Particle("электронное нейтрино", "νe", 0.0, 0.0, 0.0, 0.0, 0.5, float('inf'), True, 0.0, 0.0, -1, 0, 1, 0, 0, 0, 0, 0.5, -0.5, -1.0, None, False, True, False, True, [])
nu_mu  = Particle("мюонное нейтрино", "νμ", 0.0, 0.0, 0.0, 0.0, 0.5, float('inf'), True, 0.0, 0.0, -1, 0, 1, 0, 0, 0, 0, 0.5, -0.5, -1.0, None, False, True, False, True, [])
nu_tau = Particle("тау-нейтрино", "ντ", 0.0, 0.0, 0.0, 0.0, 0.5, float('inf'), True, 0.0, 0.0, -1, 0, 1, 0, 0, 0, 0, 0.5, -0.5, -1.0, None, False, True, False, True, [])

up = Particle("up-кварк", "u", 4.0e-30, 2.16, 2/3, 2/3*e_charge,
              0.5, float('inf'), True, 0.0, 0.0, 1, 1/3, 0, 0, 0, 0, 0,
              0.5, 0.5, 1/3, None, True, True, True, True, [])
down = Particle("down-кварк", "d", 8.0e-30, 4.67, -1/3, -1/3*e_charge,
                0.5, float('inf'), True, 0.0, 0.0, 1, 1/3, 0, 0, 0, 0, 0,
                0.5, -0.5, 1/3, None, True, True, True, True, [])
charm = Particle("charm-кварк", "c", 2.1e-27, 1275, 2/3, 2/3*e_charge,
                 0.5, float('inf'), True, 0.0, 0.0, 1, 1/3, 0, 1, 0, 0, 0,
                 0.5, 0.5, 1/3, None, True, True, True, True, [])
strange = Particle("strange-кварк", "s", 1.5e-28, 93.4, -1/3, -1/3*e_charge,
                   0.5, float('inf'), True, 0.0, 0.0, 1, 1/3, -1, 0, 0, 0, 0,
                   0.5, -0.5, 1/3, None, True, True, True, True, [])
bottom = Particle("bottom-кварк", "b", 7.5e-27, 4180, -1/3, -1/3*e_charge,
                  0.5, float('inf'), True, 0.0, 0.0, 1, 1/3, 0, 0, -1, 0, 0,
                  0.5, -0.5, 1/3, None, True, True, True, True, [])
top = Particle("top-кварк", "t", 3.1e-25, 173100, 2/3, 2/3*e_charge,
               0.5, 5e-25, False, 0.0, 0.0, 1, 1/3, 0, 0, 0, 1, 0,
               0.5, 0.5, 1/3, None, True, True, True, True, ["W⁺ + b"])

photon = Particle("фотон", "γ", 0.0, 0.0, 0.0, 0.0,
                  1.0, float('inf'), True, 0.0, 2.0, -1, 0, 0, 0, 0, 0, 0,
                  1.0, 1.0, 0.0, None, True, False, False, True, [])
gluon = Particle("глюон", "g", 0.0, 0.0, 0.0, 0.0,
                 1.0, float('inf'), True, 0.0, 0.0, 1, 0, 0, 0, 0, 0, 0,
                 1.0, 1.0, 0.0, "octet", False, False, True, True, [])
W_plus = Particle("W⁺-бозон", "W⁺", 1.54e-25, 80379, 1.0, e_charge,
                  1.0, 3e-25, False, 0.0, 0.0, 0, 0, 0, 0, 0, 0, 0,
                  1.0, 1.0, 0.0, None, True, True, False, True, ["e⁺+νe","μ⁺+νμ","q+q̄"])
W_minus = Particle("W⁻-бозон", "W⁻", 1.54e-25, 80379, -1.0, -e_charge,
                   1.0, 3e-25, False, 0.0, 0.0, 0, 0, 0, 0, 0, 0, 0,
                   1.0, 1.0, 0.0, None, True, True, False, True, ["e⁻+ν̄e","μ⁻+ν̄μ","q̄+q"])
Z = Particle("Z⁰-бозон", "Z⁰", 1.63e-25, 91187.6, 0.0, 0.0,
             1.0, 3e-25, False, 0.0, 0.0, 0, 0, 0, 0, 0, 0, 0,
             1.0, 1.0, 0.0, None, True, True, False, True, ["f+f̄","ν+ν̄"])
higgs = Particle("бозон Хиггса", "H⁰", 2.2e-25, 125100, 0.0, 0.0,
                 0.0, 1.56e-22, False, 0.0, 0.0, 1, 0, 0, 0, 0, 0, 0,
                 0.0, 0.0, 1.0, None, False, True, False, True, ["b+b̄","W+W⁻","ZZ","τ⁻τ⁺","γγ"])

# =============================================================================
# 🧱 КОМПОЗИТНЫЕ (для химии/ядерки)
# =============================================================================
proton = Particle("протон", "p", m_p_kg, 938.272088, 1.0, e_charge,
                  0.5, float('inf'), True, 1.41060679736e-26, 5.585694702,
                  +1, 1, 0, 0, 0, 0, 0, 0.5, 0.5, 1.0, None,
                  True, True, True, True, [])
neutron = Particle("нейтрон", "n", 1.67492749804e-27, 939.565420, 0.0, 0.0,
                   0.5, 880.0, False, -9.6623651e-27, -3.82608545,
                   +1, 1, 0, 0, 0, 0, 0, 0.5, -0.5, 1.0, None,
                   False, True, True, True, ["p + e⁻ + ν̄e"])
deuteron = Particle("дейтрон", "²H", 3.3435e-27, 1875.6, 1.0, e_charge,
                    1.0, float('inf'), True, 0.85743823e-26, 0.85743823,
                    +1, 2, 0, 0, 0, 0, 0, 1.0, 0.0, 2.0, None,
                    True, True, True, True, [])
alpha = Particle("альфа-частица", "⁴He", 6.644657230e-27, 3727.379406, 2.0, 2*e_charge,
                 0.0, float('inf'), True, 0.0, 0.0, 1, 4, 0, 0, 0, 0, 0, 0.0, 0.0, 4.0, None,
                 True, True, True, True, [])

# Реестр для быстрого поиска
PARTICLES: Dict[str, Particle] = {
    "e⁻": electron, "e⁺": positron, "μ⁻": muon, "τ⁻": tau,
    "νe": nu_e, "νμ": nu_mu, "ντ": nu_tau,
    "u": up, "d": down, "c": charm, "s": strange, "b": bottom, "t": top,
    "γ": photon, "g": gluon, "W⁺": W_plus, "W⁻": W_minus, "Z⁰": Z, "H⁰": higgs,
    "p": proton, "n": neutron, "²H": deuteron, "⁴He": alpha
}

def get(name: str) -> Particle:
    return PARTICLES.get(name)