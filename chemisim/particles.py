"""УРОВЕНЬ 1 — 13 классов фундаментальных частиц Стандартной модели.

Каждая частица — ОТДЕЛЬНЫЙ Python-класс со своими квантовыми числами на уровне
класса (масса покоя, заряд, спин, барионное/лептонное число, ароматы, цвет).
Экземпляр несёт динамическое состояние (r, p, E, проекция спина) через
__slots__ и участвует в реальной динамике квантового микроскопа.

13 классов: u, d, s, c, b, t (кварки), e⁻, μ⁻, τ⁻, νe, νμ, ντ (лептоны), γ.
Дополнительно — калибровочные бозоны g, W⁺, W⁻, Z⁰, H⁰ (для каналов распада
и слабых взаимодействий) и композиты p, n, ²H, ⁴He.

Проверка консервации (Q, B, L, L_e, L_μ, L_τ, S, C, B′, T) — исполняемая,
используется движком для КАЖДОГО акта распада/реакции.
"""
from __future__ import annotations
import math
from .constants import (c, e_charge, m_e_kg, m_p_kg, MEV_TO_KG, HC_EV_NM)


# =============================================================================
# БАЗОВЫЙ КЛАСС
# =============================================================================
class Particle:
    """Видовые квантовые числа — атрибуты класса; состояние — __slots__."""

    __slots__ = ('pos', 'momentum', 'e_kin_eV', 'spin_z', 'anti', 'uid',
                 'color_i', 'acc')

    # ── видовые параметры (переопределяются в подклассах) ──
    symbol: str = "?"
    name_ru: str = "?"
    mass_kg: float = 0.0
    mass_MeV: float = 0.0
    charge_e: float = 0.0          # электрический заряд в e
    spin: float = 0.0              # модуль спина (0, 1/2, 1)
    lifetime_s: float = float("inf")
    stable: bool = True
    magnetic_moment_JT: float = 0.0
    g_factor: float = 0.0
    parity: int = +1
    baryon: float = 0.0
    lepton: int = 0                # полное лептонное число
    lepton_flavor: dict = {}       # {'e':+1} и т.п.
    strangeness: int = 0
    charm: int = 0
    bottomness: int = 0
    topness: int = 0
    isospin: float = 0.0
    isospin_z: float = 0.0
    color: str | None = None       # 'R','G','B','Rbar'... (None у лептонов)
    em: bool = True
    weak: bool = True
    strong: bool = False
    gravity: bool = True
    # каналы распада: ((('символ1', ...), ветвление), ...)
    decay_channels: tuple = ()

    def __init__(self, pos=(0.0, 0.0, 0.0), momentum=(0.0, 0.0, 0.0),
                 anti: bool = False, e_kin_eV: float = 0.0):
        self.pos = pos
        self.momentum = momentum
        self.e_kin_eV = e_kin_eV
        self.spin_z = 0.0
        self.anti = anti
        self.uid = 0
        self.color_i = None      # индивидуальный цвет кварка в адроне
        self.acc = (0.0, 0.0, 0.0)

    # ── квантовые числа с учётом античастицы ──
    @property
    def display_symbol(self) -> str:
        if not self.anti:
            return self.symbol
        if self.symbol in ("e-", "mu-", "tau-"):
            return self.symbol[:-1] + "+"
        return self.symbol + "_bar"

    def qn(self) -> dict:
        s = -1 if self.anti else +1
        return {
            "name": self.name_ru + (" (анти)" if self.anti else ""),
            "symbol": self.display_symbol,
            "mass_MeV": self.mass_MeV,
            "mass_kg": self.mass_kg,
            "charge_e": s * self.charge_e,
            "spin": self.spin,
            "magnetic_moment_JT": s * self.magnetic_moment_JT,
            # фермион-антифермион имеют противоположную внутреннюю чётность
            "parity": -self.parity if (self.anti and self.spin % 1 != 0) else self.parity,
            "baryon": s * self.baryon,
            "lepton": s * self.lepton,
            "lepton_flavor": {k: s * v for k, v in self.lepton_flavor.items()},
            "strangeness": s * self.strangeness,
            "charm": s * self.charm,
            "bottomness": s * self.bottomness,
            "topness": s * self.topness,
            "isospin": self.isospin,
            "isospin_z": s * self.isospin_z,
            "color": self._effective_color(),
            "lifetime_s": self.lifetime_s,
            "stable": self.stable,
        }

    def _effective_color(self):
        """Цветовой заряд: индивидуальный (в адроне) или видовой, с учётом anti."""
        base = self.color_i or self.color
        if base is None:
            return None
        if self.anti:
            return {"R": "Rbar", "G": "Gbar", "B": "Bbar"}.get(base, base + "bar")
        return base

    @property
    def hypercharge(self) -> float:
        """Y = B + S + C + B′ + T (проверка: Q = I₃ + Y/2)."""
        s = -1 if self.anti else +1
        return s * (self.baryon + self.strangeness + self.charm
                    + self.bottomness + self.topness)

    @property
    def charge_C(self) -> float:
        return (-self.charge_e if self.anti else self.charge_e) * e_charge

    @property
    def rest_energy_eV(self) -> float:
        return self.mass_kg * c**2 / e_charge

    @property
    def total_energy_eV(self) -> float:
        return self.rest_energy_eV + self.e_kin_eV

    @property
    def gamma_factor(self) -> float:
        if self.mass_kg <= 0:
            return float("inf")
        return 1.0 + self.e_kin_eV / self.rest_energy_eV

    @property
    def de_broglie_nm(self) -> float:
        """Длина волны де Бройля λ = h/p, нм."""
        p = math.sqrt(sum(v * v for v in self.momentum))
        if p <= 0:
            return float("inf")
        return 6.62607015e-34 / p * 1e9
    def compton_wavelength_nm(self) -> float:
        if self.mass_kg <= 0:
            return float("inf")
        return 6.62607015e-34 / (self.mass_kg * c) * 1e9

    def conjugate(self) -> "Particle":
        return self.__class__(pos=self.pos, momentum=self.momentum,
                              anti=not self.anti, e_kin_eV=self.e_kin_eV)

    def clone(self) -> "Particle":
        p = self.__class__(pos=self.pos, momentum=self.momentum,
                           anti=self.anti, e_kin_eV=self.e_kin_eV)
        p.spin_z = self.spin_z
        return p

    def __repr__(self) -> str:
        return f"<{self.__class__.__name__} {self.symbol}{'̄' if self.anti else ''}>"


# =============================================================================
# КВАРКИ (6 классов)
# =============================================================================
class UpQuark(Particle):
    __slots__ = ()
    symbol = "u"; name_ru = "u-кварк"
    mass_MeV = 2.16; mass_kg = 2.16 * MEV_TO_KG
    charge_e = 2 / 3; spin = 0.5; stable = True
    baryon = 1 / 3; isospin = 0.5; isospin_z = 0.5
    strong = True; parity = +1


class DownQuark(Particle):
    __slots__ = ()
    symbol = "d"; name_ru = "d-кварк"
    mass_MeV = 4.67; mass_kg = 4.67 * MEV_TO_KG
    charge_e = -1 / 3; spin = 0.5; stable = True
    baryon = 1 / 3; isospin = 0.5; isospin_z = -0.5
    strong = True; parity = +1


class StrangeQuark(Particle):
    __slots__ = ()
    symbol = "s"; name_ru = "s-кварк"
    mass_MeV = 93.4; mass_kg = 93.4 * MEV_TO_KG
    charge_e = -1 / 3; spin = 0.5; stable = True
    baryon = 1 / 3; strangeness = -1
    isospin = 0.0; isospin_z = 0.0            # s — изосинглет
    strong = True; parity = +1


class CharmQuark(Particle):
    __slots__ = ()
    symbol = "c"; name_ru = "c-кварк"
    mass_MeV = 1275.0; mass_kg = 1275.0 * MEV_TO_KG
    charge_e = 2 / 3; spin = 0.5; stable = True
    baryon = 1 / 3; charm = +1
    isospin = 0.0; isospin_z = 0.0
    strong = True; parity = +1


class BottomQuark(Particle):
    __slots__ = ()
    symbol = "b"; name_ru = "b-кварк"
    mass_MeV = 4180.0; mass_kg = 4180.0 * MEV_TO_KG
    charge_e = -1 / 3; spin = 0.5; stable = True
    baryon = 1 / 3; bottomness = -1
    isospin = 0.0; isospin_z = 0.0
    strong = True; parity = +1


class TopQuark(Particle):
    __slots__ = ()
    symbol = "t"; name_ru = "t-кварк"
    mass_MeV = 173_100.0; mass_kg = 173_100.0 * MEV_TO_KG
    charge_e = 2 / 3; spin = 0.5
    lifetime_s = 5e-25; stable = False
    baryon = 1 / 3; topness = +1                 # исправлено: было bottomness
    isospin = 0.0; isospin_z = 0.0
    strong = True; parity = +1
    decay_channels = ((("W+", "b"), 1.0),)


# =============================================================================
# ЗАРЯЖЕННЫЕ ЛЕПТОНЫ (3 класса)
# =============================================================================
class Electron(Particle):
    __slots__ = ()
    symbol = "e-"; name_ru = "электрон"
    mass_kg = m_e_kg; mass_MeV = 0.510_998_950
    charge_e = -1.0; spin = 0.5; stable = True
    lepton = +1; lepton_flavor = {"e": +1}
    isospin = 0.5; isospin_z = -0.5
    magnetic_moment_JT = -9.284_764_7043e-24; g_factor = -2.002_319_304_362_56
    parity = -1


class Muon(Particle):
    __slots__ = ()
    symbol = "mu-"; name_ru = "мюон"
    mass_MeV = 105.658_3755; mass_kg = 105.658_3755 * MEV_TO_KG
    charge_e = -1.0; spin = 0.5
    lifetime_s = 2.196_9811e-6; stable = False
    lepton = +1; lepton_flavor = {"mu": +1}
    isospin = 0.5; isospin_z = -0.5
    g_factor = -2.002_331_8418
    parity = -1
    decay_channels = ((("e-", "nu_e_bar", "nu_mu"), 1.0),)


class Tau(Particle):
    __slots__ = ()
    symbol = "tau-"; name_ru = "тау-лептон"
    mass_MeV = 1776.86; mass_kg = 1776.86 * MEV_TO_KG
    charge_e = -1.0; spin = 0.5
    lifetime_s = 2.903e-13; stable = False
    lepton = +1; lepton_flavor = {"tau": +1}
    isospin = 0.5; isospin_z = -0.5
    parity = -1
    decay_channels = (
        (("e-", "nu_e_bar", "nu_tau"), 0.1782),
        (("mu-", "nu_mu_bar", "nu_tau"), 0.1739),
        (("pi-", "nu_tau"), 0.1082),            # адронные (≈35% суммарно)
        (("pi-", "pi0", "nu_tau"), 0.2549),
    )


# =============================================================================
# НЕЙТРИНО (3 класса)
# =============================================================================
class ElectronNeutrino(Particle):
    __slots__ = ()
    symbol = "nu_e"; name_ru = "электронное нейтрино"
    mass_MeV = 0.0; mass_kg = 0.0      # mν≠0 (осцилляции), но <0.8 эВ → 0 в кинематике
    charge_e = 0.0; spin = 0.5; stable = True
    lepton = +1; lepton_flavor = {"e": +1}
    isospin = 0.5; isospin_z = +0.5
    em = False; parity = -1


class MuonNeutrino(Particle):
    __slots__ = ()
    symbol = "nu_mu"; name_ru = "мюонное нейтрино"
    mass_MeV = 0.0; mass_kg = 0.0
    charge_e = 0.0; spin = 0.5; stable = True
    lepton = +1; lepton_flavor = {"mu": +1}
    isospin = 0.5; isospin_z = +0.5
    em = False; parity = -1


class TauNeutrino(Particle):
    __slots__ = ()
    symbol = "nu_tau"; name_ru = "тау-нейтрино"
    mass_MeV = 0.0; mass_kg = 0.0
    charge_e = 0.0; spin = 0.5; stable = True
    lepton = +1; lepton_flavor = {"tau": +1}
    isospin = 0.5; isospin_z = +0.5
    em = False; parity = -1


# =============================================================================
# ФОТОН (13-й класс)
# =============================================================================
class Photon(Particle):
    __slots__ = ()
    symbol = "gamma"; name_ru = "фотон"
    mass_kg = 0.0; mass_MeV = 0.0
    charge_e = 0.0; spin = 1.0; stable = True
    isospin = 0.0; isospin_z = 0.0            # исправлено: было I=1
    parity = -1

    @property
    def wavelength_nm(self) -> float:
        """λ = hc/E по кинетической (=полной) энергии фотона, нм (вакуум)."""
        if self.e_kin_eV <= 0:
            return float("inf")
        return HC_EV_NM / self.e_kin_eV

    @classmethod
    def from_wavelength_nm(cls, lam_nm: float, pos=(0.0, 0.0, 0.0),
                           direction=(1.0, 0.0, 0.0)) -> "Photon":
        """Создать фотон с энергией E = hc/λ и импульсом p = E/c по направлению."""
        e_eV = 1239.841984 / lam_nm
        n = math.sqrt(sum(d * d for d in direction)) or 1.0
        p_mag = e_eV * e_charge / c          # p = E/c, кг·м/с
        p = (direction[0] / n * p_mag, direction[1] / n * p_mag,
             direction[2] / n * p_mag)
        ph = cls(pos=pos, momentum=p, e_kin_eV=e_eV)
        return ph


# =============================================================================
# ДОПОЛНИТЕЛЬНЫЕ БОЗОНЫ (для каналов распада и слабых взаимодействий)
# =============================================================================
class Gluon(Particle):
    __slots__ = ()
    symbol = "g"; name_ru = "глюон"
    mass_MeV = 0.0; spin = 1.0; stable = True
    color = "octet"; strong = True; em = False; parity = +1


class WPlusBoson(Particle):
    __slots__ = ()
    symbol = "W+"; name_ru = "W⁺-бозон"
    mass_MeV = 80_379.0; mass_kg = 80_379.0 * MEV_TO_KG
    charge_e = +1.0; spin = 1.0
    lifetime_s = 3.16e-25; stable = False
    parity = +1
    decay_channels = (
        (("e+", "nu_e"), 0.1071), (("mu+", "nu_mu"), 0.1063),
        (("tau+", "nu_tau"), 0.1138), (("u", "d_bar"), 0.316),
        (("c", "s_bar"), 0.357),)


class WMinusBoson(Particle):
    __slots__ = ()
    symbol = "W-"; name_ru = "W⁻-бозон"
    mass_MeV = 80_379.0; mass_kg = 80_379.0 * MEV_TO_KG
    charge_e = -1.0; spin = 1.0
    lifetime_s = 3.16e-25; stable = False
    parity = +1
    decay_channels = (
        (("e-", "nu_e_bar"), 0.1071), (("mu-", "nu_mu_bar"), 0.1063),
        (("tau-", "nu_tau_bar"), 0.1138), (("d", "u_bar"), 0.316),
        (("s", "c_bar"), 0.357),)


class ZBoson(Particle):
    __slots__ = ()
    symbol = "Z0"; name_ru = "Z⁰-бозон"
    mass_MeV = 91_187.6; mass_kg = 91_187.6 * MEV_TO_KG
    charge_e = 0.0; spin = 1.0
    lifetime_s = 3.03e-25; stable = False
    parity = +1
    decay_channels = ((("e-", "e+"), 0.0336), (("mu-", "mu+"), 0.0337),
                      (("tau-", "tau+"), 0.0337), (("nu_e", "nu_e_bar"), 0.0667),
                      (("u", "u_bar"), 0.116), (("d", "d_bar"), 0.156),)


class HiggsBoson(Particle):
    __slots__ = ()
    symbol = "H0"; name_ru = "бозон Хиггса"
    mass_MeV = 125_100.0; mass_kg = 125_100.0 * MEV_TO_KG
    charge_e = 0.0; spin = 0.0
    lifetime_s = 1.56e-22; stable = False
    em = False; parity = +1
    decay_channels = ((("b", "b_bar"), 0.582), (("W+", "W-"), 0.214),
                      (("g", "g"), 0.082), (("tau-", "tau+"), 0.0627),
                      (("Z0", "Z0"), 0.0264), (("gamma", "gamma"), 0.00227),)


# =============================================================================
# РЕЕСТР
# =============================================================================
# 13 фундаментальных классов (точный набор из ТЗ)
FUNDAMENTAL_13 = (
    UpQuark, DownQuark, StrangeQuark, CharmQuark, BottomQuark, TopQuark,
    Electron, Muon, Tau,
    ElectronNeutrino, MuonNeutrino, TauNeutrino,
    Photon,
)
EXTRA_BOSONS = (Gluon, WPlusBoson, WMinusBoson, ZBoson, HiggsBoson)

# Экземпляры-«виды» для быстрого доступа
UP = UpQuark(); DOWN = DownQuark(); STRANGE = StrangeQuark()
CHARM = CharmQuark(); BOTTOM = BottomQuark(); TOP = TopQuark()
ELECTRON = Electron(); MUON = Muon(); TAU = Tau()
NU_E = ElectronNeutrino(); NU_MU = MuonNeutrino(); NU_TAU = TauNeutrino()
PHOTON = Photon()
GLUON = Gluon(); W_PLUS = WPlusBoson(); W_MINUS = WMinusBoson()
Z0 = ZBoson(); HIGGS = HiggsBoson()

PARTICLE_SPECIES = {
    "u": UP, "d": DOWN, "s": STRANGE, "c": CHARM, "b": BOTTOM, "t": TOP,
    "e-": ELECTRON, "mu-": MUON, "tau-": TAU,
    "nu_e": NU_E, "nu_mu": NU_MU, "nu_tau": NU_TAU,
    "gamma": PHOTON, "g": GLUON, "W+": W_PLUS, "W-": W_MINUS,
    "Z0": Z0, "H0": HIGGS,
    "e+": ELECTRON, "mu+": MUON, "tau+": TAU, "u_bar": UP, "d_bar": DOWN,
    "s_bar": STRANGE, "c_bar": CHARM, "b_bar": BOTTOM, "t_bar": TOP,
    "nu_e_bar": NU_E, "nu_mu_bar": NU_MU, "nu_tau_bar": NU_TAU,
}
_ANTI_SUFFIX = ("+", "_bar")


def make_particle(symbol: str, pos=(0.0, 0.0, 0.0),
                  momentum=(0.0, 0.0, 0.0), e_kin_eV: float = 0.0) -> Particle:
    """Создать живой экземпляр частицы по символу (с учётом античастиц)."""
    anti = False
    base = symbol
    if symbol.endswith("_bar"):
        anti, base = True, symbol[:-4]
    elif symbol in ("e+", "mu+", "tau+"):
        anti, base = True, symbol[:-1] + "-"
    species = PARTICLE_SPECIES[base]
    return species.__class__(pos=pos, momentum=momentum, anti=anti,
                             e_kin_eV=e_kin_eV)


# =============================================================================
# ПРОВЕРКА ЗАКОНОВ СОХРАНЕНИЯ (исполняемая, используется движком)
# =============================================================================
def sum_quantum(particles, key: str) -> float:
    total = 0.0
    for p in particles:
        q = p.qn()[key]
        if isinstance(q, dict):
            for v in q.values():
                total += v
        else:
            total += q
    return total


def check_conservation(products, reactants) -> tuple[bool, list[str]]:
    """Проверяет Q, B, L, L_e, L_μ, L_τ, S, C, B′, T до и после процесса."""
    violations = []
    for key, tol in (("charge_e", 1e-9), ("baryon", 1e-9), ("lepton", 1e-9),
                     ("strangeness", 1e-9), ("charm", 1e-9),
                     ("bottomness", 1e-9), ("topness", 1e-9)):
        d = abs(sum_quantum(products, key) - sum_quantum(reactants, key))
        if d > tol:
            violations.append(f"{key}: Δ={d:.3e}")
    for flav in ("e", "mu", "tau"):
        r = sum(p.qn()["lepton_flavor"].get(flav, 0) for p in reactants)
        q = sum(p.qn()["lepton_flavor"].get(flav, 0) for p in products)
        if abs(r - q) > 1e-9:
            violations.append(f"L_{flav}: Δ={q - r:.3e}")
    return (len(violations) == 0), violations


def check_hypercharge(p: Particle) -> bool:
    """Gell-Mann–Nishijima: Q = I₃ + Y/2."""
    q = p.qn()
    return abs(q["charge_e"] - (q["isospin_z"] + p.hypercharge / 2)) < 1e-9
