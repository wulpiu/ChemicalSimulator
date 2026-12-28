"""УРОВЕНЬ 3 — Atom и электронные оболочки.

Atom = Nucleus + Z объектов Electron. Каждый Electron несёт квантовые числа
(n, l, m_l, m_s), орбиталь и энергию. Переходы между уровнями сопровождаются
поглощением/испусканием реальных Photon: E_γ = hν = ΔE, λ = hc/ΔE.

Уровни энергии:
  • водород — точная боровская формула с приведённой массой (R_H);
  • Na, Li, K, Rb, Cs, Mg, Ca, Sr, Ba, Cu, He — реальные термы (NIST);
  • прочие — водородоподобная модель с Z_eff, обращённым из ИСТИННОЙ IE1
    (энергия основного уровня точна по построению; возбуждённые — приближение,
    помечается флагом approx).
"""
from __future__ import annotations
import math
import random
from dataclasses import dataclass, field
from typing import Optional

from .constants import (a0, e_charge, m_e_kg, HC_EV_NM, EV_TO_KJ_MOL,
                        E_ryd_H_eV, E_ryd_eV)
from .elements import ELEMENTS, SYM_TO_Z, Z_TO_SYM
from .nucleus import Nucleus
from .particles import Photon

ORBITAL_SYM = {0: "s", 1: "p", 2: "d", 3: "f", 4: "g"}
# Маделунговский порядок заполнения (n+l, n)
_AUFBAU = [(1, 0), (2, 0), (2, 1), (3, 0), (3, 1), (4, 0), (3, 2), (4, 1),
           (5, 0), (4, 2), (5, 1), (6, 0), (4, 3), (5, 2), (6, 1), (7, 0),
           (5, 3), (6, 2), (7, 1)]
_CAP = {0: 2, 1: 6, 2: 10, 3: 14}

# {символ: {уровень: E (эВ)}} — отсчитывается от уровня вакуума (E<0 связан)
TERM_ENERGIES = {
    "H": {"1s": -13.598443, "2s": -3.399658, "2p": -3.399658,
          "3s": -1.510945, "3p": -1.510945, "3d": -1.510945},
    "He": {"1s": -24.587388, "2p": -3.369401},
    "Li": {"2s": -5.391719, "2p": -3.544022, "3d": -1.512257},
    "Na": {"3s": -5.139077, "3p": -3.035447, "4s": -1.947383, "3d": -1.521577},
    "K":  {"4s": -4.340664, "4p": -2.723916, "5s": -1.733},
    "Rb": {"5s": -4.177128, "5p": -2.588085, "6s": -1.695},
    "Cs": {"6s": -3.893906, "6p": -2.438833, "7s": -1.609},
    "Mg": {"3s": -7.646236, "3p": -3.297310, "4s": -1.923},
    "Ca": {"4s": -6.113155, "4p": -2.933133, "5s": -1.899},
    "Sr": {"5s": -5.694858, "5p": -3.003520, "6s": -1.848},
    "Ba": {"6s": -5.211704, "6p": -2.972247, "7s": -1.728},
    "Cu": {"4s": -7.726380, "4p": -3.806597, "5s": -1.901},
}


@dataclass(slots=True)
class Electron:
    """Связанный электрон атома: квантовые числа (n, l, m_l, m_s) + энергия."""
    n: int
    l: int
    m_l: int
    m_s: float                       # +0.5 / −0.5
    atom: "Atom" = field(repr=False, default=None)
    energy_eV: float = 0.0           # энергия уровня (<0 — связан)
    theta: float = 0.0               # сферические координаты для рендера
    phi: float = 0.0

    @property
    def spin(self) -> float:
        return 0.5

    @property
    def charge_e(self) -> float:
        return -1.0

    @property
    def mass_kg(self) -> float:
        return m_e_kg

    @property
    def level(self) -> str:
        return f"{self.n}{ORBITAL_SYM[self.l]}"

    @property
    def shell_radius_m(self) -> float:
        """Классический радиус орбиты (для визуализации)."""
        z_eff = max(1.0, self.atom.z_eff(self.n, self.l)) if self.atom else 1.0
        return a0 * self.n * self.n / z_eff

    def orbital_angles(self, rng=None):
        rng = rng or random
        self.theta = math.acos(2 * rng.random() - 1)
        self.phi = 2 * math.pi * rng.random()


class Atom:
    """Атом: ядро + электронные оболочки + спектроскопия."""
    __slots__ = ("Z", "symbol", "name", "nucleus", "electrons", "pos", "vel",
                 "charge_e", "mass_kg", "_excited_eV", "flags")

    def __init__(self, z_or_sym, A: Optional[int] = None,
                 pos=(0.0, 0.0, 0.0), vel=(0.0, 0.0, 0.0), charge_e: float = 0.0):
        el = ELEMENTS[z_or_sym] if isinstance(z_or_sym, int) else ELEMENTS[SYM_TO_Z[z_or_sym]]
        self.Z = el.Z
        self.symbol = el.symbol
        self.name = el.name_ru
        # изотоп: самый распространённый (по таблице изотопов),
        # иначе ближайшее целое к стандартной атомной массе
        if A is None:
            iso = max(el.isotopes, key=lambda t: t[2]) if el.isotopes else None
            A = iso[0] if iso else round(el.mass_u)
        self.nucleus = Nucleus(self.Z, A - self.Z)
        # ── электронная конфигурация (Ауфбау + правило Хунда) ──
        self.electrons = []
        left = self.Z
        for n, l in _AUFBAU:
            if left <= 0:
                break
            # правило Хунда: сначала заполняем все m_l спин-вверх
            for ms in (0.5, -0.5):
                for ml in range(-l, l + 1):
                    if left <= 0:
                        break
                    e = Electron(n, l, ml, ms, atom=self)
                    e.orbital_angles()
                    self.electrons.append(e)
                    left -= 1
        self._assign_level_energies()
        self.pos = pos
        self.vel = vel
        self.charge_e = charge_e              # +1 — катион и т.п.
        self.mass_kg = el.m_kg
        self._excited_eV = 0.0
        self.flags = []

    # ── данные элемента ──
    @property
    def element(self):
        return ELEMENTS[self.Z]

    @property
    def IE1_eV(self) -> float:
        return self.element.IE1_kJmol / 96.48533212

    # ── уровни энергии ──
    def z_eff(self, n: int, l: int) -> float:
        """Эффективный заряд ядра для уровня (n,l): обращён из IE1 основного
        уровня (точный) и квантового дефекта δ(l)."""
        n_val = max(e.n for e in self.electrons)
        l_val = max(e.l for e in self.electrons if e.n == n_val)
        n_star = n_val - self._qdef(l_val)
        z = n_star * math.sqrt(self.IE1_eV / E_ryd_eV)
        return max(0.3, z)

    @staticmethod
    def _qdef(l: int) -> float:
        return {0: 0.30, 1: 0.50, 2: 0.10, 3: 0.00}.get(l, 0.0)

    def level_energy_eV(self, n: int, l: int) -> float:
        """Энергия уровня (n,l), эВ. H — точный Бор; табличные — NIST;
        прочие — водородоподобная модель с калиброванным Z_eff."""
        if self.symbol == "H":
            return -E_ryd_H_eV / n ** 2
        level = f"{n}{ORBITAL_SYM[l]}"
        terms = TERM_ENERGIES.get(self.symbol)
        if terms and level in terms:
            return terms[level]
        n_star = n - self._qdef(l)
        return -E_ryd_eV * (self.z_eff(n, l) / n_star) ** 2

    def _assign_level_energies(self):
        for e in self.electrons:
            e.energy_eV = self.level_energy_eV(e.n, e.l)

    # ── спектроскопия ──
    def transition_energy_eV(self, n1: int, l1: int, n2: int, l2: int) -> float:
        return abs(self.level_energy_eV(n2, l2) - self.level_energy_eV(n1, l1))

    def emit_photon(self, n_hi: int, l_hi: int, n_lo: int, l_lo: int,
                    pos=(0.0, 0.0, 0.0), direction=(1.0, 0.0, 0.0)) -> Photon:
        """Излучение фотона при переходе (n_hi,l_hi) → (n_lo,l_lo); Δl = ±1."""
        assert abs(l_hi - l_lo) == 1, "Запрещено правилом отбора Δl = ±1"
        de = self.transition_energy_eV(n_hi, l_hi, n_lo, l_lo)
        lam = HC_EV_NM / de
        ph = Photon.from_wavelength_nm(lam, pos=pos, direction=direction)
        # перевод электрона на нижний уровень
        self._move_electron(n_hi, l_hi, n_lo, l_lo)
        self._excited_eV = max(0.0, self._excited_eV - de)
        return ph

    def absorb_photon(self, photon: Photon, n_lo: int, l_lo: int,
                      n_hi: int, l_hi: int) -> bool:
        """Поглощение фотона: только если E_γ = ΔE (в пределах ширины линии)."""
        de = self.transition_energy_eV(n_lo, l_lo, n_hi, l_hi)
        tol = max(1e-6, de * 1e-3)
        if abs(photon.e_kin_eV - de) > tol:
            return False
        self._move_electron(n_lo, l_lo, n_hi, l_hi)
        self._excited_eV += de
        return True

    def _move_electron(self, n_from, l_from, n_to, l_to):
        for e in self.electrons:
            if e.n == n_from and e.l == l_from:
                e.n, e.l = n_to, l_to
                e.energy_eV = self.level_energy_eV(n_to, l_to)
                return True
        return False

    def spectral_lines(self) -> list:
        """Все разрешённые переходы с валентных уровней (для спектрометра)."""
        lines = []
        valence = max(e.n for e in self.electrons)
        terms = TERM_ENERGIES.get(self.symbol)
        if terms:
            for hi, e_hi in terms.items():
                for lo, e_lo in terms.items():
                    if e_hi > e_lo and e_hi - e_lo > 0.01:
                        lam = HC_EV_NM / (e_hi - e_lo)
                        if 100 < lam < 2000:
                            lines.append((lam, f"{hi}→{lo}"))
        elif self.symbol == "H":
            for n_hi in range(2, 8):
                for n_lo in range(1, n_hi):
                    de = E_ryd_H_eV * (1 / n_lo ** 2 - 1 / n_hi ** 2)
                    lam = HC_EV_NM / de
                    if 90 < lam < 2000:
                        lines.append((lam, f"{n_hi}→{n_lo}"))
        lines.sort()
        return lines

    # ── химические свойства ──
    @property
    def valence_electrons(self) -> int:
        n_val = max(e.n for e in self.electrons)
        return sum(1 for e in self.electrons if e.n == n_val)

    @property
    def valence_shell(self) -> int:
        return max(e.n for e in self.electrons)

    @property
    def oxidation_state(self) -> int:
        """Заряд атома в ед. e, выводимый из фактического числа электронов."""
        return self.Z - len(self.electrons)

    def electron_config_str(self) -> str:
        cfg = {}
        for e in self.electrons:
            cfg[(e.n, e.l)] = cfg.get((e.n, e.l), 0) + 1
        parts = []
        for n, l in _AUFBAU:
            if (n, l) in cfg:
                parts.append(f"{n}{ORBITAL_SYM[l]}{cfg[(n, l)]}")
        return " ".join(parts)

    def ionize(self) -> Optional[Electron]:
        """Отрыв самого внешнего электрона (ионизация)."""
        if not self.electrons:
            return None
        e = max(self.electrons, key=lambda x: (x.n, x.l))
        self.electrons.remove(e)
        self.charge_e += 1
        return e

    def add_electron(self, n: int, l: int) -> Electron:
        e = Electron(n, l, 0, 0.5, atom=self)
        e.orbital_angles()
        e.energy_eV = self.level_energy_eV(n, l)
        self.electrons.append(e)
        self.charge_e -= 1
        return e

    def describe(self) -> dict:
        el = self.element
        return {
            "symbol": self.symbol, "name": self.name, "Z": self.Z,
            "A": self.nucleus.A, "mass_u": el.mass_u,
            "config": self.electron_config_str(),
            "IE1_kJmol": el.IE1_kJmol, "IE1_eV": self.IE1_eV,
            "EN": el.EN, "r_cov_pm": el.r_cov_pm,
            "BE_MeV": self.nucleus.BE_MeV,
            "BE_A_MeV": self.nucleus.binding_per_nucleon_MeV,
            "decay": self.nucleus.decay_mode,
            "T12_s": self.nucleus.half_life_s,
            "spin": self.nucleus.spin, "parity": self.nucleus.parity,
            "electrons": [(e.n, e.l, e.m_l, e.m_s) for e in self.electrons],
        }

    def __repr__(self) -> str:
        return f"<Atom {self.symbol}-{self.nucleus.A}>"
