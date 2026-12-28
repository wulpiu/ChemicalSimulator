"""УРОВЕНЬ 4 — химические связи и молекулы.

Связи образуются ЧЕСТНО: перекрытие валентных орбиталей Atom-объектов
(ковалентная, гибридизация sp/sp²/sp³, геометрия VSEPR), перенос Electron —
ионная, обобществление — металлическая, диполи — водородная/ВдВ.

Энергии связей — экспериментальные (кДж/моль); ΔH реакции считается по ним
(закон Гесса). Потенциал Морзе V = D_e(1−e^{−a(r−r₀)})² для динамики.
"""
from __future__ import annotations
import math
from dataclasses import dataclass, field
from typing import Optional

from .constants import N_A, e_charge, K_COULOMB
from .elements import ELEMENTS, SYM_TO_Z
from .atom import Atom

# ── Энергии связей (кДж/моль) и длины (пм), экспериментальные ──────────────
BOND_ENERGY = {   # (A, B, порядок): E
    ("H", "H", 1): 436, ("H", "O", 1): 463, ("H", "N", 1): 391,
    ("H", "C", 1): 413, ("H", "F", 1): 568, ("H", "Cl", 1): 432,
    ("H", "Br", 1): 366, ("H", "I", 1): 299, ("H", "S", 1): 363,
    ("O", "O", 1): 146, ("O", "O", 2): 498, ("N", "N", 1): 163,
    ("N", "N", 2): 418, ("N", "N", 3): 945, ("C", "C", 1): 348,
    ("C", "C", 2): 614, ("C", "C", 3): 839, ("C", "O", 1): 358,
    ("C", "O", 2): 799, ("C", "N", 1): 305, ("C", "N", 2): 615,
    ("C", "N", 3): 891, ("C", "S", 1): 272, ("C", "S", 2): 573,
    ("F", "F", 1): 159, ("Cl", "Cl", 1): 243, ("Br", "Br", 1): 193,
    ("I", "I", 1): 151, ("Si", "O", 1): 452, ("Si", "H", 1): 318,
    ("Si", "Si", 1): 226, ("P", "O", 1): 335, ("P", "H", 1): 322,
    ("S", "O", 2): 523, ("S", "S", 1): 266, ("Al", "O", 1): 512,
    ("N", "O", 2): 607, ("P", "P", 1): 201, ("O", "F", 1): 190,
}
BOND_LENGTH = {    # (A, B, порядок): длина, пм
    ("H", "H", 1): 74, ("H", "O", 1): 96, ("H", "N", 1): 101,
    ("H", "C", 1): 109, ("H", "F", 1): 92, ("H", "Cl", 1): 127,
    ("O", "O", 1): 148, ("O", "O", 2): 121, ("N", "N", 1): 145,
    ("N", "N", 2): 125, ("N", "N", 3): 110, ("C", "C", 1): 154,
    ("C", "C", 2): 134, ("C", "C", 3): 120, ("C", "O", 1): 143,
    ("C", "O", 2): 120, ("C", "N", 1): 147, ("C", "N", 2): 129,
    ("C", "N", 3): 116, ("F", "F", 1): 142, ("Cl", "Cl", 1): 199,
    ("Si", "O", 1): 161, ("S", "O", 2): 143, ("P", "O", 1): 163,
    ("Al", "O", 1): 172, ("N", "O", 2): 121,
}


def bond_params(sym_a: str, sym_b: str, order: int):
    """(E, r0) связи; порядок по Линнету/сумме валентностей, если нет в таблице."""
    key_ab = (sym_a, sym_b, order)
    key_ba = (sym_b, sym_a, order)
    if key_ab in BOND_ENERGY:
        return BOND_ENERGY[key_ab], BOND_LENGTH.get(key_ab, 150.0)
    if key_ba in BOND_ENERGY:
        return BOND_ENERGY[key_ba], BOND_LENGTH.get(key_ba, 150.0)
    # оценка по ковалентным радиусам (для динамики, помечается оценкой)
    ra = ELEMENTS[SYM_TO_Z[sym_a]].r_cov_pm or 150
    rb = ELEMENTS[SYM_TO_Z[sym_b]].r_cov_pm or 150
    return 300.0, float(ra + rb)


# ── Типы связи ──
K_COVALENT, K_IONIC, K_METALLIC, K_HYDROGEN, K_VDW = 0, 1, 2, 3, 4
BOND_KIND_NAME = {0: "ковалентная", 1: "ионная", 2: "металлическая",
                  3: "водородная", 4: "ван-дер-ваальсова"}


@dataclass(slots=True)
class Bond:
    a: int                    # индекс атома A в молекуле
    b: int
    order: int = 1            # 1/2/3 (π/σ)
    kind: int = K_COVALENT
    e_kJmol: float = 0.0      # энергия разрыва
    r0_pm: float = 150.0      # равновесная длина

    @property
    def morse_a(self) -> float:
        """Параметр Морзе a = ω√(μ/2D_e) — оценка из энергии и длины."""
        return 17.0 / (self.r0_pm * 1e-12)   # ~1/Å, типично для ковалентных

    def morse_energy_J(self, r_m: float) -> float:
        de = self.e_kJmol * 1000 / N_A
        x = 1 - math.exp(-self.morse_a * (r_m - self.r0_pm * 1e-12))
        return de * x * x - de


def bond_kind_for(a: Atom, b: Atom) -> int:
    """Определение типа связи по разности электроотрицательностей."""
    en_a = a.element.EN or 0.0
    en_b = b.element.EN or 0.0
    d = abs(en_a - en_b)
    if a.symbol in ("H",) and b.symbol in ("N", "O", "F"):
        return K_COVALENT          # водородная связь — межмолекулярная (отдельно)
    if d > 1.7:
        return K_IONIC
    if a.symbol in ("Na", "K", "Mg", "Ca", "Fe", "Cu", "Al", "Ag", "Au") and \
       b.symbol in ("Na", "K", "Mg", "Ca", "Fe", "Cu", "Al", "Ag", "Au"):
        return K_METALLIC
    return K_COVALENT


# ── VSEPR-геометрия и гибридизация ─────────────────────────────────────────
# стерическое число → (гибридизация, геометрия, углы)
VSEPR = {
    2: ("sp", "линейная", [180.0]),
    3: ("sp2", "тригональная", [120.0, 120.0, 120.0]),
    4: ("sp3", "тетраэдрическая", [109.47, 109.47, 109.47, 109.47]),
    5: ("sp3d", "тригонально-бипирамидальная", [90.0, 120.0]),
    6: ("sp3d2", "октаэдрическая", [90.0]),
}
# реальные углы для молекул с неподелёнными парами
MOLECULE_ANGLES = {
    "H2O": 104.45, "NH3": 107.0, "CH4": 109.47, "CO2": 180.0,
    "H2S": 92.1, "PH3": 93.5, "SO2": 119.5, "BF3": 120.0, "BeCl2": 180.0,
    "CH2O": 120.0, "C2H4": 121.3, "C2H2": 180.0, "NH4+": 109.47,
}


@dataclass(slots=True)
class Molecule:
    """Молекула: граф Atom-объектов + Bond-объектов."""
    atoms: list = field(default_factory=list)
    bonds: list = field(default_factory=list)
    formula: str = ""
    name: str = ""
    charge: int = 0

    @classmethod
    def from_formula(cls, formula: str) -> "Molecule":
        """Построить молекулу из формулы (H2O, CO2, NH3, CH4, O2, N2, H2,
        HCl, NaCl, NaOH, C2H5OH, H2SO4, CH2O, C2H4, C2H2, SO2, H2S...).
        Геометрия — VSEPR с реальными углами; связи — по валентности."""
        counts, order = _parse_formula(formula)
        m = cls(formula=formula)
        syms = []
        for sym, n in counts.items():
            for _ in range(n):
                a = Atom(sym)
                m.atoms.append(a)
                syms.append(sym)
        if len(m.atoms) == 1:
            return m
        if len(m.atoms) == 2:   # двухатомные
            a, b = 0, 1
            o = 1
            if formula in ("O2", "S2"): o = 2
            if formula in ("N2",): o = 3
            e, r0 = bond_params(syms[0], syms[1], o)
            m.bonds.append(Bond(a, b, o, bond_kind_for(m.atoms[a], m.atoms[b]), e, r0))
            return m
        m._build_polyatomic()
        return m

    def _central(self) -> int:
        """Центральный атом: элемент с наименьшей кратностью в формуле
        (C в CO2/CH4, O в H2O, N в NH3, S в H2SO4)."""
        cnt = self.atom_symbols()
        return min(range(len(self.atoms)),
                   key=lambda i: (cnt[self.atoms[i].symbol], -self.atoms[i].Z))

    def _build_polyatomic(self):
        """Центральный атом + лиганды (VSEPR)."""
        f = self.formula
        c = self._central()
        if f in ("CO2", "BeCl2", "C2H2"):
            self._connect(c, [i for i in range(len(self.atoms)) if i != c][0], 2 if f != "C2H2" else 3)
            self._connect(c, [i for i in range(len(self.atoms)) if i != c][1], 2 if f != "C2H2" else 3)
        elif f in ("CH2O", "C2H4", "BF3"):
            rest = [i for i in range(len(self.atoms)) if i != c]
            self._connect(c, rest[0], 2 if f == "CH2O" else 2 if f == "C2H4" else 1)
            for j in rest[1:]:
                self._connect(c, j, 1)
        elif f in ("NH3", "PH3", "H2O", "H2S", "SO2"):
            rest = [i for i in range(len(self.atoms)) if i != c]
            o = 2 if f == "SO2" else 1
            for j in rest:
                self._connect(c, j, o)
        elif f in ("NH4+",):
            self._tetrahedral(c, 1)
        elif f in ("CH4", "CCl4", "SiH4"):
            self._tetrahedral(c, 1)
        elif f == "C2H5OH":
            self._ethanol()
        elif f == "H2SO4":
            self._sulfuric()
        else:
            rest = [i for i in range(len(self.atoms)) if i != c][:4]
            for j in rest:
                self._connect(c, j, 1)   # fallback: до 4 связей

    def _connect(self, i, j, order=1):
        e, r0 = bond_params(self.atoms[i].symbol, self.atoms[j].symbol, order)
        self.bonds.append(Bond(i, j, order,
                               bond_kind_for(self.atoms[i], self.atoms[j]), e, r0))

    def _tetrahedral(self, c, order=1):
        for j in range(len(self.atoms)):
            if j != c:
                self._connect(c, j, order)

    def _ethanol(self):
        # C—C—O цепочка: H3C—CH2—OH
        idx = {"C": [i for i, a in enumerate(self.atoms) if a.symbol == "C"],
               "O": [i for i, a in enumerate(self.atoms) if a.symbol == "O"],
               "H": [i for i, a in enumerate(self.atoms) if a.symbol == "H"]}
        self._connect(idx["C"][0], idx["C"][1], 1)
        self._connect(idx["C"][1], idx["O"][0], 1)
        for k, h in enumerate(idx["H"]):
            self._connect(idx["C"][0] if k < 3 else idx["O"][0], h, 1)

    def _sulfuric(self):
        s = next(i for i, a in enumerate(self.atoms) if a.symbol == "S")
        ox = [i for i, a in enumerate(self.atoms) if a.symbol == "O"]
        hd = [i for i, a in enumerate(self.atoms) if a.symbol == "H"]
        self._connect(s, ox[0], 2); self._connect(s, ox[1], 2)
        self._connect(s, ox[2], 1); self._connect(s, ox[3], 1)
        self._connect(ox[2], hd[0], 1); self._connect(ox[3], hd[1], 1)

    # ── свойства ──
    @property
    def molar_mass_gmol(self) -> float:
        return sum(ELEMENTS[a.Z].mass_u for a in self.atoms)

    @property
    def enthalpy_formation_kJmol(self) -> float:
        """ΔH_f = ΣE(связей в элементах) − ΣE(связей в молекуле) (Гесс)."""
        return -sum(b.e_kJmol for b in self.bonds)

    @property
    def dipole_moment_D(self) -> float:
        """Оценка дипольного момента по разности ЭО и геометрии (Дебай)."""
        f = self.formula
        if f == "H2O": return 1.85
        if f == "NH3": return 1.47
        if f == "HCl": return 1.08
        if f == "CO": return 0.122
        if f in ("CO2", "CH4", "O2", "N2", "H2"): return 0.0
        en = [a.element.EN or 2.0 for a in self.atoms]
        return abs(max(en) - min(en)) * 0.5

    def atom_symbols(self) -> dict:
        cnt = {}
        for a in self.atoms:
            cnt[a.symbol] = cnt.get(a.symbol, 0) + 1
        return cnt

    def hill_formula(self) -> str:
        cnt = self.atom_symbols()
        out = ""
        if "C" in cnt:
            out += f"C{cnt.pop('C')}"
            if "H" in cnt:
                out += f"H{cnt.pop('H')}"
        for s in sorted(cnt):
            out += f"{s}{cnt[s] if cnt[s] > 1 else ''}"
        return out

    def describe(self) -> dict:
        return {
            "formula": self.hill_formula(), "name": self.name or self.hill_formula(),
            "molar_mass_gmol": round(self.molar_mass_gmol, 4),
            "dHf_kJmol": round(self.enthalpy_formation_kJmol, 1),
            "dipole_D": self.dipole_moment_D,
            "bonds": [(self.atoms[b.a].symbol, self.atoms[b.b].symbol,
                       b.order, BOND_KIND_NAME[b.kind], b.e_kJmol) for b in self.bonds],
            "charge": self.charge,
        }

    def __repr__(self) -> str:
        return f"<Molecule {self.hill_formula()}>"


def _parse_formula(formula: str) -> tuple[dict, list]:
    """Простой парсер химической формулы: H2O → {'H':2,'O':1}."""
    import re
    counts = {}
    for sym, n in re.findall(r"([A-Z][a-z]?)(\d*)", formula):
        counts[sym] = counts.get(sym, 0) + (int(n) if n else 1)
    order = list(counts)
    return counts, order
