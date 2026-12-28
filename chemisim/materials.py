"""УРОВЕНЬ 4 — материаловедение: кристаллические решётки, фазы, аллотропия.

Самосборка атомов при охлаждении → реальные решётки (ОЦК, ГЦК, ГПУ, алмазная,
ионная NaCl/CsCl, молекулярная) с расчётом плотности из параметров ячейки
(ρ = n·M/(V_cell·N_A)). Аллотропия: графит/алмаз, белый/красный фосфор.
Сплавы: замещение/внедрение (сталь, бронза, латунь, дюраль) с плотностью
по правилу смешения.
"""
from __future__ import annotations
import math
from dataclasses import dataclass, field
from typing import Optional

from .constants import N_A, u_kg
from .elements import ELEMENTS, SYM_TO_Z

# ── Решётки по умолчанию и параметры ячейки (нм) ───────────────────────────
BCC = "bcc"; FCC = "fcc"; HCP = "hcp"; DIAMOND = "diamond"; SIMPLE = "simple"
NACL = "nacl"; CSCL = "cscl"; GRAPHITE = "graphite"; MOLECULAR = "molecular"

DEFAULT_LATTICE = {
    "Li": BCC, "Na": BCC, "K": BCC, "Rb": BCC, "Cs": BCC,
    "Fe": BCC, "Cr": BCC, "W": BCC, "Mo": BCC, "V": BCC, "Nb": BCC, "Ta": BCC,
    "Cu": FCC, "Al": FCC, "Ni": FCC, "Ag": FCC, "Au": FCC, "Pt": FCC,
    "Pb": FCC, "Rh": FCC, "Ir": FCC, "Pd": FCC, "Ca": FCC, "Sr": FCC,
    "Mg": HCP, "Zn": HCP, "Ti": HCP, "Co": HCP, "Zr": HCP, "Be": HCP,
    "C": GRAPHITE, "Si": DIAMOND, "Ge": DIAMOND, "Sn": DIAMOND,
    "P": MOLECULAR, "S": MOLECULAR, "I": MOLECULAR, "H": MOLECULAR,
    "He": MOLECULAR, "Ne": MOLECULAR, "Ar": MOLECULAR, "Kr": MOLECULAR,
    "Xe": MOLECULAR, "N": MOLECULAR, "O": MOLECULAR, "F": MOLECULAR,
    "Cl": MOLECULAR, "Br": MOLECULAR,
}
LATTICE_CONST_NM = {   # a (для ГПУ: a и c)
    "Li": 0.3510, "Na": 0.4291, "K": 0.5328, "Fe": 0.2866, "Cr": 0.2880,
    "W": 0.3165, "Mo": 0.3147, "V": 0.3028, "Nb": 0.3301, "Ta": 0.3306,
    "Cu": 0.3615, "Al": 0.4049, "Ni": 0.3524, "Ag": 0.4086, "Au": 0.4078,
    "Pt": 0.3924, "Pb": 0.4950, "Rh": 0.3803, "Ir": 0.3839, "Pd": 0.3891,
    "Ca": 0.5588, "Sr": 0.6085, "Mg": 0.3209, "Zn": 0.2665, "Ti": 0.2951,
    "Co": 0.2507, "Zr": 0.3232, "Be": 0.2286, "Si": 0.5431, "Ge": 0.5658,
    "C": 0.3567, "Sn": 0.6489,
}
HCP_C_NM = {"Mg": 0.5211, "Zn": 0.4947, "Ti": 0.4684, "Co": 0.4069,
            "Zr": 0.5148, "Be": 0.3584}
COORDINATION = {BCC: 8, FCC: 12, HCP: 12, DIAMOND: 4, SIMPLE: 6,
                NACL: 6, CSCL: 8, GRAPHITE: 3, MOLECULAR: 12}
ATOMS_PER_CELL = {BCC: 2, FCC: 4, HCP: 2, DIAMOND: 8, SIMPLE: 1,
                  NACL: 4, CSCL: 1, GRAPHITE: 4}


@dataclass(slots=True)
class CrystalLattice:
    kind: str
    a_nm: float
    c_nm: Optional[float] = None
    symbols: tuple = ()               # ('Fe',) или ('Na','Cl') для ионных

    @property
    def coordination(self) -> int:
        return COORDINATION[self.kind]

    def cell_volume_m3(self) -> float:
        a = self.a_nm * 1e-9
        if self.kind == HCP:
            return (math.sqrt(3) / 2) * a * a * (self.c_nm * 1e-9)
        if self.kind == GRAPHITE:
            return (math.sqrt(3) / 2) * a * a * 0.3354e-9 * 2
        return a ** 3

    def density_gcm3(self) -> float:
        """ρ = n_атомов·m_атома / V_ячейки (массы уже атомарные, кг → г/см³)."""
        m_kg = sum(ELEMENTS[SYM_TO_Z[s]].mass_u for s in self.symbols) * u_kg
        n = ATOMS_PER_CELL.get(self.kind, 1)
        return n * m_kg / self.cell_volume_m3() / 1000.0

    def unit_positions(self) -> list:
        """Позиции атомов в элементарной ячейке (в долях a)."""
        if self.kind == BCC:
            return [(0, 0, 0), (0.5, 0.5, 0.5)]
        if self.kind == FCC:
            return [(0, 0, 0), (0.5, 0.5, 0), (0.5, 0, 0.5), (0, 0.5, 0.5)]
        if self.kind == SIMPLE:
            return [(0, 0, 0)]
        if self.kind == DIAMOND:
            base = [(0, 0, 0), (0.5, 0.5, 0), (0.5, 0, 0.5), (0, 0.5, 0.5)]
            return base + [(x + 0.25, y + 0.25, z + 0.25) for x, y, z in base]
        if self.kind == HCP:
            return [(0, 0, 0), (1 / 3, 2 / 3, 0.5)]
        if self.kind == GRAPHITE:
            return [(0, 0, 0), (2 / 3, 1 / 3, 0), (1 / 3, 2 / 3, 0.5),
                    (0, 0, 0.5)]
        if self.kind == NACL:
            return [(0, 0, 0), (0.5, 0.5, 0), (0.5, 0, 0.5), (0, 0.5, 0.5),
                    (0.5, 0, 0), (0, 0.5, 0), (0, 0, 0.5), (0.5, 0.5, 0.5)]
        if self.kind == CSCL:
            return [(0, 0, 0), (0.5, 0.5, 0.5)]
        return [(0, 0, 0)]

    def build_positions(self, nx=3, ny=3, nz=3) -> list:
        """Координаты всех атомов в сверхъячейке nx×ny×nz (нм)."""
        pos = []
        for ix in range(nx):
            for iy in range(ny):
                for iz in range(nz):
                    for ux, uy, uz in self.unit_positions():
                        pos.append(((ix + ux) * self.a_nm,
                                    (iy + uy) * self.a_nm,
                                    (iz + uz) * (self.c_nm or self.a_nm)))
        return pos


def lattice_for(symbols: list) -> CrystalLattice:
    """Подбор решётки: чистое вещество → таблица; соль M_aX_b → NaCl/CsCl;
    сплав металлов → решётка основного компонента."""
    if len(symbols) == 1:
        s = symbols[0]
        kind = DEFAULT_LATTICE.get(s, FCC)
        a = LATTICE_CONST_NM.get(s)
        if a is None:
            el = ELEMENTS[SYM_TO_Z[s]]
            r = el.r_cov_pm or 140
            a = 2 * math.sqrt(2) * r * 1e-3 if kind == FCC else 4 * r * 1e-3 / math.sqrt(3)
        return CrystalLattice(kind, a, HCP_C_NM.get(s), (s,))
    # ионные пары: радиус-отношение → NaCl или CsCl
    metals = ("Li", "Na", "K", "Rb", "Cs", "Mg", "Ca", "Sr", "Ba", "Al", "Fe",
              "Cu", "Ag", "Zn", "Pb", "Sn", "Cr", "Mn", "Co", "Ni", "Cd", "Hg")
    nonmetals = ("F", "Cl", "Br", "I", "O", "S", "Se", "N", "P")
    if any(s in metals for s in symbols) and any(s in nonmetals for s in symbols):
        m = next(s for s in symbols if s in metals)
        x = next(s for s in symbols if s in nonmetals)
        rc = ELEMENTS[SYM_TO_Z(m)].r_cov_pm or 150
        ra = ELEMENTS[SYM_TO_Z(x)].r_cov_pm or 120
        ratio = rc / ra
        if m == "Cs" or ratio > 0.732:
            a = (ELEMENTS[SYM_TO_Z(m)].r_cov_pm + ELEMENTS[SYM_TO_Z(x)].r_cov_pm) * 2e-3 / math.sqrt(3) * 2
            return CrystalLattice(CSCL, a, None, (m, x))
        a = (rc + ra) * 2e-3
        return CrystalLattice(NACL, a, None, (m, x))
    # сплав: решётка первого (основного) металла
    base = next((s for s in symbols if DEFAULT_LATTICE.get(s) in (BCC, FCC, HCP)), symbols[0])
    lat = lattice_for([base])
    return CrystalLattice(lat.kind, lat.a_nm, lat.c_nm, tuple(symbols))


# ── Аллотропия ──────────────────────────────────────────────────────────────
ALLOTROPES = {
    "C": {"графит": CrystalLattice(GRAPHITE, 0.246, None, ("C",)),
          "алмаз": CrystalLattice(DIAMOND, 0.3567, None, ("C",))},
    "P": {"белый": 1.823, "красный": 2.34, "чёрный": 2.69},   # плотности
    "Sn": {"серое": 5.75, "белое": 7.287},
    "Fe": {"α-феррит (ОЦК)": 7.874, "γ-аустенит (ГЦК)": 8.15},
}


def allotrope_info(el_sym: str) -> dict:
    d = {}
    if el_sym in ALLOTROPES:
        for name, v in ALLOTROPES[el_sym].items():
            d[name] = v.density_gcm3() if isinstance(v, CrystalLattice) else v
    return d


# ── Сплавы ──────────────────────────────────────────────────────────────────
ALLOYS = {
    "сталь":       (("Fe", 0.98), ("C", 0.02)),     # углеродистая сталь
    "нержавеющая": (("Fe", 0.70), ("Cr", 0.18), ("Ni", 0.10), ("C", 0.02)),
    "бронза":      (("Cu", 0.88), ("Sn", 0.12)),
    "латунь":      (("Cu", 0.65), ("Zn", 0.35)),
    "дюралюминий": (("Al", 0.935), ("Cu", 0.045), ("Mg", 0.015), ("Mn", 0.005)),
    "мельхиор":    (("Cu", 0.80), ("Ni", 0.20)),
    "припой":      (("Sn", 0.60), ("Pb", 0.40)),
}


def alloy_density(composition: tuple) -> float:
    """Плотность сплава по правилу смешения объёмов (Vegard-приближение)."""
    total_m, total_v = 0.0, 0.0
    for sym, frac in composition:
        el = ELEMENTS[SYM_TO_Z[sym]]
        if el.rho_gcm3:
            total_m += frac * el.mass_u
            total_v += frac * el.mass_u / el.rho_gcm3
    return total_m / total_v if total_v else 0.0


# ── Фазы ────────────────────────────────────────────────────────────────────
def phase_at(el_sym: str, T_K: float) -> str:
    """Агрегатное состояние по T относительно T_melt/T_boil (реальные)."""
    el = ELEMENTS[SYM_TO_Z[el_sym]]
    if T_K > 100_000:
        return "plasma"
    if el.T_boil_K and T_K >= el.T_boil_K:
        return "gas"
    if el.T_melt_K and T_K >= el.T_melt_K:
        return "liquid"
    return "solid"
