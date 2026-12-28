"""Компактный SMILES-парсер (подмножество): атомы, связи − = #, ветвление (),
кольца через цифры, заряды. Покрывает H2O→O, CH4→C, CCO, CC(=O)O, c1ccccc1,
[Na+], [Cl-] и т.п. Полный синтаксис (стереохимия, ароматические символы
в кольцах) — вне рамок; неподдерживаемые токены явно помечаются.
"""
from __future__ import annotations
import re

# периодическая таблица-подмножество для органики/неорганики
_ATOMS = {}


class SmilesError(ValueError):
    pass


class SmilesMolecule:
    """Промежуточное представление: атомы (символ, заряд) + связи (i,j,порядок)."""

    def __init__(self):
        self.atoms = []          # [(symbol, charge)]
        self.bonds = []          # [(i, j, order, aromatic)]

    @property
    def formula(self) -> str:
        cnt = {}
        for s, q in self.atoms:
            cnt[s] = cnt.get(s, 0) + 1
        hill = ""
        if "C" in cnt:
            hill += "C" + (str(cnt.pop("C")) if cnt["C"] > 1 else "")
            if "H" in cnt:
                hill += "H" + (str(cnt.pop("H")) if cnt["H"] > 1 else "")
        for s in sorted(cnt):
            hill += s + (str(cnt[s]) if cnt[s] > 1 else "")
        charge = sum(q for _, q in self.atoms)
        if charge > 0:
            hill += "+" if charge == 1 else f"+{charge}"
        elif charge < 0:
            hill += "-" if charge == -1 else f"{charge}"
        return hill


def parse_smiles(smiles: str) -> SmilesMolecule:
    """Разбор SMILES-строки (подмножество)."""
    mol = SmilesMolecule()
    stack = []
    prev = None
    pending_order = 0
    ring = {}
    aromatic_prev = False
    i = 0
    n = len(smiles)
    while i < n:
        ch = smiles[i]
        if ch == "(":
            stack.append(prev)
            i += 1
            continue
        if ch == ")":
            if not stack:
                raise SmilesError(f"Лишняя ')' в позиции {i}")
            prev = stack.pop()
            i += 1
            continue
        if ch in "=#":
            pending_order = 2 if ch == "=" else 3
            i += 1
            continue
        if ch == "-":
            pending_order = 1
            i += 1
            continue
        if ch.isdigit():
            rtag = ch
            if rtag in ring:
                j, order = ring.pop(rtag)
                mol.bonds.append((prev, j, order or 1, aromatic_prev))
            else:
                ring[rtag] = (prev, pending_order or 1)
            pending_order = 0
            aromatic_prev = False
            i += 1
            continue
        if ch == "[":
            m = re.match(r"\[([A-Z][a-z]?)([+-]?\d*)\]", smiles[i:])
            if not m:
                raise SmilesError(f"Некорректный атом в [] на позиции {i}")
            sym, q = m.group(1), m.group(2)
            charge = int(q) if q else 0
            mol.atoms.append((sym, charge))
            cur = len(mol.atoms) - 1
            i += m.end()
        elif ch.isupper() or (ch == "c" or ch == "n" or ch == "o" or ch == "s"):
            aromatic = ch.islower()
            sym = ch.upper()
            mol.atoms.append((sym, 0))
            cur = len(mol.atoms) - 1
            aromatic_prev = aromatic
            i += 1
        else:
            raise SmilesError(f"Неподдерживаемый символ {ch!r} на позиции {i}")
        if prev is not None:
            order = pending_order or (1.5 if aromatic_prev else 1)
            mol.bonds.append((prev, cur, order, aromatic_prev))
        prev = cur
        pending_order = 0
    return mol


def smiles_to_formula(smiles: str) -> str:
    return parse_smiles(smiles).formula
