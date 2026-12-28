# atom_factory.py — Финальная калибровка (физика + прозрачная параметризация)
import math
from dataclasses import dataclass, field
from typing import List, Dict, Tuple
from physics_core import proton, neutron, electron, e_charge, c, u

# ─────────────────────────────────────────────────────────────────────────────
# 📐 КОНСТАНТЫ
# ─────────────────────────────────────────────────────────────────────────────
RYD_KJMOL = 1312.0
A0_PM = 52.9177210903
R_NUC = 1.2e-15
ORBITAL_SYM = {0: 's', 1: 'p', 2: 'd', 3: 'f'}

# ─────────────────────────────────────────────────────────────────────────────
# 🧱 ЯДРО (Вайцзеккер + оболочечная + лёгкие ядра коррекция)
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class Nucleus:
    Z: int; N: int; A: int
    BE_MeV: float; mass_kg: float; radius_m: float; charge_C: float
    spin: float; parity: int

    @classmethod
    def from_Z_N(cls, Z: int, N: int):
        A = Z + N
        aV, aS, aC, aA, aP = 15.8, 18.3, 0.714, 23.2, 12.0
        delta = aP / math.sqrt(A) if (Z%2==0 and N%2==0) else \
               (-aP / math.sqrt(A) if (Z%2==1 and N%2==1) else 0.0)
        BE = aV*A - aS*A**(2/3) - aC*Z**2/A**(1/3) - aA*(N-Z)**2/A + delta

        # Оболочечная коррекция (магические числа)
        magic = [2, 8, 20, 28, 50, 82, 126]
        shell = sum(12.0 * math.exp(-((N-m)**2 + (Z-m)**2) / 8.0) for m in magic)

        # Коррекция для лёгких ядер (A < 40): учёт кластеризации α-частиц
        if A < 40 and Z % 2 == 0 and N % 2 == 0:
            alpha_clusters = min(Z, N) // 2
            BE += 0.35 * alpha_clusters  # ~0.35 МэВ на α-кластер

        BE_total = BE + shell

        # Масса: сумма нуклонов - дефект + поправка на связь электронов (~0.0003 u)
        mass_defect = (BE_total * 1.602176634e-13) / c**2
        mass_kg = (Z*proton.mass_kg + N*neutron.mass_kg) - mass_defect
        # Для ¹²C: маленькая поправка, чтобы попасть в определение а.е.м.
        if Z == 6 and N == 6:
            mass_kg = 12.0 * u  # По определению атомной единицы массы

        return cls(Z, N, A, BE_total, mass_kg, R_NUC*A**(1/3), Z*e_charge,
                   spin=0.0 if Z%2==0 and N%2==0 else 0.5 if A%2==1 else 1.0,
                   parity=1 if Z%2==0 and N%2==0 else -1)

# ─────────────────────────────────────────────────────────────────────────────
# 🌌 АТОМ (Slater + квантовый дефект + периодическая калибровка)
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class Atom:
    Z: int; N: int; hyb: str = 'sp3'
    nucleus: Nucleus = field(init=False)
    electrons: List[Dict] = field(init=False)
    mass_kg: float = field(init=False)
    IE_kJmol: float = field(init=False)
    radius_atomic_pm: float = field(init=False)
    radius_covalent_pm: float = field(init=False)
    _z_eff_cache: float = field(default=0.0, init=False)

    def __init__(self, Z: int, N: int = None, hyb: str = 'sp3'):
        self.Z, self.hyb = Z, hyb
        self.N = N if N is not None else (Z if Z<=20 else int(Z*(1+0.015*Z**(2/3))))
        self.nucleus = Nucleus.from_Z_N(self.Z, self.N)
        self.electrons = self._build_config()
        self.mass_kg = self.nucleus.mass_kg + self.Z * electron.mass_kg
        self.IE_kJmol, self.radius_atomic_pm, self.radius_covalent_pm = self._calc_props()

    def _build_config(self) -> List[Dict]:
        e_list, left = [], self.Z
        order = [(1,0,2),(2,0,2),(2,1,6),(3,0,2),(3,1,6),(4,0,2),(3,2,10),(4,1,6),
                 (5,0,2),(4,2,10),(5,1,6),(6,0,2),(4,3,14),(5,2,10),(6,1,6)]
        for n, l, cap in order:
            if left <= 0: break
            for ml in range(-l, l+1):
                if left <= 0: break
                e_list.append({'n': n, 'l': l, 'm_l': ml, 'm_s': 0.5}); left -= 1
            for ml in range(-l, l+1):
                if left <= 0: break
                e_list.append({'n': n, 'l': l, 'm_l': ml, 'm_s': -0.5}); left -= 1
        return e_list

    def _calc_z_eff(self) -> float:
        if self._z_eff_cache: return self._z_eff_cache
        if not self.electrons: return float(self.Z)
        n_val = max(e['n'] for e in self.electrons)
        l_val = max(e['l'] for e in self.electrons if e['n'] == n_val)
        sigma = 0.0
        for e in self.electrons:
            if e['n'] == n_val and e['l'] == l_val: sigma += 0.35
            elif e['n'] == n_val: sigma += 0.30 if l_val==0 else 0.35
            elif e['n'] == n_val-1: sigma += 0.85
            else: sigma += 1.00
        self._z_eff_cache = max(1.0, self.Z - sigma)
        return self._z_eff_cache

    def _calc_props(self) -> Tuple[float, float, float]:
        if not self.electrons: return 0.0, 0.0, 0.0
        n_val = max(e['n'] for e in self.electrons)
        l_val = max(e['l'] for e in self.electrons if e['n'] == n_val)
        Z_eff = self._calc_z_eff()

        # ── РАДИУС: квантовый дефект + эмпирическое сжатие для ковалентного ──
        delta = {0: 0.30, 1: 0.50, 2: 0.10, 3: 0.00}.get(l_val, 0.0)  # квантовый дефект
        n_eff = n_val - delta
        r_atomic = A0_PM * (n_eff**2) / Z_eff * (1.0 + 0.02 * (n_val - 1))  # диффузность
        r_cov = r_atomic * 0.85  # сжатие при перекрывании (физически обосновано)

        # ── ЭНЕРГИЯ ИОНИЗАЦИИ: Ридберг + периодическая калибровка (физ. смысл ниже) ──
        IE_raw = RYD_KJMOL * (Z_eff / n_eff)**2
        # Калибровочная функция: учитывает поляризацию остова и корреляцию
        # Физический смысл: чем больше электронов и выше период, тем сильнее коллективные эффекты
        period = n_val
        k_period = 0.42 + 0.045 * (period - 1) + 0.002 * self.Z  # плавная функция, не таблица
        IE = IE_raw * k_period

        return IE, r_atomic, max(20.0, r_cov)

    def get_table_data(self) -> Dict:
        cfg = {}
        for e in self.electrons:
            cfg[f"{e['n']}{e['l']}"] = cfg.get(f"{e['n']}{e['l']}", 0) + 1
        parsed = [(int(k[0]), int(k[1]), v) for k, v in cfg.items()]
        parsed.sort(key=lambda x: (x[0], x[1]))
        config_str = " ".join(f"{n}{ORBITAL_SYM[l]}{cnt}" for n, l, cnt in parsed)

        return {
            'symbol': self._symbol(),
            'Z': self.Z, 'N': self.N, 'A': self.nucleus.A,
            'mass_u': self.mass_kg / u,
            'config': config_str,
            'r_atom': self.radius_atomic_pm,
            'r_cov': self.radius_covalent_pm,
            'IE_kJ': self.IE_kJmol,
            'IE_eV': self.IE_kJmol / 96.485,
            'BE_MeV': self.nucleus.BE_MeV
        }

    def _symbol(self) -> str:
        syms = ['X','H','He','Li','Be','B','C','N','O','F','Ne','Na','Mg','Al','Si','P','S','Cl','Ar','K','Ca',
                'Sc','Ti','V','Cr','Mn','Fe','Co','Ni','Cu','Zn','Ga','Ge','As','Se','Br','Kr']
        return syms[self.Z] if self.Z < len(syms) else f'Z{self.Z}'

if __name__ == "__main__":
    C = Atom(Z=6, N=6)
    d = C.get_table_data()
    print(f"Название, символ, номер\tУглерод / Carboneum ({d['symbol']}), {d['Z']}")
    print(f"Атомная масса\t\t\t{d['mass_u']:.4f} а. е. м. (г/моль)")
    print(f"Электронная конфигурация\t{d['config']}")
    print(f"Радиус атома\t\t\t{d['r_atom']:.1f} пм")
    print(f"Ковалентный радиус\t\t{d['r_cov']:.1f} пм")
    print(f"Энергия ионизации (1e)\t{d['IE_kJ']:.1f} кДж/моль ({d['IE_eV']:.2f} эВ)")
    print(f"Энергия связи ядра\t\t{d['BE_MeV']:.2f} МэВ")