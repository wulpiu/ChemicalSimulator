"""World — сосуд с атомами, молекулами, ионами, электронами и фотонами.

Динамика: LJ (межатомный) + Кулон (ионы/электроны) + Морзе (связи) →
скоростной Верле, соседи через spatial hash (O(N)). Реакции — честная
перестройка связей с ΔH из энергий связей и консервацией заряда/массы.
Фотоны — реальные объекты с E=hν, поглощаются/излучаются.
"""
from __future__ import annotations
import math
import random
import numpy as np

from ..constants import (N_A, u_kg, m_e_kg, e_charge, k_B, R_gas, c,
                         HC_EV_NM)
from ..elements import ELEMENTS, SYM_TO_Z, Z_TO_SYM, SPECTRAL_LINES, FLAME_BANDS
from ..particles import Photon, check_conservation
from ..bonds import Molecule, Bond, bond_params, MOLECULE_ANGLES
from ..nucleus import Nucleus, DECAY_TABLE
from ..chemistry import REACTIONS, reaction_enthalpy_kJmol
from .soa import SoAState, KIND_ATOM, KIND_ION, KIND_ELECTRON
from .kernels import (build_neighbor_pairs, lj_force_accum, coulomb_force_accum,
                      morse_bond_force, vv_position_update, vv_velocity_update,
                      berendsen_thermostat, wall_force, step_verlet_nb, HAS_NUMBA)
from .lods import LODManager, Mode

# глубины ЛДж ε = ΔH_атомизации/(8.61·N_A) — энергия когезии ГЦК на атом
ATOMIZATION = {"H": 218.0, "O": 249.2, "N": 472.7, "C": 716.7, "Cl": 121.3,
               "Na": 107.3, "Fe": 416.3, "Cu": 338.4, "Al": 326.4, "Mg": 147.1,
               "Ca": 178.2, "Ag": 284.9, "Au": 366.1, "Zn": 130.4, "K": 89.0,
               "S": 277.2, "P": 316.5, "Si": 450.0, "Pb": 195.0, "Sn": 302.1,
               "Ni": 430.1, "Ti": 473.0, "W": 849.4, "He": 0.84, "Ne": 1.9,
               "Ar": 6.4, "Kr": 9.0, "Xe": 12.6, "F": 79.4, "Br": 111.9,
               "I": 106.8, "Hg": 61.4, "Pt": 565.0, "Co": 424.7, "Cr": 396.6,
               "Mn": 283.3, "Ba": 180.0, "Sr": 164.4, "Li": 159.4, "Rb": 80.9,
               "Cs": 76.5, "B": 565.0, "Be": 324.0}
_VAPOR = {"H2O": 40.65, "C2H5OH": 38.56, "NH3": 23.35, "CH4": 8.17,
          "O2": 6.82, "N2": 5.58, "H2": 0.904, "CO2": 15.3, "HCl": 16.1,
          "Cl2": 20.4}


def _vsepr_template(deg: int, sym: str, formula: str, is_root: bool) -> list:
    """VSEPR-направления связей узла степени deg (слот 0 — «к родителю»)."""
    if deg == 1:
        return [np.array([1.0, 0.0, 0.0])]
    if deg == 2:
        if is_root and formula in MOLECULE_ANGLES:
            a = math.radians(MOLECULE_ANGLES[formula] / 2)
        elif sym in ("O", "S", "Se", "Te"):
            a = math.radians(104.45 / 2)      # изогнутая (неподелённые пары)
        else:
            a = math.radians(90.0)            # линейная
        return [np.array([math.cos(a), math.sin(a), 0.0]),
                np.array([math.cos(a), -math.sin(a), 0.0])]
    if deg == 3:
        if sym in ("N", "P", "As", "O", "S"):
            t = math.radians(107.0)           # пирамидальная (NH3, OH-центр)
            return [np.array([0.0, 0.0, 1.0]),
                    np.array([math.sin(t), 0.0, math.cos(t)]),
                    np.array([math.sin(t) * math.cos(2.094),
                              math.sin(t) * math.sin(2.094), math.cos(t)])]
        a = math.radians(120.0)               # тригональная
        return [np.array([1.0, 0.0, 0.0]),
                np.array([math.cos(a), math.sin(a), 0.0]),
                np.array([math.cos(a), -math.sin(a), 0.0])]
    if deg == 4:
        t = math.radians(109.47)              # тетраэдр
        return [np.array([0.0, 0.0, 1.0]),
                np.array([math.sin(t), 0.0, math.cos(t)]),
                np.array([math.sin(t) * math.cos(2.094),
                          math.sin(t) * math.sin(2.094), math.cos(t)]),
                np.array([math.sin(t) * math.cos(4.189),
                          math.sin(t) * math.sin(4.189), math.cos(t)])]
    dirs = []                                 # deg > 4: золотой угол
    for k in range(deg):
        a0 = k * 2.399963
        zz = 1 - 2 * k / max(1, deg - 1)
        rr = math.sqrt(max(0.0, 1 - zz * zz))
        dirs.append(np.array([rr * math.cos(a0), rr * math.sin(a0), zz]))
    return dirs


def _rot_align(template: list, target: np.ndarray) -> list:
    """Повернуть шаблон так, чтобы слот 0 стал коллинеарен target (Родригес)."""
    src = template[0] / np.linalg.norm(template[0])
    tgt = target / np.linalg.norm(target)
    c = float(np.dot(src, tgt))
    if c > 1 - 1e-12:
        return template
    if c < -1 + 1e-12:                        # антипараллельно: поворот на 180°
        perp = np.array([0.0, 0.0, 1.0])
        if abs(float(np.dot(perp, src))) > 0.9:
            perp = np.array([1.0, 0.0, 0.0])
        perp = perp - np.dot(perp, src) * src
        perp /= np.linalg.norm(perp)
        return [2 * np.dot(perp, v) * perp - v for v in template]
    axis = np.cross(src, tgt)
    axis /= np.linalg.norm(axis)
    ang = math.acos(max(-1.0, min(1.0, c)))
    kx, ky, kz = axis
    kk = np.array([[0.0, -kz, ky], [kz, 0.0, -kx], [-ky, kx, 0.0]])
    rot = np.eye(3) + math.sin(ang) * kk + (1 - math.cos(ang)) * (kk @ kk)
    return [rot @ v for v in template]


def _place_bfs(mol, center_nm: np.ndarray) -> tuple[dict, list]:
    """Позиции атомов: BFS по графу связей от центрального атома.
    Каждый атом ставится от уже размещённого родителя на r₀·1.02 вдоль
    свободного VSEPR-направления (цепочки C2H5OH, кольца и т.п. — все
    связи сразу на равновесной длине)."""
    n = len(mol.atoms)
    adj = [[] for _ in range(n)]
    for b in mol.bonds:
        adj[b.a].append(b.b)
        adj[b.b].append(b.a)
    r0 = {}
    for b in mol.bonds:
        r0[(b.a, b.b)] = b.r0_pm * 1e-3
        r0[(b.b, b.a)] = b.r0_pm * 1e-3
    root = mol._central()
    pos = {root: np.array(center_nm, dtype=float)}
    pdir = {}
    visited = {root}
    order = [root]
    queue = [root]
    while queue:
        i = queue.pop(0)
        sym = mol.atoms[i].symbol
        deg = len(adj[i])
        tmpl = _vsepr_template(deg, sym, mol.formula, i == root)
        dirs = tmpl if i == root else _rot_align(tmpl, -pdir[i])
        slot = 0 if i == root else 1      # слот 0 занят родителем
        for j in adj[i]:
            if j in visited:
                continue
            d = dirs[slot]
            slot += 1
            dist = r0.get((i, j), 0.12) * 1.02   # лёгкое натяжение 2%
            pos[j] = pos[i] + d * dist
            pdir[j] = d
            visited.add(j)
            order.append(j)
            queue.append(j)
    return pos, order


class World:
    """Сосуд с реагирующим ансамблем частиц."""

    def __init__(self, box_nm=(20.0, 20.0, 20.0), t_k: float = 298.15,
                 name: str = "Колба", seed: int = 42):
        self.box = np.array(box_nm, dtype=float) * 1e-9      # метры
        self.soa = SoAState()
        self.bond_ij = np.zeros((0, 2), dtype=np.int64)      # пары связей
        self.bond_de = np.zeros(0)                           # D_e, эВ
        self.bond_r0 = np.zeros(0)                           # r0, нм
        self.photons: list = []                              # объекты Photon
        self.free_charge = 0.0                               # электроны в проводе
        self.t_target_K = t_k
        self.time_s = 0.0
        self.name = name
        self.rng = random.Random(seed)
        self.lod = LODManager()
        self.stats = {"reactions": 0, "photons_emitted": 0, "photons_absorbed": 0,
                      "decays": 0, "conserve_violations": 0}
        self.photon_log = []           # (λ_нм, E_эВ) — для спектрометра
        self.electrodes = {"anode": None, "cathode": None, "voltage": 0.0,
                           "current_A": 0.0, "charge_C": 0.0}
        self.heat_flux_W = 0.0
        self.stir_omega = 0.0
        self.freeze_dynamics = False   # True: только реакции/фотоны (кинетика)
        self.nsub_override = None      # диагностика: фиксированное число подшагов
        self.thermostat_on = True      # диагностика/режимы: термостат Берендсена
        self._pending_photons = []
        self._electron_budget = 0.0
        # кэши горячего пути (500 шагов/кадр — Python-накладные режутся)
        self._t_cached = None          # температура с последнего шага динамики
        self._mol_fp = None            # отпечаток для кэша molecules()
        self._mol_cache = None
        self._byf_fp = None            # кэш словаря формула→молекулы (реакции)
        self._byf_cache = None
        self._ion_fp = None            # кэш списков ионов H+/OH-/Ag+/Cl-
        self._h_ions = []
        self._oh_ions = []
        self._ag_ions = []
        self._cl_ions = []
        self._decay_fp = None          # отпечаток для кэша кандидатов распада
        self._decay_idx = []
        self._n_electrons = 0          # счётчик свободных электронов (гейт)

    # ══════════════════════ ПОСТРОЕНИЕ ══════════════════════
    @staticmethod
    def _lj_params(sym: str) -> tuple[float, float]:
        """(ε эВ, σ нм) из теплоты атомизации и решётки/радиусов."""
        el = ELEMENTS[SYM_TO_Z[sym]]
        dhat = ATOMIZATION.get(sym, 300.0)
        if sym == "H":
            # атомизационная формула валидна для конденсированных фаз (металлы);
            # H — газ до 20 К: реальная глубина H–H/H₂–H₂ ~30–35 К ≈ 0.003 эВ.
            # Глубокая яма (0.26 эВ из ΔH_at) создаёт ложный минимум внутри
            # молекулы (H···H 1-3 пары падают в ядро ЛДж → накачка энергии).
            eps_j = 0.003 * e_charge
        else:
            eps_j = dhat * 1000.0 / (8.61 * N_A)
        eps_ev = eps_j / e_charge
        r_cov = el.r_cov_pm or 150.0
        # σ из ковалентного/ВдВ радиуса (для металлов близко к решёточному)
        r_eff = (el.r_vdw_pm if dhat < 60 else 2 * r_cov) * 1e-3   # нм
        sigma = r_eff / (2 ** (1 / 6))
        return eps_ev, sigma

    def add_atom(self, z_or_sym, pos_nm, vel_m_s=(0.0, 0.0, 0.0),
                 charge_e: float = 0.0, mass_u: float = None) -> int:
        el = ELEMENTS[z_or_sym] if isinstance(z_or_sym, int) else ELEMENTS[SYM_TO_Z[z_or_sym]]
        eps, sigma = self._lj_params(el.symbol)
        m = (mass_u or el.mass_u) * u_kg
        idx = self.soa.add(np.array(pos_nm) * 1e-9, np.array(vel_m_s, dtype=float),
                           m, charge_e, KIND_ION if abs(charge_e) > 1e-9 else KIND_ATOM,
                           el.Z, radius_nm=(el.r_cov_pm or 150) * 1e-3,
                           eps_eV=eps, sigma_nm=sigma)
        return idx

    def add_molecule(self, formula: str, center_nm=(0.0, 0.0, 0.0),
                     vel_m_s=(0.0, 0.0, 0.0), t_k: float = None) -> list:
        """Создать молекулу с реальной геометрией связей (VSEPR).

        Атомы расставляются BFS-обходом графа связей от центрального атома:
        каждая связь сразу на равновесной длине r₀ (Морзе-минимум), углы —
        VSEPR (104.45° у H2O, 107° у NH3, 109.47° у CH4 и тетраэдров)."""
        mol = Molecule.from_formula(formula)
        c = np.array(center_nm, dtype=float)
        v = np.array(vel_m_s, dtype=float)
        pos, order = _place_bfs(mol, c)
        # добавляем атомы в BFS-порядке, индекс: старый → новый
        idx = []
        remap = {}
        for new_i, i in enumerate(order):
            remap[i] = new_i
            idx.append(self.add_atom(mol.atoms[i].symbol, pos[i], vel_m_s=v))
        # связи: remap — индекс атома в BFS-порядке → ГЛОБАЛЬНЫЙ индекс SoA
        for b in mol.bonds:
            self.add_bond(idx[remap[b.a]], idx[remap[b.b]], order=b.order)
        if t_k is not None:
            self._thermalize_indices(idx, t_k)
        return idx

    def add_bond(self, i: int, j: int, order: int = 1):
        sym_i = Z_TO_SYM[int(self.soa.elem[i])] if self.soa.elem[i] else "H"
        sym_j = Z_TO_SYM[int(self.soa.elem[j])] if self.soa.elem[j] else "H"
        e_kj, r0_pm = bond_params(sym_i, sym_j, order)
        self.bond_ij = np.vstack([self.bond_ij, [[i, j]]])
        self.bond_de = np.append(self.bond_de, e_kj / 96.48533212)
        self.bond_r0 = np.append(self.bond_r0, r0_pm * 1e-3)

    def fill(self, formula: str, count: int, region_nm=None,
             t_k: float = None, seed_jitter: float = 1.0):
        """Заполнить сосуд молекулами вещества (случайные позиции в области)."""
        lo = region_nm[0] if region_nm else (0.4, 0.4, 0.4)
        hi = region_nm[1] if region_nm else (self.box * 1e9 - 0.4)
        for _ in range(count):
            p = [lo[k] + self.rng.random() * (hi[k] - lo[k]) for k in range(3)]
            v = [self.rng.gauss(0, 0.3) for _ in range(3)]
            self.add_molecule(formula, p, vel_m_s=v)
        if t_k is not None:
            self.set_temperature(t_k)

    def fill_ions(self, formula: str, count: int, region_nm=None):
        """Заполнить ионами: явная таблица ион → (элемент, заряд).

        Многоатомные ионы создаются с привязанными атомами (OH⁻ = O⁻–H),
        чтобы нейтрализация давала H2O, а не «HO»."""
        charge_map = {"H+": ("H", 1), "Na+": ("Na", 1), "K+": ("K", 1),
                      "Ag+": ("Ag", 1), "Cu2+": ("Cu", 2), "Ca2+": ("Ca", 2),
                      "Mg2+": ("Mg", 2), "Fe3+": ("Fe", 3), "Al3+": ("Al", 3),
                      "Cl-": ("Cl", -1), "Br-": ("Br", -1), "I-": ("I", -1),
                      "OH-": ("O", -1), "NO3-": ("N", -1), "SO4-2": ("S", -2),
                      "CO3-2": ("C", -2)}
        # полиатомные: {ион: [(элемент, заряд, смещение нм), ...]} — заряд
        # перекрывает charge_map для центрального атома
        poly = {"OH-": [("O", -1, (0.0, 0.0, 0.0)),
                        ("H", 0, (0.096, 0.0, 0.0))]}
        if formula not in charge_map:
            raise ValueError(f"Неизвестный ион: {formula}")
        lo = region_nm[0] if region_nm else (0.4, 0.4, 0.4)
        hi = region_nm[1] if region_nm else (self.box * 1e9 - 0.4)
        for _ in range(count):
            p = [lo[k] + self.rng.random() * (hi[k] - lo[k]) for k in range(3)]
            if formula in poly:
                idxs = []
                for sym, q, off in poly[formula]:
                    pn = (p[0] + off[0], p[1] + off[1], p[2] + off[2])
                    idxs.append(self.add_atom(sym, pn, charge_e=float(q)))
                # связи между привязанными атомами
                oi = idxs[0]
                for other in idxs[1:]:
                    self.add_bond(oi, other, 1)
            else:
                sym, q = charge_map[formula]
                self.add_atom(sym, p, charge_e=float(q))

    def _thermalize_indices(self, idx: list, t_k: float):
        for i in idx:
            v = math.sqrt(3 * k_B * t_k / self.soa.mass[i])
            self.soa.vel[i] = [self.rng.gauss(0, v / math.sqrt(3)) for _ in range(3)]

    def set_temperature(self, t_k: float):
        self.t_target_K = t_k

    # ══════════════════════ ДИНАМИКА ══════════════════════
    @property
    def n_atoms(self) -> int:
        return self.soa.n

    def temperature_K(self) -> float:
        if self.soa.n == 0:
            return self.t_target_K
        return 2 * self.soa.kinetic_energy_J() / (3 * self.soa.n * k_B)

    def step(self, dt_s: float = 2e-15):
        """Один шаг: силы → Верле → фотоны → реакции → термостат → LOD."""
        n = self.soa.n
        if n == 0:
            self.time_s += dt_s
            return
        if not self.freeze_dynamics:
            # лёгкие атомы (H, He, Li…): ядро ЛДж жёсткое → подшаги, чтобы
            # интегратор Верле оставался стабильным (dt·ω < 2)
            light = (self.soa.mass[:n] < 3e-27).any()
            nsub = self.nsub_override if self.nsub_override else (2 if light else 1)
            sdt = dt_s / nsub
            # 1-2 соседи по связям: исключаются из ЛДж (их описывает Морзе)
            if len(self.bond_ij):
                bi = self.bond_ij[:, 0]
                bj = self.bond_ij[:, 1]
                bkey = (np.minimum(bi, bj) * n + np.maximum(bi, bj)).astype(np.int64)
            else:
                bi = np.zeros(0, dtype=np.int64)
                bj = np.zeros(0, dtype=np.int64)
                bkey = np.zeros(0, dtype=np.int64)
            self._n_electrons = int(np.count_nonzero(
                self.soa.kind[:n] == KIND_ELECTRON))
            # БЫСТРЫЙ ПУТЬ (numba): вся динамика — один nopython-вызов на шаг.
            # Применяется для малых систем без свободных электронов (их
            # адиабатическое ускорение остаётся в Python-цикле подшагов).
            if HAS_NUMBA and n <= 512 and self._n_electrons == 0:
                cutoff = 3.5 * float(np.max(self.soa.sigma_nm[:n])) * 1e-9
                excl = np.zeros(n * n, dtype=np.bool_)
                if len(bkey):
                    excl[bkey] = True
                self._t_cached = step_verlet_nb(
                    self.soa.pos[:n], self.soa.vel[:n], self.soa.acc[:n],
                    self.soa.old_acc[:n], self.soa.mass[:n],
                    self.soa.eps_eV[:n], self.soa.sigma_nm[:n],
                    self.soa.charge[:n],
                    bi, bj, self.bond_de, self.bond_r0, excl, cutoff, self.box,
                    sdt, nsub, self.thermostat_on, self.t_target_K, 2e-12,
                    self.heat_flux_W)
            else:
                for _ in range(nsub):
                    # правильный скоростной Верле: сила пересчитывается ПОСЛЕ
                    # сдвига позиций (a_{n+1}) — старая схема с a_{n−1} была
                    # линейно неустойчивой и впрыскивала энергию в лёгкие атомы
                    self._accumulate_forces(self.soa.acc[:n], n, bkey)      # F(x_n)
                    vv_position_update(self.soa.pos[:n], self.soa.vel[:n],
                                       self.soa.acc[:n], sdt,
                                       mass=self.soa.mass[:n])
                    self._accumulate_forces(self.soa.old_acc[:n], n, bkey)  # F(x_{n+1})
                    vv_velocity_update(self.soa.vel[:n], self.soa.acc[:n],
                                       self.soa.old_acc[:n], sdt,
                                       mass=self.soa.mass[:n])
                    self.soa.acc[:n] = 0.0
                    self.soa.old_acc[:n] = 0.0
                    # электроны: адиабатическое ускорение (лёгкие частицы)
                    self._electron_dynamics(sdt)
                    # термостат/нагрев
                    self._apply_heat(sdt)
                    if self.thermostat_on:
                        berendsen_thermostat(self.soa.vel[:self.soa.n],
                                             self.soa.mass[:self.soa.n],
                                             self.t_target_K,
                                             self.temperature_K(), sdt,
                                             tau=2e-12)
                self._t_cached = None
        # 3. фотоны
        self._step_photons(dt_s)
        # 4. реакции и распады
        self._step_reactions(dt_s)
        self._step_decays(dt_s)
        # 6. LOD-менеджер
        self.lod.update(self)
        self.time_s += dt_s

    def _accumulate_forces(self, out: np.ndarray, n: int, bkey: np.ndarray):
        """Сумма сил (ЛДж + Кулон + Морзе + стенки) при ТЕКУЩИХ позициях в out.

        out — буфер накопления (self.soa.acc или self.soa.old_acc): при
        скоростном Верле силы пересчитываются дважды за подшаг."""
        pos = self.soa.pos[:n]
        cutoff = 3.5 * float(np.max(self.soa.sigma_nm[:n])) * 1e-9 if n else 1e-9
        pairs = build_neighbor_pairs(pos, cutoff)
        lj_force_accum(pos, out, self.soa.eps_eV[:n], self.soa.sigma_nm[:n],
                       pairs, cutoff=cutoff, exclude=bkey, n_total=n)
        charged = np.abs(self.soa.charge[:n]) > 1e-9
        if charged.any():
            cidx = np.nonzero(charged)[0]
            cpairs = pairs[np.isin(pairs[:, 0], cidx) & np.isin(pairs[:, 1], cidx)]
            coulomb_force_accum(pos, out, self.soa.charge[:n], cpairs)
        if len(self.bond_ij):
            morse_bond_force(pos, out, self.bond_ij[:, 0], self.bond_ij[:, 1],
                             self.bond_de, self.bond_r0)
        wall_force(pos, out, np.zeros(3), self.box)

    def _electron_dynamics(self, dt_s: float):
        """Свободные электроны: движение к ближайшему катиону (прибл. БО)."""
        if self._n_electrons == 0:       # быстрый гейт: np.nonzero не нужен
            return
        idxs = np.nonzero(self.soa.kind[:self.soa.n] == KIND_ELECTRON)[0]
        if len(idxs) == 0:
            return
        for i in idxs:
            pos_i = self.soa.pos[i]
            cations = np.nonzero((self.soa.kind[:self.soa.n] == KIND_ION) &
                                 (self.soa.charge[:self.soa.n] > 0))[0]
            if len(cations):
                d = self.soa.pos[cations] - pos_i
                r = np.linalg.norm(d, axis=1)
                j = cations[int(np.argmin(r))]
                dr = self.soa.pos[j] - pos_i
                rn = np.linalg.norm(dr)
                if rn > 1e-11:
                    self.soa.vel[i] = dr / rn * 3e6     # ~1% скорости света
                self.soa.pos[i] += self.soa.vel[i] * dt_s

    def _step_photons(self, dt_s: float):
        """Фотоны летят со скоростью c; при попадании в атом — поглощаются."""
        box_max = self.box
        alive = []
        for ph in self.photons:
            p = np.array(ph.momentum, dtype=float)
            pm = np.linalg.norm(p)
            if pm <= 0:
                continue
            v_dir = p / pm
            ph.pos = tuple(np.array(ph.pos) + v_dir * c * dt_s)
            if any(ph.pos[k] < 0 or ph.pos[k] > box_max[k] for k in range(3)):
                continue                       # покинул сосуд
            # поглощение ближайшим атомом
            pos_nm = np.array(ph.pos) * 1e9
            if self.soa.n:
                d = self.soa.pos[:self.soa.n] * 1e9 - pos_nm
                r = np.linalg.norm(d, axis=1)
                j = int(np.argmin(r))
                if r[j] < 0.35:
                    self._absorb_photon(ph, j)
                    continue
            alive.append(ph)
        self.photons = alive

    def _absorb_photon(self, ph: Photon, atom_idx: int):
        """Поглощение: энергия фотона идёт в кинетическую энергию атома
        (возбуждение/нагрев), фиксируется в спектрометре."""
        self.stats["photons_absorbed"] += 1
        self.photon_log.append((ph.wavelength_nm, ph.e_kin_eV))
        de_j = ph.e_kin_eV * e_charge
        m = self.soa.mass[atom_idx]
        v = self.soa.vel[atom_idx]
        p_dir = np.array(ph.momentum) / (np.linalg.norm(ph.momentum) + 1e-30)
        vn = np.linalg.norm(v) + 1e-30
        # импульс отдачи + тепловая энергия
        self.soa.vel[atom_idx] = v + p_dir * (ph.e_kin_eV * e_charge / (m * c)) \
                                 + (v / vn) * math.sqrt(2 * de_j / (3 * m))

    def emit_photon(self, lam_nm: float, pos_nm=(0.0, 0.0, 0.0),
                    direction=None):
        """Излучить фотон (E = hc/λ) — например, спектральная линия Na 589 нм."""
        if direction is None:
            th = math.acos(2 * self.rng.random() - 1)
            fi = 2 * math.pi * self.rng.random()
            direction = (math.sin(th) * math.cos(fi), math.sin(th) * math.sin(fi),
                         math.cos(th))
        ph = Photon.from_wavelength_nm(lam_nm, pos=tuple(np.array(pos_nm) * 1e-9),
                                       direction=direction)
        self.photons.append(ph)
        self.stats["photons_emitted"] += 1
        self.photon_log.append((lam_nm, ph.e_kin_eV))
        return ph

    def _apply_heat(self, dt_s: float):
        """Внешний нагрев (горелка) / охлаждение: масштаб скоростей."""
        if self.heat_flux_W == 0 or self.soa.n == 0:
            return
        de = self.heat_flux_W * dt_s
        e_kin = self.soa.kinetic_energy_J()
        scale = math.sqrt(max(0.01, (e_kin + de) / max(e_kin, 1e-30)))
        self.soa.vel[:self.soa.n] *= scale

    # ══════════════════════ РЕАКЦИИ ══════════════════════
    def molecules(self) -> list:
        """Связные компоненты графа связей → молекулы.

        Кэшируется по отпечатку (n, связи): при 500 шагах/кадр union-find на
        Python стоит миллисекунды — кэш сводит к хэшу байтов связей."""
        bkey_bytes = self.bond_ij.tobytes() if len(self.bond_ij) else b""
        fp = (self.soa.n, hash(bkey_bytes))
        if fp == self._mol_fp and self._mol_cache is not None:
            return self._mol_cache
        n = self.soa.n
        parent = list(range(n))

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x
        for i, j in self.bond_ij:
            ri, rj = find(int(i)), find(int(j))
            if ri != rj:
                parent[ri] = rj
        comps = {}
        for k in range(n):
            comps.setdefault(find(k), []).append(k)
        out = []
        for idx_list in comps.values():
            if len(idx_list) == 1 and self.soa.kind[idx_list[0]] in (KIND_ION, KIND_ELECTRON):
                continue
            cnt = {}
            for k in idx_list:
                sym = Z_TO_SYM[int(self.soa.elem[k])] if self.soa.elem[k] else "e-"
                cnt[sym] = cnt.get(sym, 0) + 1
            hill = ""
            if "C" in cnt:
                hill += "C" + (str(cnt.pop("C")) if cnt["C"] > 1 else "")
                if "H" in cnt:
                    hill += "H" + (str(cnt.pop("H")) if cnt["H"] > 1 else "")
            for s in sorted(cnt):
                hill += s + (str(cnt[s]) if cnt[s] > 1 else "")
            out.append({"indices": idx_list, "formula": hill,
                        "center": self.soa.pos[idx_list].mean(axis=0)})
        self._mol_fp = fp
        self._mol_cache = out
        return out

    def replace_molecules(self, remove_indices: list, new: list):
        """Удалить атомы remove_indices и добавить новые молекулы new
        [(formula, center_nm, vel_m_s, extra_eV)].

        SoA пересобирается ЧЕРЕЗ СПИСОК ВЫЖИВШИХ с полным ремапом индексов
        связей — удаление «свопом последнего» больше не портит bond_ij."""
        n = self.soa.n
        remove = {int(i) for i in remove_indices if 0 <= int(i) < n}
        survivors = [i for i in range(n) if i not in remove]
        remap = {old: new_i for new_i, old in enumerate(survivors)}
        sv = np.asarray(survivors, dtype=np.int64)
        for name in ("pos", "vel", "acc", "old_acc"):
            arr = getattr(self.soa, name)
            setattr(self.soa, name, arr[sv] if len(sv) else arr[:0].copy())
        for name in ("mass", "charge", "radius", "eps_eV", "sigma_nm",
                     "kind", "elem", "live"):
            arr = getattr(self.soa, name)
            setattr(self.soa, name, arr[sv] if len(sv) else arr[:0].copy())
        self.soa._n = len(survivors)
        # связи: выбросить с удалёнными атомами, пересчитать индексы
        keep = [k for k in range(len(self.bond_ij))
                if int(self.bond_ij[k, 0]) in remap and int(self.bond_ij[k, 1]) in remap]
        if keep:
            self.bond_ij = np.array(
                [[remap[int(self.bond_ij[k, 0])], remap[int(self.bond_ij[k, 1])]]
                 for k in keep], dtype=np.int64)
        else:
            self.bond_ij = np.zeros((0, 2), dtype=np.int64)
        self.bond_de = self.bond_de[keep]
        self.bond_r0 = self.bond_r0[keep]
        for formula, c_nm, vel, extra_ev in new:
            idxs = self.add_molecule(formula, center_nm=c_nm, vel_m_s=vel)
            if extra_ev > 0:
                e_j = extra_ev * e_charge / max(1, len(idxs))
                for k in idxs:
                    vn = np.linalg.norm(self.soa.vel[k]) + 1e-30
                    self.soa.vel[k] *= math.sqrt(1 + 2 * e_j /
                                                 (self.soa.mass[k] * vn * vn) + 1e-30)

    def _step_reactions(self, dt_s: float):
        """Запуск реакций по шаблонам с проверкой Ea и стехиометрии."""
        # температура берётся из кэша (numa-путь считает её внутри ядра)
        t = self._t_cached if self._t_cached is not None else self.temperature_K()
        # 1. горение H2/CH4/C2H5OH/C в присутствии O2
        comps = self.molecules()
        if self._byf_fp != self._mol_fp:
            by_f = {}
            for c in comps:
                by_f.setdefault(c["formula"], []).append(c)
            self._byf_fp = self._mol_fp
            self._byf_cache = by_f
        else:
            by_f = self._byf_cache
        for fuel, (need_o2, prod_list, t_ign) in {
            "H2": (1, ["H2O", "H2O"], 850.0),
            "CH4": (2, ["CO2", "H2O", "H2O"], 810.0),
            "C2H5OH": (3, ["CO2", "CO2", "H2O", "H2O", "H2O"], 640.0),
            "C": (1, ["CO2"], 970.0),
        }.items():
            o2s = by_f.get("O2", [])
            fuels = by_f.get(fuel, [])
            if not o2s or not fuels:
                continue
            # ниже порога самовоспламенения — медленная аррениусовская скорость;
            # выше — цепная реакция с характерным временем ~0.1 нс
            if t < t_ign:
                p = 1.0 - math.exp(-dt_s * 1e5 * math.exp(-100e3 / (R_gas * t)))
            else:
                p = 1.0 - math.exp(-dt_s / 1e-10)
            for f, o2 in zip(fuels, o2s):
                if self.rng.random() > p:
                    continue
                self._burn(f, o2, fuel, need_o2, prod_list)
                break

        # 2. нейтрализация H+ + OH- → H2O (ионы — свободные заряженные атомы)
        # Ионные списки кэшируются по (n, elem, charge): без кэша два
        # list comprehension по всем атомам стоили ~50 мкс на каждом шаге.
        n = self.soa.n
        ifp = (n, hash(self.soa.elem[:n].tobytes()),
               hash(self.soa.charge[:n].tobytes()))
        if ifp != self._ion_fp:
            elem = self.soa.elem[:n]
            ch = self.soa.charge[:n]
            self._ion_fp = ifp
            self._h_ions = [i for i in range(n) if elem[i] == 1 and ch[i] > 0.9]
            self._oh_ions = [i for i in range(n) if elem[i] == 8 and ch[i] < -0.9]
            self._ag_ions = [i for i in range(n) if elem[i] == 47 and ch[i] > 0.9]
            self._cl_ions = [i for i in range(n) if elem[i] == 17 and ch[i] < -0.9]
        h_ions = list(self._h_ions)
        oh_ions = list(self._oh_ions)
        while h_ions and oh_ions:
            hi, oi = h_ions.pop(), oh_ions.pop()
            if self.rng.random() > 0.5:
                continue
            self._neutralize(hi, [oi])

        # 3. осаждение Ag+ + Cl- → AgCl
        ag = list(self._ag_ions)
        cl = list(self._cl_ions)
        while ag and cl:
            ai, ci = ag.pop(), cl.pop()
            if self.rng.random() > 0.5:
                continue
            self.soa.charge[ai] = 0.0
            self.soa.charge[ci] = 0.0
            self.soa.kind[ai] = KIND_ATOM
            self.soa.kind[ci] = KIND_ATOM
            self.add_bond(ai, ci, 1)
            self.stats["reactions"] += 1

        # 4. электролиз
        self._step_electrolysis(dt_s)

    def _burn(self, fuel_comp, o2_comp, fuel, need_o2, prod_list):
        reactants = {fuel: 1, "O2": need_o2}
        products = {"H2O": 2} if fuel == "H2" else {
            "CO2": 1, "H2O": 2} if fuel == "CH4" else {
            "CO2": 2, "H2O": 3} if fuel == "C2H5OH" else {"CO2": 1}
        dh = reaction_enthalpy_kJmol(reactants, products, "g")   # кДж/моль
        n_o2 = len(o2_comp["indices"])
        events = min(len(fuel_comp["indices"]), n_o2 // need_o2)
        if events <= 0:
            return
        center = ((np.mean(self.soa.pos[fuel_comp["indices"]], axis=0) +
                   np.mean(self.soa.pos[o2_comp["indices"]], axis=0)) / 2) * 1e9
        remove = list(fuel_comp["indices"]) + list(o2_comp["indices"][:events * need_o2])
        new = [(f, tuple(center), (0.0, 0.0, 0.0), 0.0)
               for _ in range(events) for f in prod_list]
        self.replace_molecules(remove, new)
        # ΔH события → 60% кинетика + 40% фотоны пламени (реальные полосы)
        dh_j = abs(dh) * 1000.0 / N_A * events
        if self.soa.n:
            e_kin = self.soa.kinetic_energy_J()
            scale = math.sqrt((e_kin + 0.6 * dh_j) / e_kin) if e_kin > 0 else 1.0
            self.soa.vel[:self.soa.n] *= scale
        n_photons = int(0.4 * dh_j / (2.5 * e_charge))
        for _ in range(n_photons):
            band = self.rng.choice(FLAME_BANDS)
            self.emit_photon(band[0], pos_nm=center)
        self.stats["reactions"] += 1

    def _neutralize(self, h_idx: int, oh_indices: list):
        self.soa.charge[h_idx] = 0.0
        self.soa.kind[h_idx] = KIND_ATOM
        for oi in oh_indices:
            self.soa.charge[oi] = 0.0
            self.soa.kind[oi] = KIND_ATOM
        self.add_bond(h_idx, oh_indices[0], 1)
        self.stats["reactions"] += 1

    def _step_electrolysis(self, dt_s: float):
        if not self.electrodes["voltage"]:
            return
        from ..chemistry import electrolysis_min_voltage
        v = self.electrodes["voltage"]
        v_min = electrolysis_min_voltage()
        if v < v_min:
            return
        i = self.electrodes["current_A"]
        self.electrodes["charge_C"] += i * dt_s
        # бюджет электронов: dN = I·dt/e; на H2 нужно 2 электрона
        budget = getattr(self, "_electron_budget", 0.0) + i * dt_s / e_charge
        events = int(budget // 2)
        self._electron_budget = budget - events * 2
        for _ in range(events):
            h_ions = [k for k in range(self.soa.n)
                      if self.soa.elem[k] == 1 and self.soa.charge[k] > 0.9]
            cl_ions = [k for k in range(self.soa.n)
                       if self.soa.elem[k] == 17 and self.soa.charge[k] < -0.9]
            if len(h_ions) < 2 or len(cl_ions) < 2:
                break
            self._make_h2_from_ions(h_ions[:2], cl_ions[:2])
            self.stats["reactions"] += 1

    def _make_h2_from_ions(self, h_pair, cl_pair):
        """Катод: 2H⁺ + 2e⁻ → H₂↑; анод: 2Cl⁻ − 2e⁻ → Cl₂↑ (перенос Electron).
        Индексы всех 4 ионов удаляются ОДНОВРЕМЕННО (сдвиги согласованы)."""
        center_h = self.soa.pos[h_pair].mean(axis=0) * 1e9
        center_cl = self.soa.pos[cl_pair].mean(axis=0) * 1e9
        self.replace_molecules(list(h_pair) + list(cl_pair),
                               [("H2", tuple(center_h), (0.0, 0.0, 0.0), 0.0),
                                ("Cl2", tuple(center_cl), (0.0, 0.0, 0.0), 0.0)])
        # в провод ушли 2 электрона (электронейтральность внешней цепи)
        self.free_charge += 2 * e_charge

    # ══════════════════════ РАСПАДЫ ══════════════════════
    def _step_decays(self, dt_s: float):
        """Радиоактивные распады нестабильных изотопов p = 1−exp(−ln2·dt/T½).

        Кандидаты (атомы, чей (Z,A) есть в DECAY_TABLE) кэшируются по
        отпечатку (n, elem, mass): в демо-сцене кандидатов ноль — распады
        бесплатны, Python-цикл по всем атомам на каждом шаге убран."""
        fp = (self.soa.n,
              hash(self.soa.elem[:self.soa.n].tobytes()),
              hash(self.soa.mass[:self.soa.n].tobytes()))
        if fp != self._decay_fp:
            idx = []
            for k in range(self.soa.n):
                z = int(self.soa.elem[k])
                if z <= 0 or self.soa.charge[k] != 0:
                    continue
                a = round(self.soa.mass[k] / u_kg)
                if (z, a) in DECAY_TABLE:
                    idx.append(k)
            self._decay_fp = fp
            self._decay_idx = idx
        for k in self._decay_idx:
            z = int(self.soa.elem[k])
            sym = Z_TO_SYM[z]
            # массовое число атома: массу/1 u (грубо), или из изотопного состава
            a = round(self.soa.mass[k] / u_kg)
            if (z, a) not in DECAY_TABLE:
                continue
            mode, t12, q = DECAY_TABLE[(z, a)]
            p = 1.0 - math.exp(-math.log(2) * dt_s / t12)
            if self.rng.random() > p:
                continue
            nuc = Nucleus(z, a - z)
            ev = nuc.decay(self.rng)
            if not ev["conservation_ok"]:
                self.stats["conserve_violations"] += 1
                continue
            self.stats["decays"] += 1
            # смена элемента: Z→Z+1 (β⁻) или Z−2 (α)...
            dz = {"beta-": 1, "beta+": -1, "EC": -1, "alpha": -2}.get(mode, 0)
            da = 4 if mode == "alpha" else 0
            if dz:
                new_z = z + dz
                if new_z in Z_TO_SYM:
                    el = ELEMENTS[new_z]
                    self.soa.elem[k] = new_z
                    self.soa.mass[k] = el.mass_u * u_kg
            pos_nm = self.soa.pos[k] * 1e9
            for g in ev["gammas"]:
                self.emit_photon(HC_EV_NM / g.e_kin_eV, pos_nm=pos_nm)

    # ══════════════════════ АНАЛИЗ ══════════════════════
    def rdf(self, rmax_nm: float = 2.0, nbins: int = 100):
        """Радиальная функция распределения (для анализа кристаллов)."""
        pos = self.soa.pos[:self.soa.n] * 1e9
        pairs = build_neighbor_pairs(pos, rmax_nm)
        if len(pairs) == 0:
            return np.linspace(0, rmax_nm, nbins), np.zeros(nbins)
        d = pos[pairs[:, 0]] - pos[pairs[:, 1]]
        r = np.linalg.norm(d, axis=1)
        hist, edges = np.histogram(r, bins=nbins, range=(0, rmax_nm))
        dr = edges[1] - edges[0]
        rho = self.soa.n / np.prod(self.box * 1e9)
        shell = 4 * math.pi * ((edges[:-1] + dr / 2) ** 2) * dr * rho
        g = hist / np.maximum(shell * self.soa.n, 1e-12)
        return (edges[:-1] + dr / 2), g

    def coordination_number(self, cutoff_nm: float = 0.45) -> float:
        pos = self.soa.pos[:self.soa.n] * 1e9
        pairs = build_neighbor_pairs(pos, cutoff_nm)
        return 2.0 * len(pairs) / max(1, self.soa.n)

    def density_gcm3(self) -> float:
        m_kg = self.soa.mass[:self.soa.n].sum()
        v_m3 = np.prod(self.box)
        return m_kg / v_m3 / 1000.0

    def pressure_Pa(self) -> float:
        n = self.soa.n
        if n == 0 or n == 1:
            return 0.0
        # вириал: P = (2/3·E_kin + 1/3·Σ r·F)/V
        vir = float(np.einsum("ij,ij->", self.soa.pos[:n], self.soa.old_acc[:n] *
                              self.soa.mass[:n, None]))
        return (2 * self.soa.kinetic_energy_J() / 3 + vir / 3) / np.prod(self.box)

    def ph(self) -> float:
        """pH по концентрации свободных H⁺ в объёме сосуда."""
        v_l = np.prod(self.box) * 1000.0
        n_h = int(np.sum((self.soa.elem[:self.soa.n] == 1) &
                         (self.soa.charge[:self.soa.n] > 0.9)))
        n_oh = int(np.sum((self.soa.elem[:self.soa.n] == 8) &
                          (self.soa.charge[:self.soa.n] < -0.9)))
        c_h = n_h / (N_A * v_l) if v_l > 0 else 0.0
        c_oh = n_oh / (N_A * v_l) if v_l > 0 else 0.0
        # фон автопротолиза воды
        c_h += 1e-7
        c_oh += 1e-7
        return -math.log10(c_h) if c_h > 0 else 7.0

    def describe(self) -> dict:
        t = self.temperature_K()
        return {
            "name": self.name, "time_s": self.time_s, "n_atoms": self.soa.n,
            "n_bonds": len(self.bond_ij), "n_photons": len(self.photons),
            "T_K": t, "T_C": t - 273.15, "P_kPa": self.pressure_Pa() / 1000,
            "rho_gcm3": self.density_gcm3(), "pH": self.ph(),
            "mode": self.lod.mode_name, "has_numba": HAS_NUMBA,
            "stats": dict(self.stats), "free_charge_C": self.free_charge,
            "heat_W": self.heat_flux_W,
        }
