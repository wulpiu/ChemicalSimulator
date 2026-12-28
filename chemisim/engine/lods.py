"""Многомасштабный LOD-менеджер: Квантовый / Атомный / Мезо-гибрид.

Квантовый микроскоп: «проваливание» в атом — нуклоны с валентными кварками
(Юкава + конфайнмент), акты β-распада (d → u + W⁻ → e⁻ + ν̄e) с проверкой
консервации, электроны на орбиталях Бора с реальными переходами и фотонами.
Режим индицируется в статусной строке UI (честная граница приближений).
"""
from __future__ import annotations
import math
import numpy as np

from ..constants import (a0, e_charge, hbar, m_e_kg, m_p_kg, HC_EV_NM, E_ryd_H_eV)
from ..particles import (check_conservation, make_particle, Electron, Photon,
                         UpQuark, DownQuark)
from ..nucleus import Proton, Neutron

FM = 1e-15     # фемтометр


class Mode:
    MESO = 0
    ATOMIC = 1
    QUANTUM = 2
    NAMES = {0: "Мезо-гибрид", 1: "Атомный", 2: "Квантовый"}


class LODManager:
    """Переключение детализации по масштабу зума и числу атомов."""

    def __init__(self):
        self.mode = Mode.ATOMIC
        self.roi_nm = np.array([10.0, 10.0, 10.0])
        self.roi_radius_nm = 5.0
        self.zoom_scale = 1.0            # nm на экранный пиксель
        self.max_full_atoms = 20_000     # порог перехода в Мезо-гибрид
        self.scope = None                # QuantumScope активного атома

    @property
    def mode_name(self) -> str:
        return Mode.NAMES[self.mode]

    def set_roi(self, pos_nm, radius_nm: float, zoom_scale: float):
        self.roi_nm = np.array(pos_nm)
        self.roi_radius_nm = radius_nm
        self.zoom_scale = zoom_scale

    def update(self, world):
        """Выбор режима: по масштабу зума и численности."""
        if self.zoom_scale < 5e-3:              # видим ядра/кварки
            self.mode = Mode.QUANTUM
        elif world.soa.n > self.max_full_atoms:
            self.mode = Mode.MESO
        else:
            self.mode = Mode.ATOMIC
        # активное окно для Мезо-режима — ROI вокруг микроскопа
        if self.mode == Mode.MESO:
            self._meso_update(world)
        if self.mode == Mode.QUANTUM:
            self._ensure_scope(world)

    def _meso_update(self, world):
        """Мезо-гибрид: ROI моделируется поатомно, остальное — термостат
        (резервуар). Граница показывается в статусной строке UI."""
        if world.soa.n == 0:
            return
        d = np.linalg.norm(world.soa.pos[:world.soa.n] * 1e9 - self.roi_nm, axis=1)
        far = d > self.roi_radius_nm
        if far.any():
            # резервуар: только термализация, без расчёта сил
            world.soa.eps_eV[:world.soa.n][far] = 0.0

    def _ensure_scope(self, world):
        """Активировать квантовый микроскоп на ближайшем к ROI атоме."""
        if world.soa.n == 0:
            self.scope = None
            return
        d = np.linalg.norm(world.soa.pos[:world.soa.n] * 1e9 - self.roi_nm, axis=1)
        j = int(np.argmin(d))
        if self.scope is None or self.scope.target_index != j:
            self.scope = QuantumScope.for_atom_index(world, j)

    def describe(self) -> dict:
        return {"mode": self.mode_name, "zoom_nm_per_px": self.zoom_scale,
                "scope": self.scope.describe() if self.scope else None}


# ═════════════════════════════════════════════════════════════════════════════
class QuantumScope:
    """Квантовый микроскоп: кварки в нуклонах + электроны на орбиталях.

    Динамика кварков — потенциал Юкавы (обмен глюонами, притяжение) +
    линейный конфайнмент + кулоновское отталкивание u–u; Верле на объектах.
    Электроны — орбиты Бора r_n = a0·n²/Z_eff с угловой скоростью
    ω = ΔE/ħ (соответствует реальным частотам переходов).
    """

    def __init__(self, z: int, a: int):
        self.Z = z
        self.A = a
        self.nucleons = [Proton() for _ in range(z)] + \
                        [Neutron() for _ in range(a - z)]
        self.quarks = []
        self.nuc_pos = {}
        for ni, nuc in enumerate(self.nucleons):
            nuc.build_valence_quarks()
            # нуклоны в сфере ядра: R = 1.2·A^(1/3) фм
            r_nuc = 1.2 * a ** (1 / 3) * FM
            th = math.acos(2 * (ni + 0.5) / max(1, len(self.nucleons)) - 1)
            fi = ni * 2.399963
            center = np.array([r_nuc * 0.8 * math.sin(th) * math.cos(fi),
                               r_nuc * 0.8 * math.sin(th) * math.sin(fi),
                               r_nuc * 0.8 * math.cos(th)])
            self.nuc_pos[ni] = center
            for qi, q in enumerate(nuc.quarks):
                ang = qi * 2 * math.pi / 3 + ni
                q.pos = tuple(center + 0.4 * FM * np.array(
                    [math.cos(ang), math.sin(ang), 0.0]))
                q.momentum = (0.0, 0.0, 0.0)
                self.quarks.append(q)
        self.electrons = []
        self.photons = []
        self.events = []
        self.target_index = None
        self.dt = 5e-26     # с: кварковая динамика (ħ-масштаб, качественная)
        # оболочки для рендера (боровские радиусы, ω = |E_n|/ħ)
        self.shells = []
        for n in range(1, min(4, max(1, z)) + 1):
            r_m = a0 * n * n / max(1.0, z)
            omega = abs(E_ryd_H_eV) / n ** 2 * e_charge / hbar
            self.shells.append({"n": n, "r_m": r_m, "omega": omega,
                                "angle": n * 1.3})

    @classmethod
    def for_atom_index(cls, world, idx: int):
        z = int(world.soa.elem[idx])
        a = round(world.soa.mass[idx] / 1.66053906660e-27)
        s = cls(z, a)
        s.target_index = idx
        return s

    # ── константы кваркового потенциала (СИ) ──
    AHC = 0.5 * 197.3e6 * 1.602176634e-19 * 1e-15   # α_s·ħc = 0.5·197.3 МэВ·фм, Дж·м
    LAM = 0.25e-15                                  # радиус действия, м
    SIGMA = 1.6e5                                   # натяжение струны ~1 ГэВ/фм, Н
    SOFT = 0.15e-15                                 # смягчение Кулона, м
    K_E2 = 8.9875517923e9 * (1.602176634e-19) ** 2  # k·e², Н·м²

    def step(self):
        """Интеграция кварков: Юкава (глюоны) + Кулон + конфайнмент, Верле."""
        # 1. силы
        for q in self.quarks:
            q.acc = np.zeros(3)
        nq = len(self.quarks)
        for i in range(nq):
            for j in range(i + 1, nq):
                qi, qj = self.quarks[i], self.quarks[j]
                ri, rj = np.array(qi.pos), np.array(qj.pos)
                d = ri - rj
                r = np.linalg.norm(d) + 1e-18
                u = d / r
                fy = self.AHC * math.exp(-r / self.LAM) * (1 / r + 1 / self.LAM) / r
                qi_qj = qi.qn()["charge_e"] * qj.qn()["charge_e"]
                fc = self.K_E2 * qi_qj / (r * r + self.SOFT ** 2)
                f = u * (fy + fc)
                mi = qi.mass_kg if qi.mass_kg > 0 else 8e-30
                mj = qj.mass_kg if qj.mass_kg > 0 else 8e-30
                qi.acc = qi.acc + f / mi
                qj.acc = qj.acc - f / mj
        # 2. конфайнмент: удержание кварка в нуклоне
        for ni, nuc in enumerate(self.nucleons):
            center = self.nuc_pos[ni]
            for q in nuc.quarks:
                r = np.array(q.pos) - center
                dist = np.linalg.norm(r)
                if dist > 0.7 * FM:
                    m = q.mass_kg if q.mass_kg > 0 else 8e-30
                    q.acc = q.acc - (r / dist) * (self.SIGMA / m)
        # 3. Верле (скорость)
        for q in self.quarks:
            m = q.mass_kg if q.mass_kg > 0 else 8e-30
            q.momentum = tuple(np.array(q.momentum) + q.acc * m * self.dt)
            q.pos = tuple(np.array(q.pos) + np.array(q.momentum) / m * self.dt)
        # 4. орбитали электронов
        for sh in self.shells:
            sh["angle"] += sh["omega"] * self.dt

    def beta_decay(self, neutron_index: int, rng) -> list:
        """Честный β⁻-распад нейтрона: d → u + W⁻ → u + e⁻ + ν̄e.
        Замена кварка d→u в нейтроне, рождение лептонной пары, консервация."""
        nuc = self.nucleons[neutron_index]
        if not isinstance(nuc, Neutron):
            return []
        d_quark = next((q for q in nuc.quarks if isinstance(q, DownQuark)), None)
        if d_quark is None:
            return []
        # d → u
        i = nuc.quarks.index(d_quark)
        u_new = UpQuark(pos=d_quark.pos)
        u_new.color_i = d_quark.color_i
        nuc.quarks[i] = u_new
        self.quarks = [q for q in self.quarks if q is not d_quark] + [u_new]
        # лептонная пара с энергией из дефекта массы n→p (Q = 0.782 МэВ)
        q_ev = 0.7823e6
        e_frac = rng.random() * 0.6 + 0.2
        e_e = q_ev * e_frac
        el = make_particle("e-", pos=d_quark.pos, e_kin_eV=e_e)
        nu = make_particle("nu_e_bar", pos=d_quark.pos, e_kin_eV=q_ev - e_e)
        # заменить нейтрон на протон в списке нуклонов
        p_new = Proton(pos=nuc.pos, momentum=nuc.momentum)
        p_new.quarks = nuc.quarks
        self.nucleons[neutron_index] = p_new
        ok, viol = check_conservation([el, nu, p_new], [nuc])
        self.events.append({"kind": "beta-", "Q_eV": q_ev, "e-": el, "nu": nu,
                            "conservation_ok": ok, "violations": viol})
        return [el, nu]

    def emit_electron_photon(self, n_hi: int, n_lo: int) -> Photon:
        """Переход электрона между боровскими уровнями с фотоном (H-подобно)."""
        de = E_ryd_H_eV * (1 / n_lo ** 2 - 1 / n_hi ** 2)
        lam = HC_EV_NM / de
        ph = Photon.from_wavelength_nm(lam)
        self.photons.append(ph)
        return ph

    def electron_orbit_radius(self, n: int) -> float:
        return a0 * n * n / max(1, self.Z)

    def describe(self) -> dict:
        return {"Z": self.Z, "A": self.A,
                "n_protons": self.Z, "n_neutrons": self.A - self.Z,
                "n_quarks": len(self.quarks),
                "u_quarks": sum(isinstance(q, UpQuark) for q in self.quarks),
                "d_quarks": sum(isinstance(q, DownQuark) for q in self.quarks),
                "events": self.events[-5:],
                "R_nucleus_fm": 1.2 * self.A ** (1 / 3)}
