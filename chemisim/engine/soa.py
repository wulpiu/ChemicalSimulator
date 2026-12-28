"""Structure-of-Arrays: единые непрерывные массивы состояний всех частиц.

OOP-обёртки (Atom, Electron, Photon) хранят ИНДЕКС в эти массивы — расчёт сил
и интегрирование идут по массивам (numpy/numba), без объектов на горячем пути.
"""
from __future__ import annotations
import numpy as np

# виды сущностей в SoA
KIND_ATOM = 0       # нейтральный атом
KIND_ION = 1        # заряженный атом/ион
KIND_ELECTRON = 2   # свободный электрон
KIND_NUCLEON = 3    # свободный нуклон (квантовый режим)
KIND_QUARK = 4      # кварк (квантовый режим)

KIND_NAMES = {0: "атом", 1: "ион", 2: "электрон", 3: "нуклон", 4: "кварк"}


class SoAState:
    """Непрерывные массивы: pos/vel/acc (N,3), масс, заряды, виды, элементы."""

    def __init__(self, capacity: int = 0):
        self.pos = np.zeros((capacity, 3))
        self.vel = np.zeros((capacity, 3))
        self.acc = np.zeros((capacity, 3))
        self.old_acc = np.zeros((capacity, 3))
        self.mass = np.zeros(capacity)
        self.charge = np.zeros(capacity)      # в единицах e
        self.radius = np.zeros(capacity)      # радиус отображения/ЛДж σ, нм
        self.kind = np.zeros(capacity, dtype=np.int8)
        self.elem = np.zeros(capacity, dtype=np.int32)   # Z (0 для e⁻/нуклонов)
        self.eps_eV = np.zeros(capacity)      # глубина ЛДж, эВ
        self.sigma_nm = np.zeros(capacity)    # σ ЛДж, нм
        self.live = np.zeros(capacity, dtype=bool)
        self.uid_counter = 0
        self._n = 0

    @property
    def n(self) -> int:
        return self._n

    def _grow(self, need: int):
        if need <= len(self.mass):
            return
        new = max(need, len(self.mass) * 2 + 1)
        for name in ("pos", "vel", "acc", "old_acc"):
            arr = getattr(self, name)
            setattr(self, name, np.vstack([arr, np.zeros((new - len(arr), 3))]))
        for name in ("mass", "charge", "radius", "eps_eV", "sigma_nm"):
            arr = getattr(self, name)
            setattr(self, name, np.concatenate([arr, np.zeros(new - len(arr))]))
        for name, dt in (("kind", np.int8), ("elem", np.int32)):
            arr = getattr(self, name)
            setattr(self, name, np.concatenate([arr, np.zeros(new - len(arr), dtype=dt)]))
        self.live = np.concatenate([self.live, np.zeros(new - len(self.live), dtype=bool)])

    def add(self, pos, vel, mass_kg, charge_e, kind, elem_z=0, radius_nm=0.2,
            eps_eV=0.01, sigma_nm=0.3) -> int:
        """Добавить частицу, вернуть индекс."""
        idx = self._n
        self._grow(idx + 1)
        self.pos[idx] = pos
        self.vel[idx] = vel
        self.mass[idx] = mass_kg
        self.charge[idx] = charge_e
        self.kind[idx] = kind
        self.elem[idx] = elem_z
        self.radius[idx] = radius_nm
        self.eps_eV[idx] = eps_eV
        self.sigma_nm[idx] = sigma_nm
        self.live[idx] = True
        self.acc[idx] = 0.0
        self.old_acc[idx] = 0.0
        self._n = max(self._n, idx + 1)
        self.uid_counter += 1
        return idx

    def remove(self, idx: int):
        """Удалить (сжатием последнего на место idx)."""
        last = self._n - 1
        if idx != last:
            for name in ("pos", "vel", "acc", "old_acc", "mass", "charge",
                         "radius", "eps_eV", "sigma_nm", "kind", "elem", "live"):
                getattr(self, name)[idx] = getattr(self, name)[last]
        self._n -= 1

    def compact(self):
        """Обрезать массивы до n живых частиц."""
        for name in ("pos", "vel", "acc", "old_acc"):
            setattr(self, name, getattr(self, name)[:self._n].copy())
        for name in ("mass", "charge", "radius", "eps_eV", "sigma_nm",
                     "kind", "elem", "live"):
            setattr(self, name, getattr(self, name)[:self._n].copy())

    def live_indices(self) -> np.ndarray:
        return np.nonzero(self.live[:self._n])[0]

    def kinetic_energy_J(self) -> float:
        m = self.mass[:self._n]
        v2 = np.einsum("ij,ij->i", self.vel[:self._n], self.vel[:self._n])
        return 0.5 * float(np.sum(m * v2))

    def momentum(self) -> np.ndarray:
        return np.sum(self.mass[:self._n, None] * self.vel[:self._n], axis=0)

    def total_charge_e(self) -> float:
        return float(np.sum(self.charge[:self._n]))
