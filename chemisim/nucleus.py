"""УРОВЕНЬ 2 — Proton, Neutron, Nucleus.

Протоны (uud) и нейтроны (udd) — связанные цветнейтральные состояния кварков.
Nucleus — система нуклонов с энергией связи (Вайцзеккер, коэффициенты
откалиброваны МНК по 7 реальным ядрам: ⁴He, ¹²C, ¹⁶O, ⁴⁰Ca, ⁵⁶Fe, ²⁰⁸Pb, ²³⁸U),
дефектом массы Δm = Σm_нуклонов − m_ядра, изотопными массами из таблицы и
реальными каналами распада (α, β⁻, β⁺, ЭЗ, γ) с точной консервацией Q/B/L.
"""
from __future__ import annotations
import math
from .constants import (c, e_charge, m_e_kg, m_p_kg, m_n_kg, u_kg,
                        MEV_TO_J, MEV_TO_KG, U_TO_MEV)
from .particles import (Particle, Photon, make_particle, check_conservation,
                        UpQuark, DownQuark)

# ── Составные нуклоны ───────────────────────────────────────────────────────
class Proton(Particle):
    """Протон: валентные кварки uud, барион B=+1, Q=+e."""
    __slots__ = ('quarks',)
    symbol = "p"; name_ru = "протон"
    mass_kg = m_p_kg; mass_MeV = 938.272_088_16
    charge_e = +1.0; spin = 0.5; stable = True
    baryon = 1; isospin = 0.5; isospin_z = +0.5
    magnetic_moment_JT = 1.410_606_797_36e-26; g_factor = 5.585_694_702
    parity = +1

    def __init__(self, pos=(0.0, 0.0, 0.0), momentum=(0.0, 0.0, 0.0), anti=False):
        super().__init__(pos, momentum, anti)
        self.quarks = None

    def build_valence_quarks(self):
        """Валентные кварки u,u,d с цветами R,G,B (цветовой синглет)."""
        self.quarks = [UpQuark(), UpQuark(), DownQuark()]
        for q, col in zip(self.quarks, ("R", "G", "B")):
            q.color_i = col
        return self.quarks


class Neutron(Particle):
    """Нейтрон: валентные кварки udd, распадается n → p + e⁻ + ν̄e (τ = 879.4 с)."""
    __slots__ = ('quarks',)
    symbol = "n"; name_ru = "нейтрон"
    mass_kg = m_n_kg; mass_MeV = 939.565_420_5
    charge_e = 0.0; spin = 0.5
    lifetime_s = 879.4; stable = False
    baryon = 1; isospin = 0.5; isospin_z = -0.5
    magnetic_moment_JT = -9.662_365_1e-27; g_factor = -3.826_085_45
    parity = +1

    def __init__(self, pos=(0.0, 0.0, 0.0), momentum=(0.0, 0.0, 0.0), anti=False):
        super().__init__(pos, momentum, anti)
        self.quarks = None

    def build_valence_quarks(self):
        self.quarks = [UpQuark(), DownQuark(), DownQuark()]
        for q, col in zip(self.quarks, ("R", "G", "B")):
            q.color_i = col
        return self.quarks


class AlphaParticle(Particle):
    """α-частица = ядро ⁴He: 2p+2n, Q=+2e, очень прочно связана (BE=28.30 МэВ)."""
    __slots__ = ()
    symbol = "alpha"; name_ru = "альфа-частица"
    mass_MeV = 3727.379_406
    mass_kg = 4.001_506_179 * u_kg - 2 * m_e_kg
    charge_e = +2.0; spin = 0.0; stable = True
    baryon = 4; isospin = 0.0; isospin_z = 0.0
    parity = +1


# ── Таблица атомных масс распространённых изотопов (u, CODATA/AME) ─────────
# ключ: (Z, A) → масса атома в u
ISOTOPE_MASSES = {
    (1, 1): 1.007825032, (1, 2): 2.014101778, (1, 3): 3.016049282,
    (2, 3): 3.016029322, (2, 4): 4.002603254,
    (3, 6): 6.015122887, (3, 7): 7.016003437,
    (4, 9): 9.012183065,
    (5, 10): 10.0129369, (5, 11): 11.0093054,
    (6, 12): 12.000000000, (6, 13): 13.003354835, (6, 14): 14.003241989,
    (7, 14): 14.003074005, (7, 15): 15.000108899,
    (8, 16): 15.994914620, (8, 17): 16.999131757, (8, 18): 17.999159613,
    (9, 19): 18.998403163,
    (10, 20): 19.992440176, (10, 22): 21.991385114,
    (11, 23): 22.989769282, (12, 24): 23.985041697,
    (13, 27): 26.981538530, (14, 28): 27.976926535,
    (15, 31): 30.973761998, (16, 32): 31.972071174, (16, 34): 33.9678669,
    (17, 35): 34.968852682, (17, 37): 36.965902602,
    (18, 40): 39.962383124, (19, 39): 38.963706487, (19, 40): 39.963998166,
    (20, 40): 39.962590864, (20, 44): 43.9554816,
    (26, 54): 53.9396090, (26, 56): 55.9349363, (26, 57): 56.9353928,
    (27, 59): 58.9331943, (28, 58): 57.9353424, (28, 60): 59.9307859,
    (29, 63): 62.9295977, (29, 65): 64.9277897,
    (30, 64): 63.9291420, (30, 66): 65.9260338,
    (33, 75): 74.9215946, (35, 79): 78.9183376, (35, 81): 80.9162897,
    (38, 90): 89.9077300, (42, 98): 97.9054048,
    (47, 107): 106.9050916, (47, 109): 108.9047553,
    (50, 118): 117.9016066, (53, 127): 126.9044719, (53, 131): 130.9061263,
    (55, 133): 132.9054520, (55, 137): 136.9070895,
    (56, 137): 136.9058271, (56, 138): 137.9052472,
    (58, 140): 139.9054431, (62, 152): 151.9197397,
    (74, 184): 183.9509312, (78, 195): 194.9647943,
    (79, 197): 196.9665688, (80, 202): 201.9706434,
    (82, 204): 203.9730440, (82, 206): 205.9744657, (82, 207): 206.9758973,
    (82, 208): 207.9766525, (82, 210): 209.9841888,
    (83, 209): 208.9803991,
    (84, 210): 209.9828741,
    (86, 222): 222.0175782, (88, 226): 226.0254103,
    (90, 232): 232.0380558, (92, 234): 234.0409523, (92, 235): 235.0439301,
    (92, 238): 238.0507884, (93, 239): 239.0529390, (94, 239): 239.0521636,
    (95, 241): 241.0568293,
}

# ── Таблица распадов: (Z, A) → (режим, T½ с, Q МэВ, Eγ МэВ...) ──────────────
# режимы: 'alpha', 'beta-', 'beta+', 'EC', 'gamma', 'SF'
DECAY_TABLE = {
    (1, 3):   ("beta-", 3.887e8, 0.01859),
    (6, 14):  ("beta-", 1.808e11, 0.15648),
    (19, 40): ("beta-", 3.956e16, 1.311),          # 89.3% β⁻; 10.7% ЭЗ
    (19, 40, "EC"): ("EC", 4.26e16, 1.505),
    (27, 60): ("beta-", 1.6635e8, 2.824),          # + γ 1.173/1.332
    (55, 137): ("beta-", 9.49e8, 1.176),           # + γ 0.662
    (38, 90): ("beta-", 9.12e8, 0.546),
    (53, 131): ("beta-", 6.929e5, 0.971),          # + γ 0.364
    (11, 22): ("beta+", 8.21e7, 2.842),
    (9, 18):  ("beta+", 6.586e3, 1.656),
    (84, 210): ("alpha", 1.196e7, 5.407),
    (86, 222): ("alpha", 3.30e5, 5.590),
    (88, 226): ("alpha", 5.05e10, 4.871),
    (90, 232): ("alpha", 4.42e17, 4.083),
    (92, 235): ("alpha", 2.22e16, 4.679),
    (92, 238): ("alpha", 1.41e17, 4.270),
    (94, 239): ("alpha", 7.60e11, 5.245),
    (95, 241): ("alpha", 1.36e10, 5.638),
}
GAMMA_CASCADE = {          # γ-каскады после β-распада (МэВ)
    (27, 60): (1.1732, 1.3325),
    (55, 137): (0.6617,),
    (53, 131): (0.3645,),
}


# ── Формула Вайцзеккера, откалиброванная МНК по реальным ядрам ─────────────
_MAGIC = (2, 8, 20, 28, 50, 82, 126)
_FIT_DATA = [  # (Z, N, BE_MeV) — экспериментальные энергии связи
    (2, 2, 28.2957), (6, 6, 92.1618), (8, 8, 127.6193),
    (20, 20, 342.0522), (26, 30, 492.2585), (82, 126, 1636.4454),
    (92, 146, 1801.6950),
]
_WFIT = None


def _weizsaecker_coeffs():
    """МНК-фит коэффициентов Вайцзеккера по экспериментальным ядрам.
    Знаковая конвенция физическая: все коэффициенты (aV, aS, aC, aA, aP) > 0,
    BE = aV·A − aS·A^(2/3) − aC·Z²/A^(1/3) − aA·(N−Z)²/A + aP·δ/√A + aSh·S."""
    global _WFIT
    if _WFIT is not None:
        return _WFIT
    import numpy as np
    X, y = [], []
    for Z, N, BE in _FIT_DATA:
        A = Z + N
        shell = sum(math.exp(-((N - m) ** 2 + (Z - m) ** 2) / 8.0) for m in _MAGIC)
        delta = 1.0 if (Z % 2 == 0 and N % 2 == 0) else \
                (-1.0 if (Z % 2 == 1 and N % 2 == 1) else 0.0)
        X.append([A, -A ** (2 / 3), -Z ** 2 / A ** (1 / 3),
                  -(N - Z) ** 2 / A, delta / math.sqrt(A), shell])
        y.append(BE)
    coeffs, *_ = np.linalg.lstsq(np.array(X), np.array(y), rcond=None)
    # физические коэффициенты (aV, aS, aC, aA, aP) — только > 0;
    # оболочечная поправка aSh может быть отрицательной (компенсация
    # альфа-кластеризации лёгких ядер — известная аномалия Вайцзеккера)
    _WFIT = (max(0.0, float(coeffs[0])), max(0.0, float(coeffs[1])),
             max(0.0, float(coeffs[2])), max(0.0, float(coeffs[3])),
             max(0.0, float(coeffs[4])), float(coeffs[5]))
    return _WFIT


def weizsaecker_be_MeV(Z: int, N: int) -> float:
    """Энергия связи ядра (МэВ) — Вайцзеккер с калиброванными коэффициентами."""
    A = Z + N
    if A <= 0:
        return 0.0
    aV, aS, aC, aA, aP, aSh = _weizsaecker_coeffs()
    delta = 1.0 if (Z % 2 == 0 and N % 2 == 0) else \
            (-1.0 if (Z % 2 == 1 and N % 2 == 1) else 0.0)
    shell = sum(math.exp(-((N - m) ** 2 + (Z - m) ** 2) / 8.0) for m in _MAGIC)
    be = (aV * A - aS * A ** (2 / 3) - aC * Z ** 2 / A ** (1 / 3)
          - aA * (N - Z) ** 2 / A + aP * delta / math.sqrt(A) + aSh * shell)
    return max(0.0, be)


def nuclear_mass_u(Z: int, A: int) -> float:
    """Масса атома (u): из таблицы, иначе Вайцзеккер. Для A=1 используем нуклон."""
    if (Z, A) in ISOTOPE_MASSES:
        return ISOTOPE_MASSES[(Z, A)]
    if A == 1:
        return (m_p_kg if Z == 1 else m_n_kg) / u_kg
    N = A - Z
    m_nucleons = (Z * m_p_kg + N * m_n_kg) / u_kg
    return m_nucleons - weizsaecker_be_MeV(Z, N) / U_TO_MEV


def nucleon_mass_u(kind: str) -> float:
    return (m_p_kg if kind == "p" else m_n_kg) / u_kg


# ── ЯДРО ────────────────────────────────────────────────────────────────────
class Nucleus:
    """Атомное ядро: Z протонов + N нейтронов с энергией связи и распадами."""
    __slots__ = ("Z", "N", "A", "mass_u", "mass_kg", "BE_MeV", "radius_m",
                 "charge_C", "spin", "parity", "half_life_s", "decay_mode",
                 "decay_Q_MeV", "gamma_MeV", "excited_MeV", "_nucleons")

    def __init__(self, Z: int, N: int, mass_u: float | None = None,
                 half_life_s: float | None = None,
                 decay_mode: str | None = None, decay_Q_MeV: float = 0.0,
                 gamma_MeV: tuple = (), excited_MeV: float = 0.0):
        self.Z = Z
        self.N = N
        self.A = Z + N
        self.mass_u = mass_u if mass_u is not None else nuclear_mass_u(Z, self.A)
        self.mass_kg = self.mass_u * u_kg
        # дефект массы: атомная масса включает Z электронов
        m_free = (Z * m_p_kg + N * m_n_kg + Z * m_e_kg) / u_kg
        self.BE_MeV = (m_free - self.mass_u) * U_TO_MEV   # дефект массы → BE
        self.radius_m = 1.2e-15 * self.A ** (1 / 3)       # R = r₀·A^(1/3)
        self.charge_C = Z * e_charge
        self.spin = 0.0 if (Z % 2 == 0 and N % 2 == 0) else \
            (0.5 if self.A % 2 == 1 else 1.0)
        self.parity = +1 if (Z % 2 == 0 and N % 2 == 0) else -1
        # распад: из таблицы или явно переданный
        row = DECAY_TABLE.get((Z, self.A))
        if row is None and half_life_s is None and decay_mode is None and \
                (Z, self.A) == (19, 40):
            row = DECAY_TABLE[(19, 40)]   # доминирующая мода ⁴⁰K
        if row is not None:
            mode, t12, q = row[0], row[1], row[2]
            self.decay_mode, self.half_life_s, self.decay_Q_MeV = mode, t12, q
        else:
            self.decay_mode = decay_mode
            self.half_life_s = half_life_s if half_life_s is not None else float("inf")
            self.decay_Q_MeV = decay_Q_MeV
        self.gamma_MeV = gamma_MeV or GAMMA_CASCADE.get((Z, self.A), ())
        self.excited_MeV = excited_MeV
        self._nucleons = None

    @classmethod
    def from_Z_A(cls, Z: int, A: int, **kw) -> "Nucleus":
        return cls(Z, A - Z, **kw)

    @classmethod
    def from_symbol(cls, sym: str, A: int, **kw) -> "Nucleus":
        from .elements import ELEMENTS, SYM_TO_Z
        Z = SYM_TO_Z[sym]
        return cls(Z, A - Z, **kw)

    @property
    def stable(self) -> bool:
        return self.decay_mode is None

    @property
    def binding_per_nucleon_MeV(self) -> float:
        return self.BE_MeV / self.A if self.A else 0.0

    def nucleons(self) -> list:
        """Список нуклонов (лениво, для квантового микроскопа)."""
        if self._nucleons is None:
            self._nucleons = [Proton() for _ in range(self.Z)] + \
                             [Neutron() for _ in range(self.N)]
        return self._nucleons

    def valence_quarks(self) -> list:
        q = []
        for n in self.nucleons():
            q.extend(n.build_valence_quarks())
        return q

    # ── РАСПАДЫ ──
    def decay(self, rng=None) -> dict:
        """Произвести распад. Возвращает событие с продуктами, Q и проверкой
        законов сохранения. rng — numpy Generator или random.Random."""
        if rng is None:
            import random
            rng = random.Random()
        if self.decay_mode is None:
            return {"mode": "stable", "products": [], "Q_MeV": 0.0,
                    "conservation_ok": True}
        mode = self.decay_mode
        q_mev = self.decay_Q_MeV
        products = []
        if mode == "alpha":
            # (Z,A) → (Z−2,A−4) + α, двухчастичная кинематика
            daughter = Nucleus(self.Z - 2, self.A - 4 - (self.Z - 2))
            e_alpha_mev = q_mev * (self.A - 4) / self.A
            products = [AlphaParticle(e_kin_eV=e_alpha_mev * 1e6)]
        elif mode == "beta-":
            # n → p + e⁻ + ν̄e внутри ядра: (Z,A) → (Z+1,A) + e⁻ + ν̄e
            daughter = Nucleus(self.Z + 1, self.A - (self.Z + 1))
            e_e = self._sample_beta_energy(q_mev, rng)
            products = [make_particle("e-", e_kin_eV=e_e),
                        make_particle("nu_e_bar", e_kin_eV=q_mev * 1e6 - e_e)]
        elif mode == "beta+":
            # p → n + e⁺ + νe: (Z,A) → (Z−1,A)
            daughter = Nucleus(self.Z - 1, self.A - (self.Z - 1))
            e_e = self._sample_beta_energy(q_mev, rng)
            products = [make_particle("e+", e_kin_eV=e_e),
                        make_particle("nu_e", e_kin_eV=q_mev * 1e6 - e_e)]
        elif mode == "EC":
            # p + e⁻ → n + νe (электронный захват): (Z,A) → (Z−1,A)
            daughter = Nucleus(self.Z - 1, self.A - (self.Z - 1))
            products = [make_particle("nu_e", e_kin_eV=q_mev * 1e6)]
        else:
            daughter = self
        # γ-каскад возбуждённого дочернего ядра
        gammas = [Photon(e_kin_eV=eg * 1e6) for eg in self.gamma_MeV]
        # проверка консервации (на уровне нуклонов-частиц)
        reactants = [Proton() for _ in range(self.Z)] + [Neutron() for _ in range(self.N)]
        prods = [Proton() for _ in range(daughter.Z)] + \
                [Neutron() for _ in range(daughter.N)] + products
        ok, viol = check_conservation(prods, reactants)
        return {
            "mode": mode, "daughter": daughter, "products": products,
            "gammas": gammas, "Q_MeV": q_mev,
            "conservation_ok": ok, "violations": viol,
        }

    @staticmethod
    def _sample_beta_energy(q_mev: float, rng) -> float:
        """Кинетическая энергия электрона из β-спектра Ферми
        p·E·(Q−E)² (приближение разрешённого перехода), эВ."""
        q_ev = q_mev * 1e6
        if q_ev <= 0:
            return 0.0
        m_e_ev = m_e_kg * c ** 2 / e_charge
        e_max = q_ev
        best_x, best_w = 0.5, 0.0
        for _ in range(64):  # реджекшн-семплинг
            x = rng.random() if hasattr(rng, "random") else float(rng.random())
            e = x * e_max
            p = math.sqrt(e * (e + 2 * m_e_ev))
            w = p * (e + m_e_ev) * (e_max - e) ** 2
            if w > best_w:
                best_w, best_x = w, x
        return best_x * e_max

    def __repr__(self) -> str:
        return f"<Nucleus Z={self.Z} N={self.N} A={self.A} BE={self.BE_MeV:.2f} МэВ>"
