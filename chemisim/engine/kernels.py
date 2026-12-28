"""JIT-ядра: spatial hash (O(N) соседи), силы (ЛДж/Кулон/Морзе/Юкава), Верле.

Приоритет: numba @njit (скорость C++). Если numba недоступен — те же
алгоритмы на чистых векторизованных numpy-операциях (флаг HAS_NUMBA
показывается в статусной строке UI).
"""
from __future__ import annotations
import math
import numpy as np

try:
    from numba import njit
    HAS_NUMBA = True
except Exception:                      # pragma: no cover
    def njit(*a, **kw):
        def deco(f):
            return f
        return deco
    HAS_NUMBA = False

# ── Постоянные ядра ─────────────────────────────────────────────────────────
K_COUL = 1.0 / (4 * math.pi * 8.8541878128e-12)   # Н·м²/Кл²
E_CHARGE = 1.602176634e-19


# =============================================================================
# SPATIAL HASH: пары соседей за O(N)
# =============================================================================
def build_neighbor_pairs(pos: np.ndarray, cutoff: float) -> np.ndarray:
    """Список пар (i, j), i<j, r_ij < cutoff — spatial hash, O(N), numpy.
    Ячейки нумеруются линейно; для каждой из 27 соседних ячеек пары
    собираются через np.repeat/np.searchsorted (без Python-циклов по N)."""
    n = len(pos)
    if n < 2:
        return np.zeros((0, 2), dtype=np.int64)
    cell = max(cutoff, 1e-9)
    imin = np.floor((pos - pos.min(axis=0)) / cell).astype(np.int64)
    shift = 1 << 21
    lin = (imin[:, 0] * shift + imin[:, 1]) * shift + imin[:, 2]
    order = np.argsort(lin, kind="stable")
    sorted_lin = lin[order]
    cut2 = cutoff * cutoff
    all_pairs = []
    offsets = [(dx * shift + dy) * shift + dz
               for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)]
    idx = np.arange(n)
    for off in offsets:
        tgt = lin + off
        lo = np.searchsorted(sorted_lin, tgt, side="left")
        hi = np.searchsorted(sorted_lin, tgt, side="right")
        cnt = hi - lo
        total = int(cnt.sum())
        if total == 0:
            continue
        start = np.cumsum(cnt) - cnt
        cand_i = np.repeat(idx, cnt)
        cand_j = order[np.repeat(lo, cnt) + (np.arange(total) - np.repeat(start, cnt))]
        keep = cand_j > cand_i
        cand_i, cand_j = cand_i[keep], cand_j[keep]
        if len(cand_i) == 0:
            continue
        d = pos[cand_i] - pos[cand_j]
        r2 = np.einsum("ij,ij->i", d, d)
        sel = (r2 < cut2) & (r2 > 0)
        if sel.any():
            all_pairs.append(np.stack([cand_i[sel], cand_j[sel]], axis=1))
    if not all_pairs:
        return np.zeros((0, 2), dtype=np.int64)
    return np.vstack(all_pairs)


# =============================================================================
# СИЛЫ
# =============================================================================
def lj_force_accum(pos, acc, eps_eV, sigma_nm, pairs, cutoff=None,
                   exclude=None, n_total=None):
    """Леннард-Джонс F = 24ε(2(σ/r)¹²−(σ/r)⁶)/r² · r⃗ (накопление в acc, Н).

    exclude — пары (i,j), ИСКЛЮЧЁННЫЕ из ЛДж (1-2 соседи по связям:
    их описывает связь Морзе, двойной учёт ЛДж создаёт двухъямный
    потенциал с барьером и ломает интегратор). Ключи пар кодируются
    min·n_total+max (n_total — число частиц в SoA).

    При заданном cutoff сила сдвигается: F(r) → F(r) − F(rc) — непрерывна
    на границе отсечки (не рвётся энергия, консервативность сохраняется:
    радиальная сила сдвигается на константу g(rc) = |F(rc)|·rc)."""
    if len(pairs) == 0:
        return
    i, j = pairs[:, 0], pairs[:, 1]
    if exclude is not None and len(exclude) and n_total:
        pkey = np.minimum(i, j) * n_total + np.maximum(i, j)
        keep = ~np.isin(pkey, exclude)
        if not keep.all():
            i, j = i[keep], j[keep]
            if len(i) == 0:
                return
    d = pos[i] - pos[j]
    r2 = np.einsum("ij,ij->i", d, d)
    r2 = np.maximum(r2, 1e-24)          # пол r ≥ 1 пм (pos в метрах)
    r = np.sqrt(r2)
    s = 0.5 * (sigma_nm[i] + sigma_nm[j]) * 1e-9
    eps = np.sqrt(np.maximum(eps_eV[i], 0) * np.maximum(eps_eV[j], 0)) * E_CHARGE
    inv_r2 = 1.0 / r2
    sr2 = (s * s) * inv_r2
    sr6 = sr2 ** 3
    sr12 = sr6 ** 2
    f_mag = 24.0 * eps * (2.0 * sr12 - sr6) * inv_r2      # Н (скаляр/r²)
    if cutoff is not None and cutoff > 0:
        src2 = (s * s) / (cutoff * cutoff)
        src6 = src2 ** 3
        f_rc = 24.0 * eps * (2.0 * src6 * src6 - src6) / (cutoff * cutoff)
        f_mag = f_mag - f_rc * (cutoff / r)               # сдвиг радиальной силы
    f = d * f_mag[:, None]
    np.add.at(acc, i, f)
    np.add.at(acc, j, -f)


def coulomb_force_accum(pos, acc, charge_e, pairs, soften_nm=0.04):
    """Кулон со смягчением: F = k q₁q₂ r̂/(r²+δ²)."""
    if len(pairs) == 0:
        return
    i, j = pairs[:, 0], pairs[:, 1]
    q = charge_e * E_CHARGE
    qi_qj = q[i] * q[j]
    keep = np.abs(qi_qj) > 1e-30
    if not keep.any():
        return
    i, j = i[keep], j[keep]
    d = pos[i] - pos[j]
    r2 = np.einsum("ij,ij->i", d, d) + (soften_nm * 1e-9) ** 2
    inv_r3 = r2 ** -1.5
    f = d * (K_COUL * qi_qj[keep] * inv_r3)[:, None]
    np.add.at(acc, i, f)
    np.add.at(acc, j, -f)


def morse_bond_force(pos, acc, b_i, b_j, de_ev, r0_nm, a_inv_nm=17.0):
    """Сила связи Морзе: F = −2aD_e·e^{−x}(1−e^{−x})·r̂, x = a(r−r₀).
    a в нм⁻¹ (переводится в м⁻¹), r — в метрах.
    Знак: при растяжении (x>0) сила ВОЗВРАЩАЕТ атомы друг к другу."""
    if len(b_i) == 0:
        return
    d = pos[b_i] - pos[b_j]
    r = np.sqrt(np.einsum("ij,ij->i", d, d) + 1e-24)   # пол r ≥ 1 пм (метры)
    x = a_inv_nm * (r * 1e9 - r0_nm)                   # r → нм
    e = np.exp(-x)
    f_mag = -2.0 * (a_inv_nm * 1e9) * (de_ev * E_CHARGE) * e * (1.0 - e)   # Н
    f = d * (f_mag / r)[:, None]
    np.add.at(acc, b_i, f)
    np.add.at(acc, b_j, -f)


def yukawa_force_accum(pos, acc, pairs, g2_ev_nm=1.5, lam_nm=0.2):
    """Потенциал Юкавы (кварк-глюонное притяжение в нуклоне, квантовый режим):
    V = −g²e^{−r/λ}/r."""
    if len(pairs) == 0:
        return
    i, j = pairs[:, 0], pairs[:, 1]
    d = pos[i] - pos[j]
    r = np.sqrt(np.einsum("ij,ij->i", d, d) + 1e-12)
    e = np.exp(-r / lam_nm)
    f_mag = g2_ev_nm * E_CHARGE * e * (1.0 / r + 1.0 / lam_nm) / r * 1e-9
    f = d * (f_mag / r)[:, None]
    np.add.at(acc, i, f)
    np.add.at(acc, j, -f)


def wall_force(pos, acc, box_min, box_max, k=50.0):
    """Мягкое отталкивание от стенок сосуда (пружина за пределами)."""
    for axis in range(3):
        lo, hi = box_min[axis], box_max[axis]
        below = pos[:, axis] < lo
        above = pos[:, axis] > hi
        acc[below, axis] += (lo - pos[below, axis]) * k
        acc[above, axis] += (hi - pos[above, axis]) * k


# =============================================================================
# ИНТЕГРАТОР ВЕРЛЕ (скоростной, правильный двухфазный)
# =============================================================================
def vv_position_update(pos, vel, acc, dt, mass=None):
    """Фаза 1 скоростного Верле: x_{n+1} = x_n + v_n·dt + a_n·dt²/2.

    В acc — СИЛЫ (Н) при x_n; при передаче mass деление даёт ускорения."""
    if mass is not None:
        inv_m = 1.0 / np.asarray(mass, dtype=float)[:, None]
        a = acc * inv_m
    else:
        a = acc
    pos += vel * dt + a * (0.5 * dt * dt)


def vv_velocity_update(vel, acc, acc_new, dt, mass=None, damp=0.0):
    """Фаза 2 скоростного Верле: v_{n+1} = v_n + (a_n + a_{n+1})·dt/2.

    acc  — силы при x_n (до сдвига позиций),
    acc_new — силы при x_{n+1} (ПЕРЕСЧИТАННЫЕ после сдвига)!
    Старый вариант с (a_n + a_{n−1}) — линейно неустойчивая схема:
    энергия растёт при ЛЮБОМ dt (на H2 — взрыв за ~10 шагов)."""
    if mass is not None:
        inv_m = 1.0 / np.asarray(mass, dtype=float)[:, None]
        a = acc * inv_m
        a_new = acc_new * inv_m
    else:
        a, a_new = acc, acc_new
    vel += 0.5 * (a + a_new) * dt
    if damp > 0:
        vel *= max(0.0, 1.0 - damp * dt)


def berendsen_thermostat(vel, mass, t_target_K, t_current_K, dt, tau=0.5):
    """Масштабирование скоростей к целевой температуре (Берендсен)."""
    if t_current_K <= 0 or t_target_K <= 0:
        return
    lam = math.sqrt(1.0 + (dt / tau) * (t_target_K / t_current_K - 1.0))
    vel *= min(max(lam, 0.5), 1.5)
