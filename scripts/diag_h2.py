#!/usr/bin/env python3
"""Диагностика стабильности изолированного H2 в World.step.

Варьирует: nsub, термостат, сдвиг ЛДж, наличие ЛДж/Морзе.
Считает полную энергию E = KE + U_LJ(shift) + U_Morse точно по формулам ядер.
Признаки взрыва: KE/атом > 10 эВ, r > 100 нм, NaN.
"""
import argparse
import math
import sys
import numpy as np

sys.path.insert(0, ".")
from chemisim.engine.world import World
from chemisim.constants import e_charge, k_B, m_p_kg

E_CHARGE = e_charge


def energies(w: World, use_shift: bool, use_lj: bool, use_morse: bool):
    n = w.soa.n
    pos = w.soa.pos[:n]
    KE = w.soa.kinetic_energy_J()
    # УЛДж со сдвигом (как в ядре): U = U(r) − U(rc) − F(rc)·(r − rc), r < rc
    u_lj = 0.0
    if use_lj and n > 1:
        # 1-2 соседи по связи исключены из ЛДж (как в ядре)
        bonded = set()
        if use_morse and len(w.bond_ij):
            for b in w.bond_ij:
                bonded.add((min(int(b[0]), int(b[1])), max(int(b[0]), int(b[1]))))
        if (0, 1) in bonded:
            u_lj = 0.0
        else:
            cutoff = 3.5 * float(np.max(w.soa.sigma_nm[:n])) * 1e-9
            d = pos[0] - pos[1]
            r = float(np.sqrt(np.dot(d, d)))
            s = 0.5 * (w.soa.sigma_nm[0] + w.soa.sigma_nm[1]) * 1e-9
            eps = math.sqrt(max(w.soa.eps_eV[0], 0) * max(w.soa.eps_eV[1], 0)) * E_CHARGE
            if r < cutoff:
                sr6 = (s / r) ** 6
                u = 4 * eps * (sr6 ** 2 - sr6)
                src6 = (s / cutoff) ** 6
                u_rc = 4 * eps * (src6 ** 2 - src6)
                f_rc = 24 * eps * (2 * src6 ** 2 - src6) / cutoff
                u_lj = u - u_rc + (f_rc * (r - cutoff) if use_shift else 0.0)
                if not use_shift:
                    u_lj = u  # без сдвига: полный ЛДж внутри cutoff
    u_morse = 0.0
    if use_morse and len(w.bond_ij):
        d = pos[int(w.bond_ij[0, 0])] - pos[int(w.bond_ij[0, 1])]
        r = float(np.sqrt(np.dot(d, d)))
        x = 17.0 * (r * 1e9 - w.bond_r0[0])
        u_morse = w.bond_de[0] * E_CHARGE * (math.exp(-2 * x) - 2 * math.exp(-x))
    return KE, u_lj, u_morse, KE + u_lj + u_morse


def run(args):
    w = World(box_nm=(20, 20, 20), t_k=args.t_k, seed=args.seed)
    idx = w.add_molecule("H2", center_nm=(10.0, 10.0, 10.0), vel_m_s=(0, 0, 0))
    w._thermalize_indices(idx, args.t_k)
    w.nsub_override = args.nsub
    w.thermostat_on = args.thermostat
    if not args.walls:
        import chemisim.engine.world as wm
        wm.wall_force = lambda *a, **kw: None
    if not args.morse:
        w.bond_ij = np.zeros((0, 2), dtype=np.int64)
        w.bond_de = np.zeros(0)
        w.bond_r0 = np.zeros(0)
    if not args.lj:
        for i in idx:
            w.soa.eps_eV[i] = 0.0

    ke0, ul0, um0, e0 = energies(w, args.shift, args.lj, args.morse)
    print(f"t0: r={np.linalg.norm(w.soa.pos[idx[0]]-w.soa.pos[idx[1]])*1e9:.5f} нм "
          f"KE={ke0/e_charge:.6f} эВ U_lj={ul0/e_charge:.6f} U_m={um0/e_charge:.6f} "
          f"E={e0/e_charge:.6f} эВ |v|={np.linalg.norm(w.soa.vel[idx[0]]):.0f} м/с")
    print(f"    eps_eV={[float(w.soa.eps_eV[i]) for i in idx]} "
          f"sigma_nm={[float(w.soa.sigma_nm[i]) for i in idx]} "
          f"bond_de={[float(d) for d in w.bond_de]} "
          f"bond_r0={[float(r) for r in w.bond_r0]} "
          f"cutoff={3.5*float(np.max(w.soa.sigma_nm[:w.soa.n]))} нм")
    bad = None
    rmin = 1e9
    for step in range(args.steps):
        w.step(2e-15)
        ke, ul, um, et = energies(w, args.shift, args.lj, args.morse)
        r = float(np.linalg.norm(w.soa.pos[idx[0]] - w.soa.pos[idx[1]])) * 1e9
        rmin = min(rmin, r)
        if not math.isfinite(et) or not math.isfinite(ke):
            bad = f"NaN на шаге {step}"; break
        if ke / e_charge > 10.0:
            bad = f"KE>10 эВ на шаге {step} (KE={ke/e_charge:.3g} эВ, r={r:.3g} нм)"; break
        if r > 100.0:
            bad = f"r>100 нм на шаге {step} (KE={ke/e_charge:.3g} эВ)"; break
        if step % args.every == 0 or step < 3:
            de = et - e0
            print(f"  s{step:5d}: r={r:9.5f} нм KE={ke/e_charge:9.5f} эВ "
                  f"U_lj={ul/e_charge:9.5f} U_m={um/e_charge:9.5f} "
                  f"ΔE={de/e_charge:+.5f} эВ")
    else:
        print(f"ОК: {args.steps} шагов, r_min={rmin:.5f} нм, "
              f"KE_кон={energies(w, args.shift, args.lj, args.morse)[0]/e_charge:.5f} эВ")
        return 0
    print(f"ВЗРЫВ: {bad}; r_min до этого = {rmin:.5f} нм")
    return 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--t-k", type=float, default=300.0)
    ap.add_argument("--nsub", type=int, default=4)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--every", type=int, default=500)
    ap.add_argument("--thermostat", action="store_true")
    ap.add_argument("--no-walls", action="store_false", dest="walls", default=True)
    ap.add_argument("--shift", action="store_true", dest="shift", default=True)
    ap.add_argument("--no-shift", action="store_false", dest="shift")
    ap.add_argument("--lj", action="store_true", default=True)
    ap.add_argument("--no-lj", action="store_false", dest="lj")
    ap.add_argument("--morse", action="store_true", default=True)
    ap.add_argument("--no-morse", action="store_false", dest="morse")
    a = ap.parse_args()
    label = (f"nsub={a.nsub} T={a.t_k}K thermo={a.thermostat} walls={a.walls} "
             f"shift={a.shift} lj={a.lj} morse={a.morse}")
    print(f"=== {label} ===")
    rc = run(a)
    sys.exit(rc)


if __name__ == "__main__":
    main()
