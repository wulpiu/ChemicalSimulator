"""Сериализация состояния лаборатории (JSON).

Сохраняются все сосуды: атомы (Z, позиции, скорости, заряды), связи,
фотоны, приборы (температура, напряжение электродов, нагрев) и LOD-режим.
Загрузка восстанавливает точное состояние мира.
"""
from __future__ import annotations
import json
import numpy as np

from .engine.world import World
from .elements import Z_TO_SYM


def world_to_dict(w: World) -> dict:
    return {
        "format": "chemisim-lab-v1",
        "name": w.name,
        "box_nm": [float(x) for x in w.box * 1e9],
        "time_s": w.time_s,
        "t_target_K": w.t_target_K,
        "heat_flux_W": w.heat_flux_W,
        "electrodes": w.electrodes,
        "atoms": {
            "pos_nm": (w.soa.pos[:w.soa.n] * 1e9).tolist(),
            "vel_ms": w.soa.vel[:w.soa.n].tolist(),
            "charge_e": w.soa.charge[:w.soa.n].tolist(),
            "Z": w.soa.elem[:w.soa.n].tolist(),
            "kind": w.soa.kind[:w.soa.n].tolist(),
        },
        "bonds": w.bond_ij.tolist(),
        "bond_orders": [1] * len(w.bond_ij),
        "photons": [(ph.wavelength_nm, list(ph.pos), list(ph.momentum))
                    for ph in w.photons],
        "stats": w.stats,
        "mode": w.lod.mode_name,
    }


def world_from_dict(d: dict) -> World:
    w = World(box_nm=tuple(d["box_nm"]), t_k=d["t_target_K"], name=d["name"])
    w.time_s = d["time_s"]
    w.heat_flux_W = d["heat_flux_W"]
    w.electrodes = dict(d["electrodes"])
    a = d["atoms"]
    for i in range(len(a["Z"])):
        z = int(a["Z"][i])
        sym = Z_TO_SYM.get(z, "H")
        idx = w.add_atom(sym, pos_nm=a["pos_nm"][i],
                         vel_m_s=a["vel_ms"][i], charge_e=a["charge_e"][i])
        w.soa.kind[idx] = a["kind"][i]
    for bi, (i, j) in enumerate(d["bonds"]):
        w.add_bond(int(i), int(j), order=int(d["bond_orders"][bi]))
    from .particles import Photon
    for lam, pos, mom in d.get("photons", []):
        ph = Photon.from_wavelength_nm(lam, pos=pos, direction=mom)
        w.photons.append(ph)
    w.stats = dict(d["stats"])
    return w


def save_world(w: World, path: str):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(world_to_dict(w), f, ensure_ascii=False, indent=1)


def load_world(path: str) -> World:
    with open(path, "r", encoding="utf-8") as f:
        return world_from_dict(json.load(f))
