"""Инспектор: «квантовый паспорт» выбранной частицы.

Клик по атому → паспорт элемента (оболочки, квантовые числа, свойства);
в квантовом режиме — паспорт кварка/нуклона (аромат, цвет, заряд, спин).
"""
from __future__ import annotations
import numpy as np

from ..elements import ELEMENTS, SYM_TO_Z
from ..atom import Atom


def atom_passport(world, idx: int) -> list:
    """Строки паспорта атома/иона по индексу SoA."""
    z = int(world.soa.elem[idx])
    if z <= 0:
        return ["Свободная частица (не атом)"]
    el = ELEMENTS[z]
    charge = world.soa.charge[idx]
    lines = [
        f"{el.name_ru} ({el.symbol}), Z={z}",
        f"лат: {el.name_lat}",
        f"заряд: {charge:+.1f} e",
        f"масса: {el.mass_u:.3f} u = {world.soa.mass[idx]:.3e} кг",
        f"IE1: {el.IE1_kJmol:.0f} кДж/моль, EN: {el.EN:.2f}",
        f"r_ков: {el.r_cov_pm} пм, r_вдв: {el.r_vdw_pm} пм",
        f"T_пл: {el.T_melt_K:.0f} K, T_кип: {el.T_boil_K:.0f} K",
        f"ρ: {el.rho_gcm3:.2f} г/см³" if el.rho_gcm3 else "ρ: —",
    ]
    try:
        at = Atom(z)
        lines.append(f"конфигурация: {at.electron_config_str()}")
        lines.append(f"E_ион = {at.IE1_eV():.3f} эВ")
        lines.append(f"валентных e⁻: {at.valence_electrons()}")
    except Exception:
        pass
    return lines


def quark_passport(quark) -> list:
    """Паспорт кварка/нуклона из QuantumScope."""
    qn = quark.qn()
    name = qn.get("name", quark.symbol)
    lines = [
        f"{name} — фундаментальная частица",
        f"заряд: {qn.get('charge_e', 0):+.3f} e",
        f"спин: {qn.get('spin', 0):.1f} ħ",
        f"масса: {qn.get('mass_MeV', 0):.1f} МэВ/c²",
    ]
    if "color" in qn and qn["color"]:
        lines.append(f"цветовой заряд: {qn['color']}")
    if "baryon" in qn:
        lines.append(f"барионное число: {qn['baryon']:.1f}")
    if "flavor" in qn:
        lines.append(f"аромат: {qn['flavor']}")
    return lines


def photon_passport(photon) -> list:
    return [
        "Фотон γ — квант света",
        f"E = {photon.e_kin_eV:.4f} эВ",
        f"λ = {photon.wavelength_nm:.2f} нм (вакуум)",
        f"p = E/c = {photon.e_kin_eV * 1.602176634e-19 / 2.99792458e8:.3e} кг·м/с",
        f"спин = 1 ħ (бозон)",
    ]
