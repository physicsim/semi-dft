"""역할: 밴드 극점 근처의 E(k)에 다항식을 맞춰 유효질량을 구합니다.

E(k) ≈ E0 + c2·k² (+ c4·k⁴)  →  m*/m0 = (ħ²/2m0) / c2
ħ²/2m0 = 3.80998 eV·Å²   (k는 Å⁻¹ 단위로 바꿔서 피팅)

전자(전도대 바닥)는 c2 > 0, 정공(가전자대 꼭대기)은 c2 < 0이라
정공 질량은 부호를 바꿔 양수로 보고합니다.
"""
import numpy as np

HBAR2_2M0 = 3.80998  # eV·Å²


def tpiba_to_inv_angstrom(k, a):
    """2π/a 단위 → Å⁻¹."""
    return np.asarray(k, float) * 2 * np.pi / a


def fit_curvature(x, E, quartic=False, odd=False):
    """x(Å⁻¹, 극점 기준), E(eV)에 다항식 피팅 → 2차 계수 c2 (eV·Å²).

    quartic : 4차 항까지 넣어 비포물선성을 흡수
    odd     : 1·3차 항도 허용 (극점 위치를 정확히 모를 때)
    """
    x, E = np.asarray(x, float), np.asarray(E, float)
    powers = [0, 2] + ([4] if quartic else [])
    if odd:
        powers += [1] + ([3] if quartic else [])
    A = np.column_stack([x ** p for p in powers])
    coef, *_ = np.linalg.lstsq(A, E, rcond=None)
    return coef[powers.index(2)]


def mass_from_c2(c2, hole=False):
    m = HBAR2_2M0 / c2
    return -m if hole else m


def mass_vs_range(x, E, ranges, hole=False, odd=False):
    """피팅 범위 |x| ≤ R 를 바꿔가며 2차식으로 구한 질량 목록."""
    x, E = np.asarray(x, float), np.asarray(E, float)
    out = []
    for R in ranges:
        sel = np.abs(x) <= R + 1e-12
        if sel.sum() < (4 if odd else 3):
            out.append(np.nan)
            continue
        out.append(mass_from_c2(fit_curvature(x[sel], E[sel], odd=odd), hole))
    return np.array(out)


def find_minimum(t, E, deg=4):
    """1차원 스캔 (t, E)에서 다항식으로 최솟값 위치를 정밀하게 찾음."""
    p = np.polyfit(t, E, deg)
    tt = np.linspace(min(t), max(t), 20001)
    return tt[np.argmin(np.polyval(p, tt))]
