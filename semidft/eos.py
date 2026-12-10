"""역할: E-V 곡선을 3차 Birch-Murnaghan 식으로 피팅합니다.

E(V) = E0 + (9 V0 B0 / 16) × [ (x-1)^3 B0' + (x-1)^2 (6 - 4x) ],  x = (V0/V)^(2/3)

fit_birch_murnaghan(V, E) → V0, E0, B0, B0', 잔차
단위는 넣은 값을 따름 (이 프로젝트: V는 Å^3, E는 eV → B0는 eV/Å^3).
"""
import numpy as np
from scipy.optimize import curve_fit

EV_A3_TO_GPA = 160.21766208


def birch_murnaghan(V, E0, V0, B0, B0p):
    x = (V0 / V) ** (2.0 / 3.0)
    return E0 + 9.0 * V0 * B0 / 16.0 * ((x - 1) ** 3 * B0p + (x - 1) ** 2 * (6 - 4 * x))


def fit_birch_murnaghan(V, E):
    V, E = np.asarray(V, float), np.asarray(E, float)
    # 초기값: 포물선 피팅
    c2, c1, c0 = np.polyfit(V, E, 2)
    V0 = -c1 / (2 * c2)
    p0 = [c0 - c1 ** 2 / (4 * c2), V0, 2 * c2 * V0, 4.0]
    popt, pcov = curve_fit(birch_murnaghan, V, E, p0=p0, maxfev=20000)
    err = np.sqrt(np.diag(pcov))
    E0, V0, B0, B0p = popt
    return {
        "E0": E0, "V0": V0, "B0": B0, "B0p": B0p,
        "B0_GPa": B0 * EV_A3_TO_GPA, "B0_GPa_err": err[2] * EV_A3_TO_GPA,
        "V0_err": err[1], "B0p_err": err[3],
        "residuals": E - birch_murnaghan(V, *popt),
    }
