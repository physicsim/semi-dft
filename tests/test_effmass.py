"""유효질량 피팅이 정답을 아는 포물선·비포물선 밴드에서 질량을 되찾는지 확인."""
import numpy as np

from semidft.effmass import (HBAR2_2M0, find_minimum, fit_curvature,
                             mass_from_c2, mass_vs_range)


def test_parabolic_electron_and_hole():
    x = np.linspace(-0.1, 0.1, 21)
    assert abs(mass_from_c2(fit_curvature(x, 1.0 + HBAR2_2M0 / 0.19 * x**2)) - 0.19) < 1e-9
    m = mass_from_c2(fit_curvature(x, -HBAR2_2M0 / 0.5 * x**2), hole=True)
    assert abs(m - 0.5) < 1e-9


def test_quartic_absorbs_nonparabolicity():
    x = np.linspace(-0.15, 0.15, 31)
    E = HBAR2_2M0 / 0.9 * x**2 - 20 * x**4
    assert abs(mass_from_c2(fit_curvature(x, E, quartic=True)) - 0.9) < 1e-6
    m = mass_vs_range(x, E, [0.02, 0.15])
    assert abs(m[0] - 0.9) < abs(m[1] - 0.9)        # 좁은 범위가 더 정확


def test_find_minimum_and_offcenter_fit():
    t = np.linspace(0.75, 0.95, 41)
    assert abs(find_minimum(t, (t - 0.852) ** 2) - 0.852) < 1e-4
    x = np.linspace(-0.05, 0.05, 21)
    E = HBAR2_2M0 / 0.9 * (x - 0.003) ** 2           # 극점이 살짝 어긋난 경우
    assert abs(mass_from_c2(fit_curvature(x, E, odd=True)) - 0.9) < 1e-6
