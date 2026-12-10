"""EOS 피팅이 정답을 아는 가짜 데이터에서 값을 되찾는지 확인 (pw.x 불필요)."""
import numpy as np

from semidft.eos import birch_murnaghan, fit_birch_murnaghan


def test_recovers_known_parameters():
    V0, B0, B0p = 40.9, 0.55, 4.2              # Å^3, eV/Å^3, 무차원
    V = np.linspace(37, 45, 7)
    E = birch_murnaghan(V, -215.0, V0, B0, B0p)
    fit = fit_birch_murnaghan(V, E)
    assert abs(fit["V0"] - V0) < 1e-4
    assert abs(fit["B0"] - B0) < 1e-4
    assert abs(fit["B0p"] - B0p) < 1e-2
