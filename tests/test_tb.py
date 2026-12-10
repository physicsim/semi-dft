"""sp3s* 강결합 모델 검증: 해석해, 대칭, Hellmann-Feynman 미분."""
import numpy as np

from semidft import tb


def test_gamma_point_analytic():
    # Si: Γ1 = Es + Vss, Γ25' = Ep - Vxx (= 0, 가전자대 꼭대기), Γ15 = Ep + Vxx
    e = tb.bands([(0, 0, 0)], tb.VOGL["Si"])[0]
    assert np.isclose(e[0], -12.5) and np.allclose(e[1:4], 0.0) and np.allclose(e[4:7], 3.43)
    # GaAs: 2×2 블록 고유값 → 갭 1.55 eV (Vogl이 맞춘 값)
    g = tb.bands([(0, 0, 0)], tb.VOGL["GaAs"])[0]
    assert np.allclose(g[1:4], 0.0, atol=1e-5) and np.isclose(g[4], 1.55, atol=1e-3)


def test_hermitian_and_diamond_degeneracy_at_X():
    H = tb.hamiltonian((0.3, 0.1, 0.7), tb.VOGL["GaAs"])
    assert np.allclose(H, H.conj().T)
    e = tb.bands([(0, 1, 0)], tb.VOGL["Si"])[0]      # 다이아몬드 X점: 모든 밴드가 2중 축퇴
    assert np.allclose(e[0::2], e[1::2], atol=1e-8)


def test_silicon_indirect_gap():
    t0, m_l, m_t, gap = tb.si_like_valley(tb.VOGL["Si"], 5.431)
    assert 0.6 < t0 < 0.9 and abs(gap - 1.17) < 0.02


def test_hellmann_feynman_matches_finite_difference():
    P = tb.as_vector(tb.VOGL["GaAs"])
    k = [(0.13, 0.41, 0.22)]
    _, dE = tb.bands_and_derivatives(k, P)
    h = 1e-6
    for p in range(len(P)):
        step = np.eye(len(P))[p] * h
        num = (tb.bands(k, P + step) - tb.bands(k, P - step))[0] / (2 * h)
        assert np.allclose(num, dE[0, :, p], atol=1e-6)
