"""역할: 섬아연광·다이아몬드 구조의 sp3s* 강결합(tight-binding) 모델 (12/18–12/19)

기저: 원자마다 s, px, py, pz, s* 5개 → 기본셀(원자 2개)에 10×10 해밀토니안.
  - 첫 원자(A)는 원점, 둘째 원자(C)는 A에서 d_j 만큼 떨어진 최근접 4개
    d_1 = (1,1,1)a/4, d_2 = (1,-1,-1)a/4, d_3 = (-1,1,-1)a/4, d_4 = (-1,-1,1)a/4
  - 최근접끼리만 결합 (Vogl, Hjalmarson, Dow 1983 모델)

H(k) = [[ 온사이트_A,  H_AC(k) ],
        [ H_AC(k)†,   온사이트_C ]]
H_AC(k)[α, β] = Σ_j exp(i k·d_j) × SK(α, β, d_j 방향)

SK(Slater-Koster) 2중심 적분, n = (l, m, n)은 A→C 방향 코사인:
  s - s           : V_ssσ
  s(A) - p_i(C)   :  n_i V_spσ
  p_i(A) - s(C)   : -n_i V_psσ
  p_i(A) - p_j(C) :  n_i n_j (V_ppσ − V_ppπ) + δ_ij V_ppπ

매개변수는 Vogl 논문의 표기를 그대로 씀 (V_ss = 4 V_ssσ 처럼 최근접 4개 합이 들어간 값):
  V_ss = 4 V_ssσ,  V_sapc = (4/√3) V_spσ,  V_xx = (4/3)(V_ppσ + 2V_ppπ),  V_xy = (4/3)(V_ppσ − V_ppπ)

해밀토니안은 매개변수에 대해 선형이라 H = Σ_p p · ∂H/∂p.
그래서 Hellmann-Feynman 정리로 고유값 미분이 정확히 dE_n/dp = ⟨ψ_n| ∂H/∂p |ψ_n⟩ (12/19 피팅에 사용).
"""
import numpy as np

PARAM_NAMES = ["Esa", "Epa", "Essa", "Esc", "Epc", "Essc",
               "Vss", "Vxx", "Vxy", "Vsapc", "Vscpa", "Vssapc", "Vpassc"]
# Esa/Epa/Essa : A 원자의 s, p, s* 에너지   Esc/Epc/Essc : C 원자
# Vsapc  : A의 s – C의 p        Vscpa  : C의 s – A의 p
# Vssapc : A의 s* – C의 p       Vpassc : A의 p – C의 s*

# Vogl, Hjalmarson, Dow, J. Phys. Chem. Solids 44, 365 (1983), 표 A (단위 eV, 가전자대 꼭대기 = 0)
VOGL = {
    "Si": dict(Esa=-4.2000, Epa=1.7150, Essa=6.6850, Esc=-4.2000, Epc=1.7150, Essc=6.6850,
               Vss=-8.3000, Vxx=1.7150, Vxy=4.5750, Vsapc=5.7292, Vscpa=5.7292,
               Vssapc=5.3749, Vpassc=5.3749),
    # GaAs: A = As(음이온), C = Ga(양이온)
    "GaAs": dict(Esa=-8.3431, Epa=1.0414, Essa=8.5914, Esc=-2.6569, Epc=3.6686, Essc=6.7386,
                 Vss=-6.4513, Vxx=1.9546, Vxy=5.0779, Vsapc=4.4800, Vscpa=5.7839,
                 Vssapc=4.8422, Vpassc=4.8077),
}

D = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], float) / 4.0   # a 단위
N = D / np.linalg.norm(D[0])                                                       # 방향 코사인
S, X, Y, Z, SS = range(5)            # 원자 하나 안의 오비탈 순서


def as_vector(P):
    """dict → PARAM_NAMES 순서의 배열 (대칭 Si처럼 키가 같아도 따로 둠)."""
    return np.array([P[k] for k in PARAM_NAMES], float)


def as_dict(v):
    return {k: float(x) for k, x in zip(PARAM_NAMES, v)}


def _two_center(P):
    """Vogl 표기 → 2중심 적분."""
    pi = (P["Vxx"] - P["Vxy"]) / 4.0
    sigma = (P["Vxx"] + 2 * P["Vxy"]) / 4.0
    r3 = np.sqrt(3) / 4.0
    return dict(ss=P["Vss"] / 4.0, sp=r3 * P["Vsapc"], ps=r3 * P["Vscpa"],
                ssp=r3 * P["Vssapc"], pss=r3 * P["Vpassc"], pps=sigma, ppp=pi)


def _bond_block(P, n):
    """방향 n인 결합 하나의 5×5 블록 (행: A 오비탈, 열: C 오비탈)."""
    t = _two_center(P)
    T = np.zeros((5, 5))
    T[S, S] = t["ss"]                           # s*–s, s*–s* 결합은 Vogl 모델에서 0
    for i, ax in enumerate((X, Y, Z)):
        T[S, ax] = n[i] * t["sp"]               # s(A) – p(C)
        T[SS, ax] = n[i] * t["ssp"]             # s*(A) – p(C)
        T[ax, S] = -n[i] * t["ps"]              # p(A) – s(C)
        T[ax, SS] = -n[i] * t["pss"]            # p(A) – s*(C)
        for j, bx in enumerate((X, Y, Z)):
            T[ax, bx] = n[i] * n[j] * (t["pps"] - t["ppp"]) + (i == j) * t["ppp"]
    return T


def hamiltonian(k, P):
    """k: 데카르트, 2π/a 단위 (QE tpiba와 같음). P: 매개변수 dict 또는 배열."""
    if not isinstance(P, dict):
        P = as_dict(P)
    k = np.asarray(k, float)
    H = np.zeros((10, 10), complex)
    H[:5, :5] = np.diag([P["Esa"], P["Epa"], P["Epa"], P["Epa"], P["Essa"]])
    H[5:, 5:] = np.diag([P["Esc"], P["Epc"], P["Epc"], P["Epc"], P["Essc"]])
    HAC = np.zeros((5, 5), complex)
    for d, n in zip(D, N):
        HAC += np.exp(2j * np.pi * k @ d) * _bond_block(P, n)
    H[:5, 5:] = HAC
    H[5:, :5] = HAC.conj().T
    return H


def bands(kpts, P):
    """여러 k점의 고유값 (오름차순), 모양 (nk, 10)."""
    return np.array([np.linalg.eigvalsh(hamiltonian(k, P)) for k in kpts])


def bands_and_derivatives(kpts, P):
    """고유값 E[k, n]과 Hellmann-Feynman 미분 dE[k, n, p] = ⟨ψ_n|∂H/∂p|ψ_n⟩."""
    v = as_vector(P) if isinstance(P, dict) else np.asarray(P, float)
    unit = np.eye(len(PARAM_NAMES))
    E = np.zeros((len(kpts), 10))
    dE = np.zeros((len(kpts), 10, len(PARAM_NAMES)))
    for ik, k in enumerate(kpts):
        w, U = np.linalg.eigh(hamiltonian(k, v))
        E[ik] = w
        for p in range(len(PARAM_NAMES)):
            dH = hamiltonian(k, unit[p])          # H가 선형이라 ∂H/∂p = H(단위 벡터)
            dE[ik, :, p] = np.real(np.einsum("in,ij,jn->n", U.conj(), dH, U))
    return E, dE


def si_like_valley(P, a, n_val=4, dk=0.08, step=0.005):
    """Γ–X 선 위 전도대 바닥 위치와 종·횡 유효질량 (Si처럼 계곡이 Γ–X 위에 있을 때).

    a: 격자상수(Å), 질량 단위 변환에 필요. 돌려주는 값: (t0, m_l, m_t, gap)
    """
    from .effmass import find_minimum, fit_curvature, mass_from_c2, tpiba_to_inv_angstrom
    t = np.linspace(0.0, 1.0, 201)
    e = bands([(0, x, 0) for x in t], P)[:, n_val]
    i = int(np.argmin(e))
    lo, hi = t[max(i - 10, 0)], t[min(i + 10, len(t) - 1)]
    tt = np.linspace(lo, hi, 81)
    t0 = find_minimum(tt, bands([(0, x, 0) for x in tt], P)[:, n_val])
    d = np.arange(-dk, dk + 1e-9, step)
    x = tpiba_to_inv_angstrom(d, a)
    el = bands([(0, t0 + y, 0) for y in d], P)[:, n_val]
    et = bands([(y, t0, 0) for y in d], P)[:, n_val]
    m_l = mass_from_c2(fit_curvature(x, el, quartic=True, odd=True))
    m_t = mass_from_c2(fit_curvature(x, et, quartic=True))
    vbm = bands([(0, 0, 0)], P)[0, n_val - 1]
    return t0, m_l, m_t, float(el.min() - vbm)
