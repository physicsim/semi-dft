"""역할: 프로젝트의 모든 설정을 한 곳에 모아 둡니다.

- 폴더 경로 (pseudo, runs, results)
- 단위 변환 상수
- 물질별 설정: 결정 구조, 의사퍼텐셜, 컷오프, k점, 밴드 경로, 유효질량 설정, 실험값

새 물질을 추가할 때는 MATERIALS에 항목만 추가하면 됩니다.

load_settings()는 config 값 위에, 앞 단계가 results/ 에 저장한 값
(수렴 테스트로 정한 컷오프·k점, EOS로 구한 격자상수와 c/a, u)을 덮어씁니다.
그래서 단계를 순서대로 돌리면 설정을 손으로 고칠 필요가 없어요.
"""
import copy
import json
import sys
from pathlib import Path

import numpy as np

# ---- 폴더 경로 (저장소 맨 위 기준) ----
ROOT = Path(__file__).resolve().parents[1]
PSEUDO_DIR = ROOT / "pseudo"      # 의사퍼텐셜
RUNS_DIR = ROOT / "runs"          # pw.x 작업 폴더 (git에 안 올림)
RESULTS_DIR = ROOT / "results"    # 그래프, 표, 결과 json (git에 올림)

# ---- 단위 변환 ----
BOHR = 0.529177210903             # 1 bohr = 0.529 Å
RY_TO_EV = 13.605693122994        # 1 Ry = 13.6 eV
RY_BOHR3_TO_GPA = 14710.507848    # 1 Ry/bohr^3 = 14710.5 GPa

# ---- 자주 쓰는 조각 ----
# 면심입방(ibrav=2) 밴드 경로: QE 역격자 벡터 기준 좌표 (crystal_b)
# 데카르트(2π/a): L(½,½,½) Γ(0,0,0) X(0,1,0) W(½,1,0) K(¾,¾,0)
FCC_PATH = [("L", (0.0, 0.5, 0.0)),
            ("Γ", (0.0, 0.0, 0.0)),
            ("X", (0.0, 0.5, 0.5)),
            ("W", (-0.25, 0.5, 0.25)),
            ("K", (-0.375, 0.375, 0.0)),
            ("Γ", (0.0, 0.0, 0.0))]
# 육방정계(ibrav=4) 밴드 경로 (crystal_b)
# M = 육각형 변의 중점, K = 꼭짓점, A = c축 방향 경계, L·H = A면 위의 M·K
HEX_PATH = [("Γ", (0.0, 0.0, 0.0)),
            ("M", (0.5, 0.0, 0.0)),
            ("K", (1 / 3, 1 / 3, 0.0)),
            ("Γ", (0.0, 0.0, 0.0)),
            ("A", (0.0, 0.0, 0.5)),
            ("L", (0.5, 0.0, 0.5)),
            ("H", (1 / 3, 1 / 3, 0.5)),
            ("A", (0.0, 0.0, 0.5))]
# 유효질량을 잴 방향 (데카르트, 2π/a 단위의 방향 벡터)
CUBIC_DIRS = {"[100]": (1, 0, 0), "[110]": (1, 1, 0), "[111]": (1, 1, 1)}
HEX_DIRS = {"⊥c": (1, 0, 0), "∥c": (0, 0, 1)}

# 의사퍼텐셜은 (첫 후보, 대체 후보) 튜플로 적을 수 있음: pseudo/ 에 있는 첫 파일을 씀
MATERIALS = {
    "Si": {
        "structure": "diamond",
        "ibrav": 2,                       # 면심입방(FCC)
        "a": 5.431,                       # 시작 격자상수 (Å, 실험값)
        "species": [("Si", 28.086, "Si.pbe-n-rrkjus_psl.1.0.0.UPF")],
        "positions_units": "alat",
        "positions": [("Si", 0.00, 0.00, 0.00),
                      ("Si", 0.25, 0.25, 0.25)],  # 다이아몬드 구조
        "ecutwfc": 30,                    # 파동함수 컷오프 (Ry) - 02단계가 갱신
        "ecutrho_factor": 8,              # ecutrho = 8 x ecutwfc (ultrasoft)
        "kpts": (8, 8, 8),                # k점 격자 - 02단계가 갱신
        "kshift": (1, 1, 1),              # 0 = Γ 포함, 1 = 반 칸 밀기
        "kgrid_ratio": (1, 1, 1),         # 02단계의 n → (n, n, n)
        "ecut_test": [20, 25, 30, 35, 40, 45, 50, 60],
        "k_test": [4, 6, 8, 10, 12],
        "k_for_ecut_test": 8,
        "nbnd": 8,                        # 점유 4개 + 빈 밴드 4개
        "kpath": FCC_PATH,
        "kpath_density": 20,              # 구간당 k점 수
        "bands_at": "relaxed",            # 밴드·유효질량을 계산할 격자: relaxed(03단계) / experimental
        "n_semicore_d": 0,                # 원자가로 넣은 d 전자 밴드 수
        "mass": {"dirs": CUBIC_DIRS, "dk_e": 0.08, "dk_h": 0.08,
                 "ranges_e": [0.01, 0.02, 0.03, 0.04, 0.06, 0.08],
                 "ranges_h": [0.01, 0.02, 0.03, 0.04, 0.06, 0.08]},
        "experiment": {                   # 비교용 대표값 (출처마다 조금씩 다름)
            "a": 5.431, "B_GPa": 98.0,
            "gap_eV": 1.17,               # 간접 갭 (0 K)
            "gap_direct_gamma_eV": 3.4,   # Γ점 직접 갭 (대략)
            "m_l": 0.92, "m_t": 0.19,     # 전자 종·횡 유효질량 (m0)
            "m_hh": 0.49, "m_lh": 0.16,   # 무거운·가벼운 정공 (SOC 포함 실험, 방향 평균)
            "luttinger": (4.29, 0.34, 1.45),
        },
    },

    "GaAs": {
        "structure": "zincblende",
        "ibrav": 2,
        "a": 5.653,
        # Ga: 3d 전자까지 원자가로 (d), 비선형 내부전자 보정(n), l = 추가 투영자
        "species": [("Ga", 69.723, ("Ga.pbe-dnl-rrkjus_psl.1.0.0.UPF",
                                    "Ga.pbe-dnl-kjpaw_psl.1.0.0.UPF")),
                    ("As", 74.9216, ("As.pbe-n-rrkjus_psl.1.0.0.UPF",
                                     "As.pbe-n-kjpaw_psl.1.0.0.UPF"))],
        # SOC(스핀-궤도 결합) 계산용 완전상대론(rel) 의사퍼텐셜 - 07단계
        "soc_species": [("Ga", 69.723, ("Ga.rel-pbe-dnl-rrkjus_psl.1.0.0.UPF",
                                        "Ga.rel-pbe-dnl-kjpaw_psl.1.0.0.UPF")),
                        ("As", 74.9216, ("As.rel-pbe-n-rrkjus_psl.1.0.0.UPF",
                                         "As.rel-pbe-n-kjpaw_psl.1.0.0.UPF"))],
        "positions_units": "alat",
        "positions": [("Ga", 0.00, 0.00, 0.00),
                      ("As", 0.25, 0.25, 0.25)],  # 섬아연광: 다이아몬드에서 두 원자만 다름
        "ecutwfc": 45,
        "ecutrho_factor": 8,
        "kpts": (8, 8, 8),
        "kshift": (1, 1, 1),
        "kgrid_ratio": (1, 1, 1),
        "ecut_test": [30, 35, 40, 45, 50, 55, 60, 70, 80, 90],
        "k_test": [4, 6, 8, 10, 12],
        "k_for_ecut_test": 8,
        "nbnd": 14,                       # 전자 18개(Ga 13 + As 5) → 점유 9개 + 빈 5개
        "kpath": FCC_PATH,
        "kpath_density": 20,
        # PBE 격자상수는 실험보다 1–2% 커서 GaAs의 작은 갭이 거의 닫힘(SOC까지 넣으면 더 작아짐).
        # 밴드 모양과 유효질량은 실험 격자상수에서 계산하는 것이 일반적인 관례.
        "bands_at": "experimental",
        "n_semicore_d": 5,                # Ga 1개 × d 5개
        # Γ 근처 전도대는 질량이 매우 작고 비포물선성이 커서 아주 좁은 범위에서 피팅
        "mass": {"dirs": CUBIC_DIRS, "dk_e": 0.012, "dk_h": 0.04,
                 "ranges_e": [0.002, 0.004, 0.006, 0.008, 0.010, 0.012],
                 "ranges_h": [0.005, 0.01, 0.02, 0.03, 0.04]},
        "experiment": {                   # 대표값: Vurgaftman et al., J. Appl. Phys. 89, 5815 (2001) 등
            "a": 5.653, "B_GPa": 75.5,
            "gap_eV": 1.519,              # Γ 직접 갭 (0 K)
            "gap_direct_gamma_eV": 1.519,
            "m_e": 0.067,
            "luttinger": (6.98, 2.06, 2.93),   # γ1, γ2, γ3 → 방향별 정공 질량
            "delta_so_eV": 0.341,         # 스핀-궤도 분리
            "m_so": 0.172,
            "Ep_eV": 28.8,                # Kane 에너지
            "d_band_eV": -18.8,           # Ga 3d 위치 (VBM 기준, 광전자분광)
        },
    },

    "GaN": {
        "structure": "wurtzite",
        "ibrav": 4,                       # 육방정계
        "a": 3.189,
        "c_over_a": 5.185 / 3.189,        # 03단계가 갱신
        "u": 0.377,                       # N의 내부 좌표 (c 단위) - 03단계가 갱신
        "species": [("Ga", 69.723, ("Ga.pbe-dnl-rrkjus_psl.1.0.0.UPF",
                                    "Ga.pbe-dnl-kjpaw_psl.1.0.0.UPF")),
                    ("N", 14.007, ("N.pbe-n-rrkjus_psl.1.0.0.UPF",
                                   "N.pbe-n-kjpaw_psl.1.0.0.UPF"))],
        "positions_units": "crystal",     # 위치는 load_settings가 u로 만듦
        "ecutwfc": 50,
        "ecutrho_factor": 8,
        "kpts": (6, 6, 4),
        "kshift": (0, 0, 0),              # 육방정계는 Γ 포함 격자 (밀면 대칭이 깨짐)
        "kgrid_ratio": (1, 1, 1 / 1.626), # n → (n, n, n·a/c)
        "ecut_test": [35, 40, 45, 50, 55, 60, 70, 80, 90, 100],
        "k_test": [4, 6, 8, 10],
        "k_for_ecut_test": 6,
        "nbnd": 26,                       # 기본셀 GaN 2개, 전자 36개 → 점유 18개 + 빈 8개
        "kpath": HEX_PATH,
        "kpath_density": 15,
        "bands_at": "relaxed",
        "n_semicore_d": 10,               # Ga 2개 × d 5개
        "mass": {"dirs": HEX_DIRS, "dk_e": 0.05, "dk_h": 0.05,
                 "ranges_e": [0.01, 0.02, 0.03, 0.04, 0.05],
                 "ranges_h": [0.01, 0.02, 0.03, 0.04, 0.05]},
        "experiment": {                   # 대표값: Vurgaftman & Meyer, J. Appl. Phys. 94, 3675 (2003) 등
            "a": 3.189, "c": 5.185, "u": 0.377,
            "B_GPa": 210.0,               # 측정값 범위가 넓음 (약 190–245)
            "gap_eV": 3.51,               # Γ 직접 갭 (0 K)
            "gap_direct_gamma_eV": 3.51,
            "m_e_par": 0.20, "m_e_perp": 0.20,
            "d_band_eV": -17.0,
        },
    },
}


# ---------------------------------------------------------------- 도우미
def material_from_argv(default="Si"):
    """명령줄 첫 인자를 물질 이름으로. 예: python steps/03_eos.py GaAs"""
    name = sys.argv[1] if len(sys.argv) > 1 else default
    if name not in MATERIALS:
        sys.exit(f"모르는 물질: {name}. 가능한 물질: {', '.join(MATERIALS)}")
    return name


def resolve_pseudo(pp):
    """('A.UPF', 'B.UPF') 후보 중 pseudo/ 에 있는 첫 파일 이름. 없으면 첫 후보."""
    cands = (pp,) if isinstance(pp, str) else tuple(pp)
    for c in cands:
        if (PSEUDO_DIR / c).exists():
            return c
    return cands[0]


def wurtzite_positions(u):
    """우르츠광 4원자 위치 (crystal 좌표). Ga는 z=0, ½ / N은 그 위로 u·c."""
    t = 1 / 3
    return [("Ga", t, 2 * t, 0.0),
            ("Ga", 2 * t, t, 0.5),
            ("N", t, 2 * t, u),
            ("N", 2 * t, t, 0.5 + u)]


def cell_volume(s, a=None):
    """격자상수 a(Å)일 때 기본셀 부피(Å^3). s는 설정 dict 또는 물질 이름."""
    s = MATERIALS[s] if isinstance(s, str) else s
    a = s["a"] if a is None else a
    if s["ibrav"] == 2:          # FCC 기본셀
        return a ** 3 / 4.0
    if s["ibrav"] == 4:          # 육방정계: (√3/2) a² c
        return np.sqrt(3) / 2 * a ** 3 * s["c_over_a"]
    raise NotImplementedError(f"ibrav={s['ibrav']}의 부피 식을 추가하세요")


def lattice_from_volume(s, V):
    """cell_volume의 역함수: 부피(Å^3) → 격자상수 a(Å). 육방정계는 c/a 고정."""
    s = MATERIALS[s] if isinstance(s, str) else s
    if s["ibrav"] == 2:
        return (4.0 * V) ** (1.0 / 3.0)
    if s["ibrav"] == 4:
        return (2 * V / (np.sqrt(3) * s["c_over_a"])) ** (1.0 / 3.0)
    raise NotImplementedError


def reciprocal_tpiba(s):
    """역격자 벡터 b1, b2, b3 (행), 데카르트 2π/a 단위. QE의 ibrav 규약을 따름."""
    if s["ibrav"] == 2:
        return np.array([[-1, -1, 1], [1, 1, 1], [-1, 1, -1]], float)
    if s["ibrav"] == 4:
        q = s["c_over_a"]
        return np.array([[1, 1 / np.sqrt(3), 0], [0, 2 / np.sqrt(3), 0], [0, 0, 1 / q]])
    raise NotImplementedError


def kpath_cartesian(s):
    """config의 밴드 경로를 QE crystal_b와 똑같이 점으로 펼침 (데카르트, 2π/a).

    구간마다 kpath_density개 + 마지막 점 1개. 04단계 bands 출력의 k점과 순서·개수가 같음.
    """
    B = reciprocal_tpiba(s)
    n = s["kpath_density"]
    pts = [np.array(c, float) for _, c in s["kpath"]]
    out = []
    for p0, p1 in zip(pts[:-1], pts[1:]):
        out += [p0 + (p1 - p0) * j / n for j in range(n)]
    out.append(pts[-1])
    return np.array(out) @ B


def kgrid(s, n):
    """한 방향 k점 수 n → (n1, n2, n3). 육방정계는 c 방향을 a/c 비율로 줄임."""
    return tuple(max(1, int(round(n * r))) for r in s["kgrid_ratio"])


def n_occupied(n_electrons, soc=False):
    """점유 밴드 수. SOC가 없으면 밴드 하나에 전자 2개, 있으면 1개."""
    return int(round(n_electrons)) if soc else int(round(n_electrons / 2))


def results_dir(name):
    d = RESULTS_DIR / name.lower()
    d.mkdir(parents=True, exist_ok=True)
    return d


def runs_dir(name, step):
    return RUNS_DIR / name.lower() / step


def load_settings(name, verbose=True, use_results=True):
    """config 값 + 앞 단계 결과를 합친 최종 설정을 돌려줍니다.

    use_results=False 이면 results/ 를 무시하고 config 값만 씀 (02단계용).
    s["a"]       : 03단계의 평형 격자상수 (없으면 실험값)
    s["a_bands"] : 밴드·유효질량 계산에 쓸 격자상수 (bands_at 설정에 따라)
    """
    s = copy.deepcopy(MATERIALS[name])
    s["name"] = name
    s["species"] = [(el, m, resolve_pseudo(pp)) for el, m, pp in s["species"]]
    if "soc_species" in s:
        s["soc_species"] = [(el, m, resolve_pseudo(pp)) for el, m, pp in s["soc_species"]]
    s["ecutrho"] = s["ecutwfc"] * s["ecutrho_factor"]
    source = {"ecut/k": "config.py", "a": "config.py (실험값)"}

    rd = RESULTS_DIR / name.lower()
    conv = rd / "convergence.json"
    if use_results and conv.exists():
        c = json.loads(conv.read_text())
        s["ecutwfc"], s["ecutrho"] = c["ecutwfc"], c["ecutrho"]
        s["kpts"] = tuple(c["kpts"])
        if "kshift" in c:
            s["kshift"] = tuple(c["kshift"])
        source["ecut/k"] = "results/convergence.json (02단계)"

    eos = rd / "eos.json"
    if use_results and eos.exists():
        e = json.loads(eos.read_text())
        s["a"] = e["a0_A"]
        if "c_over_a" in e:
            s["c_over_a"] = e["c_over_a"]
        if "u" in e:
            s["u"] = e["u"]
        source["a"] = "results/eos.json (03단계)"

    if s["structure"] == "wurtzite":
        s["positions"] = wurtzite_positions(s["u"])
    s["a_bands"] = s["experiment"]["a"] if s["bands_at"] == "experimental" else s["a"]

    if verbose:
        extra = ""
        if s["ibrav"] == 4:
            extra = f", c/a = {s['c_over_a']:.4f}, u = {s['u']:.4f}"
        print(f"[설정] {name}: a = {s['a']:.4f} Å{extra}  ← {source['a']}")
        print(f"[설정] ecutwfc = {s['ecutwfc']} Ry, ecutrho = {s['ecutrho']} Ry, "
              f"k = {s['kpts']} shift {s['kshift']}  ← {source['ecut/k']}")
        print(f"[설정] 의사퍼텐셜: {', '.join(pp for _, _, pp in s['species'])}")
    return s
