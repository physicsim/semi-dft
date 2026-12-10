"""역할: 프로젝트의 모든 설정을 한 곳에 모아 둡니다.

- 폴더 경로 (pseudo, runs, results)
- 단위 변환 상수
- 물질별 설정: 결정 구조, 의사퍼텐셜, 컷오프, k점, 밴드 경로, 실험값

새 물질(GaAs, GaN)을 추가할 때는 MATERIALS에 항목만 추가하면 됩니다.

load_settings()는 config 값 위에, 앞 단계가 results/ 에 저장한 값
(수렴 테스트로 정한 컷오프·k점, EOS로 구한 격자상수)을 덮어씁니다.
그래서 단계를 순서대로 돌리면 설정을 손으로 고칠 필요가 없어요.
"""
import json
from pathlib import Path

# ---- 폴더 경로 (저장소 맨 위 기준) ----
ROOT = Path(__file__).resolve().parents[1]
PSEUDO_DIR = ROOT / "pseudo"      # 의사퍼텐셜
RUNS_DIR = ROOT / "runs"          # pw.x 작업 폴더 (git에 안 올림)
RESULTS_DIR = ROOT / "results"    # 그래프, 표, 결과 json (git에 올림)

# ---- 단위 변환 ----
BOHR = 0.529177210903             # 1 bohr = 0.529 Å
RY_TO_EV = 13.605693122994        # 1 Ry = 13.6 eV
RY_BOHR3_TO_GPA = 14710.507848    # 1 Ry/bohr^3 = 14710.5 GPa

# ---- 물질 설정 ----
MATERIALS = {
    "Si": {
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
        "nbnd": 8,                        # 점유 4개 + 빈 밴드 4개
        # 밴드 경로: QE ibrav=2의 역격자 벡터 기준 좌표 (crystal_b)
        # 데카르트(2π/a): L(½,½,½) Γ(0,0,0) X(0,1,0) W(½,1,0) K(¾,¾,0)
        "kpath": [("L", (0.0, 0.5, 0.0)),
                  ("Γ", (0.0, 0.0, 0.0)),
                  ("X", (0.0, 0.5, 0.5)),
                  ("W", (-0.25, 0.5, 0.25)),
                  ("K", (-0.375, 0.375, 0.0)),
                  ("Γ", (0.0, 0.0, 0.0))],
        "kpath_density": 20,              # 구간당 k점 수
        "experiment": {                   # 비교용 대표값 (출처마다 조금씩 다름)
            "a": 5.431, "B_GPa": 98.0,
            "gap_eV": 1.17,               # 간접 갭 (0 K)
            "gap_direct_gamma_eV": 3.4,   # Γ점 직접 갭 (대략)
            "m_l": 0.92, "m_t": 0.19,     # 전자 종·횡 유효질량 (m0)
            "m_hh": 0.49, "m_lh": 0.16,   # 무거운·가벼운 정공 (SOC 포함 실험, 방향 평균)
        },
    },
}


def cell_volume(name, a):
    """격자상수 a(Å)일 때 기본셀 부피(Å^3)."""
    ibrav = MATERIALS[name]["ibrav"]
    if ibrav == 2:          # FCC 기본셀
        return a ** 3 / 4.0
    raise NotImplementedError(f"ibrav={ibrav}의 부피 식을 추가하세요")


def lattice_from_volume(name, V):
    """cell_volume의 역함수: 부피(Å^3) → 격자상수(Å)."""
    ibrav = MATERIALS[name]["ibrav"]
    if ibrav == 2:
        return (4.0 * V) ** (1.0 / 3.0)
    raise NotImplementedError


def results_dir(name):
    d = RESULTS_DIR / name.lower()
    d.mkdir(parents=True, exist_ok=True)
    return d


def load_settings(name, verbose=True):
    """config 값 + 앞 단계 결과를 합친 최종 설정을 돌려줍니다."""
    s = dict(MATERIALS[name])
    s["ecutrho"] = s["ecutwfc"] * s["ecutrho_factor"]
    source = {"ecut/k": "config.py", "a": "config.py (실험값)"}

    conv = results_dir(name) / "convergence.json"
    if conv.exists():
        c = json.loads(conv.read_text())
        s["ecutwfc"], s["ecutrho"] = c["ecutwfc"], c["ecutrho"]
        s["kpts"] = tuple(c["kpts"])
        source["ecut/k"] = "results/convergence.json (02단계)"

    eos = results_dir(name) / "eos.json"
    if eos.exists():
        s["a"] = json.loads(eos.read_text())["a0_A"]
        source["a"] = "results/eos.json (03단계)"

    if verbose:
        print(f"[설정] {name}: a = {s['a']:.4f} Å  ← {source['a']}")
        print(f"[설정] ecutwfc = {s['ecutwfc']} Ry, ecutrho = {s['ecutrho']} Ry, "
              f"k = {s['kpts']}  ← {source['ecut/k']}")
    return s
