"""06단계: PBE 밴드갭 과소평가와 보정 (12/12)

하는 일:
  ① 같은 Γ 포함 k점 격자에서 PBE와 HSE06(하이브리드 범함수)으로 각각 SCF
     - 하이브리드는 norm-conserving 의사퍼텐셜로 계산 (ultrasoft보다 약 18배 빠르고 Δ는 거의 같음)
     - q점 격자 nq=4 (k=6에서 시험: nq=1,2,3,6 → Δ = 1.85, 1.01, 0.65, 0.57 eV로 수렴.
       HSE 짧은 거리 커널의 폭(약 2ω)보다 q점 간격이 촘촘해야 함)
     - 8x8x8 Γ 포함 격자는 Γ(가전자대 꼭대기)와 Γ–X의 0.75 지점(전도대 바닥 근처)을 포함
       (10x10x10 + nq=5는 메모리 8 GB에서 강제 종료됨)
  ② 같은 격자 위에서의 갭 차이 Δ = 갭(HSE) − 갭(PBE) 를 구하고,
     04단계의 정확한 PBE 간접 갭에 Δ를 더해 HSE 간접 갭을 추정
     (격자가 CBM을 정확히 포함하지 않아 생기는 오차가 두 계산에서 상쇄됨)
  ③ Γ점 직접 갭도 같은 방식으로 비교
  ④ 보정한 갭으로 전도대를 평행이동(scissor)한 밴드 그림
실행: NP=2 python steps/06_gap_correction.py   (HSE는 수 분–수십 분 걸릴 수 있음)
결과: results/si/gap_correction.json, gap_correction.png
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from semidft.config import RUNS_DIR, load_settings, results_dir
from semidft.qe_input import make_input
from semidft.qe_run import parse_bands, parse_output, run_pw

NAME = "Si"
KGRID = (8, 8, 8)             # Γ 포함. Γ–X의 0.75 지점(전도대 바닥 근처) 포함
NQ = 4                        # q점 격자. KGRID를 나누어떨어지게 해야 함
HSE = {"input_dft": "'hse'", "nqx1": NQ, "nqx2": NQ, "nqx3": NQ}
NC_PP = "Si.pbe-rrkj.UPF"     # norm-conserving 의사퍼텐셜 (setup.sh가 내려받음)
NC = dict(ecutwfc=40, ecutrho=160)

s = load_settings(NAME)
rd = results_dir(NAME)
bands_json = rd / "bands.json"
if not bands_json.exists():
    sys.exit("먼저 python steps/04_bands.py 를 실행하세요 (정확한 PBE 간접 갭이 필요)")
pbe_bands = json.loads(bands_json.read_text())
from semidft.config import PSEUDO_DIR
if not (PSEUDO_DIR / NC_PP).exists():
    sys.exit(f"pseudo/{NC_PP} 가 없어요. bash scripts/setup.sh 를 실행하세요")
s_nc = dict(s, species=[("Si", 28.086, NC_PP)])
exp = s["experiment"]
work = RUNS_DIR / "si" / "06_gap"


def mesh_gaps(text):
    """격자 위의 간접 갭(HOMO→LUMO)과 Γ점 직접 갭."""
    r = parse_output(text)
    k, e = parse_bands(text)
    n_occ = int(round(r["n_electrons"] / 2))
    ig = int(np.argmin(np.linalg.norm(k, axis=1)))       # Γ점
    return r["gap_on_mesh_eV"], e[ig, n_occ] - e[ig, n_occ - 1], r["wall_s"]


print(f"① PBE SCF (norm-conserving, Γ 포함 {KGRID})")
g_pbe, gd_pbe, t_pbe = mesh_gaps(run_pw(
    make_input(s_nc, "scf", kpts=KGRID, kshift=(0, 0, 0), prefix="pbe", **NC), work, "pbe"))
print(f"   격자 위 갭 {g_pbe:.3f} eV, Γ 직접 갭 {gd_pbe:.3f} eV ({t_pbe:.0f}s)")

print(f"② HSE06 SCF (같은 격자, q점 {NQ}x{NQ}x{NQ}, 20분 안팎 걸려요)")
g_hse, gd_hse, t_hse = mesh_gaps(run_pw(
    make_input(s_nc, "scf", kpts=KGRID, kshift=(0, 0, 0), prefix="hse", system_extra=HSE, **NC),
    work, "hse"))
print(f"   격자 위 갭 {g_hse:.3f} eV, Γ 직접 갭 {gd_hse:.3f} eV ({t_hse:.0f}s)")

delta = g_hse - g_pbe
gap_ind_hse = pbe_bands["gap_indirect_eV"] + delta
# 04단계 밴드 경로에서 Γ점(경로의 두 번째 점)의 직접 갭
_dat = np.loadtxt(rd / "bands.dat")[:, 1:]
_n_occ = int(round(parse_output((RUNS_DIR / "si" / "04_bands" / "scf.out").read_text())["n_electrons"] / 2))
_ig = [lab for lab, _ in s["kpath"]].index("Γ") * s["kpath_density"]
gap_dir_pbe = _dat[_ig, _n_occ] - _dat[_ig, _n_occ - 1]
gap_dir_hse = gap_dir_pbe + (gd_hse - gd_pbe)

print("\n=== 06 밴드갭 비교 (eV) ===")
print(f"{'':14s}{'PBE':>8s}{'HSE06':>8s}{'실험':>8s}")
print(f"{'간접 갭':12s}{pbe_bands['gap_indirect_eV']:8.3f}{gap_ind_hse:8.3f}{exp['gap_eV']:8.2f}")
print(f"{'Γ 직접 갭':11s}{gap_dir_pbe:8.3f}{gap_dir_hse:8.3f}{exp['gap_direct_gamma_eV']:8.1f}")
print(f"HSE 보정량 Δ(간접) = {delta:+.3f} eV,  Δ(Γ 직접) = {gd_hse - gd_pbe:+.3f} eV")
print(f"HSE 계산 시간은 PBE의 약 {t_hse / max(t_pbe, 1e-9):.0f}배")

(rd / "gap_correction.json").write_text(json.dumps({
    "kgrid_gamma_centered": KGRID, "hse_params": HSE, "pseudo_for_mesh": NC_PP,
    "q_convergence_k6": {"nq": [1, 2, 3, 6], "delta_eV": [1.849, 1.011, 0.646, 0.574]},
    "mesh_gap_pbe": g_pbe, "mesh_gap_hse": g_hse, "delta_indirect": delta,
    "gap_indirect_pbe": pbe_bands["gap_indirect_eV"], "gap_indirect_hse_est": gap_ind_hse,
    "gap_direct_gamma_pbe": gap_dir_pbe, "gap_direct_gamma_hse_est": gap_dir_hse,
    "wall_s_pbe": t_pbe, "wall_s_hse": t_hse,
    "method": "HSE06 correction (norm-conserving, same mesh for PBE and HSE) "
              "added to the converged PBE (ultrasoft) band-path gap"}, indent=2))

# ④ scissor 그림: PBE 밴드에서 전도대만 Δ만큼 올림
data = np.loadtxt(rd / "bands.dat")
dist, E = data[:, 0], data[:, 1:]
n_occ = int(round(parse_output((RUNS_DIR / "si" / "04_bands" / "scf.out").read_text())["n_electrons"] / 2))
fig, ax = plt.subplots(figsize=(6, 5))
ax.plot(dist, E, c="gray", lw=0.8)
ax.plot(dist, E[:, :n_occ], c="k", lw=1)
ax.plot(dist, E[:, n_occ:] + delta, c="r", lw=1)
ax.axhline(0, c="b", ls="--", lw=0.7)
ax.set_xlim(dist[0], dist[-1])
ax.set_ylabel("E − E_VBM (eV)")
ax.set_title(f"Si: PBE (gray) and HSE-scissor (red), gap {gap_ind_hse:.2f} eV")
nseg = len(s["kpath"]) - 1
ticks = [dist[i * (len(dist) - 1) // nseg] for i in range(nseg + 1)]
ax.set_xticks(ticks)
ax.set_xticklabels([lab for lab, _ in s["kpath"]])
for x in ticks:
    ax.axvline(x, c="gray", lw=0.5)
fig.tight_layout()
fig.savefig(rd / "gap_correction.png", dpi=150)
print("저장: results/si/gap_correction.json, gap_correction.png")
