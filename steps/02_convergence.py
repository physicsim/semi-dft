"""02단계: 컷오프와 k점 수렴 테스트 (12/8)

하는 일:
  ① k점을 고정하고 ecutwfc를 20→60 Ry로 키우며 총에너지 계산
  ② 컷오프를 고정하고 k점을 4→12로 키우며 총에너지 계산
  ③ "가장 정밀한 값과의 차이가 원자당 1 meV 이하"가 되는 가장 작은 값을 고름
실행: python steps/02_convergence.py   (13번 계산, 수 분)
결과: results/si/convergence.json  ← 03, 04단계가 자동으로 읽음
      results/si/convergence.png, convergence.csv
"""
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from semidft.config import MATERIALS, RUNS_DIR, RY_TO_EV, results_dir
from semidft.qe_input import make_input
from semidft.qe_run import parse_output, run_pw

NAME = "Si"
TOL_MEV = 1.0                        # 수렴 기준 (meV/원자)
ECUTS = [20, 25, 30, 35, 40, 45, 50, 60]
KGRIDS = [4, 6, 8, 10, 12]
K_FIXED = (8, 8, 8)                  # ① 단계에서 고정할 k점
ECUT_FIXED = 40                      # ② 단계에서 고정할 컷오프

s = dict(MATERIALS[NAME])
s["ecutrho"] = s["ecutwfc"] * s["ecutrho_factor"]
nat = len(s["positions"])
work = RUNS_DIR / "si" / "02_convergence"
rows = []


def energy_meV_per_atom(**kw):
    text = run_pw(make_input(s, "scf", **kw), work, kw.get("name", "calc"))
    r = parse_output(text)
    return r["energy_Ry"] * RY_TO_EV * 1000 / nat, r["wall_s"], r["n_kpoints"]


def pick(values, energies):
    """가장 정밀한 값(마지막)과의 차이가 TOL 이하인 가장 작은 값. 이후 값들도 모두 만족해야 함."""
    ref = energies[-1]
    for i, v in enumerate(values):
        if all(abs(e - ref) <= TOL_MEV for e in energies[i:]):
            return v
    return values[-1]


print("① 컷오프 수렴 (k = 8x8x8)")
e_cut = []
for ec in ECUTS:
    e, t, nk = energy_meV_per_atom(ecutwfc=ec, ecutrho=ec * s["ecutrho_factor"],
                                   kpts=K_FIXED)
    e_cut.append(e)
    rows.append(["ecutwfc", ec, "8x8x8", e, t, nk])
    print(f"  ecutwfc = {ec:3d} Ry   E = {e:.2f} meV/원자   {t:.1f}s")

print("② k점 수렴 (ecutwfc = 40 Ry)")
e_k = []
for k in KGRIDS:
    e, t, nk = energy_meV_per_atom(ecutwfc=ECUT_FIXED,
                                   ecutrho=ECUT_FIXED * s["ecutrho_factor"],
                                   kpts=(k, k, k))
    e_k.append(e)
    rows.append(["kgrid", ECUT_FIXED, f"{k}x{k}x{k}", e, t, nk])
    print(f"  k = {k:2d}^3   ({nk:3d}점)   E = {e:.2f} meV/원자   {t:.1f}s")

best_ec = pick(ECUTS, e_cut)
best_k = pick(KGRIDS, e_k)
out = {"ecutwfc": best_ec, "ecutrho": best_ec * s["ecutrho_factor"],
       "kpts": [best_k] * 3, "tolerance_meV_per_atom": TOL_MEV}

rd = results_dir(NAME)
(rd / "convergence.json").write_text(json.dumps(out, indent=2))
with open(rd / "convergence.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["test", "ecutwfc_Ry", "kgrid", "E_meV_per_atom", "wall_s", "n_kpoints"])
    w.writerows(rows)

fig, ax = plt.subplots(1, 2, figsize=(10, 4))
for a, xs, es, best, label in [(ax[0], ECUTS, e_cut, best_ec, "ecutwfc (Ry)"),
                               (ax[1], KGRIDS, e_k, best_k, "k-grid n (n×n×n)")]:
    d = [abs(e - es[-1]) for e in es]
    a.semilogy(xs, [max(x, 1e-3) for x in d], "o-")
    a.axhline(TOL_MEV, ls="--", c="r", label=f"{TOL_MEV} meV/atom")
    a.axvline(best, ls=":", c="gray", label=f"chosen = {best}")
    a.set_xlabel(label)
    a.set_ylabel("|E − E_ref| (meV/atom)")
    a.legend()
ax[0].set_title("Cutoff convergence (k = 8×8×8)")
ax[1].set_title(f"k-point convergence (ecutwfc = {ECUT_FIXED} Ry)")
fig.tight_layout()
fig.savefig(rd / "convergence.png", dpi=150)

print(f"\n선택: ecutwfc = {best_ec} Ry, ecutrho = {best_ec * s['ecutrho_factor']} Ry, k = {best_k}^3")
print("저장: results/si/convergence.json, .csv, .png  (다음 단계가 자동으로 이 값을 씀)")
