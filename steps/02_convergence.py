"""02단계: 컷오프와 k점 수렴 테스트 (Si 12/8, GaAs 12/14, GaN 12/15)

하는 일:
  ① k점을 고정하고 ecutwfc를 키우며 총에너지 계산 (목록은 config의 ecut_test)
  ② ①에서 고른 컷오프로 k점을 키우며 총에너지 계산 (목록은 config의 k_test)
     육방정계(GaN)는 c 방향 k점을 a/c 비율로 줄임: n → (n, n, n·a/c)
  ③ "가장 정밀한 값과의 차이가 원자당 1 meV 이하"가 되는 가장 작은 값을 고름
실행: python steps/02_convergence.py [물질]   (계산 13–16번, 수 분–수십 분)
결과: results/<물질>/convergence.json  ← 다음 단계들이 자동으로 읽음
      results/<물질>/convergence.png, convergence.csv
"""
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from semidft.config import (RY_TO_EV, kgrid, load_settings, material_from_argv,
                            results_dir, runs_dir)
from semidft.qe_input import make_input
from semidft.qe_run import parse_output, run_pw

NAME = material_from_argv()
TOL_MEV = 1.0                        # 수렴 기준 (meV/원자)
s = load_settings(NAME, use_results=False)   # 이전 수렴 결과는 무시하고 config 값에서 시작
ECUTS, KS = s["ecut_test"], s["k_test"]
K_FIXED = kgrid(s, s["k_for_ecut_test"])
nat = len(s["positions"])
work = runs_dir(NAME, "02_convergence")
rows = []
LAST = {}


def energy_meV_per_atom(name, **kw):
    r = parse_output(run_pw(make_input(s, "scf", **kw), work, name))
    LAST.update(r)
    return r["energy_Ry"] * RY_TO_EV * 1000 / nat, r["wall_s"], r["n_kpoints"]


def pick(values, energies):
    """가장 정밀한 값(마지막)과의 차이가 TOL 이하인 가장 작은 값. 이후 값들도 모두 만족해야 함."""
    ref = energies[-1]
    for i, v in enumerate(values):
        if all(abs(e - ref) <= TOL_MEV for e in energies[i:]):
            return v
    print(f"  ⚠ 목록 안에서 수렴하지 않음: 마지막 값 {values[-1]}을 고름. 목록을 늘려야 함")
    return values[-1]


print(f"① 컷오프 수렴 (k = {K_FIXED}, shift {s['kshift']})")
e_cut = []
for ec in ECUTS:
    e, t, nk = energy_meV_per_atom(f"ecut{ec}", ecutwfc=ec, ecutrho=ec * s["ecutrho_factor"],
                                   kpts=K_FIXED)
    e_cut.append(e)
    rows.append(["ecutwfc", ec, "x".join(map(str, K_FIXED)), e, t, nk])
    print(f"  ecutwfc = {ec:3d} Ry   E = {e:.2f} meV/원자   P = {LAST['pressure_kbar']:7.2f} kbar   갭 = {LAST.get('gap_on_mesh_eV', float('nan')):.4f} eV   {t:.1f}s")
best_ec = pick(ECUTS, e_cut)

print(f"② k점 수렴 (ecutwfc = {best_ec} Ry)")
e_k, grids = [], []
for n in KS:
    g = kgrid(s, n)
    e, t, nk = energy_meV_per_atom(f"k{n}", ecutwfc=best_ec, ecutrho=best_ec * s["ecutrho_factor"],
                                   kpts=g)
    e_k.append(e)
    grids.append(g)
    rows.append(["kgrid", best_ec, "x".join(map(str, g)), e, t, nk])
    print(f"  k = {g}   ({nk:3d}점)   E = {e:.2f} meV/원자   {t:.1f}s")
best_k = grids[KS.index(pick(KS, e_k))]

out = {"ecutwfc": best_ec, "ecutrho": best_ec * s["ecutrho_factor"],
       "kpts": list(best_k), "kshift": list(s["kshift"]), "tolerance_meV_per_atom": TOL_MEV}
rd = results_dir(NAME)
(rd / "convergence.json").write_text(json.dumps(out, indent=2))
with open(rd / "convergence.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["test", "ecutwfc_Ry", "kgrid", "E_meV_per_atom", "wall_s", "n_kpoints"])
    w.writerows(rows)

fig, ax = plt.subplots(1, 2, figsize=(10, 4))
for a, xs, es, best, label in [(ax[0], ECUTS, e_cut, best_ec, "ecutwfc (Ry)"),
                               (ax[1], KS, e_k, KS[grids.index(best_k)], "k-grid n (in-plane)")]:
    d = [abs(e - es[-1]) for e in es]
    a.semilogy(xs, [max(x, 1e-3) for x in d], "o-")
    a.axhline(TOL_MEV, ls="--", c="r", label=f"{TOL_MEV} meV/atom")
    a.axvline(best, ls=":", c="gray", label=f"chosen = {best}")
    a.set_xlabel(label)
    a.set_ylabel("|E − E_ref| (meV/atom)")
    a.legend()
ax[0].set_title(f"{NAME}: cutoff convergence (k = {K_FIXED})")
ax[1].set_title(f"{NAME}: k-point convergence (ecutwfc = {best_ec} Ry)")
fig.tight_layout()
fig.savefig(rd / "convergence.png", dpi=150)

print(f"\n선택: ecutwfc = {best_ec} Ry, ecutrho = {best_ec * s['ecutrho_factor']} Ry, k = {best_k}")
print(f"저장: results/{NAME.lower()}/convergence.json, .csv, .png  (다음 단계가 자동으로 이 값을 씀)")
