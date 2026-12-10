"""03단계: 격자 최적화 - E-V 곡선과 Birch-Murnaghan 피팅 (12/9)

하는 일:
  ① 격자상수를 시작값의 ±3% 범위에서 7개로 바꿔 총에너지 계산
  ② E(V)를 Birch-Murnaghan 식으로 피팅 → 평형 격자상수 a0, 체적탄성률 B0, B0'
  ③ 실험값과 비교
실행: python steps/03_eos.py   (02단계를 먼저 하면 그 컷오프·k점을 사용)
결과: results/si/eos.json  ← 04단계가 이 격자상수를 자동으로 씀
      results/si/eos.png, eos.csv
"""
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from semidft.config import (MATERIALS, RUNS_DIR, RY_TO_EV, cell_volume,
                            lattice_from_volume, load_settings, results_dir)
from semidft.eos import birch_murnaghan, fit_birch_murnaghan
from semidft.qe_input import make_input
from semidft.qe_run import parse_output, run_pw

NAME = "Si"
s = load_settings(NAME)
a_start = MATERIALS[NAME]["a"]            # 항상 실험값 근처에서 시작
a_list = a_start * (1 + np.linspace(-0.03, 0.03, 7))
work = RUNS_DIR / "si" / "03_eos"

V, E, P = [], [], []
for a in a_list:
    r = parse_output(run_pw(make_input(s, "scf", a=a), work, f"a{a:.4f}"))
    V.append(cell_volume(NAME, a))
    E.append(r["energy_Ry"] * RY_TO_EV)
    P.append(r["pressure_kbar"])
    print(f"  a = {a:.4f} Å   E = {E[-1]:.6f} eV   P = {P[-1]} kbar")

fit = fit_birch_murnaghan(V, E)
a0 = lattice_from_volume(NAME, fit["V0"])
i_min = int(np.argmin(E))
exp = s["experiment"]

print("\n=== 03 EOS 결과 ===")
print(f"계산한 점 중 최저   : a = {a_list[i_min]:.4f} Å  (간격 {a_list[1] - a_list[0]:.3f} Å의 한계)")
print(f"BM 피팅 a0          : {a0:.4f} Å   (실험 {exp['a']} Å, 오차 {100 * (a0 - exp['a']) / exp['a']:+.2f}%)")
print(f"체적탄성률 B0       : {fit['B0_GPa']:.1f} ± {fit['B0_GPa_err']:.1f} GPa  (실험 약 {exp['B_GPa']} GPa)")
print(f"B0'                 : {fit['B0p']:.2f}")
print(f"최대 잔차           : {np.max(np.abs(fit['residuals'])) * 1000:.4f} meV")

rd = results_dir(NAME)
(rd / "eos.json").write_text(json.dumps({
    "a0_A": a0, "V0_A3": fit["V0"], "B0_GPa": fit["B0_GPa"], "B0_GPa_err": fit["B0_GPa_err"],
    "B0p": fit["B0p"], "E0_eV": fit["E0"],
    "ecutwfc": s["ecutwfc"], "kpts": list(s["kpts"])}, indent=2))
with open(rd / "eos.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["a_A", "V_A3", "E_eV", "P_kbar"])
    w.writerows(zip(a_list, V, E, P))

Vf = np.linspace(min(V) * 0.98, max(V) * 1.02, 300)
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].plot(V, E, "o", label="DFT (PBE)")
ax[0].plot(Vf, birch_murnaghan(Vf, fit["E0"], fit["V0"], fit["B0"], fit["B0p"]), "-",
           label="Birch–Murnaghan")
ax[0].axvline(fit["V0"], ls="--", c="gray")
ax[0].set_xlabel("Volume (Å³/cell)")
ax[0].set_ylabel("Energy (eV/cell)")
ax[0].set_title(f"Si: a0 = {a0:.4f} Å, B0 = {fit['B0_GPa']:.1f} GPa")
ax[0].legend()
ax[1].plot(V, fit["residuals"] * 1000, "o-")
ax[1].axhline(0, c="gray")
ax[1].set_xlabel("Volume (Å³/cell)")
ax[1].set_ylabel("Residual (meV)")
ax[1].set_title("Fit residuals")
fig.tight_layout()
fig.savefig(rd / "eos.png", dpi=150)
print("저장: results/si/eos.json, .csv, .png")
