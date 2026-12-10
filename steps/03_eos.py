"""03단계: 격자 최적화 - E-V 곡선과 Birch-Murnaghan 피팅 (Si 12/9, GaAs 12/14, GaN 12/15)

하는 일 (입방정계 Si, GaAs):
  ① 격자상수를 실험값의 ±3% 범위에서 7개로 바꿔 총에너지 계산
  ② E(V)를 Birch-Murnaghan 식으로 피팅 → 평형 격자상수 a0, 체적탄성률 B0, B0'
하는 일 (우르츠광 GaN, 자유 변수가 a, c/a, u 세 개):
  ⓪ vc-relax: 셀 모양(a, c)과 원자 위치(u)를 응력·힘이 0이 되도록 동시에 최적화
  ① c/a를 ⓪의 값으로 고정하고 부피를 ±3% 바꾸며, 부피마다 u만 relax로 다시 맞춤
  ② E(V) 피팅 → a0, B0.  ⓪의 a와 ②의 a0가 같아야 함 (서로 다른 두 방법의 교차 검증)
실행: python steps/03_eos.py [물질]
결과: results/<물질>/eos.json  ← 다음 단계가 이 격자상수(GaN은 c/a, u도)를 자동으로 씀
      results/<물질>/eos.png, eos.csv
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

from semidft.config import (MATERIALS, RY_TO_EV, cell_volume, lattice_from_volume,
                            load_settings, material_from_argv, results_dir, runs_dir,
                            wurtzite_positions)
from semidft.eos import birch_murnaghan, fit_birch_murnaghan
from semidft.qe_input import make_input
from semidft.qe_run import parse_final_structure, parse_output, run_pw

NAME = material_from_argv()
s = load_settings(NAME)
exp = s["experiment"]
work = runs_dir(NAME, "03_eos")
hexagonal = s["structure"] == "wurtzite"
extra = {}

if hexagonal:
    # ⓪ vc-relax: 실험 구조에서 출발
    s["c_over_a"], s["u"] = exp["c"] / exp["a"], exp["u"]
    s["positions"] = wurtzite_positions(s["u"])
    print("⓪ vc-relax (a, c, u 동시 최적화) ...")
    text = run_pw(make_input(s, "vc-relax", a=exp["a"]), work, "vcrelax")
    fin = parse_final_structure(text)
    cell = fin["cell_A"]
    a_vc, c_vc = np.linalg.norm(cell[0]), np.linalg.norm(cell[2])
    z = {i: p[3] for i, p in enumerate(fin["positions"])}
    u_vc = (z[2] - z[0]) % 1.0
    s["c_over_a"], s["u"] = c_vc / a_vc, u_vc
    s["positions"] = wurtzite_positions(u_vc)
    extra = {"a_vcrelax_A": a_vc, "c_vcrelax_A": c_vc, "c_over_a": c_vc / a_vc, "u": u_vc}
    print(f"   a = {a_vc:.4f} Å, c = {c_vc:.4f} Å, c/a = {c_vc / a_vc:.4f}, u = {u_vc:.4f}")

a_start = MATERIALS[NAME]["a"]            # 항상 실험값 근처에서 시작
a_list = a_start * (1 + np.linspace(-0.03, 0.03, 7))
V, E, P, U = [], [], [], []
for a in a_list:
    if hexagonal:     # 부피마다 원자 위치 u만 다시 최적화 (c/a는 고정)
        text = run_pw(make_input(s, "relax", a=a), work, f"a{a:.4f}")
        z = {i: p[3] for i, p in enumerate(parse_final_structure(text)["positions"])}
        U.append((z[2] - z[0]) % 1.0)
    else:
        text = run_pw(make_input(s, "scf", a=a), work, f"a{a:.4f}")
    r = parse_output(text)
    V.append(cell_volume(s, a))
    E.append(r["energy_Ry"] * RY_TO_EV)
    P.append(r["pressure_kbar"])
    print(f"  a = {a:.4f} Å   E = {E[-1]:.6f} eV   P = {P[-1]} kbar"
          + (f"   u = {U[-1]:.4f}" if hexagonal else ""))

fit = fit_birch_murnaghan(V, E)
a0 = lattice_from_volume(s, fit["V0"])
i_min = int(np.argmin(E))

print(f"\n=== 03 EOS 결과: {NAME} ===")
print(f"계산한 점 중 최저   : a = {a_list[i_min]:.4f} Å  (간격 {a_list[1] - a_list[0]:.3f} Å의 한계)")
print(f"BM 피팅 a0          : {a0:.4f} Å   (실험 {exp['a']} Å, 오차 {100 * (a0 - exp['a']) / exp['a']:+.2f}%)")
if hexagonal:
    c0 = a0 * s["c_over_a"]
    print(f"c0 = a0 × c/a       : {c0:.4f} Å   (실험 {exp['c']} Å, 오차 {100 * (c0 - exp['c']) / exp['c']:+.2f}%)")
    print(f"u                   : {s['u']:.4f}     (실험 {exp['u']})")
    print(f"교차 검증: vc-relax a = {extra['a_vcrelax_A']:.4f} Å vs E-V 피팅 a0 = {a0:.4f} Å "
          f"(차이 {1000 * (a0 - extra['a_vcrelax_A']):+.1f} mÅ)")
    extra["c0_A"] = c0
print(f"체적탄성률 B0       : {fit['B0_GPa']:.1f} ± {fit['B0_GPa_err']:.1f} GPa  (실험 약 {exp['B_GPa']} GPa)")
print(f"B0'                 : {fit['B0p']:.2f}")
print(f"최대 잔차           : {np.max(np.abs(fit['residuals'])) * 1000:.4f} meV")

rd = results_dir(NAME)
(rd / "eos.json").write_text(json.dumps({
    "a0_A": a0, "V0_A3": fit["V0"], "B0_GPa": fit["B0_GPa"], "B0_GPa_err": fit["B0_GPa_err"],
    "B0p": fit["B0p"], "E0_eV": fit["E0"],
    "ecutwfc": s["ecutwfc"], "kpts": list(s["kpts"]), **extra}, indent=2))
with open(rd / "eos.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["a_A", "V_A3", "E_eV", "P_kbar"] + (["u"] if hexagonal else []))
    w.writerows(zip(a_list, V, E, P, *([U] if hexagonal else [])))

Vf = np.linspace(min(V) * 0.98, max(V) * 1.02, 300)
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].plot(V, E, "o", label="DFT (PBE)")
ax[0].plot(Vf, birch_murnaghan(Vf, fit["E0"], fit["V0"], fit["B0"], fit["B0p"]), "-",
           label="Birch–Murnaghan")
ax[0].axvline(fit["V0"], ls="--", c="gray")
ax[0].set_xlabel("Volume (Å³/cell)")
ax[0].set_ylabel("Energy (eV/cell)")
ax[0].set_title(f"{NAME}: a0 = {a0:.4f} Å, B0 = {fit['B0_GPa']:.1f} GPa")
ax[0].legend()
ax[1].plot(V, fit["residuals"] * 1000, "o-")
ax[1].axhline(0, c="gray")
ax[1].set_xlabel("Volume (Å³/cell)")
ax[1].set_ylabel("Residual (meV)")
ax[1].set_title("Fit residuals")
fig.tight_layout()
fig.savefig(rd / "eos.png", dpi=150)
print(f"저장: results/{NAME.lower()}/eos.json, .csv, .png")
