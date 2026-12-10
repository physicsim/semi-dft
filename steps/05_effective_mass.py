"""05단계: 유효질량 (12/11)

하는 일:
  ① 평형 격자상수에서 SCF
  ② Γ–X 선의 0.75–0.95 구간을 촘촘히 계산해 전도대 바닥(CBM) 위치 t0를 정밀하게 찾음
  ③ CBM 주변: 종방향(Γ–X 방향)과 횡방향(수직)으로 촘촘한 k점 계산
     Γ 주변: 가전자대 꼭대기 3개 밴드를 [100], [110], [111] 방향으로 계산
  ④ E(k) 곡률에서 유효질량 m*/m0 = (ħ²/2m0) / c2
     - 4차식(비포물선성 포함)으로 맞춘 값을 대표값으로 보고
     - 피팅 범위를 바꿔가며 값이 얼마나 흔들리는지 분석
실행: python steps/05_effective_mass.py
결과: results/si/effective_mass.json, effective_mass.png
주의: SOC(스핀-궤도 결합) 없이 계산하므로 정공 질량은 실험과 직접 비교하기 어려움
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
from semidft.effmass import (find_minimum, fit_curvature, mass_from_c2,
                             mass_vs_range, tpiba_to_inv_angstrom)
from semidft.qe_input import make_input
from semidft.qe_run import parse_bands, parse_output, run_pw

NAME = "Si"
DK = 0.08                    # 극점에서 얼마나 멀리까지 계산할지 (2π/a)
STEP = 0.005                 # k점 간격 (2π/a)
RANGES = [0.01, 0.02, 0.03, 0.04, 0.06, 0.08]   # 피팅 범위 (2π/a)

s = load_settings(NAME)
a = s["a"]
work = RUNS_DIR / "si" / "05_mass"
exp = s["experiment"]

# ① SCF
scf = parse_output(run_pw(make_input(s, "scf", prefix="si"), work, "scf"))
n_occ = int(round(scf["n_electrons"] / 2))

# ② CBM 위치 찾기: Γ–X 선 (0, t, 0)
t_scan = np.arange(0.75, 0.95 + 1e-9, STEP)
k_scan, e_scan = parse_bands(run_pw(
    make_input(s, "bands", prefix="si", kpoints_tpiba=[(0, t, 0) for t in t_scan]),
    work, "cbm_scan"))
t0 = find_minimum(t_scan, e_scan[:, n_occ])
print(f"CBM 위치: Γ–X 선의 {t0:.4f} 지점 (2π/a 단위)")

# ③ 극점 주변 촘촘한 k점
d = np.arange(-DK, DK + 1e-9, STEP)          # 양쪽 대칭
dp = np.arange(0, DK + 1e-9, STEP)           # Γ에서 한쪽 방향
dirs = {"[100]": np.array([1, 0, 0]),
        "[110]": np.array([1, 1, 0]) / np.sqrt(2),
        "[111]": np.array([1, 1, 1]) / np.sqrt(3)}
kl = [(0, t0 + x, 0) for x in d]             # 종방향
kt = [(x, t0, 0) for x in d]                 # 횡방향
kv = [tuple(x * u) for u in dirs.values() for x in dp]
_, e = parse_bands(run_pw(make_input(s, "bands", prefix="si", kpoints_tpiba=kl + kt + kv),
                          work, "mass"))
nl, nt = len(kl), len(kt)
e_long, e_trans, e_vb = e[:nl, n_occ], e[nl:nl + nt, n_occ], e[nl + nt:]

x_d = tpiba_to_inv_angstrom(d, a)            # Å⁻¹
x_dp = tpiba_to_inv_angstrom(dp, a)
R_A = tpiba_to_inv_angstrom(RANGES, a)

# ④ 전자 질량
m_l = mass_from_c2(fit_curvature(x_d, e_long, quartic=True, odd=True))
m_t = mass_from_c2(fit_curvature(x_d, e_trans, quartic=True))
mr_l = mass_vs_range(x_d, e_long, R_A, odd=True)
mr_t = mass_vs_range(x_d, e_trans, R_A)

# ④ 정공 질량: Γ의 가전자대 꼭대기 3개 밴드 (위에서부터 1, 2, 3)
holes, holes_range = {}, {}
for j, name in enumerate(dirs):
    blk = e_vb[j * len(dp):(j + 1) * len(dp)]
    for b in range(3):
        E = blk[:, n_occ - 1 - b]
        x2 = np.concatenate([-x_dp[:0:-1], x_dp])      # 대칭으로 펼쳐 양쪽 데이터 만들기
        E2 = np.concatenate([E[:0:-1], E])
        holes[f"{name} band{b + 1}"] = mass_from_c2(fit_curvature(x2, E2, quartic=True), hole=True)
        holes_range[f"{name} band{b + 1}"] = mass_vs_range(x2, E2, R_A, hole=True).tolist()

print("\n=== 05 유효질량 결과 (m0 단위) ===")
print(f"전자 종방향 m_l : {m_l:.3f}   (실험 약 {exp['m_l']})")
print(f"전자 횡방향 m_t : {m_t:.3f}   (실험 약 {exp['m_t']})")
print(f"상태밀도 질량 m_dos = 6^(2/3) (m_l m_t²)^(1/3) = {6 ** (2 / 3) * (m_l * m_t ** 2) ** (1 / 3):.3f}")
print("정공 (SOC 없음, 가전자대 꼭대기에서 위부터 band1–3):")
for name in dirs:
    vals = "  ".join(f"band{b + 1} = {holes[f'{name} band{b + 1}']:.3f}" for b in range(3))
    print(f"  {name}: {vals}")
print(f"  (실험 대표값: 무거운 정공 약 {exp['m_hh']}, 가벼운 정공 약 {exp['m_lh']}, SOC 포함·방향 평균)")
print("\n피팅 범위에 따른 2차식 질량 (범위는 2π/a 단위):")
print("  범위   " + "  ".join(f"{R:5.2f}" for R in RANGES))
print("  m_l    " + "  ".join(f"{m:5.3f}" for m in mr_l))
print("  m_t    " + "  ".join(f"{m:5.3f}" for m in mr_t))

rd = results_dir(NAME)
(rd / "effective_mass.json").write_text(json.dumps({
    "a_A": a, "cbm_position_GX": t0,
    "m_l": m_l, "m_t": m_t, "holes": holes,
    "fit_ranges_2pi_over_a": RANGES,
    "m_l_vs_range": mr_l.tolist(), "m_t_vs_range": mr_t.tolist(),
    "holes_vs_range": holes_range,
    "method": "quartic fit over |dk| <= 0.08 (2pi/a); no spin-orbit coupling"}, indent=2))

fig, ax = plt.subplots(2, 2, figsize=(11, 8))
for axi, (E, lab, m) in zip(ax[0], [(e_long, "longitudinal (Γ–X)", m_l),
                                   (e_trans, "transverse", m_t)]):
    axi.plot(d, (E - E.min()) * 1000, "o", ms=4, label="DFT")
    axi.plot(d, 3.80998 / m * x_d ** 2 * 1000, "-", label=f"parabola, m* = {m:.3f}")
    axi.set_xlabel("Δk from CBM (2π/a)")
    axi.set_ylabel("E − E_CBM (meV)")
    axi.set_title(f"Conduction band, {lab}")
    axi.legend()
for j, name in enumerate(dirs):
    blk = e_vb[j * len(dp):(j + 1) * len(dp)]
    for b in range(3):
        ax[1, 0].plot(dp, blk[:, n_occ - 1 - b] - blk[0, n_occ - 1],
                      ["-", "--", ":"][j], color=f"C{b}",
                      label=f"{name} band{b + 1}" if j == 0 or b == 0 else None)
ax[1, 0].set_xlabel("|k| from Γ (2π/a)")
ax[1, 0].set_ylabel("E − E_VBM (eV)")
ax[1, 0].set_title("Valence band top (solid [100], dashed [110], dotted [111])")
ax[1, 0].legend(fontsize=8)
ax[1, 1].plot(RANGES, mr_l, "o-", label="m_l")
ax[1, 1].plot(RANGES, mr_t, "s-", label="m_t")
ax[1, 1].axhline(m_l, c="C0", ls=":")
ax[1, 1].axhline(m_t, c="C1", ls=":")
ax[1, 1].set_xlabel("Parabolic fit range (2π/a)")
ax[1, 1].set_ylabel("m* / m0")
ax[1, 1].set_title("Fit-range sensitivity (dotted: quartic fit)")
ax[1, 1].legend()
fig.tight_layout()
fig.savefig(rd / "effective_mass.png", dpi=150)
print("저장: results/si/effective_mass.json, effective_mass.png")
