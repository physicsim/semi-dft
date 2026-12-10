"""04단계: 밴드구조와 밴드갭 (12/10)

하는 일:
  ① 03단계의 평형 격자상수에서 SCF (바닥상태 전하밀도 만들기)
  ② 저장된 밀도로 고대칭 경로 L–Γ–X–W–K–Γ 위에서 'bands' 계산
  ③ 가전자대 최대(VBM), 전도대 최소(CBM) 위치와 간접·직접 갭 찾기
실행: python steps/04_bands.py
결과: results/si/bands.png, bands.json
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
s = load_settings(NAME)
work = RUNS_DIR / "si" / "04_bands"

# ① SCF  (bands 계산은 같은 prefix/outdir의 밀도를 읽어 씀)
scf = parse_output(run_pw(make_input(s, "scf", prefix="si"), work, "scf"))
n_occ = int(round(scf["n_electrons"] / 2))      # 점유 밴드 수 (스핀 축퇴)

# ② bands
text = run_pw(make_input(s, "bands", prefix="si"), work, "bands")
k, e = parse_bands(text)

# 경로 위 누적 거리 (단위 2π/a)
dist = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(k, axis=0), axis=1))])
n = s["kpath_density"]
tick_idx = [i * n for i in range(len(s["kpath"]))]
tick_lab = [lab for lab, _ in s["kpath"]]

# ③ 갭
vb, cb = e[:, n_occ - 1], e[:, n_occ]
i_vbm, i_cbm = int(np.argmax(vb)), int(np.argmin(cb))
vbm, cbm = vb[i_vbm], cb[i_cbm]
gap_indirect = cbm - vbm
direct = cb - vb
i_dir = int(np.argmin(direct))

print("\n=== 04 밴드 결과 ===")
print(f"VBM : {vbm:.3f} eV at k = {np.round(k[i_vbm], 3)} (2π/a)")
print(f"CBM : {cbm:.3f} eV at k = {np.round(k[i_cbm], 3)} (2π/a)")
print(f"간접 갭 : {gap_indirect:.3f} eV   (실험 {s['experiment']['gap_eV']} eV)")
print(f"최소 직접 갭 : {direct[i_dir]:.3f} eV at k = {np.round(k[i_dir], 3)}")
print("참고: CBM은 Γ–X 선 위 약 0.85 지점에 있어야 해요 (|k| ≈ 0.85)")

rd = results_dir(NAME)
(rd / "bands.json").write_text(json.dumps({
    "vbm_eV": vbm, "cbm_eV": cbm, "gap_indirect_eV": gap_indirect,
    "gap_direct_min_eV": float(direct[i_dir]),
    "k_vbm": k[i_vbm].tolist(), "k_cbm": k[i_cbm].tolist(), "a_A": s["a"]}, indent=2))
np.savetxt(rd / "bands.dat", np.column_stack([dist, e - vbm]),
           header="distance(2pi/a)  band energies relative to VBM (eV)")

fig, ax = plt.subplots(figsize=(6, 5))
ax.plot(dist, e - vbm, c="k", lw=1)
for x in dist[tick_idx]:
    ax.axvline(x, c="gray", lw=0.5)
ax.axhline(0, c="b", ls="--", lw=0.7)
ax.plot(dist[i_cbm], cbm - vbm, "ro", ms=5, label=f"CBM, gap = {gap_indirect:.2f} eV")
ax.set_xticks(dist[tick_idx])
ax.set_xticklabels(tick_lab)
ax.set_xlim(dist[0], dist[-1])
ax.set_ylabel("E − E_VBM (eV)")
ax.set_title(f"Si band structure (PBE, a = {s['a']:.3f} Å)")
ax.legend()
fig.tight_layout()
fig.savefig(rd / "bands.png", dpi=150)
print("저장: results/si/bands.png, bands.json, bands.dat")
