"""04단계: 밴드구조와 밴드갭 (Si 12/10, GaAs 12/14, GaN 12/15)

하는 일:
  ① 밴드용 격자상수(config의 bands_at)에서 SCF (바닥상태 전하밀도 만들기)
  ② 저장된 밀도로 고대칭 경로 위에서 'bands' 계산
     면심입방(Si, GaAs): L–Γ–X–W–K–Γ / 육방정계(GaN): Γ–M–K–Γ–A–L–H–A
  ③ 가전자대 최대(VBM), 전도대 최소(CBM) 위치와 갭, 직접 갭인지 간접 갭인지
  ④ Ga 3d처럼 원자가에 넣은 d 밴드의 위치 (PBE는 실험보다 얕게 줌)
실행: python steps/04_bands.py [물질]
결과: results/<물질>/bands.png, bands.json, bands.dat, bands_k.dat
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from semidft.config import load_settings, material_from_argv, n_occupied, results_dir, runs_dir
from semidft.qe_input import make_input
from semidft.qe_run import parse_bands, parse_output, run_pw

NAME = material_from_argv()
s = load_settings(NAME)
a = s["a_bands"]
exp = s["experiment"]
work = runs_dir(NAME, "04_bands")
prefix = NAME.lower()
print(f"밴드 계산 격자상수: {a:.4f} Å ({'실험값' if s['bands_at'] == 'experimental' else '03단계 평형값'})")

# ① SCF  (bands 계산은 같은 prefix/outdir의 밀도를 읽어 씀)
scf = parse_output(run_pw(make_input(s, "scf", a=a, prefix=prefix), work, "scf"))
n_occ = n_occupied(scf["n_electrons"])

# ② bands
k, e = parse_bands(run_pw(make_input(s, "bands", a=a, prefix=prefix), work, "bands"))
dist = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(k, axis=0), axis=1))])
n = s["kpath_density"]
tick_idx = [i * n for i in range(len(s["kpath"]))]
tick_lab = [lab for lab, _ in s["kpath"]]

# ③ 갭
vb, cb = e[:, n_occ - 1], e[:, n_occ]
i_vbm, i_cbm = int(np.argmax(vb)), int(np.argmin(cb))
vbm, cbm = vb[i_vbm], cb[i_cbm]
gap = cbm - vbm
direct = cb - vb
i_dir = int(np.argmin(direct))
i_gamma = tick_lab.index("Γ") * n
gap_gamma = cb[i_gamma] - vb[i_gamma]
is_direct = np.linalg.norm(k[i_vbm] - k[i_cbm]) < 1e-6

print(f"\n=== 04 밴드 결과: {NAME} ===")
print(f"VBM : {vbm:.3f} eV at k = {np.round(k[i_vbm], 3)} (2π/a)")
print(f"CBM : {cbm:.3f} eV at k = {np.round(k[i_cbm], 3)} (2π/a)")
print(f"밴드갭 : {gap:.3f} eV  ({'직접' if is_direct else '간접'} 갭, 실험 {exp['gap_eV']} eV)")
print(f"Γ점 직접 갭 : {gap_gamma:.3f} eV   (실험 약 {exp['gap_direct_gamma_eV']} eV)")
print(f"최소 직접 갭 : {direct[i_dir]:.3f} eV at k = {np.round(k[i_dir], 3)}")

# ④ d 밴드: 가장 낮은 밴드들 중 폭이 가장 좁은(평평한) n_d개
d_info = {}
nd = s["n_semicore_d"]
if nd:
    low = np.where(e[i_gamma, :n_occ] - vbm < -8.0)[0]          # VBM보다 8 eV 이상 아래
    width = e[:, low].max(axis=0) - e[:, low].min(axis=0)
    d_idx = low[np.argsort(width)[:nd]]
    d_center = float(np.mean(e[:, d_idx]) - vbm)
    d_info = {"d_band_center_eV": d_center, "d_band_width_eV": float(width.min()),
              "d_band_indices": sorted(int(i) for i in d_idx)}
    print(f"Ga 3d 밴드 중심 : {d_center:.2f} eV (VBM 기준, 실험 약 {exp['d_band_eV']} eV)")
    print("  → PBE는 d 밴드를 실험보다 위(얕게)에 놓음. d가 위로 오면 p-d 반발로 VBM이 밀려 올라가 갭이 더 작아짐")

rd = results_dir(NAME)
(rd / "bands.json").write_text(json.dumps({
    "vbm_eV": vbm, "cbm_eV": cbm, "gap_eV": gap, "gap_indirect_eV": gap, "is_direct": bool(is_direct),
    "gap_gamma_eV": float(gap_gamma), "gap_direct_min_eV": float(direct[i_dir]),
    "k_vbm": k[i_vbm].tolist(), "k_cbm": k[i_cbm].tolist(), "a_A": a,
    "bands_at": s["bands_at"], "n_occ": n_occ, **d_info}, indent=2))
np.savetxt(rd / "bands.dat", np.column_stack([dist, e - vbm]),
           header="distance(2pi/a)  band energies relative to VBM (eV)")
np.savetxt(rd / "bands_k.dat", k, header="k points of bands.dat, cartesian (2pi/a)")

fig, ax = plt.subplots(figsize=(6, 5))
ax.plot(dist, e - vbm, c="k", lw=1)
for x in dist[tick_idx]:
    ax.axvline(x, c="gray", lw=0.5)
ax.axhline(0, c="b", ls="--", lw=0.7)
ax.plot(dist[i_cbm], cbm - vbm, "ro", ms=5, label=f"CBM, gap = {gap:.2f} eV")
ax.set_xticks(dist[tick_idx])
ax.set_xticklabels(tick_lab)
ax.set_xlim(dist[0], dist[-1])
ax.set_ylim(max((e - vbm).min() - 1, -20), min((e - vbm).max(), gap + 8))
ax.set_ylabel("E − E_VBM (eV)")
ax.set_title(f"{NAME} band structure (PBE, a = {a:.3f} Å)")
ax.legend()
fig.tight_layout()
fig.savefig(rd / "bands.png", dpi=150)
print(f"저장: results/{NAME.lower()}/bands.png, bands.json, bands.dat")
