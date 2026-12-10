"""09단계: sp3s* 강결합 모델로 문헌(Vogl 1983) 밴드 재현 (12/18)

하는 일:
  ① semidft/tb.py의 10×10 해밀토니안에 Vogl 매개변수를 넣고 경로 L–Γ–X–W–K–Γ 위의 밴드 계산
  ② 해석적으로 아는 Γ점 값과 비교해 구현 검증 (예: Si Γ1 = E_s + V_ss = −12.5 eV)
  ③ 내 DFT 밴드(04단계 bands.dat)와 겹쳐 그리고 밴드별 차이(RMS) 계산
  ④ 미리보기: 강결합 모델의 전도대 계곡 위치와 유효질량
     (최근접 sp3s* 모델은 X 근처 횡방향 질량이 비정상적으로 무거운 것으로 알려져 있음 → 12/21에 자세히)
실행: python steps/09_tb_literature.py [Si|GaAs]
결과: results/<물질>/tb_vogl.png, tb_vogl.json
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from semidft import tb
from semidft.config import kpath_cartesian, load_settings, material_from_argv, results_dir

NAME = material_from_argv()
if NAME not in tb.VOGL:
    sys.exit(f"Vogl 매개변수는 {', '.join(tb.VOGL)}만 있어요")
P = tb.VOGL[NAME]
s = load_settings(NAME, verbose=False)
rd = results_dir(NAME)
k = kpath_cartesian(s)
E = tb.bands(k, P)
n = s["kpath_density"]
labels = [lab for lab, _ in s["kpath"]]
dist = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(k, axis=0), axis=1))])

# ② Γ점 해석해: s 블록 [[Esa, Vss],[Vss, Esc]], p 블록 [[Epa, Vxx],[Vxx, Epc]]의 고유값
def eig2(e1, e2, v):
    m, h = (e1 + e2) / 2, np.hypot((e1 - e2) / 2, v)
    return m - h, m + h


s_lo, s_hi = eig2(P["Esa"], P["Esc"], P["Vss"])
p_lo, p_hi = eig2(P["Epa"], P["Epc"], P["Vxx"])
gamma = tb.bands([(0, 0, 0)], P)[0]
expected = sorted([s_lo, s_hi, p_lo, p_lo, p_lo, p_hi, p_hi, p_hi, P["Essa"], P["Essc"]])
print(f"=== 09 sp3s* 강결합 ({NAME}, Vogl 1983) ===")
print(f"Γ점 고유값      : {np.round(gamma, 3)}")
print(f"해석해와 최대 차이: {np.max(np.abs(gamma - expected)):.1e} eV  (0이면 구현이 맞음)")

vb, cb = E[:, 3], E[:, 4]
i_c = int(np.argmin(cb))
print(f"VBM = {vb.max():.3f} eV (Γ), CBM = {cb.min():.3f} eV at k = {np.round(k[i_c], 3)}, "
      f"갭 = {cb.min() - vb.max():.3f} eV  (Vogl 모델은 실험 갭에 맞춰져 있음)")
out = {"params": P, "gap_eV": float(cb.min() - vb.max()), "k_cbm": k[i_c].tolist()}

if NAME == "Si":
    t0, m_l, m_t, _ = tb.si_like_valley(P, s["experiment"]["a"])
    print(f"미리보기 - 전도대 계곡: Γ–X의 {t0:.3f}, m_l = {m_l:.3f}, m_t = {m_t:.3f} "
          f"(실험 {s['experiment']['m_l']}, {s['experiment']['m_t']})")
    out.update({"cbm_position": t0, "m_l": m_l, "m_t": m_t})

# ③ DFT와 비교
dft_file = rd / "bands.dat"
fig, ax = plt.subplots(figsize=(6.5, 5))
if dft_file.exists():
    dft = np.loadtxt(dft_file)
    Ed = dft[:, 1:]
    nv = json.loads((rd / "bands.json").read_text()).get("n_occ", 4)
    if len(Ed) == len(E):
        nd = Ed.shape[1] - nv          # DFT의 d 밴드 등은 빼고 가장 위 가전자대 4개 + 전도대
        Ed_sp = Ed[:, nv - 4:nv + min(4, nd)]
        nb = Ed_sp.shape[1]
        rms = np.sqrt(np.mean((E[:, :nb] - Ed_sp) ** 2, axis=0))
        print("DFT(PBE)와 밴드별 RMS 차이 (eV): "
              + ", ".join(f"{'VB' if b < 4 else 'CB'}{b + 1 if b < 4 else b - 3} {r:.2f}"
                          for b, r in enumerate(rms)))
        print("  (전도대 차이에는 PBE 갭 과소평가가 섞여 있음: Vogl은 실험 갭에 맞춘 모델)")
        out["rms_vs_dft_eV"] = rms.tolist()
        ax.plot(dist, Ed_sp, "o", ms=2, c="gray")
        ax.plot([], [], "o", ms=3, c="gray", label="DFT (PBE)")
    else:
        print(f"DFT 경로 점 수({len(Ed)})가 강결합 경로({len(E)})와 달라 겹쳐 그리지 않음")
ax.plot(dist, E, c="C3", lw=1)
ax.plot([], [], c="C3", label="sp3s* (Vogl 1983)")
ticks = dist[[i * n for i in range(len(labels))]]
for x in ticks:
    ax.axvline(x, c="gray", lw=0.5)
ax.set_xticks(ticks)
ax.set_xticklabels(labels)
ax.set_xlim(dist[0], dist[-1])
ax.set_ylim(-13, 7)
ax.axhline(0, c="b", ls="--", lw=0.7)
ax.set_ylabel("E − E_VBM (eV)")
ax.set_title(f"{NAME}: sp3s* tight binding vs DFT")
ax.legend(loc="lower right")
fig.tight_layout()
fig.savefig(rd / "tb_vogl.png", dpi=150)
(rd / "tb_vogl.json").write_text(json.dumps(out, indent=2))
print(f"저장: results/{NAME.lower()}/tb_vogl.png, tb_vogl.json")
