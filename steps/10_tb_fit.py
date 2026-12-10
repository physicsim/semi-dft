"""10단계: 강결합 매개변수를 내 DFT 밴드에 피팅 (12/19)

목표: Vogl 매개변수에서 출발해, 04단계 DFT 밴드를 가장 잘 재현하는 sp3s* 매개변수 찾기.
     (P3 NEGF에서 원자 수준 해밀토니안으로 쓸 수 있도록)

방법: 비선형 최소제곱 (scipy.optimize.least_squares)
  잔차 r = √w × (E_TB(k, n; θ) − E_DFT(k, n))     경로 위 모든 k, 가전자대 4개 + 전도대 NC개
  야코비안 ∂E/∂θ 는 Hellmann-Feynman 정리로 정확히 계산 (H가 θ에 선형 → ⟨ψ|∂H/∂θ|ψ⟩)
  Si는 두 원자가 같으므로 A, C 매개변수를 묶어 자유 변수 8개
  가중치: 전도대 바닥 밴드 ×2, 밴드 가장자리(VBM, CBM) 0.5 eV 이내 점 ×3

옵션:
  --hse   DFT 전도대를 06단계의 HSE 보정량 Δ만큼 올린 밴드에 피팅 (갭이 실험에 가까운 모델)
  --nc N  피팅할 전도대 수 (기본 2)
실행: python steps/10_tb_fit.py [Si] [--hse]
결과: results/si/tb_fit.json (매개변수), tb_fit.png
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import least_squares

from semidft import tb
from semidft.config import kpath_cartesian, load_settings, results_dir

ap = argparse.ArgumentParser()
ap.add_argument("material", nargs="?", default="Si")
ap.add_argument("--hse", action="store_true")
ap.add_argument("--nc", type=int, default=2)
args = ap.parse_args()
NAME = args.material
if NAME != "Si":
    sys.exit("지금은 Si만 지원 (GaAs는 12/21에 A·C 매개변수를 따로 두는 버전으로 확장)")
s = load_settings(NAME, verbose=False)
rd = results_dir(NAME)
if not (rd / "bands.dat").exists():
    sys.exit("먼저 python steps/04_bands.py 를 실행하세요")

# ---- DFT 목표 밴드 ----
dft = np.loadtxt(rd / "bands.dat")
dist, Ed = dft[:, 0], dft[:, 1:]
k = kpath_cartesian(s)
if (rd / "bands_k.dat").exists():               # 04단계가 저장한 실제 k점과 일치하는지 확인
    k_qe = np.loadtxt(rd / "bands_k.dat")
    assert np.allclose(k, k_qe, atol=1e-3), "경로 k점이 04단계 출력과 달라요"
assert len(k) == len(Ed), f"경로 점 수 불일치: {len(k)} vs {len(Ed)}"
NV, NC = 4, args.nc
target = Ed[:, :NV + NC].copy()
label = "PBE"
if args.hse:
    gc = json.loads((rd / "gap_correction.json").read_text())
    target[:, NV:] += gc["delta_indirect"]
    label = f"PBE + HSE scissor (Δ = {gc['delta_indirect']:.3f} eV)"

w = np.ones_like(target)
w[:, NV] *= 2                                    # 전도대 바닥 밴드
cbm = target[:, NV].min()
w[np.abs(target - 0) < 0.5] *= 3                 # VBM 근처
w[np.abs(target - cbm) < 0.5] *= 3               # CBM 근처
sw = np.sqrt(w)

# ---- 자유 변수 θ (8개) → Vogl 13개 매개변수 ----
FREE = ["Es", "Ep", "Ess", "Vss", "Vxx", "Vxy", "Vsp", "Vssp"]
TIE = {"Esa": "Es", "Esc": "Es", "Epa": "Ep", "Epc": "Ep", "Essa": "Ess", "Essc": "Ess",
       "Vss": "Vss", "Vxx": "Vxx", "Vxy": "Vxy", "Vsapc": "Vsp", "Vscpa": "Vsp",
       "Vssapc": "Vssp", "Vpassc": "Vssp"}
T = np.zeros((len(tb.PARAM_NAMES), len(FREE)))
for i, p in enumerate(tb.PARAM_NAMES):
    T[i, FREE.index(TIE[p])] = 1.0
theta0 = np.array([tb.VOGL["Si"][p] for p in ["Esa", "Epa", "Essa", "Vss", "Vxx", "Vxy",
                                               "Vsapc", "Vssapc"]])


def residual_and_jac(theta):
    E, dE = tb.bands_and_derivatives(k, T @ theta)
    r = sw * (E[:, :NV + NC] - target)
    J = sw[..., None] * (dE[:, :NV + NC, :] @ T)        # Hellmann-Feynman
    return r.ravel(), J.reshape(-1, len(FREE))


def fun(theta):
    return residual_and_jac(theta)[0]


def jac(theta):
    return residual_and_jac(theta)[1]


r0 = fun(theta0)
res = least_squares(fun, theta0, jac=jac, method="trf", x_scale="jac", max_nfev=200)
theta = res.x
P_fit = tb.as_dict(T @ theta)
E_v = tb.bands(k, tb.VOGL["Si"])
E_f = tb.bands(k, P_fit)

# ---- 결과 ----
def rms(E):
    return np.sqrt(np.mean((E[:, :NV + NC] - target) ** 2, axis=0))


a = s["experiment"]["a"] if args.hse else s["a"]
print(f"=== 10 강결합 피팅: {NAME}, 목표 = {label} ===")
print(f"반복 {res.nfev}회, 상태: {res.message}")
print(f"가중 잔차 제곱합: 시작 {np.sum(r0 ** 2):.3f} → 끝 {np.sum(res.fun ** 2):.3f}")
print("밴드별 RMS 오차 (eV)        " + "  ".join(f"{'VB' if b < NV else 'CB'}{(b if b < NV else b - NV) + 1:<3d}" for b in range(NV + NC)))
print("  Vogl 그대로             " + "  ".join(f"{x:5.2f}" for x in rms(E_v)))
print("  피팅 후                 " + "  ".join(f"{x:5.2f}" for x in rms(E_f)))
print("\n매개변수 (eV)      Vogl      피팅      변화")
for name, v0, v1 in zip(FREE, theta0, theta):
    print(f"  {name:8s}  {v0:9.4f} {v1:9.4f}  {v1 - v0:+8.4f}")

t0, m_l, m_t, gap = tb.si_like_valley(P_fit, a)
m05 = json.loads((rd / "effective_mass.json").read_text()) if (rd / "effective_mass.json").exists() else {}
gap_target = target[:, NV].min() - target[:, NV - 1].max()
print(f"\n갭: 목표 {gap_target:.3f} eV, 피팅 모델 {gap:.3f} eV")
print(f"계곡 위치: 피팅 모델 Γ–X의 {t0:.3f}  (DFT {m05.get('cbm_position', float('nan')):.3f})")
print(f"유효질량: m_l {m_l:.3f} (DFT {m05.get('m_l', float('nan')):.3f}),  "
      f"m_t {m_t:.3f} (DFT {m05.get('m_t', float('nan')):.3f})")
print("  → 밴드 모양은 맞춰도 최근접 sp3s*는 X 근처 횡방향 질량을 구조적으로 못 맞춤.")
print("    피팅 가중치에 질량을 넣거나, 2차 이웃·d 오비탈(sp3d5s*)을 추가해야 함 (12/21 과제)")

tag = "_hse" if args.hse else ""
(rd / f"tb_fit{tag}.json").write_text(json.dumps({
    "target": label, "params": P_fit, "free_params": dict(zip(FREE, theta.tolist())),
    "rms_eV": rms(E_f).tolist(), "rms_vogl_eV": rms(E_v).tolist(),
    "gap_eV": gap, "cbm_position": t0, "m_l": m_l, "m_t": m_t,
    "n_valence_fit": NV, "n_conduction_fit": NC, "nfev": res.nfev}, indent=2))

n = s["kpath_density"]
labels = [lab for lab, _ in s["kpath"]]
fig, ax = plt.subplots(figsize=(6.5, 5))
ax.plot(dist, target, "o", ms=2.5, c="gray")
ax.plot(dist, E_v[:, :NV + NC + 2], "--", c="C0", lw=0.8)
ax.plot(dist, E_f[:, :NV + NC + 2], "-", c="C3", lw=1)
ax.plot([], [], "o", c="gray", label=f"DFT target ({'HSE-scissor' if args.hse else 'PBE'})")
ax.plot([], [], "--", c="C0", label="sp3s* Vogl")
ax.plot([], [], "-", c="C3", label="sp3s* fitted")
ticks = dist[[i * n for i in range(len(labels))]]
for x in ticks:
    ax.axvline(x, c="gray", lw=0.5)
ax.set_xticks(ticks)
ax.set_xticklabels(labels)
ax.set_xlim(dist[0], dist[-1])
ax.set_ylim(-13, 6)
ax.set_ylabel("E − E_VBM (eV)")
ax.set_title(f"Si tight-binding fit to {'HSE-corrected ' if args.hse else ''}DFT bands")
ax.legend(loc="lower right", fontsize=8)
fig.tight_layout()
fig.savefig(rd / f"tb_fit{tag}.png", dpi=150)
print(f"저장: results/si/tb_fit{tag}.json, tb_fit{tag}.png")
