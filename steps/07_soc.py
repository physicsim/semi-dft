"""07단계: 스핀-궤도 결합(SOC)이 밴드와 유효질량에 주는 영향 (GaAs, 12/14)

배경: SOC가 없으면 Γ의 가전자대 꼭대기는 p 오비탈 3개(스핀 포함 6개 상태)가 겹쳐 있음.
SOC를 켜면 이게 4개(Γ8: 무거운·가벼운 정공)와 2개(Γ7: split-off)로 갈라지고,
그 간격이 스핀-궤도 분리 Δso. Si는 0.044 eV로 작지만 GaAs는 0.34 eV로 커서 무시할 수 없음.

하는 일:
  ① 완전상대론(rel) 의사퍼텐셜 + noncolin, lspinorb로 SCF
  ② 같은 경로의 밴드 → SOC 없는 04단계 밴드와 겹쳐 그림, 갭 변화와 Δso
  ③ Γ 근처 유효질량: 전자, 무거운 정공(hh), 가벼운 정공(lh), split-off(so)
     SOC가 있으면 밴드 하나에 전자 1개라 밴드가 둘씩 짝(Kramers 쌍)으로 나옴 → 쌍의 평균을 씀
  ④ 실험값, Luttinger 변수, Kane 모델과 비교
실행: python steps/07_soc.py GaAs   (04, 05단계를 먼저. SOC 계산은 SOC 없는 것보다 4–8배 느림)
결과: results/<물질>/soc.json, soc.png
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from semidft.config import (PSEUDO_DIR, load_settings, material_from_argv, n_occupied,
                            results_dir, runs_dir)
from semidft.effmass import fit_curvature, mass_from_c2, tpiba_to_inv_angstrom
from semidft.qe_input import make_input
from semidft.qe_run import parse_bands, parse_output, run_pw

NAME = material_from_argv(default="GaAs")
s = load_settings(NAME)
if "soc_species" not in s:
    sys.exit(f"{NAME}에는 soc_species 설정이 없어요 (SOC 비교는 GaAs용)")
for _, _, pp in s["soc_species"]:
    if not (PSEUDO_DIR / pp).exists():
        sys.exit(f"pseudo/{pp} 가 없어요. bash scripts/setup.sh 를 다시 실행하세요")
rd = results_dir(NAME)
for f in ("bands.json", "effective_mass.json"):
    if not (rd / f).exists():
        sys.exit(f"먼저 04, 05단계를 실행하세요 (results/{NAME.lower()}/{f} 필요)")
b04 = json.loads((rd / "bands.json").read_text())
m05 = json.loads((rd / "effective_mass.json").read_text())
exp = s["experiment"]
a = s["a_bands"]
M = s["mass"]
SOC = {"noncolin": ".true.", "lspinorb": ".true."}
ss = dict(s, species=s["soc_species"], nbnd=2 * s["nbnd"])
work = runs_dir(NAME, "07_soc")
prefix = NAME.lower() + "_soc"


def inp(calc, **kw):
    return make_input(ss, calc, a=a, prefix=prefix, system_extra=SOC, **kw)


# ① SCF
scf = parse_output(run_pw(inp("scf"), work, "scf"))
n_occ = n_occupied(scf["n_electrons"], soc=True)
print(f"SOC SCF 완료: 전자 {scf['n_electrons']:.0f}개 → 점유 밴드 {n_occ}개 ({scf['wall_s']:.0f}s)")

# ② 밴드 경로
k, e = parse_bands(run_pw(inp("bands"), work, "bands"))
n = s["kpath_density"]
labels = [lab for lab, _ in s["kpath"]]
ig = labels.index("Γ") * n
vbm = e[:, n_occ - 1].max()
gap = e[:, n_occ].min() - vbm
gap_gamma = e[ig, n_occ] - e[ig, n_occ - 1]
top6 = e[ig, n_occ - 6:n_occ]                     # Γ의 가전자대 위 6개 (아래→위)
delta_so = top6[-1] - top6[1]                     # Γ8(위 4개) − Γ7(아래 2개)

# ③ 유효질량 (Γ)
dirs = {name: np.array(v, float) / np.linalg.norm(v) for name, v in M["dirs"].items()}


def pair_masses(dk, bands_from_top, tag, electron=False):
    dp = np.arange(0, dk + 1e-9, dk / 16)
    ee = parse_bands(run_pw(inp("bands", kpoints_tpiba=[tuple(x * u) for u in dirs.values()
                                                       for x in dp]), work, tag))[1]
    x = tpiba_to_inv_angstrom(dp, a)
    x2 = np.concatenate([-x[:0:-1], x])
    out = {}
    for j, dname in enumerate(dirs):
        blk = ee[j * len(dp):(j + 1) * len(dp)]
        for label, (i1, i2) in bands_from_top.items():
            E = 0.5 * (blk[:, i1] + blk[:, i2])                 # Kramers 쌍 평균
            E2 = np.concatenate([E[:0:-1], E])
            out[f"{label} {dname}"] = mass_from_c2(fit_curvature(x2, E2, quartic=True),
                                                   hole=not electron)
    return out


m_e = pair_masses(M["dk_e"], {"e": (n_occ, n_occ + 1)}, "cb_mass", electron=True)
m_h = pair_masses(M["dk_h"], {"hh": (n_occ - 1, n_occ - 2), "lh": (n_occ - 3, n_occ - 4),
                              "so": (n_occ - 5, n_occ - 6)}, "vb_mass")

# ④ 비교
g1, g2, g3 = exp["luttinger"]
lutt = {"hh [100]": 1 / (g1 - 2 * g2), "hh [111]": 1 / (g1 - 2 * g3),
        "lh [100]": 1 / (g1 + 2 * g2), "lh [111]": 1 / (g1 + 2 * g3)}
Ep = exp["Ep_eV"]


def kane(Eg, D):
    """SOC를 포함한 Kane 모델: m0/m* = 1 + (Ep/3)(2/Eg + 1/(Eg+Δso)). 먼 밴드 효과는 무시."""
    return 1 / (1 + Ep / 3 * (2 / Eg + 1 / (Eg + D)))


print(f"\n=== 07 SOC 결과: {NAME} (a = {a:.4f} Å) ===")
print(f"{'':22s}{'SOC 없음':>10s}{'SOC 있음':>10s}{'실험':>10s}")
print(f"{'Γ 직접 갭 (eV)':20s}{b04['gap_gamma_eV']:10.3f}{gap_gamma:10.3f}{exp['gap_direct_gamma_eV']:10.3f}")
print(f"{'Δso (eV)':20s}{0.0:10.3f}{delta_so:10.3f}{exp['delta_so_eV']:10.3f}")
print(f"갭 감소 {b04['gap_gamma_eV'] - gap_gamma:.3f} eV ≈ Δso/3 = {delta_so / 3:.3f} eV ?  "
      "(SOC가 가전자대 꼭대기를 Δso/3만큼 올림)")
print("\n유효질량 (m0)")
e_nosoc = m05.get("electron", {})
for d in dirs:
    print(f"  전자 {d:6s}: SOC 없음 {e_nosoc.get(d, float('nan')):.4f} → SOC {m_e[f'e {d}']:.4f}   (실험 {exp['m_e']})")
for lab in ("hh", "lh", "so"):
    for d in dirs:
        ref = lutt.get(f"{lab} {d}")
        ref_txt = f"(Luttinger {ref:.3f})" if ref else (f"(실험 {exp['m_so']})" if lab == "so" else "")
        print(f"  {lab} {d:6s}: {m_h[f'{lab} {d}']:.3f}   {ref_txt}")
print(f"\nKane 모델 전자 질량 (Ep = {Ep} eV, 실험 대표값)")
print(f"  실험 Eg, Δso를 넣으면: {kane(exp['gap_eV'], exp['delta_so_eV']):.4f}  "
      f"(실험 {exp['m_e']} — 먼 밴드 효과를 빼서 조금 작음)")
print(f"  내 PBE+SOC Eg, Δso를 넣으면: {kane(gap_gamma, delta_so):.4f}  "
      f"↔ DFT 직접 계산 {np.mean([m_e[f'e {d}'] for d in dirs]):.4f}")
print("  → PBE 갭이 작으면 전자 질량도 작아진다는 k·p 예측을 DFT가 따르는지 확인")

out = {"a_A": a, "gap_eV": gap, "gap_gamma_eV": gap_gamma, "delta_so_eV": delta_so,
       "gamma_top6_eV": (top6 - top6[-1]).tolist(), "electron": m_e, "holes": m_h,
       "luttinger_exp": lutt, "kane_exp_inputs": kane(exp["gap_eV"], exp["delta_so_eV"]),
       "kane_dft_inputs": kane(gap_gamma, delta_so), "pseudos": [pp for _, _, pp in ss["species"]]}
(rd / "soc.json").write_text(json.dumps(out, indent=2))

# 그림: SOC 없음(회색) vs SOC(빨강), VBM 기준
data = np.loadtxt(rd / "bands.dat")
dist = data[:, 0]
fig, ax = plt.subplots(figsize=(6, 5))
ax.plot(dist, data[:, 1:], c="gray", lw=1)
ax.plot(dist, e - vbm, c="r", lw=0.7)
ticks = dist[[i * n for i in range(len(labels))]]
for x in ticks:
    ax.axvline(x, c="gray", lw=0.5)
ax.set_xticks(ticks)
ax.set_xticklabels(labels)
ax.set_xlim(dist[0], dist[-1])
ax.set_ylim(-4, 4)
ax.axhline(0, c="b", ls="--", lw=0.7)
ax.set_ylabel("E − E_VBM (eV)")
ax.set_title(f"{NAME}: PBE (gray) vs PBE+SOC (red), Δso = {delta_so:.3f} eV")
fig.tight_layout()
fig.savefig(rd / "soc.png", dpi=150)
print(f"저장: results/{NAME.lower()}/soc.json, soc.png")
