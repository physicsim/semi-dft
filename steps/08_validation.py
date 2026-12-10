"""08단계: 세 물질의 계산값과 실험값 비교표, 오차 분석 (12/17)

하는 일: results/ 에 저장된 모든 단계 결과를 모아
  ① 물성별 계산값·실험값·오차 표 (csv, markdown)
  ② 그림: 구조 오차(%), 밴드갭 계산 vs 실험
  ③ 오차 패턴 요약 (어떤 물성이 어느 방향으로 틀리나)
pw.x를 돌리지 않으므로 몇 초면 끝남. 계산이 안 된 물질·물성은 건너뜀.
실행: python steps/08_validation.py
결과: results/validation.csv, validation.md, validation.png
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

from semidft.config import MATERIALS, RESULTS_DIR


def load(name, f):
    p = RESULTS_DIR / name.lower() / f
    return json.loads(p.read_text()) if p.exists() else {}


rows = []   # (물질, 물성, 계산, 실험, 비고)


def add(mat, prop, calc, ref, note=""):
    if calc is None or ref is None:
        return
    rows.append((mat, prop, float(calc), float(ref), note))


for name, cfg in MATERIALS.items():
    exp = cfg["experiment"]
    eos, bands = load(name, "eos.json"), load(name, "bands.json")
    mass, soc, hse = load(name, "effective_mass.json"), load(name, "soc.json"), load(name, "gap_correction.json")
    if eos:
        add(name, "a (Å)", eos["a0_A"], exp["a"], "PBE, E-V 피팅")
        if "c0_A" in eos:
            add(name, "c (Å)", eos["c0_A"], exp["c"], "vc-relax c/a × a0")
            add(name, "u", eos["u"], exp["u"], "vc-relax")
        add(name, "B0 (GPa)", eos["B0_GPa"], exp["B_GPa"], "")
    if bands:
        lat = "실험 격자" if bands.get("bands_at") == "experimental" else "PBE 격자"
        add(name, "밴드갭 PBE (eV)", bands.get("gap_eV", bands.get("gap_indirect_eV")), exp["gap_eV"],
            ("직접" if bands.get("is_direct") else "간접") + f", {lat}")
        if not bands.get("is_direct"):
            add(name, "Γ 직접 갭 PBE (eV)", bands.get("gap_gamma_eV"), exp["gap_direct_gamma_eV"], lat)
        if "d_band_center_eV" in bands:
            add(name, "Ga 3d 위치 (eV)", bands["d_band_center_eV"], exp["d_band_eV"], "VBM 기준")
    if hse:
        add(name, "밴드갭 HSE06 (eV)", hse["gap_indirect_hse_est"], exp["gap_eV"], "PBE 경로 갭 + Δ")
    if mass:
        if "m_l" in mass:
            add(name, "전자 m_l", mass["m_l"], exp["m_l"], "")
            add(name, "전자 m_t", mass["m_t"], exp["m_t"], "")
        for d, m in mass.get("electron", {}).items():
            ref = exp.get("m_e", exp.get("m_e_par" if d == "∥c" else "m_e_perp"))
            add(name, f"전자 {d}", m, ref, "SOC 없음")
        if "luttinger" in exp and cfg["ibrav"] == 2 and "[100] band1" in mass.get("holes", {}):
            g1, g2, g3 = exp["luttinger"]
            add(name, "무거운 정공 [100]", mass["holes"]["[100] band1"], 1 / (g1 - 2 * g2), "SOC 없음 vs Luttinger")
            add(name, "무거운 정공 [111]", mass["holes"]["[111] band1"], 1 / (g1 - 2 * g3), "SOC 없음 vs Luttinger")
    if soc:
        add(name, "Δso (eV)", soc["delta_so_eV"], exp["delta_so_eV"], "PBE+SOC")
        add(name, "Γ 직접 갭 PBE+SOC (eV)", soc["gap_gamma_eV"], exp["gap_direct_gamma_eV"], "")
        me = np.mean([v for k, v in soc["electron"].items()])
        add(name, "전자 m* (SOC)", me, exp["m_e"], "방향 평균")
        add(name, "가벼운 정공 [100] (SOC)", soc["holes"]["lh [100]"], soc["luttinger_exp"]["lh [100]"], "vs Luttinger")

if not rows:
    sys.exit("results/ 에 비교할 결과가 없어요. 01–05단계를 먼저 실행하세요")

table = [(m, p, c, r, 100 * (c - r) / abs(r), n) for m, p, c, r, n in rows]
with open(RESULTS_DIR / "validation.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["material", "property", "calc", "experiment", "error_percent", "note"])
    w.writerows(table)
md = ["| 물질 | 물성 | 계산 | 실험 | 오차 | 비고 |", "|---|---|---|---|---|---|"]
md += [f"| {m} | {p} | {c:.4g} | {r:.4g} | {e:+.1f}% | {n} |" for m, p, c, r, e, n in table]
(RESULTS_DIR / "validation.md").write_text("\n".join(md) + "\n")
print("\n".join(md))

# ---- 오차 패턴 요약 ----
def errs(key):
    return [(m, e) for m, p, c, r, e, n in table if p.startswith(key)]


print("\n=== 오차 패턴 ===")
for key, expect in [("a (Å)", "PBE는 결합을 약하게 줘서 격자상수를 보통 +1~2% 크게 줌"),
                    ("B0", "격자가 크면 결합이 무르게 나와 체적탄성률은 작게 나오는 경향"),
                    ("밴드갭 PBE", "PBE는 갭을 크게 과소평가 (미분 불연속, 자기상호작용 오차)"),
                    ("Ga 3d", "PBE는 국소화된 d 상태를 너무 얕게 둠 (자기상호작용 오차가 큼)")]:
    e = errs(key)
    if e:
        print(f"{key:12s}: " + ", ".join(f"{m} {x:+.1f}%" for m, x in e) + f"   ← {expect}")
g = [(m, c, r) for m, p, c, r, e, n in table if p.startswith("밴드갭 PBE")]
if g:
    print("갭 비율 (PBE/실험): " + ", ".join(f"{m} {c / r:.2f}" for m, c, r in g)
          + "   ← 비율이 물질마다 달라서 '일정 비율 보정'은 안 됨")

# ---- 그림 ----
fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
struct = [(f"{m}\n{p.split()[0]}", e) for m, p, c, r, e, n in table
          if p.split()[0] in ("a", "c", "u", "B0")]
if struct:
    labs, vals = zip(*struct)
    ax[0].bar(range(len(vals)), vals, color=["C0" if abs(v) < 3 else "C3" for v in vals])
    ax[0].set_xticks(range(len(vals)))
    ax[0].set_xticklabels(labs, fontsize=8)
    ax[0].axhline(0, c="k", lw=0.8)
    ax[0].set_ylabel("error vs experiment (%)")
    ax[0].set_title("Structure (PBE)")
for marker, key, lab in [("o", "밴드갭 PBE", "PBE"), ("s", "밴드갭 HSE06", "HSE06"),
                         ("^", "Γ 직접 갭 PBE+SOC", "PBE+SOC (Γ)")]:
    pts = [(r, c, m) for m, p, c, r, e, n in table if p.startswith(key)]
    if pts:
        ax[1].scatter([p[0] for p in pts], [p[1] for p in pts], marker=marker, label=lab, s=50)
        for r, c, m in pts:
            ax[1].annotate(m, (r, c), textcoords="offset points", xytext=(5, -10), fontsize=8)
lim = max(4, max(r for m, p, c, r, e, n in table if "갭" in p) + 0.5) if any("갭" in p for _, p, *_ in table) else 4
ax[1].plot([0, lim], [0, lim], "k--", lw=0.8, label="calc = exp")
ax[1].set_xlabel("experimental gap (eV)")
ax[1].set_ylabel("calculated gap (eV)")
ax[1].set_title("Band gaps")
ax[1].legend(fontsize=8)
fig.tight_layout()
fig.savefig(RESULTS_DIR / "validation.png", dpi=150)
print("\n저장: results/validation.csv, validation.md, validation.png")
