"""05단계: 유효질량 (Si 12/11, GaAs 12/14, GaN 12/15)

하는 일:
  ① 밴드용 격자상수에서 SCF
  ② 전도대 바닥(CBM) 위치 정하기 (04단계 bands.json에서 출발)
     - CBM이 Γ가 아니면(Si): Γ→CBM 선을 촘촘히 훑어 위치를 정밀하게 찾고,
       그 선 방향(종방향, m_l)과 수직 방향(횡방향, m_t)으로 질량 계산
     - CBM이 Γ이면(GaAs, GaN): config의 방향들([100],[110],[111] 또는 ⊥c, ∥c)로 질량 계산
  ③ 가전자대 꼭대기(Γ)의 위 3개 밴드를 같은 방향들로 계산
  ④ E(k) 곡률에서 유효질량 m*/m0 = (ħ²/2m0) / c2
     - 4차식(비포물선성 포함)으로 맞춘 값을 대표값으로 보고
     - 피팅 범위를 바꿔가며 값이 얼마나 흔들리는지 분석
실행: python steps/05_effective_mass.py [물질]
결과: results/<물질>/effective_mass.json, effective_mass.png
주의: SOC(스핀-궤도 결합) 없이 계산. GaAs의 SOC 포함 질량은 07단계
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from semidft.config import (load_settings, material_from_argv, n_occupied, results_dir,
                            runs_dir)
from semidft.effmass import (find_minimum, fit_curvature, mass_from_c2, mass_vs_range,
                             tpiba_to_inv_angstrom)
from semidft.qe_input import make_input
from semidft.qe_run import parse_bands, parse_output, run_pw

NAME = material_from_argv()
s = load_settings(NAME)
a = s["a_bands"]
M = s["mass"]
exp = s["experiment"]
work = runs_dir(NAME, "05_mass")
prefix = NAME.lower()
rd = results_dir(NAME)
if not (rd / "bands.json").exists():
    sys.exit(f"먼저 python steps/04_bands.py {NAME} 를 실행하세요 (CBM 위치가 필요)")
b04 = json.loads((rd / "bands.json").read_text())
dirs = {name: np.array(v, float) / np.linalg.norm(v) for name, v in M["dirs"].items()}


def calc(kpts, tag):
    return parse_bands(run_pw(make_input(s, "bands", a=a, prefix=prefix, kpoints_tpiba=kpts),
                              work, tag))[1]


def mirrored(x, E):
    """Γ에서 한쪽만 계산한 E(k)를 E(-k) = E(k)로 펼침 (시간역전 대칭)."""
    return np.concatenate([-x[:0:-1], x]), np.concatenate([E[:0:-1], E])


# ① SCF
scf = parse_output(run_pw(make_input(s, "scf", a=a, prefix=prefix), work, "scf"))
n_occ = n_occupied(scf["n_electrons"])
out = {"a_A": a, "bands_at": s["bands_at"]}

# ② 전도대
k_cbm = np.array(b04["k_cbm"])
step_e = M["dk_e"] / 16
R_e = tpiba_to_inv_angstrom(M["ranges_e"], a)
if np.linalg.norm(k_cbm) > 1e-3:                  # 계곡이 Γ 밖 (Si)
    u_l = k_cbm / np.linalg.norm(k_cbm)
    u_t = np.cross(u_l, [0, 0, 1] if abs(u_l[2]) < 0.9 else [1, 0, 0])
    u_t /= np.linalg.norm(u_t)
    t_scan = np.arange(np.linalg.norm(k_cbm) - 0.1, np.linalg.norm(k_cbm) + 0.1 + 1e-9, 0.005)
    e_scan = calc([tuple(t * u_l) for t in t_scan], "cbm_scan")
    t0 = find_minimum(t_scan, e_scan[:, n_occ])
    print(f"CBM 위치: Γ에서 {np.round(u_l, 3)} 방향으로 {t0:.4f} (2π/a)")
    d = np.arange(-M["dk_e"], M["dk_e"] + 1e-9, step_e)
    kl = [tuple(t0 * u_l + x * u_l) for x in d]
    kt = [tuple(t0 * u_l + x * u_t) for x in d]
    e = calc(kl + kt, "cb_mass")
    e_long, e_trans = e[:len(d), n_occ], e[len(d):, n_occ]
    x_d = tpiba_to_inv_angstrom(d, a)
    m_l = mass_from_c2(fit_curvature(x_d, e_long, quartic=True, odd=True))
    m_t = mass_from_c2(fit_curvature(x_d, e_trans, quartic=True))
    out.update({"cbm_position": t0, "cbm_direction": u_l.tolist(), "m_l": m_l, "m_t": m_t,
                "m_l_vs_range": mass_vs_range(x_d, e_long, R_e, odd=True).tolist(),
                "m_t_vs_range": mass_vs_range(x_d, e_trans, R_e).tolist()})
    cb_curves = {"longitudinal": (d, e_long, m_l), "transverse": (d, e_trans, m_t)}
else:                                             # 계곡이 Γ (GaAs, GaN)
    dp = np.arange(0, M["dk_e"] + 1e-9, step_e)
    kv = [tuple(x * u) for u in dirs.values() for x in dp]
    e = calc(kv, "cb_mass")
    x_dp = tpiba_to_inv_angstrom(dp, a)
    electron, electron_range, cb_curves = {}, {}, {}
    for j, name in enumerate(dirs):
        E = e[j * len(dp):(j + 1) * len(dp), n_occ]
        x2, E2 = mirrored(x_dp, E)
        electron[name] = mass_from_c2(fit_curvature(x2, E2, quartic=True))
        electron_range[name] = mass_vs_range(x2, E2, R_e).tolist()
        cb_curves[name] = (np.concatenate([-dp[:0:-1], dp]), E2, electron[name])
    out.update({"electron": electron, "electron_vs_range": electron_range})

# ③ 가전자대 (Γ)
step_h = M["dk_h"] / 16
dp = np.arange(0, M["dk_h"] + 1e-9, step_h)
e_vb = calc([tuple(x * u) for u in dirs.values() for x in dp], "vb_mass")
x_dp = tpiba_to_inv_angstrom(dp, a)
R_h = tpiba_to_inv_angstrom(M["ranges_h"], a)
holes, holes_range = {}, {}
for j, name in enumerate(dirs):
    blk = e_vb[j * len(dp):(j + 1) * len(dp)]
    for b in range(3):
        x2, E2 = mirrored(x_dp, blk[:, n_occ - 1 - b])
        holes[f"{name} band{b + 1}"] = mass_from_c2(fit_curvature(x2, E2, quartic=True), hole=True)
        holes_range[f"{name} band{b + 1}"] = mass_vs_range(x2, E2, R_h, hole=True).tolist()
out.update({"holes": holes, "holes_vs_range": holes_range,
            "fit_ranges_e_2pi_over_a": M["ranges_e"], "fit_ranges_h_2pi_over_a": M["ranges_h"],
            "method": f"quartic fit over |dk| <= {M['dk_e']} (electrons), {M['dk_h']} (holes) "
                      "in 2pi/a; no spin-orbit coupling"})

# ---- 출력 ----
print(f"\n=== 05 유효질량 결과: {NAME} (m0 단위) ===")
if "m_l" in out:
    print(f"전자 종방향 m_l : {out['m_l']:.3f}   (실험 약 {exp.get('m_l', '-')})")
    print(f"전자 횡방향 m_t : {out['m_t']:.3f}   (실험 약 {exp.get('m_t', '-')})")
    m_dos = 6 ** (2 / 3) * (out["m_l"] * out["m_t"] ** 2) ** (1 / 3)
    m_c = 3 / (1 / out["m_l"] + 2 / out["m_t"])
    print(f"상태밀도 질량 6^(2/3)(m_l m_t²)^(1/3) = {m_dos:.3f},  전도도 질량 3/(1/m_l + 2/m_t) = {m_c:.3f}")
    out.update({"m_dos": m_dos, "m_cond": m_c})
else:
    ref = exp.get("m_e", exp.get("m_e_perp"))
    for name, m in out["electron"].items():
        print(f"전자 {name:6s}: {m:.4f}   (실험 약 {ref})")
    if "Ep_eV" in exp:
        Eg = b04["gap_gamma_eV"]
        kane = 1 / (1 + exp["Ep_eV"] / Eg)
        print(f"Kane 2밴드 예측 m* ≈ 1/(1 + Ep/Eg) = 1/(1 + {exp['Ep_eV']}/{Eg:.3f}) = {kane:.4f}  "
              "← PBE 갭이 작으면 질량도 작게 나와야 함")
        out["kane_prediction_from_pbe_gap"] = kane
print("정공 (SOC 없음, 가전자대 꼭대기에서 위부터 band1–3):")
for name in dirs:
    vals = "  ".join(f"band{b + 1} = {holes[f'{name} band{b + 1}']:.3f}" for b in range(3))
    print(f"  {name:6s}: {vals}")
if "luttinger" in exp and s["ibrav"] == 2:
    g1, g2, g3 = exp["luttinger"]
    print(f"  (실험 Luttinger 변수로 계산한 무거운 정공: [100] {1 / (g1 - 2 * g2):.2f}, "
          f"[111] {1 / (g1 - 2 * g3):.2f} / 가벼운 정공: [100] {1 / (g1 + 2 * g2):.3f}, "
          f"[111] {1 / (g1 + 2 * g3):.3f}. SOC 포함 값이라 가벼운 정공은 직접 비교 불가)")

(rd / "effective_mass.json").write_text(json.dumps(out, indent=2))

# ---- 그림 ----
fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
for i, (lab, (d, E, m)) in enumerate(cb_curves.items()):
    x = tpiba_to_inv_angstrom(d, a)
    ax[0].plot(d, (E - E.min()) * 1000, "o", ms=3, color=f"C{i}", label=f"{lab}: m* = {m:.3f}")
    ax[0].plot(d, 3.80998 / m * x ** 2 * 1000, "-", color=f"C{i}", lw=0.8)
ax[0].set_xlabel("Δk from CBM (2π/a)")
ax[0].set_ylabel("E − E_CBM (meV)")
ax[0].set_title(f"{NAME} conduction band (dots DFT, lines parabola)")
ax[0].legend(fontsize=8)
for j, name in enumerate(dirs):
    blk = e_vb[j * len(dp):(j + 1) * len(dp)]
    for b in range(3):
        ax[1].plot(dp, blk[:, n_occ - 1 - b] - blk[0, n_occ - 1], ["-", "--", ":"][j % 3],
                   color=f"C{b}", label=f"{name} band{b + 1}")
ax[1].set_xlabel("|k| from Γ (2π/a)")
ax[1].set_ylabel("E − E_VBM (eV)")
ax[1].set_title("Valence band top")
ax[1].legend(fontsize=7)
fig.tight_layout()
fig.savefig(rd / "effective_mass.png", dpi=150)
print(f"저장: results/{NAME.lower()}/effective_mass.json, effective_mass.png")
