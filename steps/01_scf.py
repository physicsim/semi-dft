"""01단계: 첫 SCF 계산 (Si 12/7, GaAs 12/14, GaN 12/15)

하는 일: config.py의 설정으로 SCF를 한 번 돌리고 핵심 숫자를 보여줍니다.
확인할 것: 계산이 정상 종료되는지, 총에너지·반복 수·k점 위의 대략적인 갭.
실행: python steps/01_scf.py [물질]      예: python steps/01_scf.py GaAs  (생략하면 Si)
결과: results/<물질>/scf.json, 작업 파일은 runs/<물질>/01_scf/
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # semidft를 찾게 함
from semidft.config import RY_TO_EV, load_settings, material_from_argv, results_dir, runs_dir
from semidft.qe_input import make_input
from semidft.qe_run import parse_output, run_pw

NAME = material_from_argv()
s = load_settings(NAME, use_results=False)   # 첫 SCF는 항상 config 값으로
text = run_pw(make_input(s, "scf"), runs_dir(NAME, "01_scf"), "scf")
r = parse_output(text)
nat = len(s["positions"])

print(f"\n=== 01 SCF 결과: {NAME} ===")
print(f"총에너지          : {r['energy_Ry']:.8f} Ry  ({r['energy_Ry'] * RY_TO_EV / nat:.4f} eV/원자)")
print(f"전자 수           : {r['n_electrons']:.0f}  (점유 밴드 {r['n_electrons'] / 2:.0f}개)")
print(f"SCF 반복 수       : {r['scf_iterations']}")
print(f"계산한 k점 수     : {r['n_kpoints']} (대칭으로 줄인 수)")
print(f"k점 위의 갭       : {r.get('gap_on_mesh_eV', float('nan')):.3f} eV  "
      f"(실험 {s['experiment']['gap_eV']} eV, PBE는 작게 나오는 게 정상)")
print(f"압력              : {r['pressure_kbar']} kbar")
print(f"걸린 시간         : {r['wall_s']:.1f} s")

(results_dir(NAME) / "scf.json").write_text(json.dumps(r, indent=2))
print(f"저장: results/{NAME.lower()}/scf.json")
