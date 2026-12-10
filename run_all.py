"""파이프라인: 물질 이름 하나로 01–05단계(+SOC)를 순서대로 실행 (12/16)

사용법:
  python run_all.py GaAs              # 결과가 없는 단계만 실행 (있으면 건너뜀)
  python run_all.py Si --force        # 전부 다시 실행하고, 이전 결과와 숫자를 비교 (재현성 확인)
  python run_all.py GaN --from 03     # 03단계부터
  python run_all.py GaAs --only 07    # 한 단계만
  NP=2 python run_all.py GaN          # 병렬

하는 일:
  - 각 단계를 별도 프로세스로 실행하고 화면 출력을 runs/<물질>/logs/<단계>.log 에 저장
  - 실패하면 그 자리에서 멈추고 로그 끝부분을 보여줌
  - 다시 실행한 단계는 이전 json과 숫자를 비교해 가장 큰 상대 차이를 보고
  - results/<물질>/pipeline.json 에 실행 기록 (날짜, 걸린 시간, git 커밋, QE 버전)
"""
import argparse
import datetime
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from semidft.config import MATERIALS, results_dir, runs_dir  # noqa: E402
from semidft.qe_run import qe_version  # noqa: E402

STEPS = [("01", "01_scf.py", "scf.json"),
         ("02", "02_convergence.py", "convergence.json"),
         ("03", "03_eos.py", "eos.json"),
         ("04", "04_bands.py", "bands.json"),
         ("05", "05_effective_mass.py", "effective_mass.json"),
         ("07", "07_soc.py", "soc.json")]          # soc_species가 있는 물질만


def numbers(d, prefix=""):
    """중첩 dict/list에서 숫자만 평평하게 꺼냄: {'holes.[100] band1': 0.27, ...}"""
    out = {}
    if isinstance(d, dict):
        for k, v in d.items():
            out.update(numbers(v, f"{prefix}{k}."))
    elif isinstance(d, list):
        for i, v in enumerate(d):
            out.update(numbers(v, f"{prefix}{i}."))
    elif isinstance(d, (int, float)) and not isinstance(d, bool):
        out[prefix.rstrip(".")] = float(d)
    return out


def compare(old, new):
    """같은 키의 숫자들 중 상대 차이가 가장 큰 것 (시간 같은 키는 제외)."""
    a, b = numbers(old), numbers(new)
    worst = (0.0, None)
    for k in a.keys() & b.keys():
        if "wall" in k or "time" in k:
            continue
        rel = abs(a[k] - b[k]) / max(abs(a[k]), 1e-12)
        if rel > worst[0]:
            worst = (rel, k)
    return worst


def git_commit():
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                              capture_output=True, text=True).stdout.strip() or None
    except OSError:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("material", choices=list(MATERIALS))
    ap.add_argument("--force", action="store_true", help="결과가 있어도 다시 실행")
    ap.add_argument("--from", dest="start", default="01", help="이 단계부터 (예: 03)")
    ap.add_argument("--only", default=None, help="이 단계만 (예: 07)")
    args = ap.parse_args()
    name = args.material
    rd = results_dir(name)
    logs = runs_dir(name, "logs")
    logs.mkdir(parents=True, exist_ok=True)

    record = {"material": name, "started": datetime.datetime.now().isoformat(timespec="seconds"),
              "git_commit": git_commit(), "python": platform.python_version(),
              "NP": os.environ.get("NP", "1"), "steps": {}}
    for num, script, result in STEPS:
        if args.only and num != args.only:
            continue
        if not args.only and num < args.start:
            continue
        if num == "07" and "soc_species" not in MATERIALS[name]:
            continue
        out = rd / result
        if out.exists() and not args.force and not args.only:
            print(f"[{num}] 건너뜀 (이미 있음: results/{name.lower()}/{result})")
            continue
        old = json.loads(out.read_text()) if out.exists() else None
        print(f"[{num}] {script} {name} 실행 중 ...", flush=True)
        t0 = time.time()
        log = logs / f"{num}.log"
        with open(log, "w") as f:
            p = subprocess.run([sys.executable, str(ROOT / "steps" / script), name],
                               cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
        dt = time.time() - t0
        if p.returncode != 0:
            print(f"[{num}] 실패 ({dt:.0f}s). 로그 끝부분:\n" + "".join(log.read_text().splitlines(True)[-25:]))
            print(f"전체 로그: {log.relative_to(ROOT)}")
            sys.exit(1)
        entry = {"seconds": round(dt, 1), "log": str(log.relative_to(ROOT))}
        msg = f"[{num}] 완료 {dt:.0f}s"
        if old is not None:
            rel, key = compare(old, json.loads(out.read_text()))
            entry["max_rel_change_vs_previous"] = rel
            entry["max_change_key"] = key
            msg += f"  | 이전 결과와 최대 상대 차이 {rel:.1e} ({key})"
        print(msg)
        record["steps"][num] = entry

    scf_out = runs_dir(name, "01_scf") / "scf.out"
    if scf_out.exists():
        record["qe_version"] = qe_version(scf_out.read_text())
    record["finished"] = datetime.datetime.now().isoformat(timespec="seconds")
    (rd / "pipeline.json").write_text(json.dumps(record, indent=2, ensure_ascii=False))
    print(f"실행 기록: results/{name.lower()}/pipeline.json")


if __name__ == "__main__":
    main()
