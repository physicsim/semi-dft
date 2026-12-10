"""역할: pw.x를 실행하고, 출력 파일에서 필요한 숫자를 뽑습니다.

run_pw(input_text, workdir, name) : 입력 파일 저장 → pw.x 실행 → 출력 글자 반환
parse_output(text)                : 총에너지, 반복 수, 갭, 압력, 시간 등
parse_bands(text)                 : 밴드 계산 결과 (k점 좌표, 고유값)

병렬 실행: 환경변수 NP로 코어 수 지정 (예: NP=2 python steps/03_eos.py). 기본 1.
"""
import os
import re
import subprocess
from pathlib import Path

import numpy as np

FLOAT = r"-?\d+\.\d+"


def run_pw(input_text, workdir, name):
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    inp = workdir / f"{name}.in"
    out = workdir / f"{name}.out"
    inp.write_text(input_text)

    np_ = int(os.environ.get("NP", "1"))
    cmd = ["pw.x", "-in", inp.name]
    if np_ > 1:
        cmd = ["mpirun", "-np", str(np_)] + cmd
    with open(out, "w") as f:
        result = subprocess.run(cmd, cwd=workdir, stdout=f, stderr=subprocess.STDOUT)

    text = out.read_text(errors="replace")
    if result.returncode != 0 or "JOB DONE" not in text:
        crash = workdir / "CRASH"
        msg = crash.read_text() if crash.exists() else text[-1500:]
        raise RuntimeError(f"pw.x 실패: {out}\n---- 마지막 메시지 ----\n{msg}")
    return text


def _to_seconds(s):
    """'1h 2m', '3m12.5s', '4.21s' → 초."""
    total = 0.0
    for value, unit in re.findall(r"(\d+(?:\.\d+)?)\s*([hms])", s):
        total += float(value) * {"h": 3600, "m": 60, "s": 1}[unit]
    return total


def parse_output(text):
    res = {}
    m = re.findall(rf"^!\s+total energy\s+=\s+({FLOAT})\s+Ry", text, re.M)
    res["energy_Ry"] = float(m[-1]) if m else None
    m = re.findall(r"convergence has been achieved in\s+(\d+)\s+iterations", text)
    res["scf_iterations"] = int(m[-1]) if m else None
    m = re.search(rf"number of electrons\s+=\s+({FLOAT})", text)
    res["n_electrons"] = float(m.group(1)) if m else None
    m = re.search(r"number of k points=\s*(\d+)", text)
    res["n_kpoints"] = int(m.group(1)) if m else None
    m = re.findall(rf"highest occupied, lowest unoccupied level \(ev\):\s+({FLOAT})\s+({FLOAT})", text)
    if m:
        res["homo_eV"], res["lumo_eV"] = map(float, m[-1])
        res["gap_on_mesh_eV"] = res["lumo_eV"] - res["homo_eV"]
    m = re.findall(rf"P=\s*({FLOAT})", text)
    res["pressure_kbar"] = float(m[-1]) if m else None
    m = re.search(r"PWSCF\s*:\s*(.*?)CPU\s+(.*?)WALL", text)
    res["wall_s"] = _to_seconds(m.group(2)) if m else None
    res["job_done"] = "JOB DONE" in text
    return res


def parse_bands(text):
    """마지막 계산 결과의 k점(데카르트, 2π/alat 단위)과 고유값(eV)을 배열로."""
    start = max(text.rfind("End of band structure calculation"),
                text.rfind("End of self-consistent calculation"))
    if start < 0:
        raise ValueError("고유값 블록을 찾지 못했어요")
    block = text[start:]
    end = block.find("highest occupied")
    if end < 0:
        end = block.find("Writing")
    block = block[:end] if end > 0 else block

    kpts, eigs = [], []
    parts = re.split(r"\n\s*k =", block)[1:]
    for part in parts:
        header, _, body = part.partition("bands (ev):")
        kpts.append([float(x) for x in re.findall(FLOAT, header)[:3]])
        eigs.append([float(x) for x in re.findall(FLOAT, body)])
    if not eigs:
        hint = " (입력에 verbosity='high' 필요)" if "verbosity" in text else ""
        raise ValueError("출력에서 밴드 에너지를 찾지 못했어요" + hint)
    nb = min(len(e) for e in eigs)
    return np.array(kpts), np.array([e[:nb] for e in eigs])
