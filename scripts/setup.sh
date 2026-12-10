#!/usr/bin/env bash
# ------------------------------------------------------------
# 역할: 계산 환경 준비 (Codespace를 처음 만들 때 자동 실행)
#   1. Quantum ESPRESSO(pw.x) 설치
#   2. Python 패키지 설치 (requirements.txt)
#   3. 의사퍼텐셜 파일 내려받기 (pseudo/ 폴더)
# 수동 실행: bash scripts/setup.sh
# ------------------------------------------------------------
set -euo pipefail
cd "$(dirname "$0")/.."

if ! command -v pw.x >/dev/null 2>&1; then
  echo "[1/3] Quantum ESPRESSO 설치"
  sudo apt-get update -y
  sudo apt-get install -y --no-install-recommends quantum-espresso
else
  echo "[1/3] Quantum ESPRESSO 이미 설치됨"
fi

echo "[2/3] Python 패키지 설치"
pip install --quiet -r requirements.txt

echo "[3/3] 의사퍼텐셜 내려받기"
mkdir -p pseudo
for PP in Si.pbe-n-rrkjus_psl.1.0.0.UPF; do
  if [ ! -s "pseudo/$PP" ]; then
    wget -q -O "pseudo/$PP" "https://pseudopotentials.quantum-espresso.org/upf_files/$PP"
  fi
done

echo "확인:"
which pw.x
ls pseudo
echo "준비 완료. 다음: python steps/01_scf.py"
