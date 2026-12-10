#!/usr/bin/env bash
# ------------------------------------------------------------
# 역할: 계산 환경 준비 (Codespace를 처음 만들 때 자동 실행)
#   1. Quantum ESPRESSO(pw.x) 설치
#      - apt 패키지 버전은 "buffer overflow detected" 오류로 멈추는
#        알려진 문제가 있어서 conda-forge 버전을 씀 (~/qe 에 설치)
#   2. Python 패키지 설치 (requirements.txt)
#   3. 의사퍼텐셜 파일 내려받기 (pseudo/ 폴더)
# 수동 실행: bash scripts/setup.sh
# ------------------------------------------------------------
set -euo pipefail
cd "$(dirname "$0")/.."
REPO="$(pwd)"

echo "[1/3] Quantum ESPRESSO (conda-forge) 설치"
if [ ! -x "$HOME/qe/bin/pw.x" ]; then
  # 문제 있는 apt 버전이 깔려 있으면 제거
  if dpkg -s quantum-espresso >/dev/null 2>&1; then
    sudo apt-get remove -y quantum-espresso
  fi
  command -v bzip2 >/dev/null 2>&1 || { sudo apt-get update -y; sudo apt-get install -y bzip2; }
  if [ ! -x "$HOME/bin/micromamba" ]; then
    (cd "$HOME" && curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xj bin/micromamba)
  fi
  "$HOME/bin/micromamba" create -y -p "$HOME/qe" -c conda-forge qe
else
  echo "  이미 설치됨: $HOME/qe/bin/pw.x"
fi
# pw.x와 mpirun만 연결 (conda 폴더 전체를 PATH에 넣으면 다른 Python이 섞일 수 있음)
sudo ln -sf "$HOME/qe/bin/pw.x" /usr/local/bin/pw.x
sudo ln -sf "$HOME/qe/bin/mpirun" /usr/local/bin/mpirun

echo "[2/3] Python 패키지 설치"
pip install --quiet -r requirements.txt

echo "[3/3] 의사퍼텐셜 내려받기"
mkdir -p pseudo
URL="https://pseudopotentials.quantum-espresso.org/upf_files"
# 한 줄에 후보를 공백으로: 첫 파일이 받아지면 끝, 안 되면 다음 후보 (ultrasoft → PAW)
while read -r CANDIDATES; do
  [ -z "$CANDIDATES" ] && continue
  OK=""
  for PP in $CANDIDATES; do
    if [ -s "pseudo/$PP" ]; then OK=1; break; fi
    if wget -q -O "pseudo/$PP" "$URL/$PP" && [ -s "pseudo/$PP" ]; then OK=1; break; fi
    rm -f "pseudo/$PP"
  done
  if [ -z "$OK" ]; then echo "  ⚠ 받지 못함: $CANDIDATES"; fi
done <<'LIST'
Si.pbe-n-rrkjus_psl.1.0.0.UPF
Si.pbe-rrkj.UPF
Ga.pbe-dnl-rrkjus_psl.1.0.0.UPF Ga.pbe-dnl-kjpaw_psl.1.0.0.UPF
As.pbe-n-rrkjus_psl.1.0.0.UPF As.pbe-n-kjpaw_psl.1.0.0.UPF
N.pbe-n-rrkjus_psl.1.0.0.UPF N.pbe-n-kjpaw_psl.1.0.0.UPF
Ga.rel-pbe-dnl-rrkjus_psl.1.0.0.UPF Ga.rel-pbe-dnl-kjpaw_psl.1.0.0.UPF
As.rel-pbe-n-rrkjus_psl.1.0.0.UPF As.rel-pbe-n-kjpaw_psl.1.0.0.UPF
LIST

echo "확인:"
which pw.x
ls "$REPO/pseudo"
echo "준비 완료. 다음: python steps/01_scf.py"
