# semi-dft: 반도체 전자구조 DFT

Quantum ESPRESSO로 Si(이후 GaAs, GaN)의 수렴 테스트, 격자 최적화, 밴드구조를 계산하는 프로젝트입니다.

## 실행 순서
모든 명령은 **저장소 맨 위 폴더**에서 실행합니다.

```bash
python steps/01_scf.py          # 첫 SCF 계산
python steps/02_convergence.py  # 컷오프·k점 수렴 테스트 → 결과를 자동 저장
python steps/03_eos.py          # 격자상수 최적화 (02의 값을 자동 사용)
python steps/04_bands.py        # 밴드구조와 밴드갭 (02, 03의 값을 자동 사용)
pytest -q                       # 코드 테스트 (pw.x 없이 동작)
```

병렬로 돌리려면 앞에 `NP=2`를 붙이세요. 예: `NP=2 python steps/03_eos.py`

## 폴더 구성과 역할

| 경로 | 역할 |
| --- | --- |
| `.devcontainer/devcontainer.json` | Codespace를 만들 때 사용할 환경. 처음 만들 때 `scripts/setup.sh`를 자동 실행 |
| `scripts/setup.sh` | Quantum ESPRESSO 설치, Python 패키지 설치, 의사퍼텐셜 내려받기 |
| `requirements.txt` | 필요한 Python 패키지 목록 |
| `semidft/config.py` | **설정은 여기만 고침.** 폴더 경로, 단위, 물질별 구조·의사퍼텐셜·컷오프·k점·밴드 경로·실험값 |
| `semidft/qe_input.py` | pw.x 입력 파일 글자 만들기 |
| `semidft/qe_run.py` | pw.x 실행, 출력에서 에너지·갭·압력·시간·밴드 뽑기 |
| `semidft/eos.py` | Birch-Murnaghan 피팅 |
| `steps/01_scf.py` ~ `04_bands.py` | 날짜별 실행 스크립트. 하나가 한 단계 |
| `tests/` | 피팅·파싱·입력 생성이 맞는지 확인하는 테스트 |
| `.github/workflows/tests.yml` | push할 때마다 GitHub가 테스트를 자동 실행 |
| `results/si/` | 그래프(.png), 표(.csv), 결과값(.json). GitHub에 올림 |
| `runs/` | pw.x 작업 폴더(입력, 출력, tmp). 용량이 커서 GitHub에 안 올림 |
| `pseudo/` | 의사퍼텐셜. setup.sh가 내려받고 GitHub에는 안 올림 |
| `notes/` | 공부 노트 |

## 단계 사이의 연결
```
02_convergence  →  results/si/convergence.json  (ecutwfc, ecutrho, k점)
03_eos          →  results/si/eos.json          (평형 격자상수 a0)
04_bands        ←  위 두 파일을 자동으로 읽음
```
`semidft/config.py`의 `load_settings()`가 이 연결을 담당합니다. 각 단계가 시작할 때 어떤 값을 어디서 가져왔는지 출력해요.

## 사용 의사퍼텐셜
Si: `Si.pbe-n-rrkjus_psl.1.0.0.UPF` (pslibrary 1.0.0, PBE, ultrasoft)
