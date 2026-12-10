# semi-dft: 반도체 전자구조 DFT + 강결합 모델

Quantum ESPRESSO로 Si, GaAs, GaN의 수렴 테스트, 격자 최적화, 밴드구조, 유효질량, 밴드갭 보정을 계산하고,
그 결과에 sp3s* 강결합 모델을 피팅하는 프로젝트입니다.

## 실행 순서
모든 명령은 **저장소 맨 위 폴더**에서 실행합니다. 물질 이름을 생략하면 Si.

```bash
python steps/01_scf.py GaAs          # 첫 SCF
python steps/02_convergence.py GaAs  # 컷오프·k점 수렴 → results/gaas/convergence.json
python steps/03_eos.py GaAs          # 격자 최적화 (GaN은 vc-relax로 a, c, u까지)
python steps/04_bands.py GaAs        # 밴드구조, 갭, Ga 3d 위치
python steps/05_effective_mass.py GaAs   # 유효질량
python steps/06_gap_correction.py    # HSE06 밴드갭 보정 (Si)
python steps/07_soc.py GaAs          # 스핀-궤도 결합 비교 (GaAs)
python steps/08_validation.py        # 세 물질 실험값 비교표
python steps/09_tb_literature.py Si  # 문헌 강결합 매개변수로 밴드 재현
python steps/10_tb_fit.py Si         # 강결합 매개변수를 내 DFT 밴드에 피팅 (--hse 옵션)
pytest -q                            # 코드 테스트 (pw.x 없이 동작)
```

한 번에 돌리기 (파이프라인):
```bash
python run_all.py GaN            # 결과 없는 단계만 01→05(+07) 순서로 실행
python run_all.py Si --force     # 전부 다시 실행하고 이전 결과와 숫자 비교 (재현성 확인)
```
병렬로 돌리려면 앞에 `NP=2`를 붙이세요. 예: `NP=2 python steps/03_eos.py GaN`

## 폴더 구성과 역할

| 경로 | 역할 |
| --- | --- |
| `.devcontainer/devcontainer.json` | Codespace 환경. 처음 만들 때 `scripts/setup.sh` 자동 실행 |
| `scripts/setup.sh` | Quantum ESPRESSO 설치, Python 패키지, 의사퍼텐셜 내려받기 (다시 실행해도 안전) |
| `semidft/config.py` | **설정은 여기만 고침.** 물질별 구조·의사퍼텐셜·컷오프·k점·밴드 경로·질량 설정·실험값 |
| `semidft/qe_input.py` | pw.x 입력 파일 글자 만들기 (scf, bands, relax, vc-relax, SOC, HSE) |
| `semidft/qe_run.py` | pw.x 실행, 출력에서 에너지·갭·압력·밴드·최종 구조 뽑기 |
| `semidft/eos.py` | Birch-Murnaghan 피팅 |
| `semidft/effmass.py` | 밴드 곡률 → 유효질량 |
| `semidft/tb.py` | sp3s* 강결합 해밀토니안, Hellmann-Feynman 미분 |
| `steps/01`–`10` | 단계별 실행 스크립트. 하나가 한 단계 |
| `run_all.py` | 물질 이름 하나로 01–05(+07) 실행, 실행 기록 저장 |
| `tests/` | 피팅·파싱·입력·기하·강결합 테스트 |
| `results/<물질>/` | 그래프, 표, 결과 json. GitHub에 올림 |
| `runs/` | pw.x 작업 폴더. GitHub에 안 올림 |

## 단계 사이의 연결
```
02 → results/<물질>/convergence.json  (컷오프, k점)
03 → results/<물질>/eos.json          (a0, GaN은 c/a와 u도)
04 → results/<물질>/bands.json, bands.dat, bands_k.dat
05 ← bands.json (전도대 바닥 위치)
06 ← bands.json, bands.dat (Si)
07 ← bands.json, effective_mass.json (GaAs)
08 ← 모든 결과
09, 10 ← bands.dat (+ effective_mass.json, gap_correction.json)
```
`semidft/config.py`의 `load_settings()`가 이 연결을 담당하고, 시작할 때 어떤 값을 어디서 가져왔는지 출력해요.

## 계산 관례
- **GaAs 밴드·유효질량은 실험 격자상수에서** 계산합니다(config의 `bands_at`). PBE 격자상수는 1–2% 커서
  GaAs의 작은 갭이 거의 닫히기 때문이고, 문헌에서도 흔히 쓰는 방식입니다. 격자상수·체적탄성률은 PBE 평형값을 씁니다.
- GaN(육방정계)은 Γ 포함 k점 격자를 씁니다. 밀린 격자는 육방 대칭을 깨요.

## 사용 의사퍼텐셜 (pslibrary 1.0.0, PBE)
| 물질 | 파일 |
| --- | --- |
| Si | `Si.pbe-n-rrkjus_psl.1.0.0.UPF` (HSE용 `Si.pbe-rrkj.UPF`) |
| GaAs | `Ga.pbe-dnl-rrkjus_psl.1.0.0.UPF` (3d 포함), `As.pbe-n-rrkjus_psl.1.0.0.UPF` |
| GaN | 위 Ga, `N.pbe-n-rrkjus_psl.1.0.0.UPF` |
| GaAs SOC | `Ga.rel-pbe-dnl-…`, `As.rel-pbe-n-…` (완전상대론) |

ultrasoft 파일을 못 받으면 setup.sh가 같은 이름의 PAW(`kjpaw`) 파일을 대신 받고, config가 있는 쪽을 자동으로 씁니다.
