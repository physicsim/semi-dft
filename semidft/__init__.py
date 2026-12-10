"""semidft: 반도체 DFT 프로젝트의 공통 코드.

steps/ 폴더의 실행 스크립트들이 이 패키지의 함수를 가져다 씁니다.
    config.py    물질 설정, 단위, 폴더 경로, 역격자·밴드 경로 (설정은 여기만 고치면 됨)
    qe_input.py  pw.x 입력 파일 글자 만들기
    qe_run.py    pw.x 실행하고 출력에서 숫자 뽑기
    eos.py       Birch-Murnaghan 상태방정식 피팅
    effmass.py   밴드 곡률에서 유효질량
    tb.py        sp3s* 강결합 모델 (해밀토니안, Hellmann-Feynman 미분)
"""
