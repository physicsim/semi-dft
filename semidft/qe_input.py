"""역할: pw.x 입력 파일의 글자를 만듭니다. (실행은 qe_run.py)

make_input(settings, calculation, ...)에 설정을 넣으면
&control, &system, &electrons, 카드(ATOMIC_SPECIES, ATOMIC_POSITIONS, K_POINTS)가
들어 있는 입력 파일 문자열을 돌려줍니다.
"""
from .config import BOHR, PSEUDO_DIR


def _fortran(x):
    """1e-8 → '1.0d-08' (Fortran 형식)."""
    return f"{x:.1e}".replace("e", "d")


def make_input(s, calculation="scf", a=None, ecutwfc=None, ecutrho=None,
               kpts=None, kshift=None, conv_thr=1e-8, prefix="calc",
               kpoints_tpiba=None, system_extra=None):
    """s: config.load_settings()의 결과. 나머지 인자를 주면 그 값으로 덮어씀.

    kpoints_tpiba : [(kx, ky, kz), ...] 데카르트 좌표(2π/a 단위)의 k점 목록.
                    주면 K_POINTS tpiba로 이 점들만 계산 (유효질량용)
    system_extra  : {"input_dft": "'hse'", "nqx1": 2, ...} &system에 추가할 변수
                    SOC는 {"noncolin": ".true.", "lspinorb": ".true."} (07단계)
    육방정계(ibrav=4)는 s["c_over_a"]로 celldm(3)을 씀.
    relax(원자 위치만), vc-relax(셀 모양까지) 계산도 지원 (03단계 GaN).
    """
    a = a if a is not None else s["a"]
    ecutwfc = ecutwfc if ecutwfc is not None else s["ecutwfc"]
    ecutrho = ecutrho if ecutrho is not None else s["ecutrho"]
    kpts = kpts if kpts is not None else s["kpts"]
    kshift = kshift if kshift is not None else s["kshift"]

    lines = [
        "&control",
        f"  calculation = '{calculation}'",
        f"  prefix      = '{prefix}'",
        "  outdir      = './tmp'",
        f"  pseudo_dir  = '{PSEUDO_DIR}'",
        "  tstress     = .true.",          # 압력도 출력 (EOS 검증용)
        "/",
        "&system",
        f"  ibrav = {s['ibrav']}",
        f"  celldm(1) = {a / BOHR:.8f}",   # Å → bohr
    ] + ([f"  celldm(3) = {s['c_over_a']:.8f}"] if s["ibrav"] == 4 else []) + [
        f"  nat = {len(s['positions'])}, ntyp = {len(s['species'])}",
        f"  ecutwfc = {ecutwfc}, ecutrho = {ecutrho}",
        f"  nbnd = {s['nbnd']}",
    ] + [f"  {k} = {v}" for k, v in (system_extra or {}).items()] + [
        "/",
        "&electrons",
        f"  conv_thr = {_fortran(conv_thr)}",
        "/",
    ]
    if calculation in ("bands", "nscf"):
        # k점이 100개 이상이면 pw.x가 밴드 에너지를 출력하지 않으므로 켜 둠
        lines.insert(lines.index("/"), "  verbosity   = 'high'")
    if calculation in ("relax", "vc-relax"):
        lines += ["&ions", "/"]
    if calculation == "vc-relax":
        lines += ["&cell", "  press_conv_thr = 0.2", "/"]

    lines.append("ATOMIC_SPECIES")
    lines += [f"  {el} {mass} {pp}" for el, mass, pp in s["species"]]
    lines.append(f"ATOMIC_POSITIONS {s['positions_units']}")
    lines += [f"  {el} {x:.6f} {y:.6f} {z:.6f}" for el, x, y, z in s["positions"]]

    if kpoints_tpiba is not None:
        lines.append("K_POINTS tpiba")
        lines.append(f"  {len(kpoints_tpiba)}")
        lines += [f"  {kx:.8f} {ky:.8f} {kz:.8f} 1.0" for kx, ky, kz in kpoints_tpiba]
    elif calculation == "bands":
        path = s["kpath"]
        n = s["kpath_density"]
        lines.append("K_POINTS crystal_b")
        lines.append(f"  {len(path)}")
        for i, (label, (k1, k2, k3)) in enumerate(path):
            w = n if i < len(path) - 1 else 1
            lines.append(f"  {k1:.6f} {k2:.6f} {k3:.6f} {w}  ! {label}")
    else:
        lines.append("K_POINTS automatic")
        lines.append("  " + " ".join(str(k) for k in kpts) + "  "
                     + " ".join(str(k) for k in kshift))
    return "\n".join(lines) + "\n"
