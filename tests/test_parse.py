"""pw.x 출력 파싱이 맞는지 확인 (실제 출력 형식을 흉내 낸 글자 사용)."""
from semidft.qe_run import _to_seconds, parse_bands, parse_final_structure, parse_output

SAMPLE = """
     number of electrons       =         8.00
     number of k points=    29
     End of self-consistent calculation

          k = 0.0000 0.0000 0.0000 (  113 PWs)   bands (ev):

    -5.8106   6.2345   6.2345   6.2345   8.7001   8.7001   8.7001   9.4000

          k =-0.5000-0.5000 0.5000 (  110 PWs)   bands (ev):

    -3.4000  -0.9000   5.0000   5.0000   7.5000   9.0000   9.0000  13.1000

     highest occupied, lowest unoccupied level (ev):     6.2345    6.8901

!    total energy              =     -22.84012345 Ry
     convergence has been achieved in   7 iterations
          total   stress  (Ry/bohr**3)                   (kbar)     P=      -12.34
     PWSCF        :      1m 3.21s CPU      1m 5.50s WALL
   JOB DONE.
"""


def test_parse_output():
    r = parse_output(SAMPLE)
    assert r["energy_Ry"] == -22.84012345
    assert r["scf_iterations"] == 7
    assert r["n_electrons"] == 8.0
    assert r["n_kpoints"] == 29
    assert abs(r["gap_on_mesh_eV"] - 0.6556) < 1e-6
    assert r["pressure_kbar"] == -12.34
    assert abs(r["wall_s"] - 65.5) < 1e-6
    assert r["job_done"]


def test_parse_bands_handles_glued_negative_numbers():
    k, e = parse_bands(SAMPLE)
    assert k.shape == (2, 3) and e.shape == (2, 8)
    assert list(k[1]) == [-0.5, -0.5, 0.5]
    assert e[0, 0] == -5.8106


def test_to_seconds():
    assert _to_seconds("4.21s") == 4.21
    assert _to_seconds("1h 2m") == 3720


VCRELAX = """
Begin final coordinates
     new unit-cell volume =    315.00000 a.u.^3 (    46.67 Ang^3 )

CELL_PARAMETERS (alat=  6.02633110)
   1.008000000   0.000000000   0.000000000
  -0.504000000   0.872953607   0.000000000
   0.000000000   0.000000000   1.632000000

ATOMIC_POSITIONS (crystal)
Ga            0.3333333333        0.6666666667        0.0000000000
Ga            0.6666666667        0.3333333333        0.5000000000
N             0.3333333333        0.6666666667        0.3769000000
N             0.6666666667        0.3333333333        0.8769000000
End final coordinates
"""


def test_parse_final_structure():
    r = parse_final_structure(VCRELAX)
    a = 1.008 * 6.02633110 * 0.529177210903
    assert abs(r["cell_A"][0, 0] - a) < 1e-9
    assert abs(r["cell_A"][2, 2] / r["cell_A"][0, 0] - 1.632 / 1.008) < 1e-9
    assert [p[0] for p in r["positions"]] == ["Ga", "Ga", "N", "N"]
    assert abs((r["positions"][2][3] - r["positions"][0][3]) - 0.3769) < 1e-12
