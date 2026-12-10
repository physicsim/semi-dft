"""입력 파일 생성과 밴드 경로 좌표가 맞는지 확인."""
import numpy as np

from semidft.config import BOHR, MATERIALS, load_settings
from semidft.qe_input import make_input

# QE ibrav=2의 역격자 벡터 (단위 2π/a)
B = np.array([[-1, -1, 1], [1, 1, 1], [-1, 1, -1]], float)
EXPECTED = {"L": (0.5, 0.5, 0.5), "Γ": (0, 0, 0), "X": (0, 1, 0),
            "W": (0.5, 1, 0), "K": (0.75, 0.75, 0)}


def test_kpath_crystal_coordinates_map_to_high_symmetry_points():
    for label, crys in MATERIALS["Si"]["kpath"]:
        cart = np.array(crys) @ B
        assert np.allclose(cart, EXPECTED[label]), label


def test_make_input_scf_and_bands():
    s = load_settings("Si", verbose=False)
    scf = make_input(s, "scf", a=5.43)
    assert f"celldm(1) = {5.43 / BOHR:.8f}" in scf
    assert "K_POINTS automatic" in scf
    bands = make_input(s, "bands")
    assert "K_POINTS crystal_b" in bands
    assert "calculation = 'bands'" in bands
    assert "verbosity   = 'high'" in bands
    assert "verbosity" not in scf


def test_explicit_kpoints_and_extra_system_variables():
    s = load_settings("Si", verbose=False)
    txt = make_input(s, "bands", kpoints_tpiba=[(0, 0.85, 0), (0.01, 0.85, 0)],
                     system_extra={"input_dft": "'hse'", "nqx1": 2})
    assert "K_POINTS tpiba\n  2\n" in txt
    assert "crystal_b" not in txt
    assert "input_dft = 'hse'" in txt and "nqx1 = 2" in txt
    assert txt.index("input_dft") < txt.index("&electrons")
