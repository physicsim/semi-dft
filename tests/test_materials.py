"""물질 설정(GaAs, GaN)과 기하 도우미가 맞는지 확인."""
import numpy as np
import pytest

from semidft.config import (MATERIALS, cell_volume, kgrid, kpath_cartesian, lattice_from_volume,
                            load_settings, n_occupied, reciprocal_tpiba, wurtzite_positions)
from semidft.qe_input import make_input

# 육방정계 고대칭점의 |k| (2π/a 단위): M = 1/√3, K = 2/3, A = a/(2c)
def test_hexagonal_path_points():
    s = load_settings("GaN", verbose=False)
    B = reciprocal_tpiba(s)
    q = s["c_over_a"]
    want = {"Γ": 0.0, "M": 1 / np.sqrt(3), "K": 2 / 3, "A": 1 / (2 * q)}
    for label, crys in s["kpath"]:
        if label in want:
            assert np.isclose(np.linalg.norm(np.array(crys) @ B), want[label]), label


def test_reciprocal_vectors_are_dual_to_lattice():
    s = load_settings("GaN", verbose=False)
    q = s["c_over_a"]
    A = np.array([[1, 0, 0], [-0.5, np.sqrt(3) / 2, 0], [0, 0, q]])   # QE ibrav=4 (a 단위)
    assert np.allclose(A @ reciprocal_tpiba(s).T, np.eye(3))
    A2 = np.array([[-1, 0, 1], [0, 1, 1], [-1, 1, 0]]) / 2            # QE ibrav=2
    assert np.allclose(A2 @ reciprocal_tpiba(load_settings("Si", verbose=False)).T, np.eye(3))


@pytest.mark.parametrize("name", list(MATERIALS))
def test_volume_roundtrip_and_path_length(name):
    s = load_settings(name, verbose=False)
    for a in (0.97 * s["a"], s["a"], 1.03 * s["a"]):
        assert np.isclose(lattice_from_volume(s, cell_volume(s, a)), a)
    k = kpath_cartesian(s)
    assert len(k) == s["kpath_density"] * (len(s["kpath"]) - 1) + 1


@pytest.mark.parametrize("name", list(MATERIALS))
def test_enough_bands(name):
    s = load_settings(name, verbose=False)
    electrons = {"Si": 8, "GaAs": 18, "GaN": 36}[name]
    assert s["nbnd"] >= n_occupied(electrons) + 4


def test_wurtzite_geometry():
    pos = wurtzite_positions(0.377)
    assert [p[0] for p in pos] == ["Ga", "Ga", "N", "N"]
    assert np.isclose((pos[2][3] - pos[0][3]) % 1, 0.377)
    assert kgrid(load_settings("GaN", verbose=False), 8) == (8, 8, 5)


def test_gan_and_soc_inputs():
    s = load_settings("GaN", verbose=False)
    txt = make_input(s, "vc-relax")
    assert "ibrav = 4" in txt and "celldm(3)" in txt
    assert "ATOMIC_POSITIONS crystal" in txt and "&cell" in txt and "&ions" in txt
    g = load_settings("GaAs", verbose=False)
    soc = make_input(dict(g, species=g["soc_species"], nbnd=28), "scf",
                     system_extra={"noncolin": ".true.", "lspinorb": ".true."})
    assert "rel-pbe" in soc and "lspinorb = .true." in soc and "nbnd = 28" in soc
    assert n_occupied(18, soc=True) == 18 and n_occupied(18) == 9
