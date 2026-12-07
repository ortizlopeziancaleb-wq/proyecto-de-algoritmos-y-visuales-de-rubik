import numpy as np
import pytest

from rubik_engine import CubeState, ResourceLimitError, ResourceLimits
from rubik_engine.cube_state import InvalidStateFormat


@pytest.mark.parametrize("n", [1, 2, 3, 4, 7, 20])
def test_solved_state(n):
    st = CubeState(n)
    assert st.data.shape == (6, n, n)
    assert st.data.dtype == np.uint8
    assert st.nbytes == 6 * n * n
    assert st.is_solved()
    assert st.color_counts().tolist() == [n * n] * 6


def test_facelets_roundtrip():
    st = CubeState(4)
    st.apply("Rw U2 3F' l")
    s = st.to_facelets()
    assert len(s) == 96
    assert CubeState.from_facelets(4, s) == st
    assert CubeState.from_dict(st.to_dict()) == st
    assert CubeState.from_dict(st.to_dict(compact=True)) == st


def test_sticker_access_and_copy():
    st = CubeState(3)
    assert st.sticker("F", 1, 1) == 2
    cp = st.copy()
    cp.set_sticker("U", 0, 0, "D")
    assert st.sticker("U", 0, 0) == 0 and cp.sticker(0, 0, 0) == 3
    face = st.face("R")
    with pytest.raises(ValueError):
        face[0, 0] = 1  # vista de solo lectura


def test_invalid_formats():
    with pytest.raises(InvalidStateFormat):
        CubeState.from_facelets(3, "U" * 53)
    with pytest.raises(InvalidStateFormat):
        CubeState.from_facelets(2, "X" * 24)
    with pytest.raises(InvalidStateFormat):
        CubeState(2, np.zeros((6, 3, 3)))
    with pytest.raises(InvalidStateFormat):
        CubeState(2, np.full((6, 2, 2), 9))
    with pytest.raises(ValueError):
        CubeState(0)
    with pytest.raises(InvalidStateFormat):
        CubeState.from_dict({"faces": {}})


def test_memory_limit_rejects_huge_cube_before_allocating():
    with pytest.raises(ResourceLimitError):
        CubeState(100_000)  # ~60 GB: debe rechazarse sin reservar memoria
    with pytest.raises(ResourceLimitError):
        CubeState(100, limits=ResourceLimits(max_memory_bytes=1000))
    with pytest.raises(ResourceLimitError):
        CubeState(10, limits=ResourceLimits(max_dimension=5))


def test_net_rendering():
    net = CubeState(2).to_net()
    assert net.splitlines()[0].strip() == "U U"
    assert len(net.splitlines()) == 6
