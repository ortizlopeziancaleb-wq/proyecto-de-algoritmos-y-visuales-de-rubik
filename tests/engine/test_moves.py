"""Movimientos: comparación con un modelo físico independiente, identidades
conocidas, inversas, secuencias y notación."""

import random

import numpy as np
import pytest

from rubik_engine import CubeState, Move, MoveError, invert_moves, parse_moves, simplify_moves
from rubik_engine.cube_moves import enumerate_legal_moves, format_moves, get_engine, legal_move_grammar


# ---------------------------------------------------------------------------
# Modelo físico de referencia, escrito de forma independiente del motor:
# cubitos en coordenadas enteras 0..N-1 con un diccionario normal -> color.
# ---------------------------------------------------------------------------
NORMAL = {"U": (0, 1, 0), "D": (0, -1, 0), "R": (1, 0, 0), "L": (-1, 0, 0), "F": (0, 0, 1), "B": (0, 0, -1)}
ORDER = "URFDLB"


def face_cell_to_cubie(n, face, r, c):
    m = n - 1
    return {
        "U": (c, m, r),
        "D": (c, 0, m - r),
        "F": (c, m - r, m),
        "B": (m - c, m - r, 0),
        "R": (m, m - r, m - c),
        "L": (0, m - r, c),
    }[face]


class PhysicalCube:
    def __init__(self, n):
        self.n = n
        self.cubies = {}
        for fi, face in enumerate(ORDER):
            for r in range(n):
                for c in range(n):
                    pos = face_cell_to_cubie(n, face, r, c)
                    self.cubies.setdefault(pos, {})[NORMAL[face]] = fi

    @staticmethod
    def _rot(v, axis, q):
        x, y, z = v
        for _ in range(q % 4):  # horario visto desde +eje
            if axis == 0:
                x, y, z = x, z, -y
            elif axis == 1:
                x, y, z = -z, y, x
            else:
                x, y, z = y, -x, z
        return (x, y, z)

    def turn(self, face, depth, turns):
        m = self.n - 1
        axis = {"R": 0, "L": 0, "U": 1, "D": 1, "F": 2, "B": 2}[face]
        positive = face in "RUF"
        coord = m - (depth - 1) if positive else depth - 1
        q = turns if positive else -turns
        new = {}
        for pos, st in self.cubies.items():
            if pos[axis] == coord:
                centered = tuple(2 * p - m for p in pos)
                rc = self._rot(centered, axis, q)
                npos = tuple((v + m) // 2 for v in rc)
                new[npos] = {self._rot(k, axis, q): col for k, col in st.items()}
            else:
                new[pos] = st
        self.cubies = new

    def facelets(self):
        out = np.zeros((6, self.n, self.n), dtype=np.uint8)
        for fi, face in enumerate(ORDER):
            for r in range(self.n):
                for c in range(self.n):
                    out[fi, r, c] = self.cubies[face_cell_to_cubie(self.n, face, r, c)][NORMAL[face]]
        return out


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5, 6])
def test_engine_matches_independent_physical_model(n):
    rng = random.Random(n)
    st = CubeState(n)
    phys = PhysicalCube(n)
    assert np.array_equal(st.data, phys.facelets())
    for _ in range(60):
        face = rng.choice("URFDLB")
        depth = rng.randint(1, n)
        turns = rng.choice((1, 2, 3))
        get_engine(n).apply_move(st.data, Move(face, depth, depth, turns))
        phys.turn(face, depth, turns)
        assert np.array_equal(st.data, phys.facelets()), (face, depth, turns)


def test_known_3x3_states():
    assert CubeState(3).apply("R").to_facelets() == "UUFUUFUUFRRRRRRRRRFFDFFDFFDDDBDDBDDBLLLLLLLLLUBBUBBUBB"
    assert CubeState(3).apply("F").to_facelets() == "UUUUUULLLURRURRURRFFFFFFFFFRRRDDDDDDLLDLLDLLDBBBBBBBBB"
    assert CubeState(3).apply("U").to_facelets() == "UUUUUUUUUBBBRRRRRRRRRFFFFFFDDDDDDDDDFFFLLLLLLLLLBBBBBB"


def _order(seq, n=3, limit=2000):
    st = CubeState(n)
    for k in range(1, limit):
        st.apply(seq)
        if st.is_solved() and st == CubeState(n):
            return k
    return None


def test_known_orders():
    assert _order("R U R' U'") == 6
    assert _order("R U") == 105
    assert _order("R") == 4
    assert _order("R2 U2") == 6
    assert _order("Rw U", n=4) is not None


@pytest.mark.parametrize("n", [2, 3, 4, 5, 8])
def test_every_single_layer_turn_has_order_4(n):
    for face in "URFDLB":
        for d in range(1, n + 1):
            st = CubeState(n)
            st.apply("R U2 F'" if n > 1 else "")
            ref = st.copy()
            for k in range(4):
                get_engine(n).apply_move(st.data, Move(face, d, d, 1))
                assert (st == ref) == (k == 3)


@pytest.mark.parametrize("n", [2, 3, 4, 5, 6, 7])
def test_inverse_sequences_restore_state(n):
    rng = random.Random(100 + n)
    toks = []
    for _ in range(80):
        face = rng.choice("URFDLB")
        a = rng.randint(1, n)
        b = rng.randint(a, n)
        toks.append(str(Move(face, a, b, rng.choice((1, 2, 3)))))
    moves = parse_moves(" ".join(toks), n)
    st = CubeState(n)
    st.apply(moves)
    st.apply(invert_moves(moves))
    assert st == CubeState(n)


def test_moves_preserve_color_counts_and_permutation():
    n = 6
    st = CubeState(n)
    labels = np.arange(6 * n * n).reshape(6, n, n)
    eng = get_engine(n)
    for tok in "Rw 3U' 2-4F2 L D B' x y' z2".split():
        eng.apply_move(labels, parse_moves(tok, n)[0])
        eng.apply_move(st.data, parse_moves(tok, n)[0])
    assert sorted(labels.reshape(-1).tolist()) == list(range(6 * n * n))
    assert st.color_counts().tolist() == [n * n] * 6


def test_wide_and_slice_equivalences():
    n = 5
    a = CubeState(n).apply("Rw")
    b = CubeState(n).apply("R 2R")
    assert a == b
    assert CubeState(n).apply("3Rw") == CubeState(n).apply("R 2R 3R") == CubeState(n).apply("1-3R")
    assert CubeState(n).apply("r") == a
    assert CubeState(n).apply("x") == CubeState(n).apply(f"{n}Rw")
    assert CubeState(n).apply("x") == CubeState(n).apply("R 2R 3R 4R L'")
    assert CubeState(3).apply("M") == CubeState(3).apply("2L")
    assert CubeState(3).apply("M") == CubeState(3).apply("R L' x'")
    assert CubeState(3).apply("E") == CubeState(3).apply("U D' y'")
    assert CubeState(3).apply("S") == CubeState(3).apply("F' B z")
    # Mismo giro expresado desde caras opuestas.
    assert CubeState(4).apply("L") == CubeState(4).apply("4R'")


def test_same_axis_moves_commute():
    n = 6
    a = CubeState(n).apply("R 3L2 2R'")
    b = CubeState(n).apply("2R' R 3L2")
    assert a == b


def test_notation_roundtrip_and_errors():
    n = 7
    for tok in ["R", "U'", "F2", "Rw", "3Rw'", "3R", "2-4L2", "x", "y'", "M2", "E", "S'"]:
        mv = parse_moves(tok, n)[0]
        again = parse_moves(str(mv), n)[0]
        assert again == mv and str(again) == str(mv)
    assert str(parse_moves("3r", n)[0]) == "3Rw"
    assert str(parse_moves("R2'", n)[0]) == "R2"
    for bad in ["Q", "R4w", "8R", "", "2-9R", "Rx"]:
        with pytest.raises(MoveError):
            parse_moves(bad, n) if bad else parse_moves([bad], n)
    with pytest.raises(MoveError):
        parse_moves("M", 4)  # sin capa central en N par
    with pytest.raises(MoveError):
        parse_moves("Rw", 1)


def test_simplify_is_equivalent_and_shorter():
    n = 4
    seq = parse_moves("R R R' U U U U F2 F2 L 4R Rw Rw'", n)
    simp = simplify_moves(seq, n)
    assert format_moves(simp) == "R"
    assert CubeState(n).apply(seq) == CubeState(n).apply(simp)
    rng = random.Random(3)
    for _ in range(20):
        seq = [Move(rng.choice("RL"), 1, 1, rng.choice((1, 2, 3))) for _ in range(30)]
        assert CubeState(n).apply(seq) == CubeState(n).apply(simplify_moves(seq, n))


def test_legal_moves_listing():
    g = legal_move_grammar(5)
    assert g["middle_slices"] == ["M", "E", "S"]
    moves = enumerate_legal_moves(3, include_wide=False)
    assert len(moves) == 6 * 3 * 3
    for tok in moves:
        parse_moves(tok, 3)


def test_large_cube_moves_are_fast_and_correct():
    n = 1000
    st = CubeState(n)
    st.apply("R 500R' Uw 3F2")
    st.apply("3F2 Uw' 500R R'")
    assert st.is_solved()


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5, 8])
def test_fast_path_matches_pure_geometry(n):
    """``apply_move`` (anillo cacheado + rot90 de la cara) == modelo geométrico puro."""
    import random as _random

    from rubik_engine.cube_geometry import image_of
    from rubik_engine.cube_moves import enumerate_legal_moves, get_engine

    rng = _random.Random(n)
    eng = get_engine(n)
    legal = enumerate_legal_moves(n, include_wide=True, include_rotations=True)
    for name in rng.sample(legal, min(60, len(legal))):
        mv = parse_moves(name, n)[0]
        data = np.arange(6 * n * n, dtype=np.int64).reshape(6, n, n)
        fast = data.copy()
        eng.apply_move(fast, mv)
        axis, layers, q = mv.axis_layers(n)
        idx = np.arange(6 * n * n)
        dst = image_of(n, idx, axis, layers, q)
        ref = np.empty(6 * n * n, dtype=np.int64)
        ref[dst] = idx
        assert np.array_equal(fast.reshape(-1), ref), name
