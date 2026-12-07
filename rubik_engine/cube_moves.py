"""Movimientos, notación y aplicación eficiente sobre estados N×N×N.

Notación admitida (WCA + SiGN)
------------------------------
=============  ===============================================================
``R``          capa exterior de la cara R (``U D L R F B`` igual)
``R' R2``      antihorario / media vuelta (``R2'`` equivale a ``R2``)
``Rw`` ``r``   las 2 capas exteriores
``3Rw`` ``3r`` las 3 capas exteriores
``3R``         solo la tercera capa contando desde R
``2-4R``       capas 2 a 4 contando desde R
``M E S``      capa central (solo N impar; M sigue a L, E a D, S a F)
``x y z``      giro del cubo completo (x sigue a R, y a U, z a F)
=============  ===============================================================

Internamente un movimiento es ``Move(face, start, end, turns)``: capas
``start..end`` (1 = exterior) contadas desde ``face``, girando ``turns``
cuartos en sentido horario mirando esa cara.
"""

from __future__ import annotations

import re
import threading
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np

from .cube_geometry import (
    AXIS_OF_FACE,
    FACE_INDEX,
    FACE_NAMES,
    SIGN_OF_FACE,
    face_rotation_k,
    image_of,
    index_dtype,
    outer_face_of_layer,
    ring_stickers,
    slice_stickers,
)
from .resources import EngineError, ResourceLimitError, get_default_limits


class MoveError(EngineError, ValueError):
    """Movimiento mal escrito o no aplicable a este tamaño de cubo."""


_SUFFIX_TURNS = {"": 1, "'": 3, "2": 2, "2'": 2, "3": 3, "3'": 1}
_TURN_SUFFIX = {1: "", 2: "2", 3: "'"}
_ROTATION_FACE = {"x": "R", "y": "U", "z": "F"}
_SLICE_FACE = {"M": "L", "E": "D", "S": "F"}

_RE_UPPER = re.compile(r"^(?:(\d+)(?:-(\d+))?)?([URFDLB])(w)?(2'|3'|2|3|')?$")
_RE_LOWER = re.compile(r"^(\d+)?([urfdlb])(2'|3'|2|3|')?$")
_RE_ROT = re.compile(r"^([xyz])(2'|3'|2|3|')?$")
_RE_SLICE = re.compile(r"^([MES])(2'|3'|2|3|')?$")


@dataclass(frozen=True)
class Move:
    """Giro de las capas ``start..end`` de ``face``.

    ``alias`` solo afecta a cómo se imprime (``x``, ``M``…), no a la igualdad.
    """

    face: str
    start: int = 1
    end: int = 1
    turns: int = 1
    alias: Optional[str] = field(default=None, compare=False)

    def __post_init__(self):
        if self.face not in FACE_INDEX:
            raise MoveError(f"cara desconocida: {self.face!r}")
        if not 1 <= self.start <= self.end:
            raise MoveError(f"rango de capas no válido: {self.start}-{self.end}")
        if self.turns not in (1, 2, 3):
            raise MoveError(f"número de cuartos no válido: {self.turns}")

    # ------------------------------------------------------------ propiedades
    @property
    def width(self) -> int:
        return self.end - self.start + 1

    @property
    def is_outer(self) -> bool:
        return self.start == 1

    def inverse(self) -> "Move":
        return Move(self.face, self.start, self.end, 4 - self.turns, self.alias)

    def with_turns(self, turns: int) -> Optional["Move"]:
        turns %= 4
        if turns == 0:
            return None
        return Move(self.face, self.start, self.end, turns, self.alias)

    def validate(self, n: int) -> None:
        if self.end > n:
            raise MoveError(f"{self}: la capa {self.end} no existe en un cubo de lado {n}")

    def axis_layers(self, n: int) -> Tuple[int, List[int], int]:
        """(eje, índices de capa 0..N-1 desde el lado negativo, cuartos positivos)."""
        self.validate(n)
        f = FACE_INDEX[self.face]
        axis = AXIS_OF_FACE[f]
        if SIGN_OF_FACE[f] > 0:
            layers = [n - d for d in range(self.start, self.end + 1)]
            q = self.turns
        else:
            layers = [d - 1 for d in range(self.start, self.end + 1)]
            q = (4 - self.turns) % 4
        return axis, layers, q

    def canonical_key(self, n: int) -> Tuple[int, Tuple[int, ...], int]:
        """Clave independiente de la cara usada (``L`` ≡ ``R'`` en la capa opuesta)."""
        axis, layers, q = self.axis_layers(n)
        return axis, tuple(sorted(layers)), q

    def __str__(self) -> str:
        suffix = _TURN_SUFFIX[self.turns]
        if self.alias:
            return self.alias + suffix
        if self.start == 1 and self.end == 1:
            return self.face + suffix
        if self.start == 1 and self.end == 2:
            return self.face + "w" + suffix
        if self.start == 1:
            return f"{self.end}{self.face}w{suffix}"
        if self.start == self.end:
            return f"{self.start}{self.face}{suffix}"
        return f"{self.start}-{self.end}{self.face}{suffix}"

    def __repr__(self) -> str:
        return f"Move({str(self)!r})"


MoveLike = Union[Move, str]
MovesLike = Union[str, Iterable[MoveLike]]


def parse_move(token: str, n: int) -> Move:
    """Convierte un símbolo de notación en :class:`Move` para un cubo de lado ``n``."""
    tok = token.strip().replace("’", "'").replace("´", "'")
    if not tok:
        raise MoveError("movimiento vacío")
    m = _RE_ROT.match(tok)
    if m:
        return Move(_ROTATION_FACE[m.group(1)], 1, n, _SUFFIX_TURNS[m.group(2) or ""], alias=m.group(1))
    m = _RE_SLICE.match(tok)
    if m:
        if n % 2 == 0 or n < 3:
            raise MoveError(f"{tok}: los giros de capa central solo existen en cubos impares >= 3")
        mid = (n + 1) // 2
        return Move(_SLICE_FACE[m.group(1)], mid, mid, _SUFFIX_TURNS[m.group(2) or ""], alias=m.group(1))
    m = _RE_UPPER.match(tok)
    if m:
        a, b, face, wide, suf = m.groups()
        turns = _SUFFIX_TURNS[suf or ""]
        if b is not None:
            start, end = int(a), int(b)
        elif wide:
            start, end = 1, int(a) if a else 2
        elif a:
            start = end = int(a)
        else:
            start = end = 1
        if start < 1 or end < start:
            raise MoveError(f"{tok}: rango de capas no válido")
        mv = Move(face, start, end, turns)
        mv.validate(n)
        return mv
    m = _RE_LOWER.match(tok)
    if m:
        a, face, suf = m.groups()
        end = int(a) if a else 2
        mv = Move(face.upper(), 1, end, _SUFFIX_TURNS[suf or ""])
        mv.validate(n)
        return mv
    raise MoveError(f"movimiento no reconocido: {token!r}")


def parse_moves(moves: MovesLike, n: int, limit: Optional[int] = None) -> List[Move]:
    """Acepta texto (``"R U R' U'"``), lista de textos o lista de ``Move``."""
    limit = get_default_limits().max_moves if limit is None else limit
    if isinstance(moves, str):
        tokens: Sequence[MoveLike] = moves.replace(",", " ").split()
    elif isinstance(moves, Move):
        tokens = [moves]
    else:
        tokens = list(moves)
    if len(tokens) > limit:
        raise ResourceLimitError(f"secuencia de {len(tokens)} movimientos; límite {limit}")
    out: List[Move] = []
    for t in tokens:
        if isinstance(t, Move):
            t.validate(n)
            out.append(t)
        else:
            out.append(parse_move(str(t), n))
    return out


def format_moves(moves: Iterable[Move]) -> str:
    return " ".join(str(m) for m in moves)


def invert_moves(moves: Iterable[Move]) -> List[Move]:
    """Secuencia inversa: orden invertido y cada giro invertido."""
    return [m.inverse() for m in reversed(list(moves))]


def simplify_moves(moves: Iterable[Move], n: int) -> List[Move]:
    """Fusiona giros consecutivos sobre exactamente las mismas capas.

    ``R R`` → ``R2``, ``R R'`` → (nada), ``L 3R'``… se comparan por su clave
    canónica (eje + capas), de modo que ``L`` y ``R'`` de la capa opuesta se
    reconocen como el mismo giro. El resultado es equivalente al original.
    """
    stack: List[Tuple[Tuple[int, Tuple[int, ...]], Move, int]] = []
    for mv in moves:
        axis, layers, q = mv.canonical_key(n)
        key = (axis, layers)
        if stack and stack[-1][0] == key:
            prev_key, prev_mv, prev_q = stack.pop()
            total = (prev_q + q) % 4
            if total:
                # Conserva la cara del primer giro.
                pf = FACE_INDEX[prev_mv.face]
                turns = total if SIGN_OF_FACE[pf] > 0 else (4 - total) % 4
                stack.append((key, Move(prev_mv.face, prev_mv.start, prev_mv.end, turns, prev_mv.alias), total))
        else:
            stack.append((key, mv, q))
    return [m for _, m, _ in stack]


# ---------------------------------------------------------------------------
# Motor de aplicación
# ---------------------------------------------------------------------------

class MoveEngine:
    """Aplica movimientos sobre arrays ``(6, N, N)`` de cualquier tipo.

    * Capa suelta: permutación de sus 4·N pegatinas laterales
      (``flat[dst] = flat[src]``) en una caché LRU limitada en bytes.
    * Varias capas contiguas: bloques de tiras con slicing (sin índices).
    * Cara exterior: ``np.rot90`` con el sentido deducido del modelo geométrico.
    """

    def __init__(self, n: int, cache_bytes: int = 64 << 20):
        self.n = int(n)
        self.cache_bytes = int(cache_bytes)
        self._cache: "OrderedDict[Tuple[int,int,int], Tuple[np.ndarray, np.ndarray]]" = OrderedDict()
        self._cache_used = 0
        self._lock = threading.Lock()
        self._dtype = index_dtype(self.n)
        self._plans: Dict[Tuple[int, int], list] = {}
        self.moves_applied = 0

    def slice_permutation(self, axis: int, layer: int, q: int) -> Tuple[np.ndarray, np.ndarray]:
        """Permutación de las pegatinas laterales (4·N) de una capa.

        La cara perpendicular de una capa exterior no se incluye: se gira con
        ``np.rot90`` (ver :meth:`apply_move`). Así la caché guarda O(N) por
        entrada en lugar de O(N²) y no se satura con cubos grandes.
        """
        key = (axis, layer, q % 4)
        with self._lock:
            hit = self._cache.get(key)
            if hit is not None:
                self._cache.move_to_end(key)
                return hit
        if self.n == 1:
            src = slice_stickers(self.n, axis, layer)
        else:
            src = ring_stickers(self.n, axis, layer)
        dst = image_of(self.n, src, axis, (layer,), q)
        src = src.astype(self._dtype)
        dst = dst.astype(self._dtype)
        size = src.nbytes + dst.nbytes
        with self._lock:
            if size <= self.cache_bytes:
                self._cache[key] = (src, dst)
                self._cache_used += size
                while self._cache_used > self.cache_bytes and self._cache:
                    _, (a, b) = self._cache.popitem(last=False)
                    self._cache_used -= a.nbytes + b.nbytes
        return src, dst

    def _strip_plan(self, axis: int, q: int):
        """Describe cómo se mueven las 4 tiras laterales de una capa genérica.

        Se deduce de la permutación (modelo geométrico) de la capa 0 y vale
        para cualquier rango contiguo de capas, porque el índice de tira es
        ``l`` o ``N-1-l`` y el sentido a lo largo de la tira no depende de
        ``l``. Devuelve una lista de entradas
        ``(f, f_es_fila, f_inv, g, g_es_fila, g_inv, invertir_a_lo_largo)``.
        """
        key = (axis, q % 4)
        hit = self._plans.get(key)
        if hit is not None:
            return hit
        n = self.n
        nn = n * n
        src, dst = self.slice_permutation(axis, 0, q)
        src = src.astype(np.int64)
        dst = dst.astype(np.int64)
        plan = []
        for f in sorted(set((src // nn).tolist())):
            sel = (src // nn) == f
            s_loc = src[sel] - f * nn
            d_glob = dst[sel]
            s_r, s_c = s_loc // n, s_loc % n
            f_row = bool(np.all(s_r == s_r[0]))
            # Orden a lo largo de la tira de origen.
            along = s_c if f_row else s_r
            order = np.argsort(along)
            d_glob = d_glob[order]
            g = int(d_glob[0] // nn)
            d_loc = d_glob - g * nn
            d_r, d_c = d_loc // n, d_loc % n
            g_row = bool(np.all(d_r == d_r[0]))
            d_along = d_c if g_row else d_r
            reverse = bool(d_along[0] > d_along[-1]) if n > 1 else False
            f_idx = int(s_r[0] if f_row else s_c[0])
            g_idx = int(d_r[0] if g_row else d_c[0])
            plan.append((f, f_row, f_idx != 0, g, g_row, g_idx != 0, reverse))
        self._plans[key] = plan  # 9 entradas como máximo, de tamaño constante
        return plan

    def _apply_block(self, data: np.ndarray, axis: int, lo: int, hi: int, q: int) -> None:
        """Gira las capas ``lo..hi`` (contiguas) moviendo bloques de tiras."""
        n = self.n
        layers = np.arange(lo, hi + 1)
        blocks = []
        for f, f_row, f_inv, g, g_row, g_inv, reverse in self._strip_plan(axis, q):
            fi = (n - 1 - layers) if f_inv else layers
            block = data[f][fi, :] if f_row else data[f][:, fi].T  # (k, N), copia
            if reverse:
                block = block[:, ::-1]
            blocks.append((g, g_row, g_inv, block))
        for g, g_row, g_inv, block in blocks:
            gi = (n - 1 - layers) if g_inv else layers
            if g_row:
                data[g][gi, :] = block
            else:
                data[g][:, gi] = block.T

    def apply_move(self, data: np.ndarray, move: Move) -> None:
        axis, layers, q = move.axis_layers(self.n)
        if q == 0:
            return
        flat = data.reshape(-1)
        if not np.shares_memory(flat, data):  # pragma: no cover - defensivo
            raise ValueError("el array de estado debe ser contiguo")
        n = self.n
        if n > 1 and len(layers) > 1:
            # Giros de varias capas: bloques de tiras con slicing de numpy.
            self._apply_block(data, axis, min(layers), max(layers), q)
        else:
            for layer in layers:
                src, dst = self.slice_permutation(axis, layer, q)
                flat[dst] = flat[src]
        if n > 1:
            for layer in {layers[0], layers[-1]} & {0, n - 1}:
                f = outer_face_of_layer(n, axis, layer)
                k = face_rotation_k(f, axis, q)
                if k:
                    data[f] = np.rot90(data[f], k).copy()
        self.moves_applied += 1

    def apply_sequence(self, data: np.ndarray, moves: Iterable[Move], token=None) -> int:
        count = 0
        for i, mv in enumerate(moves):
            if token is not None and (i & 1023) == 0:
                token.check()
            self.apply_move(data, mv)
            count += 1
        return count

    def sticker_image(self, idx: np.ndarray, move: Move) -> np.ndarray:
        """Posición a la que va cada pegatina de ``idx`` tras ``move``."""
        axis, layers, q = move.axis_layers(self.n)
        return image_of(self.n, idx, axis, layers, q)

    def sequence_image(self, idx: np.ndarray, moves: Iterable[Move]) -> np.ndarray:
        out = np.asarray(idx, dtype=np.int64)
        for mv in moves:
            out = self.sticker_image(out, mv)
        return out

    def cache_info(self) -> dict:
        return {"entries": len(self._cache), "bytes": self._cache_used, "limit": self.cache_bytes}


_ENGINES: "OrderedDict[int, MoveEngine]" = OrderedDict()
_ENGINES_LOCK = threading.Lock()
_MAX_ENGINES = 8


def get_engine(n: int) -> MoveEngine:
    """Motor compartido (con caché) para cubos de lado ``n``."""
    with _ENGINES_LOCK:
        eng = _ENGINES.get(n)
        if eng is None:
            eng = MoveEngine(n)
            _ENGINES[n] = eng
            while len(_ENGINES) > _MAX_ENGINES:
                _ENGINES.popitem(last=False)
        else:
            _ENGINES.move_to_end(n)
        return eng


def apply_moves(state, moves: MovesLike, token=None) -> List[Move]:
    """Aplica movimientos a un :class:`~rubik_engine.cube_state.CubeState` en el sitio.

    Devuelve la lista de movimientos interpretados.
    """
    parsed = parse_moves(moves, state.n)
    get_engine(state.n).apply_sequence(state.data, parsed, token=token)
    return parsed


def legal_move_grammar(n: int) -> dict:
    """Descripción compacta de los movimientos legales para un cubo de lado ``n``.

    Para N grandes la lista completa tiene O(N²) elementos, así que se describe
    por reglas. :func:`enumerate_legal_moves` la genera si hace falta.
    """
    info = {
        "n": n,
        "faces": list(FACE_NAMES),
        "suffixes": ["", "'", "2"],
        "outer": [f + s for f in FACE_NAMES for s in ("", "'", "2")],
        "rotations": ["x", "x'", "x2", "y", "y'", "y2", "z", "z'", "z2"],
        "single_layer": f"kF con 2 <= k <= {n - 1}" if n > 2 else None,
        "wide": f"kFw con 2 <= k <= {n}" if n > 1 else None,
        "range": f"a-bF con 1 <= a <= b <= {n}",
        "middle_slices": ["M", "E", "S"] if n % 2 == 1 and n >= 3 else [],
        "count_single_layer_moves": 3 * 6 * n,
    }
    return info


def enumerate_legal_moves(n: int, include_wide: bool = True, include_rotations: bool = False,
                          limit: int = 100_000) -> List[str]:
    """Lista de movimientos de una capa (y opcionalmente anchos) en notación."""
    out: List[str] = []
    for face in FACE_NAMES:
        for d in range(1, n + 1):
            for t in (1, 3, 2):
                out.append(str(Move(face, d, d, t)))
                if include_wide and d >= 2:
                    out.append(str(Move(face, 1, d, t)))
                if len(out) > limit:
                    raise ResourceLimitError(f"más de {limit} movimientos; use legal_move_grammar()")
    if include_rotations:
        out += ["x", "x'", "x2", "y", "y'", "y2", "z", "z'", "z2"]
    return out
