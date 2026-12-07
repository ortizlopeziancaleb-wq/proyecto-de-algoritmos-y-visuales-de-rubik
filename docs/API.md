# Interfaz pública del motor `rubik_engine`

Hay tres formas de usar el motor, que llegan a la misma implementación: la
API de Python, la línea de comandos y el protocolo JSON por líneas.

## 1. Convenciones

* **Caras**: `U R F D L B` (arriba, derecha, frente, abajo, izquierda, atrás).
* **Estado**: cadena de 6·N² letras en el orden `U R F D L B`. Cada cara se
  recorre por filas, vista desde fuera:
  * U: fila 0 junto a B, columna 0 junto a L.
  * R: fila 0 junto a U, columna 0 junto a F.
  * F: fila 0 junto a U, columna 0 junto a L.
  * D: fila 0 junto a F, columna 0 junto a L.
  * L: fila 0 junto a U, columna 0 junto a B.
  * B: fila 0 junto a U, columna 0 junto a R.

  La letra de un color es la de la cara a la que pertenece en el estado
  resuelto estándar. Para N=3 coincide con el formato de Kociemba
  (`UUUUUUUUURRRRRRRRRFFFFFFFFFDDDDDDDDDLLLLLLLLLBBBBBBBBB`).
* **Resuelto**: las seis caras uniformes, en cualquier orientación global.
* **Notación**: `R U' F2`, `Rw`/`r` (2 capas), `3Rw`/`3r` (3 capas),
  `3R` (solo la capa 3), `2-4R` (capas 2 a 4), `M E S` (solo N impar),
  `x y z` (giro del cubo completo). `R2'` = `R2`.

## 2. API Python

```python
from rubik_engine import Cube, CubeState, RubikEngine, get_solver, run_solver

cube = Cube(5)                     # comprueba memoria antes de reservar
sc = cube.scramble(seed=42)        # la mezcla queda guardada solo para el modo de referencia
cube.apply("Rw U2 3F'")
cube.is_solved()                   # -> False
cube.get_state()                   # {"n": 5, "facelets": "..."}
cube.validate()                    # informe de resolubilidad
cube.legal_moves()                 # gramática de movimientos legales
res = cube.solve()                 # modo real: el solucionador solo ve una copia del estado
res.verified, res.move_count, res.stages
cube.solve(apply=True)             # aplica la solución si está verificada
cube.reference_check()             # modo de referencia (no es una resolución)
cube.statistics()
```

Nivel bajo:

```python
st = CubeState.from_facelets(3, "...54 letras...")
st.apply("R U R' U'")
from rubik_engine import validate_state, verify_solution
validate_state(st).valid
result = run_solver(get_solver("kociemba"), st)      # copia + verificación
verify_solution(st, result.moves).solved
```

### Añadir un solucionador

```python
from rubik_engine import Solver, SolveResult, register_solver, parse_moves

class MiSolver(Solver):
    name = "mi-solver"
    min_n, max_n = 3, 3
    limitations = "Describa honestamente qué no hace."

    def solve(self, state, context):      # state: CubeState (copia); context: token, límites, progreso
        context.check()                   # cancelación / plazo
        moves = parse_moves("R U", state.n)
        return SolveResult(self.name, state.n, moves)

register_solver("mi-solver", MiSolver)
```

`run_solver` verifica siempre la secuencia devuelta: `result.verified` solo es
`True` si deja el cubo resuelto.

### Recursos y cancelación

```python
from rubik_engine import ResourceLimits, set_default_limits, CancellationToken, SolveContext
set_default_limits(ResourceLimits(max_memory_bytes=512 * 2**20, max_moves=10**6))
token = CancellationToken(time_limit_s=5.0)     # o token.cancel() desde otro hilo
run_solver(get_solver("reference"), st, SolveContext(token=token))
```

## 3. Línea de comandos

```
python -m rubik_engine demo [--sizes 2 3 4 5]
python -m rubik_engine solve --n 3 --state <facelets> [--json]
python -m rubik_engine solve --n 6 --random --seed 1
python -m rubik_engine real --n 4 --seed 3 --json            # modo real
python -m rubik_engine reference --n 50 --seed 3             # modo de referencia
python -m rubik_engine scramble --n 4 --seed 7 --kind wca|outer|layers
python -m rubik_engine apply --n 3 --moves "R U R' U'"
python -m rubik_engine validate --n 3 --state <facelets>
python -m rubik_engine estimate --n 1000
python -m rubik_engine solvers
python -m rubik_engine benchmark --sizes 2 3 4 5 6 --trials 3 --modes real reference \
        --timeout 60 --memory-limit-mb 2048 --out res.json --csv res.csv
python -m rubik_engine serve                                 # protocolo JSON
```

Códigos de salida: 0 = correcto, 1 = solución no verificada o prueba fallida,
2 = error o estado no válido.

## 4. Protocolo JSON por líneas (`serve`)

Una petición JSON por línea en stdin y una respuesta por línea en stdout. Si
la petición trae `"id"`, la respuesta lo devuelve.

Respuesta: `{"ok": true, "result": ...}` o
`{"ok": false, "error": {"type": "...", "message": "..."}}`.

| `cmd` | Parámetros | Resultado |
|---|---|---|
| `version` | — | versión del motor y del protocolo |
| `help` | — | lista de comandos |
| `estimate` | `n` | memoria estimada y si cabe |
| `create` | `n`, `cube_id?` | `{cube_id, n}` |
| `delete` / `list` | `cube_id` / — | — |
| `dimensions` | `cube_id` | `{n}` |
| `get_state` | `cube_id`, `format?` (`facelets`\|`faces`) | estado |
| `set_state` | `cube_id`, `state` (facelets o dict) | informe de validación |
| `legal_moves` | `cube_id`, `enumerate?`, `include_wide?`, `limit?` | gramática (+ lista) |
| `apply` | `cube_id`, `moves` (texto o lista) | `{applied, solved}`; atómico: si un giro no es válido no se aplica ninguno |
| `is_solved` | `cube_id` | `{solved}` |
| `validate` | `cube_id` | informe de resolubilidad |
| `scramble` | `cube_id`, `length?`, `seed?`, `kind?`, `reveal?` | `{length, kind}`; la secuencia y la semilla solo se devuelven con `reveal` o `serve --expose-scramble` |
| `reference_check` | `cube_id` | modo de referencia (`is_solver_result: false`) |
| `solve` | `cube_id`, `solver?`, `apply?`, `time_limit_s?`, `options?`, `include_moves?` | `SolveResult` verificado |
| `verify` | `cube_id`, `moves` | `{solved, ...}` sin modificar el cubo |
| `stats` | `cube_id?` | estadísticas |
| `solvers` | — | solucionadores con sus limitaciones |
| `invert` | `n`, `moves` | secuencia inversa |
| `quit` | — | cierra el servidor |

Ejemplo:

```
$ printf '%s\n' '{"id":1,"cmd":"create","n":3}' \
    '{"id":2,"cmd":"scramble","cube_id":"cube-1","seed":5}' \
    '{"id":3,"cmd":"solve","cube_id":"cube-1","apply":true}' | python -m rubik_engine serve
{"ok": true, "result": {"cube_id": "cube-1", "n": 3}, "id": 1}
{"ok": true, "result": {"length": 25, "kind": "wca"}, "id": 2}
{"ok": true, "result": {"solver": "reference/kociemba", "move_count": 20, "verified": true, "moves": "...", ...}, "id": 3}
```

## 5. Solucionadores incluidos

| Nombre | N | Garantía | Limitaciones |
|---|---|---|---|
| `reference` | ≥ 1 | delega por tamaño | las de cada estrategia |
| `optimal-2x2` | 2 | óptimo HTM (≤ 11) | tabla de 3,5 MB, se calcula una vez (~2 s) y queda en caché |
| `kociemba` | 3 | casi óptimo (19–23) | no garantiza el óptimo; tablas de ~25 MB en caché |
| `staged-commutator` | ≥ 2 | correcto para todo estado válido | soluciones largas (≈ 300 giros en 4×4, ≈ 520 en 5×5, ≈ 32·N²); tiempo ≈ O(N³–N⁴) |

Las tablas se guardan en `~/.cache/rubik_engine` (variable
`RUBIK_ENGINE_CACHE`; cadena vacía = sin caché en disco).
