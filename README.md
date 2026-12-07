# proyecto-de-algoritmos-y-visuales-de-rubik

Proyecto para algoritmos e IA de resolución de cubos Rubik en entornos cerrados.

Contiene dos componentes independientes:

| Paquete | Qué es | Dependencias |
|---|---|---|
| [`rubik_engine/`](rubik_engine) | Motor de resolución N×N×N (PROMPT 1): estado, movimientos, validación, mezclas, solucionadores, benchmark, CLI y protocolo JSON | `numpy` |
| `rubik_lab/` | Laboratorio visual de experimentación (PROMPT 2) que usa el motor solo a través de su interfaz pública | `numpy`, `PySide6` |

* Plan técnico del motor: [`docs/PLAN_TECNICO.md`](docs/PLAN_TECNICO.md)
* Interfaz pública del motor (Python, CLI y JSON): [`docs/API.md`](docs/API.md)

## Instalación

Requiere Python ≥ 3.10.

```bash
python -m venv .venv && source .venv/bin/activate     # opcional
pip install -r requirements.txt                       # numpy, PySide6, pytest
# o solo el motor:
pip install numpy
```

## Motor de resolución (`rubik_engine`)

### Uso rápido

```bash
python -m rubik_engine demo                              # 2x2, 3x3, 4x4, 5x5: modo de referencia + modo real
python -m rubik_engine solve --n 3 --random --seed 7     # mezcla oculta al solucionador
python -m rubik_engine solve --n 3 --state UUFUUFUUFRRRRRRRRRFFDFFDFFDDDBDDBDDBLLLLLLLLLUBBUBBUBB
python -m rubik_engine reference --n 100 --seed 1        # valida el motor invirtiendo la mezcla
python -m rubik_engine benchmark --sizes 2 3 4 5 6 --trials 3 --timeout 60
python -m rubik_engine solvers                           # solucionadores y sus limitaciones
```

```python
from rubik_engine import Cube

cube = Cube(4)
cube.scramble(seed=1)
result = cube.solve()           # el solucionador solo recibe el estado actual
print(result.verified, result.move_count)
```

### Qué hace (y qué no)

* **Estado**: array `uint8 (6, N, N)`, 6·N² bytes. Un 1000×1000×1000 ocupa 6 MB.
  No hay un N máximo fijo: el límite lo pone la memoria configurada.
* **Movimientos**: los 6 giros de cara, capas internas, varias capas, giros de
  cubo completo y capas centrales, con inversa. Todos se derivan de un único
  modelo geométrico 3D y se comprueban en las pruebas contra un modelo físico
  escrito de forma independiente. Un giro de capa interna cuesta O(N); con
  N=1000, ~1 ms por giro de capa y ~2 ms por giro ancho.
* **Validación**: condiciones necesarias y suficientes de resolubilidad para
  cualquier N (esquinas, aristas centrales, wings, centros, paridades).
* **Solucionadores** (todas las soluciones se verifican aplicándolas):

  | N | Estrategia | Resultado medido |
  |---|---|---|
  | 2 | tabla completa de distancias | óptimo HTM, ≤ 11 giros |
  | 3 | Kociemba en dos fases | 19–22 giros en ~0,1–2 s |
  | ≥ 4 | por etapas con 3-ciclos puros (paridad de wings → centros → esquinas → wings → aristas centrales) | 4×4 ≈ 300 giros (0,2 s), 10×10 ≈ 2 700 (0,6 s), 30×30 ≈ 29 000 (7 s) |

  **Limitaciones**: el solucionador N×N no busca soluciones cortas y no es el
  método de reducción clásico; su tiempo crece ≈ O(N³–N⁴), así que con N
  muy grandes (cientos) una resolución tarda demasiado: se acota con plazos y
  cancelación. Kociemba no garantiza la solución óptima.
* **Modo de referencia** (inversión de la mezcla) = validación del motor; nunca
  se presenta como resolución. **Modo real**: el solucionador recibe solo una
  copia del estado, sin la mezcla ni la semilla.
* **Seguridad**: comprobación de memoria antes de crear estados, caché de
  permutaciones acotada, límite de movimientos, tokens de cancelación con
  plazo y benchmark en subprocesos con tiempo límite duro.

### Pruebas

```bash
python -m pytest            # todas las pruebas
python -m pytest tests/engine -q
```
