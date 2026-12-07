# proyecto-de-algoritmos-y-visuales-de-rubik

Proyecto para algoritmos e IA de resolución de cubos Rubik en entornos cerrados.

Contiene dos componentes independientes:

| Paquete | Qué es | Dependencias |
|---|---|---|
| [`rubik_engine/`](rubik_engine) | Motor de resolución N×N×N (PROMPT 1): estado, movimientos, validación, mezclas, solucionadores, benchmark, CLI y protocolo JSON | `numpy` |
| [`rubik_lab/`](rubik_lab) | Laboratorio visual de experimentación (PROMPT 2) que usa el motor solo a través de su interfaz pública | `numpy`, `PySide6` |

* Plan técnico del motor: [`docs/PLAN_TECNICO.md`](docs/PLAN_TECNICO.md)
* Interfaz pública del motor (Python, CLI y JSON): [`docs/API.md`](docs/API.md)
* Arquitectura y uso del laboratorio: [`docs/LABORATORIO.md`](docs/LABORATORIO.md)
* Protocolo para agentes de IA: [`docs/LAB_PROTOCOL.md`](docs/LAB_PROTOCOL.md)

## Instalación

Requiere Python ≥ 3.10.

```bash
python -m venv .venv && source .venv/bin/activate     # opcional
pip install -r requirements.txt                       # numpy, PySide6, pytest
# o solo el motor:
pip install numpy
# o como paquete (añade los comandos rubik-engine, rubik-lab y rubik-lab-gui):
pip install -e ".[gui,test]"
```

En Linux, PySide6 necesita algunas bibliotecas del sistema. Si al abrir la
interfaz aparece `libEGL.so.1: cannot open shared object file` o un error
parecido, instálelas (Debian/Ubuntu):

```bash
sudo apt-get install libegl1 libxkbcommon0 libfontconfig1 libdbus-1-3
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
  | ≥ 4 | por etapas con 3-ciclos puros (paridad de wings → centros → esquinas → wings → aristas centrales) | 4×4 ≈ 300 giros (0,2 s), 10×10 ≈ 2 700 (0,6 s), 30×30 ≈ 29 000 (7–8 s) |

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

## Laboratorio visual (`rubik_lab`)

```bash
python -m rubik_lab                     # abre la interfaz gráfica
```

En la interfaz:

1. **Cubo:** elija N (ejemplos de 2 a 1000, o cualquier valor) y vea la
   estimación de memoria. Para cubos grandes se pide confirmación; si no
   caben en el presupuesto, no se crean.
2. **Mezcla:** longitud, semilla, tipo (WCA, caras exteriores o capas) y
   «Repetir última mezcla». La secuencia queda oculta a los participantes y
   solo se muestra en el registro si se pide.
3. **Prueba:** resolución real con un solucionador del motor, modo de
   referencia (validación del motor, que nunca cuenta como resolución),
   agente aleatorio integrado, agente externo (programa local) o agente TCP
   local. Se pueden fijar tiempo límite y número máximo de movimientos.
4. **Control:** iniciar, pausar, reanudar, detener, reiniciar y paso a paso
   (un movimiento por paso), más modo rendimiento, animaciones y velocidad.
5. **Estadísticas y resultados:** panel en vivo y pestaña con resultados
   anteriores, que se pueden agrupar por condición para comparar.

Sin interfaz gráfica (la misma lógica):

```bash
python -m rubik_lab plan 1000
python -m rubik_lab run -n 3 --seed 7 -p solver:reference
python -m rubik_lab run -n 4 -p "subprocess:python examples/agents/engine_solver_agent.py"
python -m rubik_lab run -n 3 -p tcp:8765 &  python examples/agents/tcp_client_agent.py --port 8765
python -m rubik_lab compare -n 3 --seed 1 -p solver:reference -p solver:kociemba -p agent:random:200 -p reference
python -m rubik_lab results --compare
```

Los resultados se guardan en `~/.local/share/rubik_lab/results.jsonl`
(variable `RUBIK_LAB_RESULTS`).

**Agentes de IA.** Un agente es cualquier programa que hable JSON por líneas:
pide el estado, consulta los movimientos legales y envía movimientos. Nunca
recibe la mezcla ni la solución, y el laboratorio comprueba el resultado por
su cuenta. Hay ejemplos en [`examples/agents/`](examples/agents) y la
especificación está en [`docs/LAB_PROTOCOL.md`](docs/LAB_PROTOCOL.md).

**Visualización.** Usa un renderizador 3D por software (QPainter) en lugar de
OpenGL: funciona sin GPU, se puede probar sin pantalla y, con niveles de
detalle, su coste no depende de N. Muestra pegatinas con animación de giros
hasta N=16, pegatinas sin animación hasta N=24 y texturas muestreadas a
partir de ahí (un cubo de 1000 se dibuja en ~7 ms). También hay una vista de
red 2D. Detalles y limitaciones en [`docs/LABORATORIO.md`](docs/LABORATORIO.md).

## Pruebas

```bash
python -m pytest            # todas las pruebas
python -m pytest tests/engine -q
python -m pytest tests/lab -q     # laboratorio (usa QT_QPA_PLATFORM=offscreen automáticamente)
```
