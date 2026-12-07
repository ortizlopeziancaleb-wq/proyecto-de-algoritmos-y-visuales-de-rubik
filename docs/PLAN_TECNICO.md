# Plan técnico — Motor de resolución de cubos Rubik N×N×N

Este documento recoge el análisis de arquitectura previo a la implementación
(PROMPT 1). El laboratorio visual (PROMPT 2) se construye después, como
paquete independiente que consume la interfaz pública del motor.

## 1. Principios

1. **Exactitud matemática primero.** Toda la mecánica se deriva de un único
   modelo geométrico 3D (coordenadas de cada pegatina y su normal). No hay
   tablas de movimientos escritas a mano que puedan contener errores.
2. **Verificación en tiempo de ejecución.** Los operadores que usan los
   solucionadores (conmutadores) se miden sobre un cubo etiquetado antes de
   usarse: se comprueba que mueven exactamente las piezas esperadas.
   Toda solución se valida aplicándola a una copia del estado original.
3. **Nada simulado.** Un cubo solo se declara resuelto si la secuencia
   devuelta por el solucionador, aplicada al estado mezclado, deja las seis
   caras uniformes. El modo de referencia (inversión de la mezcla) se
   etiqueta explícitamente como validación del motor, nunca como resolución.
4. **Recursos acotados.** Toda asignación grande pasa por una comprobación de
   memoria configurable; las operaciones largas aceptan un token de
   cancelación con plazo límite.

## 2. Representación del estado (`cube_state.py`)

* Array `numpy.uint8` de forma `(6, N, N)`: 6·N² bytes (N=1000 → 6 MB).
* Orden de caras `U R F D L B` (el de Kociemba); cada cara se mira desde
  fuera con la orientación estándar de la red desplegada.
* Colores `0..5`; el color `k` es el de la cara `k` en el estado resuelto.
  Formato de texto: cadena de 6·N² letras `URFDLB`, fila por fila.
* "Resuelto" = las seis caras uniformes (cualquier orientación global).

## 3. Geometría y movimientos (`cube_geometry.py`, `cube_moves.py`)

* Coordenadas enteras centradas: un cubito ocupa posiciones
  `-(N-1), -(N-3), …, N-1` en cada eje. Cada pegatina = (posición, normal).
* Un giro de capa es una rotación de 90° de las pegatinas cuya coordenada en
  el eje coincide con la capa. Todo se deriva de ese modelo geométrico:
  * capa suelta: permutación `(origen → destino)` de las 4N pegatinas
    laterales, en una caché LRU limitada en bytes. Se aplica con
    `flat[dst] = flat[src]`, en O(N);
  * varias capas contiguas (giros anchos, rotaciones): se mueven bloques de
    tiras con slicing de numpy, siguiendo un plan deducido de la permutación
    geométrica de la capa 0. Cuesta O(k·N) y no reserva índices;
  * cara exterior: `np.rot90`. El sentido se deduce del modelo geométrico y
    no depende de N.

  Las pruebas comparan este camino rápido con el modelo geométrico puro y
  con un modelo físico independiente. Coste medido con N=1000:
  ~1 ms por giro de capa o exterior y ~2 ms por giro ancho de hasta 500 capas.
* Notación (WCA/SiGN): `R U' F2`, `Rw`, `3Rw`, `r`, `3R` (solo la capa 3),
  `2-3R` (rango), `M E S` (N impar), `x y z` (cubo completo).
* Representación interna: `Move(face, start, end, turns)`.

## 4. Modelo de piezas (`cube_pieces.py`)

Las pegatinas se agrupan por cubito a partir de la geometría:

* 8 esquinas (orden y orientación de Kociemba).
* Aristas centrales ("midges", N impar): 12, con orientación.
* Aristas "wing": órbitas de 24 piezas `{k, N-1-k}`; la orientación de cada
  ranura se propaga por movimientos (una wing no puede voltearse in situ).
* Centros: órbitas de 24 pegatinas (x-centers, t-centers, oblicuos) y, para N
  impar, 6 centros fijos que definen el esquema de colores.

## 5. Validación (`cube_validator.py`)

Comprobación necesaria y suficiente de resolubilidad para cualquier N:
recuento de colores, esquema de colores coherente, esquinas válidas con suma
de orientación ≡ 0 (mod 3); para N impar, aristas centrales válidas, suma de
volteos par y paridad de esquinas = paridad de aristas centrales; cada órbita
de wings es una permutación de sus 24 piezas; cada órbita de centros contiene
4 piezas de cada color.

## 6. Solucionadores (`solver_interface.py`, `solver_basic.py`, …)

Interfaz común `Solver.solve(state, context) -> SolveResult` (el solucionador
solo recibe una **copia del estado**, nunca la mezcla ni la semilla) y un
registro de solucionadores para añadir algoritmos sin tocar la arquitectura.

| Tamaño | Estrategia de referencia | Garantías |
|---|---|---|
| 1 | trivial | — |
| 2 | Tabla completa de distancias (3 674 160 estados, BFS vectorizado) con DBL fija | óptimo en HTM (≤ 11) |
| 3 | Kociemba en dos fases (tablas de movimiento y de poda con numpy, búsqueda IDA*) | casi óptimo (~20–23) |
| ≥ 4 | Solucionador por etapas con conmutadores puros | correcto para todo estado válido; soluciones largas |

Etapas del solucionador N×N (`solver_staged.py`):

1. Esquema de colores (centros fijos si N es impar; esquina DBL si es par).
2. Corrección de paridad de cada órbita de wings (un giro de capa interna).
3. **Agrupación de centros**: 3-ciclos puros `[X, U·Y·U']` por órbita.
4. Esquinas: solucionador óptimo del 2×2 (solo giros exteriores, que no
   deshacen los centros agrupados).
5. **Aristas (wings)**: 3-ciclos puros `[capa, U R U']`.
6. **Aristas centrales** (N impar): 3-ciclos puros `[M, U R U']` con volteos.

Los 3-ciclos de cualquier trío de ranuras se obtienen conjugando el ciclo base
con movimientos de preparación hallados por BFS sobre tríos de ranuras.
La arquitectura de etapas (`solver_stages.py`) admite añadir más adelante un
método de reducción clásico (emparejamiento + 3×3 + algoritmos de paridad).

## 7. Modos de evaluación (`evaluation.py`)

* **Referencia**: guarda la mezcla, aplica su inversa, compara con el original.
* **Real**: el solucionador recibe solo el estado; se verifica la solución.

## 8. Benchmark (`benchmark.py`)

Cada prueba en un subproceso con tiempo límite duro y, opcionalmente, límite
de memoria: dimensión, algoritmo, movimientos, tiempos, memoria (tracemalloc
+ RSS máximo), validación y errores. Salida en tabla, JSON y CSV.

## 9. Interoperabilidad (`api.py`, `main.py`)

* API Python: `Cube`, `RubikEngine`.
* CLI: `python -m rubik_engine {demo,solve,scramble,apply,validate,…}`.
* Protocolo JSON por líneas (`serve`) para otros programas y agentes de IA.

## 10. Recursos y seguridad (`resources.py`)

`ResourceLimits` (memoria, movimientos, tiempo), comprobación previa de
memoria antes de crear estados, caché de permutaciones acotada,
`CancellationToken` con plazo, subprocesos con tiempo límite en el benchmark.

## 11. Pruebas (`tests/`)

pytest: movimientos frente a una implementación geométrica independiente,
identidades conocidas del 3×3, inversas, secuencias, mezclas, recuperación,
validación, solucionadores en varios tamaños, errores y límites.
