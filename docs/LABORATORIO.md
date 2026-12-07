# Laboratorio visual de cubos Rubik e IA (`rubik_lab`)

Aplicación de escritorio en Python + PySide6 para generar cubos N×N×N,
mezclarlos de forma reproducible y enfrentar a solucionadores y agentes de IA
locales en igualdad de condiciones. El laboratorio mide y comprueba los
resultados por su cuenta.

## Arquitectura

```
rubik_lab/
├── core/            genérico, sin Qt y sin Rubik: sirve para otros entornos
│   ├── environment.py   Environment (estado autoritativo, pasos atómicos, eventos)
│   ├── control.py       ExecutionControl / TrialRunner (iniciar, pausar, paso, detener)
│   ├── participant.py   Participant, ParticipantContext, ControlledToken
│   ├── metrics.py       TrialMetrics (movimientos, tiempos, memoria, estado)
│   └── results.py       ResultsStore (JSONL) y compare() por condición
├── rubik/           el entorno «cubo Rubik», construido sobre rubik_engine
│   ├── environment.py   RubikEnvironment (mezcla privada, observación, muestreo LOD)
│   ├── generator.py     plan de memoria y riesgo, ScrambleConfig, estimaciones
│   └── participants.py  SolverParticipant, EngineReferenceParticipant
├── agents/          comunicación con IA
│   ├── gateway.py       AgentGateway: única puerta al entorno, protocolo JSON
│   └── participants.py  RandomAgent, PolicyAgent, SubprocessAgent, TcpAgent
├── render/          motor visual (sin lógica de prueba)
│   ├── camera.py        cámara, geometría de pegatinas, política de detalle
│   └── painter.py       renderizador QPainter (pegatinas, texturas, red 2D)
├── gui/             interfaz (solo orquesta)
│   ├── cube_view.py     visor: cámara, animación de giros, LOD, modo rendimiento
│   ├── main_window.py   ventana: paneles, controles, estadísticas, resultados
│   └── app.py           arranque
├── lab.py           Laboratory / Trial: fachada sin Qt (la usan la GUI, la CLI y las pruebas)
└── cli.py           línea de comandos sin interfaz gráfica
```

Separación de responsabilidades:

* **Motor de resolución:** `rubik_engine`, un paquete independiente. El
  laboratorio lo usa solo a través de su interfaz pública (`Cube`,
  `CubeState`, `parse_moves`, `run_solver`, `get_solver`…). **No contiene
  ningún solucionador propio.**
* **Motor visual:** `render/` + `gui/cube_view.py`. Tiene su propia copia
  del estado para dibujarlo. Reproduce los eventos del entorno y nunca
  modifica el estado real.
* **Lógica de prueba:** `lab.py` + `core/`. El estado autoritativo vive en el
  entorno; la mezcla se guarda en privado; los estados finales y la
  verificación los calcula el laboratorio.
* **Comunicación con IA:** `agents/`. Toda acción de un participante pasa por
  `AgentGateway`, que aplica la pausa, el paso a paso, los límites y la
  validación atómica de lotes.

Para otro entorno (otro puzle u otro juego) basta con implementar
`core.environment.Environment`. El método `_apply` debe ser atómico y lanzar
`ValueError` si una acción no es válida. La pasarela, el control, las
métricas, los resultados y los agentes externos funcionan sin cambios.

## Flujo de una prueba

1. **Crear:** `Laboratory.plan(n)` estima la memoria. Si el riesgo es
   «advertencia» o «peligro» hace falta confirmarlo; si es «imposible» no se
   crea el cubo.
2. **Mezclar:** `ScrambleConfig(longitud, semilla, tipo)`. La secuencia se
   guarda en el registro privado del laboratorio. En la interfaz solo se
   muestra si se marca «Mostrar la secuencia».
3. **Iniciar:** se crea un `Trial`, un hilo con `ExecutionControl`,
   `TrialMetrics` y `AgentGateway`.
4. **El participante actúa:** pide el estado, calcula y envía movimientos,
   siempre por la pasarela.
5. **Comprobar:** al terminar, el laboratorio llama a `env.is_solved()` sobre
   su propio estado y fija el resultado:

   | Resultado | Significado |
   |---|---|
   | `solved` | resuelto |
   | `unsolved` | no resuelto |
   | `timeout` | se agotó el tiempo |
   | `limit` | se alcanzó el límite de movimientos |
   | `stopped` | detenido por el usuario |
   | `error` | error del participante |
   | `engine_ok` / `engine_failed` | modo de referencia |

6. **Registrar:** el resultado se añade a `results.jsonl`, con la clave de
   condición (entorno, N, semilla, longitud, tipo, límites) para comparar.

### Modalidades

| Modalidad | Participante | Notas |
|---|---|---|
| Resolución real | `SolverParticipant(nombre)` | Recibe el estado por la pasarela, llama a `rubik_engine.run_solver` y aplica los movimientos. No recibe la mezcla ni la semilla. |
| Modo de referencia | `EngineReferenceParticipant` | Aplica la inversa de la mezcla para **validar el motor de movimientos**. Se registra como `engine_ok`, con `is_solver_result = False`, y no cuenta como resolución en las comparaciones. |
| Agente integrado | `RandomAgent`, `PolicyAgent` | Línea base y envoltorio para políticas en Python. |
| Agente externo | `SubprocessAgent`, `TcpAgent` | Cualquier lenguaje. Protocolo JSON por líneas: [`LAB_PROTOCOL.md`](LAB_PROTOCOL.md). |

### Comparaciones justas

`Laboratory.compare(participantes, n, ScrambleConfig(...))` fija una semilla
(si no se da una, la elige al azar y la registra). Crea el cubo una vez y,
antes de cada participante, restablece el **mismo** estado inicial. Los
límites son los mismos para todos. `core.results.compare()` agrupa por
condición y participante. Solo cuenta como éxito un resultado `solved`
**verificado por el laboratorio**.

## Motor visual

**Decisión: QPainter (software) en lugar de OpenGL.** Las razones:

* funciona en cualquier equipo sin drivers de GPU, incluso en máquinas
  virtuales o escritorio remoto;
* se puede probar sin pantalla (`QT_QPA_PLATFORM=offscreen`). En el entorno
  donde se desarrolló no se podía crear un contexto OpenGL sin pantalla, así
  que un backend OpenGL no se habría podido verificar;
* gracias al nivel de detalle, el coste por fotograma depende de la
  resolución de pantalla y no de N.

La interfaz `CubeRendererBase` permite añadir un backend OpenGL sin tocar la
interfaz gráfica.

Niveles de detalle (`DetailPolicy`):

| N | Modo | Animación de giros |
|---|---|---|
| ≤ 16 | pegatinas (un polígono por pegatina) | sí (algoritmo del pintor sobre los 3 bloques del giro) |
| 17–24 | pegatinas | no |
| > 24 | texturas por cara (≤ 256×256, proyección `quadToQuad`) | no |
| cualquiera | red 2D (opcional) | no |

Con N > 256 la textura **muestrea** 256 filas y columnas, siempre incluidas
la primera y la última. Es un nivel de detalle: una capa interna suelta puede
no verse en la imagen, aunque el estado real sí cambió.

Tiempos de dibujo medidos (800×600, un núcleo, sin GPU):

| Modo | ms/fotograma |
|---|---|
| pegatinas N=3 | 2,2 |
| pegatinas N=3 con animación | 2,7 |
| pegatinas N=10 | 6,1 |
| pegatinas N=24 | 21,7 |
| texturas N=1000 | 7,0 |
| red 2D N=100 | 1,7 |

**Modo rendimiento:** sin animaciones ni pausas entre giros, texturas en
lugar de pegatinas y refresco del visor a 1 Hz. La prueba avanza a la
velocidad del participante y el panel sigue mostrando el progreso y los
recursos.

## Cubos grandes y memoria

* El estado ocupa 6·N² bytes (N=1000: 6 MB; N=10 000: 600 MB).
* El plan (`plan_cube`) suma el estado, la memoria de trabajo del motor y las
  texturas del visor, y lo compara con el presupuesto (por defecto, el 50 %
  de la memoria disponible). El panel muestra la estimación en vivo.
* Generar y mezclar se hacen en un hilo, con progreso y botón «Cancelar».
  La mezcla se aplica en bloques de 256 giros.
* Mezclas medidas con la longitud recomendada (2000 giros, tipo WCA):
  N=1000 ≈ 4 s; N=2000 ≈ 17 s. La interfaz muestra una estimación antes de
  empezar.
* **Limitación:** resolver cubos muy grandes con el solucionador del motor
  es lento (≈ 32·N² movimientos y tiempo ≈ O(N³–N⁴); N=30 ≈ 7–8 s). Para N
  de cientos conviene fijar un tiempo límite: la prueba se cancela y queda
  como `timeout`.

## Controles

| Botón | Efecto |
|---|---|
| Iniciar | lanza la prueba en segundo plano |
| Pausar / Reanudar | la pasarela bloquea el siguiente movimiento; el tiempo en pausa no cuenta como tiempo activo |
| Paso | inicia en pausa o avanza **exactamente un** movimiento |
| Detener | cancela el cálculo (token) o mata el proceso externo |
| Reiniciar | vuelve al estado mezclado inicial (misma condición) |

## Estadísticas

El panel muestra: participante, estado, N, movimientos, movimientos
inválidos, tiempo transcurrido y activo, movimientos/s, tiempo de cálculo
del solucionador, «resuelto (comprobado)», memoria del estado, memoria del
proceso (RSS y pico) y tiempo de CPU. La pestaña «Resultados anteriores» lee
`results.jsonl` y puede agrupar por condición.

## Pruebas por fase

| Fase | Pruebas (`tests/lab/`) |
|---|---|
| 1. Interfaz y generación 2×2 y 3×3 | `test_rubik_env.py::test_generate_solved_cube`, `test_render_gui.py::test_gui_full_flow` |
| 2. Movimientos y mezclas | `test_scramble_*`, `test_repeat_last_scramble`, `test_reset_returns_to_scrambled_state`, `test_turn_animation_at_90_equals_turned_state` |
| 3. Integración del solucionador | `test_trials.py::test_solver_trial_verified_by_lab`, `test_solver_receives_state_not_scramble`, `test_reference_mode_is_not_a_solve` |
| 4. Dimensiones grandes y memoria | `test_plan_*`, `test_large_cube_environment_and_sampling`, `test_render_colors_match_state[texture-1000]`, `test_gui_large_cube_performance_mode` |
| 5. Comunicación con IA | `test_gateway_*`, `test_scramble_is_never_exposed`, `test_subprocess_*`, `test_tcp_*` |
| 6. Estadísticas y comparaciones | `test_core.py::test_results_*`, `test_compare_same_conditions`, `test_metrics_snapshot_and_rates` |
| Control de ejecución | `test_core.py` (pausa, paso, detener), `test_trials.py::test_pause_resume_step_stop`, `test_gui_step_and_controls` |

## Limitaciones conocidas

* El renderizador es por software. Con N entre 17 y 24 se dibujan hasta 3456
  polígonos por fotograma (~22 ms), sin animación.
* Con N > 256 el visor muestra una versión muestreada del cubo; el estado
  completo se usa siempre para las pruebas.
* El agente aleatorio es solo una línea base: no resuelve salvo por azar.
* El protocolo TCP no cifra el tráfico; por eso solo escucha en `127.0.0.1`.
* La comparación entre participantes mide tiempo de pared en la misma
  máquina. Otros procesos pueden afectar a los tiempos.
