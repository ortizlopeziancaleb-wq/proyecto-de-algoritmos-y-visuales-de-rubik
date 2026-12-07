# Protocolo de agentes del laboratorio (`rubik-lab-agent`, versión 1)

Interfaz local con la que un agente de IA (o cualquier programa) participa en
una prueba. No usa servicios externos ni de pago: todo ocurre en el equipo.

## Principios

* **El laboratorio es la autoridad.** Guarda el estado real del cubo, aplica
  los movimientos y decide por su cuenta si el cubo quedó resuelto. Lo que
  el agente declare no cambia el resultado registrado.
* **Información oculta.** El agente nunca recibe la mezcla, su semilla ni la
  solución. No hay ningún comando que las devuelva (está probado en
  `tests/lab/test_rubik_env.py::test_scramble_is_never_exposed`).
* **Lotes atómicos.** Si un lote tiene un movimiento no válido, no se aplica
  ninguno. El intento cuenta como movimiento inválido.
* **Control externo.** Pausa, paso a paso, detención, límite de tiempo y
  límite de movimientos se aplican en la pasarela. El agente no puede
  saltárselos.

## Transporte

JSON por líneas (UTF-8): un objeto por línea en cada sentido. El agente envía
**peticiones** y el laboratorio responde con exactamente una **respuesta**
por petición, en orden.

| Modalidad | Cómo se conecta | Ejemplo |
|---|---|---|
| Programa local | El laboratorio lanza el programa. El agente **escribe peticiones en su stdout** y **lee respuestas en su stdin**. Lo que escriba en stderr aparece en el registro. | `examples/agents/random_agent.py` |
| TCP local | El laboratorio escucha **solo en `127.0.0.1`** y el agente se conecta. Se puede exigir un `token` en el primer mensaje. | `examples/agents/tcp_client_agent.py` |
| En proceso (Python) | Subclase de `rubik_lab.core.participant.Participant` que llama a los métodos de `AgentGateway`. | `rubik_lab/agents/participants.py` (`RandomAgent`, `PolicyAgent`) |

La sesión termina cuando el agente envía `done`, cierra la conexión o
termina su proceso. También termina si la prueba se detiene: por el usuario,
por tiempo o por límite de movimientos.

## Peticiones

Todas admiten un campo opcional `id`, que se devuelve tal cual en la respuesta.

| `cmd` | Campos | Resultado (`result`) |
|---|---|---|
| `hello` | `token` (si se exige) | `protocol`, `version`, `commands`, `environment`, `n`, `faces`, `state_format`, `goal` |
| `dimensions` | — | `environment`, `n`, `faces`, `state_format`, `goal` |
| `get_state` | `format`: `facelets` (por defecto) \| `faces` | `state`: cadena de 6·N² letras o diccionario cara → filas |
| `legal_moves` | `enumerate` (bool), `include_wide` (bool), `limit` | Gramática de la notación. Con `enumerate`, también `moves`: la lista explícita, de tamaño O(N²) |
| `apply_move` | `move` | `applied`, `invalid`, `error`, `solved` |
| `apply_moves` | `moves`: lista o cadena separada por espacios | `applied`, `invalid`, `error`, `solved` |
| `is_solved` | — | `solved` |
| `stats` | — | `moves`, `invalid_moves`, `requests`, `elapsed_s`, `active_time_s`, `moves_per_second`, `status`, `n`, `participant_name`, `max_moves`, `time_limit_s` |
| `done` | — | `solved`; después el laboratorio cierra la sesión |

### Respuestas

```json
{"ok": true,  "result": {...}, "id": 1}
{"ok": false, "error": {"type": "InvalidMove", "message": "movimiento no reconocido: 'Q'"}, "result": {...}}
{"ok": false, "error": {"type": "TrialStopped", "message": "límite de 100 movimientos alcanzado"}}
```

Tipos de error: `InvalidMove`, `TrialStopped` (prueba detenida o límite
alcanzado; el agente debe terminar), `BadRequest` (falta un campo),
`JSONDecodeError`, `Unauthorized` (token TCP incorrecto), `ValueError` (comando
o formato desconocido).

## Estado y notación

* **Formato `facelets`:** caras en el orden `U R F D L B`. Cada cara se lee
  fila a fila, desde la esquina superior izquierda, mirándola de frente
  (convención de Kociemba). Cada letra es el color, nombrado por la cara a la
  que pertenece en el estado resuelto.
* **Resuelto:** las seis caras son de un solo color. La orientación global no
  importa.
* **Movimientos:** notación estándar extendida a N×N×N:
  * caras: `R`, `R'`, `R2`;
  * giros anchos: `Rw` o `r`, y `3Rw`;
  * una sola capa interior: `3R`;
  * rango de capas: `2-4R`;
  * capas centrales `M`, `E`, `S` (solo N impar);
  * rotaciones del cubo: `x`, `y`, `z`.

  La referencia completa está en `docs/API.md`.

## Ejemplo de sesión

```
→ {"cmd": "hello", "id": 1}
← {"ok": true, "result": {"protocol": "rubik-lab-agent", "version": 1, "n": 3, ...}, "id": 1}
→ {"cmd": "get_state"}
← {"ok": true, "result": {"state": "UUFUURLLR..."}}
→ {"cmd": "apply_moves", "moves": "R U R' U'"}
← {"ok": true, "result": {"applied": 4, "invalid": 0, "error": null, "solved": false}}
→ {"cmd": "done"}
← {"ok": true, "result": {"solved": false}}
```

## Seguridad y recursos

* El servidor TCP solo escucha en `127.0.0.1`. El token es opcional.
* Al detener la prueba, el programa externo se termina (`kill`).
* `max_batch` (por defecto 1 000 000) limita el tamaño de un lote.
  `max_moves` y el tiempo límite (que descuenta el tiempo en pausa) se
  configuran en cada prueba.
* La pasarela no ejecuta código del agente: solo interpreta JSON.
