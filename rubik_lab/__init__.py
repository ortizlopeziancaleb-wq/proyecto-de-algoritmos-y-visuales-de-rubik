"""rubik_lab — laboratorio de experimentación con cubos Rubik e IA.

Capas (de menor a mayor dependencia):

* ``core``     — genérico: entorno, control de ejecución, métricas, resultados.
* ``rubik``    — entorno Rubik, generador y participantes basados en ``rubik_engine``.
* ``agents``   — pasarela y protocolo para agentes de IA (Python, subproceso, TCP).
* ``render``   — motor visual (proyección y dibujo con QPainter).
* ``gui``      — interfaz PySide6.
* ``lab``      — orquestación usada por la GUI y la CLI.
"""

__version__ = "1.0.0"
