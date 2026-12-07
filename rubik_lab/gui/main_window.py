"""Ventana principal del laboratorio.

La interfaz solo orquesta: toda la lógica vive en :mod:`rubik_lab.lab`
(sin dependencias de Qt). Las operaciones lentas (generar, mezclar, pruebas)
se ejecutan en hilos y se comunican con la interfaz mediante señales Qt.
"""

from __future__ import annotations

import threading
import time
from typing import Optional

from PySide6.QtCore import QObject, Qt, QTimer, Signal
from PySide6.QtGui import QAction, QFont
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDockWidget,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QDoubleSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QToolBar,
    QVBoxLayout,
    QWidget,
)

from rubik_engine import CancellationToken, available_solvers
from rubik_engine.resources import OperationCancelled

from ..agents.participants import RandomAgent, SubprocessAgent, TcpAgent
from ..core.control import RunState
from ..core.metrics import current_rss_bytes, human_bytes, peak_rss_bytes
from ..core.results import ResultsStore, compare
from ..lab import Laboratory, ResourceRiskError, Trial
from ..rubik.generator import PRESET_SIZES, ScrambleConfig, estimate_scramble_cost, recommended_scramble_length
from ..rubik.participants import EngineReferenceParticipant, SolverParticipant
from .cube_view import CubeView

MODALITIES = [
    ("solver", "Resolución real (solucionador del motor)"),
    ("reference", "Modo de referencia (validación del motor)"),
    ("random", "Agente IA integrado: aleatorio (línea base)"),
    ("subprocess", "Agente externo: programa local (stdin/stdout JSON)"),
    ("tcp", "Agente externo: conexión TCP local (JSON)"),
]


class Bridge(QObject):
    """Señales para comunicar hilos de trabajo con la interfaz."""

    log = Signal(str)
    trialFinished = Signal(object)
    taskDone = Signal(str, object, object)  # nombre, resultado, error
    progress = Signal(str, float)


class MainWindow(QMainWindow):
    def __init__(self, lab: Optional[Laboratory] = None, store: Optional[ResultsStore] = None):
        super().__init__()
        self.setWindowTitle("Laboratorio de cubos Rubik e IA")
        self.resize(1400, 880)
        self.store = store or ResultsStore()
        self.lab = lab or Laboratory(self.store)
        if self.lab.store is None:
            self.lab.store = self.store
        self.bridge = Bridge()
        self.bridge.log.connect(self._append_log)
        self.bridge.trialFinished.connect(self._on_trial_finished)
        self.bridge.taskDone.connect(self._on_task_done)
        self.bridge.progress.connect(self._on_progress)
        self.trial: Optional[Trial] = None
        self._task_token: Optional[CancellationToken] = None
        self._busy = False

        self.view = CubeView()
        self.setCentralWidget(self._build_center())
        self._build_controls_dock()
        self._build_stats_dock()
        self._build_bottom_dock()
        self._build_menu()

        self.stats_timer = QTimer(self)
        self.stats_timer.timeout.connect(self._refresh_stats)
        self.stats_timer.start(200)
        self._update_estimate()
        self._update_buttons()
        self._append_log("Laboratorio listo. Genere un cubo, mézclelo y elija una modalidad de prueba.")

    # ================================================================ UI
    def _build_center(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
        tb = QToolBar()
        act_reset = QAction("Restablecer cámara", self)
        act_reset.triggered.connect(self.view.reset_camera)
        tb.addAction(act_reset)
        self.view_mode_combo = QComboBox()
        self.view_mode_combo.addItems(["Vista 3D", "Red 2D"])
        self.view_mode_combo.currentIndexChanged.connect(
            lambda i: self.view.set_view_mode("net" if i == 1 else "3d"))
        tb.addWidget(self.view_mode_combo)
        self.fps_label = QLabel("")
        tb.addSeparator()
        tb.addWidget(self.fps_label)
        self.view.fpsChanged.connect(lambda f: self.fps_label.setText(f"  {f:.0f} fps"))
        lay.addWidget(tb)
        lay.addWidget(self.view, 1)
        return w

    def _build_controls_dock(self) -> None:
        panel = QWidget()
        lay = QVBoxLayout(panel)

        # --- Cubo
        g = QGroupBox("1. Cubo")
        f = QFormLayout(g)
        self.size_spin = QSpinBox()
        self.size_spin.setRange(1, 10_000_000)
        self.size_spin.setValue(3)
        self.size_spin.valueChanged.connect(self._update_estimate)
        self.preset_combo = QComboBox()
        self.preset_combo.addItem("— dimensiones de ejemplo —")
        for s in PRESET_SIZES:
            self.preset_combo.addItem(f"{s}×{s}×{s}", s)
        self.preset_combo.currentIndexChanged.connect(self._on_preset)
        self.estimate_label = QLabel()
        self.estimate_label.setWordWrap(True)
        self.btn_generate = QPushButton("Generar cubo")
        self.btn_generate.clicked.connect(self.generate_cube)
        f.addRow("Dimensión N:", self.size_spin)
        f.addRow("Ejemplos:", self.preset_combo)
        f.addRow(self.estimate_label)
        f.addRow(self.btn_generate)
        lay.addWidget(g)

        # --- Mezcla
        g = QGroupBox("2. Mezcla")
        f = QFormLayout(g)
        self.len_auto = QCheckBox("recomendada")
        self.len_auto.setChecked(True)
        self.len_spin = QSpinBox()
        self.len_spin.setRange(0, 50_000_000)
        self.len_spin.setValue(25)
        self.len_spin.setEnabled(False)
        self.len_auto.toggled.connect(lambda on: self.len_spin.setEnabled(not on))
        row = QHBoxLayout()
        row.addWidget(self.len_spin)
        row.addWidget(self.len_auto)
        self.seed_random = QCheckBox("aleatoria")
        self.seed_random.setChecked(True)
        self.seed_spin = QSpinBox()
        self.seed_spin.setRange(0, 2**31 - 1)
        self.seed_spin.setEnabled(False)
        self.seed_random.toggled.connect(lambda on: self.seed_spin.setEnabled(not on))
        row2 = QHBoxLayout()
        row2.addWidget(self.seed_spin)
        row2.addWidget(self.seed_random)
        self.kind_combo = QComboBox()
        self.kind_combo.addItem("WCA (giros anchos en N≥4)", "wca")
        self.kind_combo.addItem("Solo caras exteriores", "outer")
        self.kind_combo.addItem("Capas individuales", "layers")
        self.show_scramble = QCheckBox("Mostrar la secuencia en el registro del laboratorio")
        self.btn_scramble = QPushButton("Mezclar")
        self.btn_scramble.clicked.connect(self.scramble)
        self.btn_repeat = QPushButton("Repetir última mezcla")
        self.btn_repeat.clicked.connect(lambda: self.scramble(repeat=True))
        self.btn_cancel_task = QPushButton("Cancelar")
        self.btn_cancel_task.clicked.connect(self._cancel_task)
        f.addRow("Movimientos:", row)
        f.addRow("Semilla:", row2)
        f.addRow("Tipo:", self.kind_combo)
        f.addRow(self.show_scramble)
        b = QHBoxLayout()
        b.addWidget(self.btn_scramble)
        b.addWidget(self.btn_repeat)
        b.addWidget(self.btn_cancel_task)
        f.addRow(b)
        lay.addWidget(g)

        # --- Prueba
        g = QGroupBox("3. Prueba")
        f = QFormLayout(g)
        self.mode_combo = QComboBox()
        for key, label in MODALITIES:
            self.mode_combo.addItem(label, key)
        self.mode_combo.currentIndexChanged.connect(self._update_mode_fields)
        self.solver_combo = QComboBox()
        for name in available_solvers():
            self.solver_combo.addItem(name)
        self.solver_combo.setCurrentText("reference")
        self.agent_cmd = QLineEdit("python examples/agents/engine_solver_agent.py")
        self.tcp_port = QSpinBox()
        self.tcp_port.setRange(0, 65535)
        self.tcp_port.setValue(8765)
        self.random_budget = QSpinBox()
        self.random_budget.setRange(1, 10_000_000)
        self.random_budget.setValue(500)
        self.time_limit = QDoubleSpinBox()
        self.time_limit.setRange(0, 1e6)
        self.time_limit.setSuffix(" s")
        self.time_limit.setSpecialValueText("sin límite")
        self.max_moves = QSpinBox()
        self.max_moves.setRange(0, 2_000_000_000)
        self.max_moves.setSpecialValueText("sin límite")
        f.addRow("Modalidad:", self.mode_combo)
        self.solver_row = ("Solucionador:", self.solver_combo)
        f.addRow(*self.solver_row)
        f.addRow("Comando del agente:", self.agent_cmd)
        f.addRow("Puerto TCP:", self.tcp_port)
        f.addRow("Presupuesto (aleatorio):", self.random_budget)
        f.addRow("Tiempo límite:", self.time_limit)
        f.addRow("Máx. movimientos:", self.max_moves)
        self._trial_form = f
        lay.addWidget(g)

        # --- Control
        g = QGroupBox("4. Control de ejecución")
        grid = QGridLayout(g)
        self.btn_start = QPushButton("▶ Iniciar")
        self.btn_pause = QPushButton("⏸ Pausar")
        self.btn_resume = QPushButton("⏵ Reanudar")
        self.btn_stop = QPushButton("■ Detener")
        self.btn_reset = QPushButton("↺ Reiniciar")
        self.btn_step = QPushButton("⏭ Paso")
        self.btn_start.clicked.connect(self.start_trial)
        self.btn_pause.clicked.connect(lambda: self.trial and self.trial.pause())
        self.btn_resume.clicked.connect(lambda: self.trial and self.trial.resume())
        self.btn_stop.clicked.connect(lambda: self.trial and self.trial.stop())
        self.btn_reset.clicked.connect(self.reset_state)
        self.btn_step.clicked.connect(self.step_trial)
        self.btn_start.setToolTip("Inicia la prueba en segundo plano")
        self.btn_step.setToolTip("Inicia en pausa o avanza un movimiento")
        self.btn_reset.setToolTip("Vuelve al estado mezclado inicial (misma condición)")
        for i, b in enumerate((self.btn_start, self.btn_pause, self.btn_resume,
                               self.btn_stop, self.btn_reset, self.btn_step)):
            grid.addWidget(b, i // 3, i % 3)
        self.perf_check = QCheckBox("Modo rendimiento (sin animaciones ni detalle)")
        self.perf_check.toggled.connect(self._on_perf_toggled)
        self.anim_check = QCheckBox("Animaciones")
        self.anim_check.setChecked(True)
        self.anim_check.toggled.connect(self._on_anim_toggled)
        self.speed_slider = QSlider(Qt.Orientation.Horizontal)
        self.speed_slider.setRange(1, 30)
        self.speed_slider.setValue(4)
        self.speed_slider.valueChanged.connect(self._on_speed)
        self.speed_label = QLabel("4 giros/s")
        grid.addWidget(self.perf_check, 2, 0, 1, 3)
        grid.addWidget(self.anim_check, 3, 0)
        grid.addWidget(self.speed_slider, 3, 1)
        grid.addWidget(self.speed_label, 3, 2)
        lay.addWidget(g)

        # --- Manual
        g = QGroupBox("Movimientos manuales")
        h = QHBoxLayout(g)
        self.manual_edit = QLineEdit()
        self.manual_edit.setPlaceholderText("p. ej. R U R' U'  ·  Rw 3U2  ·  x y")
        self.manual_edit.returnPressed.connect(self.apply_manual)
        btn = QPushButton("Aplicar")
        btn.clicked.connect(self.apply_manual)
        h.addWidget(self.manual_edit)
        h.addWidget(btn)
        lay.addWidget(g)
        lay.addStretch(1)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(panel)
        dock = QDockWidget("Configuración", self)
        dock.setObjectName("controls")
        dock.setWidget(scroll)
        dock.setFeatures(QDockWidget.DockWidgetFeature.DockWidgetMovable)
        dock.setMinimumWidth(380)
        self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, dock)
        self._update_mode_fields()

    def _build_stats_dock(self) -> None:
        w = QWidget()
        f = QFormLayout(w)
        self.stat_labels = {}
        for key, label in [("participant", "Participante"), ("status", "Estado"), ("n", "Dimensión"),
                           ("moves", "Movimientos"), ("invalid", "Movimientos inválidos"),
                           ("elapsed", "Tiempo transcurrido"), ("mps", "Movimientos/s"),
                           ("compute", "Tiempo de cálculo"), ("verified", "Resuelto (comprobado)"),
                           ("solved_now", "Cubo resuelto ahora"), ("state_mem", "Memoria del estado"),
                           ("rss", "Memoria del proceso"), ("peak", "Pico de memoria"),
                           ("cpu", "Tiempo de CPU")]:
            lab = QLabel("-")
            lab.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            self.stat_labels[key] = lab
            f.addRow(label + ":", lab)
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.progress_label = QLabel("")
        f.addRow(self.progress_label)
        f.addRow(self.progress)
        dock = QDockWidget("Estadísticas", self)
        dock.setObjectName("stats")
        dock.setWidget(w)
        dock.setMinimumWidth(300)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, dock)

    def _build_bottom_dock(self) -> None:
        tabs = QTabWidget()
        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setMaximumBlockCount(5000)
        self.log_view.setFont(QFont("monospace", 9))
        tabs.addTab(self.log_view, "Registro")
        res = QWidget()
        v = QVBoxLayout(res)
        h = QHBoxLayout()
        b_ref = QPushButton("Actualizar")
        b_ref.clicked.connect(self.refresh_results)
        self.cmp_check = QCheckBox("Agrupar y comparar por condición")
        self.cmp_check.toggled.connect(self.refresh_results)
        h.addWidget(b_ref)
        h.addWidget(self.cmp_check)
        h.addStretch(1)
        h.addWidget(QLabel(f"Archivo: {self.store.path}"))
        v.addLayout(h)
        self.results_table = QTableWidget()
        self.results_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.results_table.setSortingEnabled(True)
        v.addWidget(self.results_table)
        tabs.addTab(res, "Resultados anteriores")
        self.tabs = tabs
        dock = QDockWidget("Registro y resultados", self)
        dock.setObjectName("bottom")
        dock.setWidget(tabs)
        self.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea, dock)
        self.refresh_results()

    def _build_menu(self) -> None:
        m = self.menuBar().addMenu("&Laboratorio")
        a = QAction("Actualizar resultados", self)
        a.triggered.connect(self.refresh_results)
        m.addAction(a)
        a = QAction("Salir", self)
        a.triggered.connect(self.close)
        m.addAction(a)
        h = self.menuBar().addMenu("&Ayuda")
        a = QAction("Protocolo de agentes", self)
        a.triggered.connect(lambda: QMessageBox.information(
            self, "Protocolo de agentes",
            "Los agentes externos hablan JSON por líneas (ver docs/LAB_PROTOCOL.md).\n"
            "Comandos: hello, dimensions, get_state, legal_moves, apply_move, apply_moves, "
            "is_solved, stats, done.\nLa mezcla y la solución nunca se exponen."))
        h.addAction(a)

    # ============================================================ acciones
    def _on_preset(self, idx: int) -> None:
        val = self.preset_combo.itemData(idx)
        if val:
            self.size_spin.setValue(int(val))

    def _update_estimate(self) -> None:
        n = self.size_spin.value()
        try:
            plan = self.lab.plan(n)
        except Exception as exc:  # noqa: BLE001
            self.estimate_label.setText(str(exc))
            return
        color = {"ok": "#3a3", "warning": "#c80", "danger": "#e60", "impossible": "#d33"}[plan.risk]
        cost = estimate_scramble_cost(n, ScrambleConfig())
        self.estimate_label.setText(
            f"<span style='color:{color}'>● {plan.message}</span><br>"
            f"Estado: {human_bytes(plan.state_bytes)} · presupuesto: {human_bytes(plan.budget_bytes)}<br>"
            f"Mezcla recomendada: {recommended_scramble_length(n)} giros (~{cost['approx_seconds']:.2f} s)")
        if self.len_auto.isChecked():
            self.len_spin.setValue(recommended_scramble_length(n))

    def generate_cube(self) -> None:
        if self._busy:
            return
        n = self.size_spin.value()
        plan = self.lab.plan(n)
        if not plan.allowed:
            QMessageBox.critical(self, "Recursos insuficientes", plan.message)
            return
        accept = False
        if plan.risk in ("danger", "warning"):
            r = QMessageBox.warning(self, "Cubo grande", plan.message + "\n\n¿Crear el cubo de todas formas?",
                                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
            if r != QMessageBox.StandardButton.Yes:
                return
            accept = True
        self._run_task("generate", lambda token, progress: self.lab.create_cube(n, accept_risk=accept))

    def scramble(self, repeat: bool = False) -> None:
        if self._busy or self.lab.env is None:
            if self.lab.env is None:
                self._append_log("Primero genere un cubo.")
            return
        if repeat:
            if self.lab.last_scramble_config is None:
                self._append_log("No hay una mezcla anterior que repetir.")
                return
            fn = lambda token, progress: self.lab.repeat_last_scramble(token, progress)  # noqa: E731
        else:
            cfg = ScrambleConfig(None if self.len_auto.isChecked() else self.len_spin.value(),
                                 None if self.seed_random.isChecked() else self.seed_spin.value(),
                                 self.kind_combo.currentData())
            fn = lambda token, progress: self.lab.scramble(cfg, token, progress)  # noqa: E731
        self._run_task("scramble", fn)

    def _run_task(self, name: str, fn) -> None:
        self._busy = True
        self._task_token = CancellationToken()
        token = self._task_token
        self._update_buttons()
        self.progress_label.setText({"generate": "Generando cubo…", "scramble": "Mezclando…"}.get(name, name))
        self.progress.setValue(0)

        def work():
            try:
                res = fn(token, lambda frac: self.bridge.progress.emit(name, frac))
                self.bridge.taskDone.emit(name, res, None)
            except BaseException as exc:  # noqa: BLE001
                self.bridge.taskDone.emit(name, None, exc)

        threading.Thread(target=work, daemon=True, name=f"task-{name}").start()

    def _cancel_task(self) -> None:
        if self._task_token is not None:
            self._task_token.cancel()

    def _on_progress(self, name: str, frac: float) -> None:
        self.progress.setValue(int(frac * 100))

    def _on_task_done(self, name: str, result, error) -> None:
        self._busy = False
        self._task_token = None
        self.progress.setValue(100 if error is None else 0)
        self.progress_label.setText("")
        if error is not None:
            if isinstance(error, OperationCancelled):
                self._append_log("Operación cancelada.")
            elif isinstance(error, ResourceRiskError):
                QMessageBox.critical(self, "Recursos", str(error))
            else:
                self._append_log(f"Error: {type(error).__name__}: {error}")
                QMessageBox.critical(self, "Error", f"{type(error).__name__}: {error}")
        elif name == "generate":
            env = result
            self.view.set_environment(env)
            self._append_log(f"Cubo {env.n}×{env.n}×{env.n} generado ({human_bytes(env.state_bytes)}).")
        elif name == "scramble":
            rec = result
            self.view.set_environment(self.lab.env)
            msg = f"Mezcla aplicada: {rec['length']} giros, tipo {rec['kind']}, semilla {rec['seed']}."
            if self.show_scramble.isChecked():
                text = rec["moves"] if len(rec["moves"]) < 20000 else rec["moves"][:20000] + " …"
                msg += f"\n  Secuencia (oculta a los participantes): {text}"
            else:
                msg += " (secuencia registrada en privado; oculta a los participantes)"
            self._append_log(msg)
        self._update_buttons()

    def _update_mode_fields(self) -> None:
        key = self.mode_combo.currentData()
        f = self._trial_form
        for widget, visible in ((self.solver_combo, key == "solver"), (self.agent_cmd, key == "subprocess"),
                                (self.tcp_port, key == "tcp"), (self.random_budget, key == "random")):
            widget.setVisible(visible)
            lab = f.labelForField(widget)
            if lab is not None:
                lab.setVisible(visible)

    def _make_participant(self):
        key = self.mode_combo.currentData()
        if key == "solver":
            return SolverParticipant(self.solver_combo.currentText())
        if key == "reference":
            return EngineReferenceParticipant()
        if key == "random":
            return RandomAgent(budget=self.random_budget.value())
        if key == "subprocess":
            return SubprocessAgent(self.agent_cmd.text())
        if key == "tcp":
            return TcpAgent(port=self.tcp_port.value())
        raise ValueError(key)

    def start_trial(self, paused: bool = False) -> None:
        if self.lab.env is None:
            self._append_log("Primero genere un cubo.")
            return
        if self.trial is not None and self.trial.running:
            return
        try:
            participant = self._make_participant()
            animate = (self.anim_check.isChecked() and not self.perf_check.isChecked()
                       and self.view.policy.can_animate(self.lab.env.n))
            delay = 1.0 / self.speed_slider.value() if animate else 0.0
            self.trial = self.lab.start_trial(
                participant,
                time_limit_s=self.time_limit.value() or None,
                max_moves=self.max_moves.value() or None,
                move_delay_s=delay, paused=paused,
                log=self.bridge.log.emit,
                on_finish=lambda t: self.bridge.trialFinished.emit(t))
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "No se puede iniciar", str(exc))
            return
        self._append_log(f"Prueba iniciada: {participant.name} ({participant.kind})"
                         + (" en pausa" if paused else ""))
        self._update_buttons()

    def step_trial(self) -> None:
        if self.trial is None or not self.trial.running:
            self.start_trial(paused=True)
        if self.trial is not None and self.trial.running:
            self.trial.step(1)

    def reset_state(self) -> None:
        if self.trial is not None and self.trial.running:
            self._append_log("Detenga la prueba antes de reiniciar.")
            return
        if self.lab.env is None:
            return
        self.lab.reset_trial_state()
        self.view.set_environment(self.lab.env)
        self._append_log("Estado reiniciado a la mezcla inicial.")

    def apply_manual(self) -> None:
        text = self.manual_edit.text().strip()
        if not text or self.lab.env is None:
            return
        try:
            res = self.lab.apply_manual(text)
        except RuntimeError as exc:
            self._append_log(str(exc))
            return
        if res.invalid:
            self._append_log(f"Movimiento no válido: {res.error}")
        else:
            self._append_log(f"Aplicado: {text}  (resuelto: {res.solved})")
            self.manual_edit.clear()

    def _on_perf_toggled(self, on: bool) -> None:
        self.view.set_performance_mode(on)
        if self.trial is not None:
            self.trial.gateway.move_delay_s = 0.0 if on else self.trial.gateway.move_delay_s

    def _on_anim_toggled(self, on: bool) -> None:
        self.view.animations_enabled = on
        if self.trial is not None and not on:
            self.trial.gateway.move_delay_s = 0.0

    def _on_speed(self, v: int) -> None:
        self.speed_label.setText(f"{v} giros/s")
        self.view.anim_speed = max(1.0, float(v))
        if self.trial is not None and self.trial.running and self.trial.gateway.move_delay_s > 0:
            self.trial.gateway.move_delay_s = 1.0 / v

    def _on_trial_finished(self, trial) -> None:
        self._update_buttons()
        self.refresh_results()
        self._refresh_stats()

    # ============================================================ estado
    def _update_buttons(self) -> None:
        running = self.trial is not None and self.trial.running
        state = self.trial.control.state if running else None
        has_env = self.lab.env is not None
        self.btn_generate.setEnabled(not running and not self._busy)
        self.btn_scramble.setEnabled(has_env and not running and not self._busy)
        self.btn_repeat.setEnabled(has_env and not running and not self._busy)
        self.btn_cancel_task.setEnabled(self._busy)
        self.btn_start.setEnabled(has_env and not running and not self._busy)
        self.btn_pause.setEnabled(running and state == RunState.RUNNING)
        self.btn_resume.setEnabled(running and state == RunState.PAUSED)
        self.btn_stop.setEnabled(running)
        self.btn_reset.setEnabled(has_env and not running and not self._busy)
        self.btn_step.setEnabled(has_env and not self._busy and (not running or state == RunState.PAUSED))

    def _refresh_stats(self) -> None:
        L = self.stat_labels
        env = self.lab.env
        L["rss"].setText(human_bytes(current_rss_bytes()))
        L["peak"].setText(human_bytes(peak_rss_bytes()))
        L["cpu"].setText(f"{time.process_time():.1f} s")
        if env is not None:
            L["n"].setText(f"{env.n}×{env.n}×{env.n}")
            L["state_mem"].setText(human_bytes(env.state_bytes))
            if self.trial is None or not self.trial.running:
                L["solved_now"].setText("sí" if env.is_solved() else "no")
        if self.trial is not None:
            s = self.trial.metrics.snapshot()
            L["participant"].setText(f"{s['participant_name']} ({s['participant_kind']})")
            status = s["status"]
            if self.trial.running and self.trial.control.state == RunState.PAUSED:
                status = "en pausa"
            L["status"].setText(status)
            L["moves"].setText(str(s["moves"]))
            L["invalid"].setText(str(s["invalid_moves"]))
            L["elapsed"].setText(f"{s['elapsed_s']:.2f} s (activo {s['active_time_s']:.2f} s)")
            L["mps"].setText(f"{s['moves_per_second']:.1f}")
            L["compute"].setText(f"{s['compute_time_s']:.3f} s" if s["compute_time_s"] else "-")
            v = s["verified"]
            L["verified"].setText("-" if v is None else ("sí" if v else "no"))
            if self.trial.running:
                L["solved_now"].setText("…")
                mm = self.max_moves.value()
                if mm:
                    self.progress.setValue(min(100, int(100 * s["moves"] / mm)))
        self._update_buttons()

    def _append_log(self, msg: str) -> None:
        stamp = time.strftime("%H:%M:%S")
        self.log_view.appendPlainText(f"[{stamp}] {msg}")

    def refresh_results(self) -> None:
        records = self.store.load(limit=2000)
        if self.cmp_check.isChecked():
            rows = compare(records)
            cols = ["condition_key", "participant_name", "mode", "n", "trials", "solved", "success_rate",
                    "mean_moves", "mean_time_s", "mean_moves_per_second", "total_invalid_moves"]
        else:
            rows = list(reversed(records))
            cols = ["trial_id", "participant_name", "mode", "n", "status", "verified", "moves", "invalid_moves",
                    "active_time_s", "moves_per_second", "compute_time_s", "scramble_seed", "scramble_length",
                    "peak_rss_bytes", "error"]
        t = self.results_table
        t.setSortingEnabled(False)
        t.clear()
        t.setColumnCount(len(cols))
        t.setRowCount(len(rows))
        t.setHorizontalHeaderLabels(cols)
        for i, r in enumerate(rows):
            for j, c in enumerate(cols):
                v = r.get(c)
                if isinstance(v, float):
                    v = f"{v:.4g}"
                t.setItem(i, j, QTableWidgetItem("" if v is None else str(v)))
        t.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        t.setSortingEnabled(True)

    def closeEvent(self, e):  # noqa: N802
        if self.trial is not None and self.trial.running:
            self.trial.stop()
            self.trial.join(3)
        super().closeEvent(e)
