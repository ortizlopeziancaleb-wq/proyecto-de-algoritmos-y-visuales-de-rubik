"""Motor visual y prueba de humo de la interfaz (sin pantalla: QT_QPA_PLATFORM=offscreen)."""

import time

import numpy as np
import pytest

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication  # noqa: E402

from rubik_engine import CubeState  # noqa: E402
from rubik_engine.cube_moves import apply_moves  # noqa: E402
from rubik_engine.cube_geometry import NORMALS  # noqa: E402
from rubik_lab.render.camera import (  # noqa: E402
    STICKER_RGB,
    Camera,
    DetailPolicy,
    move_axis_layers,
    rotation_matrix,
    sticker_geometry,
)
from rubik_lab.render.painter import TurnAnimation, render_to_image  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def _rgb(img, x, y):
    c = img.pixelColor(int(x), int(y))
    return np.array([c.red(), c.green(), c.blue()])


def _face_centers_on_screen(cam, w, h):
    """Centro proyectado de las caras visibles (por índice de cara)."""
    out = {}
    view = cam.view_dir_world()
    for f in range(6):
        nrm = NORMALS[f].astype(float)
        if nrm @ view > 0.2:
            xy, _ = cam.project(nrm[None, :], w, h)
            out[f] = xy[0]
    return out


# ----------------------------------------------------------- matemáticas
def test_rotation_matrix_matches_engine_convention():
    # Giro horario visto desde +X (cara R): +Y (arriba) va hacia -Z... según el motor:
    # la pegatina de F (normal +Z) en la capa R pasa a U (normal +Y) con un giro R.
    st = CubeState.solved(3)
    apply_moves(st, "R")
    rot = rotation_matrix(0, 90)
    assert np.allclose(rot @ np.array([0, 0, 1.0]), [0, 1, 0])  # F -> U
    assert st.face(0)[0, 2] == 2  # U recibe verde (F) en la columna derecha


def test_move_axis_layers():
    assert move_axis_layers("R", 1, 1, 1, 3) == (0, [2], 1)
    assert move_axis_layers("L", 1, 1, 1, 3) == (0, [0], 3)
    assert move_axis_layers("U", 1, 2, 2, 4) == (1, [2, 3], 2)


def test_sticker_geometry_layers_consistent():
    corners, normals, layers = sticker_geometry(4)
    assert corners.shape == (6, 4, 4, 4, 3)
    assert layers.min() == 0 and layers.max() == 3
    # Las pegatinas de la cara R están todas en la última capa del eje X.
    assert (layers[0][1] == 3).all() and (layers[0][4] == 0).all()


def test_detail_policy():
    p = DetailPolicy()
    assert p.mode(3) == "stickers" and p.mode(1000) == "texture" and p.mode(3, True) == "texture"
    assert p.can_animate(3) and not p.can_animate(100) and not p.can_animate(3, True)


# ------------------------------------------------------------- render
@pytest.mark.parametrize("mode,n", [("stickers", 3), ("stickers", 7), ("texture", 1000)])
def test_render_colors_match_state(app, mode, n):
    st = CubeState.solved(min(n, 256))
    data = st.data
    cam = Camera()
    img = render_to_image(data, n, mode, 400, 400, cam)
    centers = _face_centers_on_screen(cam, 400, 400)
    assert len(centers) == 3
    for f, (x, y) in centers.items():
        # El centro de la cara puede caer en la junta entre pegatinas (N par): se busca cerca.
        found = any(np.abs(_rgb(img, x + dx, y + dy).astype(int) - STICKER_RGB[f]).max() < 40
                    for dx in (-6, 0, 6) for dy in (-6, 0, 6))
        assert found, (mode, f)


def test_render_scrambled_state_differs_and_net(app):
    st = CubeState.solved(3)
    apply_moves(st, "R U F")
    a = render_to_image(CubeState.solved(3).data, 3, "stickers")
    b = render_to_image(st.data, 3, "stickers")
    assert a != b
    net = render_to_image(st.data, 3, "net", 420, 320)
    assert not net.isNull()


def test_turn_animation_at_90_equals_turned_state(app):
    """Animación del giro R a 90° ≈ estado tras R (comprueba geometría y sentido)."""
    st = CubeState.solved(3)
    apply_moves(st, "U F")  # algo asimétrico
    after = st.copy()
    apply_moves(after, "R")
    axis, layers, q = move_axis_layers("R", 1, 1, 1, 3)
    anim = TurnAnimation(axis, min(layers), max(layers), 90.0)
    a = render_to_image(st.data, 3, "stickers", 300, 300, Camera(), anim)
    b = render_to_image(after.data, 3, "stickers", 300, 300, Camera())
    arr_a = np.array([[_rgb(a, x, y) for x in range(0, 300, 5)] for y in range(0, 300, 5)], dtype=int)
    arr_b = np.array([[_rgb(b, x, y) for x in range(0, 300, 5)] for y in range(0, 300, 5)], dtype=int)
    mismatch = (np.abs(arr_a - arr_b).max(axis=2) > 60).mean()
    assert mismatch < 0.03, mismatch
    # Y en sentido contrario (-90°) NO coincide.
    anim_bad = TurnAnimation(axis, min(layers), max(layers), -90.0)
    c = render_to_image(st.data, 3, "stickers", 300, 300, Camera(), anim_bad)
    arr_c = np.array([[_rgb(c, x, y) for x in range(0, 300, 5)] for y in range(0, 300, 5)], dtype=int)
    assert (np.abs(arr_c - arr_b).max(axis=2) > 60).mean() > 0.05


def test_large_render_cost_independent_of_n(app):
    from rubik_lab.rubik.environment import RubikEnvironment

    env = RubikEnvironment(1000)
    sample = env.sample_faces(256)
    t0 = time.perf_counter()
    img = render_to_image(sample, 1000, "texture", 600, 600)
    assert not img.isNull()
    assert time.perf_counter() - t0 < 5


# ------------------------------------------------------------------ GUI
def _pump(app, seconds):
    end = time.time() + seconds
    while time.time() < end:
        app.processEvents()
        time.sleep(0.01)


def _wait(app, cond, timeout=60):
    end = time.time() + timeout
    while time.time() < end:
        app.processEvents()
        if cond():
            return True
        time.sleep(0.01)
    return cond()


@pytest.fixture
def window(app, store):
    from rubik_lab.gui.main_window import MainWindow

    w = MainWindow(store=store)
    w.resize(1300, 850)
    w.show()
    yield w
    w.close()


def test_gui_full_flow(app, window):
    w = window
    w.size_spin.setValue(3)
    w.generate_cube()
    assert _wait(app, lambda: w.lab.env is not None and not w._busy)
    w.seed_random.setChecked(False)
    w.seed_spin.setValue(21)
    w.scramble()
    assert _wait(app, lambda: not w._busy and not w.lab.env.is_solved())
    w.speed_slider.setValue(30)
    w.mode_combo.setCurrentIndex(0)  # solucionador real
    w.start_trial()
    assert _wait(app, lambda: w.trial is not None and w.trial.record is not None, 120)
    _pump(app, 0.3)
    assert w.trial.record["status"] == "solved"
    assert w.stat_labels["status"].text() == "solved"
    assert w.stat_labels["verified"].text() == "sí"
    assert w.results_table.rowCount() >= 1
    # El visor termina mostrando el mismo estado que el laboratorio.
    assert _wait(app, lambda: w.view._display is not None and w.view._display.to_facelets() == w.lab.env.observe(), 30)
    # Reiniciar vuelve a la mezcla inicial.
    w.reset_state()
    assert not w.lab.env.is_solved()


def test_gui_hidden_scramble_in_log_by_default(app, window):
    w = window
    w.generate_cube()
    assert _wait(app, lambda: w.lab.env is not None and not w._busy)
    w.scramble()
    assert _wait(app, lambda: not w._busy and w.lab.env.scramble_record is not None)
    log = w.log_view.toPlainText()
    assert w.lab.env.scramble_record["moves"] not in log
    w.show_scramble.setChecked(True)
    w.scramble(repeat=True)
    assert _wait(app, lambda: not w._busy)
    _pump(app, 0.1)
    assert w.lab.env.scramble_record["moves"] in w.log_view.toPlainText()


def test_gui_step_and_controls(app, window):
    w = window
    w.generate_cube()
    assert _wait(app, lambda: w.lab.env is not None and not w._busy)
    w.scramble()
    assert _wait(app, lambda: not w._busy)
    w.anim_check.setChecked(False)
    w.step_trial()  # inicia en pausa y da un paso
    assert _wait(app, lambda: w.trial is not None and w.trial.metrics.moves == 1, 60)
    _pump(app, 0.3)
    assert w.trial.metrics.moves == 1
    assert w.btn_resume.isEnabled() and not w.btn_start.isEnabled()
    w.trial.resume()
    assert _wait(app, lambda: not w.trial.running, 30)
    _pump(app, 0.3)
    assert w.btn_start.isEnabled()


def test_gui_large_cube_performance_mode(app, window):
    w = window
    w.perf_check.setChecked(True)
    w.size_spin.setValue(500)
    w.generate_cube()
    assert _wait(app, lambda: w.lab.env is not None and w.lab.env.n == 500 and not w._busy)
    w.len_auto.setChecked(False)
    w.len_spin.setValue(200)
    w.scramble()
    assert _wait(app, lambda: not w._busy, 60)
    assert w.view._mode() == "texture"
    _pump(app, 1.2)
    img = w.view.grab()
    assert not img.isNull()
    w.manual_edit.setText("Q")
    w.apply_manual()
    assert "no válido" in w.log_view.toPlainText()


def test_gui_risk_dialog_blocks_impossible(app, window, monkeypatch):
    from PySide6.QtWidgets import QMessageBox

    from rubik_engine.resources import ResourceLimits

    shown = []
    monkeypatch.setattr(QMessageBox, "critical", lambda *a, **k: shown.append(a[2]))
    window.lab.limits = ResourceLimits(max_memory_bytes=1 << 20)
    window.size_spin.setValue(5000)
    window.generate_cube()
    _pump(app, 0.2)
    assert shown and window.lab.env is None
