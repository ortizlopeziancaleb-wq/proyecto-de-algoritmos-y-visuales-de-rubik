"""Arranque de la aplicación de escritorio."""

from __future__ import annotations

import sys
from typing import List, Optional


def main(argv: Optional[List[str]] = None) -> int:
    try:
        from PySide6.QtWidgets import QApplication
    except ImportError as exc:  # pragma: no cover
        print("Se necesita PySide6 para la interfaz gráfica: pip install PySide6\n"
              f"({exc})", file=sys.stderr)
        return 2
    from .main_window import MainWindow

    app = QApplication.instance() or QApplication(argv if argv is not None else sys.argv)
    app.setApplicationName("Laboratorio Rubik")
    app.setStyle("Fusion")
    win = MainWindow()
    win.show()
    return app.exec()
