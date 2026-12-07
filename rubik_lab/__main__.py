"""``python -m rubik_lab`` abre la interfaz; con argumentos usa la CLI sin interfaz."""

import sys

if len(sys.argv) > 1:
    from .cli import main
else:
    from .gui.app import main

sys.exit(main())
