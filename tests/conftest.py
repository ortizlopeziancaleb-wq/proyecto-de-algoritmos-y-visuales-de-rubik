import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
# Caché de tablas compartida entre ejecuciones de las pruebas (no toca ~/.cache).
os.environ.setdefault("RUBIK_ENGINE_CACHE", str(ROOT / ".cache" / "tables"))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
