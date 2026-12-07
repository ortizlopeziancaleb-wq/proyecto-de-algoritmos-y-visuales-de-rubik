import pytest


@pytest.fixture(autouse=True)
def _isolated_results(tmp_path, monkeypatch):
    """Ninguna prueba escribe en el archivo de resultados del usuario."""
    monkeypatch.setenv("RUBIK_LAB_RESULTS", str(tmp_path / "results.jsonl"))


@pytest.fixture
def store(tmp_path):
    from rubik_lab.core.results import ResultsStore

    return ResultsStore(tmp_path / "store.jsonl")


@pytest.fixture
def lab(store):
    from rubik_lab.lab import Laboratory

    return Laboratory(store)
