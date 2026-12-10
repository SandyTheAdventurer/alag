import pytest


@pytest.fixture(autouse=True)
def private_registry(tmp_path_factory, monkeypatch):
    """Keep tests out of the real registry of logs folders in the home folder."""
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path_factory.mktemp("data")))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path_factory.mktemp("appdata")))
