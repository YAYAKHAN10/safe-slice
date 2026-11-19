"""The confirmatory splits stay sealed unless SAFESLICE_CONFIRM=1, and every access is logged."""
import pytest

from safeslice import common


def test_confirm_data_is_sealed(monkeypatch, tmp_path):
    monkeypatch.delenv("SAFESLICE_CONFIRM", raising=False)
    monkeypatch.setattr(common, "CONFIRM_LOG", tmp_path / "access.log")
    with pytest.raises(RuntimeError, match="sealed"):
        common.load_confirm("test")
    assert not (tmp_path / "access.log").exists()


def test_confirm_access_is_logged(monkeypatch, tmp_path):
    import numpy as np
    data = tmp_path / "c.npz"
    np.savez(data, confirm_id=np.zeros((2, 144, 3), np.float32))
    monkeypatch.setenv("SAFESLICE_CONFIRM", "1")
    monkeypatch.setattr(common, "CONFIRM_DATA", data)
    monkeypatch.setattr(common, "CONFIRM_LOG", tmp_path / "access.log")
    assert common.load_confirm("unit test")["confirm_id"].shape == (2, 144, 3)
    assert "unit test" in (tmp_path / "access.log").read_text()
