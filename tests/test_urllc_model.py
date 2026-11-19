"""URLLC delay models: the default is exactly M/M/1; fitted models give a need that meets the SLA."""
import json

import numpy as np
import pytest

from safeslice.common import ROOT
from safeslice.env import EnvConfig

MODELS = [
    {"form": "mm1", "params": {"a": 1.1, "c": 5.0, "s": 1.04}},
    {"form": "md1", "params": {"a": 1.3, "c": 5.0, "s": 1.04}},
    {"form": "iso", "params": {"a": 1.6, "s": 1.19}, "iso_x": np.linspace(0, 1, 11).tolist(),
     "iso_y": (0.1 + 3 * np.linspace(0, 1, 11) ** 4).tolist()},
]
fitted = ROOT / "runs" / "urllc_model.json"
if fitted.exists():
    MODELS.append(json.loads(fitted.read_text()))


def test_default_is_mm1():
    c = EnvConfig()
    d = np.array([1.0, 10.0, 20.0])
    assert np.array_equal(c.urllc_need(d), d + c.urllc_c / c.urllc_lmax)
    x = np.array([0.5, 12.0, 25.0])
    gap = x - d
    ref = np.minimum(np.where(gap > 0, c.urllc_c / np.maximum(gap, 1e-9), c.urllc_lcap), c.urllc_lcap)
    assert np.array_equal(c.urllc_latency(x, d), ref)


@pytest.mark.parametrize("m", MODELS, ids=lambda m: m["form"])
def test_need_meets_sla_and_is_monotone(m):
    c = EnvConfig(urllc_model=m)
    d = np.linspace(0.5, 30, 60)
    need = c.urllc_need(d)
    assert (c.urllc_latency(need, d) <= c.urllc_lmax + 1e-9).all()
    assert (c.urllc_latency(need - 0.05, d) > c.urllc_lmax - 1e-9).all() or m["form"] == "iso"
    assert (np.diff(need) >= -1e-9).all()
