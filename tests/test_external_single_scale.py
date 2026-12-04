"""Regression tests of external restoration and single-scale isolation."""
import numpy as np
import pytest
import torch

from test_models import _toy_data
from iesf.benchmarks.neural import ExternalComponentBench, fit_external
from iesf.config import load_config
from iesf.models import iesf_net


def _settings(md):
    splits = {s: md.partition.targets(s) for s in ("train", "val", "test")}
    hp = {"lookback": 10, "width": 16, "dropout": 0., "lr": .001,
          "weight_decay": 0., "batch_size": 16}
    return splits, hp, {"ff_dim": 32}, load_config()["optim"] | {"max_epochs": 1}


def test_mm_itransformer_forward_needs_no_components():
    md, data = _toy_data()
    model = ExternalComponentBench("mm_itransformer", 10, 16, ff_dim=32).eval()
    ix = torch.tensor([100, 110])
    inputs = {k: data[k].clone() for k in ("X_std", "sem", "csi", "doc_avail")}
    with torch.no_grad():
        expected = model(data, ix)
        assert expected.shape == (2,)
        torch.testing.assert_close(model(inputs, ix), expected)
        data["R_std"].fill_(float('nan'))
        torch.testing.assert_close(model(data, ix), expected)
        for val in inputs.values():
            val[110:] += 100
        torch.testing.assert_close(model(inputs, ix), expected)


def test_mm_itransformer_training_independent_of_components(monkeypatch):
    md, _ = _toy_data()
    settings = _settings(md)
    pred1, n1 = fit_external("mm_itransformer", md, *settings, 11, "cpu")
    md.arrays.pop("R")
    def forbidden(*args, **kwargs):
        pytest.fail("Single-scale fit must not access component-dependent stats/tensors or restore")
    monkeypatch.setattr(md, "stats", forbidden)
    monkeypatch.setattr(md, "tensors", forbidden)
    monkeypatch.setattr(iesf_net, "restore", forbidden)
    pred2, n2 = fit_external("mm_itransformer", md, *settings, 11, "cpu")
    assert n1 == n2
    for split in pred1:
        np.testing.assert_array_equal(pred1[split], pred2[split])


@pytest.mark.parametrize("arch", ["ceemdan_lstm", "ceemdan_tcn_lstm", "ceemdan_news_lstm"])
def test_component_predictions_use_common_restore(monkeypatch, arch):
    md, data = _toy_data()
    model = ExternalComponentBench(arch, 10, 16, ff_dim=32).eval()
    with torch.no_grad():
        assert model(data, torch.tensor([100, 110])).shape == (2, 4)
    original = iesf_net.restore
    calls = []
    def checked(r, d, idx=None, anchor=False):
        assert anchor is False
        assert r.shape[1] == 4
        calls.append(len(r))
        return original(r, d, idx, anchor=anchor)
    monkeypatch.setattr(iesf_net, "restore", checked)
    preds, size = fit_external(arch, md, *_settings(md), 11, "cpu")
    assert calls and size > 0
    for split, values in preds.items():
        assert values.shape == md.partition.targets(split).shape
        assert np.isfinite(values).all()
