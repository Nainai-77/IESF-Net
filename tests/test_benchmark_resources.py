"""Regression tests for measured benchmark size and per-seed wall-clock metadata."""
import numpy as np
import pandas as pd
import pytest

from iesf.benchmarks import runner as BR
from iesf.benchmarks.neural import ExternalComponentBench
from iesf.config import load_config
from iesf.evaluation.tables import tableA2
from iesf.utils import load_json, save_json
from test_models import _toy_data


@pytest.mark.parametrize("arch,lookback,width,expected", [
    ("ceemdan_lstm", 30, 64, 19204),
    ("ceemdan_lstm", 30, 128, 71172),
    ("ceemdan_tcn_lstm", 10, 64, 72772),
    ("ceemdan_tcn_lstm", 30, 64, 122180),
    ("ceemdan_tcn_lstm", 60, 128, 481924),
    ("ceemdan_tcn_lstm", 90, 128, 580484),
    ("ceemdan_news_lstm", 30, 64, 85572),
    ("ceemdan_news_lstm", 30, 128, 236676),
    ("mm_itransformer", 10, 64, 83969),
    ("mm_itransformer", 30, 64, 85249),
    ("mm_itransformer", 30, 128, 203137),
    ("mm_itransformer", 90, 128, 210817),
])
def test_parameter_counts(arch, lookback, width, expected):
    model = ExternalComponentBench(arch, lookback, width)
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == expected


def test_evaluation_wall_time_and_tableA2(tmp_path, monkeypatch):
    cfg = load_config()
    cfg["paths"]["output_dir"] = str(tmp_path / "output")
    cfg["seeds"]["evaluation"] = [11, 23]
    cfg["optim"].update(device="cpu", max_epochs=1)
    md, _ = _toy_data()
    path = tmp_path / "toy.npz"
    md.save(path)
    # Only isolate the private input provenance dependency; the actual model trains.
    monkeypatch.setattr(BR, "ensure_run_context", lambda cfg, market: path)
    hp = dict(lookback=10, width=16, dropout=0., lr=.001, weight_decay=0., batch_size=16)
    name = "Ext-MM-iTransformer"
    result = BR.evaluate_benchmark(cfg, "Toy", name, hp)
    expected_size = sum(p.numel() for p in ExternalComponentBench("mm_itransformer", 10, 16).parameters()
                        if p.requires_grad)
    assert (result["size"] == expected_size).all()
    assert np.isfinite(result["seconds"]).all() and (result["seconds"] > 0).all()
    paths = [BR.run_dir(cfg, "forecasts", "Toy", name, seed) / "run.json" for seed in (11, 23)]
    for p, seconds in zip(paths, result["seconds"]):
        rec = load_json(p)
        assert rec["seconds"] == seconds
        assert rec["seconds_scope"] == BR.BENCHMARK_TIMING_SCOPE
        assert rec["device"] == "cpu" and rec["size_kind"] == "trainable_parameters"
        df = pd.read_csv(p.parent / "test_predictions.csv")
        assert {"target_index", "target_date", "origin_price", "actual", "prediction"} <= set(df)
    # Deterministic models have one observation of time, not a fabricated SD.
    BR.evaluate_benchmark(cfg, "Toy", "Persistence", {})
    table = tableA2(cfg, ["Toy"]).set_index("Model")
    row = table.loc[name]
    assert row["Timing complete"] and row["Timed runs"] == 2
    assert row["Trainable parameters"] == expected_size
    assert row["Seconds mean"] == pytest.approx(result["seconds"].mean())
    assert row["Seconds sd"] == pytest.approx(result["seconds"].std(ddof=1))
    assert np.isnan(table.loc["Persistence", "Seconds sd"])
    assert BR.benchmark_size_kind("xgboost") == "trees"
    # A legacy record must not count as a measured zero-second run.
    rec = load_json(paths[0]); rec.pop("seconds"); save_json(rec, paths[0])
    row = tableA2(cfg, ["Toy"]).set_index("Model").loc[name]
    assert row["Timed runs"] == 1 and not row["Timing complete"]
    assert np.isnan(row["Seconds mean"]) and np.isnan(row["Seconds sd"])
    # Conflicting counts or configs cannot be silently summarized.
    rec["size"] += 1; save_json(rec, paths[0])
    with pytest.raises(ValueError, match="inconsistent configurations or model sizes"):
        tableA2(cfg, ["Toy"])
