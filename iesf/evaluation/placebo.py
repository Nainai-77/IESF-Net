"""Pre-specified random-walk placebo; does not use empirical prices or text as predictors."""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
from ..data.dataset import MarketData
from ..data.prices import price_file, load_prices, make_partition, numeric_features
from ..decomposition.ceemdan import build_origin_archive
from ..decomposition.grouping import fit_grouping, component_archive
from ..experiments.runner import build_model
from ..training.trainer import fit, forecast_frame
from ..utils import ensure_dir, get_device, save_json, set_seed
from .metrics import rmse
from .stats import dm_test

SIGMA = {"Hubei": 1.037, "Guangdong": 1.348}


def random_walk_placebo(cfg, market, walk_seed=20261130):
    """Reuse actual calendar/partition only. Innovations are iid N(0,sigma²).

    Population SD is fixed ex ante, not rescaled to the realised path. Same one-step
    history, training-only grouping and scaling. Numeric uses configured defaults
    (no retuning on placebo outcomes); all configured evaluation seeds are reported.
    """
    if market not in SIGMA:
        raise ValueError(f"Placebo sigma not specified for {market}")
    raw = load_prices(price_file(Path(cfg["paths"]["raw_dir"]), market))
    dates = raw["date"].to_numpy(dtype="datetime64[D]")
    T = len(dates)
    part = make_partition(T, cfg["markets"][market], int(cfg["reserve"]))
    sigma = SIGMA[market]
    # Market-specific independent streams; reproducible without Python's salted hash.
    rng = np.random.default_rng(np.random.SeedSequence([int(walk_seed), list(SIGMA).index(market)]))
    increments = rng.normal(0.0, sigma, size=T - 1)
    y = 100.0 + np.r_[0.0, np.cumsum(increments)]
    df = pd.DataFrame({"date": dates, "close": y, "volume": np.zeros(T), "turnover": np.zeros(T)})
    dcfg = cfg["decomposition"]
    archive = build_origin_archive(y, dcfg, market=f"placebo_{market}", dates=dates)
    R = component_archive(archive, fit_grouping(archive, part.train_end, dcfg["grouping"]))
    md = MarketData(market, dates, {"close": y, "X_raw": numeric_features(df), "R": R}, part)
    data = md.tensors(get_device(cfg["optim"].get("device", "auto")))
    hp = dict(cfg["iesf"]["defaults"])
    ix = part.targets("test")
    persistence = (y[ix-1] - y[ix])**2
    losses, rows = [], []
    out = ensure_dir(Path(cfg["paths"]["output_dir"]) / "audit" / "placebo" / market / f"walk{walk_seed}")
    for seed in cfg["seeds"]["evaluation"]:
        set_seed(int(seed))
        model = build_model(cfg, "Numeric", hp, md)
        res = fit(model, data, hp, cfg["optim"], int(seed))
        if not np.isfinite(res.best_val_rmse):
            raise RuntimeError("Placebo training did not yield a finite validation checkpoint")
        f = forecast_frame(res.model, data, "test", {"model": "Numeric", "seed": seed}, dates)
        f.to_csv(out / f"seed{seed}_test_predictions.csv", index=False)
        sq = (f["prediction"].to_numpy() - f["actual"].to_numpy())**2
        losses.append(sq)
        rows.append({"seed": int(seed), "Numeric RMSE": float(np.sqrt(sq.mean())),
                     "Persistence RMSE": float(np.sqrt(persistence.mean())), **dm_test(persistence, sq)})
    if not rows:
        raise ValueError("No configured evaluation seeds")
    frame = pd.DataFrame(rows)
    frame.to_csv(out / "per_seed.csv", index=False)
    rm = frame["Numeric RMSE"].to_numpy()
    report = {"market": market, "walk_seed": int(walk_seed), "sigma": sigma,
              "realised_increment_sd": float(increments.std(ddof=1)), "initial_level": 100.0,
              "innovation_distribution": "iid Gaussian, zero drift", "volume_turnover": "zero",
              "numeric_hyperparameters": hp, "n_runs": len(rows), "seeds": list(cfg["seeds"]["evaluation"]),
              "Numeric RMSE mean": float(rm.mean()), "Numeric RMSE sd": float(rm.std(ddof=1)) if len(rm)>1 else None,
              "Persistence RMSE": float(np.sqrt(persistence.mean())),
              "DM on date-wise mean squared losses": dm_test(persistence, np.stack(losses).mean(axis=0)),
              "max_abs_observed_reconstruction_error": float(np.max(np.abs(R.sum(axis=1)-y))),
              "first_test_target": str(dates[ix[0]]), "last_test_target": str(dates[ix[-1]])}
    save_json(report, out / "summary.json")
    return report
