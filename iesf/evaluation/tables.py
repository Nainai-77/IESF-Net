"""Builders of the result tables (Tables 7-16, C1-C2, A2 and the core repeat evaluations)."""
from __future__ import annotations

import json
import numpy as np
import pandas as pd

from ..experiments.registry import LABELS, SHORT_LABELS
from ..experiments.runner import run_dir
from ..utils import load_json
from . import metrics as M
from .forecasts import load_runs, load_series
from .stats import circular_block_indices, dm_test, holm

F = "IESF-Net"
CCER_START_BY_MARKET = {"Hubei": "2025-02-05", "Guangdong": "2025-02-06"}
QUIET_MODELS = ("Numeric", "Abl-NoMemory", "Rep-PIIAttr", "Bidirectional", "IESF-Net")
COMPONENT_MODELS = (
    "IESF-Net", "Abl-NoText-S1", "Abl-NoText-S2", "Abl-NoText-S3",
    "Win-Uniform30", "Abl-Uniform30-NoText-S1", "Abl-Uniform30-NoText-S2",
    "Abl-Uniform30-NoText-S3",
)

# Repeated-run summaries and date-wise averaged losses are different estimands.
# Never treat a single available run as a five-seed experiment.
METRIC_COLS = ("RMSE", "MAE", "MSE", "sMAPE", "R2", "DA")


def _checked_run(df: pd.DataFrame) -> pd.DataFrame:
    required = {"target_index", "prediction", "actual", "origin_price"}
    if df.empty or not required.issubset(df.columns):
        raise ValueError("Empty forecast or missing required forecast columns")
    out = df.copy()
    for col in required:
        out[col] = pd.to_numeric(out[col], errors="raise")
        if not np.isfinite(out[col]).all():
            raise ValueError(f"Non-finite forecast field: {col}")
    if out["target_index"].duplicated().any():
        raise ValueError("Duplicate forecast target_index")
    if not np.equal(out["target_index"], np.floor(out["target_index"])).all():
        raise ValueError("Non-integer forecast target_index")
    return out.sort_values("target_index").reset_index(drop=True)


def _same_targets(a: pd.DataFrame, b: pd.DataFrame) -> None:
    if not np.array_equal(a["target_index"], b["target_index"]):
        raise ValueError("Forecast runs use different target calendars")
    for col in ("actual", "origin_price"):
        if not np.allclose(a[col], b[col], rtol=1e-10, atol=1e-10):
            raise ValueError(f"Forecast runs disagree on {col}")
    for col in ("target_date", "origin_date", "origin_index"):
        if col in a and col in b and not np.array_equal(a[col], b[col]):
            raise ValueError(f"Forecast runs disagree on {col}")


def _checked_runs(runs: list[pd.DataFrame]) -> list[pd.DataFrame]:
    out = [_checked_run(r) for r in runs]
    seen = set()
    for r in out:
        _same_targets(out[0], r)
        if "seed" in r:
            if r["seed"].isna().any() or r["seed"].nunique() != 1:
                raise ValueError("Each forecast file must contain exactly one seed")
            seed = str(r["seed"].iloc[0])
            if seed in seen:
                raise ValueError(f"Duplicate forecast seed: {seed}")
            seen.add(seed)
    return out


def _read_runs(cfg, market, model, average=True):
    if average:
        runs = load_runs(cfg, market, model)
    else:
        one = load_series(cfg, market, model)
        runs = [] if one is None else [one]
    runs = _checked_runs(runs)
    if average and runs and cfg.get("evaluation", {}).get("require_complete_seeds", False):
        deterministic = cfg.get("benchmarks", {}).get(model, {}).get("stochastic") is False
        expected = {"deterministic"} if deterministic else {str(s) for s in cfg["seeds"]["evaluation"]}
        observed = {str(r["seed"].iloc[0]) for r in runs if "seed" in r}
        if len(runs) != len(expected) or observed != expected:
            raise ValueError(f"{market}/{model}: incomplete or unexpected seeds; expected {sorted(expected)}, got {sorted(observed)}")
    return runs


def _metrics_of(df: pd.DataFrame) -> dict:
    return M.all_metrics(df["prediction"], df["actual"], df["origin_price"])


def _fmt(mean, sd=None, nd=3) -> str:
    if mean is None or not np.isfinite(mean):
        return "—"
    return f"{mean:.{nd}f}" if sd is None or not np.isfinite(sd) else f"{mean:.{nd}f} ± {sd:.{nd}f}"


def _summarize_runs(runs: list[pd.DataFrame]) -> dict:
    """Compute metrics per run, then the arithmetic mean and sample SD (ddof=1)."""
    runs = _checked_runs(runs)
    if not runs:
        raise ValueError("Cannot summarize zero forecast runs")
    per = pd.DataFrame([_metrics_of(r) for r in runs])
    out = {"runs": len(runs), "N": int(per["N"].iloc[0]),
           "seed_ids": ", ".join(str(r["seed"].iloc[0]) for r in runs) if all("seed" in r for r in runs) else ""}
    for col in METRIC_COLS:
        vals = per[col].to_numpy(dtype=float)
        # Do not silently omit runs with undefined metrics (e.g. constant-target R2).
        out[col] = float(vals.mean()) if np.isfinite(vals).all() else np.nan
        out[f"{col}_sd"] = float(vals.std(ddof=1)) if len(vals) > 1 and np.isfinite(vals).all() else np.nan
    out["RMSE_by_seed"] = json.dumps({str(r["seed"].iloc[0]) if "seed" in r else str(i): float(per.iloc[i]["RMSE"]) for i, r in enumerate(runs)})
    base = runs[0]
    persistence_rmse = M.rmse(base["origin_price"], base["actual"])
    out["Relative_RMSE"] = out["RMSE"] / persistence_rmse if persistence_rmse > 0 else np.nan
    out["Relative_RMSE_sd"] = out["RMSE_sd"] / persistence_rmse if persistence_rmse > 0 else np.nan
    return out


def _mean_squared_losses(runs):
    """Average squared errors within target date, not forecasts or per-run RMSEs."""
    return np.stack([(r["prediction"] - r["actual"]).to_numpy() ** 2 for r in runs]).mean(axis=0)


def _loss_matrix(runs):
    return np.stack([(r["prediction"] - r["actual"]).to_numpy(dtype=float) ** 2 for r in runs])


def _matched_runs(ref_runs, target_runs):
    """Pair stochastic runs by seed; a single fixed reference is broadcast explicitly."""
    if len(ref_runs) == 1:
        return ref_runs * len(target_runs), target_runs
    if len(target_runs) == 1:
        return ref_runs, target_runs * len(ref_runs)
    def keyed(runs):
        if not all("seed" in r for r in runs):
            raise ValueError("Seed labels required to pair repeated runs")
        return {str(r["seed"].iloc[0]): r for r in runs}
    a, b = keyed(ref_runs), keyed(target_runs)
    if a.keys() != b.keys():
        raise ValueError("Paired models use different evaluation seeds")
    keys = sorted(a)
    return [a[k] for k in keys], [b[k] for k in keys]


def _mean_sd(values):
    v = np.asarray(values, dtype=float)
    if not len(v) or not np.isfinite(v).all():
        return np.nan, np.nan
    return float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else np.nan


def _paired_metric_change(ref_runs, target_runs, metric="RMSE"):
    _same_targets(ref_runs[0], target_runs[0])
    a, b = _matched_runs(ref_runs, target_runs)
    return _mean_sd([_ratio_change(_metrics_of(y)[metric], _metrics_of(x)[metric]) for x, y in zip(a, b)])


def _bootstrap_run_reduction(ref_runs, target_runs, n_boot, block, seed, labels=None, select=None):
    """Paired block bootstrap of arithmetic mean of seed-level RMSE reductions."""
    _same_targets(ref_runs[0], target_runs[0])
    ref_runs, target_runs = _matched_runs(ref_runs, target_runs)
    a, b = _loss_matrix(ref_runs), _loss_matrix(target_runs)
    n = a.shape[1]
    keep = np.ones(n, dtype=bool) if labels is None else np.asarray(labels) == select
    def reduction(ix):
        if len(ix) == 0:
            return np.nan, np.nan
        ra, rb = np.sqrt(a[:, ix].mean(axis=1)), np.sqrt(b[:, ix].mean(axis=1))
        return _mean_sd([_ratio_change(y, x) for x, y in zip(ra, rb)])
    point, sd = reduction(np.flatnonzero(keep))
    rng = np.random.default_rng(seed)
    draws = []
    if keep.any():
        for _ in range(int(n_boot)):
            ix = circular_block_indices(n, int(block), rng)
            z, _ = reduction(ix[keep[ix]])
            if np.isfinite(z):
                draws.append(z)
    lo, hi = np.percentile(draws, [2.5, 97.5]) if draws else (np.nan, np.nan)
    return {"reduction": point, "reduction_sd": sd, "ci_low": float(lo), "ci_high": float(hi), "N": int(keep.sum())}


def _paired_arrays(ref_runs, target_runs):
    _same_targets(ref_runs[0], target_runs[0])
    return _mean_squared_losses(ref_runs), _mean_squared_losses(target_runs)


def _adjust_p(df):
    if not df.empty:
        p = df["p"].to_numpy(dtype=float)
        valid = np.isfinite(p) & (p >= 0) & (p <= 1)
        adj = holm(np.where(valid, p, 1.0))
        df["Adj. p"] = np.where(valid, adj, np.nan)
    return df


def _ratio_change(target, reference, increase=False):
    if not np.isfinite(target) or not np.isfinite(reference) or reference <= 0:
        return np.nan
    return 100.0 * ((target / reference - 1.0) if increase else (1.0 - target / reference))


# ------------------------------------------------------------------------------------------- Table 7
def table7(cfg: dict, markets: list[str]) -> pd.DataFrame:
    """Table 7: Report Mean ± SD across available runs; deterministic/single runs have no SD."""
    rows = []
    for mk in markets:
        for model in ["Numeric", F]:
            runs = _read_runs(cfg, mk, model)
            if runs:
                rows.append({"Market": mk, "Group": "multiscale", "Model": model, **_summarize_runs(runs)})
        families = cfg["experiments"]["families"]
        for group, models in (("numerical benchmark", families["benchmarks"]), ("external benchmark", families.get("external", []))):
            for model in models:
                runs = _read_runs(cfg, mk, model)
                if runs:
                    rows.append({"Market": mk, "Group": group, "Model": model, **_summarize_runs(runs)})
    return pd.DataFrame(rows)


def format_table7(t7: pd.DataFrame) -> pd.DataFrame:
    out = []
    for r in t7.to_dict("records"):
        f = lambda c, nd=3: _fmt(r.get(c), r.get(f"{c}_sd"), nd)
        out.append({
            "Market": r["Market"],
            "Group": r.get("Group", ""),
            "Model": r["Model"],
            "Runs": r.get("runs", 1),
            "RMSE": f("RMSE"),
            "Relative_RMSE": f("Relative_RMSE"),
            "MAE": f("MAE"),
            "sMAPE (%)": f("sMAPE"),
            "R2": f("R2"),
            "DA (%)": f("DA", 2),
        })
    return pd.DataFrame(out)


# ------------------------------------------------------------------------------------ paired helper
def paired_family(cfg: dict, market: str, references: list[str], target: str = F, average_benchmarks: bool = True,
                  boot_seed: int = 0, family: str = "") -> pd.DataFrame:
    """Date-paired DM on within-date mean squared losses; reduction/CI use mean seed-level RMSE reductions.

    By default both sides use all available runs; actual counts are reported.
    With average_benchmarks=False, non-benchmark references use the designated run.
    Missing forecasts are not silently replaced with another seed.
    """
    bench = set(cfg["experiments"]["families"]["benchmarks"])
    f_runs = _read_runs(cfg, market, target)
    if not f_runs:
        return pd.DataFrame()
    ev = cfg["evaluation"]
    rows = []
    for ref in references:
        r_runs = _read_runs(cfg, market, ref, average=average_benchmarks or ref in bench)
        if not r_runs:
            continue
        a, b = _paired_arrays(r_runs, f_runs)
        dm = dm_test(a, b)
        bs = _bootstrap_run_reduction(r_runs, f_runs, ev["bootstrap_resamples"], ev["bootstrap_block"], seed=boot_seed)
        rows.append({
            "Reference": SHORT_LABELS.get(ref, ref),
            "model": ref,
            "Family": family,
            "Reduction (%)": bs["reduction"],
            "Reduction (%)_sd": bs["reduction_sd"],
            "CI low": bs["ci_low"],
            "CI high": bs["ci_high"],
            "DM": dm["DM"],
            "p": dm["p"],
            "lag": dm["lag"],
            "N": len(a),
            "Target runs": len(f_runs),
            "Reference runs": len(r_runs),
        })
    return _adjust_p(pd.DataFrame(rows))


def tables9_10(cfg: dict, market: str) -> pd.DataFrame:
    """Numeric baseline and architectural controls (Holm within the eight controlled comparisons)."""
    return paired_family(cfg, market, cfg["experiments"]["families"]["controls"],
                         boot_seed=int(cfg["seeds"]["bootstrap_main"].get(market, 0)), family="Controls")


def tables_c(cfg: dict, market: str) -> pd.DataFrame:
    """Appendix C: IESF-Net vs the numerical benchmarks (losses averaged over runs within date)."""
    return paired_family(cfg, market, cfg["experiments"]["families"]["benchmarks"],
                         boot_seed=int(cfg["seeds"]["bootstrap_main"].get(market, 0)) + 500, family="Benchmarks")


# ------------------------------------------------------------------------------------------- Table 8
def table8(cfg: dict, market: str) -> pd.DataFrame:
    """Numerical benchmarks vs Persistence: MSE reduction and Holm-adjusted DM probabilities."""
    p_runs = _read_runs(cfg, market, "Persistence")
    rows = []
    if not p_runs:
        return pd.DataFrame()
    for model in cfg["experiments"]["families"]["benchmarks"]:
        if model == "Persistence":
            continue
        m_runs = _read_runs(cfg, market, model)
        if not m_runs:
            continue
        a, b = _paired_arrays(p_runs, m_runs)
        dm = dm_test(a, b)
        rows.append({
            "Market": market,
            "Model": model,
            "MSE reduction (%)": _paired_metric_change(p_runs, m_runs, "MSE")[0],
            "MSE reduction (%)_sd": _paired_metric_change(p_runs, m_runs, "MSE")[1],
            "DM": dm["DM"],
            "p": dm["p"],
            "Runs": len(m_runs),
            "Reference runs": len(p_runs),
            "N": len(a),
        })
    return _adjust_p(pd.DataFrame(rows))


# ------------------------------------------------------------------------------------------ Table 11
def table11(cfg: dict, market: str) -> pd.DataFrame:
    """Subgroup reductions of mean per-run RMSE, with date-paired bootstrap."""
    ev = cfg["evaluation"]
    f_runs = _read_runs(cfg, market, F)
    n_runs = _read_runs(cfg, market, "Numeric")
    if not f_runs or not n_runs:
        return pd.DataFrame()
    sq_r, sq_f = _paired_arrays(n_runs, f_runs)
    m = f_runs[0]
    seeds = list(cfg["seeds"]["bootstrap_subgroup"].get(market, [0, 1, 2, 3, 4]))
    B, blk = ev["bootstrap_resamples"], ev["bootstrap_block"]
    N = len(m)
    h = N // 2
    if h == 0:
        return pd.DataFrame()
    change = np.abs(m["actual"] - m["origin_price"]).to_numpy()
    thr = float(np.quantile(change, float(ev["large_change_quantile"])))
    large = np.where(change >= thr, "large", "small")
    rows = []
    full = _bootstrap_run_reduction(n_runs, f_runs, B, blk, seeds[0])
    rows.append({"Market": market, "Target subset": "Full test", **full})
    for name, sl, seed in (("First half", slice(0, h), seeds[1]), ("Second half", slice(h, N), seeds[2])):
        rows.append({"Market": market, "Target subset": name, **_bootstrap_run_reduction([r.iloc[sl] for r in n_runs], [r.iloc[sl] for r in f_runs], B, blk, seed)})
    for name, lab, seed in (("Large observed changes", "large", seeds[3]), ("Small observed changes", "small", seeds[4])):
        rows.append({"Market": market, "Target subset": name,
                     **_bootstrap_run_reduction(n_runs, f_runs, B, blk, seed, labels=large, select=lab)})
    df = pd.DataFrame(rows)
    df["threshold"] = thr
    df["Target runs"] = len(f_runs)
    df["Reference runs"] = len(n_runs)
    return df


# ----------------------------------------------------------------------- Tables 12-15 (available-run Mean ± SD)
def variant_metrics(cfg: dict, markets: list[str], variants: list[str], unify_pii_bidir: bool = True) -> pd.DataFrame:
    """Summarise actual available runs; the equivalent controls share one source.

    The compatibility argument may not disable the canonical control identity.
    """
    if not unify_pii_bidir:
        raise ValueError("Rep-PIIMemory and Bidirectional must share forecast runs")
    rows = []
    for mk in markets:
        cache = {}
        for v in variants:
            source_v = "Bidirectional" if v == "Rep-PIIMemory" else v
            if source_v not in cache:
                cache[source_v] = _read_runs(cfg, mk, source_v)
            runs = cache[source_v]
            if not runs and v == "Rep-PIIMemory":
                raise FileNotFoundError(f"Missing canonical Bidirectional forecasts for {mk}; no alias fallback")
            if runs:
                rows.append({
                    "Market": mk,
                    "Variant": v,
                    "Label": LABELS.get(v, v),
                    "Run source": source_v,
                    **_summarize_runs(runs),
                })
    return pd.DataFrame(rows)


def with_increase(df: pd.DataFrame, reference: str = F) -> pd.DataFrame:
    """Table 14/15: pair run-level RMSEs by seed and summarise percentage increases."""
    out = df.copy()
    if out.empty:
        return out
    refs = out[out["Variant"] == reference].set_index("Market")
    means, sds, estimands = [], [], []
    for _, row in out.iterrows():
        if row["Market"] not in refs.index:
            means.append(np.nan); sds.append(np.nan); estimands.append("reference unavailable")
            continue
        ref = refs.loc[row["Market"]]
        if "RMSE_by_seed" in out and pd.notna(row["RMSE_by_seed"]) and pd.notna(ref["RMSE_by_seed"]):
            a, b = json.loads(ref["RMSE_by_seed"]), json.loads(row["RMSE_by_seed"])
            if len(a) == 1:
                vals = [_ratio_change(v, next(iter(a.values())), increase=True) for v in b.values()]
            elif len(b) == 1:
                vals = [_ratio_change(next(iter(b.values())), v, increase=True) for v in a.values()]
            elif a.keys() == b.keys():
                vals = [_ratio_change(b[k], a[k], increase=True) for k in a]
            else:
                raise ValueError("Ablation and reference seed sets differ")
            mean, sd = _mean_sd(vals)
            estimands.append("paired seed-level increase")
        else:
            # Compatibility with historical aggregate-only DataFrames, not used by the revised pipeline.
            mean, sd = _ratio_change(row["RMSE"], ref["RMSE"], increase=True), np.nan
            estimands.append("ratio of aggregate means (no per-run input)")
        means.append(mean); sds.append(sd)
    out["Increase (%)"], out["Increase (%)_sd"], out["Increase estimand"] = means, sds, estimands
    return out


def format_variant_metrics(df: pd.DataFrame, include_increase: bool = False) -> pd.DataFrame:
    """Format Tables 12-15 with Mean ± SD strings ready for manuscript export."""
    out = []
    for r in df.to_dict("records"):
        f = lambda c, nd=3: _fmt(r.get(c), r.get(f"{c}_sd"), nd)
        row = {
            "Market": r["Market"],
            "Label": r["Label"],
            "Runs": r.get("runs", 1),
            "RMSE": f("RMSE"),
            "Relative_RMSE": f("Relative_RMSE"),
            "MAE": f("MAE"),
            "sMAPE (%)": f("sMAPE"),
        }
        if include_increase and "Increase (%)" in r:
            row["Increase (%)"] = _fmt(r["Increase (%)"], r.get("Increase (%)_sd"), nd=2)
        out.append(row)
    return pd.DataFrame(out)


# ------------------------------------------------------------------------------ Table 16 (available-run Mean ± SD)
def table16(cfg: dict, markets: list[str]) -> pd.DataFrame:
    """Table 16: cross-market mean and sample SD across actual available runs."""
    rows = []
    for mk in markets:
        f_runs = _read_runs(cfg, mk, F)
        n_runs = _read_runs(cfg, mk, "Numeric")
        if not f_runs or not n_runs:
            continue
        f_runs, n_runs = _checked_runs(f_runs), _checked_runs(n_runs)
        _same_targets(f_runs[0], n_runs[0])
        mf, mn = _summarize_runs(f_runs), _summarize_runs(n_runs)
        rows.append({
            "Market": mk,
            "N": mf["N"],
            "Runs": mf["runs"],
            "Numeric runs": mn["runs"],
            "IESF-Net runs": mf["runs"],
            "Numeric RMSE": mn["RMSE"],
            "Numeric RMSE_sd": mn["RMSE_sd"],
            "IESF-Net RMSE": mf["RMSE"],
            "IESF-Net RMSE_sd": mf["RMSE_sd"],
            "Numeric Relative_RMSE": mn["Relative_RMSE"],
            "Numeric Relative_RMSE_sd": mn["Relative_RMSE_sd"],
            "IESF-Net Relative_RMSE": mf["Relative_RMSE"],
            "IESF-Net Relative_RMSE_sd": mf["Relative_RMSE_sd"],
            "RMSE reduction (%)": _paired_metric_change(n_runs, f_runs, "RMSE")[0],
            "RMSE reduction (%)_sd": _paired_metric_change(n_runs, f_runs, "RMSE")[1],
            "MAE reduction (%)": _paired_metric_change(n_runs, f_runs, "MAE")[0],
            "MAE reduction (%)_sd": _paired_metric_change(n_runs, f_runs, "MAE")[1],
            "IESF-Net R2": mf["R2"],
            "IESF-Net R2_sd": mf["R2_sd"],
        })
    return pd.DataFrame(rows)


def format_table16(t16: pd.DataFrame) -> pd.DataFrame:
    out = []
    for r in t16.to_dict("records"):
        out.append({
            "Market": r["Market"],
            "N": r["N"],
            "Runs": r.get("Runs", 1),
            "Numeric runs": r.get("Numeric runs", r.get("Runs", 1)),
            "IESF-Net runs": r.get("IESF-Net runs", r.get("Runs", 1)),
            "Numeric RMSE": _fmt(r["Numeric RMSE"], r.get("Numeric RMSE_sd")),
            "IESF-Net RMSE": _fmt(r["IESF-Net RMSE"], r.get("IESF-Net RMSE_sd")),
            "Numeric Relative_RMSE": _fmt(r.get("Numeric Relative_RMSE"), r.get("Numeric Relative_RMSE_sd")),
            "IESF-Net Relative_RMSE": _fmt(r.get("IESF-Net Relative_RMSE"), r.get("IESF-Net Relative_RMSE_sd")),
            "RMSE reduction (%)": _fmt(r["RMSE reduction (%)"], r.get("RMSE reduction (%)_sd"), nd=2),
            "MAE reduction (%)": _fmt(r["MAE reduction (%)"], r.get("MAE reduction (%)_sd"), nd=2),
            "IESF-Net R2": _fmt(r["IESF-Net R2"], r.get("IESF-Net R2_sd")),
        })
    return pd.DataFrame(out)


def core_repeats(cfg: dict, markets: list[str], models=("IESF-Net", "Numeric", "Bidirectional")) -> pd.DataFrame:
    """Independent repeat evaluations of the three core models."""
    rows = []
    for mk in markets:
        for model in models:
            runs = _read_runs(cfg, mk, model)
            if len(runs) < 1:
                continue
            s = _summarize_runs(runs)
            rows.append({
                "Market": mk,
                "Model": model,
                "runs": s["runs"],
                **{f"{c}_mean": s[c] for c in METRIC_COLS},
                **{f"{c}_sd": s[f"{c}_sd"] for c in METRIC_COLS},
            })
    return pd.DataFrame(rows)


def tableA2(cfg: dict, markets: list[str]) -> pd.DataFrame:
    """Selected benchmark configurations, measured model size and per-run wall time.

    Size is read from actual run records, never inferred from width alone.
    Legacy records without timing remain usable for size, but missing times
    cannot be reported as zero or as a complete multi-seed timing summary.
    """
    from ..benchmarks.runner import benchmark_size_kind, BENCHMARK_TIMING_SCOPE, ensure_run_context

    rows = []
    families = cfg["experiments"]["families"]
    for mk in markets:
        for model in families["benchmarks"] + families.get("external", []):
            best = run_dir(cfg, "tuning", mk, model) / "best.json"
            runs = sorted(run_dir(cfg, "forecasts", mk, model).glob("seed*/run.json"))
            if not runs:
                continue
            ensure_run_context(cfg, mk)
            infos = [load_json(path) for path in runs]
            if any(x.get("market") != mk or x.get("model") != model for x in infos):
                raise ValueError(f"{mk}/{model}: run metadata identity mismatch")
            info = infos[0]
            kind = benchmark_size_kind(cfg["benchmarks"][model]["kind"])
            seeds = [str(x["seed"]) for x in infos]
            if len(set(seeds)) != len(seeds) or any(
                seed != path.parent.name[4:] for seed, path in zip(seeds, runs)
            ):
                raise ValueError(f"{mk}/{model}: inconsistent or duplicate run seeds")
            if cfg.get("evaluation", {}).get("require_complete_seeds", False):
                expected = ({"deterministic"} if not cfg["benchmarks"][model].get("stochastic")
                            else {str(x) for x in cfg["seeds"]["evaluation"]})
                if set(seeds) != expected:
                    raise ValueError(f"{mk}/{model}: incomplete or unexpected run seeds")
            if any(x["params"] != info["params"] or x["size"] != info["size"] or
                   x.get("size_kind", kind) != kind for x in infos):
                raise ValueError(f"{mk}/{model}: inconsistent configurations or model sizes")
            times = np.array([float(x["seconds"]) if x.get("seconds") is not None else np.nan
                              for x in infos], dtype=float)
            timed = np.isfinite(times) & (times >= 0)
            scopes = {x.get("seconds_scope", "unspecified") for x, ok in zip(infos, timed) if ok}
            devices = {x.get("device", "unspecified") for x, ok in zip(infos, timed) if ok}
            comparable = (timed.all() and scopes == {BENCHMARK_TIMING_SCOPE}
                          and len(devices) == 1 and "unspecified" not in devices)
            # Tuning score is a different quantity from the evaluation-run validation RMSE.
            val_runs = np.array([float(x["val_rmse"]) if x.get("val_rmse") is not None else np.nan
                                 for x in infos], dtype=float)
            val = load_json(best)["best_value"] if best.exists() else float(val_runs.mean())
            rows.append({
                "Market": mk,
                "Model": model,
                "Selected configuration": info["params"],
                "Validation RMSE": val,
                "Size": info["size"],
                "Runs": len(runs),
                "Validation RMSE source": "tuning" if best.exists() else "evaluation-run mean",
                "Size kind": kind,
                "Trainable parameters": info["size"] if kind == "trainable_parameters" else np.nan,
                "Timed runs": int(timed.sum()),
                "Seconds mean": float(times.mean()) if comparable else np.nan,
                "Seconds sd": float(times.std(ddof=1)) if comparable and len(times) > 1 else np.nan,
                "Seconds scope": ", ".join(sorted(scopes)),
                "Device": ", ".join(sorted(devices)),
                "Timing complete": bool(comparable),
            })
    return pd.DataFrame(rows)


def _subgroup_metrics(runs, mask):
    if not np.any(mask):
        return {"N": 0, "runs": len(runs), **{c: np.nan for c in ("RMSE", "MAE", "sMAPE", "RMSE_sd", "MAE_sd", "sMAPE_sd")}}
    return _summarize_runs([r.loc[mask].reset_index(drop=True) for r in runs])


def table_ccer_window(cfg: dict, markets=None, models=("Numeric", "IESF-Net", "Bidirectional")) -> pd.DataFrame:
    """Inclusive target-date windows; report actual N and flag deviations from the proposed 41/21."""
    rows = []
    windows = [("CCER 41", "2025-02-05", "2025-04-03", 41),
               ("CCER 21", "2025-03-06", "2025-04-03", 21)]
    for mk in (cfg["primary_markets"] if markets is None else markets):
        for model in models:
            runs = _read_runs(cfg, mk, model)
            if not runs:
                continue
            dates = pd.to_datetime(runs[0]["target_date"], errors="raise")
            for label, start, end, expected in windows:
                # Market-specific first date can be supplied in evaluation.ccer_start_by_market.
                if expected == 41:
                    start = cfg.get("evaluation", {}).get("ccer_start_by_market", {}).get(
                        mk, CCER_START_BY_MARKET.get(mk, start))
                mask = dates.between(pd.Timestamp(start), pd.Timestamp(end)).to_numpy()
                summary = _subgroup_metrics(runs, mask)
                rows.append({"Market": mk, "Model": model, "Window": label, "Requested start": start,
                             "Requested end": end, "Actual first target": str(dates[mask].min().date()) if mask.any() else None,
                             "Actual last target": str(dates[mask].max().date()) if mask.any() else None,
                             "Expected N": expected, "N matches": summary["N"] == expected, **summary})
    return pd.DataFrame(rows)


def table_quiet_subgroups(cfg: dict, markets=None, models=QUIET_MODELS) -> pd.DataFrame:
    """No newly available text at forecast origin within inventory; all post-inventory origins.

    This is an origin-based availability diagnostic, not a statement of absence of earlier text
    or persistent policy state. Uses the same target dates for each seed.
    """
    from ..data.dataset import MarketData
    from ..provenance import require_processed
    rows = []
    cutoff = pd.Timestamp(cfg.get("evaluation", {}).get("inventory_cutoff", "2025-11-14"))
    for mk in (cfg["primary_markets"] if markets is None else markets):
        md = None
        for model in models:
            runs = _read_runs(cfg, mk, model)
            if not runs:
                continue
            if md is None:
                md = MarketData.load(require_processed(cfg, mk))
            ix = runs[0]["target_index"].to_numpy(dtype=int)
            if not np.array_equal(ix, md.partition.targets("test")):
                raise ValueError(f"{mk}/{model}: forecast calendar differs from processed data")
            dates = pd.to_datetime(md.dates[ix - 1])
            if not np.allclose(runs[0]["actual"], md["close"][ix]) or not np.allclose(runs[0]["origin_price"], md["close"][ix-1]):
                raise ValueError("Forecast prices disagree with processed data")
            target_dates = pd.to_datetime(md.dates[ix])
            for r in runs:
                if not np.array_equal(pd.to_datetime(r["target_date"]).to_numpy(dtype="datetime64[D]"), md.dates[ix]):
                    raise ValueError(f"{mk}/{model}: target dates disagree with market calendar")
                if "origin_date" in r and not np.array_equal(pd.to_datetime(r["origin_date"]).to_numpy(dtype="datetime64[D]"), md.dates[ix - 1]):
                    raise ValueError(f"{mk}/{model}: origin dates disagree with market calendar")
            quiet = (md["doc_avail"][ix - 1] == 0) & (dates <= cutoff)
            post_origin = dates > cutoff
            post_target = target_dates > cutoff
            for name, mask in (("Within inventory, no new text", quiet), ("Post-inventory", post_origin)):
                rows.append({"Market": mk, "Model": model, "Subset": name, "Origin cutoff": str(cutoff.date()),
                             "Date basis": "origin_date",
                             "Post-inventory target N": int(post_target.sum()),
                             "Post-inventory origin N": int(post_origin.sum()),
                             "Post-cutoff targets with in-inventory origin N": int((post_target & ~post_origin).sum()),
                             "First origin": str(dates[mask].min().date()) if mask.any() else None,
                             "Last origin": str(dates[mask].max().date()) if mask.any() else None,
                             "First target": str(target_dates[mask].min().date()) if mask.any() else None,
                             "Last target": str(target_dates[mask].max().date()) if mask.any() else None,
                             **_subgroup_metrics(runs, np.asarray(mask))})
    return pd.DataFrame(rows)


def table_per_component_errors(cfg: dict, markets=None, models=COMPONENT_MODELS) -> pd.DataFrame:
    """Native-unit component and summed-price errors, computed per run before pooling."""
    rows = []
    pred_cols = [f"component_{k}_pred" for k in range(1, 5)]
    true_cols = [f"component_{k}_true" for k in range(1, 5)]
    for mk in (cfg["primary_markets"] if markets is None else markets):
        for model in models:
            runs = _read_runs(cfg, mk, model)
            if not runs:
                continue
            if not set(pred_cols + true_cols).issubset(runs[0]):
                raise ValueError(f"{mk}/{model}: missing native component columns; regenerate forecasts")
            ref = runs[0][true_cols].to_numpy(dtype=float)
            for r in runs:
                if not set(pred_cols + true_cols).issubset(r):
                    raise ValueError(f"{mk}/{model}: missing native component columns; regenerate forecasts")
                if not np.isfinite(r[pred_cols + true_cols].to_numpy(dtype=float)).all() or not np.allclose(ref, r[true_cols]):
                    raise ValueError("Invalid or inconsistent component targets")
            for k, label in enumerate(["Scale 1", "Scale 2", "Scale 3", "Scale 4", "Total reconstruction"]):
                per = []
                for r in runs:
                    pred, true = (r[pred_cols[k]], r[true_cols[k]]) if k < 4 else (r[pred_cols].sum(axis=1), r["actual"])
                    per.append([M.rmse(pred, true), M.mae(pred, true), M.smape(pred, true)])
                per = np.asarray(per)
                row = {"Market": mk, "Model": model, "Component": label, "runs": len(runs), "N": len(ref)}
                for j, c in enumerate(("RMSE", "MAE", "sMAPE")):
                    row[c] = float(per[:, j].mean())
                    row[c + "_sd"] = float(per[:, j].std(ddof=1)) if len(runs) > 1 else np.nan
                if k == 4:
                    row["Max forecast sum discrepancy"] = max(float(np.max(np.abs(r[pred_cols].sum(axis=1)-r["prediction"]))) for r in runs)
                    row["Max observed reconstruction error"] = max(float(np.max(np.abs(r[true_cols].sum(axis=1)-r["actual"]))) for r in runs)
                rows.append(row)
    return pd.DataFrame(rows)


def table_external_comparisons(cfg: dict, market: str) -> pd.DataFrame:
    return paired_family(cfg, market, cfg["experiments"]["families"].get("external", []),
                         boot_seed=int(cfg["seeds"]["bootstrap_main"].get(market, 0)) + 1000, family="External")
