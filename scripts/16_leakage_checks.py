"""Leakage checks on the decomposition, the partitions, the training statistics and the trained models.

* CEEMDAN: sampled origins of every split are re-decomposed from their own price prefix and
  compared with the archive the models read; two test origins are re-decomposed again with
  random-walk future prices; the grouping is refitted on training origins only, with and
  without perturbed later frequencies; call sites of the full-sample (Figure 3) decomposition.
* Partitions: full date index of every market and the ordering assertions.
* Statistics: training statistics with validation and test rows replaced by noise.
* Checkpoints: every saved core-model checkpoint is reloaded and its saved forecasts are
  reproduced; for the designated seed, all inputs at and after three cut points are replaced
  by noise and the forecasts of earlier targets are compared.

Writes to the configured output directory under audit/: {Market}_date_index.csv, {Market}_decomposition_recheck.csv and
leakage_checks.json.
"""
from pathlib import Path

import pandas as pd
from _common import ROOT, config_from, parser

from iesf.config import market_names
from iesf.evaluation import leakage as L
from iesf.evaluation.forecasts import seeds_available
from iesf.experiments.runner import run_dir
from iesf.utils import ensure_dir, get_logger, save_json

LOG = get_logger("audit")

if __name__ == "__main__":
    p = parser(__doc__)
    p.add_argument("--origins-per-split", type=int, default=10)
    p.add_argument("--models", nargs="*", default=["Numeric", "IESF-Net", "Bidirectional"])
    p.add_argument("--skip-decomposition", action="store_true")
    p.add_argument("--forecast-atol", type=float, default=1e-5, help="absolute native-unit tolerance for checkpoint/perturbation comparisons")
    p.add_argument("--placebo", action="store_true", help="Run isolated random-walk placebo (Hubei/Guangdong) instead of standard audit")
    p.add_argument("--placebo-seed", type=int, default=20261130)
    a = p.parse_args()
    cfg = config_from(a)
    out = ensure_dir(Path(cfg["paths"]["output_dir"]) / "audit")
    if a.placebo:
        from iesf.evaluation.placebo import random_walk_placebo, SIGMA
        markets = a.markets if a.markets is not None else [m for m in SIGMA if m in cfg["markets"]]
        if not markets:
            p.error("No supported placebo markets in configuration")
        reports = [random_walk_placebo(cfg, m, a.placebo_seed) for m in markets]
        save_json(reports, out / f"placebo_summary_walk{a.placebo_seed}.json")
        raise SystemExit(0)
    designated = int(cfg["seeds"]["designated"])
    if not 0 < a.forecast_atol < float("inf"):
        p.error("forecast-atol must be positive and finite")
    report = {"forecast_absolute_tolerance": a.forecast_atol, "full_sample_decomposition_call_sites": L.full_sample_call_sites(ROOT / "iesf"), "markets": {}}
    for m in a.markets or market_names(cfg):
        rep = {}
        idx, rep["partition"] = L.partition_audit(cfg, m)
        idx.to_csv(out / f"{m}_date_index.csv", index=False)
        rep["statistics"] = L.statistics_check(cfg, m)
        if not a.skip_decomposition:
            LOG.info("%s: re-decomposing sampled origins", m)
            dec, rep["decomposition"] = L.decomposition_check(cfg, m, a.origins_per_split)
            dec.to_csv(out / f"{m}_decomposition_recheck.csv", index=False)
        rep["decomposition_status"] = "not_run" if a.skip_decomposition else "checked"
        rep["checkpoints"] = []
        rep["missing_checkpoints"] = []
        for model in a.models:
            for seed in seeds_available(cfg, m, model):
                if not (run_dir(cfg, "checkpoints", m, model) / f"seed{seed}.pt").exists():
                    rep["missing_checkpoints"].append({"model": model, "seed": seed})
                    continue
                LOG.info("%s | %s | seed %s: checkpoint check", m, model, seed)
                rep["checkpoints"].append(L.model_causality_check(cfg, m, model, int(seed), perturb=int(seed) == designated))
        dec = rep.get("decomposition")
        rep["decomposition_pass"] = None if dec is None else bool(
            dec["archive_close_equals_observed_prices"] and dec["sampled_origins"] == dec["sampled_origins_reproduced"]
            and dec["max_abs_change_from_future_perturbation"] is not None
            and dec["max_abs_change_from_future_perturbation"] <= 1e-9
            and max(dec[k] for k in ("stored_centres_minus_training_refit", "training_refit_change_when_later_frequencies_perturbed",
                                     "model_components_minus_causal_archive", "components_file_minus_causal_archive", "max_abs_reconstruction_error")) <= 1e-8)
        st = rep["statistics"]
        rep["statistics_pass"] = bool(st["max_change_when_validation_and_test_rows_perturbed"] == 0
                                      and st["max_change_when_training_rows_perturbed_control"] > 0
                                      and st["lexical_fit_latest_availability_not_after_last_training_cutoff"] is not False)
        rep["checkpoint_status"] = "not_run" if not rep["checkpoints"] else "checked_available_checkpoints"
        for c in rep["checkpoints"]:
            c["within_tolerance"] = bool(max(c["max_abs_diff_vs_saved_val_forecasts"], c["max_abs_diff_vs_saved_test_forecasts"],
                                             *[r["max_abs_change_targets_up_to_cut"] for r in c.get("cuts", [])]) <= a.forecast_atol)
        report["markets"][m] = rep
    save_json(report, out / "leakage_checks.json")
    rows = [{**{k: v for k, v in c.items() if k != "cuts"}, **cut} for r in report["markets"].values()
            for c in r["checkpoints"] for cut in (c.get("cuts") or [{}])]
    pd.DataFrame(rows).to_csv(out / "checkpoint_checks.csv", index=False)
    LOG.info("-> %s", out)
    if any(r["decomposition_pass"] is False or not r["statistics_pass"] or any(not c["within_tolerance"] for c in r["checkpoints"]) for r in report["markets"].values()):
        raise SystemExit(1)
