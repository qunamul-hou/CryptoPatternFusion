"""Check a completed deep artifact and summarize every fixed seed, without PyTorch."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from cpf.costs import decompose
from cpf.data import sha256, utc_ms
from cpf.evaluate import probability_metrics
from cpf.experiment import write_json


def verify(output, root):
    if json.loads((output / "status.json").read_text()).get("status") != "completed":
        raise ValueError("Only completed runs may be summarized")
    config = json.loads((output / "config.json").read_text())
    settings = json.loads((output / "deep_config.json").read_text())
    baseline = json.loads((output / "baseline_manifest.json").read_text())
    for name, expected in baseline["files_sha256"].items():
        if sha256((root / baseline["run_dir"] / name).read_bytes()) != expected:
            raise ValueError(f"Baseline changed: {name}")
    for name, expected in json.loads((output / "source_hashes.json").read_text()).items():
        if sha256((root / "src/cpf" / name).read_bytes()) != expected:
            raise ValueError(f"Training source differs: {name}")
    for item in json.loads((output / "data_manifest.json").read_text())["objects"]:
        if sha256((root / item["path"]).read_bytes()) != item["sha256"]:
            raise ValueError(f"Raw input changed: {item['path']}")
    events = pd.read_csv(output / "events.csv.gz")
    fit = json.loads((output / "fit_manifest.json").read_text())
    train = events.partition.eq("train")
    for field, mask in (("scaler_fit_ids_sha256", train), ("supervised_fit_ids_sha256", train & events.label.notna())):
        if sha256("\n".join(events.loc[mask, "sample_id"]).encode()) != fit[field]:
            raise ValueError("Fit sample identity differs from training-only manifest")
    for part, interval in config["splits"].items():
        subset = events[events.partition == part]
        left, right = map(utc_ms, interval)
        if subset.empty or not ((subset.source_start_ms >= left) & (subset.max_label_end_ms < right)
                                & (subset.feature_available_max_ms <= subset.decision_time_ms)).all():
            raise ValueError("Input history, availability or label crosses a partition boundary")
    original_metrics = json.loads((root / baseline["run_dir"] / "metrics.json").read_text())
    table = pd.read_csv(output / "comparison.csv")
    metrics = json.loads((output / "metrics.json").read_text())
    if set(metrics) != {str(s) for s in settings["seeds"]} or set(table.model) != {"tab_lr", "tcn"}:
        raise ValueError("Missing or unexpected model/seed")
    expected_rows = 2 * len(config["slippage_bps_per_side"]) * (1 + len(settings["seeds"]))
    if len(table) != expected_rows or table.duplicated(["partition", "model", "seed", "slip_bps_per_side"]).any():
        raise ValueError("Incomplete or duplicate comparisons")
    cost_rows = []
    for seed in settings["seeds"]:
        history = json.loads((output / f"seed{seed}_history.json").read_text())
        if [h["epoch"] for h in history] != list(range(1, settings["epochs"] + 1)):
            raise ValueError("Incomplete epoch budget")
        best = min(history, key=lambda h: h["validation_log_loss"])
        selected = table[(table.model == "tcn") & table.seed.eq(seed)]
        if not selected.selected_epoch.eq(best["epoch"]).all() or not (output / f"seed{seed}_best.pt").is_file():
            raise ValueError("Checkpoint was not selected by validation alone")
        for part in ("validation", "dev_eval"):
            part_events = events[events.partition == part].reset_index(drop=True)
            prediction = pd.read_csv(output / f"{part}_tcn_seed{seed}_predictions.csv.gz")
            if not prediction.sample_id.equals(part_events.sample_id):
                raise ValueError("Prediction order/identity differs from event order")
            measured = probability_metrics(part_events.label.to_numpy(), prediction[["p_down", "p_neutral", "p_up"]].to_numpy())
            stored = metrics[str(seed)][part]
            for name in ("log_loss", "macro_f1", "mcc", "brier_sum_3classes", "ece_10bins"):
                if not np.isclose(measured[name], stored[name], atol=1e-9, rtol=0):
                    raise ValueError(f"Stored probability metric differs: {name}")
            if part == "validation" and not np.isclose(measured["log_loss"], best["validation_log_loss"], atol=1e-9, rtol=0):
                raise ValueError("Selected predictions disagree with validation checkpoint history")
            if sorted(s["slip_bps_per_side"] for s in stored["backtests"]) != sorted(config["slippage_bps_per_side"]):
                raise ValueError("Missing cost scenario")
            for stats in stored["backtests"]:
                slip = stats["slip_bps_per_side"]
                stem = f"{part}_tcn_seed{seed}_slip{slip:g}"
                try:
                    ledger = pd.read_csv(output / f"{stem}_trades.csv")
                except pd.errors.EmptyDataError:
                    ledger = pd.DataFrame()
                if stats["fee_bps_per_side"] != config["fee_bps_per_side"]:
                    raise ValueError("Fees differ from fixed configuration")
                components = decompose(ledger, stats)
                curve = pd.read_csv(output / f"{stem}_equity.csv.gz", index_col=0).equity
                left, right = map(utc_ms, config["splits"][part])
                if len(curve) != (right - left) // 60000 + 1 or not np.isfinite(curve).all() or (curve <= 0).any():
                    raise ValueError("Incomplete or invalid equity curve")
                drawdown = (1 - curve / curve.cummax()).max()
                if not np.isclose(curve.iloc[0], 1) or not np.isclose(curve.iloc[-1], 1 + stats["net_return"], atol=1e-10, rtol=0):
                    raise ValueError("Equity endpoints differ from stored return")
                if not np.isclose(drawdown, stats["max_drawdown_minute_close"], atol=1e-10, rtol=0):
                    raise ValueError("Drawdown differs from saved equity curve")
                row = selected[(selected.partition == part) & selected.slip_bps_per_side.eq(slip)]
                reference = table[(table.model == "tab_lr") & table.partition.eq(part) & table.slip_bps_per_side.eq(slip)]
                if len(row) != 1 or len(reference) != 1 or not np.isclose(row.log_loss.iloc[0], measured["log_loss"], atol=1e-9, rtol=0):
                    raise ValueError("Comparison row differs from probability file")
                old = original_metrics[part]["tab_lr"]
                old_stats = next(s for s in old["backtests"] if s["slip_bps_per_side"] == slip)
                if not np.isclose(reference.log_loss.iloc[0], old["log_loss"], atol=1e-9, rtol=0) or not np.isclose(reference.net_return.iloc[0], old_stats["net_return"], atol=1e-10, rtol=0):
                    raise ValueError("Reference table differs from the frozen CPU baseline")
                if not np.isclose(row.delta_ll_vs_tab_lr.iloc[0], reference.log_loss.iloc[0] - measured["log_loss"], atol=1e-9, rtol=0):
                    raise ValueError("Improvement sign/value differs from fixed baseline")
                if row.trade_count.iloc[0] != stats["trade_count"] or not np.isclose(row.net_return.iloc[0], stats["net_return"], atol=1e-10, rtol=0):
                    raise ValueError("Comparison trade count/return differs from ledger")
                cost_rows.append({"seed": seed, "partition": part, "slip_bps_per_side": slip, **components,
                                  "trade_count": stats["trade_count"]})
    pd.DataFrame(cost_rows).to_csv(output / "verified_cost_components.csv", index=False)
    primary_slip = 2.0 if 2.0 in config["slippage_bps_per_side"] else config["slippage_bps_per_side"][0]
    display = table[(table.partition == "dev_eval") & table.slip_bps_per_side.eq(primary_slip)].copy()
    if set(display[display.model == "tcn"].seed) != set(settings["seeds"]):
        raise ValueError("The report must include every predeclared seed")
    display["net_return_percent"] = 100 * display.net_return
    display.to_csv(output / "verified_seed_summary.csv", index=False)
    trained = display[display.model == "tcn"]
    result = {"status": "verified", "seeds": settings["seeds"], "epochs_each": settings["epochs"],
              "prediction_sets": 2 * len(settings["seeds"]), "trade_ledgers": len(cost_rows),
              "tcn_mean_log_loss": float(trained.log_loss.mean()),
              "tcn_seed_sd_log_loss": float(trained.log_loss.std(ddof=1)) if len(trained) > 1 else None,
              "tcn_mean_delta_ll_vs_tab_lr": float(trained.delta_ll_vs_tab_lr.mean()),
              "tcn_mean_net_return_percent": float(trained.net_return_percent.mean()),
              "verification_code_sha256": sha256(Path(__file__).read_bytes()),
              "scope": "one development fold; seed averages are not an ensemble, independent time folds or significance evidence",
              "files_sha256": {p.name: sha256(p.read_bytes()) for p in sorted(output.iterdir())
                               if p.is_file() and p.name != "verification.json"}}
    write_json(output / "verification.json", result)
    print(display[["model", "seed", "selected_epoch", "log_loss", "delta_ll_vs_tab_lr", "net_return_percent", "trade_count"]].to_string(index=False))
    print(json.dumps({k: v for k, v in result.items() if k != "files_sha256"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    verify(args.run_dir.resolve(), Path(__file__).resolve().parents[1])
