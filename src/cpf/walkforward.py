"""Bounded monthly development folds, reusable runs and paired date-block comparisons."""
import copy
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn

from .data import download, manifest_path, sha256, utc_ms
from .experiment import run, validate, write_json

MODELS = ("prior", "tab_lr", "seq_lr", "histgb", "pca_lr", "fusion_lr")
CANDIDATES = ("pca_lr", "fusion_lr")
CORE_FILES = ("data.py", "events.py", "evaluate.py", "experiment.py")


def build_plan(suite, root):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", suite["suite_id"]):
        raise ValueError("suite_id may contain letters, digits, underscores and hyphens")
    if not isinstance(suite["fold_count"], int) or not 2 <= suite["fold_count"] <= 10:
        raise ValueError("Use 2 to 10 monthly development folds")
    if suite["block_days"] < 1 or suite["bootstrap_repetitions"] < 1:
        raise ValueError("Block length and bootstrap repetitions must be positive")
    first = pd.Timestamp(suite["first_train_month"])
    if first.day != 1 or first != first.normalize():
        raise ValueError("first_train_month must be a calendar month boundary")
    bases = []
    for name in suite["base_configs"]:
        path = Path(name)
        if path.is_absolute() or ".." in path.parts:
            raise ValueError("Base config paths must stay inside the project")
        base = json.loads((root / path).read_text())
        validate(base)
        bases.append(base)
    if {b["symbol"] for b in bases} != {"BTCUSDT", "ETHUSDT", "SOLUSDT"} or len(bases) != 3:
        raise ValueError("This suite requires exactly BTC, ETH and SOL")
    shared = lambda c: {k: v for k, v in c.items() if k not in ("protocol_id", "symbol", "manifest_path")}
    if any(shared(b) != shared(bases[0]) for b in bases[1:]):
        raise ValueError("Assets must share the same dates, labels, models and cost settings")
    plan = []
    for index in range(suite["fold_count"]):
        bounds = [(first + pd.DateOffset(months=index + k)).strftime("%Y-%m-%d") for k in range(4)]
        if bounds[3] > "2026-01-01":
            raise ValueError("The local development suite cannot enter the candidate 2026 holdout")
        for base in bases:
            config = copy.deepcopy(base)
            config.update(start=bounds[0], end=bounds[3], splits={
                "train": bounds[:2], "validation": bounds[1:3], "dev_eval": bounds[2:4]})
            if shared(config) != shared(base):
                config["protocol_id"] = f"{suite['suite_id']}_{base['symbol'].lower()}_M{index + 1}"
                config["manifest_path"] = f"data/raw/manifests/{config['protocol_id']}.json"
            validate(config)
            plan.append({"fold": f"M{index + 1}", "config": config})
    return plan


def matching_run(config, root):
    """Reuse only matching config, core code, environment and verified source bytes."""
    versions = {"python": sys.version, "numpy": np.__version__, "pandas": pd.__version__,
                "scikit_learn": sklearn.__version__}
    hashes = {name: sha256((root / "src/cpf" / name).read_bytes()) for name in CORE_FILES}
    for output in sorted((root / "artifacts").glob(config["protocol_id"] + "_*"), reverse=True):
        try:
            if json.loads((output / "status.json").read_text()).get("status") != "completed":
                continue
            if json.loads((output / "config.json").read_text()) != config:
                continue
            environment = json.loads((output / "environment.json").read_text())
            source_hashes = json.loads((output / "source_hashes.json").read_text())
            if any(environment.get(k) != v for k, v in versions.items()):
                continue
            if any(source_hashes.get(k) != v for k, v in hashes.items()):
                continue
            manifest = json.loads((output / "data_manifest.json").read_text())
            if any(sha256((root / item["path"]).read_bytes()) != item["sha256"] for item in manifest["objects"]):
                continue
            if not all((output / f"dev_eval_{name}_predictions.csv.gz").exists() for name in MODELS):
                continue
            if not all((output / name).exists() for name in ("metrics.json", "events.csv.gz", "selection.json")):
                continue
            return output
        except (OSError, ValueError, KeyError):
            continue
    return None


def date_block_interval(daily, block_days, repetitions, seed):
    """Pool synchronized asset losses, then circularly resample days within each fold.

    Inputs are paired loss DIFFERENCE SUMS and counts, not independent window samples.
    The same date draw contains all assets. Each evaluation month retains its length.
    """
    if daily.empty or block_days < 1 or repetitions < 1 or (daily["count"] < 0).any():
        raise ValueError("Invalid paired date-block data or settings")
    rng = np.random.default_rng(seed)
    totals = np.zeros((repetitions, 2))
    positive_days = 0
    for _, fold in daily.groupby("fold", sort=True):
        by_date = fold.groupby("date")[["loss_difference_sum", "count"]].sum().sort_index()
        start, end = pd.to_datetime(by_date.index.min()), pd.to_datetime(by_date.index.max())
        by_date.index = pd.to_datetime(by_date.index)
        values = by_date.reindex(pd.date_range(start, end, freq="D"), fill_value=0).to_numpy(dtype=float)
        n = len(values)
        width = min(block_days, n)
        starts = rng.integers(0, n, size=(repetitions, (n + width - 1) // width))
        indices = ((starts[..., None] + np.arange(width)) % n).reshape(repetitions, -1)[:, :n]
        totals += values[indices].sum(axis=1)
        positive_days += int((values[:, 1] > 0).sum())
    if (totals[:, 1] <= 0).any() or daily["count"].sum() <= 0:
        raise ValueError("No paired observations in a bootstrap sample")
    samples = totals[:, 0] / totals[:, 1]
    low, high = np.quantile(samples, [0.025, 0.975])
    return {"pooled_delta_log_loss": float(daily.loss_difference_sum.sum() / daily["count"].sum()),
            "ci95_low": float(low), "ci95_high": float(high),
            "paired_observations": int(daily["count"].sum()), "evaluation_days": positive_days,
            "block_days": block_days, "bootstrap_repetitions": repetitions,
            "inference_scope": "exploratory development interval; no multiplicity correction"}


def per_sample_losses(output, model, events):
    prediction = pd.read_csv(output / f"dev_eval_{model}_predictions.csv.gz")
    if not prediction.sample_id.is_unique or set(prediction.sample_id) != set(events.sample_id):
        raise ValueError(f"Prediction/sample mismatch: {output.name}/{model}")
    prediction = prediction.set_index("sample_id").reindex(events.sample_id)
    probabilities = prediction[["p_down", "p_neutral", "p_up"]].to_numpy()
    if not np.isfinite(probabilities).all() or (probabilities < 0).any() or not np.allclose(probabilities.sum(axis=1), 1):
        raise ValueError("Invalid probabilities in comparison")
    known = events.label.notna().to_numpy()
    labels = events.loc[known, "label"].to_numpy(dtype=int) + 1
    p_true = probabilities[known][np.arange(known.sum()), labels]
    eps = np.finfo(float).eps
    return -np.log(np.clip(p_true, eps, 1 - eps))


def require_runs(plan, root):
    matched = [(item, matching_run(item["config"], root)) for item in plan]
    missing = [f"{i['config']['symbol']}/{i['fold']}" for i, p in matched if p is None]
    if missing:
        raise ValueError("Run the suite first; missing compatible runs: " + ", ".join(missing))
    return matched


def compare(suite, plan, root):
    matched = require_runs(plan, root)
    rows, daily_rows, run_index = [], [], []
    for item, output in matched:
        config, fold = item["config"], item["fold"]
        events = pd.read_csv(output / "events.csv.gz")
        events = events[events.partition == "dev_eval"].reset_index(drop=True)
        if not events.sample_id.is_unique or not events.symbol.eq(config["symbol"]).all():
            raise ValueError("Mixed symbols in event file")
        left, right = map(utc_ms, config["splits"]["dev_eval"])
        if not ((events.source_start_ms >= left) & (events.max_label_end_ms < right)).all():
            raise ValueError("Evaluation source or label crosses a partition boundary")
        selection = json.loads((output / "selection.json").read_text())
        reference = selection["numerical_reference"]
        all_metrics = json.loads((output / "metrics.json").read_text())
        metrics = all_metrics["dev_eval"]
        if reference not in ("tab_lr", "seq_lr", "histgb"):
            raise ValueError("Reference must be a validation-selected direct supervised baseline")
        expected_reference = min(("tab_lr", "seq_lr", "histgb"), key=lambda name: all_metrics["validation"][name]["log_loss"])
        if reference != expected_reference:
            raise ValueError("Stored reference disagrees with validation-only selection")
        reference_losses = per_sample_losses(output, reference, events)
        if len(reference_losses) != metrics[reference]["n"] or not np.isclose(reference_losses.mean(), metrics[reference]["log_loss"], atol=1e-9, rtol=0):
            raise ValueError("Stored and reconstructed reference losses disagree")
        dates = pd.to_datetime(events.loc[events.label.notna(), "decision_time_ms"], unit="ms", utc=True).dt.strftime("%Y-%m-%d").to_numpy()
        for model in MODELS:
            metric = metrics[model]
            scenario = next((b for b in metric["backtests"] if b["slip_bps_per_side"] == 2.0), metric["backtests"][0])
            rows.append({"fold": fold, "symbol": config["symbol"], "model": model,
                         "validation_reference": reference, "log_loss": metric["log_loss"],
                         "delta_ll_vs_val_reference": metrics[reference]["log_loss"] - metric["log_loss"],
                         "macro_f1": metric["macro_f1"], "mcc": metric["mcc"],
                         "month_net_return_percent": 100 * scenario["net_return"],
                         "trade_count": scenario["trade_count"], "classified_samples": metric["n"],
                         "evaluation_start": config["splits"]["dev_eval"][0],
                         "evaluation_end_exclusive": config["splits"]["dev_eval"][1],
                         "run_dir": str(output.relative_to(root))})
            if model in CANDIDATES:
                losses = per_sample_losses(output, model, events)
                if len(losses) != metric["n"] or not np.isclose(losses.mean(), metric["log_loss"], atol=1e-9, rtol=0):
                    raise ValueError("Stored and reconstructed log loss disagree")
                paired = pd.DataFrame({"date": dates, "loss_difference_sum": reference_losses - losses, "count": 1})
                paired = paired.groupby("date", as_index=False).sum()
                for record in paired.to_dict("records"):
                    daily_rows.append({"fold": fold, "symbol": config["symbol"], "model": model, **record})
        run_index.append({"fold": fold, "symbol": config["symbol"], "run_dir": str(output.relative_to(root)), "config": config})
    frame = pd.DataFrame(rows)
    summary = frame.groupby(["symbol", "model"], sort=False).agg(
        mean_log_loss=("log_loss", "mean"), mean_delta_ll=("delta_ll_vs_val_reference", "mean"),
        beats_val_reference_folds=("delta_ll_vs_val_reference", lambda s: int((s > 0).sum())),
        folds=("fold", "size"), mean_month_return_percent=("month_net_return_percent", "mean"),
        total_trades=("trade_count", "sum")).reset_index()
    daily = pd.DataFrame(daily_rows)
    intervals = []
    for model in CANDIDATES:
        intervals.append({"model": model, **date_block_interval(daily[daily.model == model], suite["block_days"],
                          suite["bootstrap_repetitions"], suite["bootstrap_seed"])})
    destination = root / "reports" / suite["suite_id"]
    destination.mkdir(parents=True, exist_ok=True)
    frame.to_csv(destination / "fold_metrics.csv", index=False)
    summary.to_csv(destination / "summary.csv", index=False)
    daily.to_csv(destination / "paired_daily_losses.csv", index=False)
    pd.DataFrame(intervals).to_csv(destination / "exploratory_intervals.csv", index=False)
    write_json(destination / "suite_config.json", suite)
    write_json(destination / "run_index.json", run_index)
    write_json(destination / "comparison_manifest.json", {
        "comparison_code_sha256": sha256(Path(__file__).read_bytes()),
        "python": sys.version, "numpy": np.__version__, "pandas": pd.__version__,
        "reference_selection": "validation log loss among tab_lr, seq_lr, histgb",
        "interval_weighting": "paired observation counts; dates synchronized across assets within folds",
        "summary_weighting": "equal evaluation-month weight within each asset/model",
        "uncertainty_scope": "conditional on fitted models; trained models are not refit in bootstrap"})
    print("本地月度前推开发实验；不替代论文跨年 D1–D4 或最终留出。", flush=True)
    print(summary.to_string(index=False, float_format=lambda v: f"{v:.6f}"), flush=True)
    print("mean_delta_ll > 0：优于该折验证期选定的数值基线。", flush=True)
    print("mean_month_return_percent 是月收益简单平均，不是累计收益或年化收益。", flush=True)
    print(pd.DataFrame(intervals)[["model", "pooled_delta_log_loss", "ci95_low", "ci95_high"]].to_string(index=False), flush=True)
    print("区间为探索性日期块 bootstrap，未做多重比较校正；正值支持候选，跨 0 表示方向不确定。", flush=True)
    print(f"完整报告：{destination}", flush=True)
    return destination


def execute(action, suite, root):
    plan = build_plan(suite, root)
    if action == "report":
        return compare(suite, plan, root)
    if action == "cost-report":
        from .costs import report_costs
        return report_costs(suite, require_runs(plan, root), root)
    for number, item in enumerate(plan, 1):
        config, fold = item["config"], item["fold"]
        print(f"[{number}/{len(plan)}] {config['symbol']} {fold}，评价 {config['splits']['dev_eval']}", flush=True)
        if action == "download":
            manifest = download(config, root)
            print(f"Verified {len(manifest['objects'])} official objects", flush=True)
        elif action == "run":
            previous = matching_run(config, root)
            if previous:
                print(f"复用已验证运行：{previous.name}", flush=True)
                continue
            if not manifest_path(config, root).exists():
                raise ValueError("Missing manifest; execute walkforward-download with this suite config first")
            print(f"Completed: {run(config, root)}", flush=True)
        else:
            raise ValueError(f"Unknown suite action: {action}")
    print(f"Completed {action}: {len(plan)} asset/fold tasks", flush=True)
