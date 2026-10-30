"""One fixed pilot: train-only fits, a frozen PCA, six heads and a shared evaluator."""
import json
import pickle
import platform
import subprocess
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import load, manifest_path, sha256, utc_ms
from .events import build
from .evaluate import CLASSES, backtest, probability_metrics, signals


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def validate(config):
    if config["symbol"] not in ("BTCUSDT", "ETHUSDT", "SOLUSDT"):
        raise ValueError("Use a registered research asset: BTCUSDT, ETHUSDT or SOLUSDT")
    if config["symbol"] != "BTCUSDT" and "manifest_path" not in config:
        raise ValueError("ETH/SOL require their own manifest_path; never reuse the legacy BTC manifest")
    if config["horizon_min"] not in (15, 30, 60) or config["purge_horizon_min"] != 60:
        raise ValueError("Use horizon 15/30/60 and common 60-minute purge")
    if config["context_bars"] != 96 or config["vol_returns"] != 1440:
        raise ValueError("v0 protocol fixes 96 context bars and 1440 volatility returns")
    if config["entry_delay_min"] not in (0, 1, 2) or config["barrier_k"] <= 0:
        raise ValueError("Invalid delay or barrier width")
    if not 0 <= config["probability_threshold"] <= 1 or config["fee_bps_per_side"] < 0:
        raise ValueError("Invalid threshold or fees")
    if not config["slippage_bps_per_side"] or any(s < 0 for s in config["slippage_bps_per_side"]):
        raise ValueError("Slippage must be nonnegative")
    if config["pca_components"] < 1 or config["vol_half_life_min"] <= 0:
        raise ValueError("Invalid representation or volatility parameters")
    names = ["train", "validation", "dev_eval"]
    if set(config["splits"]) != set(names):
        raise ValueError("v0 permits train/validation/dev_eval, not a final holdout")
    previous = utc_ms(config["start"])
    for name in names:
        a, b = map(utc_ms, config["splits"][name])
        if a != previous or b <= a:
            raise ValueError("Partitions must be positive consecutive UTC intervals")
        previous = b
    if previous != utc_ms(config["end"]):
        raise ValueError("Splits must cover the requested data range")
    # ponytail: bounded in-memory tutorial; add monthly shards before multi-year research folds.
    start, end = pd.Timestamp(config["start"]), pd.Timestamp(config["end"])
    if start.day != 1 or end.day != 1 or start != start.normalize() or end != end.normalize() or start >= end:
        raise ValueError("Use positive UTC intervals covering complete calendar months")
    if (end - start).days > 93:
        raise ValueError("The local tutorial supports up to 93 days; multi-year folds need chunked storage")
    path = Path(config.get("manifest_path", "data/raw/manifest.json"))
    if path.is_absolute() or ".." in path.parts:
        raise ValueError("manifest_path must stay inside the project directory")


def run(config, root):
    validate(config)
    manifest = json.loads(manifest_path(config, root).read_text())
    minutes, funding, audit = load(config, root, manifest)
    events, sequence, summaries, exclusions = build(minutes, config)
    run_id = config["protocol_id"] + "_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "_" + uuid.uuid4().hex[:8]
    output = root / "artifacts" / run_id
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "status.json", {"status": "running"})
    write_json(output / "config.json", config)
    write_json(output / "data_manifest.json", manifest)
    write_json(output / "quality.json", {**audit, "event_exclusions": exclusions,
               "partition_counts": events.groupby("partition").size().to_dict(),
               "ambiguous_counts": events.groupby("partition").ambiguous.sum().astype(int).to_dict()})
    events.to_csv(output / "events.csv.gz", index=False)
    np.savez_compressed(output / "past_views.npz", sequence=sequence, summaries=summaries)
    versions = {"python": sys.version, "platform": platform.platform(), "numpy": np.__version__,
                "pandas": pd.__version__, "scikit_learn": sklearn.__version__}
    write_json(output / "environment.json", versions)
    lock = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True, check=True).stdout
    (output / "requirements.lock.txt").write_text(lock)
    source_hashes = {p.name: sha256(p.read_bytes()) for p in sorted(Path(__file__).parent.glob("*.py"))}
    write_json(output / "source_hashes.json", source_hashes)
    train_all = (events.partition == "train").to_numpy()
    known = events.label.notna().to_numpy()
    train_labeled = train_all & known
    y = events.label.to_numpy()
    if not np.array_equal(np.unique(y[train_labeled]), CLASSES):
        raise ValueError("Training partition must contain all three labels")
    if config["pca_components"] >= min(train_all.sum(), sequence.shape[1]):
        raise ValueError("PCA components exceed available training dimensions")
    representation = make_pipeline(StandardScaler(), PCA(n_components=config["pca_components"],
                                    svd_solver="randomized", random_state=config["seed"]))
    representation.fit(sequence[train_all])  # No y, no validation/test rows.
    z = representation.transform(sequence)
    views = {"tab_lr": summaries, "seq_lr": sequence, "histgb": summaries,
             "pca_lr": z, "fusion_lr": np.column_stack([summaries, z])}
    models, probabilities = {}, {}
    prior = np.array([(y[train_labeled] == label).mean() for label in CLASSES])
    probabilities["prior"] = np.tile(prior, (len(events), 1))
    for name, x in views.items():
        if name == "histgb":
            model = HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=15,
                      learning_rate=0.05, l2_regularization=1.0, early_stopping=False, random_state=config["seed"])
        else:
            model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000, random_state=config["seed"]))
        model.fit(x[train_labeled], y[train_labeled].astype(int))
        order = [int(np.flatnonzero(model.classes_ == label)[0]) for label in CLASSES]
        probabilities[name] = model.predict_proba(x)[:, order]
        models[name] = model
    ids_hash = lambda selected: sha256("\n".join(events.loc[selected, "sample_id"]).encode())
    write_json(output / "fit_manifest.json", {"unsupervised_fit_ids_sha256": ids_hash(train_all),
               "supervised_fit_ids_sha256": ids_hash(train_labeled),
               "fit_partition": "train", "pca_uses_y": False,
               "max_fit_label_end_ms": int(events.loc[train_labeled, "max_label_end_ms"].max()),
               "train_end_exclusive_ms": utc_ms(config["splits"]["train"][1]),
               "config_sha256": sha256(json.dumps(config, sort_keys=True).encode()), "seed": config["seed"]})
    with (output / "models.pkl").open("wb") as handle:
        pickle.dump({"pca": representation, "models": models, "prior": prior}, handle)
    all_metrics, summaries_table = {}, []
    for part in ("validation", "dev_eval"):
        mask = (events.partition == part).to_numpy()
        part_events = events.loc[mask].reset_index(drop=True)
        all_metrics[part] = {}
        reference_ids = part_events.sample_id.tolist()
        for name, p in probabilities.items():
            selected_p = p[mask]
            metrics = probability_metrics(y[mask], selected_p)
            predictions = part_events[["sample_id", "symbol", "decision_time_ms", "horizon_min"]].copy()
            predictions[["p_down", "p_neutral", "p_up"]] = selected_p
            assert predictions.sample_id.tolist() == reference_ids
            predictions.to_csv(output / f"{part}_{name}_predictions.csv.gz", index=False)
            metrics["backtests"] = []
            direction = signals(selected_p, config["probability_threshold"])
            for slip in config["slippage_bps_per_side"]:
                stats, ledger, curve = backtest(part_events, direction, minutes, funding,
                       config["splits"][part], config["fee_bps_per_side"], slip)
                optimistic, _, _ = backtest(part_events, direction, minutes, funding,
                       config["splits"][part], config["fee_bps_per_side"], slip, optimistic=True)
                stats["optimistic_ambiguous_net_return"] = optimistic["net_return"]
                metrics["backtests"].append(stats)
                stem = f"{part}_{name}_slip{slip:g}"
                ledger.to_csv(output / f"{stem}_trades.csv", index=False)
                curve.to_csv(output / f"{stem}_equity.csv.gz")
                summaries_table.append({"partition": part, "model": name, "log_loss": metrics["log_loss"],
                                        "macro_f1": metrics["macro_f1"], "mcc": metrics["mcc"], **stats})
            all_metrics[part][name] = metrics
        # Cost-only comparators with the identical entry/exit policy; these are not buy-and-hold.
        for name, direction in (("cash", np.zeros(mask.sum())), ("always_long_event", np.ones(mask.sum())),
                                ("always_short_event", -np.ones(mask.sum()))):
            stats, ledger, curve = backtest(part_events, direction, minutes, funding,
                          config["splits"][part], config["fee_bps_per_side"], 2.0)
            all_metrics[part][name] = {"backtests": [stats]}
            ledger.to_csv(output / f"{part}_{name}_trades.csv", index=False)
            curve.to_csv(output / f"{part}_{name}_equity.csv.gz")
    baseline_names = ("tab_lr", "seq_lr", "histgb")
    reference = min(baseline_names, key=lambda name: all_metrics["validation"][name]["log_loss"])
    write_json(output / "selection.json", {"numerical_reference": reference,
               "selected_using": "validation log loss only", "fixed_threshold": config["probability_threshold"],
               "dev_eval_is_confirmatory": False})
    write_json(output / "metrics.json", all_metrics)
    pd.DataFrame(summaries_table).to_csv(output / "comparison.csv", index=False)
    write_json(output / "status.json", {"status": "completed", "run_id": run_id})
    return output


def report(config, root):
    """Show the latest completed run with this exact config, without retraining."""
    for output in sorted((root / "artifacts").glob(config["protocol_id"] + "_*"), reverse=True):
        status_path, config_path = output / "status.json", output / "config.json"
        if not status_path.exists() or not config_path.exists():
            continue
        if json.loads(status_path.read_text()).get("status") != "completed":
            continue
        if json.loads(config_path.read_text()) != config:
            continue
        quality = json.loads((output / "quality.json").read_text())
        table = pd.read_csv(output / "comparison.csv")
        slip = 2.0 if 2.0 in config["slippage_bps_per_side"] else config["slippage_bps_per_side"][0]
        table = table[(table.partition == "dev_eval") & (table.slip_bps_per_side == slip)].copy()
        table["net_return_percent"] = 100 * table.net_return
        columns = ["model", "log_loss", "macro_f1", "mcc", "net_return_percent", "trade_count"]
        print(f"结果目录：{output}")
        print(f"合约：{config['symbol']}；数据区间：{config['start']} 至 {config['end']}（UTC，右端不含）")
        print(f"分钟数据：{quality['minute_rows']}；缺分钟：{quality['missing_minutes']}")
        print("各分区样本数：" + json.dumps(quality["partition_counts"], ensure_ascii=False))
        print(f"成本假设：手续费每边 {config['fee_bps_per_side']:g} bps；滑点每边 {slip:g} bps；历史资金费，分钟成交价估值代理")
        print("以下是开发评价结果，不是论文最终留出：")
        print(table[columns].to_string(index=False, float_format=lambda value: f"{value:.6f}"))
        print("详细文件：comparison.csv（模型比较）、quality.json（数据质量）、*_trades.csv（逐笔交易）")
        return output
    raise ValueError("No completed run matches this config; run the experiment first")
