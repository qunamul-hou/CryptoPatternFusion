"""Supervised causal TCN; replay the CPU protocol and compare identical samples."""
import json
import os
import platform
import re
import subprocess
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

# Must precede CUDA initialization for deterministic matrix operations.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import pandas as pd
import sklearn
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from .data import load, sha256
from .events import build
from .evaluate import CLASSES, backtest, probability_metrics, signals
from .experiment import validate, write_json
from .walkforward import CORE_FILES


class CausalBlock(nn.Module):
    def __init__(self, inputs, outputs, dilation, dropout):
        super().__init__()
        self.left = 2 * dilation
        self.first = nn.Conv1d(inputs, outputs, 3, dilation=dilation)
        self.second = nn.Conv1d(outputs, outputs, 3, dilation=dilation)
        self.skip = nn.Conv1d(inputs, outputs, 1) if inputs != outputs else nn.Identity()
        self.dropout = nn.Dropout(dropout)

    def forward(self, values):
        hidden = self.dropout(F.relu(self.first(F.pad(values, (self.left, 0)))))
        hidden = self.dropout(F.relu(self.second(F.pad(hidden, (self.left, 0)))))
        return F.relu(hidden + self.skip(values))


class TCN(nn.Module):
    def __init__(self, channels=32, dropout=0.1, classes=3):
        super().__init__()
        # Two kernel-3 convolutions per block: receptive field 125 >= 96 bars.
        self.encoder = nn.Sequential(*[CausalBlock(5 if i == 0 else channels, channels, 2**i, dropout)
                                       for i in range(5)])
        self.head = nn.Linear(channels, classes)

    def forward(self, values):
        return self.head(self.encoder(values)[:, :, -1])


def validate_settings(settings):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", settings["run_name"]):
        raise ValueError("Invalid deep run_name")
    path = Path(settings["base_config"])
    if path.is_absolute() or ".." in path.parts:
        raise ValueError("base_config must stay inside the project")
    seeds = settings["seeds"]
    if not seeds or len(seeds) != len(set(seeds)) or any(type(s) is not int or not 0 <= s < 2**32 for s in seeds):
        raise ValueError("Use distinct nonnegative integer seeds")
    for key in ("epochs", "batch_size", "channels"):
        if type(settings[key]) is not int or settings[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if settings["device"] not in ("cuda", "cpu"):
        raise ValueError("Use explicit cuda or cpu; no silent device fallback")
    if not 0 <= settings["dropout"] < 1 or not np.isfinite(settings["dropout"]):
        raise ValueError("Invalid dropout")
    if not np.isfinite(settings["learning_rate"]) or settings["learning_rate"] <= 0:
        raise ValueError("Invalid learning_rate")
    if not np.isfinite(settings["weight_decay"]) or settings["weight_decay"] < 0:
        raise ValueError("Invalid weight_decay")


def standardized_views(sequence, train):
    values = np.asarray(sequence, dtype=np.float32).reshape(-1, 96, 5)
    if not np.isfinite(values).all() or not train.any():
        raise ValueError("Finite views and a nonempty training partition are required")
    # Fit per feature, pooling time steps of training windows only; never validation/dev.
    scaler = StandardScaler().fit(values[train].reshape(-1, 5))
    scaled = scaler.transform(values.reshape(-1, 5)).reshape(values.shape)
    return torch.from_numpy(np.ascontiguousarray(scaled.transpose(0, 2, 1))), scaler


def predict(model, values, batch_size, device):
    model.eval()
    batches = []
    with torch.inference_mode():
        for batch in values.split(batch_size):
            batches.append(model(batch.to(device)).double().softmax(dim=1).cpu().numpy())
    return np.concatenate(batches)


def fit(model, train_x, train_y, validation_x, validation_y, settings, seed, output, scaler):
    """No development data is passed to checkpoint selection."""
    device = settings["device"]
    loader = DataLoader(TensorDataset(train_x, torch.as_tensor(train_y + 1, dtype=torch.long)),
                        batch_size=settings["batch_size"], shuffle=True, num_workers=0,
                        generator=torch.Generator().manual_seed(seed))
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"], weight_decay=settings["weight_decay"])
    best, history = float("inf"), []
    checkpoint = output / f"seed{seed}_best.pt"
    for epoch in range(1, settings["epochs"] + 1):
        model.train()
        total, count = 0.0, 0
        for values, labels in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(values.to(device)), labels.to(device))
            if not torch.isfinite(loss):
                raise ValueError("Non-finite training loss")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            total += loss.item() * len(labels)
            count += len(labels)
        probabilities = predict(model, validation_x, settings["batch_size"], device)
        val_loss = probability_metrics(validation_y, probabilities)["log_loss"]
        record = {"epoch": epoch, "train_cross_entropy": total / count, "validation_log_loss": val_loss}
        history.append(record)
        if val_loss < best:
            best = val_loss
            temporary = checkpoint.with_suffix(".tmp")
            torch.save({"state_dict": model.state_dict(), "epoch": epoch, "seed": seed,
                        "validation_log_loss": best, "settings": settings,
                        "scaler_mean": scaler.mean_.tolist(), "scaler_scale": scaler.scale_.tolist(),
                        "probability_classes": [-1, 0, 1]}, temporary)
            temporary.replace(checkpoint)
        write_json(output / f"seed{seed}_history.json", history)
        print(f"seed={seed} epoch={epoch}/{settings['epochs']} train={total/count:.6f} validation={val_loss:.6f}", flush=True)
    saved = torch.load(checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(saved["state_dict"])
    return saved["epoch"]


def check_baseline(baseline, config, root):
    if json.loads((baseline / "status.json").read_text()).get("status") != "completed":
        raise ValueError("A completed CPU baseline run is required")
    if json.loads((baseline / "config.json").read_text()) != config:
        raise ValueError("Baseline config differs from the requested protocol")
    original = json.loads((baseline / "source_hashes.json").read_text())
    if any(original.get(name) != sha256((root / "src/cpf" / name).read_bytes()) for name in CORE_FILES):
        raise ValueError("CPU baseline core source differs; rerun the CPU baseline before comparing")


def check_events(events, frozen):
    if list(events.columns) != list(frozen.columns) or len(events) != len(frozen) or not frozen.sample_id.is_unique:
        raise ValueError("CPU/deep event table mismatch")
    for name in events:
        a, b = events[name].to_numpy(), frozen[name].to_numpy()
        same = np.allclose(a, b, equal_nan=True, rtol=1e-12, atol=1e-12) if a.dtype.kind == "f" else np.array_equal(a, b)
        if not same:
            raise ValueError(f"CPU/deep event mismatch: {name}")


def baseline_predictions(baseline, part, events):
    frozen = pd.read_csv(baseline / f"{part}_tab_lr_predictions.csv.gz")
    if not frozen.sample_id.is_unique or set(frozen.sample_id) != set(events.sample_id):
        raise ValueError("CPU/deep prediction sample mismatch")
    frozen = frozen.set_index("sample_id").loc[events.sample_id]
    for name in ("symbol", "decision_time_ms", "horizon_min"):
        if not np.array_equal(frozen[name].to_numpy(), events[name].to_numpy()):
            raise ValueError(f"CPU/deep prediction metadata mismatch: {name}")
    p = frozen[["p_down", "p_neutral", "p_up"]].to_numpy()
    metrics = probability_metrics(events.label.to_numpy(), p)
    stored = json.loads((baseline / "metrics.json").read_text())[part]["tab_lr"]
    if not np.isclose(metrics["log_loss"], stored["log_loss"], atol=1e-9, rtol=0):
        raise ValueError("CPU stored log loss differs from frozen predictions")
    return stored


def run(settings, baseline, root):
    validate_settings(settings)
    config = json.loads((root / settings["base_config"]).read_text())
    validate(config)
    baseline = Path(baseline).resolve()
    if not baseline.is_relative_to((root / "artifacts").resolve()):
        raise ValueError("Use a baseline inside this project's artifacts directory")
    check_baseline(baseline, config, root)
    if settings["device"] == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable; run the GPU check first")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(4)
    run_id = settings["run_name"] + "_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "_" + uuid.uuid4().hex[:8]
    output = root / "artifacts" / run_id
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "status.json", {"status": "running"})
    try:
        manifest = json.loads((baseline / "data_manifest.json").read_text())
        minutes, funding, quality = load(config, root, manifest)
        events, sequence, _, exclusions = build(minutes, config)
        check_events(events, pd.read_csv(baseline / "events.csv.gz"))
        references = {part: baseline_predictions(baseline, part, events[events.partition == part])
                      for part in ("validation", "dev_eval")}
        train = events.partition.eq("train").to_numpy()
        known = events.label.notna().to_numpy()
        if not np.array_equal(np.unique(events.loc[train & known, "label"]), CLASSES):
            raise ValueError("Training needs all three classes")
        values, scaler = standardized_views(sequence, train)
        write_json(output / "config.json", config)
        write_json(output / "deep_config.json", settings)
        write_json(output / "data_manifest.json", manifest)
        write_json(output / "quality.json", {**quality, "event_exclusions": exclusions,
                   "partition_counts": events.groupby("partition").size().to_dict()})
        events.to_csv(output / "events.csv.gz", index=False)
        write_json(output / "source_hashes.json", {p.name: sha256(p.read_bytes()) for p in sorted(Path(__file__).parent.glob("*.py"))})
        write_json(output / "environment.json", {"python": sys.version, "platform": platform.platform(),
                   "numpy": np.__version__, "pandas": pd.__version__, "scikit_learn": sklearn.__version__,
                   "pytorch": torch.__version__, "cuda_build": torch.version.cuda, "device": settings["device"],
                   "gpu": torch.cuda.get_device_name(0) if settings["device"] == "cuda" else None,
                   "deterministic_algorithms": True, "tf32": False})
        frozen_packages = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True, check=True).stdout
        (output / "requirements.freeze.txt").write_text(frozen_packages)
        files = ["config.json", "status.json", "events.csv.gz", "data_manifest.json", "source_hashes.json",
                 "environment.json", "metrics.json", "validation_tab_lr_predictions.csv.gz", "dev_eval_tab_lr_predictions.csv.gz"]
        write_json(output / "baseline_manifest.json", {"run_dir": str(baseline.relative_to(root)),
                   "reference": "tab_lr fixed before deep training", "comparison": "frozen CPU predictions; no CPU refit",
                   "files_sha256": {name: sha256((baseline / name).read_bytes()) for name in files},
                   "original_environment": json.loads((baseline / "environment.json").read_text())})
        ids_hash = lambda mask: sha256("\n".join(events.loc[mask, "sample_id"]).encode())
        write_json(output / "fit_manifest.json", {"scaler_fit_ids_sha256": ids_hash(train),
                   "supervised_fit_ids_sha256": ids_hash(train & known), "fit_partition": "train",
                   "scaler_fit": "five features pooled across training window time steps",
                   "checkpoint_selection": "minimum validation log loss over the fixed epoch budget",
                   "seeds": settings["seeds"], "dev_eval_is_confirmatory": False,
                   "max_fit_label_end_ms": int(events.loc[train & known, "max_label_end_ms"].max())})
        records, all_metrics = [], {}
        for part, reference in references.items():
            for stats in reference["backtests"]:
                records.append({"partition": part, "model": "tab_lr", "seed": None, "selected_epoch": None,
                                "log_loss": reference["log_loss"], "macro_f1": reference["macro_f1"],
                                "mcc": reference["mcc"], "delta_ll_vs_tab_lr": 0.0, **stats})
        for seed in settings["seeds"]:
            np.random.seed(seed)
            torch.manual_seed(seed)
            if settings["device"] == "cuda":
                torch.cuda.manual_seed_all(seed)
            model = TCN(settings["channels"], settings["dropout"]).to(settings["device"])
            validation = events.partition.eq("validation").to_numpy() & known
            epoch = fit(model, values[train & known], events.loc[train & known, "label"].to_numpy(dtype=int),
                        values[validation], events.loc[validation, "label"].to_numpy(dtype=int),
                        settings, seed, output, scaler)
            all_metrics[str(seed)] = {}
            for part in ("validation", "dev_eval"):
                mask = events.partition.eq(part).to_numpy()
                part_events = events.loc[mask].reset_index(drop=True)
                probabilities = predict(model, values[mask], settings["batch_size"], settings["device"])
                metrics = probability_metrics(part_events.label.to_numpy(), probabilities)
                prediction = part_events[["sample_id", "symbol", "decision_time_ms", "horizon_min"]].copy()
                prediction[["p_down", "p_neutral", "p_up"]] = probabilities
                prediction.to_csv(output / f"{part}_tcn_seed{seed}_predictions.csv.gz", index=False)
                metrics["backtests"] = []
                direction = signals(probabilities, config["probability_threshold"])
                for slip in config["slippage_bps_per_side"]:
                    args = (part_events, direction, minutes, funding, config["splits"][part], config["fee_bps_per_side"], slip)
                    stats, ledger, curve = backtest(*args)
                    optimistic, _, _ = backtest(*args, optimistic=True)
                    stats["optimistic_ambiguous_net_return"] = optimistic["net_return"]
                    metrics["backtests"].append(stats)
                    stem = f"{part}_tcn_seed{seed}_slip{slip:g}"
                    ledger.to_csv(output / f"{stem}_trades.csv", index=False)
                    curve.to_csv(output / f"{stem}_equity.csv.gz")
                    records.append({"partition": part, "model": "tcn", "seed": seed, "selected_epoch": epoch,
                                    "log_loss": metrics["log_loss"], "macro_f1": metrics["macro_f1"], "mcc": metrics["mcc"],
                                    "delta_ll_vs_tab_lr": references[part]["log_loss"] - metrics["log_loss"], **stats})
                all_metrics[str(seed)][part] = metrics
            write_json(output / "metrics.json", all_metrics)
            pd.DataFrame(records).to_csv(output / "comparison.csv", index=False)
            print(f"Completed seed={seed}; selected epoch={epoch} using validation only", flush=True)
        write_json(output / "status.json", {"status": "completed", "run_id": run_id})
    except Exception as exc:
        write_json(output / "status.json", {"status": "failed", "error": f"{type(exc).__name__}: {exc}"})
        raise
    print(f"Completed: {output}", flush=True)
    table = pd.read_csv(output / "comparison.csv")
    main_slip = 2.0 if 2.0 in config["slippage_bps_per_side"] else config["slippage_bps_per_side"][0]
    table = table[(table.partition == "dev_eval") & (table.slip_bps_per_side == main_slip)].copy()
    table["net_return_percent"] = 100 * table.net_return
    print(table[["model", "seed", "selected_epoch", "log_loss", "delta_ll_vs_tab_lr", "net_return_percent", "trade_count"]].to_string(index=False), flush=True)
    print("All fixed seeds are shown; this single development fold is not final evidence or an unsupervised model.", flush=True)
    return output
