"""Train two small, randomly initialized CNNs on the public FinChaPS five-class split."""

import argparse
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from cpf.experiment import write_json
from cpf.patterns import LABELS, metrics


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/external/finchaps_v1/five_class_v1"
REPORTS = ROOT / "reports/模式识别课程综合实验"
MODELS = ("cnn1d", "gaf_cnn")
SEED, EPOCHS, BATCH = 11, 10, 512
LR, FINAL_LR, DECAY = 0.002, 0.0002, 0.0001
EXAMPLE_ROW = 63297  # Same published test example as the prior classroom demonstration.


def unit_scale(curves):
    low = curves.min(axis=1, keepdims=True)
    span = curves.max(axis=1, keepdims=True) - low
    return (curves - low) / np.maximum(span, 1e-8)


class GramianSummationField(nn.Module):
    """Encode 50 adjacent four-point averages, preserving the price orientation."""

    def forward(self, values):
        u = values.reshape(-1, 50, 4).mean(dim=2)
        v = torch.sqrt(torch.clamp(1 - u.square(), min=0))
        field = u.unsqueeze(2) * u.unsqueeze(1) - v.unsqueeze(2) * v.unsqueeze(1)
        return field.unsqueeze(1)


def network(name):
    if name == "cnn1d":
        layers = [
            nn.Conv1d(1, 16, 7, stride=2, padding=3), nn.ReLU(), nn.AvgPool1d(2),
            nn.Conv1d(16, 24, 5, padding=2), nn.ReLU(), nn.AvgPool1d(2),
            nn.Conv1d(24, 24, 3, padding=1), nn.ReLU(), nn.AvgPool1d(5),
        ]
        feature_count = 24 * 5
    elif name == "gaf_cnn":
        layers = [
            GramianSummationField(),
            nn.Conv2d(1, 8, 5, stride=2, padding=2), nn.ReLU(), nn.AvgPool2d(2),
            nn.Conv2d(8, 16, 3, padding=1), nn.ReLU(), nn.AvgPool2d(2),
            nn.Conv2d(16, 16, 3, padding=1), nn.ReLU(), nn.AvgPool2d(2),
        ]
        feature_count = 16 * 3 * 3
    else:
        raise ValueError(f"Unknown network: {name}")
    return nn.Sequential(*layers, nn.Flatten(), nn.Linear(feature_count, 48), nn.ReLU(),
                         nn.Linear(48, len(LABELS)))


def predict(model, values):
    model.eval()
    with torch.inference_mode():
        logits = torch.cat([model(batch) for batch in values.split(BATCH)])
    return logits.cpu().double().softmax(dim=1).numpy()


def train(name, train_x, train_y, val_x, val_labels, device, out):
    torch.manual_seed(SEED)
    generator = torch.Generator().manual_seed(SEED)
    model = network(name).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=DECAY)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=FINAL_LR)
    checkpoint = out / f"{name}.pt"
    history, best = [], float("inf")
    for epoch in range(1, EPOCHS + 1):
        start = time.monotonic()
        model.train()
        total = torch.zeros((), device=device)
        lr = optimizer.param_groups[0]["lr"]
        permutation = torch.randperm(len(train_x), generator=generator).to(device)
        for idx in permutation.split(BATCH):
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(train_x[idx]), train_y[idx])
            loss.backward()
            optimizer.step()
            total += loss.detach() * len(idx)
        train_loss = total.item() / len(train_x)
        score = metrics(val_labels, predict(model, val_x), LABELS)
        if not np.isfinite(train_loss) or not np.isfinite(score["log_loss"]):
            raise ValueError(f"Non-finite loss in {name} epoch {epoch}")
        if score["log_loss"] < best:
            best = score["log_loss"]
            temporary = checkpoint.with_suffix(".tmp")
            torch.save({"architecture": name, "labels": LABELS, "epoch": epoch,
                        "validation_log_loss": best, "preprocessing": "row_minmax_0_1",
                        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()}}, temporary)
            temporary.replace(checkpoint)
        history.append({"epoch": epoch, "learning_rate": lr, "train_loss": train_loss,
                        "validation_loss": score["log_loss"], "validation_accuracy": score["accuracy"],
                        "validation_macro_f1": score["macro_f1_all_five_labels"],
                        "seconds": time.monotonic() - start})
        write_json(out / f"{name}_history.json", history)
        print(f"{name} {epoch:2}/{EPOCHS}  train {train_loss:.5f}  val {score['log_loss']:.5f}  "
              f"val F1 {history[-1]['validation_macro_f1']:.5f}  {history[-1]['seconds']:.1f}s", flush=True)
        schedule.step()


def restore(path, device):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    model = network(saved["architecture"]).to(device)
    model.load_state_dict(saved["state_dict"])
    model.eval()
    return model, saved


def main(device):
    manifest = json.loads((DATA / "manifest.json").read_text())
    with (DATA / "dataset.npz").open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != manifest["dataset_sha256"]:
        raise ValueError("FinChaPS file differs from its manifest")
    with np.load(DATA / "dataset.npz", allow_pickle=False) as data:
        curves, labels, part = data["close"], data["label"], data["partition"]
        groups, source_rows = data["group_id"], data["source_row"]
        if data["label_order"].tolist() != LABELS:
            raise ValueError("Unexpected class order")
    split = {name: np.flatnonzero(part == name) for name in ("train", "validation", "synthetic_test")}
    if sum(len(set(groups[ix])) for ix in split.values()) != len(set(groups)):
        raise ValueError("A shape group appears in multiple splits")
    if sum(map(len, split.values())) != len(labels) or curves.shape != (len(labels), 200):
        raise ValueError("Unexpected FinChaPS dimensions or split names")
    ix, iv, it = split.values()
    y_train = pd.Categorical(labels[ix], categories=LABELS).codes.astype(np.int64)
    if y_train.min() < 0:
        raise ValueError("Unrecognized training label")
    values = torch.from_numpy(unit_scale(curves)).unsqueeze(1)
    x_train = values[ix].to(device)
    train_y = torch.from_numpy(y_train).to(device)
    x_val = values[iv].to(device)
    out = REPORTS / ("cnn_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
    out.mkdir(parents=True, exist_ok=False)
    protocol = {"dataset": manifest["source"], "dataset_sha256": digest, "labels": LABELS,
                "split_counts": {k: len(v) for k, v in split.items()}, "distinct_groups": len(set(groups)),
                "models": list(MODELS), "seed": SEED, "epochs": EPOCHS, "batch_size": BATCH,
                "optimizer": "AdamW", "learning_rate": LR, "cosine_min_lr": FINAL_LR, "weight_decay": DECAY,
                "checkpoint_rule": "minimum validation log loss, earlier epoch wins ties",
                "device": device, "torch": str(torch.__version__), "case_source_row": EXAMPLE_ROW,
                "preprocessing": "per-curve [0,1]; cnn1d uses 200 points; GASF uses 50 four-point averages"}
    write_json(out / "protocol.json", protocol)
    print(f"Run: {out}\nDevice: {device}  {protocol['split_counts']}", flush=True)
    for name in MODELS:
        train(name, x_train, train_y, x_val, labels[iv], device, out)

    # Both checkpoints have been chosen before opening the test scores.
    x_test = values[it].to(device)
    results = {}
    predictions = pd.DataFrame({"source_row": source_rows[it], "true_label": labels[it]})
    case_pos = np.flatnonzero(source_rows[it] == EXAMPLE_ROW).item()
    starts = np.arange(0, 200 - 20 + 1, 5)
    case = x_test[case_pos:case_pos + 1]
    occluded = case.repeat(len(starts), 1, 1)
    for row, left in enumerate(starts):
        occluded[row, :, left:left+20] = 0.5
    example = {"source_row": EXAMPLE_ROW, "true_label": labels[it[case_pos]], "price": curves[it[case_pos]].tolist(),
               "width": 20, "fill": 0.5, "starts": starts.tolist(), "models": {}}
    for name in MODELS:
        model, saved = restore(out / f"{name}.pt", device)
        p = predict(model, x_test)
        score = metrics(labels[it], p, LABELS)
        score["correct"] = int(np.trace(score["confusion_matrix"]))
        results[name] = {"selected_epoch": saved["epoch"], "validation_log_loss": saved["validation_log_loss"],
                         "parameters": sum(param.numel() for param in model.parameters()), "test": score}
        predictions[name] = np.asarray(LABELS)[p.argmax(axis=1)]
        example["models"][name] = {"probabilities": p[case_pos].tolist(),
                                   "masked_probabilities": predict(model, occluded).tolist()}
        print(f"{name} test: {score['correct']}/{score['n']}  macro-F1 "
              f"{score['macro_f1_all_five_labels']:.6f}  selected epoch {saved['epoch']}", flush=True)
    predictions.to_csv(out / "predictions.csv", index=False)
    write_json(out / "case.json", example)
    write_json(out / "results.json", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "mps", "cuda"], required=True)
    args = parser.parse_args()
    main(args.device)
