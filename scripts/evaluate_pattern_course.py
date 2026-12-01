"""Fit the course classifiers using the entire FinChaPS five-class training split."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from cpf.patterns import LABELS, fit_models, metrics, probabilities


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/external/finchaps_v1/five_class_v1"
OUT = ROOT / "reports/模式识别课程综合实验"


def normalize(curves):
    x = np.asarray(curves, dtype=np.float64)
    centered = x - x.mean(axis=1, keepdims=True)
    return centered / np.maximum(centered.std(axis=1, keepdims=True), 1e-8)


def fit_knn5(x_train, labels):
    model = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5, algorithm="brute", n_jobs=1))
    return model.fit(x_train, labels)


def demo_case(key, curve, actual, probs):
    return {"id": str(key), "close": curve.tolist(), "actual": actual,
            "prediction": LABELS[probs.argmax()], "probabilities": probs.tolist()}


def main():
    with np.load(DATA / "dataset.npz", allow_pickle=False) as data:
        curves, labels, part = data["close"], data["label"], data["partition"]
        row_ids, groups = data["source_row"], data["group_id"]
        assert data["label_order"].tolist() == LABELS
    train = np.flatnonzero(part == "train")
    val = np.flatnonzero(part == "validation")
    test = np.flatnonzero(part == "synthetic_test")
    split_groups = [set(groups[idx]) for idx in (train, val, test)]
    assert sum(map(len, split_groups)) == len(set(groups))
    x_train = normalize(curves[train])
    models = fit_models(x_train, labels[train], {"pca_components": 4, "logistic_C": 1, "seed": 11})
    # Fix the neighbor count and distance before scoring either evaluation split.
    models["knn5"] = fit_knn5(x_train, labels[train])
    splits = {"train": (x_train, labels[train]), "validation": (normalize(curves[val]), labels[val]),
              "synthetic_test": (normalize(curves[test]), labels[test])}
    scores, predictions = {}, {"source_row": row_ids[test], "true_label": labels[test]}
    for split, (x, y) in splits.items():
        scores[split] = {}
        for name, model in models.items():
            if split == "train" and name == "knn5":
                # Predicting its own stored neighbors is not a useful training diagnostic for k-NN.
                continue
            p = probabilities(model, x)
            score = metrics(y, p, LABELS)
            score["correct"] = int(np.trace(score["confusion_matrix"]))
            scores[split][name] = score
            if split == "synthetic_test":
                predictions[name] = np.asarray(LABELS)[p.argmax(axis=1)]
                if name == "seq_lr":
                    test_probs = p
            print(f"{split:16} {name:8} {score['correct']:5}/{len(y):5} "
                  f"macro-F1 {score['macro_f1_all_five_labels']:.4f}", flush=True)
    pred = predictions["seq_lr"]
    errors = np.array(scores["synthetic_test"]["seq_lr"]["confusion_matrix"])
    np.fill_diagonal(errors, 0)
    i, j = np.unravel_index(errors.argmax(), errors.shape)
    examples = []
    pairs = [(name, name) for name in LABELS] + [(LABELS[i], LABELS[j])]
    for actual, predicted in pairs:
        matches = np.flatnonzero((labels[test] == actual) & (pred == predicted))
        position = matches[np.argmin(row_ids[test[matches]])]
        row = test[position]
        examples.append(demo_case(row_ids[row], curves[row], actual, test_probs[position]))
    # Store coefficients so the classroom demo can compute a prediction from the displayed curve.
    scaler, lr = models["seq_lr"].steps[0][1], models["seq_lr"].steps[-1][1]
    order = [lr.classes_.tolist().index(label) for label in LABELS]
    output = {"labels": LABELS, "source": "https://doi.org/10.17632/h9nb3bdntg.1",
              "seed": 11, "split_counts": {s: len(y) for s, (_, y) in splits.items()},
              "shape_groups": len(set(groups)), "overlap_groups": 0, "pca_components": 4, "knn_neighbors": 5,
              "main_model": "seq_lr", "scores": scores, "examples": examples,
              "main_model_parameters": {"mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist(),
                                        "coef": lr.coef_[order].tolist(), "intercept": lr.intercept_[order].tolist()}}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "实验数据与结果.json").write_text(json.dumps(output, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    pd.DataFrame(predictions).to_csv(OUT / "合成测试集逐条预测.csv", index=False)


if __name__ == "__main__":
    main()
