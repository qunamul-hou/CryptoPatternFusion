"""Prepare the five-class synthetic close-price benchmark from FinChaPS-1D v1."""

import argparse
from collections import Counter
import errno
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import pandas as pd

from cpf.experiment import write_json
from cpf.patterns import LABELS, fit_models, metrics, probabilities


DATA_DIR = Path(__file__).resolve().parents[1] / "data/external/finchaps_v1"
ARCHIVE_SHA256 = "812d7eeba0e70b3d9b3fbdbcf8090a21f80cde52a55bbb05a3d4ed0356d884b6"
SOURCE = "https://doi.org/10.17632/h9nb3bdntg.1"
LICENSE = "https://creativecommons.org/licenses/by/4.0/"
CREDIT = ("Khorani, Mohammad; Abouei Mehrizi, Fatemeh; Tajik, Samira; Bahaghighat, Mahdi "
          "(2026). FinChaPS 1D/2D: Financial Chart Pattern Synthesis. Mendeley Data, V1.")
MAPPING = {
    "Head And Shoulder": "head_shoulders_top",
    "Inverse Head And Shoulder": "head_shoulders_bottom",
    "Double": "double_top",
    "Inverse Double": "double_bottom",
    "Other": "other",
}
PARTITIONS = ("train", "validation", "synthetic_test")
PROTOCOL = "finchaps_1d_five_class_v1"


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def shape_group(row):
    """Group matching quantized shapes, including sign and time reversals."""
    values = row.astype(np.float64)
    values -= values.min()
    span = values.max()
    if span:
        values /= span
    code = np.rint(1000 * values).astype("<u2")
    inverse = (1000 - code).astype("<u2", copy=False)
    canonical = min(code.tobytes(), code[::-1].tobytes(), inverse.tobytes(), inverse[::-1].tobytes())
    return hashlib.sha256(canonical).hexdigest()


def read_source(archive):
    counts, invalid = Counter(), Counter()
    prices, targets, row_ids = [], [], []
    columns = [f"Y{i}" for i in range(1, 201)]
    with ZipFile(archive) as bundle, bundle.open("FinChaPS-1D.csv") as stream:
        for frame in pd.read_csv(stream, chunksize=4096, float_precision="round_trip"):
            if frame.columns.tolist() != columns + ["Class"]:
                raise ValueError("Unexpected FinChaPS-1D columns")
            raw_labels = frame["Class"]
            counts.update(raw_labels)
            selected = raw_labels.isin(MAPPING).to_numpy()
            values = np.ascontiguousarray(frame.loc[selected, columns], dtype="<f4")
            finite = np.isfinite(values).all(axis=1)
            selected_labels = raw_labels[selected]
            invalid.update(selected_labels[~finite])
            prices.append(values[finite])
            targets.extend(selected_labels[finite].map(MAPPING))
            row_ids.append(frame.index.to_numpy(dtype=np.int32)[selected][finite] + 1)
    if sum(counts.values()) != 271180 or len(counts) != 9 or not set(MAPPING).issubset(counts):
        raise ValueError("Unexpected source row count or classes")
    return np.concatenate(prices), np.asarray(targets), np.concatenate(row_ids), counts, invalid


def prepare(archive, output):
    if file_hash(archive) != ARCHIVE_SHA256:
        raise ValueError("Archive differs from the publisher's FinChaPS-1D v1 checksum")
    if list(MAPPING.values()) != LABELS:
        raise ValueError("Project class order differs from the frozen five-class mapping")
    if output.exists():
        manifest = json.loads((output / "manifest.json").read_text())
        if (manifest["protocol"] != PROTOCOL or manifest["source_sha256"] != ARCHIVE_SHA256
                or file_hash(output / "dataset.npz") != manifest["dataset_sha256"]):
            raise ValueError(f"An incompatible dataset already exists at {output}")
        return manifest

    x, y, source_row, counts, invalid = read_source(archive)
    records = pd.DataFrame({"exact": [hashlib.sha256(row).hexdigest() for row in x], "label": y})
    conflicts = records.groupby("exact")["label"].transform("nunique").gt(1)
    duplicates = records["exact"].duplicated() & ~conflicts
    keep = ~(conflicts | duplicates).to_numpy()
    x, y, source_row = x[keep], y[keep], source_row[keep]
    groups = np.asarray([shape_group(row) for row in x])
    bucket = np.asarray([int(group[:8], 16) % 100 for group in groups])
    partitions = np.select([bucket < 70, bucket < 85], PARTITIONS[:2], default=PARTITIONS[2])
    split_counts = {part: {label: int(np.count_nonzero((partitions == part) & (y == label)))
                           for label in LABELS} for part in PARTITIONS}
    if any(min(by_label.values()) == 0 for by_label in split_counts.values()):
        raise ValueError("A target class is missing from a development partition")

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        ready = Path(tmp) / "ready"
        ready.mkdir()
        changes = ("Selected five source labels, mapped their names, converted close prices to float32, "
                   "filtered invalid/exact duplicate/conflicting rows and assigned synthetic development splits.")
        np.savez_compressed(ready / "dataset.npz", close=x, label=y, source_row=source_row,
                            group_id=groups, partition=partitions, label_order=np.asarray(LABELS),
                            attribution=CREDIT, source_doi=SOURCE, license_url=LICENSE, changes=changes)
        manifest = {
            "protocol": PROTOCOL, "source": SOURCE, "attribution": CREDIT, "license": "CC BY 4.0",
            "license_url": LICENSE, "changes": changes, "source_sha256": ARCHIVE_SHA256,
            "source_rows": sum(counts.values()), "source_counts": dict(counts), "class_mapping": MAPPING,
            "selected_before_filtering": sum(counts[label] for label in MAPPING),
            "nonfinite_selected_by_source_label": dict(invalid),
            "conflicting_exact_rows_removed": int(conflicts.sum()),
            "within_label_exact_duplicates_removed": int(duplicates.sum()),
            "retained": len(y), "close_shape": list(x.shape), "close_dtype": str(x.dtype),
            "source_row_definition": "1-based data row in FinChaPS-1D.csv, header excluded",
            "groups": len(np.unique(groups)), "counts_by_partition_and_label": split_counts,
            "group_definition": "Per-row min-max scaling, rounded to 0.001, canonicalized over price "
                                "and time reversals, SHA-256. This is a proxy, not a generator family ID.",
            "partition_rule": "First eight group hash digits modulo 100: 0-69 train, "
                              "70-84 validation, 85-99 synthetic_test. No real timestamps.",
            "dataset_sha256": file_hash(ready / "dataset.npz"),
        }
        write_json(ready / "manifest.json", manifest)
        try:
            ready.rename(output)
        except OSError as error:
            if error.errno not in (errno.EEXIST, errno.ENOTEMPTY):
                raise
            other = json.loads((output / "manifest.json").read_text())
            if other != manifest or file_hash(output / "dataset.npz") != manifest["dataset_sha256"]:
                raise ValueError("A concurrent preparation produced different data") from error
    return manifest


def check_baselines(dataset):
    """Check the existing CPU classifiers on a fixed training sample and all validation rows."""
    with np.load(dataset, allow_pickle=False) as data:
        close, labels, partition = data["close"], data["label"], data["partition"]
    rng = np.random.default_rng(11)
    train = np.concatenate([
        rng.choice(np.flatnonzero((partition == "train") & (labels == label)), 1000, replace=False)
        for label in LABELS
    ])
    validation = np.flatnonzero(partition == "validation")
    # Center each completed synthetic curve. The raw close values can cross zero.
    x = close[np.concatenate((train, validation))].astype(np.float64)
    x -= x.mean(axis=1, keepdims=True)
    x /= np.maximum(x.std(axis=1, keepdims=True), 1e-8)
    models = fit_models(x[:len(train)], labels[train], {"pca_components": 4, "logistic_C": 1, "seed": 11})
    print(f"Training rows: {len(train)}, validation rows: {len(validation)}")
    print("model       accuracy  macro_F1  log_loss")
    for name, model in models.items():
        p = probabilities(model, x[len(train):])
        score = metrics(labels[validation], p, LABELS)
        print(f"{name:10}  {score['accuracy']:.6f}  {score['macro_f1_all_five_labels']:.6f}  "
              f"{score['log_loss']:.6f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=DATA_DIR / "FinChaPS-1D.zip")
    parser.add_argument("--output-dir", type=Path, default=DATA_DIR / "five_class_v1")
    parser.add_argument("--check-baselines", action="store_true",
                        help="Check the three project CPU baselines on the synthetic validation split.")
    args = parser.parse_args()
    result = prepare(args.archive, args.output_dir)
    print(f"{result['retained']} labeled sequences ready in {args.output_dir}")
    if args.check_baselines:
        check_baselines(args.output_dir / "dataset.npz")
