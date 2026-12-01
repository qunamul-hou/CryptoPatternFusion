"""Evaluate the fixed FinChaPS models on matched Gaussian perturbations of their synthetic test split."""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
import sklearn
import torch

from cpf.experiment import write_json
from cpf.patterns import LABELS, metrics, probabilities as ordered_probabilities
from evaluate_pattern_course import fit_knn5, normalize
from plot_finchaps_cnn import CLASSES, COLOR, NAME, save
from train_finchaps_cnn import DATA, MODELS, predict, restore, unit_scale


SIGMAS = (0.01, 0.03, 0.05, 0.10, 0.20)
NOISE_SEEDS = (101, 202, 303)
DETAIL_SIGMA = 0.10


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def saved_predictions(path, rows, labels):
    frame = pd.read_csv(path).set_index("source_row", verify_integrity=True)
    if len(frame) != len(rows):
        raise ValueError(f"Test sample count differs in {path.name}")
    frame = frame.loc[rows]
    if not np.array_equal(frame["true_label"], labels):
        raise ValueError(f"Test labels differ in {path.name}")
    return frame


def evaluate(run_dir, device, include_knn=False):
    protocol = json.loads((run_dir / "protocol.json").read_text())
    data_path = DATA / "dataset.npz"
    if digest(data_path) != protocol["dataset_sha256"] or protocol["labels"] != LABELS:
        raise ValueError("The dataset or class order differs from the training run")
    knn = None
    with np.load(data_path, allow_pickle=False) as data:
        partitions, curves, labels = data["partition"], data["close"], data["label"]
        test = partitions == "synthetic_test"
        rows, y = data["source_row"][test], labels[test]
        if len(rows) != protocol["split_counts"]["synthetic_test"] or len(np.unique(rows)) != len(rows):
            raise ValueError("Test sample counts or identifiers differ from the training run")
        clean = unit_scale(curves[test])
        predictions = saved_predictions(run_dir / "predictions.csv", rows, y)
        if include_knn:
            source = json.loads((run_dir.parent / "实验数据与结果.json").read_text())
            train = partitions == "train"
            if (source["knn_neighbors"] != 5 or source["labels"] != LABELS
                    or source["split_counts"] != protocol["split_counts"]
                    or int(train.sum()) != protocol["split_counts"]["train"]):
                raise ValueError("k-NN settings or split sizes differ from the original baseline")
            groups = data["group_id"]
            if np.intersect1d(groups[train], groups[~train]).size:
                raise ValueError("A training shape group also occurs in a held-out split")
            predictions["knn5"] = saved_predictions(
                run_dir.parent / "合成测试集逐条预测.csv", rows, y)["knn5"]
            knn = fit_knn5(normalize(curves[train]), labels[train])
    del curves
    models, checkpoints = {}, {}
    for name in MODELS:
        path = run_dir / f"{name}.pt"
        model, saved = restore(path, device)
        if saved["architecture"] != name or saved["labels"] != LABELS:
            raise ValueError(f"Unexpected checkpoint for {name}")
        models[name] = model
        checkpoints[name] = {"sha256": digest(path), "epoch": saved["epoch"]}

    case_row = protocol["case_source_row"]
    pos = np.flatnonzero(rows == case_row).item()
    sample = {"source_row": case_row, "label": str(y[pos]), "clean": clean[pos].tolist(),
              "seed": NOISE_SEEDS[0], "sigma": DETAIL_SIGMA}
    scores = []

    def score(values, sigma, seed):
        x = torch.from_numpy(values).unsqueeze(1).to(device)
        outputs = {name: predict(model, x) for name, model in models.items()}
        if knn is not None:
            outputs["knn5"] = ordered_probabilities(knn, normalize(values))
        for name, probabilities in outputs.items():
            predicted = np.asarray(LABELS)[probabilities.argmax(1)]
            if sigma == 0 and not np.array_equal(predicted, predictions[name]):
                raise ValueError(f"The clean {name} predictions did not reproduce the saved run")
            m = metrics(y, probabilities, LABELS)
            scores.append({"model": name, "sigma": sigma, "seed": seed, "n": m["n"],
                           "accuracy": m["accuracy"], "macro_f1": m["macro_f1_all_five_labels"],
                           "log_loss": m["log_loss"], "confusion_matrix": m["confusion_matrix"],
                           "recall": {label: m["per_class"][label]["recall"] for label in LABELS}})
        print(f"Completed sigma={sigma:g}, seed={seed}", flush=True)

    score(clean, 0.0, None)
    for seed in NOISE_SEEDS:
        # Share both the observation-level noise and its direction across models and amplitudes.
        noise = np.random.default_rng(seed).standard_normal(clean.shape, dtype=np.float32)
        for sigma in SIGMAS:
            perturbed = unit_scale(clean + sigma * noise)
            if seed == sample["seed"] and sigma == DETAIL_SIGMA:
                sample["perturbed"] = perturbed[pos].tolist()
            score(perturbed, sigma, seed)
    means = (pd.DataFrame(scores).groupby(["sigma", "model"], as_index=False)
             [["macro_f1", "accuracy", "log_loss"]].mean().to_dict("records"))
    result = {"dataset": protocol["dataset"], "dataset_sha256": protocol["dataset_sha256"],
            "split": "synthetic_test", "n": len(y), "labels": LABELS, "checkpoints": checkpoints,
            "device": device, "torch": str(torch.__version__), "numpy": np.__version__,
            "noise_seeds": list(NOISE_SEEDS), "sigmas": [0, *SIGMAS],
            "procedure": "Independent standard Gaussian noise per sample and time point, in units of "
                         "the original within-curve price range. Reuse the draw across levels and models. "
                         "Apply per-curve min-max scaling again before prediction. Keep original labels. "
                         "The clean predictions match the saved classes for every source_row and model.",
            "detail_sigma": DETAIL_SIGMA, "sample": sample, "mean_scores": means, "scores": scores}
    if include_knn:
        result["knn5"] = {"k": 5, "weights": "uniform", "metric": "euclidean", "search": "exact brute force",
                          "train_n": protocol["split_counts"]["train"], "fit_partition": "train",
                          "preprocessing": "Row z-score, then feature StandardScaler fitted on clean training rows only",
                          "sklearn": sklearn.__version__}
    return result


def plot_noise(out, result):
    plt.rcParams.update({"font.family": "sans-serif",
                         "font.sans-serif": ["Hiragino Sans GB", "Microsoft YaHei", "Noto Sans CJK SC", "DejaVu Sans"],
                         "axes.spines.top": False, "axes.spines.right": False, "axes.unicode_minus": False,
                         "font.size": 10, "axes.edgecolor": "#74817c", "axes.labelcolor": "#314039",
                         "xtick.color": "#425149", "ytick.color": "#425149", "axes.axisbelow": True})
    fig, (curve, trend, by_class) = plt.subplots(
        1, 3, figsize=(14.5, 4.7), gridspec_kw={"width_ratios": [1.02, 1.08, .98]})
    fig.subplots_adjust(left=.057, right=.986, bottom=.268, top=.80, wspace=.34)
    sample = result["sample"]
    levels, detail = result["sigmas"], result["detail_sigma"]
    t = np.arange(1, len(sample["clean"]) + 1)
    curve.plot(t, sample["perturbed"], lw=1, color="#7C9FB0", label=f"加噪 {sample['sigma']:.0%}")
    curve.plot(t, sample["clean"], lw=1.9, color="#263731", label="原始曲线")
    curve.set(xlabel="时间步", ylabel="归一化价格", xlim=(1, len(t)), ylim=(-.04, 1.05),
              xticks=[1, 50, 100, 150, 200], yticks=[0, .25, .5, .75, 1])
    curve.legend(loc="lower left", bbox_to_anchor=(0,1.02), frameon=False, ncol=2,
                 columnspacing=1.6, borderaxespad=0, fontsize=9, handlelength=1.6)

    labels = result["labels"]
    ys = np.arange(len(labels))
    for model, marker, dy in (("cnn1d", "o", -.10), ("gaf_cnn", "s", .10)):
        records = [s for s in result["scores"] if s["model"] == model]
        by_level = [[s["macro_f1"] for s in records if s["sigma"] == sigma] for sigma in levels]
        trend.fill_between(levels, [min(a) for a in by_level], [max(a) for a in by_level],
                           color=COLOR[model], alpha=.16, linewidth=0)
        trend.plot(levels, [np.mean(a) for a in by_level], marker=marker, ms=5, lw=2,
                   color=COLOR[model], label=NAME[model])
        last = np.mean(by_level[-1])
        trend.annotate(f"{last:.3f}", (levels[-1], last), xytext=(6, 0), textcoords="offset points",
                       va="center", fontsize=9, color=COLOR[model])
        selected = [s for s in records if s["sigma"] == detail]
        recalls = [np.mean([s["recall"][label] for s in selected]) for label in labels]
        by_class.scatter(recalls, ys+dy, color=COLOR[model], marker=marker, s=37, zorder=3)
    trend.set(xlabel="噪声标准差 / 原曲线价格极差", ylabel="五类宏平均 F1",
              xticks=[0,.05,.10,.15,.20], xlim=(-.007,.235),
              ylim=(max(0, trend.get_ylim()[0]-.01),1.01))
    trend.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    trend.legend(loc="lower left", bbox_to_anchor=(0,1.02), frameon=False, ncol=2,
                 columnspacing=1.5, borderaxespad=0, fontsize=9, handlelength=1.6)
    by_class.set(yticks=ys, yticklabels=[CLASSES[label] for label in labels],
                 ylim=(len(labels)-.45,-.55), xlabel="召回率")
    min_recall = min(s["recall"][label] for s in result["scores"] if s["sigma"] == detail for label in labels)
    first_pct = int(np.floor(100 * min_recall))
    tick_step = max(1, int(np.ceil((100-first_pct)/4)))
    by_class.set_xticks(np.arange(100, first_pct-1, -tick_step)[::-1]/100)
    margin = .001 * tick_step
    by_class.set_xlim(first_pct/100-margin, 1+margin)
    by_class.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    for ax, letter, title in [(curve,"a",f"同一条{CLASSES[sample['label']]}曲线"),
                              (trend,"b","噪声对识别效果的影响"),
                              (by_class,"c",f"{detail:.0%} 噪声下的各类召回率")]:
        ax.text(-.015, 1.30, letter, transform=ax.transAxes, fontfamily="DejaVu Sans", fontsize=18,
                fontweight="bold", color="#1E2B25", va="center")
        ax.text(.075, 1.30, title, transform=ax.transAxes, fontsize=14, color="#1E2B25", va="center")
        ax.grid(axis="x" if ax is by_class else "y", color="#DEE5DF", linewidth=.7)
    by_class.text(0,1.09,"召回率表示该类样本被正确识别的比例",transform=by_class.transAxes,
                  color="#52645A",fontsize=9,va="center")
    fig.text(.057,.085,f"FinChaPS-1D 合成测试集 · {result['n']:,} 条曲线 · 样本 {sample['source_row']:,}。"
             f"加噪后沿用生成标签。非零噪声下取 {len(result['noise_seeds'])} 次均值，中图阴影为这几次结果的范围。",
             fontsize=9,color="#506158")
    fig.text(.057,.036,"数据源  Khorani 等，FinChaPS-1D V1，CC BY 4.0，doi:10.17632/h9nb3bdntg.1",
             fontsize=8.4,color="#64736B")
    save(fig, out / "04_噪声与形态识别.png")


def plot_knn_comparison(out, result):
    styles = {"knn5": ("5-NN", "#447D9A", "D"), "cnn1d": (NAME["cnn1d"], COLOR["cnn1d"], "o"),
              "gaf_cnn": (NAME["gaf_cnn"], COLOR["gaf_cnn"], "s")}
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Heiti SC", "Microsoft YaHei",
                         "Noto Sans CJK SC", "Arial Unicode MS", "DejaVu Sans"], "pdf.fonttype": 42,
                         "font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#88958E", "axes.labelcolor": "#24362E",
                         "xtick.color": "#42534A", "ytick.color": "#42534A", "axes.axisbelow": True})
    fig = plt.figure(figsize=(12.25, 5.55), facecolor="white")
    trend = fig.add_axes([.081,.239,.399,.492])
    heat = fig.add_axes([.662,.248,.294,.466])
    levels = np.array(result["sigmas"])
    hardest = max(levels)
    labels = result["labels"]
    recalls = []
    for model, (name, color, mark) in styles.items():
        scores = [s for s in result["scores"] if s["model"] == model]
        groups = [[s["macro_f1"] for s in scores if s["sigma"] == level] for level in levels]
        mean = [np.mean(g) for g in groups]
        trend.fill_between(levels, [min(g) for g in groups], [max(g) for g in groups],
                           color=color, alpha=.16, linewidth=0)
        trend.plot(levels, mean, marker=mark, color=color, lw=2, ms=5.5, label=name)
        trend.annotate(f"{mean[-1]:.5f}", (hardest, mean[-1]), xytext=(6,0), textcoords="offset points",
                       va="center", color=color, fontsize=9, fontfamily="DejaVu Sans")
        strong = [s for s in scores if s["sigma"] == hardest]
        recalls.append([np.mean([s["recall"][label] for s in strong]) for label in labels])
    trend.set(xlabel="噪声标准差 / 单条曲线价格极差", ylabel="五类宏平均 F1", xlim=(-.006, hardest*1.19),
              xticks=[0,.05,.10,.15,.20], ylim=(max(0,trend.get_ylim()[0]-.002),1.005))
    trend.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    trend.grid(axis="y", color="#DDE4DF", lw=.8)
    trend.legend(ncol=3, loc="lower left", bbox_to_anchor=(0,1.05), frameon=False,
                 borderaxespad=0, columnspacing=1.25, handlelength=1.5, fontsize=10)

    values = np.asarray(recalls).T
    lo = max(0, np.floor(values.min()*10)/10)
    cmap = LinearSegmentedColormap.from_list("class_recall", ["#F4F6F2", "#A5C8B6", "#3B7563"])
    heat.pcolormesh(np.arange(len(styles)+1)-.5, np.arange(len(labels)+1)-.5, values,
                    vmin=lo, vmax=1, cmap=cmap, edgecolors="white", linewidth=1.5)
    for (r,c), value in np.ndenumerate(values):
        heat.text(c,r,f"{100*value:.2f}%",ha="center",va="center",fontfamily="DejaVu Sans",fontsize=11,
                  color="white" if value > lo+.74*(1-lo) else "#21382D")
    heat.set(xlim=(-.5,len(styles)-.5),ylim=(len(labels)-.5,-.5))
    heat.set_xticks(range(len(styles)),[s[0] for s in styles.values()])
    heat.set_yticks(range(len(labels)),[CLASSES[l] for l in labels])
    heat.xaxis.tick_top()
    heat.tick_params(axis="both",length=0,pad=8)
    for spine in heat.spines.values():
        spine.set_visible(False)
    for x, letter, title in ((.038,"a","三种模型随噪声强度的表现"),
                             (.562,"b",f"{hardest:.0%} 噪声下的各类召回率")):
        fig.text(x,.924,letter,fontsize=22,fontweight="bold",fontfamily="DejaVu Sans",va="center")
        fig.text(x+.036,.924,title,fontsize=16,va="center")
    fig.text(.602,.801,"每一格表示该类样本被正确识别的比例。",fontsize=9.8,color="#4D6256")
    fig.text(.04,.084,f"FinChaPS-1D 合成测试集 · {result['n']:,} 条曲线。三个模型使用相同的高斯噪声。"
             f"非零档位各重复 {len(result['noise_seeds'])} 次，图中取均值，阴影为重复实验的范围。",
             fontsize=9.2,color="#4C6156")
    fig.text(.04,.033,"数据源  Khorani 等，FinChaPS-1D V1，CC BY 4.0，DOI 10.17632/h9nb3bdntg.1",
             fontsize=8.4,color="#637369")
    stem = out / "06_三种模型抗噪对照"
    fig.savefig(stem.with_suffix(".png"),dpi=320,facecolor="white")
    fig.savefig(stem.with_suffix(".pdf"),facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--device", choices=["cpu", "cuda", "mps"], default="cpu")
    parser.add_argument("--include-knn", action="store_true",
                        help="Also evaluate the fixed five-neighbor baseline on the same inputs.")
    args = parser.parse_args()
    result = evaluate(args.run_dir, args.device, include_knn=args.include_knn)
    if args.include_knn:
        write_json(args.run_dir / "noise_sensitivity_knn5.json", result)
        plot_knn_comparison(args.run_dir, result)
    else:
        write_json(args.run_dir / "noise_sensitivity.json", result)
        plot_noise(args.run_dir, result)
