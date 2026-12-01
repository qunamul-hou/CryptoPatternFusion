"""Plot matched held-out FinChaPS predictions and paired, shape-group bootstrap intervals."""

import argparse
import hashlib
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter, NullLocator, MaxNLocator
import numpy as np
import pandas as pd

from plot_finchaps_cnn import CLASSES, COLOR, NAME, read


DATA = Path(__file__).resolve().parents[1] / "data/external/finchaps_v1/five_class_v1/dataset.npz"
MODELS = ("knn5", "cnn1d", "gaf_cnn", "seq_lr", "pca_lr", "prior")
NAMES = {**NAME, "knn5": "5-NN", "seq_lr": "序列逻辑回归", "pca_lr": "PCA + 逻辑回归", "prior": "类别先验"}
PAIRS = (("knn5", "cnn1d"), ("knn5", "gaf_cnn"), ("cnn1d", "gaf_cnn"))
REPEATS, SEED = 10_000, 1729
INK, MUTED, GRID = "#1E2B29", "#4F605B", "#DCE4DF"


def panel_data(run):
    baseline = read(run.parent / "实验数据与结果.json")
    protocol = read(run / "protocol.json")
    cnn = read(run / "results.json")
    labels = protocol["labels"]
    with DATA.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != protocol["dataset_sha256"]:
            raise ValueError("The dataset hash differs from the CNN training run")
    with np.load(DATA, allow_pickle=False) as data:
        if data["label_order"].tolist() != labels or baseline["labels"] != labels:
            raise ValueError("The class orders differ")
        test = data["partition"] == "synthetic_test"
        rows, truth = data["source_row"][test], data["label"][test]
        groups, group = np.unique(data["group_id"][test], return_inverse=True)
    if len(np.unique(rows)) != len(rows) or any(
        len(rows) != config["split_counts"]["synthetic_test"] for config in (protocol, baseline)
    ):
        raise ValueError("The test IDs or split sizes differ")
    predictions = {}
    for path, names in ((run / "predictions.csv", ("cnn1d", "gaf_cnn")),
                        (run.parent / "合成测试集逐条预测.csv", ("prior", "seq_lr", "pca_lr", "knn5"))):
        frame = pd.read_csv(path).set_index("source_row", verify_integrity=True)
        if len(frame) != len(rows):
            raise ValueError(f"Wrong prediction count in {path.name}")
        frame = frame.loc[rows]
        if not np.array_equal(frame["true_label"], truth):
            raise ValueError(f"Test labels differ for {path.name}")
        predictions.update({name: pd.Categorical(frame[name], categories=labels).codes for name in names})
    actual = pd.Categorical(truth, categories=labels).codes
    if min(actual.min(), *(v.min() for v in predictions.values())) < 0:
        raise ValueError("Unknown class in test labels or predictions")
    # One group contributes all of its curves to every model's confusion matrix.
    blocks = np.zeros((len(groups), len(MODELS), len(labels), len(labels)), dtype=np.int32)
    for m, name in enumerate(MODELS):
        np.add.at(blocks[:, m], (group, actual, predictions[name]), 1)
    counts = blocks.sum(axis=0)
    for m, name in enumerate(MODELS):
        saved = cnn[name]["test"] if name in cnn else baseline["scores"]["synthetic_test"][name]
        np.testing.assert_array_equal(counts[m], saved["confusion_matrix"], err_msg=name)
        np.testing.assert_allclose(macro_f1(counts[m]), saved["macro_f1_all_five_labels"], atol=1e-12, rtol=0)
    return labels, blocks, counts


def macro_f1(counts):
    denom = counts.sum(axis=-1) + counts.sum(axis=-2)
    tp = counts.diagonal(axis1=-2, axis2=-1)
    f1 = np.divide(2.0 * tp, denom, out=np.zeros_like(tp, dtype=float), where=denom > 0)
    return f1.mean(axis=-1)


def paired_intervals(blocks):
    # Groups with identical count vectors for all six models are interchangeable
    # when adding confusion matrices. Multinomial sampling preserves the pairing.
    n = len(blocks)
    profiles, frequencies = np.unique(blocks.reshape(n, -1), axis=0, return_counts=True)
    weights = np.random.default_rng(SEED).multinomial(n, frequencies/n, size=REPEATS)
    sampled = (weights @ profiles).reshape(REPEATS, *blocks.shape[1:])
    draws = macro_f1(sampled)
    observed = macro_f1(blocks.sum(axis=0))
    intervals = []
    for left, right in PAIRS:
        i, j = MODELS.index(left), MODELS.index(right)
        lo, hi = np.quantile(100*(draws[:, i] - draws[:, j]), [.025, .975])
        intervals.append((100*(observed[i] - observed[j]), lo, hi))
    return np.asarray(intervals)


def draw(run, labels, counts, n_groups, intervals):
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Heiti SC", "Microsoft YaHei", "Noto Sans CJK SC", "Arial Unicode MS", "DejaVu Sans"],
        "font.size": 11, "pdf.fonttype": 42, "axes.unicode_minus": False, "axes.axisbelow": True,
        "axes.spines.right": False, "axes.spines.top": False, "axes.edgecolor": "#82908A",
        "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": INK, "text.color": INK,
    })
    fig = plt.figure(figsize=(13.25, 7.05), facecolor="white")

    def title(x, y, letter, text):
        fig.text(x, y, letter, fontfamily="DejaVu Sans", fontsize=21, weight="bold", va="center")
        fig.text(x+.032, y, text, fontsize=16, weight="bold", va="center")

    title(.038,.950,"a","六种方法的整体表现")
    title(.038,.463,"b","高分模型的配对比较")
    title(.577,.950,"c","高分模型的错分方向")
    fig.add_artist(Line2D([.549,.549],[.157,.948],transform=fig.transFigure,color=GRID,lw=.8))

    ax = fig.add_axes([.157,.575,.282,.262])
    errors = counts.sum(axis=(1,2)) - counts.trace(axis1=1,axis2=2)
    scores = macro_f1(counts)
    colors = {"knn5":"#447D9A", **COLOR}
    markers = {"knn5":"D", "cnn1d":"o", "gaf_cnn":"s"}
    for i, (name, error, score) in enumerate(zip(MODELS, errors, scores)):
        color = colors.get(name, "#84918C")
        ax.hlines(i, 6, max(error,6), lw=1.2, color="#CBD8D1", zorder=1)
        ax.scatter(error, i, marker=markers.get(name,"o"), s=53, facecolor=color, edgecolor="white",
                   linewidth=.7, zorder=3)
        ax.annotate(f"{error:,}", (error,i), xytext=(7,0), textcoords="offset points", va="center",
                    fontsize=10.3, color=INK, fontfamily="DejaVu Sans")
        ax.text(1.21,i,f"{score:.4f}",transform=ax.get_yaxis_transform(),ha="right",va="center",
                fontsize=11.2, fontfamily="DejaVu Sans", color=INK)
    ax.set(xscale="log", xlim=(6,75000), ylim=(len(MODELS)-.48,-.52))
    ax.set_yticks(range(len(MODELS)),[NAMES[n] for n in MODELS])
    ax.set_xticks([10,100,1000,10000],["10","100","1,000","10,000"])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y",length=0,pad=9)
    ax.tick_params(axis="x",length=3,labelsize=9)
    ax.grid(axis="x",color=GRID,lw=.7)
    ax.text(0,1.125,"错分条数（对数刻度）",transform=ax.transAxes,color=MUTED,fontsize=10,va="center")
    ax.text(1.21,1.125,"宏平均 F1",transform=ax.transAxes,ha="right",va="center",color=MUTED,fontsize=10)

    ax = fig.add_axes([.216,.197,.275,.168])
    ax.axvline(0,color="#4F615B",lw=1,ls=(0,(3,3)),zorder=1)
    comp_labels = [f"{NAMES[a]} − {NAMES[b]}" for a,b in PAIRS]
    for i, (estimate, lo, hi) in enumerate(intervals):
        ax.hlines(i,lo,hi,color="#315E58",lw=2,zorder=2)
        ax.vlines([lo,hi], i-.095, i+.095,color="#315E58",lw=1.25)
        ax.plot(estimate, i, "o",ms=6.8,mfc="#25665E",mec="white",mew=.7,zorder=3)
    low = min(0,intervals[:,1].min())
    high = max(0,intervals[:,2].max())
    pad = max((high-low)*.10, .005)
    ticks = MaxNLocator(nbins=5, steps=[1,2,5,10]).tick_values(low-pad, high+pad)
    ax.set_xticks(ticks)
    ax.set(xlim=(ticks[0]-.2*pad,ticks[-1]+.2*pad),ylim=(2.46,-.50),xlabel="宏平均 F1 差值（百分点）")
    ax.set_yticks(range(len(PAIRS)),comp_labels,fontfamily="DejaVu Sans",fontsize=10.3)
    ax.yaxis.set_tick_params(length=0,pad=9)
    ax.spines["left"].set_visible(False)
    ax.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax.tick_params(axis="x",length=3,labelsize=9)
    ax.grid(axis="x",color=GRID,lw=.6)
    fig.text(.070,.407,"点为前者减后者的得分，横线为 95% 置信区间。",fontsize=10,color=MUTED)

    leaders = counts[:3]
    directions = sorted(((i,j) for i in range(len(labels)) for j in range(len(labels))
                         if i != j and leaders[:,i,j].any()),
                        key=lambda pair: -leaders[:,pair[0],pair[1]].sum())
    heat = np.array([leaders[:,i,j] for i,j in directions])
    ax = fig.add_axes([.752,.263,.214,.530])
    cmap = LinearSegmentedColormap.from_list("error_count",["#F5F7F5","#BDD8CB","#74A996","#265F53"])
    meshes = ax.pcolormesh(np.arange(4)-.5,np.arange(len(heat)+1)-.5,heat,
                           cmap=cmap,vmin=0,vmax=heat.max(),edgecolors="white",linewidth=1.5)
    for (row,col), count in np.ndenumerate(heat):
        color = "white" if count > .64*heat.max() else INK if count else "#87958E"
        ax.text(col,row,str(count),color=color,ha="center",va="center",fontsize=12.3,
                fontfamily="DejaVu Sans",weight="bold" if count else "normal")
    ax.set(xlim=(-.5,2.5),ylim=(len(heat)-.5,-.5))
    ax.set_yticks(range(len(heat)),[f"{CLASSES[labels[i]]} → {CLASSES[labels[j]]}" for i,j in directions])
    ax.set_xticks(range(3),[NAMES[n] for n in MODELS[:3]])
    ax.xaxis.tick_top()
    ax.tick_params(axis="both",length=0,pad=8,labelsize=10.5)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.text(.609,.883,"行表示真实类别 → 预测类别，仅列出现过的错分。",fontsize=10,color=MUTED)
    cax = fig.add_axes([.789,.204,.140,.012])
    cb = fig.colorbar(meshes,cax=cax,orientation="horizontal",ticks=[0,heat.max()//2,heat.max()])
    cb.solids.set_rasterized(False)
    cb.solids.set_edgecolor("face")
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=2,labelsize=8.5)
    cb.set_label("错分条数",fontsize=9,labelpad=1.8)

    n = int(counts[0].sum())
    fig.add_artist(Line2D([.038,.967],[.098,.098],transform=fig.transFigure,color=GRID,lw=.9))
    fig.text(.039,.061,f"FinChaPS-1D 合成测试集 · {n:,} 条曲线 · {n_groups:,} 个形状组。"
             f"固定模型，按形状组配对重采样 {REPEATS:,} 次。95% 区间针对每一对模型分别估计。",fontsize=9.3,color=MUTED)
    fig.text(.039,.022,"数据源  Khorani 等，FinChaPS-1D V1，CC BY 4.0，DOI 10.17632/h9nb3bdntg.1",
             fontsize=8.4,color="#66746E")
    stem = run / "05_分类结果与配对评价"
    fig.savefig(stem.with_suffix(".png"),dpi=320,facecolor="white")
    fig.savefig(stem.with_suffix(".pdf"),facecolor="white",metadata={"Title": "FinChaPS-1D 五类分类的留出测试评价"})
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    run = parser.parse_args().run_dir
    labels, blocks, counts = panel_data(run)
    intervals = paired_intervals(blocks)
    for (left,right), (estimate,lo,hi) in zip(PAIRS,intervals):
        print(f"{NAMES[left]} minus {NAMES[right]}: {estimate:+.4f} pp [{lo:+.4f}, {hi:+.4f}]")
    draw(run,labels,counts,len(blocks),intervals)
