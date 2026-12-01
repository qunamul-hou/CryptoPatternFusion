"""Draw classroom figures from a completed FinChaPS CNN experiment."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FuncFormatter, LogLocator, MaxNLocator, NullFormatter
import numpy as np


MODELS = ("cnn1d", "gaf_cnn")
NAME = {"cnn1d": "1D-CNN", "gaf_cnn": "GAF-CNN"}
COLOR = {"cnn1d": "#127167", "gaf_cnn": "#b25528"}
CLASSES = {"head_shoulders_top": "头肩顶", "head_shoulders_bottom": "头肩底",
           "double_top": "双顶", "double_bottom": "双底", "other": "其他"}


def read(path):
    return json.loads(path.read_text())


def save(fig, path):
    fig.savefig(path, dpi=230, bbox_inches="tight", pad_inches=0.13, facecolor="white")
    plt.close(fig)


def learning_curves(out, results):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.15), layout="constrained")
    all_validation_f1 = []
    for name in MODELS:
        h = read(out / f"{name}_history.json")
        epochs = [r["epoch"] for r in h]
        ticks = [r["validation_macro_f1"] for r in h]
        all_validation_f1.extend(ticks)
        for field, style, marker, label in (("train_loss", "--", "s", "训练"), ("validation_loss", "-", "o", "验证")):
            axes[0].plot(epochs, [r[field] for r in h], linestyle=style, marker=marker, ms=3.2,
                         color=COLOR[name], label=NAME[name] + " " + label)
        axes[1].plot(epochs, ticks, "o-", ms=4, color=COLOR[name], label=NAME[name])
        selected = results[name]["selected_epoch"]
        item = next(r for r in h if r["epoch"] == selected)
        axes[0].plot(selected, item["validation_loss"], marker="o", ms=8.5, fillstyle="none",
                     color=COLOR[name], markeredgewidth=1.25)
    axes[0].set(title="训练与验证损失", ylabel="交叉熵（对数刻度）", yscale="log")
    axes[0].yaxis.set_major_locator(LogLocator(base=10, subs=(1, 3)))
    axes[0].yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:.3g}"))
    axes[0].yaxis.set_minor_formatter(NullFormatter())
    lower = max(0, min(all_validation_f1) - .004)
    axes[1].set(title="各轮验证集分类表现", ylabel="五类宏平均 F1", ylim=(lower,1.0005))
    for ax in axes:
        ax.set_xlabel("训练轮次")
        ax.set_xticks(epochs)
        ax.grid(axis="y", alpha=.24)
    axes[0].legend(ncol=2, fontsize=8.5, frameon=False)
    axes[1].legend(frameon=False)
    fig.suptitle("FinChaPS 五类形态识别的学习曲线", fontsize=16)
    save(fig, out / "01_训练与验证曲线.png")


def confusion(out, results, classes):
    fig, axes = plt.subplots(1, 2, figsize=(10.7, 4.8), layout="constrained")
    cmap = LinearSegmentedColormap.from_list("correct_share", ["#f5f7f4", "#9fcfc3", "#1d6058"])
    for ax, name in zip(axes, MODELS):
        s = results[name]["test"]
        cm = np.array(s["confusion_matrix"])
        share = 100 * cm / cm.sum(1, keepdims=True)
        ax.imshow(share, cmap=cmap, vmin=0, vmax=100)
        for (row, col), count in np.ndenumerate(cm):
            label = f"{count:,}\n{share[row,col]:.2f}%" if count else "0"
            ax.text(col, row, label, ha="center", va="center", fontsize=9.4,
                    color="white" if share[row,col] > 55 else "#233335" if count else "#919c99")
        ax.set_xticks(range(5), classes)
        ax.set_yticks(range(5), classes)
        ax.tick_params(length=0)
        ax.set_xlabel("预测类别")
        ax.set_ylabel("真实类别")
        ax.set_title(f"{NAME[name]}    错分 {s['n'] - s['correct']} 条", fontsize=13)
    fig.suptitle("同一合成测试集的五类混淆矩阵", fontsize=16)
    save(fig, out / "02_测试集混淆矩阵.png")


def case_plot(out, case, labels, classes):
    fig, axes = plt.subplots(2, 2, figsize=(10.7, 6.75), layout="constrained")
    price = np.array(case["price"])
    axes[0,0].plot(np.arange(1, len(price)+1), price, color="#344953", lw=2)
    axes[0,0].set(title="原始价格曲线", xlabel="观察点", ylabel="合成收盘价", xlim=(1,200))
    axes[0,0].grid(axis="y", alpha=.22)

    u = (price - price.min()) / (price.max() - price.min())
    angle = np.arccos(np.clip(u.reshape(50, 4).mean(axis=1), 0, 1))
    img = axes[0,1].imshow(np.cos(angle[:,None]+angle[None,:]), cmap="RdBu_r", vmin=-1, vmax=1,
                           origin="lower", interpolation="nearest", extent=(.5,50.5,.5,50.5))
    axes[0,1].set(title="同一条曲线的 GAF 编码", xlabel="四点均值的序号", ylabel="四点均值的序号")
    fig.colorbar(img, ax=axes[0,1], shrink=.82, ticks=[-1, 0, 1], label="编码值")

    idx = labels.index(case["true_label"])
    centers = np.array(case["starts"]) + 1 + (case["width"]-1)/2
    for name in MODELS:
        info = case["models"][name]
        delta = 100*(info["probabilities"][idx] - np.asarray(info["masked_probabilities"])[:,idx])
        axes[1,0].plot(centers, delta, ".-", ms=4.5, color=COLOR[name], label=NAME[name])
    axes[1,0].axhline(0, color="#7b8785", lw=.8)
    axes[1,0].grid(axis="y", alpha=.22)
    axes[1,0].set(title="遮住哪一段会改变双顶得分", xlabel="20 点遮挡窗口的中心位置",
                  ylabel="双顶概率下降值（百分点）", xlim=(1,200))
    axes[1,0].legend(frameon=False, fontsize=9)

    prior = read(out.parent / "实验数据与结果.json")
    if prior["labels"] != labels:
        raise ValueError("Baseline and CNN probability columns differ")
    reference = next(a for a in prior["examples"] if a["id"] == str(case["source_row"]))
    if reference["actual"] != case["true_label"] or not np.array_equal(reference["close"], price):
        raise ValueError("Baseline example and CNN example differ")
    sets = [("序列逻辑回归", "#808c91", reference["probabilities"])]
    sets.extend((NAME[n], COLOR[n], case["models"][n]["probabilities"]) for n in MODELS)
    pos = np.arange(5)
    for offset, (model, color, p) in enumerate(sets):
        axes[1,1].barh(pos+(offset-1)*.22, 100*np.array(p), height=.21, label=model, color=color)
        best = int(np.argmax(p))
        axes[1,1].text(100*p[best]-1.1, best+(offset-1)*.22, f"{100*p[best]:.1f}%",
                       ha="right", va="center", fontsize=7.3, color="white")
    axes[1,1].set_yticks(pos, classes)
    axes[1,1].invert_yaxis()
    axes[1,1].set(xlim=(0,102), xlabel="模型给出的类别概率（%）", title="三个分类器如何判断这条曲线")
    axes[1,1].legend(loc="lower right", frameon=False, fontsize=8.5)
    axes[1,1].xaxis.set_major_locator(MaxNLocator(6))
    fig.suptitle(f"原数据第 {case['source_row']:,} 条样本    生成标签为{CLASSES[case['true_label']]}", fontsize=16)
    save(fig, out / "03_双顶样例与遮挡分析.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    out = parser.parse_args().run_dir
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Hiragino Sans GB",
                         "Heiti SC", "Microsoft YaHei", "Noto Sans CJK SC", "DejaVu Sans"],
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.unicode_minus": False, "axes.labelcolor": "#324044",
                         "font.size": 10, "axes.titlesize": 12.5, "legend.fontsize": 9})
    labels = read(out / "protocol.json")["labels"]
    classes = [CLASSES[k] for k in labels]
    results = read(out / "results.json")
    learning_curves(out, results)
    confusion(out, results, classes)
    case_plot(out, read(out / "case.json"), labels, classes)
