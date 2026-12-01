# FinChaPS 五类形态识别数据

这一轮用带现成标签的合成收盘价曲线检验模型能否识别形态。每条输入有 200 个点，输出为头肩顶、头肩底、双顶、双底或其他。五类共 150,714 条。数据没有交易品种、真实时间戳或成交量，适合比较同一生成分布上的形态分类方法。BTC 永续合约的识别能力需要独立的真实行情评价。

原数据来自 Mohammad Khorani、Fatemeh Abouei Mehrizi、Samira Tajik 和 Mahdi Bahaghighat 的 *FinChaPS 1D/2D: Financial Chart Pattern Synthesis*，Mendeley Data V1（2026）。CC BY 4.0 允许在署名并说明改动的条件下分享和改编。项目保留原压缩包，派生的 NumPy 文件内也含署名、DOI、许可链接和改动说明。[作者发布页](https://data.mendeley.com/datasets/h9nb3bdntg/1) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

## 五类样本与分区

逐行核对原 CSV 得到 271,180 条、9 类。输入字段为 `Y1` 到 `Y200`，标签字段为 `Class`。按下表映射标签，仅原始 `Other` 进入“其他”。单顶、三顶及其反向形态均排除。

| 项目类别 | CSV 原标签 | 训练 | 验证 | 合成测试 | 合计 |
| --- | --- | ---: | ---: | ---: | ---: |
| 头肩顶 | Head And Shoulder | 21,136 | 4,475 | 4,509 | 30,120 |
| 头肩底 | Inverse Head And Shoulder | 21,032 | 4,562 | 4,526 | 30,120 |
| 双顶 | Double | 21,075 | 4,549 | 4,490 | 30,114 |
| 双底 | Inverse Double | 21,012 | 4,533 | 4,570 | 30,115 |
| 其他 | Other | 20,986 | 4,632 | 4,627 | 30,245 |
| **合计** | | **105,241** | **22,751** | **22,722** | **150,714** |

原文件按类别连续排列。本项目自行创建约 70%／15%／15% 的开发分区。先将每条曲线单独缩放到 0–1、量化至 0.001，再把可以匹配的上下翻转或时间反转曲线归为同一组。按组的哈希值分配分区，共 150,519 组，跨分区相同组数为零。此变换只用于分组，模型输入另行读取价格。源文件缺少生成模板及增强批次编号，带噪声或时间变形的近似样本仍可能跨区。合成测试分数能衡量同源数据上的表现。

筛选后的 float32 输入全部有限，完全重复的序列、同序列标签冲突和常数曲线均为 0 条。213 条含零或负数，数值模型可以对每条曲线做均值与标准差归一化。现有真实 BTC 流程的对数价格变换要求正价格，其深度检查点的输入规格为 96 步 × 5 通道。使用新数据训练深度模型时，应将输入适配为 200 步 × 1 通道并重新拟合。

## 本地读取和复现

在已安装项目依赖的 Python 3.11 环境中，从仓库根目录运行。当前机器已备好原包和处理后的数据。

```bash
PYTHONPATH=src python scripts/prepare_finchaps.py --check-baselines
```

在新机器上先取得作者的原包。准备脚本会核对发布方 SHA-256。

```bash
mkdir -p data/external/finchaps_v1
curl -fL --retry 3 -o data/external/finchaps_v1/FinChaPS-1D.zip \
  'https://data.mendeley.com/public-files/datasets/h9nb3bdntg/files/7e6800fa-30d7-4973-9caa-bf1a301f2689/file_downloaded'
PYTHONPATH=src python scripts/prepare_finchaps.py
```

处理后的文件包含 `close`、`label`、`partition`、`group_id` 及可追溯原 CSV 的行号 `source_row`。分区名为 `train`、`validation`、`synthetic_test`。完整类别计数、输入输出的文件摘要和映射见同目录的 `manifest.json`。

```python
import numpy as np

with np.load("data/external/finchaps_v1/five_class_v1/dataset.npz", allow_pickle=False) as data:
    train = data["partition"] == "train"
    x_train = data["close"][train]
    y_train = data["label"][train]
    print(x_train.shape, y_train.shape)  # (105241, 200), (105241,)
```

## 首次本地验证

固定随机种子 11，在训练分区每类抽取 1,000 条，共 5,000 条。每条曲线按自身均值和标准差缩放，复用项目原有的三个 CPU 分类器，逻辑回归参数 C 为 1，PCA 取 4 维。各流水线的特征标准化和 PCA 均仅用这 5,000 条拟合。下表来自全部 22,751 条合成验证样本，本轮评分范围仅为验证分区。

| 模型 | 准确率 | 五类 macro-F1 | log loss |
| --- | ---: | ---: | ---: |
| 类别先验 | 19.67% | 0.0657 | 1.6094 |
| 序列逻辑回归 | 96.83% | 0.9682 | 0.1101 |
| PCA＋逻辑回归 | 93.64% | 0.9366 | 0.2614 |

这里检验的是合成模板上的形态可分性。原来的 20 条 BTC 人工标签曾用于制定标注规则，可供后续适配时观察真实行情的错误类型。论文中有关真实合约的准确率仍需要独立标签和新时段。

## 其他有开放许可的选择

| 数据集 | 适用范围 |
| --- | --- |
| Synthetic Chart Patterns，CC0 | 50,000 张合成价格图，含四种目标形态的检测框。每张都有一个正例，没有专门的无形态负样本。适合图像定位。[发布页](https://huggingface.co/datasets/sfwef3/synthetic-chart-patterns) |
| AI Trader Project，CC BY 4.0 | 1,110 张真实股票两分钟 K 线图，每张覆盖一天。只标双顶、双底和头肩顶，适合这三种形态的跨数据来源图像检查。[发布页](https://universe.roboflow.com/ai-trader-project/stocks-3patterns-2m-sept2023-mcydk) |
