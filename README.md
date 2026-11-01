# CryptoPatternFusion：最小可复现实验

GitHub 私有仓库：[qunamul-hou/CryptoPatternFusion](https://github.com/qunamul-hou/CryptoPatternFusion)。

论文研究优先。先检验“仅在过去行情中学到的表示，是否改善未来 30 分钟三分类概率”，再独立检查交易成本。当前版本为 **CPU、BTC/ETH/SOL 分别运行、六种可比较基线**，支持每次最多 93 天的完整月份本地实验，不包含实盘下单。

详细的数据、标签、时间切分、研究扩展和待决事项见 [最小实验规格](docs/最小实验规格_2026-10-26.md)。原项目的 2026-10-23 研究规划仍作为长期路线；本目录是可以运行的首批实现。

## 本地运行

Python 3.11。首次安装：

```bash
cd '/Users/houqunamul/Documents/课程文件/模式识别/btc波段信号/cryptopatternfusion'
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.lock.txt
python -m pip install -e . --no-deps
python -m unittest discover -s tests -v
python -m cpf download --config configs/pilot.json
python -m cpf run --config configs/pilot.json
python -m cpf report --config configs/pilot.json
```

本次交付已在此目录创建 `.venv`；可直接激活并运行。完整测试结果和真实数据运行状态见 [交付核查](docs/交付核查_2026-10-26.md)。

2026-10-30 新增跨月本地教程：[按步骤运行三个月 BTC 实验](docs/本地跨月操作教程_2026-10-30.md)。直接执行：

```bash
python -m cpf download --config configs/crossmonth.json
python -m cpf run --config configs/crossmonth.json
python -m cpf report --config configs/crossmonth.json
```

该配置固定 2025 年 1 月训练、2 月验证、3 月开发评价。六个官方归档共用缓存，但单月与跨月实验各用自己的数据清单，不覆盖原单月清单。`report` 只读取与当前配置一致的最新已完成运行，不重新训练。当前仍为内存内实现；跨年分片和 D1–D4 调度尚未实现。

BTC 通过后，以完全相同的日期、标签、模型与成本参数分别运行 ETH 和 SOL：

```bash
python -m cpf download --config configs/eth_crossmonth.json
python -m cpf run --config configs/eth_crossmonth.json
python -m cpf report --config configs/eth_crossmonth.json
python -m cpf download --config configs/sol_crossmonth.json
python -m cpf run --config configs/sol_crossmonth.json
python -m cpf report --config configs/sol_crossmonth.json
```

三个合约独立拟合、独立回测，清单与运行目录分别保存；共享同一 UTC 日期边界，避免资产间的数据串用。组合账户和跨资产共享模型另行设计。

## 三币种通过后：本地四折

操作教程：[本地月度前推验证](docs/本地多折操作教程_2026-11-01.md)。本轮分别以 2025 年 3/4/5/6 月为评价月，每折使用前两个月训练/验证，三资产共 12 组任务。模型和成本参数沿用原设置；每组依旧最多加载三个月。原论文跨年 D1–D4 和候选留出不变。

```bash
python -m cpf walkforward-download --config configs/walkforward_local.json
python -m cpf walkforward-run --config configs/walkforward_local.json
python -m cpf walkforward-report --config configs/walkforward_local.json
```

旧运行只有在配置、核心实验代码、环境与原始字节一致时才复用。报告在 `reports/cpf_local_walkforward_v1/`，含分折指标、四折汇总、验证期选定的参考和日期块探索性区间。报告不完整时不会静默给出全套汇总。完整操作和统计限制见教程。

`download` 从 Binance 官方公共归档获取 2025 年 1 月 BTCUSDT 永续合约 1 分钟行情和资金费率，校验各自 SHA-256。无需交易密钥。`run` 离线使用已校验的原始文件；缺文件、错误配置、空分区和校验失败均会退出，不会制造数据继续训练。

每次运行创建独立 `artifacts/<run_id>/`，包含配置、依赖版本、代码哈希、数据清单、事件表、训练来源、模型、逐样本概率、指标、逐笔交易和分钟净值。先看 `comparison.csv` 和 `quality.json`。`status.json` 为 `completed` 才表示本次运行完成。模型文件仅供可信本地环境使用。

## 首版固定范围

- 数据：BTCUSDT、USDⓈ-M 永续合约、UTC 2025-01-01 至 2025-02-01，右端不含。
- 输入：96 根已完成 5 分钟 K 线；30 分钟主标签；15/60 分钟通过修改配置另跑。
- 训练/验证/开发评价：1–20 日 / 21–25 日 / 26–31 日；每段清除完整历史依赖和最大 60 分钟标签跨界。
- 基线：类别先验、汇总特征 LR、完整序列 LR、HistGB、PCA→LR、汇总特征＋PCA→LR。
- 分类主指标：自然分布 log loss；交易诊断另记手续费、滑点、实际历史资金费率。
- 首版资金费估值采用结算分钟成交价代理；不是逐笔成交模拟。短期 Sharpe 仅供排错。

PCA 是无监督表示基线，当前拼接是对照模型，不代表论文创新已成立。后续在同一协议中加入 TCN/CNN、VICReg、状态融合，并以消融验证贡献。

2026-10-30 已确认后续范围：数值深度表示（TS2Vec、TCN）与图像/跨视图路线（CNN、VICReg）都开展，深度训练使用华为云 GPU，按阶段建立独立对照。当前代码仍为上述 CPU pilot。候选最终留出期的数据使用史、云端具体实例待核实；GitHub 私有仓库已创建。

## 仓库组织

```text
cryptopatternfusion/
├── README.md
├── pyproject.toml
├── requirements.lock.txt             # 已验证环境，重新安装时先安装再 -e . --no-deps
├── .gitignore
├── configs/pilot.json
├── configs/crossmonth.json           # 1月训练、2月验证、3月开发评价
├── configs/eth_crossmonth.json       # ETH，相同日期与参数
├── configs/sol_crossmonth.json       # SOL，相同日期与参数
├── configs/walkforward_local.json    # 本地 M1–M4、三资产、日期块比较设置
├── docs/本地跨月操作教程_2026-10-30.md
├── docs/本地多折操作教程_2026-11-01.md
├── docs/最小实验规格_2026-10-26.md
├── docs/交付核查_2026-10-26.md
├── src/cpf/
│   ├── __init__.py
│   ├── __main__.py                    # 单实验与 walkforward 的下载/运行/汇总入口
│   ├── data.py                        # 官方归档、校验、解析、聚合
│   ├── events.py                      # 过去特征、自动标签、严格分区
│   ├── experiment.py                  # 六个基线、训练记录、统一评价
│   ├── evaluate.py                    # 概率指标、单持仓回测、账本
│   └── walkforward.py                 # 月度前推、运行复用、配对日期块区间
└── tests/                            # 协议、日期一致性和同步日期块检查
```

`data/`、`artifacts/`、`reports/`、`.venv/` 不上传 GitHub。仓库保存代码、配置、依赖锁定文件、文档与测试；公开数据只保留来源与校验清单。
