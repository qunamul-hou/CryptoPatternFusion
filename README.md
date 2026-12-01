# CryptoPatternFusion

> **Financial Chart Pattern Recognition, Noise Robustness & Financial Time-Series Modeling**  
> Public Repository: [qunamul-hou/CryptoPatternFusion](https://github.com/qunamul-hou/CryptoPatternFusion)

`CryptoPatternFusion` is a reproducible research codebase exploring pattern representation, model comparison, and strict leakage-controlled evaluation on financial time series. It contains two clearly separated experimental tracks:

1. **Public Five-Class Financial Chart Pattern Study (FinChaPS-1D)** — A full empirical benchmark comparing non-parametric contour distance (`5-NN`), linear baselines (`Prior`, `PCA+LR`, `Seq-LR`), 1D temporal convolution (`1D-CNN`), and 2D Gramian Angular Summation Field convolution (`GASF-CNN`) on **150,714 shape-group isolated curves**, covering clean paired bootstrap inference, 0%–20% Gaussian noise stress testing, 48-D penultimate latent manifold drift, probability calibration (`ECE` / `Brier`), and selective risk–coverage analysis.
2. **Perpetual Futures Walk-Forward & Representation Learning Pipeline** — An earlier development suite built on official Binance USDⓈ-M public archives (`BTCUSDT`, `ETHUSDT`, `SOLUSDT`) with strict historical/label purging, 4-fold monthly walk-forward validation, execution/fee/slippage/funding cost decomposition, and cloud GPU (`TCN`, `PatchTST`, masked SSL) smoke benchmarks.

> **Scope & Academic Integrity Boundary:**  
> The FinChaPS-1D benchmark evaluates **complete, pre-observed synthetic 200-point price curves** (without timestamps, asset symbols, or future return labels). High synthetic pattern accuracy **does not imply live-market forecasting accuracy or trading profitability**, and results from the two tracks are never conflated.

---

## 1. FinChaPS-1D Five-Class Pattern Recognition & Noise Robustness

### Architecture & Evaluation Protocol
- **Dataset:** Public [FinChaPS-1D v1](https://data.mendeley.com/datasets/h9nb3bdntg/1) (CC BY 4.0, Khorani et al., 2026), filtered to 5 explicit classes: `head_shoulders_top` (头肩顶), `head_shoulders_bottom` (头肩底), `double_top` (双顶), `double_bottom` (双底), and `other` (其他) — **150,714 curves × 200 points**.
- **Leakage Prevention (Canonical Shape-Group Hashing):** Every curve is `[0, 1]`-normalized, quantized to `0.001`, canonicalized across 4 symmetries (identity, time-reverse, price-inversion, combined), and SHA-256 grouped into **150,519 distinct shape groups** before partitioning (`Train: 105,241` / `Val: 22,751` / `Test: 22,722`; **0 cross-split group overlap**).
- **Matched Paired & Perturbation Evaluation:** All 6 models are evaluated on the exact same `source_row`-aligned 22,722 test curves, with **10,000-draw paired shape-group bootstrap** (22,704 test groups, seed `1729`) and matched Gaussian perturbations (`σ ∈ {0%, 1%, 3%, 5%, 10%, 20%}` of each curve's price range, 3 noise seeds `101 / 202 / 303` shared identically across `5-NN`, `1D-CNN`, and `GASF-CNN`).

![Recognition Pathways & Row 63,297 Probabilities](docs/figures/fig2_mechanism.png)

### Clean Synthetic Test Results (22,722 Curves)

| Model | Val Macro-F1 | Test Accuracy (%) | Test Macro-F1 | Test Log-Loss | Test Errors |
|---|---:|---:|---:|---:|---:|
| Class Prior (`prior`) | 0.06575 | 19.844 | 0.06623 | 1.60946 | 18,213 |
| 4-D PCA + Logistic Regression (`pca_lr`) | 0.93716 | 93.557 | 0.93587 | 0.25691 | 1,464 |
| Full-Sequence Logistic Regression (`seq_lr`) | 0.97334 | 97.289 | 0.97276 | 0.07760 | 616 |
| **5-Nearest Neighbors (`knn5`)** | **0.99956** | **99.943** | **0.99943** | **0.00393** | **13** |
| 1D-CNN (9,877 params, `cnn1d`) | 0.99841 | 99.890 | 0.99889 | 0.00415 | 25 |
| GASF 2D-CNN (10,901 params, `gaf_cnn`) | 0.99841 | 99.868 | 0.99867 | 0.00609 | 30 |

- **UpSet Error-Set Anatomy:** Across the top 3 models, the union of clean errors is only **41** curves; **`5-NN` has 0 unique errors** (all 13 `5-NN` errors are a strict subset of CNN errors, with 8 shared by all three).
- **Paired Bootstrap 95% CIs (percentage points):** `5-NN − 1D-CNN = +0.0531 [+0.0180, +0.0888]`, `5-NN − GASF-CNN = +0.0752 [+0.0355, +0.1192]`, while `1D-CNN − GASF-CNN = +0.0221 [−0.0221, +0.0666]` crosses zero.

![Clean Benchmark Landscape & UpSet Error Overlap](docs/figures/fig3_benchmark_clean.png)

### Noise Stress Testing, Alluvial Error Flow & Deep Mechanistic Evaluation

| Noise σ / Price Range | `5-NN` Macro-F1 | `1D-CNN` Macro-F1 | `GASF-CNN` Macro-F1 | `1D-CNN` Log-Loss | `GASF-CNN` Log-Loss |
|---:|---:|---:|---:|---:|---:|
| 0% (Clean) | 0.99943 | 0.99889 | 0.99867 | 0.0041 | 0.0061 |
| 1% | 0.99943 | 0.99885 | 0.99863 | 0.0042 | 0.0062 |
| 3% | 0.99944 | 0.99866 | 0.99848 | 0.0046 | 0.0067 |
| 5% | 0.99944 | 0.99834 | 0.99816 | 0.0057 | 0.0077 |
| **10% (Rank Reversal)** | **0.99944** | 0.99373 | **0.99567** | 0.0189 | **0.0145** |
| **20% (Strong Noise)** | **0.99935** | 0.92938 | **0.97418** | 0.1730 | **0.0722** |

- **Rank Reversal & Class-Specific Collapse:** At `10%` noise, `GASF-CNN` overtakes `1D-CNN` in both Macro-F1 and Log-Loss. At `20%` noise, **89.8%** of `1D-CNN`'s errors (`1,410 / 1,569.3`) collapse unidirectionally into **`double_bottom → head_shoulders_bottom`** (double-bottom recall drops to **68.61%**), whereas `GASF-CNN` retains **98.65%** double-bottom recall (only `43` such errors) and `5-NN` maintains **99.97%** (`0` such errors).
- **48-D Latent Drift & 8× Better Calibration (20% Noise, Seed 101):**
  - `double_bottom ↔ head_shoulders_bottom` 48-D centroid distance shrinks **42.8%** (`5.39 → 3.08`, directional drift ratio **35.4%**) in `1D-CNN` vs **27.0%** (`5.68 → 4.15`, drift ratio **17.4%**) in `GASF-CNN`.
  - Expected Calibration Error (`ECE`): **`0.0028`** (`GASF-CNN`) vs `0.0223` (`1D-CNN`, ~8× worse overconfidence); Brier Score: **`0.0383`** vs `0.1031`.
  - Selective Classification Risk at 90% Coverage: **`0.38%`** (`GASF-CNN`, `AURC = 0.00142`) vs `3.50%` (`1D-CNN`, `AURC = 0.00838` — **9.3× higher risk**).

![Noise Spectrum & 5-Class Recall Trajectories](docs/figures/fig7_noise_landscape.png)

![20% Noise Confusion Matrices & Alluvial Error Flow](docs/figures/fig8_confusion_alluvial.png)

![48-D Latent Manifold Drift, Calibration & Selective Risk-Coverage](docs/figures/fig9_latent_calibration.png)

<details>
<summary><b>Additional Evaluation Figures (5-Class Envelopes, Paired Bootstrap, Training Dynamics, Row 90,363 Attribution & Entropy)</b></summary>

![5-Class Envelopes & Mean GASF Fingerprints](docs/figures/fig1_morphology_gasf.png)
![Paired Bootstrap Ridges & Clean Confusion Directions](docs/figures/fig5_paired_bootstrap.png)
![Training Dynamics & Cosine Schedule](docs/figures/fig4_training_dynamics.png)
![Row 63,297 Occlusion Sensitivity](docs/figures/fig6_case63297_occlusion.png)
![Row 90,363 Double-Bottom Collapse Attribution](docs/figures/fig10_db_mechanistic_case.png)
![Decision Margin & Predictive Shannon Entropy](docs/figures/fig11_margin_entropy.png)

</details>

---

## 2. Quickstart & Reproducibility

### Environment Setup (Python ≥ 3.11)

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.lock.txt
python -m pip install -e . --no-deps
python -m unittest discover -s tests -v
```

> Note: `requirements.lock.txt` locks core CPU dependencies (`numpy`, `pandas`, `scikit-learn`). Deep learning and plotting scripts additionally require `torch` (tested with `2.6.0`), `matplotlib`, and `scipy`.

### Reproducing the FinChaPS-1D Experiments

1. Download `FinChaPS-1D.zip` from [Mendeley Data (DOI: 10.17632/h9nb3bdntg.1)](https://data.mendeley.com/datasets/h9nb3bdntg/1) into `data/external/finchaps_v1/FinChaPS-1D.zip` (details in [docs/FinChaPS五类形态数据.md](docs/FinChaPS五类形态数据.md)).
2. Prepare shape-group isolated splits, run classical baselines, train CNNs, and evaluate matched Gaussian noise:

```bash
PYTHONPATH=src:scripts python scripts/prepare_finchaps.py --archive data/external/finchaps_v1/FinChaPS-1D.zip
PYTHONPATH=src:scripts python scripts/evaluate_pattern_course.py
PYTHONPATH=src:scripts python scripts/train_finchaps_cnn.py --device mps   # or cuda / cpu
PYTHONPATH=src:scripts python scripts/plot_finchaps_cnn.py <run_dir>
PYTHONPATH=src:scripts python scripts/plot_finchaps_test_evaluation.py <run_dir>
PYTHONPATH=src:scripts python scripts/evaluate_finchaps_noise.py <run_dir> --device mps --include-knn
```

---

## 3. Earlier Development Track: Perpetual Futures Walk-Forward & Cost Analysis

The repository also preserves the reproducible earlier research pilot evaluating 30-minute triple-barrier path classification (`BTCUSDT`, `ETHUSDT`, `SOLUSDT` USDⓈ-M perpetual futures, 96 × 5-minute bars, 0-minute entry delay, strict boundary purging):

- **Single-month & 3-month cross-month baselines:** `configs/{pilot,crossmonth,eth_crossmonth,sol_crossmonth}.json`
- **4-fold monthly walk-forward (M1–M4 × 3 assets = 12 tasks) with paired 7-day circular block bootstrap:**
  ```bash
  python -m cpf walkforward-download --config configs/walkforward_local.json
  python -m cpf walkforward-run --config configs/walkforward_local.json
  python -m cpf walkforward-report --config configs/walkforward_local.json
  python -m cpf walkforward-cost-report --config configs/walkforward_local.json
  ```
- **Cloud GPU TCN, PatchTST & Masked SSL smoke benchmarks:** `configs/{deep_btc_m1,pattern_smoke_v1,pattern_tcn_smoke_v1,pattern_patchtst_smoke_v1,pattern_ssl_smoke_v1}.json`, documented in `docs/`.

---

## 4. Repository Structure

```text
cryptopatternfusion/
├── README.md
├── pyproject.toml
├── requirements.lock.txt             # Verified core CPU dependencies
├── .gitignore                        # Excludes raw data/, artifacts/, reports/, .venv/, local notes
├── configs/                          # Experiment configurations (walk-forward, deep TCN/PatchTST/SSL)
├── schemas/                          # Pattern annotation JSON schema (v2)
├── docs/                             # Protocols, tutorials, FinChaPS specs & docs/figures/ showcase PNGs
├── src/cpf/
│   ├── __main__.py                   # CLI entrypoints (download/run/report/walkforward/deep/pattern)
│   ├── data.py                       # Official Binance public archive verification & aggregation
│   ├── events.py                     # Strict causal feature construction & boundary purging
│   ├── experiment.py                 # Six classical baselines & unified evaluation
│   ├── evaluate.py                   # Probability metrics & single-position backtest ledger
│   ├── walkforward.py                # Multi-fold walk-forward & paired date-block bootstrap
│   ├── costs.py                      # Execution PnL, fee, slippage & funding cost decomposition
│   ├── deep.py / patchtst.py         # Supervised TCN & PatchTST models
│   ├── patterns.py / pattern_deep.py / pattern_ssl.py / pattern_ssl_data.py
├── scripts/                          # FinChaPS preparation, CNN training, noise & plotting scripts
└── tests/                            # Unit tests covering leakage guards, GAF math, costs & models
```

Raw datasets (`data/`), local model runs (`artifacts/`), and generated local reports (`reports/`) are intentionally excluded via `.gitignore`.
