"""Reconcile immutable trade ledgers; do not refit models or rerun trading rules."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .data import sha256, utc_ms
from .experiment import write_json

COMPONENTS = ("price_pnl_pp", "fees_pp", "slippage_pp", "funding_pp", "net_pp")


def decompose(ledger, stats):
    """Additive percentage points of initial equity on the original position path.

    Price P&L uses the original quantities, which depend on preceding NET equity.
    It is a contribution, not the return of an independently compounded free strategy.
    """
    if len(ledger) != stats["trade_count"]:
        raise ValueError("Trade count disagrees with stored metrics")
    totals = dict.fromkeys(COMPONENTS, 0.0)
    if not ledger.empty:
        columns = ("direction", "entry_ref", "exit_ref", "entry_exec", "exit_exec", "quantity",
                   "equity_before", "equity_after", "gross_pnl_before_cost", "execution_pnl",
                   "fees", "funding_cash", "net_pnl")
        if not set(columns).issubset(ledger.columns):
            raise ValueError("Missing trade ledger columns")
        if not np.isfinite(ledger[list(columns)].to_numpy(dtype=float)).all():
            raise ValueError("Non-finite trade ledger values")
        if not ledger.direction.isin((-1, 1)).all() or (ledger[["entry_ref", "exit_ref", "entry_exec",
                "exit_exec", "quantity", "equity_before", "equity_after"]] <= 0).any().any():
            raise ValueError("Invalid trade direction, prices, quantities or equity")
        direction, quantity = ledger.direction, ledger.quantity
        slip, fee = stats["slip_bps_per_side"] / 10_000, stats["fee_bps_per_side"] / 10_000
        if not np.isfinite([slip, fee]).all() or slip < 0 or fee < 0:
            raise ValueError("Invalid stored fee or slippage")
        slippage = quantity * slip * (ledger.entry_ref + ledger.exit_ref)
        checks = (
            ("entry slippage", ledger.entry_exec, ledger.entry_ref * (1 + direction * slip)),
            ("exit slippage", ledger.exit_exec, ledger.exit_ref * (1 - direction * slip)),
            ("1x entry notional", quantity * ledger.entry_exec, ledger.equity_before),
            ("price P&L", ledger.gross_pnl_before_cost, direction * quantity * (ledger.exit_ref - ledger.entry_ref)),
            ("execution P&L", ledger.execution_pnl, direction * quantity * (ledger.exit_exec - ledger.entry_exec)),
            ("slippage cost", ledger.gross_pnl_before_cost - ledger.execution_pnl, slippage),
            ("fees", ledger.fees, fee * quantity * (ledger.entry_exec + ledger.exit_exec)),
            ("net P&L", ledger.net_pnl, ledger.execution_pnl - ledger.fees + ledger.funding_cash),
            ("equity change", ledger.equity_after, ledger.equity_before + ledger.net_pnl),
            ("equity continuity", ledger.equity_before, np.r_[1.0, ledger.equity_after.to_numpy()[:-1]]),
        )
        for name, observed, expected in checks:
            if not np.allclose(observed, expected, atol=1e-10, rtol=1e-9):
                raise ValueError(f"Trade ledger disagrees with {name}")
        totals = dict(zip(COMPONENTS, (100 * value for value in (
            ledger.gross_pnl_before_cost.sum(), ledger.fees.sum(), slippage.sum(),
            ledger.funding_cash.sum(), ledger.net_pnl.sum()))))
    for component, metric in (("net_pp", "net_return"), ("fees_pp", "fees_in_initial_equity_units"),
                              ("funding_pp", "funding_cash_in_initial_equity_units")):
        if not np.isclose(totals[component], 100 * stats[metric], atol=1e-8, rtol=1e-9):
            raise ValueError(f"Trade ledger disagrees with stored {metric}")
    if not np.isclose(totals["price_pnl_pp"] - totals["fees_pp"] - totals["slippage_pp"]
                      + totals["funding_pp"], totals["net_pp"], atol=1e-8, rtol=1e-9):
        raise ValueError("Cost components do not reconcile")
    return totals


def report_costs(suite, matched, root):
    rows, sources = [], []
    for item, output in matched:
        config = item["config"]
        metrics_path = output / "metrics.json"
        metrics = json.loads(metrics_path.read_text())["dev_eval"]
        left, right = map(utc_ms, config["splits"]["dev_eval"])
        for model in ("prior", "tab_lr", "seq_lr", "histgb", "pca_lr", "fusion_lr"):
            scenarios = metrics[model]["backtests"]
            if sorted(s["slip_bps_per_side"] for s in scenarios) != sorted(config["slippage_bps_per_side"]):
                raise ValueError("Stored slippage scenarios disagree with config")
            for stats in scenarios:
                slip = stats["slip_bps_per_side"]
                if stats["fee_bps_per_side"] != config["fee_bps_per_side"]:
                    raise ValueError("Stored fees disagree with config")
                path = output / f"dev_eval_{model}_slip{slip:g}_trades.csv"
                # Zero-trade runs deliberately saved a blank CSV in the original pilot.
                try:
                    ledger = pd.read_csv(path)
                except pd.errors.EmptyDataError:
                    ledger = pd.DataFrame()
                if not ledger.empty:
                    if not {"sample_id", "entry_time_ms", "exit_time_ms"}.issubset(ledger.columns):
                        raise ValueError("Missing trade identity or timestamps")
                    if not ledger.sample_id.is_unique or not ledger.entry_time_ms.is_monotonic_increasing:
                        raise ValueError("Duplicate or unordered trades")
                    if not ((ledger.entry_time_ms >= left) & (ledger.exit_time_ms < right)
                            & (ledger.exit_time_ms > ledger.entry_time_ms)).all():
                        raise ValueError("Trade lies outside its evaluation interval")
                    if (ledger.entry_time_ms.to_numpy()[1:] < ledger.exit_time_ms.to_numpy()[:-1]).any():
                        raise ValueError("Overlapping positions in a single-position ledger")
                components = decompose(ledger, stats)
                rows.append({"fold": item["fold"], "symbol": config["symbol"], "model": model,
                    "slip_bps_per_side": slip, "fee_bps_per_side": stats["fee_bps_per_side"],
                    **components, "trade_count": stats["trade_count"],
                    "evaluation_start": config["splits"]["dev_eval"][0],
                    "evaluation_end_exclusive": config["splits"]["dev_eval"][1],
                    "funding_valuation": stats["funding_valuation"],
                    "ledger_file": str(path.relative_to(root)), "ledger_sha256": sha256(path.read_bytes())})
        sources.append({"fold": item["fold"], "symbol": config["symbol"],
                        "run_dir": str(output.relative_to(root)), "config": config,
                        "metrics_sha256": sha256(metrics_path.read_bytes())})
    frame = pd.DataFrame(rows)
    summary = frame.groupby(["symbol", "model", "fee_bps_per_side", "slip_bps_per_side"], sort=False).agg(
        **{f"mean_{name}": (name, "mean") for name in COMPONENTS},
        folds=("fold", "size"), total_trades=("trade_count", "sum")).reset_index()
    if not summary.folds.eq(suite["fold_count"]).all():
        raise ValueError("Incomplete cost report")
    destination = root / "reports" / suite["suite_id"]
    destination.mkdir(parents=True, exist_ok=True)
    frame.to_csv(destination / "cost_fold_metrics.csv", index=False)
    summary.to_csv(destination / "cost_summary.csv", index=False)
    write_json(destination / "cost_manifest.json", {
        "suite_config": suite, "runs": sources,
        "analysis_code_sha256": {name: sha256((Path(__file__).parent / name).read_bytes())
                                 for name in ("costs.py", "walkforward.py")},
        "units": "percentage points of each evaluation month's initial equity; equal-month mean",
        "identity": "price_pnl_pp - fees_pp - slippage_pp + funding_pp = net_pp",
        "position_path": "original net-equity quantities; price P&L is NOT a separately compounded zero-cost return",
        "training": "none; immutable completed ledgers only",
        "funding_valuation": "trade_minute_open_proxy"})
    main_slip = 2.0 if summary.slip_bps_per_side.eq(2).any() else float(summary.slip_bps_per_side.iloc[0])
    selected = summary[summary.slip_bps_per_side.eq(main_slip) & summary.model.isin(("tab_lr", "pca_lr", "fusion_lr"))]
    display = selected[["symbol", "model", *[f"mean_{name}" for name in COMPONENTS], "total_trades"]]
    display = display.rename(columns={f"mean_{name}": name for name in COMPONENTS})
    print(f"成本分解：已核对全部逐笔交易与原净收益；下表为每边滑点 {main_slip:g} bps 的 tab_lr/PCA/融合模型。", flush=True)
    print(display.to_string(index=False, float_format=lambda value: f"{value:.6f}"), flush=True)
    print(f"单位为各评价月初始本金的百分点，{suite['fold_count']} 个月简单平均；trades 为这些月份合计。", flush=True)
    print("价格盈亏 - 手续费 - 滑点 + 资金费 = 净盈亏；资金费正数为收入。", flush=True)
    print("沿用原交易与仓位，价格盈亏不是独立零成本策略收益；未重新训练或修改阈值。", flush=True)
    print(f"全部六个模型、所有原滑点情景和来源校验：{destination}", flush=True)
    return destination
