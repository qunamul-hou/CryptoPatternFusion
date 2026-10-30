"""Shared probability metrics and one-position event backtest with minute equity."""
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, f1_score, matthews_corrcoef, recall_score

from .data import MINUTE_MS, utc_ms

CLASSES = np.array([-1, 0, 1])


def probability_metrics(labels, probabilities):
    if probabilities.shape != (len(labels), 3):
        raise ValueError("Expected probability columns [-1, 0, +1]")
    if not np.isfinite(probabilities).all() or (probabilities < 0).any():
        raise ValueError("Invalid probabilities")
    if not np.allclose(probabilities.sum(axis=1), 1):
        raise ValueError("Probability rows must sum to one")
    target = np.isfinite(labels)
    y, p = labels[target].astype(int), probabilities[target]
    if not len(y):
        raise ValueError("No unambiguous labels")
    prediction = CLASSES[p.argmax(axis=1)]
    one_hot = (y[:, None] == CLASSES).astype(float)
    confidence, correct = p.max(axis=1), (prediction == y)
    ece = 0.0
    for lo, hi in zip(np.linspace(0, 1, 11)[:-1], np.linspace(0, 1, 11)[1:]):
        selected = (confidence >= lo) & (confidence < hi if hi < 1 else confidence <= hi)
        if selected.any():
            ece += selected.mean() * abs(confidence[selected].mean() - correct[selected].mean())
    return {"n": int(len(y)), "log_loss": float(log_loss(y, p, labels=CLASSES)),
            "macro_f1": float(f1_score(y, prediction, labels=CLASSES, average="macro", zero_division=0)),
            "mcc": float(matthews_corrcoef(y, prediction)),
            "brier_sum_3classes": float(np.square(p - one_hot).sum(axis=1).mean()),
            "ece_10bins": float(ece),
            "recall_down_neutral_up": recall_score(y, prediction, labels=CLASSES, average=None, zero_division=0).tolist()}


def signals(probabilities, threshold):
    direction = CLASSES[probabilities.argmax(axis=1)]
    return np.where(probabilities.max(axis=1) >= threshold, direction, 0)


def backtest(events, directions, minutes, funding, interval, fee_bps, slip_bps, optimistic=False):
    """Settlement precedes same-timestamp actions: entry < settlement <= exit pays funding.

    Barrier minute ends are conservative exit times; ambiguous trades stay in the ledger.
    Minute close marking, 1x entry notional, single asset, no simultaneous positions.
    """
    start, end = map(utc_ms, interval)
    price_frame = minutes[(minutes.index >= start) & (minutes.index < end)]
    ends = price_frame.index.to_numpy() + MINUTE_MS
    equity = np.full(len(ends), np.nan)
    current, last_exit, pointer = 1.0, start - 1, 0
    fee, slip = fee_bps / 10_000, slip_bps / 10_000
    trades = []
    for row, direction in zip(events.itertuples(index=False), directions):
        if direction == 0 or row.decision_time_ms < last_exit:
            continue
        if row.entry_time_ms < last_exit:
            continue
        entry, exit_time = int(row.entry_time_ms), int(row.label_end_ms)
        exit_ref = row.exit_long if direction == 1 else row.exit_short
        if optimistic and row.ambiguous:
            exit_ref = row.exit_short if direction == 1 else row.exit_long
        entry_exec = row.entry_ref_price * (1 + direction * slip)
        exit_exec = exit_ref * (1 - direction * slip)
        quantity = current / entry_exec
        entry_fee, exit_fee = fee * quantity * entry_exec, fee * quantity * exit_exec
        settlements = funding[(funding.funding_time_ms > entry) & (funding.funding_time_ms <= exit_time)]
        funding_cash = -direction * quantity * settlements.funding_rate.to_numpy() * settlements.mark_price_proxy.to_numpy()
        trade_funding = float(funding_cash.sum())
        gross = direction * quantity * (exit_ref - row.entry_ref_price)
        execution_pnl = direction * quantity * (exit_exec - entry_exec)
        net = execution_pnl - entry_fee - exit_fee + trade_funding
        left = int(np.searchsorted(ends, entry, side="right"))
        right = int(np.searchsorted(ends, exit_time, side="right"))
        equity[pointer:left] = current
        close_prices = price_frame.close.iloc[left:right].to_numpy()
        if not len(close_prices) or not np.isfinite(close_prices).all():
            raise ValueError("Missing mark prices in a selected trade")
        accrued = np.zeros(right - left)
        for settlement, cashflow in zip(settlements.funding_time_ms, funding_cash):
            accrued += np.where(ends[left:right] >= settlement, cashflow, 0)
        equity[left:right] = current + direction * quantity * (close_prices - entry_exec) - entry_fee + accrued
        next_equity = current + net
        equity[right - 1] = next_equity
        trades.append({"sample_id": row.sample_id, "direction": int(direction), "entry_time_ms": entry,
                       "exit_time_ms": exit_time, "entry_ref": row.entry_ref_price, "exit_ref": exit_ref,
                       "entry_exec": entry_exec, "exit_exec": exit_exec, "quantity": quantity,
                       "equity_before": current, "equity_after": next_equity,
                       "gross_pnl_before_cost": gross, "execution_pnl": execution_pnl,
                       "fees": entry_fee + exit_fee, "funding_cash": trade_funding,
                       "net_pnl": net, "net_return": net / current,
                       "turnover": quantity * (entry_exec + exit_exec) / current,
                       "ambiguous": row.ambiguous, "exit_kind": row.exit_kind})
        current, last_exit, pointer = next_equity, exit_time, right
        if current <= 0:
            raise ValueError("Non-positive equity; 1x proxy no longer valid")
    equity[pointer:] = current
    curve = pd.Series(equity, index=pd.to_datetime(ends, unit="ms", utc=True), name="equity")
    initial = pd.Series([1.0], index=pd.to_datetime([start - 1], unit="ms", utc=True), name="equity")
    curve = pd.concat([initial, curve])
    ledger = pd.DataFrame(trades)
    daily = curve.resample("1D", closed="right", label="right").last().pct_change().dropna()
    std = daily.std(ddof=1)
    sharpe = float(np.sqrt(365) * daily.mean() / std) if len(daily) > 1 and std > 0 else None
    positives = sum(max(0, t["net_pnl"]) for t in trades)
    negatives = -sum(min(0, t["net_pnl"]) for t in trades)
    stats = {"net_return": current - 1, "max_drawdown_minute_close": float((1 - curve / curve.cummax()).max()),
             "daily_sharpe_365": sharpe, "daily_return_observations": int(len(daily)),
             "trade_count": len(trades), "win_rate": float(np.mean([t["net_pnl"] > 0 for t in trades])) if trades else None,
             "profit_factor": positives / negatives if negatives > 0 else None,
             "turnover": sum(t["turnover"] for t in trades),
             "exposure_fraction": sum((t["exit_time_ms"] - t["entry_time_ms"]) / MINUTE_MS for t in trades) / len(ends),
             "ambiguous_trade_count": sum(t["ambiguous"] for t in trades),
             "fees_in_initial_equity_units": sum(t["fees"] for t in trades),
             "funding_cash_in_initial_equity_units": sum(t["funding_cash"] for t in trades),
             "fee_bps_per_side": fee_bps, "slip_bps_per_side": slip_bps,
             "funding_valuation": "trade_minute_open_proxy", "optimistic_ambiguous": optimistic}
    return stats, ledger, curve
