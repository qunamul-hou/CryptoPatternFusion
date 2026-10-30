"""Causal features, path labels, and source-disjoint chronological partitions."""
import numpy as np
import pandas as pd

from .data import MINUTE_MS, five_minute_bars, sha256, utc_ms


def trailing_sigma(closes, count, half_life):
    returns = np.r_[np.nan, np.diff(np.log(closes))]
    weights = np.exp(-np.log(2) * np.arange(count - 1, -1, -1) / half_life)
    weights /= weights.sum()
    clean = np.nan_to_num(returns, nan=0.0)
    mean = np.convolve(clean, weights[::-1], mode="valid")
    second = np.convolve(clean ** 2, weights[::-1], mode="valid")
    valid = np.convolve(np.isfinite(returns).astype(float), np.ones(count), mode="valid") == count
    result = np.full(len(closes), np.nan)
    result[count - 1:] = np.where(valid, np.sqrt(np.maximum(0, second - mean ** 2)), np.nan)
    return result


def past_views(window):
    """Both representations see precisely the same completed 96 bars."""
    o, h, l, c, v = window.T
    previous = np.r_[o[0], c[:-1]]
    sequence = np.column_stack([np.log(c / previous), np.log(c / o),
                                np.log(h / l), np.log(o / previous), np.log1p(v)])
    summaries = []
    for length in (3, 6, 12, 48, len(window)):
        segment = sequence[-length:]
        summaries.extend([segment[:, 0].sum(), segment[:, 0].std(),
                          segment[:, 1].mean(), segment[:, 2].mean(),
                          segment[:, 4].mean(), segment[:, 4].std()])
    return sequence.reshape(-1).astype(np.float32), np.asarray(summaries, dtype=np.float32)


def label_path(path, entry, upper, lower):
    """Return label, ambiguity, pessimistic long/short exits, and exit minute offset."""
    for offset, (o, h, l, c) in enumerate(path):
        if o >= upper:
            return 1.0, False, o, o, offset, "gap_up"
        if o <= lower:
            return -1.0, False, o, o, offset, "gap_down"
        if h >= upper and l <= lower:
            return np.nan, True, lower, upper, offset, "ambiguous"
        if h >= upper:
            return 1.0, False, upper, upper, offset, "upper"
        if l <= lower:
            return -1.0, False, lower, lower, offset, "lower"
    price = path[-1, 3]
    return 0.0, False, price, price, len(path) - 1, "timeout"


def partition(source_start, decision, max_end, splits):
    for name, (left, right) in splits.items():
        a, b = utc_ms(left), utc_ms(right)
        if a <= decision < b and source_start >= a and max_end < b:
            return name
    return "excluded_boundary"


def build(minutes, config):
    bars = five_minute_bars(minutes)
    prices = minutes[["open", "high", "low", "close"]].to_numpy()
    sigma = trailing_sigma(prices[:, 3], config["vol_returns"], config["vol_half_life_min"])
    first = int(minutes.index[0])
    rows, seqs, tabs = [], [], []
    excluded = {"history_or_gap": 0, "future_or_gap": 0, "boundary": 0}
    length, horizon = config["context_bars"], config["horizon_min"]
    for j in range(length - 1, len(bars)):
        decision = int(bars.index[j])
        end_past = (decision - first) // MINUTE_MS
        entry_i = end_past + config["entry_delay_min"]
        source_start = min(decision - length * 5 * MINUTE_MS,
                           decision - (config["vol_returns"] + 1) * MINUTE_MS)
        if end_past > len(minutes) or end_past <= 0:
            continue
        window = bars.iloc[j - length + 1:j + 1].to_numpy()
        scale = sigma[end_past - 1]
        if source_start < first or not np.isfinite(window).all() or not np.isfinite(scale) or scale <= 0:
            excluded["history_or_gap"] += 1
            continue
        max_end = decision + (config["entry_delay_min"] + config["purge_horizon_min"]) * MINUTE_MS
        part = partition(source_start, decision, max_end, config["splits"])
        if part == "excluded_boundary":
            excluded["boundary"] += 1
            continue
        future = prices[entry_i:entry_i + horizon]
        if len(future) != horizon or not np.isfinite(future).all():
            excluded["future_or_gap"] += 1
            continue
        entry = future[0, 0]
        width = config["barrier_k"] * scale * np.sqrt(horizon)
        upper, lower = entry * np.exp(width), entry * np.exp(-width)
        label, ambiguous, exit_long, exit_short, offset, kind = label_path(future, entry, upper, lower)
        seq, tab = past_views(window)
        key = f"binance:um:{config['symbol']}:{decision}:{horizon}:{config['protocol_id']}"
        rows.append({"sample_id": sha256(key.encode())[:24], "symbol": config["symbol"],
                     "decision_time_ms": decision, "input_start_ms": decision - length * 5 * MINUTE_MS,
                     "input_end_ms": decision, "source_start_ms": source_start,
                     "feature_available_max_ms": decision,
                     "entry_time_ms": first + entry_i * MINUTE_MS, "entry_ref_price": entry,
                     "upper": upper, "lower": lower, "sigma_1m": scale,
                     "label": label, "ambiguous": ambiguous, "exit_kind": kind,
                     "exit_long": exit_long, "exit_short": exit_short,
                     "label_end_ms": first + (entry_i + offset + 1) * MINUTE_MS,
                     "max_label_end_ms": max_end, "horizon_min": horizon, "partition": part})
        seqs.append(seq)
        tabs.append(tab)
    if not rows:
        raise ValueError("No eligible events; check history, splits and missing data")
    events = pd.DataFrame(rows)
    assert (events.feature_available_max_ms <= events.decision_time_ms).all()
    for name, (left, right) in config["splits"].items():
        selected = events[events.partition == name]
        if selected.empty:
            raise ValueError(f"Empty partition: {name}")
        assert selected.source_start_ms.min() >= utc_ms(left)
        assert selected.max_label_end_ms.max() < utc_ms(right)
    return events, np.stack(seqs), np.stack(tabs), excluded
