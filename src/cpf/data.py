"""Official monthly archives, checksum verification and explicit minute timestamps."""
import hashlib
import io
import json
import time
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

MINUTE_MS = 60_000
COLUMNS = ["bar_start_ms", "open", "high", "low", "close", "volume",
           "vendor_close_ms", "quote_volume", "n_trades", "taker_buy_volume",
           "taker_buy_quote_volume", "ignore"]


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def utc_ms(value):
    return pd.Timestamp(value, tz="UTC").value // 1_000_000


def manifest_path(config, root):
    return Path(root) / config.get("manifest_path", "data/raw/manifest.json")


def fetch(url):
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=30) as response:
                return response.read()
        except OSError:
            if attempt == 2:
                raise
            time.sleep(attempt + 1)


def download(config, root):
    """Cache verified bytes. Refuse changed remote checksums for frozen local files."""
    raw = Path(root) / "data/raw"
    raw.mkdir(parents=True, exist_ok=True)
    records = []
    start, end = pd.Timestamp(config["start"]), pd.Timestamp(config["end"])
    months = pd.period_range(start, end - pd.Timedelta(microseconds=1), freq="M")
    symbol = config["symbol"]
    for month in months:
        for kind in ("klines", "fundingRate"):
            stem = f"{symbol}-1m-{month}" if kind == "klines" else f"{symbol}-fundingRate-{month}"
            folder = f"{kind}/{symbol}/1m" if kind == "klines" else f"{kind}/{symbol}"
            url = f"https://data.binance.vision/data/futures/um/monthly/{folder}/{stem}.zip"
            path = raw / (stem + ".zip")
            checksum_path = path.with_suffix(".zip.CHECKSUM")
            if not checksum_path.exists():
                checksum_path.write_bytes(fetch(url + ".CHECKSUM"))
            expected = checksum_path.read_text().split()[0]
            content = path.read_bytes() if path.exists() else fetch(url)
            if sha256(content) != expected:
                raise ValueError(f"Checksum mismatch: {path}")
            if not path.exists():
                temporary = path.with_suffix(".zip.partial")
                temporary.write_bytes(content)
                temporary.replace(path)
            records.append({"kind": kind, "path": str(path.relative_to(root)),
                            "url": url, "sha256": expected, "bytes": len(content)})
    manifest = {"verified_at_utc": datetime.now(timezone.utc).isoformat(), "objects": records,
                "request": {key: config[key] for key in ("symbol", "start", "end")}}
    destination = manifest_path(config, root)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def read_zip(path, names=None):
    with zipfile.ZipFile(path) as archive:
        members = [n for n in archive.namelist() if n.endswith(".csv")]
        if len(members) != 1:
            raise ValueError(f"Expected one CSV: {path}")
        content = archive.read(members[0])
    if names is None:
        return pd.read_csv(io.BytesIO(content))
    has_header = content.splitlines()[0].split(b",")[0] in (b"open_time", b"openTime")
    return pd.read_csv(io.BytesIO(content), names=names, header=0 if has_header else None)


def load(config, root, manifest):
    request = {key: config[key] for key in ("symbol", "start", "end")}
    if "request" in manifest and manifest["request"] != request:
        raise ValueError("Manifest belongs to a different symbol/date range; download with this config first")
    frames, funding = [], []
    for item in manifest["objects"]:
        path = Path(root) / item["path"]
        if not path.name.startswith(config["symbol"] + "-"):
            raise ValueError(f"Unexpected symbol in manifest: {path.name}")
        if sha256(path.read_bytes()) != item["sha256"]:
            raise ValueError(f"Raw bytes changed: {path}")
        frame = read_zip(path, COLUMNS if item["kind"] == "klines" else None)
        (frames if item["kind"] == "klines" else funding).append(frame)
    minutes = pd.concat(frames, ignore_index=True)
    for column in COLUMNS:
        minutes[column] = pd.to_numeric(minutes[column], errors="raise")
    start, end = utc_ms(config["start"]), utc_ms(config["end"])
    minutes = minutes[(minutes.bar_start_ms >= start) & (minutes.bar_start_ms < end)].copy()
    if minutes.empty or minutes.bar_start_ms.duplicated().any():
        raise ValueError("Empty minute data or duplicate timestamps")
    if (minutes.bar_start_ms % MINUTE_MS != 0).any():
        raise ValueError("Expected UTC millisecond minute starts")
    p = minutes[["open", "high", "low", "close"]]
    bad = (~np.isfinite(p)).any(axis=1) | (p <= 0).any(axis=1)
    bad |= minutes.high < p.max(axis=1)
    bad |= minutes.low > p.min(axis=1)
    amounts = minutes[["volume", "quote_volume", "n_trades", "taker_buy_volume", "taker_buy_quote_volume"]]
    bad |= (~np.isfinite(amounts)).any(axis=1) | (amounts < 0).any(axis=1)
    bad |= minutes.vendor_close_ms != minutes.bar_start_ms + MINUTE_MS - 1
    if bad.any():
        raise ValueError(f"Invalid OHLCV or timestamp rows: {int(bad.sum())}")
    minutes = minutes.set_index("bar_start_ms").sort_index()
    full_index = pd.Index(np.arange(start, end, MINUTE_MS), name="bar_start_ms")
    missing = full_index.difference(minutes.index)
    minutes = minutes.reindex(full_index)  # Missing prices stay NaN, never fabricated.
    minutes["bar_end_ms"] = minutes.index + MINUTE_MS
    minutes["available_at_ms"] = minutes.bar_end_ms
    rates = pd.concat(funding, ignore_index=True).rename(columns={
        "calc_time": "funding_time_ms", "last_funding_rate": "funding_rate"})
    rates = rates[(rates.funding_time_ms >= start) & (rates.funding_time_ms < end)].copy()
    rates = rates.sort_values("funding_time_ms")
    if rates.empty or rates.funding_time_ms.duplicated().any():
        raise ValueError("Empty or duplicate funding settlements")
    if not np.isfinite(rates[["funding_time_ms", "funding_rate"]]).all().all():
        raise ValueError("Invalid funding settlements")
    # ponytail: minute trade open estimates the settlement mark; exact marks required for publication-grade cost claims.
    keys = (rates.funding_time_ms.to_numpy(dtype=np.int64) // MINUTE_MS) * MINUTE_MS
    rates["mark_price_proxy"] = minutes.open.reindex(keys).to_numpy()
    if not np.isfinite(rates.mark_price_proxy).all():
        raise ValueError("Missing funding valuation prices")
    month_names = pd.to_datetime(minutes.index, unit="ms", utc=True).strftime("%Y-%m")
    funding_months = pd.to_datetime(rates.funding_time_ms, unit="ms", utc=True).dt.strftime("%Y-%m")
    monthly = {}
    for month, frame in minutes.groupby(month_names):
        monthly[month] = {"expected_minutes": len(frame), "observed_minutes": int(frame.close.notna().sum()),
                          "missing_minutes": int(frame.close.isna().sum()),
                          "funding_records": int((funding_months == month).sum())}
    audit = {"minute_rows": len(minutes), "missing_minutes": len(missing), "by_month": monthly,
             "missing_starts_ms": missing.tolist(), "funding_rows": len(rates),
             "funding_valuation": "trade_minute_open_proxy"}
    return minutes, rates, audit


def five_minute_bars(minutes):
    indexed = minutes.copy()
    indexed.index = pd.to_datetime(indexed.index, unit="ms", utc=True)
    grouped = indexed.resample("5min", closed="left", label="right", origin="epoch")
    bars = grouped.agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
    bars.loc[grouped.close.count() != 5, :] = np.nan
    bars.index = bars.index.as_unit("ms").asi8
    bars.index.name = "decision_time_ms"
    return bars
