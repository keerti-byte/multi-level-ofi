"""
Load LOBSTER order-book days and turn each into (features, targets).

features : (M, n_levels)  per-tick OFI for levels 1..n_levels (shares)
targets  : (M, H)         mid-price change over each horizon h, in TICKS (cents):
                          (mid[t+h] - mid[t]) / 0.01      (NaN where t+h runs off the day)

Rows whose TOP OF BOOK (level 1, either side) is an empty-level placeholder are dropped,
because mid-price would be nonsense. Empty deeper levels are kept (their OFI is 0).
Each day is processed separately so nothing ever crosses a day boundary.

Clock-time mode (`horizon_mode="clock"`, following Kolm, Turiel & Westray 2023, Sec. 3.2.1) needs a per-row
timestamp file `day_N.times` (nanoseconds since midnight, written by `itch2lobster --times`):
  * stock-specific time increment  dt = 2.34e7 ms / N,  N = average number of non-zero tick-by-tick mid-price
    changes per day (computed over all loaded days),
  * horizons h_k = step * k * dt  (default step 0.2, k = 1..10 -> 0.2 ... 2.0 average price changes),
  * target_k = mid(t + h_k) - mid(t + latency)   (mid = last known mid at that time; default latency 10 ms),
    in cents; rows whose longest horizon runs past the end of the day are invalid,
  * samples in the first/last `trim_minutes` of the session are excluded (the book still supplies context).
"""
import os
from typing import Dict, List, Sequence

import numpy as np
import pandas as pd

from ofi import SENTINEL_ABS, is_real, multi_level_ofi

PRICE_SCALE = 10_000.0   # LOBSTER price = dollars x 10,000
MARKET_OPEN_S, MARKET_CLOSE_S = 34_200, 57_600   # 09:30 and 16:00 ET in seconds after midnight
DAY_MS = 2.34e7                                    # milliseconds in the 6.5-hour session
TICK = 0.01              # US equity tick size in dollars


def load_day(path: str, n_levels: int, max_rows: int = None) -> np.ndarray:
    ncols = 4 * n_levels
    try:
        df = pd.read_csv(path, header=None, usecols=range(ncols), dtype=np.float64, nrows=max_rows)
    except ValueError as e:
        raise ValueError(
            f"{path}: could not read {ncols} numeric columns ({e}). "
            "Expected a header-less LOBSTER orderbook CSV."
        ) from e
    return df.to_numpy()


def times_path(csv_path: str) -> str:
    return csv_path[:-4] + ".times" if csv_path.endswith(".csv") else csv_path + ".times"


def load_times(path: str, max_rows: int = None) -> np.ndarray:
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{path} not found. Clock-time horizons need per-row timestamps: rebuild the days with the C++ engine "
            "(build_days.py writes day_N.times).")
    t = pd.read_csv(path, header=None, dtype=np.int64, nrows=max_rows).to_numpy().ravel()
    if len(t) > 1 and (np.diff(t) < 0).any():
        raise ValueError(f"{path}: timestamps are not non-decreasing")
    return t


def count_mid_changes(csv_path: str, max_rows: int = None) -> int:
    """Number of non-zero tick-by-tick mid-price changes in one day file (level-1 columns only)."""
    a = pd.read_csv(csv_path, header=None, usecols=[0, 2], dtype=np.float64, nrows=max_rows).to_numpy()
    a = a[np.isfinite(a).all(axis=1) & is_real(a[:, 0]) & is_real(a[:, 1])]
    mid = a[:, 0] + a[:, 1]
    return int((np.diff(mid) != 0).sum())


def clock_targets(ts_ns: np.ndarray, mid_ticks: np.ndarray, horizons_ms: Sequence[float], latency_ms: float):
    """target[t, k] = mid(t + h_k) - mid(t + latency), in TICKS (cents). mid(x) = mid of the last row with ts <= x.
    Returns (targets (M, H) with NaN where invalid, valid (M,) bool)."""
    M = len(ts_ns)
    ns = lambda ms: int(round(ms * 1e6))
    base = mid_ticks[np.searchsorted(ts_ns, ts_ns + ns(latency_ms), side="right") - 1]
    valid = ts_ns + ns(max(horizons_ms)) <= ts_ns[-1]
    out = np.full((M, len(horizons_ms)), np.nan, dtype=np.float64)
    for j, h in enumerate(horizons_ms):
        idx = np.searchsorted(ts_ns, ts_ns + ns(h), side="right") - 1
        out[:, j] = mid_ticks[idx] - base
    out[~valid] = np.nan
    return out, valid


def build_day_clock(raw: np.ndarray, ts_ns: np.ndarray, n_levels: int, horizons_ms: Sequence[float],
                    latency_ms: float = 10.0, trim_minutes: float = 10.0) -> Dict:
    if len(ts_ns) != len(raw):
        raise ValueError(f"timestamp file has {len(ts_ns)} rows but the order-book file has {len(raw)}")
    keep = np.isfinite(raw).all(axis=1) & is_real(raw[:, 0]) & is_real(raw[:, 2])
    n_dropped = int((~keep).sum())
    raw, ts_ns = raw[keep], ts_ns[keep]
    if len(raw) < 2:
        raise ValueError("day has fewer than 2 usable rows")
    ofi = multi_level_ofi(raw, n_levels)[1:]
    ts_ns = ts_ns[1:]
    mid_ticks = ((raw[:, 0] + raw[:, 2]) / 2.0 / PRICE_SCALE / TICK)[1:]
    targets, valid = clock_targets(ts_ns, mid_ticks, horizons_ms, latency_ms)
    lo = (MARKET_OPEN_S + 60.0 * trim_minutes) * 1e9
    hi = (MARKET_CLOSE_S - 60.0 * trim_minutes) * 1e9
    valid &= (ts_ns >= lo) & (ts_ns <= hi)
    return {"features": ofi.astype(np.float32), "targets": targets.astype(np.float32), "valid": valid,
            "n_dropped": n_dropped, "n_rows": len(ofi)}


def build_day(raw: np.ndarray, n_levels: int, horizons: Sequence[int]) -> Dict:
    finite = np.isfinite(raw).all(axis=1)
    top_ok = is_real(raw[:, 0]) & is_real(raw[:, 2])
    keep = finite & top_ok
    n_dropped = int((~keep).sum())
    raw = raw[keep]
    if len(raw) < 2:
        raise ValueError("day has fewer than 2 usable rows")

    ofi = multi_level_ofi(raw, n_levels)[1:]                    # row 0 has no predecessor
    mid = ((raw[:, 0] + raw[:, 2]) / 2.0 / PRICE_SCALE)[1:]     # dollars, aligned with ofi
    M = len(mid)

    targets = np.full((M, len(horizons)), np.nan, dtype=np.float64)
    for j, h in enumerate(horizons):
        if h < M:
            targets[: M - h, j] = (mid[h:] - mid[: M - h]) / TICK
    return {
        "features": ofi.astype(np.float32),
        "targets": targets.astype(np.float32),
        "n_dropped": n_dropped,
        "n_rows": M,
    }


def find_day_files(data_dir: str, pattern: str = "day_{}.csv") -> List[str]:
    files, i = [], 1
    while True:
        p = os.path.join(data_dir, pattern.format(i))
        if not os.path.exists(p):
            break
        files.append(p)
        i += 1
    if not files:
        raise FileNotFoundError(f"No files like {os.path.join(data_dir, pattern.format(1))} found")
    return files


def load_all_days(data_dir, pattern, n_levels, horizons, max_rows=None, verbose=True,
                  horizon_mode="ticks", latency_ms=10.0, trim_minutes=10.0):
    """horizon_mode "ticks": `horizons` are event counts. "clock": `horizons` are multiples of the stock's average
    price-change time (e.g. 0.2 ... 2.0); needs day_N.times files."""
    files = find_day_files(data_dir, pattern)
    delta_t_ms = None
    if horizon_mode == "clock":
        counts = [count_mid_changes(p, max_rows) for p in files]
        n_avg = float(np.mean(counts))
        if n_avg <= 0:
            raise ValueError("no mid-price changes found in the day files, so the stock's average price-change time "
                             "cannot be computed (is this the right data, with a moving market?)")
        delta_t_ms = DAY_MS / n_avg
        if verbose:
            print(f"  average non-zero mid-price changes per day N = {n_avg:,.0f}  ->  dt = {delta_t_ms / 1000:.2f} s; "
                  f"horizons {horizons[0]:g}..{horizons[-1]:g} x dt = {horizons[0] * delta_t_ms / 1000:.1f}..{horizons[-1] * delta_t_ms / 1000:.1f} s")
    days = []
    for p in files:
        raw = load_day(p, n_levels, max_rows)
        if horizon_mode == "clock":
            d = build_day_clock(raw, load_times(times_path(p), max_rows), n_levels,
                                [h * delta_t_ms for h in horizons], latency_ms, trim_minutes)
            d["delta_t_ms"] = delta_t_ms
        else:
            d = build_day(raw, n_levels, horizons)
        d["name"] = os.path.basename(p)
        if verbose:
            extra = f", {int(d['valid'].sum()):,} usable samples" if "valid" in d else ""
            print(f"  {d['name']}: {d['n_rows']:,} rows kept, {d['n_dropped']:,} dropped "
                  f"(level-1 empty/non-finite){extra}")
        days.append(d)
    return days
