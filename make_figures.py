#!/usr/bin/env python3
"""
make_figures.py - turn the results_*.json files into figures (saved in figures/).

Uses whichever of these files exist in --results-dir (missing figures are skipped with a message):
  results_clock_day1..5.json            AAPL, each day as the unseen test day (paper-style setup)
  results_clock_day3_seed*.json         extra seeds for test day 3 (2019-07-30)
  results_msft_clock_day5.json, results_csco_clock_day5.json   other stocks, test day 5
  results_clock_nolat_lstm_day5.json    AAPL day 5 trained WITHOUT the 10 ms latency buffer

    python make_figures.py
    python make_figures.py --results-dir . --out-dir figures
"""
import argparse
import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DATES = {1: "2019-01-30", 2: "2019-03-27", 3: "2019-07-30", 4: "2019-10-30", 5: "2019-12-30"}


def load(path):
    if not os.path.exists(path):
        return None
    d = json.load(open(path))
    return {
        "horizons": d["args"]["horizons"],
        "test_day": d["args"].get("test_day"),
        "seed": d["args"].get("seed"),
        "res": {r["n_levels"]: r for r in d["results"]},
    }


def pick(run, level, key="lstm_r2"):
    return np.array(run["res"][level][key]) if run and level in run["res"] and key in run["res"][level] else None


def save(fig, out_dir, name):
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, name)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    print("wrote", path)


def fig_horizon_profile(rd, out):
    runs = [load(os.path.join(rd, f"results_clock_day{d}.json")) for d in range(1, 6)]
    runs = [r for r in runs if r and pick(r, 1) is not None and pick(r, 10) is not None]
    if len(runs) < 2:
        return print("skip: need >= 2 of results_clock_day{1..5}.json for the horizon profile")
    h = np.array(runs[0]["horizons"])
    fig, ax = plt.subplots(figsize=(6.4, 4))
    for lv, color in ((1, "#7f7f7f"), (10, "#1f77b4")):
        a = np.array([pick(r, lv) for r in runs]) * 100
        m, s = a.mean(0), a.std(0, ddof=1)
        ax.plot(h, m, marker="o", color=color, label=f"{lv} level{'s' if lv > 1 else ''}")
        ax.fill_between(h, m - s, m + s, color=color, alpha=0.15)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xlabel("forecast horizon (multiples of the average price-change time)")
    ax.set_ylabel("out-of-sample R$^2$ (%)")
    ax.set_title(f"AAPL, LSTM: mean over {len(runs)} test days (band = $\\pm$1 std across days)")
    ax.legend()
    save(fig, out, "fig1_horizon_profile.png")


def fig_gain_by_day(rd, out):
    days, gains = [], []
    for d in range(1, 6):
        r = load(os.path.join(rd, f"results_clock_day{d}.json"))
        if r and pick(r, 1) is not None and pick(r, 10) is not None:
            days.append(d)
            gains.append((pick(r, 10) - pick(r, 1)).mean() * 100)
    if not days:
        return print("skip: no results_clock_day*.json for the gain-by-day figure")
    fig, ax = plt.subplots(figsize=(6.4, 4))
    ax.bar([DATES[d] for d in days], gains, color="#1f77b4", alpha=0.8, label="main run (seed 42)")
    # extra seeds for day 3
    extra = []
    for f in sorted(glob.glob(os.path.join(rd, "results_clock_day3_seed*.json"))):
        r = load(f)
        if r and pick(r, 1) is not None and pick(r, 10) is not None:
            extra.append((pick(r, 10) - pick(r, 1)).mean() * 100)
    if extra and 3 in days:
        x = days.index(3)
        ax.scatter([x] * len(extra), extra, color="k", zorder=3, label="extra seeds (day 3)")
    ax.legend(loc="upper right", fontsize=8)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_ylabel("gain of 10 levels over 1 level (R$^2$ points, %)")
    ax.set_title("AAPL: depth gain by test day (average over horizons)")
    plt.setp(ax.get_xticklabels(), rotation=20)
    save(fig, out, "fig2_gain_by_day.png")


def fig_stocks(rd, out):
    items = [("AAPL", "results_clock_day5.json"), ("MSFT", "results_msft_clock_day5.json"),
             ("CSCO", "results_csco_clock_day5.json")]
    rows = []
    for name, f in items:
        r = load(os.path.join(rd, f))
        if r and pick(r, 1) is not None and pick(r, 10) is not None:
            rows.append((name, pick(r, 1).mean() * 100, pick(r, 10).mean() * 100,
                         pick(r, 1, "linear_r2").mean() * 100, pick(r, 10, "linear_r2").mean() * 100))
    if len(rows) < 2:
        return print("skip: need at least two stocks for the stock-comparison figure")
    names = [r[0] for r in rows]
    x, w = np.arange(len(rows)), 0.2
    fig, ax = plt.subplots(figsize=(6.4, 4))
    ax.bar(x - 1.5 * w, [r[3] for r in rows], w, label="linear, 1 level", color="#c7c7c7")
    ax.bar(x - 0.5 * w, [r[4] for r in rows], w, label="linear, 10 levels", color="#7f7f7f")
    ax.bar(x + 0.5 * w, [r[1] for r in rows], w, label="LSTM, 1 level", color="#aec7e8")
    ax.bar(x + 1.5 * w, [r[2] for r in rows], w, label="LSTM, 10 levels", color="#1f77b4")
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylabel("out-of-sample R$^2$ (%), average over horizons")
    ax.set_title("Three stocks, test day 2019-12-30 (one seed each)")
    ax.legend(fontsize=8)
    save(fig, out, "fig3_stocks.png")


def fig_latency(rd, out):
    a = load(os.path.join(rd, "results_clock_day5.json"))
    b = load(os.path.join(rd, "results_clock_nolat_lstm_day5.json"))
    if not (a and b and pick(a, 1) is not None and pick(b, 1) is not None):
        return print("skip: need results_clock_day5.json and results_clock_nolat_lstm_day5.json for the latency figure")
    h = np.array(a["horizons"])
    fig, ax = plt.subplots(figsize=(6.4, 4))
    for run, lv, ls, label in ((b, 10, "-", "10 levels, no buffer"), (b, 1, "--", "1 level, no buffer"),
                               (a, 10, "-", "10 levels, 10 ms buffer"), (a, 1, "--", "1 level, 10 ms buffer")):
        color = "#d62728" if run is b else "#1f77b4"
        ax.plot(h, pick(run, lv) * 100, ls, color=color, marker="o", ms=3, label=label)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xlabel("forecast horizon (multiples of the average price-change time)")
    ax.set_ylabel("out-of-sample R$^2$ (%)")
    ax.set_title("AAPL, LSTM, test day 2019-12-30: the 10 ms latency buffer")
    ax.legend(fontsize=8)
    save(fig, out, "fig4_latency_buffer.png")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-dir", default=".")
    ap.add_argument("--out-dir", default="figures")
    a = ap.parse_args()
    for f in (fig_horizon_profile, fig_gain_by_day, fig_stocks, fig_latency):
        f(a.results_dir, a.out_dir)


if __name__ == "__main__":
    main()
