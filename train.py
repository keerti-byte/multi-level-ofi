#!/usr/bin/env python3
"""
Multi-level OFI -> mid-price change forecasting (LOBSTER-format NASDAQ data).

Question: do deeper book levels (OFI levels 1..5) improve out-of-sample R^2 over
level-1 OFI alone, at 10/20/50-tick horizons?  Single-layer LSTM, Adam/MSE,
early stopping (patience 5).

    python train.py --data-dir data --day-pattern "day_{}.csv" --levels-sweep 1,5 --epochs 10 --batch-size 512
    python train.py --data-dir data --n-levels 5 --max-rows 200000          # quick look
    # paper-style evaluation (needs day_N.times from build_days.py): 10 clock-time horizons, 0.2..2.0 average price changes
    python train.py --data-dir data_paper --horizon-mode clock --lookback 100 --levels-sweep 10 --epochs 20
    python train.py --data-dir data --levels-sweep 1,5 --skip-lstm          # linear baseline only (no TF)
"""
import argparse
import json
import os
import time

import numpy as np

from data_pipeline import load_all_days
from mlp_baseline import fit_predict_mlp
from windowing import Scaler, WindowDataset, make_splits


def r2_score(y_true, y_pred):
    """Out-of-sample R^2 per column: 1 - SSE / sum((y - mean(y_test))^2)."""
    sse = ((y_true - y_pred) ** 2).sum(axis=0)
    sst = ((y_true - y_true.mean(axis=0)) ** 2).sum(axis=0)
    return 1.0 - sse / np.maximum(sst, 1e-12)


def linear_baseline(ds_tr, ds_te, y_std, y_mean):
    """OLS of horizon targets on window-summed OFI (Kolm-style cumulative OFI). Cheap diagnostic."""
    def design(ds):
        S = ds.window_sums()
        return np.hstack([S, np.ones((len(S), 1))])
    Xtr, Xte = design(ds_tr), design(ds_te)
    mu, sd = Xtr[:, :-1].mean(0), np.maximum(Xtr[:, :-1].std(0), 1e-8)
    Xtr[:, :-1] = (Xtr[:, :-1] - mu) / sd
    Xte[:, :-1] = (Xte[:, :-1] - mu) / sd
    beta, *_ = np.linalg.lstsq(Xtr, ds_tr.all_targets(), rcond=None)
    return r2_score(ds_te.all_targets(), Xte @ beta)


def hl(args, h):
    """Horizon label: '10t' for tick horizons, '0.4dt' for clock horizons (fractions of an average price change)."""
    return f"{h:g}dt" if args.horizon_mode == "clock" else f"{h}t"


def run_one(days, k, args, horizons):
    sub = [{"features": d["features"][:, :k], "targets": d["targets"], **({"valid": d["valid"]} if "valid" in d else {})}
           for d in days]
    tr, va, te, desc = make_splits(sub, args.test_day)
    print(f"\n=== n_levels={k} | {desc}")
    sc = Scaler(clip=args.clip).fit(tr)
    max_h = 0 if args.horizon_mode == "clock" else max(horizons)    # clock mode uses the validity mask instead
    tr_s, va_s, te_s = sc.apply(tr), sc.apply(va), sc.apply(te)
    ds_tr_full = WindowDataset(tr_s, args.lookback, max_h)          # linear baseline always uses all windows
    ds_tr = WindowDataset(tr_s, args.lookback, max_h, stride=args.train_stride)
    ds_va = WindowDataset(va_s, args.lookback, max_h, stride=args.val_stride)
    ds_te = WindowDataset(te_s, args.lookback, max_h)               # test is never subsampled
    print(f"  samples: train {len(ds_tr):,} | val {len(ds_va):,} | test {len(ds_te):,}"
          + (f"  (LSTM trains on every {args.train_stride}th window)" if args.train_stride > 1 else ""))
    if min(len(ds_tr), len(ds_va), len(ds_te)) == 0:
        raise SystemExit("A split has zero samples - use more rows/days or a smaller --lookback.")

    out = {"n_levels": k, "samples": [len(ds_tr), len(ds_va), len(ds_te)]}
    out["linear_r2"] = linear_baseline(ds_tr_full, ds_te, sc.y_std, sc.y_mean).tolist()
    print("  linear baseline R^2:", "  ".join(f"{hl(args, h)}={r:.5f}" for h, r in zip(horizons, out["linear_r2"])) + f"  avg={np.mean(out['linear_r2']):.5f}")

    if args.baseline_mlp:
        scales = [int(x) for x in args.mlp_scales.split(",")]
        feats = lambda ds: np.hstack([ds.window_sums(sc_) for sc_ in scales]).astype(np.float32)
        t1 = time.time()
        pred, ep_run = fit_predict_mlp(feats(ds_tr), ds_tr.all_targets(), feats(ds_va), ds_va.all_targets(),
                                       feats(ds_te), lr=args.lr, batch_size=args.batch_size,
                                       epochs=args.mlp_epochs, seed=args.seed)
        out["mlp_r2"] = r2_score(ds_te.all_targets(), pred).tolist()
        out["mlp_epochs_run"], out["mlp_minutes"] = ep_run, (time.time() - t1) / 60
        print("  MLP baseline R^2:   ", "  ".join(f"{hl(args, h)}={r:.5f}" for h, r in zip(horizons, out["mlp_r2"])) + f"  avg={np.mean(out['mlp_r2']):.5f}")

    if args.skip_lstm:
        return out
    backend = args.backend
    if backend == "auto":
        try:
            import torch  # noqa: F401
            backend = "torch"
        except ImportError:
            try:
                import tensorflow  # noqa: F401
                backend = "tf"
            except ImportError:
                raise SystemExit("No deep-learning backend installed. Run:  pip install torch\n"
                                 "(TensorFlow has no wheels for Python 3.14.)  "
                                 "Or use --skip-lstm for the linear baseline only.")
    t0 = time.time()
    if backend == "torch":
        from model_torch import fit_predict
        res = fit_predict(ds_tr, ds_va, ds_te, k, len(horizons), units=args.lstm_units, lr=args.lr,
                          batch_size=args.batch_size, epochs=args.epochs, seed=args.seed)
        pred, epochs_run, best_val = res["pred"], res["epochs_run"], res["best_val_loss"]
    else:
        import tensorflow as tf
        from model import build_model, make_sequence
        tf.keras.utils.set_random_seed(args.seed)
        model = build_model(args.lookback, k, len(horizons), units=args.lstm_units, lr=args.lr)
        cb = [tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)]
        hist = model.fit(make_sequence(ds_tr, args.batch_size, True, args.seed), epochs=args.epochs,
                         validation_data=make_sequence(ds_va, args.batch_size, False),
                         callbacks=cb, verbose=2)
        pred = model.predict(make_sequence(ds_te, args.batch_size, False), verbose=0)
        epochs_run, best_val = len(hist.history["loss"]), float(min(hist.history["val_loss"]))
    r2 = r2_score(ds_te.all_targets(), pred)
    out.update(lstm_r2=r2.tolist(), epochs_run=epochs_run, best_val_loss=best_val,
               minutes=(time.time() - t0) / 60, backend=backend)
    print(f"  Out-of-sample R^2 (test, levels 1-{k}, {backend}): " + "  ".join(f"{hl(args, h)}={r:.5f}" for h, r in zip(horizons, r2)) + f"  avg={np.mean(r2):.5f}")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--day-pattern", default="day_{}.csv")
    ap.add_argument("--n-levels", type=int, default=5)
    ap.add_argument("--levels-sweep", default=None, help="e.g. 1,5 -> run each and compare")
    ap.add_argument("--horizons", type=int, nargs="+", default=[10, 20, 50], help="tick-mode horizons (events)")
    ap.add_argument("--horizon-mode", choices=["ticks", "clock"], default="ticks",
                    help="ticks: horizons are event counts. clock: stock-specific wall-clock horizons "
                         "(multiples of the average time between mid-price changes), as in Kolm et al. (2023)")
    ap.add_argument("--n-clock-horizons", type=int, default=10)
    ap.add_argument("--clock-step", type=float, default=0.2, help="horizon_k = step * k average price changes")
    ap.add_argument("--latency-ms", type=float, default=10.0, help="clock mode: targets start this many ms after t")
    ap.add_argument("--trim-minutes", type=float, default=10.0, help="clock mode: skip samples in the first/last N minutes")
    ap.add_argument("--lookback", type=int, default=50)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--lstm-units", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--clip", type=float, default=10.0, help="clip z-scored OFI at +/-clip (0 = off)")
    ap.add_argument("--test-day", type=int, default=None,
                    help="leave-one-day-out: use day_K as the test day (1-based). Default: last day is the test day")
    ap.add_argument("--train-stride", type=int, default=1, help="LSTM trains on every Nth window (windows overlap ~fully; 5-10 is ~N x faster)")
    ap.add_argument("--val-stride", type=int, default=1, help="same for the validation set (test set is never subsampled)")
    ap.add_argument("--max-rows", type=int, default=None, help="read only first N rows of each day (quick tests)")
    ap.add_argument("--backend", choices=["auto", "torch", "tf"], default="auto",
                    help="auto = PyTorch if installed, else TensorFlow (TF has no Python 3.14 wheels)")
    ap.add_argument("--baseline-mlp", action="store_true",
                    help="also train a small MLP on window-summed OFI (nonlinear, no sequence order)")
    ap.add_argument("--mlp-scales", default="50", help="comma list of trailing-window sizes to sum OFI over, each <= --lookback")
    ap.add_argument("--mlp-epochs", type=int, default=30)
    ap.add_argument("--skip-lstm", action="store_true", help="linear baseline only (no TensorFlow needed)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="results.json")
    args = ap.parse_args()

    levels = [int(x) for x in args.levels_sweep.split(",")] if args.levels_sweep else [args.n_levels]
    kmax = max(levels)
    if args.horizon_mode == "clock":
        args.horizons = [round(args.clock_step * j, 6) for j in range(1, args.n_clock_horizons + 1)]
    print(f"Loading days from {args.data_dir} (OFI levels 1..{kmax}, {args.horizon_mode} horizons {args.horizons})")
    days = load_all_days(args.data_dir, args.day_pattern, kmax, args.horizons, args.max_rows,
                         horizon_mode=args.horizon_mode, latency_ms=args.latency_ms, trim_minutes=args.trim_minutes)
    if args.horizon_mode == "clock":
        args.delta_t_ms = days[0]["delta_t_ms"]

    # Resume support: after each level setting finishes, save it. If the process is killed (reboot, power loss),
    # running the same command again skips the settings that already finished.
    partial_path = args.out + ".partial"
    sig = {k: v for k, v in vars(args).items() if k not in ("out", "levels_sweep", "n_levels")}
    done = {}
    if os.path.exists(partial_path):
        try:
            prev = json.load(open(partial_path))
            if prev.get("sig") == sig:
                done = {int(r["n_levels"]): r for r in prev["results"]}
            else:
                print(f"Ignoring {partial_path}: it was made with different settings.")
        except (OSError, ValueError, KeyError):
            print(f"Ignoring unreadable {partial_path}.")
    results = []
    for k in levels:
        if k in done:
            print(f"\n=== n_levels={k}: reusing the finished result saved in {partial_path}")
            results.append(done[k])
        else:
            results.append(run_one(days, k, args, args.horizons))
            with open(partial_path, "w") as f:
                json.dump({"sig": sig, "results": results}, f)

    def table(key, label):
        print(f"\n{'levels':<8}" + "".join(f"{hl(args, h):>10}" for h in args.horizons) + f"{'avg':>10}   ({label})")
        for r in results:
            print(f"{r['n_levels']:<8}" + "".join(f"{v:>10.5f}" for v in r[key]) + f"{np.mean(r[key]):>10.5f}")
        if len(results) > 1:
            base = results[0]
            for r in results[1:]:
                d = np.array(r[key]) - np.array(base[key])
                print(f"gain L{r['n_levels']} vs L{base['n_levels']}: " + "  ".join(f"{x:+.5f}" for x in d) + f"  avg {d.mean():+.5f}")

    if not args.skip_lstm:
        table("lstm_r2", "LSTM")
    if args.baseline_mlp:
        table("mlp_r2", "MLP on window-summed OFI")
    table("linear_r2", "linear baseline")
    with open(args.out, "w") as f:
        json.dump({"args": vars(args), "results": results}, f, indent=2)
    if os.path.exists(partial_path):
        os.remove(partial_path)
    print(f"\nSaved {args.out}")


if __name__ == "__main__":
    main()
