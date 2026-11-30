import os, sys
import numpy as np
import pytest

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)
from ofi import level_ofi, multi_level_ofi
from data_pipeline import build_day
from windowing import WindowDataset, Scaler, split_days, make_splits, n_valid
from make_synthetic_days import make_book

S = 9_999_999_999


def test_level_ofi_hand_worked():
    # t0 -> t1: bid price up (qty 10 new)        -> +10 ; ask unchanged 5 -> 5 => e_ask=0   => OFI +10
    # t1 -> t2: bid same 10 -> 4 (-6); ask down to new price qty 7 => e_ask=+7 => OFI -6-7 = -13
    # t2 -> t3: bid down (old qty 4 leaves)  -> -4 ; ask up (old qty 7 leaves) e_ask=-7 => OFI -4+7 = +3
    ask_p = np.array([101, 101, 100, 102.]); ask_v = np.array([5, 5, 7, 9.])
    bid_p = np.array([99, 100, 100, 99.]);   bid_v = np.array([3, 10, 4, 8.])
    out = level_ofi(ask_p, ask_v, bid_p, bid_v)
    assert out.tolist() == [0.0, 10.0, -13.0, 3.0]


@pytest.mark.parametrize("ask_sent,bid_sent", [(-S, S), (S, -S)])  # either placeholder convention
def test_empty_level_transitions_are_zero(ask_sent, bid_sent):
    ask_p = np.array([ask_sent, 100.0, ask_sent, ask_sent]); ask_v = np.array([0, 5, 0, 0.])
    bid_p = np.array([bid_sent, 99.0, bid_sent, bid_sent]);  bid_v = np.array([0, 5, 0, 0.])
    out = level_ofi(ask_p, ask_v, bid_p, bid_v)
    assert out.tolist() == [0.0, 0.0, 0.0, 0.0]   # empty->occupied, occupied->empty, empty->empty


def test_multi_level_shape_and_level_independence():
    raw = make_book(500, levels=10, seed=3).astype(float)
    m5 = multi_level_ofi(raw, 5); m1 = multi_level_ofi(raw, 1)
    assert m5.shape == (500, 5)
    assert np.allclose(m5[:, 0], m1[:, 0])


def test_build_day_drops_only_level1_sentinels_and_targets_align():
    raw = make_book(400, seed=1).astype(float)
    raw[10, 0:4] = [-S, 0, S, 0]                     # level-1 empty -> row dropped
    d = build_day(raw, 5, [10, 20])
    assert d["n_dropped"] == 1 and d["n_rows"] == 400 - 1 - 1   # 1 dropped, 1 lost to OFI predecessor
    mid = ((np.delete(raw, 10, axis=0)[:, 0] + np.delete(raw, 10, axis=0)[:, 2]) / 2 / 1e4)[1:]
    assert d["targets"][0, 0] == pytest.approx((mid[10] - mid[0]) / 0.01, abs=1e-4)
    assert np.isnan(d["targets"][-10:, 0]).all() and not np.isnan(d["targets"][-11, 0])


def _seg(M, nf=2, nh=3, base=0):
    f = (np.arange(M)[:, None] + base) * np.ones((1, nf), np.float32)
    t = (np.arange(M)[:, None] + base) * np.ones((1, nh), np.float32)
    return {"features": f.astype(np.float32), "targets": t.astype(np.float32)}


def test_windows_never_cross_segment_boundaries():
    L, H = 5, 4
    segs = [_seg(30, base=0), _seg(20, base=1000), _seg(12, base=5000)]
    ds = WindowDataset(segs, L, H)
    assert len(ds) == sum(n_valid(len(s["features"]), L, H) for s in segs)
    for i in range(len(ds)):
        X, y = ds.batch(np.array([i]))
        vals = X[0, :, 0]
        assert np.all(np.diff(vals) == 1)                       # contiguous rows -> single segment
        assert vals.max() // 1000 == vals.min() // 1000        # same segment block
        assert y[0, 0] == vals[-1]                              # target aligned with window end


def test_target_horizon_never_runs_past_segment_end():
    L, H = 4, 6
    segs = [_seg(25), _seg(25, base=1000)]
    ds = WindowDataset(segs, L, H)
    assert not np.isnan(ds.all_targets()).any()
    last_rows = ds.idx[ds.idx < 25].max()
    assert last_rows + H <= 24


def test_scaler_fit_on_train_only_and_clip():
    tr = [{"features": np.random.default_rng(0).normal(5, 2, (1000, 2)).astype(np.float32),
           "targets": np.random.default_rng(1).normal(0, 3, (1000, 3)).astype(np.float32)}]
    te = [{"features": np.full((10, 2), 1e6, np.float32), "targets": np.zeros((10, 3), np.float32)}]
    sc = Scaler(clip=10).fit(tr)
    assert abs(sc.f_mean[0] - 5) < 0.3 and abs(sc.f_std[0] - 2) < 0.3
    assert sc.apply(te)[0]["features"].max() == 10.0            # no refit on test, clipped


def test_splits():
    assert split_days(10) == ([0, 1, 2, 3, 4, 5, 6], [7], [8, 9])
    assert split_days(5) == ([0, 1, 2], [3], [4])
    assert split_days(7) == ([0, 1, 2, 3, 4], [5], [6])
    days = [_seg(100)]
    tr, va, te, desc = make_splits(days)
    assert len(tr) == len(va) == len(te) == 1 and "row split" in desc
    assert len(tr[0]["features"]) + len(va[0]["features"]) + len(te[0]["features"]) == 100


def test_end_to_end_linear_baseline(tmp_path):
    from make_synthetic_days import make_book as mb
    from train import linear_baseline, r2_score
    days = [build_day(mb(6000, seed=s).astype(float), 5, [10, 20, 50]) for s in range(1, 6)]
    tr, va, te, _ = make_splits(days)
    sc = Scaler().fit(tr)
    dtr, dte = (WindowDataset(sc.apply(x), 50, 50) for x in (tr, te))
    r2 = linear_baseline(dtr, dte, sc.y_std, sc.y_mean)
    assert r2.shape == (3,) and np.isfinite(r2).all()
    assert r2_score(np.array([[1.0], [2.0], [3.0]]), np.array([[1.0], [2.0], [3.0]]))[0] == 1.0


def test_stride_subsamples_windows_but_keeps_validity():
    L, H = 5, 4
    segs = [_seg(60), _seg(40, base=1000)]
    full, st = WindowDataset(segs, L, H), WindowDataset(segs, L, H, stride=7)
    assert np.array_equal(st.idx, full.idx[::7]) and len(st) < len(full)
    X, y = st.batch(np.arange(len(st)))
    assert X.shape == (len(st), L, 2) and np.isfinite(y).all()


def test_leave_one_day_out_split():
    from windowing import split_days_loo
    assert split_days_loo(5, 5) == split_days(5)                    # same as the default split
    assert split_days_loo(5, 1) == ([2, 3, 4], [1], [0])             # val = next day when test is day 1
    assert split_days_loo(5, 3) == ([0, 3, 4], [1], [2])
    for n, k in [(5, 0), (5, 6), (2, 1)]:
        with pytest.raises(ValueError):
            split_days_loo(n, k)
    days = [_seg(40, base=100 * i) for i in range(5)]
    tr, va, te, desc = make_splits(days, test_day=2)
    assert len(tr) == 3 and len(va) == len(te) == 1 and "test day_2" in desc and "val day_1" in desc


def test_window_sums_scales_match_manual_sums():
    segs = [_seg(30, nf=3), _seg(25, nf=3, base=500)]
    ds = WindowDataset(segs, 8, 4)
    for sc in (1, 3, 8):
        ws = ds.window_sums(sc)
        for pos in (0, 5, len(ds) - 1):
            t = ds.idx[pos]
            assert np.allclose(ws[pos], ds.F[t - sc + 1: t + 1].sum(axis=0))
    assert np.allclose(ds.window_sums(), ds.window_sums(8))
    with pytest.raises(ValueError):
        ds.window_sums(9)


def test_mlp_gradients_match_finite_differences():
    from mlp_baseline import MLP
    rng = np.random.default_rng(0)
    net = MLP(4, (6, 5), 3, seed=1, dtype=np.float64)
    X, y = rng.normal(size=(7, 4)), rng.normal(size=(7, 3))
    out, acts = net.forward(X, cache=True)
    gW, gb = net.backward(acts, y)
    loss = lambda: ((net.forward(X) - y) ** 2).mean()
    for params, grads in ((net.W, gW), (net.b, gb)):
        for p, g in zip(params, grads):
            it = np.nditer(p, flags=["multi_index"])
            for _ in range(min(6, p.size)):
                i = it.multi_index; old = p[i]
                p[i] = old + 1e-6; up = loss(); p[i] = old - 1e-6; dn = loss(); p[i] = old
                assert abs((up - dn) / 2e-6 - g[i]) < 1e-6
                it.iternext()


def test_mlp_learns_nonlinear_relation_that_linear_cannot():
    from mlp_baseline import fit_predict_mlp
    from train import r2_score
    rng = np.random.default_rng(3)
    X = rng.normal(size=(12000, 2)).astype(np.float32)
    y = (X[:, :1] * X[:, 1:]).astype(np.float32)                    # y = x1 * x2 (zero linear correlation)
    tr, va, te = slice(0, 8000), slice(8000, 9500), slice(9500, 12000)
    pred, _ = fit_predict_mlp(X[tr], y[tr], X[va], y[va], X[te], lr=3e-3, batch_size=256, epochs=40, verbose=False)
    r2_mlp = r2_score(y[te], pred)[0]
    beta, *_ = np.linalg.lstsq(np.hstack([X[tr], np.ones((8000, 1), np.float32)]), y[tr], rcond=None)
    r2_lin = r2_score(y[te], np.hstack([X[te], np.ones((2500, 1), np.float32)]) @ beta)[0]
    assert r2_mlp > 0.5 and r2_lin < 0.05


# ---------------- clock-time horizons (Kolm, Turiel & Westray 2023 protocol) ----------------
def test_clock_targets_hand_worked():
    from data_pipeline import clock_targets
    ms = lambda x: int(x * 1e6)
    ts = np.array([ms(0), ms(5), ms(20), ms(40), ms(1000)], dtype=np.int64)
    mid = np.array([10.0, 11.0, 12.0, 10.0, 13.0])             # mid-price in ticks
    tg, valid = clock_targets(ts, mid, [30.0], latency_ms=10.0)
    # row 0 (t=0): base = mid at t=10ms = last row <= 10ms (row at 5ms) = 11 ; mid at t=30ms = row at 20ms = 12 -> +1
    assert tg[0, 0] == 1.0
    # row 1 (t=5ms): base = mid at 15ms = 11 ; mid at 35ms = row at 20ms = 12 -> +1
    assert tg[1, 0] == 1.0
    # row 2 (t=20ms): base = mid at 30ms = 12 ; mid at 50ms = row at 40ms = 10 -> -2
    assert tg[2, 0] == -2.0
    # row 4 (t=1000ms) is the only row whose t + 30ms passes the last timestamp, so it alone is invalid
    assert valid.tolist() == [True, True, True, True, False] and np.isnan(tg[4, 0])
    assert tg[3, 0] == 0.0      # row 3 (t=40ms): base = mid at 50ms = 10 (row@40ms); mid at 70ms = 10 -> 0


def test_clock_targets_uses_last_known_mid_not_future_rows():
    from data_pipeline import clock_targets
    ms = lambda x: int(x * 1e6)
    ts = np.array([ms(0), ms(100), ms(200)], dtype=np.int64)
    mid = np.array([1.0, 2.0, 3.0])
    tg, valid = clock_targets(ts, mid, [150.0], latency_ms=10.0)
    assert tg[0, 0] == 1.0 and valid[0]            # mid(150ms) = row@100ms = 2, base = mid(10ms) = row@0 = 1
    assert not valid[1]                            # 100 + 150 > 200


def test_delta_t_and_trimming_and_alignment(tmp_path):
    from data_pipeline import count_mid_changes, build_day_clock, load_all_days
    from make_synthetic_days import make_book
    book = make_book(3000, seed=2).astype(float)
    np.savetxt(tmp_path / "day_1.csv", book, fmt="%d", delimiter=",")
    n = count_mid_changes(str(tmp_path / "day_1.csv"))
    mid = book[:, 0] + book[:, 2]
    assert n == int((np.diff(mid) != 0).sum()) and n > 0
    ts = (34_200e9 + np.arange(3000) * (23_400e9 / 3000)).astype(np.int64)
    np.savetxt(tmp_path / "day_1.times", ts, fmt="%d")
    d = build_day_clock(book, ts, 3, [1_000.0, 5_000.0], latency_ms=10.0, trim_minutes=10.0)
    t_rows = ts[1:]
    assert d["valid"].dtype == bool and len(d["valid"]) == len(d["features"]) == 2999
    in_win = (t_rows >= (34_200 + 600) * 1e9) & (t_rows <= (57_600 - 600) * 1e9)
    assert not d["valid"][~in_win].any()                      # nothing in the first/last 10 minutes
    assert d["valid"][in_win].mean() > 0.99                    # the rest valid (except the very end of the data)
    with pytest.raises(ValueError):
        build_day_clock(book, ts[:-5], 3, [1.0])               # length mismatch is rejected
    days = load_all_days(str(tmp_path), "day_{}.csv", 3, [0.2, 0.4], horizon_mode="clock", verbose=False)
    assert days[0]["delta_t_ms"] == pytest.approx(2.34e7 / n)


def test_windowing_with_validity_mask_only_uses_valid_rows():
    L = 5
    seg = _seg(40)
    valid = np.zeros(40, bool); valid[[2, 10, 11, 25, 39]] = True      # row 2 is too early for a 5-tick window
    seg["valid"] = valid
    ds = WindowDataset([seg, _seg(30, base=1000)], L, max_h=999)        # max_h ignored for masked segments...
    # ...but the second segment has no mask, so it uses max_h=999 -> no samples; the first gives rows 10, 11, 25, 39
    assert ds.idx.tolist() == [10, 11, 25, 39]
    X, y = ds.batch(np.arange(len(ds)))
    assert X.shape == (4, L, 2) and np.all(X[:, -1, 0] == ds.idx.astype(np.float32))   # window ends at the sample row
    sc = Scaler().fit([seg])                                           # fit only on valid rows
    assert sc.apply([seg])[0]["valid"] is valid


def test_end_to_end_clock_mode_synthetic(tmp_path):
    import subprocess, make_synthetic_days as m
    out = tmp_path / "d"; out.mkdir()
    for d in range(1, 5):
        np.savetxt(out / f"day_{d}.csv", m.make_book(8000, seed=d), fmt="%d", delimiter=",")
        gaps = np.random.default_rng(d).exponential(1.0, 8000)
        ts = (34_200e9 + np.cumsum(gaps) / gaps.sum() * 23_400e9 * 0.999).astype(np.int64)
        np.savetxt(out / f"day_{d}.times", ts, fmt="%d")
    r = subprocess.run([sys.executable, os.path.join(ROOT_DIR, "train.py"), "--data-dir", str(out),
                        "--horizon-mode", "clock", "--n-clock-horizons", "4", "--lookback", "50", "--levels-sweep", "1,5",
                        "--skip-lstm", "--baseline-mlp", "--mlp-epochs", "3", "--out", str(tmp_path / "r.json")],
                       capture_output=True, text=True, cwd=ROOT_DIR)
    assert r.returncode == 0, r.stderr[-800:]
    import json
    res = json.load(open(tmp_path / "r.json"))
    assert res["args"]["horizon_mode"] == "clock" and res["args"]["horizons"] == [0.2, 0.4, 0.6, 0.8]
    assert len(res["results"][0]["linear_r2"]) == 4 and np.isfinite(res["results"][1]["mlp_r2"]).all()
    assert "dt" in r.stdout and "avg=" in r.stdout


def test_clock_mode_rejects_data_without_price_changes(tmp_path):
    from data_pipeline import load_all_days
    row = [1500100, 100, 1499900, 100] * 3
    np.savetxt(tmp_path / "day_1.csv", np.tile(row, (50, 1)), fmt="%d", delimiter=",")
    np.savetxt(tmp_path / "day_1.times", (34_300e9 + np.arange(50) * 1e9).astype(np.int64), fmt="%d")
    with pytest.raises(ValueError, match="no mid-price changes"):
        load_all_days(str(tmp_path), "day_{}.csv", 3, [0.2], horizon_mode="clock", verbose=False)
