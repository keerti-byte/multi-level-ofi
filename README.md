# Multi-level order flow imbalance for mid-price forecasting

Partial replication and extension of Kolm, Turiel & Westray, *Deep Order Flow Imbalance: Extracting Alpha at Multiple
Horizons from the Limit Order Book* (Mathematical Finance, 2023). Their study uses 115 NASDAQ stocks and always feeds
10 levels; this repo adds a depth sweep (does using levels 1..K help?) and baselines, on a few stocks so far.

Does order-flow imbalance (OFI) from deeper levels of the limit order book improve short-horizon
mid-price forecasts beyond level-1 OFI? This repo reconstructs NASDAQ order books from raw
TotalView-ITCH 5.0 data, computes per-level OFI (Cont, Kukanov & Stoikov), and compares a single-layer LSTM
trained on level-1 OFI against one trained on levels 1-5, at 10 / 20 / 50-tick horizons.

## Results (paper-style protocol)

Setup: AAPL, five NASDAQ sample days, ITCH rebuilt to LOBSTER format with same-timestamp rows collapsed and crossed
quotes dropped (`build_days.py --collapse-ts --drop-crossed`); 10 clock-time horizons of 0.2..2.0 x dt (dt = 0.19 s,
from N = 124,882 mid-price changes/day), target = mid(t+h) - mid(t+10 ms); lookback 100; first/last 10 minutes excluded;
single-layer LSTM (32 units), every 10th training window, up to 20 epochs with early stopping, seed 42. Each day is the
unseen test day in turn (leave-one-day-out: validation = neighbouring day, training = the other three; early test days
therefore train on later days). Metric: out-of-sample R^2 against the test-day mean, averaged over the 10 horizons.

| Test day | LSTM gain from 10 levels vs 1 level (avg R^2) |
|---|---|
| 2019-01-30 | +0.0037 |
| 2019-03-27 | +0.0051 |
| 2019-07-30 | **-0.0025** (3 seeds: -0.0023, -0.0013, -0.0041) |
| 2019-10-30 | +0.0015 |
| 2019-12-30 | +0.0047 |
| **mean** | **+0.0025** |

Five-day mean R^2: **LSTM 0.0026 with 1 level, 0.0051 with 10 levels** (about 2x); linear baseline -0.0008 at both
(no skill, no gain from depth). By horizon (mean over days; 1 level -> 10 levels): 0.2 dt 0.0010 -> 0.0033,
1.0 dt 0.0013 -> 0.0041, 2.0 dt 0.0007 -> 0.0038.

- The gain is positive on 4 of 5 days at most horizons and on all 5 days at the three shortest horizons. On 2019-07-30
  it is slightly positive at 0.2-0.6 dt and **negative at every horizon from 0.8 dt on in all three seeds** (0 of 3
  positive); the ten-level model is also less stable across seeds there (std 0.001-0.003 vs 0.0002-0.001 for one level).
  That day was also the weakest in the original setup. The cause is unknown (a day-specific regime or a mismatch with
  the training days are both possible; neither has been tested).
- Spread across days is large: per-horizon gain std is 0.001 (0.2 dt) to 0.004 (2.0 dt) against a mean of about 0.0025,
  so the evidence is strongest at short horizons and weak at long ones. One seed per day (three for 2019-07-30), no confidence intervals yet.
- Absolute R^2 is small (about 0.5% with 10 levels). The paper reports about 1.35% for its LSTM at the peak, averaged over
  115 stocks; its AAPL value is not stated in the text (about 1.1% by my reading of its regression table). Our R^2 peaks near
  1.2-1.4 dt and is lower at 2.0 dt, whereas the paper's curve rises to about 2 and then declines; with this noise that
  difference may not be meaningful.

### Other stocks, and the paper's cross-sectional prediction (test day 2019-12-30, one seed each)

Same pipeline and settings for MSFT and CSCO (N = 56,266 and 8,395 mid-price changes/day, vs 124,882 for AAPL; the
paper's Table 6 lists 59.4k and 9.8k price changes for MSFT and CSCO). Average R^2 over the 10 horizons:

| Stock | LSTM 1 level | LSTM 10 levels | LSTM gain | Linear 1 -> 10 levels | Paper-predicted LSTM R^2* |
|---|---|---|---|---|---|
| AAPL | 0.0029 | 0.0076 | +0.0047 | 0.0006 -> 0.0003 | about 0.011 |
| MSFT | 0.0040 | 0.0116 | +0.0075 | 0.0006 -> 0.0033 | about 0.019 |
| CSCO | 0.0070 | 0.0300 | +0.0229 | -0.0016 -> 0.0191 | about 0.030 |

\* From the paper's Table 5 regression, R^2 = 0.009 x ln(updates per price change) - 0.009, with the coefficients as printed
(rounded to one digit, so the predictions are approximate), using the average daily updates and price changes in its Table 6.

- R^2 rises from AAPL to MSFT to CSCO, the order the paper's regression predicts; CSCO matches its prediction, AAPL and MSFT
  reach about 70% and 60% of theirs on this day. With three stocks and one day each this is suggestive, not a test.
- The gain from depth grows in the same order, and so does the share a *linear* model captures: about 0% for AAPL, 35% for
  MSFT and 90% for CSCO. By my arithmetic from the paper's Table 6 the average spread is about 2.1 cents for AAPL, 1.3 for
  MSFT and 1.1 for CSCO, i.e. CSCO and MSFT are closer to large-tick stocks. The paper argues book volumes are more
  informative for large-tick stocks; whether tick size explains these differences was not tested here.
- MSFT's ten-level model is slightly worse than one level at the shortest horizon (0.2 dt) and better from 0.4 dt on.

### Which processing choices mattered? (test day 2019-12-30)

| Setup | Linear baseline, 1 level (avg R^2) | LSTM 1 level -> 10 levels |
|---|---|---|
| Original: event horizons 10/20/50, uncleaned rows, targets start at t | 0.0147 | (5 levels: 0.06-0.10 at 10-50 ticks) |
| + collapse same-timestamp rows, drop crossed quotes | 0.0147 | not run |
| Clock-time horizons, lookback 100, **no** latency buffer | 0.0069 | 0.0391 -> 0.0600 |
| **Paper-style: clock horizons + 10 ms latency buffer** | **0.0006** | **0.0029 -> 0.0076** |

Collapsing rows and dropping crossed quotes changed nothing for this data. The 10 ms latency buffer removed about 90%
of the score: most of the original R^2 came from moves within a few milliseconds of an order-book event, which could
not be traded. Depth still helps the LSTM with the buffer (about 2.6x on this day), but the absolute gain is much smaller
(+0.0047 vs +0.0208). A multi-scale MLP on window-summed OFI (sums over the last 100/50/20/10/5/2 events, with the buffer)
shows no benefit from depth on this day (0.0031 -> 0.0034), so what the LSTM extracts from deeper levels is not captured by
windowed sums.

## Earlier results (original setup - inflated, see above)

*These use event-count horizons and no latency buffer, so absolute R^2 is not comparable with the paper or with the section above.*

AAPL, five NASDAQ sample days (2019-01-30, 03-27, 07-30, 10-30, 12-30), chronological whole-day split:
train = first three days, validation = 10-30, **test = 12-30 only**. Out-of-sample R^2 on the test day for an LSTM
(32 units) using OFI from the first K book levels (seed 1; epochs capped at 8, every 10th window used for training):

| OFI levels | 10-tick | 20-tick | 50-tick |
|---|---|---|---|
| 1 | 0.0600 | 0.0588 | 0.0512 |
| 2 | 0.0848 | 0.0804 | 0.0637 |
| 3 | 0.0919 | 0.0884 | 0.0688 |
| 5 | 0.0962 | 0.0919 | 0.0724 |
| 10 | 0.0963 | 0.0920 | 0.0723 |

Levels 2 and 3 capture roughly 60-68% and 84-89% of the total gain over level 1; **the gain saturates around five
levels** and ten adds nothing. With 3 seeds (levels 1 vs 5) the gain was +0.0359 / +0.0326 / +0.0197 R^2 (std over
seeds 0.002 or less) and positive in every seed at every horizon. A linear baseline (OLS on window-summed OFI) does
not benefit from depth (R^2 falls from 0.0176 at level 1 to 0.0155 at level 10 at the 10-tick horizon).

### Does it hold on other days? (leave-one-day-out)

Same setup (levels 1 vs 5, seed 1), with each day in turn as the unseen test day (`--test-day K`; the validation day
is the previous day, and the model trains on the remaining days, which for early test days includes later days).
Gain in out-of-sample R^2 of 5 levels over 1 level, LSTM:

| Test day | 10-tick | 20-tick | 50-tick |
|---|---|---|---|
| 2019-01-30 | +0.018 | +0.020 | +0.013 |
| 2019-03-27 | +0.035 | +0.032 | +0.023 |
| 2019-07-30 | +0.031 | +0.021 | +0.000 |
| 2019-10-30 | +0.021 | +0.019 | +0.016 |
| 2019-12-30 | +0.036 | +0.033 | +0.021 |
| **mean** | **+0.028** | **+0.025** | **+0.014** |

The gain is positive on every test day at every horizon, but its size varies by day and fades with the horizon
(about zero at 50 ticks on 2019-07-30). Absolute R^2 also varies a lot between days (mean level-1 R^2 over the four
extra test days: 0.037 at 10 ticks with a day-to-day std of about 0.02). The linear baseline has essentially no skill
on those four days (R^2 about 0 at both level 1 and level 5).

### What does the LSTM add? (baselines)

Five-day mean out-of-sample R^2 (each day as the unseen test day), OFI levels 1 -> 5. LSTM numbers are the four
leave-one-day-out runs plus the earlier 2019-12-30 run (same settings, seed 1). `MLP-sum` is a small feed-forward
net (64-32 hidden units) on OFI summed over the last 50 ticks only; `MLP-multi` also gets sums over the last
20 / 10 / 5 / 2 ticks (`--baseline-mlp --mlp-scales 50,20,10,5,2`). Neither MLP sees tick-by-tick order.

| Model | 10-tick | 20-tick | 50-tick |
|---|---|---|---|
| Linear (window-summed OFI) | 0.001 -> 0.003 | 0.000 -> 0.002 | -0.008 -> -0.008 |
| MLP-sum (one 50-tick sum) | 0.016 -> 0.015 | 0.018 -> 0.019 | 0.016 -> 0.011 |
| MLP-multi (five time scales) | 0.036 -> 0.049 | 0.034 -> 0.050 | 0.023 -> 0.030 |
| LSTM (50-tick sequence) | 0.041 -> 0.069 | 0.044 -> 0.069 | 0.030 -> 0.044 |

- A single window sum gives the MLP little skill and **no gain from depth**; allowing nonlinearity alone is not enough.
- Giving the MLP several recent time scales roughly triples its R^2, and depth then helps on **every** test day at every
  horizon (+0.013 / +0.016 / +0.008). So much of the signal is *how recent* the order flow is.
- At 5 levels MLP-multi reaches about 70% of the LSTM's R^2 (about 80% at level 1) and recovers about half of its
  gain from depth. The LSTM keeps a moderate extra edge that these few hand-picked time scales do not capture.
  The MLP scales were not tuned and the LSTM was capped at 8 epochs, so the size of that remaining gap is uncertain.

**Training length check.** All LSTM tables above used an 8-epoch cap. Re-running two test days with up to 20 epochs
(early stopping, patience 5) raised R^2 slightly and kept the depth gain positive and a little larger:

| Test day | Levels | 8 epochs (10 / 20 / 50 ticks) | up to 20 epochs | stopped at |
|---|---|---|---|---|
| 2019-12-30 | 1 | 0.0600 / 0.0588 / 0.0512 | identical | epoch 8 (early stop) |
| 2019-12-30 | 5 | 0.0962 / 0.0919 / 0.0724 | 0.1031 / 0.0971 / 0.0757 | all 20 epochs |
| 2019-03-27 | 1 | 0.0461 / 0.0581 / 0.0361 | 0.0492 / 0.0606 / 0.0383 | epoch 15 (early stop) |
| 2019-03-27 | 5 | 0.0808 / 0.0904 / 0.0586 | 0.0858 / 0.0965 / 0.0614 | epoch 16 (early stop) |

So the 8-epoch numbers understate LSTM R^2 by roughly 0.002-0.007 (about 4-7%); use `--epochs 20` for new runs.

**Limitations:** a single stock; one training seed per test day; the main tables use the 8-epoch cap (see the check
above); early test days train on later days (blocked cross-validation, not walk-forward). Treat this as a first
result, not a general finding.

## Pipeline

```
download_itch.py   NASDAQ ITCH 5.0 .gz  (emi.nasdaq.com)  ->  itch_raw/
itch2lobster.cpp   fast C++ single-symbol ITCH -> LOBSTER-format order book
build_days.py      runs the reconstructor per day          ->  data/day_N.csv + manifest.json
validate_days.py   format / price scale / crossed books / duplicate-day checks
train.py           OFI -> windows -> LSTM (+ linear baseline), level sweep, R^2 table
mlp_baseline.py    NumPy MLP on window-summed OFI (nonlinear, no sequence order) - baseline for the LSTM
summarize_results.py   mean/std of R^2 and of the level-5-vs-level-1 gain across runs (seeds or test days)
```
Modules: `ofi.py` (OFI per level) | `data_pipeline.py` (load, drop, OFI, targets) |
`windowing.py` (day-safe windows, scaler, splits) | `model_torch.py` / `model.py` (PyTorch / TensorFlow LSTM) |
`tests/` (pytest; includes a byte-for-byte check of the C++ reconstructor against a Python reference).

## Quick start

```bash
pip install -r requirements.txt            # numpy pandas torch pytest
python -m pytest -q tests

# data (about 4-5 GB per day; only ~7 free full-day files exist on NASDAQ's server)
python download_itch.py --list
python download_itch.py --out-dir itch_raw --days 01302019 03272019 07302019 10302019 12302019

# reconstruct AAPL order books (build the C++ engine once; needs g++ and zlib headers)
g++ -O3 -march=native -std=c++17 -o itch2lobster itch2lobster.cpp -lz
python build_days.py --jobs 3
python validate_days.py --data-dir data

# experiments
python train.py --data-dir data --levels-sweep 1,5 --skip-lstm            # linear baseline, seconds
for s in 1 2 3; do
  python train.py --data-dir data --levels-sweep 1,5 --epochs 20 --batch-size 1024 \
      --train-stride 10 --val-stride 10 --seed $s --out results_$s.json
done
python summarize_results.py

# does it hold on other test days? (leave-one-day-out; --test-day K makes day_K the unseen test day)
for d in 1 2 3 4; do
  python train.py --data-dir data --levels-sweep 1,5 --epochs 20 --batch-size 1024 \
      --train-stride 10 --val-stride 10 --seed 1 --test-day $d --out results_day$d.json
done
python summarize_results.py results_day*.json

# is the LSTM's edge from sequence structure or just nonlinearity? (MLP sees only window-summed OFI; no LSTM needed, fast)
for d in 1 2 3 4 5; do
  python train.py --data-dir data --levels-sweep 1,5 --skip-lstm --baseline-mlp \
      --train-stride 10 --val-stride 10 --seed 1 --test-day $d --out results_mlp_day$d.json
done
python summarize_results.py results_mlp_day*.json
```
Quick smoke test without any real data: `python make_synthetic_days.py --out-dir data_synth` then
`python train.py --data-dir data_synth --levels-sweep 1,5 --epochs 1 --max-rows 8000`.

`--backend torch|tf|auto` picks the LSTM implementation (TensorFlow has no wheels for Python 3.14).

## Matching the paper's protocol (clock-time horizons, preprocessing)

The default pipeline (event-count horizons, one row per book event) differs from Kolm et al. in ways that can inflate
R^2. The options below reproduce their setup. This needs per-row timestamps, so rebuild the days with the C++ engine
into a fresh folder (older `data/` files have no timestamps):

```bash
python build_days.py --collapse-ts --drop-crossed --out-dir data_paper --jobs 3   # writes day_N.csv + day_N.times
python validate_days.py --data-dir data_paper
python train.py --data-dir data_paper --horizon-mode clock --lookback 100 --levels-sweep 10 \
    --epochs 20 --batch-size 256 --train-stride 10 --val-stride 10 --test-day 5 --out results_clock_day5.json
```

| Item | Kolm et al. (2023) | This repo with the options above |
|---|---|---|
| Collapse events sharing a timestamp (keep last) | yes (App. A) | `--collapse-ts` |
| Drop crossed quotes | yes | `--drop-crossed` |
| Drop first/last 10 minutes | yes | `--trim-minutes 10` (samples only; the book still supplies context) |
| Horizons | 10 clock-time horizons, 0.2..2.0 x stock-specific average price-change time dt = 2.34e7 ms / N | `--horizon-mode clock` (`--n-clock-horizons`, `--clock-step`) |
| Target | mid(t + h) - mid(t + 10 ms), latency buffer | same (`--latency-ms 10`), in cents |
| Lookback | 100 updates | `--lookback 100` (default is 50) |
| Metric | out-of-sample R^2 vs the test-set mean, averaged over horizons | same (the `avg` column) |

Not yet matched: winsorizing at 0.5%/99.5% before z-scoring (we z-score and clip at 10 sigma), separate bid/ask order flow
inputs (we use OFI, which the paper reports behaves similarly), rolling 1/4/1-week windows (we use whole-day splits), a
larger LSTM and learning rate 1e-5, and the 115-stock universe. dt is computed from all loaded days.

## Design decisions
- **Data:** LOBSTER layout `AskP,AskV,BidP,BidV` x levels; price = dollars x 10,000; empty levels are placeholders
  (|price| >= 999,999,000, size 0).
- **OFI:** event-conditional Cont-Kukanov-Stoikov per level; an empty level on a side contributes 0.
  Rows with an empty level 1 are dropped (mid-price undefined).
- **Target:** mid-price change over h ticks, in cents; standardised with train statistics (R^2 is scale-invariant).
- **Features:** per-tick OFI levels 1..K, z-scored with train-only statistics, clipped at +/-10 sigma.
- **Windows:** 50-tick lookback; a window and its target horizon never cross a trading day.
- **Split:** chronological whole days (~70/10/20; 5 days -> 3/1/1); fewer than 3 days -> row split inside each day.
- **Model:** one LSTM(32), no dropout, Dense(3), Adam 1e-3, MSE, early stopping (patience 5).
- **Metric:** out-of-sample R^2 = 1 - SSE / sum((y - mean(y_test))^2), per horizon.
- **C++ reconstructor:** rows written for 09:30-16:00 ET by default (`--all-day` for everything); an ITCH replace is
  one atomic row; a truncated/corrupt `.gz` aborts with exit code 4.

## Data
The raw ITCH files come from NASDAQ's public sample server and are **not included** in this repository
(they are several GB each). Check NASDAQ's terms before redistributing any data derived from them.

## Next steps
- Confidence intervals (e.g. block bootstrap over each test day) and several seeds per day, to separate real gains from noise;
  the 2019-07-30 test day, where depth did not help at longer horizons, deserves a closer look.
- More stocks and test days: MSFT and CSCO have been run on one test day each; with more stocks the paper's cross-sectional
  regression (R^2 on log updates per price change, tick size) can actually be fitted.
- Match the remaining protocol differences: winsorizing, separate bid/ask order-flow inputs, rolling windows, the paper's
  larger LSTM and learning rate.
- Treat the original-setup results above as a cautionary example: sub-10 ms targets inflated R^2 by roughly 10x.
