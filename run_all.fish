# Resumable queue: each run is skipped if its result file already exists.
# Run from anywhere:  fish run_all.fish     (use inside the activated project environment is not required)
cd ~/multi_level_ofi
source .venv/bin/activate.fish

set C --horizon-mode clock --lookback 100 --levels-sweep 1,10 --epochs 20 --batch-size 256 --train-stride 10 --val-stride 10

# 1) MSFT, test day 5 (2019-12-30)
test -f results_msft_clock_day5.json; or python -u train.py --data-dir data_msft $C --test-day 5 --out results_msft_clock_day5.json

# 2) CSCO, test day 5
test -f results_csco_clock_day5.json; or python -u train.py --data-dir data_csco $C --test-day 5 --out results_csco_clock_day5.json

# 3) AAPL, test day 3 (2019-07-30), extra seed 2
test -f results_clock_day3_seed2.json; or python -u train.py --data-dir data_paper $C --test-day 3 --seed 2 --out results_clock_day3_seed2.json

echo "ALL DONE"
