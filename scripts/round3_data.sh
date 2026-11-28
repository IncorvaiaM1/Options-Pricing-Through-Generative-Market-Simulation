#!/bin/bash
# Round 3, data side: CPU + internet only, so it can run in a second terminal while round3_gpu.sh uses the GPU.
#   1) SPY real export matched to Kian's notebook: 10 years of SPY, train to 2024-11-25, validate to 2025-11-25,
#      test the last year, one context every trading day.
#   2) Massive SPY option prices for those dates -> bench_data/market/massive_spy (round3_gpu.sh waits for it).
#      Own raw folder: the downloader keeps one file per date, so sharing the megacap folder would skip SPY.
#   3) Kian's fixed notebook, executed on CPU, if KIAN_DIR points at his folder (copied to PACE).
#
#   bash scripts/round3_data.sh                                   # 1 + 2
#   KIAN_DIR=~/scratch/kian_project bash scripts/round3_data.sh   # 1 + 2 + 3
# Keys come from ~/.massive/keys (MASSIVE_API_KEY=...).
set -e
cd "$(dirname "$0")/.."
mkdir -p logs

python -c "import pandas_market_calendars, nbconvert, yfinance, requests" 2>/dev/null || \
  pip install -q pandas_market_calendars nbconvert yfinance requests tqdm

if [ ! -f bench_data/real/spy/config.json ]; then
  python -m bench.real download --tickers SPY --start 2016-11-28 --out bench_data/real_raw/spy
  python -m bench.real export --raw bench_data/real_raw/spy --out bench_data/real/spy \
    --train_end 2024-11-25 --val_end 2025-11-25 --eval_stride 1
fi

python -m bench.massive download --export bench_data/real/spy --out bench_data/massive_raw_spy --strike_band 0.15
python -m bench.massive build --export bench_data/real/spy --raw bench_data/massive_raw_spy --out bench_data/market/massive_spy
echo "SPY market data ready: bench_data/market/massive_spy"

if [ -n "${KIAN_DIR:-}" ]; then
  echo "running Kian's fixed notebook on CPU in $KIAN_DIR (downloads a year of SPY calls + puts; can take an hour or more)"
  ( cd "$KIAN_DIR" && CUDA_VISIBLE_DEVICES="" jupyter nbconvert --to notebook --execute \
      --ExecutePreprocessor.timeout=-1 ECE_6257_Final_Project_fixed.ipynb \
      --output ECE_6257_Final_Project_fixed_executed.ipynb )
  echo "Kian notebook done: $KIAN_DIR/ECE_6257_Final_Project_fixed_executed.ipynb"
fi
