#!/bin/bash
# Round 5: every model scored exactly like Kian's ORIGINAL notebook. Archive: full6.
#   options: his original CSV, 119,355 SPY calls, 10 to 30 trading days, all strikes (SPY_options_1y_PRICED.csv)
#   pricing: each model's raw simulated paths (real-world drift, no risk-neutral rescaling), discounted at 4%
#   metrics: R^2 / MAE / bias vs the market price and vs the realized payoff, market vs payoff (bench/kian_eval.py)
# The models need a 30-day forecast, so this retrains everything on a 30-day-horizon export of the same SPY data
# (15-day context, same split). Kian's RNADE and ours get 3 seeds.
#
#   nohup bash scripts/round5_original.sh > logs/round5.out 2>&1 &
# Roughly 2 h on one H100. One GPU job at a time. Needs ~/scratch/kian_project/SPY_options_1y_PRICED.csv (override with
# KIAN_ORIG_CSV=...) and, for the unadjusted spot, SPY_options_1y_calls_puts_PRICED.csv next to it (KIAN_SPOT_CSV=...).
set -u
cd "$(dirname "$0")/.."
export RUN_TAG=${RUN_TAG:-full6} XLA_PYTHON_CLIENT_PREALLOCATE=false
RAW=bench_data/real_raw/spy
DATA=bench_data/real/spy_ctx15_h30
export KIAN_EVAL=bench_data/kian_orig_ctx15_h30
KIAN_ORIG_CSV=${KIAN_ORIG_CSV:-$HOME/scratch/kian_project/SPY_options_1y_PRICED.csv}
KIAN_SPOT_CSV=${KIAN_SPOT_CSV:-$HOME/scratch/kian_project/SPY_options_1y_calls_puts_PRICED.csv}
REG="--steps 3000 --log_every 25 --dropout 0.1 --d 64 --n_layers 2"
SHORT="--steps 3000 --log_every 25"
python -c 'import jax; d=jax.devices(); print(d); assert d[0].platform=="gpu"' || { echo "no GPU visible to JAX, stopping"; exit 1; }
[ -f "$KIAN_ORIG_CSV" ] || { echo "Kian's original CSV not found at $KIAN_ORIG_CSV (set KIAN_ORIG_CSV=...)"; exit 1; }

if [ ! -f $DATA/config.json ]; then
  python -m bench.real export --raw $RAW --out $DATA --train_end 2024-11-25 --val_end 2025-11-25 --eval_stride 1 \
         --ctx_len 15 --horizon 30 || exit 1
fi
if [ ! -f $KIAN_EVAL/rows.csv.gz ]; then
  python -m bench.kian_eval build-original --kian_csv "$KIAN_ORIG_CSV" --spot_csv "$KIAN_SPOT_CSV" --raw $RAW \
         --export $DATA --out $KIAN_EVAL || { echo "build failed: if the price history ends too early, run"
         echo "  python -m bench.real download --tickers SPY --start 2016-11-28 --out $RAW   (login node), then rerun"; exit 1; }
fi

M="kian_rnade rnade pure_diffusion bsm bootstrap garch ar_token ar_diffusion gan sde_gan"
python -m bench.archive start --tag $RUN_TAG --data $DATA --models "$M" --reset
for m in $M; do
  case $m in
    ar_diffusion|ar_token) args=$REG ;;
    pure_diffusion) args=$SHORT ;;
    *) args="" ;;
  esac
  echo; echo "=================== $(date '+%F %T')  $m"
  N_PATHS=8192 bash scripts/run_model.sh $m $DATA $args || echo "!! $m failed"
done
for s in 1 2; do
  for m in kian_rnade rnade; do
    echo; echo "=================== $(date '+%F %T')  $m seed $s"
    SEED=$s N_PATHS=8192 bash scripts/run_model.sh $m $DATA || echo "!! $m seed $s failed"
  done
done
bash scripts/report.sh $DATA
A=archive/$RUN_TAG/$(basename $DATA)
mkdir -p $A
python -m bench.kian_eval table --eval $KIAN_EVAL --results "results/$(basename $DATA)/kian/*.json" | tee $A/kian_eval_table.md
python -m bench.kian_eval latex --eval $KIAN_EVAL --results "results/$(basename $DATA)/kian/*.json" | tee $A/paper_table_original.tex
echo "round 5 done: archive/$RUN_TAG/"
