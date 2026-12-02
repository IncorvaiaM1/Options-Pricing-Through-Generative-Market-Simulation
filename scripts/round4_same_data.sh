#!/bin/bash
# Round 4: every model on exactly the same data, Kian's RNADE included. Archive: full5.
#   data:   bench_data/real/spy_ctx15 (SPY, Kian's split, his 15-day context), built by the full4 ablation
#   quotes: bench_data/market/massive_spy_ctx15 (same 233 test days, same filters)
#   models: Kian's exact RNADE (kian_rnade) + every harness model, then 2 extra seeds of the two RNADEs
# Everything is scored the same way: backtest, market IV error by moneyness, and R^2 (python -m bench.r2).
#
#   nohup bash scripts/round4_same_data.sh > logs/round4.out 2>&1 &
# Roughly 1.5 to 2 h on one H100. One GPU job at a time.
set -u
cd "$(dirname "$0")/.."
export RUN_TAG=${RUN_TAG:-full5} XLA_PYTHON_CLIENT_PREALLOCATE=false
DATA=bench_data/real/spy_ctx15
MKT=bench_data/market/massive_spy_ctx15
REG="--steps 3000 --log_every 25 --dropout 0.1 --d 64 --n_layers 2"
SHORT="--steps 3000 --log_every 25"
[ -f $DATA/config.json ] && [ -f $MKT/config.json ] || { echo "missing $DATA or $MKT (run the full4 export/build first)"; exit 1; }
python -c 'import jax; d=jax.devices(); print(d); assert d[0].platform=="gpu"' || { echo "no GPU visible to JAX, stopping"; exit 1; }

M="kian_rnade rnade pure_diffusion bsm bootstrap garch ar_token ar_diffusion gan sde_gan path_flow_t"
python -m bench.archive start --tag $RUN_TAG --data $DATA --models "$M" --reset
for m in $M; do
  case $m in
    ar_diffusion|ar_token) args=$REG ;;
    pure_diffusion|path_flow_t) args=$SHORT ;;
    *) args="" ;;
  esac
  echo; echo "=================== $(date '+%F %T')  $m"
  MARKET=$MKT N_PATHS=8192 bash scripts/run_model.sh $m $DATA $args || echo "!! $m failed"
done
for s in 1 2; do
  for m in kian_rnade rnade; do
    echo; echo "=================== $(date '+%F %T')  $m seed $s"
    SEED=$s MARKET=$MKT N_PATHS=8192 bash scripts/run_model.sh $m $DATA || echo "!! $m seed $s failed"
  done
done
bash scripts/report.sh $DATA
python -m bench.r2 archive/$RUN_TAG/$(basename $DATA) | tee archive/$RUN_TAG/$(basename $DATA)/r2_table.md
echo "round 4 done: archive/$RUN_TAG/"
