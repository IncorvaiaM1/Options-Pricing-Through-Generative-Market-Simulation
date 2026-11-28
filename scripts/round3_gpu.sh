#!/bin/bash
# Round 3, GPU side. One GPU job at a time (two JAX processes on one GPU both run out of memory). Archive: full3.
#   1) real megacap data: AR + diffusion and AR + tokens regularized (dropout 0.1, d 64, 2 layers, best checkpoint)
#   2) SPY: every model on Kian's SPY split, priced against Massive SPY options (data from round3_data.sh)
#   3) data-size sweep: AR + diffusion and AR + tokens at 20k / 50k / 200k training windows, 3 seeds each, same 128
#      evaluation contexts and truth (the smaller sets are subsamples of bench_data/A128)
# SPY runs as soon as its data is ready; if it isn't ready after step 1, the sweep goes first and SPY runs after.
#
#   nohup bash scripts/round3_gpu.sh > logs/round3_gpu.out 2>&1 &
# Roughly: 1) 35 min, 2) 1 to 1.5 h, 3) 2.5 h.
set -u
cd "$(dirname "$0")/.."
export RUN_TAG=${RUN_TAG:-full3}
REAL=bench_data/real/megacap_tech
SPY=bench_data/real/spy
SPYMKT=bench_data/market/massive_spy
REG="--steps 3000 --log_every 25 --dropout 0.1 --d 64 --n_layers 2"   # AR models on small real data
SHORT="--steps 3000 --log_every 25"                                    # other best-checkpoint models on real data
say() { echo; echo "=================== $(date '+%F %T')  $*"; }

stage_real() {
  say "1) regularized AR models on $REAL"
  python -m bench.archive start --tag $RUN_TAG --data $REAL --models "ar_diffusion ar_token"
  for m in ar_diffusion ar_token; do
    MARKET=bench_data/market/massive_megacap_tech N_PATHS=8192 bash scripts/run_model.sh $m $REAL $REG || echo "!! $m failed"
  done
  bash scripts/report.sh $REAL
}

stage_spy() {
  say "2) every model on SPY (Kian's split) against Massive SPY options"
  local M="bsm bootstrap garch ar_diffusion ar_token rnade gan sde_gan pure_diffusion path_flow_t"
  python -m bench.archive start --tag $RUN_TAG --data $SPY --models "$M"
  for m in $M; do
    case $m in
      ar_diffusion|ar_token) args=$REG ;;
      pure_diffusion|path_flow_t) args=$SHORT ;;
      *) args="" ;;
    esac
    MARKET=$SPYMKT N_PATHS=8192 bash scripts/run_model.sh $m $SPY $args || echo "!! $m failed"
  done
  bash scripts/report.sh $SPY
}

stage_sweep() {
  say "3) data-size sweep"
  [ -f bench_data/A128_n20k/config.json ] || python scripts/subsample_train.py --src bench_data/A128 --out bench_data/A128_n20k --n_train 20000
  [ -f bench_data/A128_n50k/config.json ] || python scripts/subsample_train.py --src bench_data/A128 --out bench_data/A128_n50k --n_train 50000
  for D in bench_data/A128_n20k bench_data/A128_n50k bench_data/A128; do
    say "   sweep on $D"
    python -m bench.archive start --tag $RUN_TAG --data $D --models "ar_diffusion ar_token"
    for s in 0 1 2; do
      for m in ar_diffusion ar_token; do
        if [ $s = 0 ]; then
          N_PATHS=16384 bash scripts/run_model.sh $m $D || echo "!! $m on $D failed"
        else
          SEED=$s N_PATHS=16384 bash scripts/run_model.sh $m $D || echo "!! $m seed $s on $D failed"
        fi
      done
    done
    bash scripts/report.sh $D
  done
}

spy_ready() { [ -f $SPYMKT/config.json ] && [ -f $SPY/config.json ]; }

stage_real
if spy_ready; then
  stage_spy
  stage_sweep
else
  say "SPY data not ready yet; running the sweep first"
  stage_sweep
  for i in $(seq 1 180); do spy_ready && break; sleep 60; done
  if spy_ready; then stage_spy; else say "!! SPY data never appeared (check logs/round3_data.out); skipped SPY"; fi
fi
say "round 3 done: archive/$RUN_TAG/"
