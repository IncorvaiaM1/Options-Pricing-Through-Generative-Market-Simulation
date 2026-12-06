"""A3k: Kian's RNADE, reproduced inside the harness so it sees exactly the same data as every other model.

Same model and training as Kian's notebook (geo&GenDL/kian/kian_project, cells 7, 9 and 11):
  * RNADE with H=16 hidden units, K=3 mixture components, min sigma 0.05 (the same RNADE class as A3)
  * inputs are daily % changes (100 * (S_t / S_{t-1} - 1)), not scaled log returns
  * windows are context + 30 forecast days (his forecast_length=30); we only use the first `horizon` (20) days
  * full-batch Adam, lr 1e-3, on all training windows every epoch; validation loss on all validation windows
  * early stopping: patience 100 epochs without a val improvement bigger than 1e-2, max 30,000 epochs,
    best-validation weights kept
What comes from the harness instead of his notebook: the price history, the train / val / test split, the context
length (whatever the export uses; spy_ctx15 has his 15 days), the evaluation contexts and the option quotes.

The export only stores (L + 20)-day windows. With one ticker and train_stride 1 those windows overlap by one day, so
the daily series is rebuilt from them and re-cut into (L + 30)-day windows. If that is not possible (several tickers
or a stride > 1) it falls back to (L + 20)-day windows and says so.

  python -m starters.a3k_kian_rnade --data bench_data/real/spy_ctx15 --out runs/spy_ctx15/kian_rnade
"""
import os as _os
import sys as _sys

if __package__ in (None, ""):
    _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

import argparse
import json
import os
import time

import numpy as np
import torch

from starters.a3_rnade import RNADE


def to_pct(r):
    return 100.0 * np.expm1(r)


def from_pct(p):
    return np.log1p(p / 100.0)


def rebuild(win, D):
    """Overlapping stride-1 windows [N, W] -> windows of length D, or None if they are not one contiguous series."""
    if win.shape[0] < 2 or not np.allclose(win[1:, :-1], win[:-1, 1:], atol=1e-6):
        return None
    series = np.concatenate([win[0], win[1:, -1]])
    if len(series) < D:
        return None
    return np.lib.stride_tricks.sliding_window_view(series, D).copy()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--hidden", type=int, default=16)
    ap.add_argument("--K", type=int, default=3)
    ap.add_argument("--forecast", type=int, default=30, help="Kian's forecast_length")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--patience", type=int, default=100)
    ap.add_argument("--min_delta", type=float, default=1e-2)
    ap.add_argument("--max_epochs", type=int, default=30000)
    ap.add_argument("--n_paths", type=int, default=8192)
    ap.add_argument("--chunk", type=int, default=65536)
    ap.add_argument("--log_every", type=int, default=25)
    ap.add_argument("--also_eval", nargs="*", default=[])
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = json.load(open(os.path.join(args.data, "config.json")))
    L, H = cfg["ctx_len"], cfg["horizon"]
    tr = np.load(os.path.join(args.data, "train.npy")).astype(np.float64)
    va = np.load(os.path.join(args.data, "val.npy")).astype(np.float64)
    D = L + max(args.forecast, H)
    tr2, va2 = rebuild(tr, D), rebuild(va, D)
    if tr2 is None or va2 is None:
        print(f"!! could not rebuild the daily series; training on {L}+{H}-day windows instead of {L}+{args.forecast}")
        D, tr2, va2 = L + H, tr, va
    train = torch.tensor(to_pct(tr2), dtype=torch.float32, device=dev)
    val = torch.tensor(to_pct(va2), dtype=torch.float32, device=dev)
    model = RNADE(D, args.hidden, args.K).to(dev)
    n_params = int(sum(p.numel() for p in model.parameters()))
    print(f"A3k Kian RNADE on {dev}: {n_params:,} params, D={D} (context {L} + forecast {D - L}), "
          f"train {tuple(train.shape)}, val {tuple(val.shape)}", flush=True)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    best, best_state, best_ep, ref, stale = float("inf"), None, 0, float("inf"), 0
    t0 = time.time()
    for ep in range(args.max_epochs):
        model.train()
        loss = -model.log_density(train).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            vl = -model.log_density(val).mean().item()
        if vl < best:
            best, best_ep = vl, ep + 1
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if ref - vl > args.min_delta:
            ref, stale = vl, 0
        else:
            stale += 1
        if ep % args.log_every == 0:  # bench.archive parses "step N key val"
            print(f"step {ep + 1:6d}  train NLL {loss.item():.4f}  val NLL {vl:.4f}  {time.time() - t0:.0f}s", flush=True)
        if stale >= args.patience:
            print(f"converged at epoch {ep + 1}: val NLL {vl:.4f}", flush=True)
            break
    model.load_state_dict(best_state)
    print(f"keeping epoch {best_ep} (best val NLL {best:.4f})", flush=True)
    train_s = time.time() - t0
    meta = dict(label="a3k_kian_rnade", n_params=n_params, D=D, ctx_len=L, forecast=D - L, kept_epoch=best_ep,
                best_val_nll=best, train_seconds=train_s)

    def gen(ctx_path):
        c = torch.tensor(to_pct(np.load(ctx_path).astype(np.float64)), dtype=torch.float32, device=dev)
        rep = c.repeat_interleave(args.n_paths, 0)
        o = [model.sample_given_prefix(rep[i:i + args.chunk], D).cpu().numpy() for i in range(0, rep.shape[0], args.chunk)]
        f = np.concatenate(o)[:, :H].astype(np.float64)
        f = np.maximum(f, -99.0)  # a % change below -100 would be a negative price
        return from_pct(f).reshape(c.shape[0], args.n_paths, H)

    def save(out, f):
        os.makedirs(out, exist_ok=True)
        np.save(os.path.join(out, "samples.npy"), f.astype(np.float32))
        json.dump(meta, open(os.path.join(out, "meta.json"), "w"), indent=1)
        print(f"wrote {out}/samples.npy {f.shape}")

    if dev == "cuda":
        torch.cuda.synchronize()
    t0 = time.time()
    main = gen(os.path.join(args.data, "eval_ctx.npy"))
    if dev == "cuda":
        torch.cuda.synchronize()
    meta["gen_seconds"] = time.time() - t0  # main test set only, same as the other models
    save(args.out, main)
    t0 = time.time()
    for d in args.also_eval:
        save(os.path.join(args.out, "also_" + os.path.basename(os.path.normpath(d))), gen(os.path.join(d, "eval_ctx.npy")))
    print(f"generated main set in {meta['gen_seconds']:.2f}s, extra sets in {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
