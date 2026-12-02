"""R^2 of model vs market, from archived market-comparison files (no rerun needed).

  python -m bench.r2 archive/full3/spy archive/full4/spy_ctx15 archive/full2/megacap_tech

For each model in <run>/results/market/*.json it reports, over every quote that has a finite IV for both:
  iv_r2     R^2 of model implied vol vs market implied vol (the informative one)
  price_r2  R^2 of model price vs market price, prices forward-normalized (price / forward), OTM options only
  price_mae mean |model - market| price as % of the forward
  kian_r2 / kian_mae_usd   Kian's notebook metric: R^2 and mean abs error of dollar call prices (puts turned into
                           in-the-money calls by put-call parity). Only in runs scored after this was added (full5 on).
Prices are rebuilt from the stored IVs with Black's formula, which is exact because the IVs were inverted from
those prices. Kian's notebook R^2 is on dollar prices including deep in-the-money calls, so it is not comparable.
"""
import glob, json, math, os, sys
import numpy as np


def _ncdf(x):
    return 0.5 * (1 + np.vectorize(math.erf)(x / math.sqrt(2)))


def black(x, T, iv):
    """Forward-normalized OTM price: call if x>=0 (K>=F), put otherwise."""
    k = np.exp(x); s = iv * math.sqrt(T)
    d1 = (-x + 0.5 * s * s) / s; d2 = d1 - s
    call = _ncdf(d1) - k * _ncdf(d2)
    put = k * _ncdf(-d2) - _ncdf(-d1)
    return np.where(x >= 0, call, put)


def r2(y, f):
    return 1 - np.sum((y - f) ** 2) / np.sum((y - y.mean()) ** 2)


def score(path):
    d = json.load(open(path))
    ivm, ivq, pm, pq = [], [], [], []
    for t in d["tickers"].values():
        x = np.array(t["log_moneyness"], float); T = t["trading_days"] / 252
        a = np.array(t["iv_market"], float); b = np.array(t["iv_model_Q"], float)
        ok = np.isfinite(a) & np.isfinite(b) & (a > 0) & (b > 0)
        if not ok.any():
            continue
        ivm.append(a[ok]); ivq.append(b[ok])
        pm.append(black(x[ok], T, a[ok])); pq.append(black(x[ok], T, b[ok]))
    if not ivm:
        return None
    ivm, ivq, pm, pq = map(np.concatenate, (ivm, ivq, pm, pq))
    return dict(label=d["label"], n=len(ivm), kian_r2=d.get("kian_price_r2_usd"), kian_mae=d.get("kian_price_mae_usd"), iv_r2=r2(ivm, ivq), price_r2=r2(pm, pq),
                price_mae_pct=100 * np.mean(np.abs(pm - pq)), iv_mae=100 * np.mean(np.abs(ivm - ivq)))


def fmt(v, d):
    return "n/a" if v is None else f"{v:.{d}f}"


def main(argv=None):
    runs = (argv or sys.argv[1:]) or sorted(glob.glob("archive/*/*"))
    for run in runs:
        files = sorted(glob.glob(os.path.join(run, "results", "market", "*.json")))
        if not files:
            continue
        rows = [r for r in map(score, files) if r]
        rows.sort(key=lambda r: -r["iv_r2"])
        print(f"\n## {run}\n| model | IV R^2 | price R^2 | price MAE (% fwd) | |IV err| (vol pts) | Kian R^2 ($ calls) | Kian MAE ($) | quotes |\n|---|---|---|---|---|---|---|---|")
        for r in rows:
            print(f"| {r['label']} | {r['iv_r2']:.3f} | {r['price_r2']:.3f} | {r['price_mae_pct']:.3f} | {r['iv_mae']:.2f} | {fmt(r['kian_r2'], 3)} | {fmt(r['kian_mae'], 2)} | {r['n']} |")


if __name__ == "__main__":
    main()
