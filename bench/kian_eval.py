"""Score every harness model with Kian's evaluation: his option rows, his pricing, his R^2 and MAE.

Kian's extended notebook priced every traded SPY call and put with 10 to 30 trading days left on each test day
(SPY_options_1y_calls_puts_PRICED.csv, 269k rows). This module prices the SAME rows with any harness model's paths,
the same way his notebook does (OptPricer.price_chain):
  growth G to the row's trading day; T = calendar days / 365; r = 4%, q = 1.2%
  risk-neutral (Q):  G_q = G * e^{(r-q)T} / mean(G),  price = mean(payoff(S0 * G_q)) * e^{-rT}
  real-world  (P):   price = mean(payoff(S0 * G)) * e^{-rT}
and reports his metrics: R^2 and mean absolute error in dollars of model price vs market price (all rows, calls,
puts), and the same against what each option actually paid at expiry ("Real Price" in his CSV: the realized payoff
discounted at r), including how often the model is closer to the payoff than the market price was. Harness models forecast 20 trading days, so only rows with <= 20 trading days are used; Kian's own model, a
Black-Scholes baseline and intrinsic value are scored on exactly those rows for reference.

  # once: contexts for Kian's dates, taken from a harness export (same history, same context length)
  python -m bench.kian_eval build --kian_csv ~/scratch/kian_project/SPY_options_1y_calls_puts_PRICED.csv \
      --export bench_data/real/spy_ctx15 --out bench_data/kian_eval_ctx15
  # per model (scripts/run_model.sh does this when KIAN_EVAL is set): samples for those contexts, then
  python -m bench.kian_eval score --eval bench_data/kian_eval_ctx15 --samples runs/.../also_kian_eval_ctx15/samples.npy
  python -m bench.kian_eval table --eval bench_data/kian_eval_ctx15 --results "results/spy_ctx15/kian/*.json"
"""
import argparse
import glob
import json
import math
import os
import shutil

import numpy as np
import pandas as pd

R, Q = 0.04, 0.012


def build(a):
    d = pd.read_csv(os.path.expanduser(a.kian_csv))
    cfg = json.load(open(os.path.join(a.export, "config.json")))
    H = cfg["horizon"]
    meta = json.load(open(os.path.join(a.export, "eval_meta.json")))
    ctx = np.load(os.path.join(a.export, "eval_ctx.npy"))
    idx = {m["date"]: i for i, m in enumerate(meta)}
    d = d[(d["Trading Days Remaining"] <= H) & d["Observation Date"].isin(idx)].copy()
    dates = sorted(d["Observation Date"].unique())
    d["ctx_row"] = d["Observation Date"].map({dt: j for j, dt in enumerate(dates)})
    os.makedirs(a.out, exist_ok=True)
    np.save(os.path.join(a.out, "eval_ctx.npy"), ctx[[idx[dt] for dt in dates]])
    for f in ("train.npy", "val.npy"):  # some models (GARCH, AR export) read these from the eval folder
        shutil.copy(os.path.join(a.export, f), os.path.join(a.out, f))
    c2 = dict(cfg, n_eval=len(dates), kian_csv=os.path.abspath(os.path.expanduser(a.kian_csv)), export=a.export,
              n_rows=int(len(d)))
    json.dump(c2, open(os.path.join(a.out, "config.json"), "w"), indent=1)
    d.to_csv(os.path.join(a.out, "rows.csv.gz"), index=False)
    print(f"{a.out}: {len(dates)} test days ({dates[0]} .. {dates[-1]}), {len(d):,} rows with <= {H} trading days "
          f"({(d.Type == 'call').sum():,} calls, {(d.Type == 'put').sum():,} puts)")


def metrics(y, f):
    ok = np.isfinite(y) & np.isfinite(f)
    y, f = y[ok], f[ok]
    return dict(r2=float(1 - np.sum((y - f) ** 2) / np.sum((y - y.mean()) ** 2)), mae=float(np.mean(np.abs(y - f))),
                n=int(ok.sum()))


def report(d, cols):
    out = {}
    call = (d["Type"] == "call").to_numpy()
    mk, pay = d["Market Price"].to_numpy(float), d["Real Price"].to_numpy(float)
    for name, col in cols.items():
        f = d[col].to_numpy(float)
        out[name] = dict(all=metrics(mk, f), calls=metrics(mk[call], f[call]), puts=metrics(mk[~call], f[~call]))
        vp = dict(all=metrics(pay, f), calls=metrics(pay[call], f[call]), puts=metrics(pay[~call], f[~call]))
        ok = np.isfinite(f) & np.isfinite(pay)
        vp["closer_than_market"] = float(np.mean(np.abs(f - pay)[ok] < np.abs(mk - pay)[ok]))
        vp["bias"] = float(np.mean((f - pay)[ok]))  # > 0: priced above what the options paid on average
        out[name]["payoff"] = vp
    return out


def score(a):
    d = pd.read_csv(os.path.join(a.eval, "rows.csv.gz"))
    smp = np.load(a.samples).astype(np.float64)
    assert smp.shape[0] == d["ctx_row"].max() + 1, "samples were not generated for this eval folder"
    G_all = np.exp(np.cumsum(smp, -1))  # [E, N, H] growth to each day
    pq, pp = np.full(len(d), np.nan), np.full(len(d), np.nan)
    for e, g in d.groupby("ctx_row"):
        G = G_all[e][:, g["Trading Days Remaining"].to_numpy() - 1]          # [N, rows]
        T = g["Calendar Days Remaining"].to_numpy() / 365
        S0, K = g["Spot"].to_numpy(), g["Strike"].to_numpy()
        call = (g["Type"] == "call").to_numpy()
        disc = np.exp(-R * T)
        Gq = G * np.exp((R - Q) * T) / G.mean(0)
        pay = lambda S: np.where(call, np.maximum(S - K, 0), np.maximum(K - S, 0)).mean(0)
        pq[g.index] = pay(S0 * Gq) * disc
        pp[g.index] = pay(S0 * G) * disc
    d["model_Q"], d["model_P"] = pq, pp
    mp = os.path.join(os.path.dirname(a.samples), "meta.json")
    label = a.label or (json.load(open(mp)).get("label") if os.path.exists(mp) else os.path.basename(os.path.dirname(a.samples)))
    out = dict(label=label, eval=a.eval, **report(d, {"Q": "model_Q", "P": "model_P"}))
    os.makedirs(a.out, exist_ok=True)
    json.dump(out, open(os.path.join(a.out, f"{label}.json"), "w"), indent=1)
    print(f"[{label}] Kian eval, {out['Q']['all']['n']:,} rows: risk-neutral R^2 {out['Q']['all']['r2']:.4f}  "
          f"MAE ${out['Q']['all']['mae']:.2f}   (real-world R^2 {out['P']['all']['r2']:.4f}  MAE ${out['P']['all']['mae']:.2f})")


def _ncdf(x):
    return 0.5 * (1 + np.vectorize(math.erf)(x / math.sqrt(2)))


def references(ev):
    d = pd.read_csv(os.path.join(ev, "rows.csv.gz"))
    T = d["Calendar Days Remaining"].to_numpy() / 365
    S, K, sig = d["Spot"].to_numpy(), d["Strike"].to_numpy(), d["Realized Vol"].to_numpy()
    call = (d["Type"] == "call").to_numpy()
    s = sig * np.sqrt(T)
    d1 = (np.log(S / K) + (R - Q + 0.5 * sig ** 2) * T) / s; d2 = d1 - s
    c = S * np.exp(-Q * T) * _ncdf(d1) - K * np.exp(-R * T) * _ncdf(d2)
    p = K * np.exp(-R * T) * _ncdf(-d2) - S * np.exp(-Q * T) * _ncdf(-d1)
    d["bsm"] = np.where(call, c, p)
    d["intrinsic"] = np.where(call, np.maximum(S - K * np.exp(-R * T), 0), np.maximum(K * np.exp(-R * T) - S, 0))
    d["market"] = d["Market Price"]
    return report(d, {"Market price itself": "market",
                      "Kian's RNADE (his notebook), risk-neutral": "Model Q Price",
                      "Kian's RNADE (his notebook), real-world": "Model P Price",
                      "Black-Scholes at 20-day realized vol": "bsm", "Intrinsic value only (no model)": "intrinsic"})


def table(a):
    rows = []
    for name, m in references(a.eval).items():
        rows.append((name, m))
    for f in sorted(glob.glob(a.results)):
        r = json.load(open(f))
        rows.append((f"{r['label']}, risk-neutral", r["Q"]))
        if a.real_world:
            rows.append((f"{r['label']}, real-world", r["P"]))
    rows.sort(key=lambda t: t[1]["all"]["mae"])
    n = rows[-1][1]["all"]["n"]
    print(f"Kian's evaluation: {n:,} SPY options (<= 20 trading days), price vs market\n")
    print("| model | R^2 all | MAE $ all | R^2 calls | MAE $ calls | R^2 puts | MAE $ puts |\n|---|---|---|---|---|---|---|")
    for name, m in rows:
        print(f"| {name} | {m['all']['r2']:.4f} | {m['all']['mae']:.2f} | {m['calls']['r2']:.4f} | {m['calls']['mae']:.2f} | "
              f"{m['puts']['r2']:.4f} | {m['puts']['mae']:.2f} |")
    pr = [(nm, m["payoff"]) for nm, m in rows if "payoff" in m]
    if pr:
        pr.sort(key=lambda t: t[1]["all"]["mae"])
        print("\nSame options, price vs what each option actually paid at expiry (discounted at r)\n")
        print("| model | R^2 | MAE $ | MAE $ calls | MAE $ puts | mean (price - payoff) $ | closer to payoff than market |\n|---|---|---|---|---|---|---|")
        for nm, v in pr:
            print(f"| {nm} | {v['all']['r2']:.4f} | {v['all']['mae']:.2f} | {v['calls']['mae']:.2f} | {v['puts']['mae']:.2f} | "
                  f"{v['bias']:+.2f} | {v['closer_than_market']:.1%} |")


PAPER_NAMES = [("a3k_kian_rnade", "Kian's RNADE"), ("a3_rnade", "Our RNADE"), ("a6_pure_diffusion", "Pure diffusion"),
               ("ar_diffusion", "AR + diffusion"), ("baseline_garch", "GARCH"), ("ar_token256q_mean", "AR + tokens"),
               ("baseline_bsm", "Black-Scholes at realized vol"), ("baseline_bootstrap", "Bootstrap"),
               ("a5_sde_gan", "Neural SDE (GAN)"), ("a4_gan", "Conditional GAN")]


def _rng(vals, fmt):
    vals = [v for v in vals if v is not None and np.isfinite(v)]
    if not vals:
        return "--"
    lo, hi = min(vals), max(vals)
    a, b = fmt.format(lo), fmt.format(hi)
    s = a if a == b else f"{a}--{b}"
    return s.replace("-", "$-$", 1) if s.startswith("-") else s


def latex(a):
    """The paper table: model vs market, model vs realized payoff, market vs payoff, plus implied-vol error."""
    from bench.r2 import score as iv_score
    kres, ivres = {}, {}
    for f in glob.glob(a.results):
        r = json.load(open(f)); lab = r["label"]
        base = lab[:-3] if lab[-3:-1] == "_s" else lab
        kres.setdefault(base, []).append(r)
    if a.market:
        for f in glob.glob(a.market):
            r = iv_score(f)
            if r:
                lab = r["label"]; base = lab[:-3] if lab[-3:-1] == "_s" else lab
                ivres.setdefault(base, []).append(r)
    ref = references(a.eval)
    n = ref["Market price itself"]["all"]["n"]
    nfmt = f"{n:,}".replace(",", "{,}")
    L = []
    L.append(r"\begin{table*}[t]")
    L.append(r"\caption{Every model on the same SPY data (test year Nov 2025 to Oct 2026, identical 15-day contexts). "
             rf"Dollar prices of {nfmt} traded SPY calls and puts (10 to 20 trading days to expiry, all strikes), priced "
             r"risk-neutrally ($r=4\%$, $q=1.2\%$), compared with the market price and with what each option actually "
             r"paid at expiry, discounted at $r$. Bias: mean (price $-$ payoff). Implied vol: mean absolute error and "
             r"$R^2$ vs the market on out-of-the-money quotes. Ranges are over three seeds.}")
    L.append(r"\label{tab:same-data}")
    L.append(r"\vskip 0.1in")
    L.append(r"\begin{center}\begin{small}")
    L.append(r"\resizebox{\textwidth}{!}{%")
    L.append(r"\begin{tabular}{@{}lcc c ccc c cc@{}}")
    L.append(r"\toprule")
    L.append(r"& \multicolumn{2}{c}{\textbf{vs market price}} & & \multicolumn{3}{c}{\textbf{vs realized payoff}} & & "
             r"\multicolumn{2}{c}{\textbf{Implied vol vs market}}\\")
    L.append(r"\cmidrule{2-3}\cmidrule{5-7}\cmidrule{9-10}")
    L.append(r"\textbf{Model} & \textbf{$R^2$} & \textbf{MAE (\$)} & & \textbf{$R^2$} & \textbf{MAE (\$)} & "
             r"\textbf{Bias (\$)} & & \textbf{$|$err$|$ (vol pts)} & \textbf{$R^2$}\\")
    L.append(r"\midrule")
    m = ref["Market price itself"]["payoff"]
    L.append(rf"Market price & -- & -- & & {m['all']['r2']:.3f} & {m['all']['mae']:.2f} & {_rng([m['bias']], '{:+.2f}')} & & -- & --\\")
    L.append(r"\midrule")
    for key, name in PAPER_NAMES:
        if key not in kres:
            continue
        rs = kres[key]; ivs = ivres.get(key, [])
        seeds = f" ({len(rs)} seeds)" if len(rs) > 1 else ""
        cells = [_rng([r["Q"]["all"]["r2"] for r in rs], "{:.3f}"), _rng([r["Q"]["all"]["mae"] for r in rs], "{:.2f}"),
                 _rng([r["Q"]["payoff"]["all"]["r2"] for r in rs], "{:.3f}"),
                 _rng([r["Q"]["payoff"]["all"]["mae"] for r in rs], "{:.2f}"),
                 _rng([r["Q"]["payoff"]["bias"] for r in rs], "{:+.2f}"),
                 _rng([r["iv_mae"] for r in ivs], "{:.2f}"), _rng([r["iv_r2"] for r in ivs], "{:.2f}")]
        L.append(f"{name}{seeds} & {cells[0]} & {cells[1]} & & {cells[2]} & {cells[3]} & {cells[4]} & & {cells[5]} & {cells[6]}\\\\")
        if key == "a3k_kian_rnade":
            k = ref["Kian's RNADE (his notebook), risk-neutral"]
            L.append(rf"\quad same model, original notebook run & {k['all']['r2']:.3f} & {k['all']['mae']:.2f} & & "
                     rf"{k['payoff']['all']['r2']:.3f} & {k['payoff']['all']['mae']:.2f} & {_rng([k['payoff']['bias']], '{:+.2f}')} & & -- & --\\")
    i = ref["Intrinsic value only (no model)"]
    L.append(rf"Intrinsic value only (no model) & {i['all']['r2']:.3f} & {i['all']['mae']:.2f} & & {i['payoff']['all']['r2']:.3f} & "
             rf"{i['payoff']['all']['mae']:.2f} & {_rng([i['payoff']['bias']], '{:+.2f}')} & & -- & --\\")
    L.append(r"\bottomrule")
    L.append(r"\end{tabular}}")
    L.append(r"\end{small}\end{center}")
    L.append(r"\vskip -0.1in")
    L.append(r"\end{table*}")
    print("\n".join(L))


def rescore(a):
    """Re-score every saved sample set for this eval folder (no retraining), e.g. after adding a metric."""
    tag = "also_" + os.path.basename(os.path.normpath(a.eval))
    for sp in sorted(glob.glob(os.path.join(a.runs, "*", tag, "samples.npy"))):
        score(argparse.Namespace(eval=a.eval, samples=sp, label=None, out=a.out))


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--kian_csv", default="~/scratch/kian_project/SPY_options_1y_calls_puts_PRICED.csv")
    b.add_argument("--export", required=True); b.add_argument("--out", required=True)
    s = sub.add_parser("score")
    s.add_argument("--eval", required=True); s.add_argument("--samples", required=True)
    s.add_argument("--label"); s.add_argument("--out", default="results/kian")
    t = sub.add_parser("table")
    t.add_argument("--eval", required=True); t.add_argument("--results", required=True)
    t.add_argument("--real_world", action="store_true", help="also list each model's real-world (no rescaling) prices")
    r = sub.add_parser("rescore")
    r.add_argument("--eval", required=True); r.add_argument("--runs", required=True, help="e.g. runs/spy_ctx15")
    r.add_argument("--out", required=True)
    x = sub.add_parser("latex", help="the paper table (table*), straight from the result files")
    x.add_argument("--eval", required=True); x.add_argument("--results", required=True)
    x.add_argument("--market", help='market results glob, for the implied-vol columns (e.g. "results/spy_ctx15/market/*.json")')
    a = ap.parse_args(argv)
    {"build": build, "score": score, "table": table, "rescore": rescore, "latex": latex}[a.cmd](a)


if __name__ == "__main__":
    main()
