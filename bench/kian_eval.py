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

Original setup (his first notebook, SPY_options_1y_PRICED.csv): 119k calls, 10 to 30 trading days, priced with the
model's raw paths (real-world drift, no risk-neutral rescaling), discounted at 4%. Needs a 30-day-horizon export:
  python -m bench.kian_eval build-original --export bench_data/real/spy_ctx15_h30 --out bench_data/kian_orig_ctx15_h30
then score as above and use `latex --pricing P` (the default for this folder).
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


def build_original(a):
    """Kian's original evaluation: his calls-only CSV (10 to 30 trading days), contexts rebuilt from the harness price
    history for every observation date (so no date is dropped for lack of a realized future)."""
    d = pd.read_csv(os.path.expanduser(a.kian_csv))
    cfg = json.load(open(os.path.join(a.export, "config.json")))
    L, H = cfg["ctx_len"], cfg["horizon"]
    if d["Trading Days Remaining"].max() > H:
        raise SystemExit(f"rows go to {d['Trading Days Remaining'].max()} trading days but {a.export} forecasts {H}; "
                         f"export with --horizon {d['Trading Days Remaining'].max()}")
    px = pd.read_csv(os.path.join(os.path.expanduser(a.raw), "prices.csv"), index_col="Date", parse_dates=True).sort_index()
    s = px[px.columns[0]].dropna()
    lr = np.clip(np.log(s).diff().dropna(), -0.7, 0.7)
    dates = sorted(d["Observation Date"].unique())
    last = lr.index[-1].strftime("%Y-%m-%d")
    if dates[-1] > last:
        raise SystemExit(f"price history ends {last}, options go to {dates[-1]}: re-download prices (bench.real download)")
    ctx, rv = [], {}
    for dt in dates:
        h = lr.loc[:dt]
        if h.index[-1].strftime("%Y-%m-%d") != dt:
            raise SystemExit(f"no price on {dt}")
        ctx.append(h.values[-L:]); rv[dt] = float(np.sqrt(np.mean(h.values[-20:] ** 2) * 252))
    # spot: unadjusted close (strikes are unadjusted). From the fixed notebook's CSV where it has the date, otherwise
    # the adjusted close scaled by the nearest known unadjusted / adjusted ratio
    spot = {}
    if a.spot_csv and os.path.exists(os.path.expanduser(a.spot_csv)):
        f = pd.read_csv(os.path.expanduser(a.spot_csv)).groupby("Observation Date")["Spot"].first()
        known = {dt: float(v) for dt, v in f.items()}
        ratios = {dt: known[dt] / float(s.loc[dt]) for dt in known if pd.Timestamp(dt) in s.index}
        rk = sorted(ratios)
        for dt in dates:
            if dt in known:
                spot[dt] = known[dt]
            else:
                near = min(rk, key=lambda x: abs(pd.Timestamp(x) - pd.Timestamp(dt)))
                spot[dt] = float(s.loc[dt]) * ratios[near]
    else:
        print("!! no --spot_csv: using the adjusted close as spot (slightly off for strikes, which are unadjusted)")
        spot = {dt: float(s.loc[dt]) for dt in dates}
    d["Type"] = "call"
    d["Spot"] = d["Observation Date"].map(spot)
    d["Realized Vol"] = d["Observation Date"].map(rv)
    d["ctx_row"] = d["Observation Date"].map({dt: j for j, dt in enumerate(dates)})
    os.makedirs(a.out, exist_ok=True)
    np.save(os.path.join(a.out, "eval_ctx.npy"), np.array(ctx, dtype=np.float32))
    for fn in ("train.npy", "val.npy"):
        shutil.copy(os.path.join(a.export, fn), os.path.join(a.out, fn))
    c2 = dict(cfg, n_eval=len(dates), kian_csv=os.path.abspath(os.path.expanduser(a.kian_csv)), export=a.export,
              n_rows=int(len(d)), mode="original")
    json.dump(c2, open(os.path.join(a.out, "config.json"), "w"), indent=1)
    d.to_csv(os.path.join(a.out, "rows.csv.gz"), index=False)
    print(f"{a.out}: {len(dates)} days ({dates[0]} .. {dates[-1]}), {len(d):,} calls, "
          f"{d['Trading Days Remaining'].min()} to {d['Trading Days Remaining'].max()} trading days")


def metrics(y, f):
    ok = np.isfinite(y) & np.isfinite(f)
    y, f = y[ok], f[ok]
    if len(y) == 0:
        return dict(r2=None, mae=None, n=0)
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


def price_rows(d, smp):
    """Risk-neutral (Q) and raw-path (P) prices of every row of d from samples [E, N, H] of daily log returns."""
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
    return pq, pp


def score(a):
    d = pd.read_csv(os.path.join(a.eval, "rows.csv.gz"))
    smp = np.load(a.samples).astype(np.float64)
    d["model_Q"], d["model_P"] = price_rows(d, smp)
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
    cols = {"Market price itself": "market"}
    if "Model Q Price" in d:
        cols["Kian's RNADE (his notebook), risk-neutral"] = "Model Q Price"
        cols["Kian's RNADE (his notebook), real-world"] = "Model P Price"
    if "Generated Price" in d:  # his original notebook: real-world paths, calls only
        cols["Kian's RNADE (his notebook), real-world"] = "Generated Price"
    cols.update({"Black-Scholes at 20-day realized vol": "bsm", "Intrinsic value only (no model)": "intrinsic"})
    out = report(d, cols)
    out["_mean_payoff"] = float(d["Real Price"].mean())
    out["_mean_market"] = float(d["Market Price"].mean())
    return out


def table(a):
    rows = []
    for name, m in references(a.eval).items():
        if not name.startswith("_"):
            rows.append((name, m))
    for f in sorted(glob.glob(a.results)):
        r = json.load(open(f))
        rows.append((f"{r['label']}, risk-neutral", r["Q"]))
        if a.real_world or json.load(open(os.path.join(a.eval, "config.json"))).get("mode") == "original":
            rows.append((f"{r['label']}, real-world", r["P"]))
    rows.sort(key=lambda t: t[1]["all"]["mae"])
    n = rows[-1][1]["all"]["n"]
    g = lambda m, k, f: "--" if m[k] is None else f.format(m[k])
    print(f"Kian's evaluation: {n:,} SPY options, price vs market\n")
    print("| model | R^2 all | MAE $ all | R^2 calls | MAE $ calls | R^2 puts | MAE $ puts |\n|---|---|---|---|---|---|---|")
    for name, m in rows:
        print(f"| {name} | {g(m['all'], 'r2', '{:.4f}')} | {g(m['all'], 'mae', '{:.2f}')} | {g(m['calls'], 'r2', '{:.4f}')} | "
              f"{g(m['calls'], 'mae', '{:.2f}')} | {g(m['puts'], 'r2', '{:.4f}')} | {g(m['puts'], 'mae', '{:.2f}')} |")
    pr = [(nm, m["payoff"]) for nm, m in rows if "payoff" in m]
    if pr:
        pr.sort(key=lambda t: t[1]["all"]["mae"])
        print("\nSame options, price vs what each option actually paid at expiry (discounted at r)\n")
        print("| model | R^2 | MAE $ | MAE $ calls | MAE $ puts | mean (price - payoff) $ | closer to payoff than market |\n|---|---|---|---|---|---|---|")
        for nm, v in pr:
            print(f"| {nm} | {g(v['all'], 'r2', '{:.4f}')} | {g(v['all'], 'mae', '{:.2f}')} | {g(v['calls'], 'mae', '{:.2f}')} | "
                  f"{g(v['puts'], 'mae', '{:.2f}')} | "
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
    """The paper table: model vs market, model vs realized payoff (with the market's own row), plus implied-vol error."""
    from bench.r2 import score as iv_score
    ecfg = json.load(open(os.path.join(a.eval, "config.json")))
    original = ecfg.get("mode") == "original"
    P = a.pricing or ("P" if original else "Q")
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
    mp = ref["_mean_payoff"]
    n = ref["Market price itself"]["all"]["n"]
    nfmt = f"{n:,}".replace(",", "{,}")
    iv = bool(ivres)
    if original:
        what = (rf"Dollar prices of {nfmt} traded SPY calls with 10 to 30 trading days to expiry (all strikes), the option "
                r"set of Kian's original notebook, ")
    else:
        what = rf"Dollar prices of {nfmt} traded SPY calls and puts (10 to 20 trading days to expiry, all strikes), "
    how = ((r"priced as in that notebook, " if original else r"priced ") + r"with each model's simulated paths as they are (real-world drift, no risk-neutral adjustment), "
           r"discounted at $r=4\%$" if P == "P" else
           r"priced risk-neutrally (paths rescaled to the forward, $r=4\%$, $q=1.2\%$)")
    L = [r"\begin{table*}[t]",
         r"\caption{Every model on the same SPY data (test year Nov 2025 to Oct 2026, identical 15-day contexts). " + what + how +
         r", compared with the market price and with what each option actually paid at expiry, discounted at $r$. "
         rf"Avg price: mean price per option (the options paid \${mp:.2f} on average). Bias: mean (price $-$ payoff)."
         + (r" Implied vol: mean absolute error and $R^2$ vs the market on out-of-the-money quotes." if iv else "")
         + r" Ranges are over three seeds.}",
         r"\label{tab:same-data" + ("-original" if original else "") + ("-rn" if original and P == "Q" else "") + "}",
         r"\vskip 0.1in", r"\begin{center}\begin{small}", r"\resizebox{\textwidth}{!}{%",
         r"\begin{tabular}{@{}lcc c cccc" + (" c cc" if iv else "") + "@{}}", r"\toprule",
         r"& \multicolumn{2}{c}{\textbf{vs market price}} & & \multicolumn{4}{c}{\textbf{vs realized payoff}}"
         + (r" & & \multicolumn{2}{c}{\textbf{Implied vol vs market}}" if iv else "") + r"\\",
         r"\cmidrule{2-3}\cmidrule{5-8}" + (r"\cmidrule{10-11}" if iv else ""),
         r"\textbf{Model} & \textbf{$R^2$} & \textbf{MAE (\$)} & & \textbf{Avg price (\$)} & \textbf{$R^2$} & "
         r"\textbf{MAE (\$)} & \textbf{Bias (\$)}" + (r" & & \textbf{$|$err$|$ (vol pts)} & \textbf{$R^2$}" if iv else "") + r"\\",
         r"\midrule"]
    tail = r" & & -- & --" if iv else ""
    sg = lambda v: _rng([v], "{:+.2f}").replace("$-$", "$-").replace("+", "$+") + "$" if v is not None else "--"

    def sgr(vals):
        lo, hi = min(vals), max(vals)
        a_, b_ = sg(lo), sg(hi)
        return a_ if a_ == b_ else f"{a_} to {b_}"

    L.append(rf"Realized payoff (what the options paid) & -- & -- & & {mp:.2f} & -- & -- & --{tail}\\")
    m = ref["Market price itself"]["payoff"]
    L.append(rf"Market price & -- & -- & & {mp + m['bias']:.2f} & {m['all']['r2']:.3f} & {m['all']['mae']:.2f} & {sg(m['bias'])}{tail}\\")
    L.append(r"\midrule")

    def row(name, ms, ivs=()):
        c = [_rng([x["all"]["r2"] for x in ms], "{:.3f}"), _rng([x["all"]["mae"] for x in ms], "{:.2f}"),
             _rng([mp + x["payoff"]["bias"] for x in ms], "{:.2f}"), _rng([x["payoff"]["all"]["r2"] for x in ms], "{:.3f}"),
             _rng([x["payoff"]["all"]["mae"] for x in ms], "{:.2f}"), sgr([x["payoff"]["bias"] for x in ms])]
        ivc = ""
        if iv:
            ivc = " & & " + (_rng([x["iv_mae"] for x in ivs], "{:.2f}") if ivs else "--") + " & " + \
                  (_rng([x["iv_r2"] for x in ivs], "{:.2f}") if ivs else "--")
        return f"{name} & {c[0]} & {c[1]} & & {c[2]} & {c[3]} & {c[4]} & {c[5]}{ivc}\\\\"

    kname = "Kian's RNADE (his notebook), " + ("real-world" if P == "P" else "risk-neutral")
    for key, name in PAPER_NAMES:
        if key not in kres:
            continue
        rs = kres[key]
        seeds = f" ({len(rs)} seeds)" if len(rs) > 1 else ""
        L.append(row(name + seeds, [r[P] for r in rs], ivres.get(key, [])))
        if key == "a3k_kian_rnade" and kname in ref:
            L.append(row(r"\quad same model, original notebook run", [ref[kname]]))
    L.append(row("Intrinsic value only (no model)", [ref["Intrinsic value only (no model)"]]))
    L += [r"\bottomrule", r"\end{tabular}}", r"\end{small}\end{center}", r"\vskip -0.1in", r"\end{table*}"]
    print("\n".join(L))


def full_stats(pred, target):
    """Kian's notebook metrics (cell 15), one comparison."""
    ok = np.isfinite(pred) & np.isfinite(target)
    p, t = pred[ok], target[ok]
    e = p - t; ae = np.abs(e)
    tv = np.sum((t - t.mean()) ** 2)
    return {"N": int(len(e)), "Mean Prediction": float(p.mean()), "Mean Target": float(t.mean()), "Bias": float(e.mean()),
            "MAE": float(ae.mean()), "RMSE": float(np.sqrt(np.mean(e ** 2))), "Median Absolute Error": float(np.median(ae)),
            "95th Percentile Absolute Error": float(np.quantile(ae, 0.95)), "R²": float(1 - np.sum(e ** 2) / tv) if tv > 0 else float("nan")}


STAT_COLS = ["N", "Mean Prediction", "Mean Target", "Bias", "MAE", "RMSE", "Median Absolute Error",
             "95th Percentile Absolute Error", "R²"]


def dataset_summary(d):
    call = d["Type"] == "call"
    return {"Observations": f"{len(d):,}", "Contracts": f"{d['Contract Ticker'].nunique():,}",
            "Observation dates": f"{d['Observation Date'].nunique():,}",
            "Period": f"{d['Observation Date'].min()} to {d['Observation Date'].max()}",
            "Calls / puts": f"{int(call.sum()):,} / {int((~call).sum()):,}",
            "Trading days to expiry": f"{int(d['Trading Days Remaining'].min())} to {int(d['Trading Days Remaining'].max())}",
            "Strikes": f"{d['Strike'].min():.0f} to {d['Strike'].max():.0f} (SPY {d['Spot'].min():.0f} to {d['Spot'].max():.0f})",
            "Mean market price": f"${d['Market Price'].mean():.2f}",
            "Mean realized payoff (discounted)": f"${d['Real Price'].mean():.2f}",
            "Expired worthless": f"{(d['Actual Payoff'] == 0).mean():.1%}"}


def full_report(a):
    """Kian's full metric set (N, mean prediction / target, bias, MAE, RMSE, median and 95th-percentile absolute error,
    R^2) for every model vs the market, vs the realized payoff, and market vs payoff, plus a description of the data.
    Re-prices every row from the saved samples (a few minutes, CPU). Writes <out>/full_stats_<pricing>.{md,csv,tex}."""
    d = pd.read_csv(os.path.join(a.eval, "rows.csv.gz"))
    ecfg = json.load(open(os.path.join(a.eval, "config.json")))
    original = ecfg.get("mode") == "original"
    P = a.pricing or ("P" if original else "Q")
    mk, pay = d["Market Price"].to_numpy(float), d["Real Price"].to_numpy(float)
    tag = "also_" + os.path.basename(os.path.normpath(a.eval))
    names = dict(PAPER_NAMES)
    runs = {}
    for sp in sorted(glob.glob(os.path.join(a.runs, "*", tag, "samples.npy"))):
        mp = os.path.join(os.path.dirname(sp), "meta.json")
        lab = json.load(open(mp)).get("label") if os.path.exists(mp) else os.path.basename(os.path.dirname(os.path.dirname(sp)))
        base = lab[:-3] if lab[-3:-1] == "_s" else lab
        if base not in names:
            continue
        pq, pp = price_rows(d, np.load(sp).astype(np.float64))
        runs.setdefault(base, []).append((lab, pq if P == "Q" else pp))
        print(f"  priced {lab}", flush=True)
    # reference prices
    T = d["Calendar Days Remaining"].to_numpy() / 365
    S, K, sig = d["Spot"].to_numpy(), d["Strike"].to_numpy(), d["Realized Vol"].to_numpy()
    call = (d["Type"] == "call").to_numpy()
    sd = np.maximum(sig * np.sqrt(T), 1e-12)
    d1 = (np.log(S / K) + (R - Q + 0.5 * sig ** 2) * T) / sd; d2 = d1 - sd
    bsm = np.where(call, S * np.exp(-Q * T) * _ncdf(d1) - K * np.exp(-R * T) * _ncdf(d2),
                   K * np.exp(-R * T) * _ncdf(-d2) - S * np.exp(-Q * T) * _ncdf(-d1))
    intr = np.where(call, np.maximum(S - K * np.exp(-R * T), 0), np.maximum(K * np.exp(-R * T) - S, 0))
    kcol = "Generated Price" if "Generated Price" in d else ("Model Q Price" if P == "Q" else "Model P Price")

    rows = []  # (group, name, stats)
    rows.append(("payoff", "Market price", full_stats(mk, pay)))

    def add(name, price):
        rows.append(("market", name, full_stats(price, mk)))
        rows.append(("payoff", name, full_stats(price, pay)))

    for key, name in PAPER_NAMES:
        if key not in runs:
            continue
        for lab, price in runs[key]:
            sfx = lab[len(key):]
            add(name + (f" (seed {sfx[2:]})" if sfx else (" (seed 0)" if len(runs[key]) > 1 else "")), price)
        if key == "a3k_kian_rnade" and kcol in d and not (original and P == "Q"):
            add("Kian's RNADE, original notebook run", d[kcol].to_numpy(float))
    add("Black-Scholes at 20-day realized vol (closed form)", bsm)
    add("Intrinsic value only (no model)", intr)

    os.makedirs(a.out, exist_ok=True)
    stem = os.path.join(a.out, f"full_stats_{'original' if original else 'main'}_{P}")
    ds = dataset_summary(d)
    pricing = ("risk-neutral (paths rescaled to the forward, r = 4%, q = 1.2%)" if P == "Q" else
               "real-world (each model's raw simulated paths, no rescaling), discounted at r = 4%")
    # CSV
    pd.DataFrame([dict(comparison=("Model vs Market" if g == "market" else ("Market vs Payoff" if n == "Market price" else "Model vs Payoff")),
                       model=n, **st) for g, n, st in rows]).to_csv(stem + ".csv", index=False)
    # Markdown
    md = ["# Option pricing statistics, every model", "", "## Data", ""]
    md += [f"- **{k}:** {v}" for k, v in ds.items()]
    md += [f"- **Pricing:** {pricing}", f"- **Payoff:** what each option paid at expiry, discounted at r back to the observation date", ""]
    md += ["## How to read the columns", "",
           "- **Mean Prediction / Mean Target:** average price from the model (or market) and average of what it is compared against.",
           "- **Bias:** mean (prediction - target). Positive = priced too high on average.",
           "- **MAE / RMSE:** typical size of the error in dollars; RMSE weights large misses more.",
           "- **Median / 95th percentile absolute error:** the typical row, and the worst 5% of rows.",
           "- **R²:** share of the variation in the target the prices explain (1 = perfect, 0 = no better than the average). "
           "Against the market every sensible pricer scores above 0.98 because deep in-the-money options are mostly intrinsic value; "
           "against a single realized payoff even the market scores about 0.89.", ""]
    for title, g in (("Model vs Market", "market"), ("vs Realized Payoff", "payoff")):
        md += [f"## {title}", "", "| model | " + " | ".join(STAT_COLS) + " |", "|---|" + "---|" * len(STAT_COLS)]
        for gg, n, st in rows:
            if gg == g:
                md.append(f"| {n} | " + " | ".join(f"{st[c]:,}" if c == "N" else f"{st[c]:.4f}" for c in STAT_COLS) + " |")
        md.append("")
    open(stem + ".md", "w").write("\n".join(md))
    # LaTeX: data box + two tables, seeds averaged
    def tex_rows(g):
        agg = {}
        order = []
        for gg, n, st in rows:
            if gg != g:
                continue
            base = n.split(" (seed")[0]
            if base not in agg:
                agg[base] = []; order.append(base)
            agg[base].append(st)
        out = []
        for b in order:
            sts = agg[b]
            mean = {c: float(np.mean([x[c] for x in sts])) for c in STAT_COLS}
            nm = b + (f" ({len(sts)} seeds, mean)" if len(sts) > 1 else "")
            cells = [f"{int(mean['N']):,}".replace(",", "{,}")] + [_rng([mean[c]], "{:.2f}" if c != "R²" else "{:.3f}")
                                                                   for c in STAT_COLS[1:]]
            out.append(nm.replace("&", r"\&") + " & " + " & ".join(cells) + r"\\")
        return out
    hdr = (r"\textbf{Model} & \textbf{N} & \textbf{Mean pred.} & \textbf{Mean target} & \textbf{Bias} & \textbf{MAE} & "
           r"\textbf{RMSE} & \textbf{Median AE} & \textbf{95th pct AE} & \textbf{$R^2$}\\")
    lab = "orig" if original else "main"
    tex = [r"% data summary", r"\begin{table}[t]", r"\caption{Option data used for the price comparisons.}",
           rf"\label{{tab:data-{lab}}}", r"\vskip 0.1in", r"\begin{center}\begin{small}", r"\begin{tabular}{@{}ll@{}}", r"\toprule"]
    tex += [f"{k} & {str(v).replace('$', chr(92) + '$').replace('%', chr(92) + '%').replace(',', '{,}')}" + r"\\" for k, v in ds.items()]
    tex += [r"\bottomrule", r"\end{tabular}", r"\end{small}\end{center}", r"\vskip -0.1in", r"\end{table}", ""]
    for title, g, tl in (("vs the market price", "market", "market"), ("vs the realized payoff", "payoff", "payoff")):
        tex += [r"\begin{table*}[t]",
                rf"\caption{{Model prices {title} (dollars), {pricing.replace('%', chr(92) + '%')}. "
                r"Bias = mean (prediction $-$ target); AE = absolute error. Seeds averaged where a model has three.}",
                rf"\label{{tab:full-{lab}-{P}-{tl}}}", r"\vskip 0.1in", r"\begin{center}\begin{small}",
                r"\resizebox{\textwidth}{!}{%", r"\begin{tabular}{@{}lrrrrrrrrr@{}}", r"\toprule", hdr, r"\midrule"]
        tex += tex_rows(g)
        tex += [r"\bottomrule", r"\end{tabular}}", r"\end{small}\end{center}", r"\vskip -0.1in", r"\end{table*}", ""]
    open(stem + ".tex", "w").write("\n".join(tex))
    print("\n".join(md))
    print(f"\nwrote {stem}.md / .csv / .tex")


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
    fr = sub.add_parser("full", help="Kian's full metric set for every model (re-prices from samples)")
    fr.add_argument("--eval", required=True); fr.add_argument("--runs", required=True); fr.add_argument("--out", required=True)
    fr.add_argument("--pricing", choices=["Q", "P"])
    o = sub.add_parser("build-original", help="Kian's original calls-only, 10 to 30 day evaluation")
    o.add_argument("--kian_csv", default="~/scratch/kian_project/SPY_options_1y_PRICED.csv")
    o.add_argument("--spot_csv", default="~/scratch/kian_project/SPY_options_1y_calls_puts_PRICED.csv",
                   help="unadjusted spot per date (the fixed notebook's CSV has it)")
    o.add_argument("--raw", default="bench_data/real_raw/spy", help="folder with prices.csv")
    o.add_argument("--export", required=True); o.add_argument("--out", required=True)
    r = sub.add_parser("rescore")
    r.add_argument("--eval", required=True); r.add_argument("--runs", required=True, help="e.g. runs/spy_ctx15")
    r.add_argument("--out", required=True)
    x = sub.add_parser("latex", help="the paper table (table*), straight from the result files")
    x.add_argument("--eval", required=True); x.add_argument("--results", required=True)
    x.add_argument("--market", help='market results glob, for the implied-vol columns (e.g. "results/spy_ctx15/market/*.json")')
    x.add_argument("--pricing", choices=["Q", "P"], help="Q risk-neutral, P raw paths (default: P for build-original folders)")
    a = ap.parse_args(argv)
    {"build": build, "build-original": build_original, "score": score, "full": full_report, "table": table, "rescore": rescore,
     "latex": latex}[a.cmd](a)


if __name__ == "__main__":
    main()
