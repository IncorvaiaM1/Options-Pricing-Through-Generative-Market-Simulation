"""Figures for the one-pager: every model on the same SPY data (archive/full5/spy_ctx15).
  python docs/onepager/make_figs.py
"""
import glob, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
A = os.path.join(ROOT, "archive", "full5", "spy_ctx15", "results")
OUT = os.path.dirname(os.path.abspath(__file__))
INK, INK2, GRID = "#191919", "#666666", "#e4e4e4"
BLUE, ORANGE, AQUA, YELLOW, GRAY = "#257de0", "#f47230", "#00b894", "#f2a600", "#8c8c8c"
plt.rcParams.update({"font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "font.family": "DejaVu Sans"})

NAMES = {"a3k_kian_rnade": "Kian's RNADE", "a3_rnade": "Our RNADE", "a6_pure_diffusion": "Pure diffusion",
         "ar_diffusion": "AR + diffusion", "baseline_garch": "GARCH", "ar_token256q_mean": "AR + tokens",
         "baseline_bsm": "Black-Scholes", "baseline_bootstrap": "Bootstrap", "a5_sde_gan": "Neural SDE (GAN)",
         "a4_gan": "Conditional GAN"}


def load(kind):
    out = {}
    for f in glob.glob(os.path.join(A, kind, "*.json")):
        d = json.load(open(f)); lab = d["label"]
        base = lab.rsplit("_s", 1)[0] if lab[-3:-1] == "_s" else lab
        out.setdefault(base, []).append(d)
    return out


kian, mkt = load("kian"), load("market")
fig, ax = plt.subplots(1, 3, figsize=(7.3, 3.0), gridspec_kw=dict(width_ratios=[1.15, 1, 1], wspace=0.5))

# (a) dollar price MAE over all strikes, risk-neutral
rows = []
for k, nm in NAMES.items():
    v = [d["Q"]["all"]["mae"] for d in kian[k]]
    rows.append((nm, np.mean(v), min(v), max(v), k))
rows.sort(key=lambda r: r[1])
y = np.arange(len(rows))[::-1]
for yi, (nm, m, lo, hi, k) in zip(y, rows):
    c = BLUE if k == "a3k_kian_rnade" else (INK2 if k == "baseline_bsm" else "#bdbdbd")
    ax[0].barh(yi, m, height=0.62, color=c)
    if hi - lo > 1e-9:
        ax[0].plot([lo, hi], [yi, yi], color=INK, lw=1)
    ax[0].text(max(m, hi) + 0.06, yi, f"${m:.2f}", va="center", fontsize=6.5, color=INK)
ax[0].set_yticks(y); ax[0].set_yticklabels([r[0] for r in rows], fontsize=7)
ax[0].axvline(2.83, color=INK2, lw=0.8, ls=":")
ax[0].text(2.83, y[0] + 0.75, "intrinsic\nvalue only", fontsize=6, color=INK2, ha="center", va="bottom")
ax[0].set_xlim(0, 3.4); ax[0].set_ylim(-0.7, len(rows) + 0.6)
ax[0].set_xlabel("price MAE ($), 150k options")
ax[0].set_title("(a) Dollar price error, all strikes", fontsize=8, color=INK, loc="left")
ax[0].tick_params(axis="y", length=0)

# (b) |IV error| by moneyness
LINES = [("a3k_kian_rnade", BLUE, "-"), ("a3_rnade", ORANGE, "-"), ("a6_pure_diffusion", AQUA, "-"),
         ("baseline_garch", YELLOW, "-"), ("baseline_bsm", GRAY, "--")]
for k, c, ls in LINES:
    ks = sorted(mkt[k][0]["by_k"], key=float)
    v = np.mean([[d["by_k"][x]["abs_err_Q"] for x in ks] for d in mkt[k]], 0)
    ax[1].plot([float(x) for x in ks], v, ls, color=c, lw=2 if k == "a3k_kian_rnade" else 1.4, label=NAMES[k])
ax[1].set_xlabel("moneyness (std; <0 puts, >0 calls)")
ax[1].set_ylabel("|IV error| vs market (vol pts)")
ax[1].set_ylim(0, 9); ax[1].grid(axis="y", color=GRID, lw=0.6)
ax[1].legend(fontsize=6.2, frameon=False, loc="upper right")
ax[1].set_title("(b) Implied-vol error by strike", fontsize=8, color=INK, loc="left")

# (c) one day's smile
day = "2026-10-29"
for k, c, ls in [("a3k_kian_rnade", BLUE, "-"), ("a3_rnade", ORANGE, "-"), ("baseline_bsm", GRAY, "--")]:
    T = [d["tickers"][f"SPY {day}"] for d in mkt[k]]
    x = np.array(T[0]["k_std"]); iv = np.nanmean([t["iv_model_Q"] for t in T], 0) * 100
    o = np.argsort(x); ax[2].plot(x[o], iv[o], ls, color=c, lw=2 if k == "a3k_kian_rnade" else 1.4, label=NAMES[k])
t0 = mkt["a3k_kian_rnade"][0]["tickers"][f"SPY {day}"]
ax[2].scatter(t0["k_std"], np.array(t0["iv_market"]) * 100, s=9, color=INK, marker="o", zorder=3, label="Market", lw=0)
ax[2].set_xlabel("moneyness (std units)"); ax[2].set_ylabel("implied vol (%)")
ax[2].grid(axis="y", color=GRID, lw=0.6); ax[2].legend(fontsize=6.2, frameon=False, loc="upper right")
ax[2].set_title(f"(c) SPY smile, {day}, exp. {t0['expiry'][5:]}", fontsize=8, color=INK, loc="left")

fig.savefig(os.path.join(OUT, "onepager_figs.pdf"), bbox_inches="tight")
fig.savefig(os.path.join(OUT, "onepager_figs.png"), dpi=200, bbox_inches="tight")
print("saved", OUT)
