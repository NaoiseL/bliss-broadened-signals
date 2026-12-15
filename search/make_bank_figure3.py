#!/usr/bin/env python3
# VERSION_TAG: make-bank-figure3-v2-grid
"""
Three-axis bank comparison from the bf_* run: DETECTION, WIDTH ACCURACY, COMPUTE COST.

The report promises three axes but has only ever shown two; bank_secs has been recorded on
every frame since the beginning and never analysed. All five banks, all widths, one protocol
(both detectors blind over the full clean band, matched 1% false-alarm rate, 30 reps).
Linear axes (project convention).
"""
import os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES = '/home/lowryn/bliss-project/results/'
FLOOR_PCT = 99.0
BANKS = {
    'current (7)':   ('current',   '#5A141E', '-',  'o'),
    'sparse (4)':    ('sparse',    '#6B5D5D', '--', 's'),
    'sparse300 (5)': ('sparse300', '#C9A24B', '-',  '^'),
    'gap-fill (8)':  ('gapfill',   '#8A6D1E', ':',  'v'),
    'dense (10)':    ('dense',     '#2E6B47', '-.', 'D'),
}
WIDTHS = [2, 20, 70, 150, 220, 300]

def irls(x, y):
    X = np.column_stack([np.ones_like(x), x]); b = np.zeros(2)
    for _ in range(300):
        e = np.clip(X @ b, -500, 500)
        p = 1/(1+np.exp(-e)); W = np.maximum(p*(1-p), 1e-12)
        z = e + (y-p)/W
        A = X.T @ (W[:, None]*X) + 1e-8*np.eye(2)
        try: nb = np.linalg.solve(A, X.T @ (W*z))
        except np.linalg.LinAlgError: return None
        if not np.all(np.isfinite(nb)): return None
        if np.max(np.abs(nb-b)) < 1e-11: b = nb; break
        b = nb
    return b

def snr50(s, h):
    h = np.asarray(h, float)
    if h.min() == h.max(): return np.nan
    b = irls(np.log10(np.asarray(s, float)), h)
    return float(10**(-b[0]/b[1])) if (b is not None and b[1] > 0) else np.nan

det, werr, cost = {}, {}, {}
for label, (tag, col, ls, mk) in BANKS.items():
    dd, ww, cc = [], [], []
    for w in WIDTHS:
        base = RES + 'highdrift_bank_bf_%s_w%d' % (tag, w)
        if not os.path.exists(base + '.csv'):
            dd.append(np.nan); ww.append(np.nan); cc.append(np.nan); continue
        d = pd.read_csv(base + '.csv')
        fl = float(np.percentile(pd.read_csv(base + '_noise.csv').bank.values, FLOOR_PCT))
        dd.append(snr50(d.snr.values, (d.bank.values >= fl).astype(float)))
        hit = d[d.bank >= fl]
        ww.append(float(np.median(np.abs(np.log2(hit.best_width.values.astype(float)/w))))
                  if len(hit) else np.nan)
        cc.append(float(d.bank_secs.mean()) if 'bank_secs' in d.columns else np.nan)
    det[label], werr[label], cost[label] = dd, ww, cc

fig = plt.figure(figsize=(16.6, 5.3))
gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.15, 1.0], wspace=0.30,
                      left=0.055, right=0.985, top=0.83, bottom=0.14)
ax1 = fig.add_subplot(gs[0]); ax2 = fig.add_subplot(gs[1]); ax3 = fig.add_subplot(gs[2])

# --- detection ---
for label, (tag, col, ls, mk) in BANKS.items():
    ax1.plot(WIDTHS, det[label], ls, color=col, marker=mk, lw=2.2, ms=6, label=label)
ax1.set_xlim(0, 315); ax1.set_ylim(bottom=0)
ax1.set_xlabel("injected signal width (channels)", fontsize=12)
ax1.set_ylabel("detection threshold (SNR for 50%)", fontsize=12)
ax1.set_title("Detection: identical, whichever bank", color='#5A141E',
              fontsize=12.5, loc='left', pad=9)
ax1.grid(True, color="#EDE4DC", lw=0.8); ax1.set_axisbelow(True)
ax1.legend(frameon=False, fontsize=9.5, loc="upper left")
for s in ("top","right"): ax1.spines[s].set_visible(False)

# --- width recovery, as a grid (lines cross too much to read) ---
labels = list(BANKS.keys())
M = np.array([werr[l] for l in labels], float)
Mm = np.ma.masked_invalid(M)
cmap = plt.get_cmap("RdYlGn_r").copy(); cmap.set_bad("#DDDDDD")
im = ax2.imshow(Mm, cmap=cmap, vmin=0, vmax=1.0, aspect="auto")
cb = fig.colorbar(im, ax=ax2, pad=0.02)
cb.set_ticks([0, 0.25, 0.5, 0.75, 1.0])
cb.set_ticklabels(["0\nexact", "0.25", "0.5", "0.75", "1.0\n\u00d72 out"])
cb.ax.tick_params(labelsize=8.5)
ax2.set_xticks(range(len(WIDTHS))); ax2.set_xticklabels(WIDTHS, fontsize=10)
ax2.set_yticks(range(len(labels))); ax2.set_yticklabels(labels, fontsize=10)
ax2.set_xlabel("injected signal width (channels)", fontsize=12)
ax2.set_title("Width recovery: this is what differs", color='#5A141E',
              fontsize=12.5, loc='left', pad=9)
for i_ in range(M.shape[0]):
    for j_ in range(M.shape[1]):
        if np.isfinite(M[i_, j_]):
            ax2.text(j_, i_, "%.2f" % M[i_, j_], ha="center", va="center",
                     fontsize=9, color="black" if M[i_, j_] < 0.65 else "white")
ax2.set_xticks(np.arange(-.5, len(WIDTHS), 1), minor=True)
ax2.set_yticks(np.arange(-.5, len(labels), 1), minor=True)
ax2.grid(which="minor", color="white", lw=1.5); ax2.tick_params(which="minor", length=0)

# --- compute cost ---
for label, (tag, col, ls, mk) in BANKS.items():
    ax3.plot(WIDTHS, cost[label], ls, color=col, marker=mk, lw=2.2, ms=6, label=label)
ax3.set_xlim(0, 315); ax3.set_ylim(bottom=0)
ax3.set_xlabel("injected signal width (channels)", fontsize=12)
ax3.set_ylabel("mean seconds per frame", fontsize=12)
ax3.set_title("Compute cost: what the templates actually cost", color='#5A141E',
              fontsize=12.5, loc='left', pad=9)
ax3.grid(True, color="#EDE4DC", lw=0.8); ax3.set_axisbelow(True)
for s in ("top","right"): ax3.spines[s].set_visible(False)

fig.text(0.055, 0.935, "Five template banks, identical injections and identical noise, both "
         "detectors blind over the full clean band at a matched 1% false-alarm rate, 30 reps",
         fontsize=10.5, color="#6B5D5D")
fig.savefig("bank_three_axis.png", dpi=170, facecolor="white", bbox_inches="tight")
print("saved bank_three_axis.png\n")
hdr = "%-14s" % "bank" + "".join("%9d" % w for w in WIDTHS)
for name, data, fmt in (("DETECTION", det, "%9.1f"), ("WIDTH ERR", werr, "%9.2f"),
                        ("COST s/frm", cost, "%9.3f")):
    print(name); print(hdr)
    for label in BANKS:
        print("%-14s" % label + "".join(fmt % v for v in data[label]))
    print()
mean_w = {l: np.nanmean(werr[l]) for l in BANKS}
print("mean width error:", "  ".join("%s %.2f" % (l.split()[0], v) for l, v in mean_w.items()))
print("cost at w300 relative to sparse: " +
      "  ".join("%s %.1fx" % (l.split()[0], cost[l][-1]/cost['sparse (4)'][-1]) for l in BANKS))
