#!/usr/bin/env python3
"""Generate the vector figures used in the report from results/ and the cached data."""
import csv, json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pwm_sca.cpa import Engine, POP12
from pwm_sca.attack import Attack, ODD_BASE, M0_BASE, GUESS
from pwm_sca.kyber import Q, RINV, omega, HINT_S0

plt.rcParams.update({"font.size": 7, "axes.labelsize": 7, "legend.fontsize": 6, "xtick.labelsize": 6,
                     "ytick.labelsize": 6, "axes.linewidth": 0.6, "lines.linewidth": 0.8,
                     "font.family": "serif", "pdf.fonttype": 42})
RES = sys.argv[1] if len(sys.argv) > 1 else "results"
OUT = "figures"
U = np.load(os.path.join(RES, "cache/U.npy")); T = np.load(os.path.join(RES, "cache/T.npy"))
eng = Engine(U, T); atk = Attack(eng)
d = json.load(open(os.path.join(RES, "checkpoint.json")))
atk.odd = {int(k): v for k, v in d["odd"].items()}; atk.even = {int(k): v for k, v in d["even"].items()}
W = 3.45

# ---- Fig 1: acquisition geometry --------------------------------------------------
fig, ax = plt.subplots(2, 1, figsize=(W, 3.1), gridspec_kw={"height_ratios": [1, 1.5]})
ax[0].plot(np.arange(60), T.mean(0)[:60] * 1e3, color="k")
for c in range(0, 60, 4): ax[0].axvline(c, color="0.8", lw=0.4)
ax[0].set_xlabel("sample"); ax[0].set_ylabel("mean trace (mV)")
ax[0].set_title("(a) average trace: one clock cycle = 4 samples", fontsize=7)
hw = POP12[:1]  # placeholder to keep import used
Cm = np.zeros((48, 140))
tt, nn = eng.t[:, :140], eng.tn[:140]
for j in range(48):
    h = np.array([bin(x).count("1") for x in range(4096)], dtype=np.float32)[U[:, j]]
    h = h - h.mean(); Cm[j] = np.abs((h @ tt) / (np.sqrt((h * h).sum()) * nn))
im = ax[1].imshow(Cm, aspect="auto", origin="lower", cmap="magma", vmin=0, vmax=0.035)
xs = np.arange(48); ax[1].plot(2 * xs + 24, xs, "c--", lw=0.6, label="2 samples / coefficient")
ax[1].set_xlim(0, 139); ax[1].set_ylim(0, 47)
ax[1].set_xlabel("sample"); ax[1].set_ylabel("coefficient $j$"); ax[1].legend(loc="lower right")
ax[1].set_title(r"(b) $|\rho(\mathrm{HW}(u_j),\,\mathrm{trace})|$: input loading schedule", fontsize=7)
plt.colorbar(im, ax=ax[1], pad=0.01, fraction=0.04)
fig.tight_layout(); fig.savefig(f"{OUT}/fig_geometry.pdf"); plt.close(fig)

# ---- Fig 2: distinguishing the correct key ----------------------------------------
def full_corr(col, consts, prev, lo, hi, add=None):
    u = U[:, col]; tt, nn = eng.t[:, lo:hi], eng.tn[:hi][lo:hi]
    prev = prev.astype(np.uint16); C = np.zeros((Q, hi - lo), np.float32)
    for g0 in range(0, Q, 256):
        cs = consts[g0:g0 + 256]; V = eng.tab[cs[:, None], u[None, :]]
        if add is not None: V = (V + add[None, :].astype(np.uint16)) % Q
        H = POP12[V ^ prev[None, :]].astype(np.float32); H -= H.mean(1, keepdims=True)
        C[g0:g0 + len(cs)] = (H @ tt) / (np.sqrt((H * H).sum(1))[:, None] * nn[None, :])
    return C
p = 10
fig, ax = plt.subplots(2, 1, figsize=(W, 3.0))
c = ODD_BASE + 4 * p; lo, hi = c - 40, c + 41
C = full_corr(2 * p + 1, (-(GUESS * RINV * omega(p))) % Q, atk.odd_val(p - 1, atk.odd[p - 1]), lo, hi)
k = atk.odd[p]; wrong = np.delete(np.abs(C), k, 0)
ax[0].fill_between(np.arange(lo, hi), 0, wrong.max(0), color="0.8", label="max over 3328 wrong guesses")
ax[0].plot(np.arange(lo, hi), np.abs(C[k]), color="C3", label=f"correct key ($s_{{{2*p+1}}}$={k})")
ax[0].set_title(f"(a) odd coefficient, pair $p$={p}: HD of $-m_3$", fontsize=7)
c = M0_BASE + 4 * p; lo, hi = c - 40, c + 41
C = full_corr(2 * p, (GUESS * RINV) % Q, atk.m0(p - 1, atk.even[p - 1]), lo, hi)
k = atk.even[p]; wrong = np.delete(np.abs(C), k, 0)
ax[1].fill_between(np.arange(lo, hi), 0, wrong.max(0), color="0.8", label="max over 3328 wrong guesses")
ax[1].plot(np.arange(lo, hi), np.abs(C[k]), color="C0", label=f"correct key ($s_{{{2*p}}}$={k})")
ax[1].set_title(f"(b) even coefficient, pair $p$={p}: HD of $m_0$", fontsize=7)
for a in ax:
    a.set_ylabel(r"$|\rho|$"); a.legend(loc="upper left", ncol=1)
    a.set_ylim(0, 0.19)
ax[1].set_xlabel("sample")
fig.tight_layout(); fig.savefig(f"{OUT}/fig_peaks.pdf"); plt.close(fig)

# ---- Fig 3: peak correlation of every recovered key --------------------------------
rows = list(csv.DictReader(open(os.path.join(RES, "verification.csv"))))
pp = [int(r["pair"]) for r in rows]
fig, ax = plt.subplots(figsize=(W, 2.0))
for key, lab, col in (("rho_odd", r"odd: HD($-m_3$)", "C3"), ("rho_m0", r"even: HD($m_0$)", "C0"), ("rho_out", r"even: HD(OUT)", "C2")):
    ax.plot(pp, [float(r[key]) for r in rows], ".-", ms=1.5, lw=0.4, color=col, label=lab)
ax.axhline(0.026, color="k", ls=":", lw=0.6); ax.text(65.5, 0.012, r"noise floor $\approx$ 0.026", fontsize=5.5)
for g in (31, 63, 95, 127): ax.axvline(g, color="0.7", lw=0.4, ls="--")
ax.set_xlabel("coefficient pair $p$"); ax.set_ylabel(r"$\rho$ of recovered key"); ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.2))
fig.tight_layout(); fig.savefig(f"{OUT}/fig_all_pairs.pdf"); plt.close(fig)

# ---- Fig 4: power-of-two alias family of the plain m0 leak (pair 0) -----------------
ctrue = (HINT_S0 * RINV) % Q
ks = list(range(-5, 5)); vals = []
for sign in (1, -1):
    for k in ks:
        cc = (sign * ctrue * pow(2, k, Q)) % Q
        v = eng.mul(cc, 0); r, _ = eng.corr_of(v, np.zeros(len(U), np.uint16), 569, 572)
        vals.append((sign, k, r))
fig, ax = plt.subplots(figsize=(W, 1.8)); x = np.arange(len(ks))
for i, sign in enumerate((1, -1)):
    ax.bar(x + (i - 0.5) * 0.38, [v[2] for v in vals if v[0] == sign], 0.38,
           label=("+" if sign > 0 else "$-$") + r"$2^k\,\hat v$", color=("C0", "C1")[i])
ax.set_xticks(x); ax.set_xticklabels([str(k) for k in ks]); ax.set_xlabel("$k$")
ax.set_ylabel(r"$\rho$ at samples 569-571"); ax.legend(ncol=2); ax.axhline(0.026, color="k", ls=":", lw=0.6)
fig.tight_layout(); fig.savefig(f"{OUT}/fig_alias.pdf"); plt.close(fig)
print("figures written")
