"""Chained CPA recovery of the secret polynomial s^T (256 NTT-domain coefficients).

Leakage geometry (found experimentally, see report):  one coefficient pair per
clock cycle, 4 samples per cycle, so pair p is visible at a fixed sample offset
+4p.  Three registers carry key-dependent data:

  odd_val  = -(u1*s1*R^-1*omega_p)  mod q   (negated m3)   @ ODD_BASE  + 4p
  m0       =   u0*s0*R^-1           mod q                  @ M0_BASE   + 4p
  out0     =   m0 + m3              mod q   (OUT[i])       @ OUT_BASE  + 4p

Their *Hamming distance to the value in the previous iteration* leaks, so pair p
is attacked given the already recovered key of pair p-1 (and the hint for p=0).
"""
import json
import os
import time
import numpy as np
from .kyber import Q, RINV, omega, HINT_S0, HINT_S1
from .cpa import Engine, POP12

ODD_BASE, M0_BASE, OUT_BASE = 597, 569, 609
LO, HI = -6, 8            # window around the nominal sample (samples)
P = 128                   # coefficient pairs
GUESS = np.arange(Q, dtype=np.int64)


class Attack:
    def __init__(self, eng: Engine):
        self.e = eng
        self.odd, self.even, self.log = {}, {}, []

    # ---------- hypothesis values (also used for verification) -------------
    def m1_const(self, p, s):  # multiplier giving m3 = u1*(s*R^-1*omega)
        return (s * RINV * omega(p)) % Q

    def m3(self, p, s):
        return self.e.mul(self.m1_const(p, s), 2 * p + 1)

    def odd_val(self, p, s):
        return self.e.mul((-self.m1_const(p, s)) % Q, 2 * p + 1)

    def m0(self, p, s):
        return self.e.mul((s * RINV) % Q, 2 * p)

    def out0(self, p, s_even, s_odd):
        return ((self.m0(p, s_even).astype(np.int32) + self.m3(p, s_odd)) % Q).astype(np.uint16)

    # ---------- hint validation (pair 0) -----------------------------------
    def validate_hints(self):
        """Pair 0 has a constant initial register, so the odd leak is a plain
        Hamming weight; check that CPA ranks the published hint s1 first."""
        consts = (-(GUESS * RINV * omega(0))) % Q
        b, a = self.e.scan(1, consts, None, ODD_BASE - 6, ODD_BASE + 8)
        order = np.argsort(-b)
        rank = int(np.where(order == HINT_S1)[0][0])
        h0, s0 = self.e.corr_of(self.m0(0, HINT_S0), np.zeros(len(self.e.U), np.uint16), M0_BASE - 6, M0_BASE + 8)
        return {"odd_hint_rank": rank, "odd_hint_corr": float(b[HINT_S1]),
                "odd_top": [(int(g), float(b[g])) for g in order[:3]], "m0_hint_corr_HW": h0}

    # ---------- one chain step ---------------------------------------------
    def step_odd(self, p):
        prev = self.odd_val(p - 1, self.odd[p - 1])
        c = ODD_BASE + 4 * p
        consts = (-(GUESS * RINV * omega(p))) % Q
        b, a = self.e.scan(2 * p + 1, consts, prev, c + LO, c + HI)
        o = np.argsort(-b)
        g = int(o[0])
        return g, float(b[g]), float(b[o[1]]), int(a[g]) - c

    def step_even(self, p):
        ps = self.even[p - 1]
        consts = (GUESS * RINV) % Q
        c1, c2 = M0_BASE + 4 * p, OUT_BASE + 4 * p
        b1, _ = self.e.scan(2 * p, consts, self.m0(p - 1, ps), c1 + LO, c1 + HI)
        b2, _ = self.e.scan(2 * p, consts, self.out0(p - 1, ps, self.odd[p - 1]), c2 + LO, c2 + HI,
                            add=self.m3(p, self.odd[p]))
        tot = b1 + b2
        g = int(tot.argmax())
        ok = (b1.argmax() == g and b1[g] > 0.06) or (b2.argmax() == g and b2[g] > 0.05)
        return g, float(b1[g]), float(b2[g]), float(np.sort(b1)[-2]), float(np.sort(b2)[-2]), bool(ok)

    # ---------- driver with checkpointing ----------------------------------
    def run(self, ckpt, budget=1e9, progress=print):
        if os.path.exists(ckpt):
            d = json.load(open(ckpt))
            self.odd = {int(k): v for k, v in d["odd"].items()}
            self.even = {int(k): v for k, v in d["even"].items()}
            self.log = d["log"]
        else:
            self.odd, self.even = {0: HINT_S1}, {0: HINT_S0}
        t0 = time.time()

        def save():
            json.dump({"odd": self.odd, "even": self.even, "log": self.log}, open(ckpt, "w"))

        p = max(self.odd) + 1
        while p < P and time.time() - t0 < budget:
            g, r1, r2, off = self.step_odd(p)
            self.odd[p] = g
            self.log.append({"chain": "odd", "p": p, "coef": 2 * p + 1, "s": g, "rho": r1,
                             "rho_2nd": r2, "ratio": r1 / r2, "offset": off})
            if p % 8 == 0:
                progress(f"odd p={p} s={g} rho={r1:.4f} ratio={r1 / r2:.2f}")
                save()
            p += 1
        save()
        if p < P:
            return False
        p = max(self.even) + 1
        while p < P and time.time() - t0 < budget:
            g, r1, r2, s1, s2, ok = self.step_even(p)
            self.even[p] = g
            self.log.append({"chain": "even", "p": p, "coef": 2 * p, "s": g, "rho_m0": r1, "rho_out": r2,
                             "m0_2nd": s1, "out_2nd": s2, "ok": ok})
            if p % 8 == 0 or not ok:
                progress(f"even p={p} s={g} rho_m0={r1:.4f} rho_out={r2:.4f} ok={ok}")
                save()
            if not ok:
                save()
                raise RuntimeError(f"even chain lost confidence at pair {p}")
            p += 1
        save()
        return p >= P

    # ---------- result assembly + independent verification -----------------
    def vector(self):
        s = [0] * 256
        for p in range(P):
            s[2 * p], s[2 * p + 1] = self.even[p], self.odd[p]
        return s

    def verify(self):
        """Re-correlate every recovered key with the traces, three registers/pair."""
        rows = []
        for p in range(P):
            ov, oc = self.odd_val(p, self.odd[p]), ODD_BASE + 4 * p
            mv, mc = self.m0(p, self.even[p]), M0_BASE + 4 * p
            ot, ocs = self.out0(p, self.even[p], self.odd[p]), OUT_BASE + 4 * p
            if p:
                ov, mv, ot = (ov ^ self.odd_val(p - 1, self.odd[p - 1]),
                              mv ^ self.m0(p - 1, self.even[p - 1]),
                              ot ^ self.out0(p - 1, self.even[p - 1], self.odd[p - 1]))
            r = []
            for v, c in ((ov, oc), (mv, mc), (ot, ocs)):
                hh = POP12[v].astype(np.float64)
                hh -= hh.mean()
                lo, hi = c - 3, c + 5
                cc = (hh @ self.e.t[:, lo:hi]) / (np.sqrt((hh * hh).sum()) * self.e.tn[lo:hi] + 1e-9)
                r.append(float(np.abs(cc).max()))
            rows.append((p, *r))
        return rows
