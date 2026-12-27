"""Table-driven correlation engine.

Every hypothesis in this work has the form

    v(g) = ( c(g) * u  [+ a] )  mod q          (12-bit register value)
    h(g) = HW( v(g) XOR prev )                  (Hamming distance; prev=0 -> HW)

where ``u`` is a known ciphertext coefficient column, ``c(g)`` is a key-dependent
constant, ``a`` an optional known additive term and ``prev`` the (known) value of
the same register in the preceding iteration.  ``c*u mod q`` is read from a
precomputed q x q table, so a full sweep over the 3329 guesses costs one gather,
one popcount look-up and one matrix product.
"""
import numpy as np
from .kyber import Q

POP12 = np.array([bin(i).count("1") for i in range(1 << 12)], dtype=np.uint8)


class Engine:
    def __init__(self, U, T, batch=256):
        self.U = U
        self.batch = batch
        t = T.astype(np.float32) - T.mean(0, dtype=np.float64).astype(np.float32)
        self.t = t
        self.tn = np.sqrt((t.astype(np.float64) ** 2).sum(0)).astype(np.float32)
        c = np.arange(Q, dtype=np.int64)[:, None]
        self.tab = ((c * np.arange(Q, dtype=np.int64)[None, :]) % Q).astype(np.uint16)

    def mul(self, c, col):
        """(c * U[:, col]) mod q for a scalar c -> uint16 (N,)"""
        return self.tab[c % Q][self.U[:, col]]

    def scan(self, col, consts, prev, lo, hi, add=None):
        """Score all guesses.  ``consts[g]`` is the multiplier for guess g.
        Returns (best |rho| per guess, sample of the best |rho|)."""
        u = self.U[:, col]
        tt, nn = self.t[:, lo:hi], self.tn[lo:hi]
        best = np.zeros(Q, np.float32)
        arg = np.zeros(Q, np.int32)
        prev = np.zeros(len(u), np.uint16) if prev is None else prev.astype(np.uint16)
        for g0 in range(0, Q, self.batch):
            cs = consts[g0:g0 + self.batch]
            V = self.tab[cs[:, None], u[None, :]]
            if add is not None:
                V = (V + add[None, :].astype(np.uint16)) % Q
            H = POP12[V ^ prev[None, :]].astype(np.float32)
            H -= H.mean(1, keepdims=True)
            hn = np.sqrt((H * H).sum(1))
            C = (H @ tt) / (hn[:, None] * nn[None, :] + 1e-9)
            A = np.abs(C)
            best[g0:g0 + len(cs)] = A.max(1)
            arg[g0:g0 + len(cs)] = A.argmax(1) + lo
        return best, arg

    def corr_of(self, v, prev, lo, hi):
        """|rho| (max over window) of one fully specified hypothesis."""
        h = POP12[v ^ prev].astype(np.float64)
        h -= h.mean()
        c = (h @ self.t[:, lo:hi]) / (np.sqrt((h * h).sum()) * self.tn[lo:hi] + 1e-9)
        return float(np.abs(c).max()), lo + int(np.abs(c).argmax())
