"""Loading of the two CSV files.

Both files were written by pandas *after* the first row had been consumed as a
header, so row 0 contains de-duplicated column names such as ``1649.1`` or
``-0.000977.1``.  Reading with ``header=None`` therefore either fails (traces)
or silently turns row 0 into floats (polynomials).  ``load`` repairs row 0 by
stripping the ``.<n>`` suffix, giving the full 30001 x 256 and 30001 x 1500
matrices.
"""
import os
import re
import numpy as np
import pandas as pd

_SUFFIX = re.compile(r"\.\d+$")


def _first_row(path, conv):
    with open(path) as f:
        cells = f.readline().strip().split(",")
    out = []
    for c in cells:
        # a dedup suffix is a second '.' for floats, or any '.' for integers
        if (conv is float and c.count(".") >= 2) or (conv is int and "." in c):
            c = _SUFFIX.sub("", c)
        out.append(conv(c))
    return np.array(out)


def load(data_dir, cache_dir=None):
    """Return (U, T): U int32 (N,256) known u coefficients, T float32 (N,L) traces."""
    if cache_dir:
        cu, ct = (os.path.join(cache_dir, n) for n in ("U.npy", "T.npy"))
        if os.path.exists(cu) and os.path.exists(ct):
            return np.load(cu), np.load(ct)
    pu = os.path.join(data_dir, "polynomials_U.csv")
    pt = os.path.join(data_dir, "cw305_traces_ML_KEM_PWM.csv")
    U = pd.read_csv(pu, header=None, skiprows=1, dtype=np.int32).values
    U = np.vstack([_first_row(pu, int).astype(np.int32), U])
    T = pd.read_csv(pt, header=None, skiprows=1, dtype=np.float32).values
    T = np.vstack([_first_row(pt, float).astype(np.float32), T])
    assert U.shape[0] == T.shape[0], "row mismatch between U and traces"
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
        np.save(cu, U)
        np.save(ct, T)
    return U, T
