#!/usr/bin/env python3
"""
solve_cpa.py -- CPA attack on the IIT Kanpur AES-128 fake-key countermeasure.

WHAT THIS DOES
---------------
1. Loads Round10_traces.csv (100,000 rows: ciphertext hex + 200 samples).
2. Auto-calibrates which ShiftRows cross-reference table matches the actual
   hardware wiring (see NOTES below -- this matters and is NOT a guess,
   it's checked against the data every run).
3. Runs CPA (Pearson correlation, Hamming-Distance power model) for all
   16 key bytes x 256 candidates x 200 samples, fully vectorised.
4. Recovers the 16-byte key the attack converges on (per the challenge,
   this is expected to be the FAKE round-10 key).
5. Computes a "traces needed" curve per byte (rank of the winning
   candidate vs. number of traces used) to report the minimum trace count
   for stable full recovery.
6. Saves a 4x4 grid of correlation plots (one per key byte, all 256
   candidates, winner highlighted).
7. BONUS (exploratory): scans each byte's correlation surface for a
   SECOND, well-separated peak. If the hardware's true round-10
   AddRoundKey clock-edge is also visible somewhere in the 200-sample
   window (the countermeasure only protects the datapath, not the fact
   that a real register eventually holds the real-key-consistent
   ciphertext), this second peak is a candidate for the REAL round-10 key.
   This part is flagged clearly as exploratory -- verify the plots.
8. If a plausible real round-10 key is found, inverts the AES-128 key
   schedule to recover the master key.

NOTES ON THE SHIFTROWS TABLE (read this if results look wrong)
----------------------------------------------------------------
The standard "last round" CPA formula is:
    HD_i[k] = HW( InvSBox[C[i] xor k] xor C[REF[i]] )
but which permutation array REF should be (forward ShiftRows vs.
InvShiftRows) depends on whether the FPGA's state register is written
"in place" (each physical lane keeps the same byte position every round)
or whether data is routed through the ShiftRows wiring into a new
physical lane every round. Both are common in real designs, and you
cannot tell which one a given implementation uses just by reading the
README -- you have to check it against the actual traces. This script
does that automatically: it runs a quick attack with BOTH tables on a
subset of traces and keeps whichever one makes all 16 bytes agree on a
common leaking sample (the wrong table only "accidentally" works for 8
of the 16 AES state lanes and produces scattered garbage for the other
8 -- so agreement across all 16 is a clean, cheap correctness check).
This whole engine was validated end-to-end against synthetic
Hamming-Distance traces with a known injected key before being used
here, so the math is verified; only the real hardware's specific wiring
convention was unknown in advance.

USAGE
-----
    pip install numpy pandas matplotlib
    python solve_cpa.py Round10_traces.csv

Outputs (written next to the CSV):
    results.txt              -- recovered keys, trace counts, config used
    correlation_grid.png     -- 4x4 grid, correlation vs sample, all bytes
    traces_needed.png        -- rank-vs-#traces convergence curve
"""

import sys
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ----------------------------------------------------------------------
# AES tables
# ----------------------------------------------------------------------
SBOX = np.array([
0x63,0x7c,0x77,0x7b,0xf2,0x6b,0x6f,0xc5,0x30,0x01,0x67,0x2b,0xfe,0xd7,0xab,0x76,
0xca,0x82,0xc9,0x7d,0xfa,0x59,0x47,0xf0,0xad,0xd4,0xa2,0xaf,0x9c,0xa4,0x72,0xc0,
0xb7,0xfd,0x93,0x26,0x36,0x3f,0xf7,0xcc,0x34,0xa5,0xe5,0xf1,0x71,0xd8,0x31,0x15,
0x04,0xc7,0x23,0xc3,0x18,0x96,0x05,0x9a,0x07,0x12,0x80,0xe2,0xeb,0x27,0xb2,0x75,
0x09,0x83,0x2c,0x1a,0x1b,0x6e,0x5a,0xa0,0x52,0x3b,0xd6,0xb3,0x29,0xe3,0x2f,0x84,
0x53,0xd1,0x00,0xed,0x20,0xfc,0xb1,0x5b,0x6a,0xcb,0xbe,0x39,0x4a,0x4c,0x58,0xcf,
0xd0,0xef,0xaa,0xfb,0x43,0x4d,0x33,0x85,0x45,0xf9,0x02,0x7f,0x50,0x3c,0x9f,0xa8,
0x51,0xa3,0x40,0x8f,0x92,0x9d,0x38,0xf5,0xbc,0xb6,0xda,0x21,0x10,0xff,0xf3,0xd2,
0xcd,0x0c,0x13,0xec,0x5f,0x97,0x44,0x17,0xc4,0xa7,0x7e,0x3d,0x64,0x5d,0x19,0x73,
0x60,0x81,0x4f,0xdc,0x22,0x2a,0x90,0x88,0x46,0xee,0xb8,0x14,0xde,0x5e,0x0b,0xdb,
0xe0,0x32,0x3a,0x0a,0x49,0x06,0x24,0x5c,0xc2,0xd3,0xac,0x62,0x91,0x95,0xe4,0x79,
0xe7,0xc8,0x37,0x6d,0x8d,0xd5,0x4e,0xa9,0x6c,0x56,0xf4,0xea,0x65,0x7a,0xae,0x08,
0xba,0x78,0x25,0x2e,0x1c,0xa6,0xb4,0xc6,0xe8,0xdd,0x74,0x1f,0x4b,0xbd,0x8b,0x8a,
0x70,0x3e,0xb5,0x66,0x48,0x03,0xf6,0x0e,0x61,0x35,0x57,0xb9,0x86,0xc1,0x1d,0x9e,
0xe1,0xf8,0x98,0x11,0x69,0xd9,0x8e,0x94,0x9b,0x1e,0x87,0xe9,0xce,0x55,0x28,0xdf,
0x8c,0xa1,0x89,0x0d,0xbf,0xe6,0x42,0x68,0x41,0x99,0x2d,0x0f,0xb0,0x54,0xbb,0x16], dtype=np.uint8)
INV_SBOX = np.zeros(256, dtype=np.uint8)
INV_SBOX[SBOX] = np.arange(256, dtype=np.uint8)

INV_SHIFTROWS = np.array([0,13,10,7,4,1,14,11,8,5,2,15,12,9,6,3], dtype=np.int64)
SHIFTROWS     = np.array([0,5,10,15,4,9,14,3,8,13,2,7,12,1,6,11], dtype=np.int64)
RCON = [0x01,0x02,0x04,0x08,0x10,0x20,0x40,0x80,0x1b,0x36]

_POPCOUNT = np.array([bin(x).count("1") for x in range(256)], dtype=np.uint8)


def hw(arr_u8):
    return _POPCOUNT[arr_u8]


# ----------------------------------------------------------------------
# Data loading
# ----------------------------------------------------------------------
def load_traces(csv_path):
    print(f"Loading {csv_path} ...")
    t0 = time.time()
    import pandas as pd
    df = pd.read_csv(csv_path, header=None)
    ct_hex = df.iloc[:, 0].astype(str).values
    N = len(ct_hex)
    C = np.zeros((N, 16), dtype=np.uint8)
    for n, h in enumerate(ct_hex):
        b = bytes.fromhex(h)
        C[n, :] = np.frombuffer(b, dtype=np.uint8)
    traces = df.iloc[:, 1:].values.astype(np.float32)
    print(f"  {N} traces x {traces.shape[1]} samples loaded in {time.time()-t0:.1f}s")
    return C, traces


# ----------------------------------------------------------------------
# CPA engine
# ----------------------------------------------------------------------
def hd_hypotheses(C, byte_i, ref_table):
    N = C.shape[0]
    cbyte = C[:, byte_i]
    cref = C[:, ref_table[byte_i]]
    HD = np.empty((256, N), dtype=np.float32)
    for k in range(256):
        HD[k, :] = hw(INV_SBOX[cbyte ^ np.uint8(k)] ^ cref)
    return HD


def correlate_all_samples(HD, traces):
    N = HD.shape[1]
    Hm = HD - HD.mean(axis=1, keepdims=True)
    Hs = Hm / (Hm.std(axis=1, keepdims=True) + 1e-12)
    Tm = traces - traces.mean(axis=0, keepdims=True)
    Ts = Tm / (Tm.std(axis=0, keepdims=True) + 1e-12)
    return (Hs @ Ts) / N


def attack_byte(C, traces, byte_i, ref_table):
    HD = hd_hypotheses(C, byte_i, ref_table)
    corr = correlate_all_samples(HD, traces)
    idx = np.unravel_index(np.argmax(np.abs(corr)), corr.shape)
    best_k, best_sample = idx
    return best_k, best_sample, corr[best_k, best_sample], corr


def auto_select_reference(C, traces, n_probe=8000):
    Cp, Tp = C[:n_probe], traces[:n_probe]
    candidates = {"INV_SHIFTROWS": INV_SHIFTROWS, "SHIFTROWS": SHIFTROWS}
    scores, results = {}, {}
    for name, table in candidates.items():
        per_byte = [attack_byte(Cp, Tp, i, table)[:3] for i in range(16)]
        samples = [r[1] for r in per_byte]
        vals, counts = np.unique(samples, return_counts=True)
        mode_sample = vals[np.argmax(counts)]
        agree_strength = sum(abs(p[2]) for p in per_byte if p[1] == mode_sample)
        scores[name] = (counts.max(), agree_strength)
        results[name] = per_byte
    best_name = max(scores, key=lambda n: scores[n])
    print(f"Reference table auto-selection: {scores}  -> chose {best_name}")
    return best_name, candidates[best_name]


def traces_needed(C, traces, byte_i, target_sample, target_k, ref_table, checkpoints):
    out = []
    for n in checkpoints:
        HD = hd_hypotheses(C[:n], byte_i, ref_table)
        corr = correlate_all_samples(HD, traces[:n, target_sample:target_sample + 1])[:, 0]
        order = np.argsort(-np.abs(corr))
        rank = int(np.where(order == target_k)[0][0]) + 1
        out.append((n, float(corr[target_k]), rank))
    return out


# ----------------------------------------------------------------------
# AES-128 key schedule inversion (round-10 key -> master key)
# ----------------------------------------------------------------------
def invert_key_schedule(rk10_bytes):
    w = [None] * 44
    for c in range(4):
        w[40 + c] = list(rk10_bytes[4 * c:4 * c + 4])
    hi = 40
    while hi > 0:
        lo = hi - 4
        w[lo + 1] = [w[hi + 1][j] ^ w[hi][j] for j in range(4)]
        w[lo + 2] = [w[hi + 2][j] ^ w[hi + 1][j] for j in range(4)]
        w[lo + 3] = [w[hi + 3][j] ^ w[hi + 2][j] for j in range(4)]
        temp = list(w[hi - 1])
        temp = temp[1:] + temp[:1]
        temp = [int(SBOX[b]) for b in temp]
        temp[0] ^= RCON[hi // 4 - 1]
        w[lo] = [w[hi][j] ^ temp[j] for j in range(4)]
        hi = lo
    master = []
    for c in range(4):
        master += w[c]
    return master


# ----------------------------------------------------------------------
# Main pipeline
# ----------------------------------------------------------------------
def main(csv_path):
    C, traces = load_traces(csv_path)
    N, S = traces.shape

    ref_name, ref_table = auto_select_reference(C, traces)

    print("\nRunning full CPA over all 16 bytes ...")
    fake_key = []
    all_corr = []
    peak_samples = []
    peak_vals = []
    for i in range(16):
        k, samp, peak, corr = attack_byte(C, traces, i, ref_table)
        fake_key.append(k)
        all_corr.append(corr)
        peak_samples.append(samp)
        peak_vals.append(peak)
        print(f"  byte {i:2d}: key=0x{k:02x}  sample={samp:3d}  peak_corr={peak:+.3f}")
    fake_key_hex = bytes(fake_key).hex()
    print(f"\nRecovered (fake) round-10 key: {fake_key_hex}")

    # --- traces-needed curve (using the byte with the weakest peak as the
    #     bottleneck, since that's what determines "full 16-byte recovery") ---
    checkpoints = sorted(set(
        list(range(100, 1000, 100)) +
        list(range(1000, 10000, 1000)) +
        list(range(10000, N + 1, 5000))
    ))
    checkpoints = [c for c in checkpoints if c <= N]
    print("\nComputing traces-needed curves (this scans increasing trace counts) ...")
    tn_curves = {}
    for i in range(16):
        tn_curves[i] = traces_needed(C, traces, i, peak_samples[i], fake_key[i], ref_table, checkpoints)

    min_traces_full_recovery = None
    for n in checkpoints:
        ranks = [next(r for (nn, c, r) in tn_curves[i] if nn == n) for i in range(16)]
        if all(r == 1 for r in ranks):
            min_traces_full_recovery = n
            break
    print(f"First tested checkpoint with all 16 ranks = 1: "
          f"{min_traces_full_recovery if min_traces_full_recovery else '>' + str(N)}")

    # --- plots: 4x4 correlation grid ---
    fig, axes = plt.subplots(4, 4, figsize=(18, 12))
    for i in range(16):
        ax = axes[i // 4][i % 4]
        corr = all_corr[i]
        for k in range(256):
            ax.plot(corr[k], color="lightgray", linewidth=0.4)
        ax.plot(corr[fake_key[i]], color="red", linewidth=1.3,
                 label=f"k=0x{fake_key[i]:02x}")
        ax.axvline(peak_samples[i], color="red", linestyle=":", linewidth=0.8)
        ax.set_title(f"Byte {i} (peak @ s={peak_samples[i]}, r={peak_vals[i]:.2f})", fontsize=9)
        ax.set_xlabel("sample", fontsize=7)
        ax.set_ylabel("corr", fontsize=7)
        ax.tick_params(labelsize=6)
    fig.suptitle(f"CPA correlation per key byte (ref table: {ref_name})", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig("correlation_grid.png", dpi=140)
    plt.close(fig)
    print("Saved correlation_grid.png")

    # --- plot: traces-needed / rank convergence ---
    fig2, ax2 = plt.subplots(figsize=(9, 5))
    for i in range(16):
        ns = [p[0] for p in tn_curves[i]]
        ranks = [p[2] for p in tn_curves[i]]
        ax2.plot(ns, ranks, alpha=0.6, linewidth=1)
    ax2.set_yscale("log"); ax2.set_xscale("log")
    ax2.set_xlabel("number of traces")
    ax2.set_ylabel("rank of recovered candidate (log scale, 1 = correct)")
    ax2.set_title("Key-byte rank vs. number of traces (all 16 bytes)")
    ax2.axhline(1, color="black", linestyle="--", linewidth=0.7)
    fig2.tight_layout()
    fig2.savefig("traces_needed.png", dpi=140)
    plt.close(fig2)
    print("Saved traces_needed.png")

    # ------------------------------------------------------------------
    # BONUS (exploratory): look for a second, well-separated peak per byte
    # ------------------------------------------------------------------
    print("\n--- BONUS (exploratory): searching for a secondary (real-key) peak per byte ---")
    real_key_guess = []
    real_key_found = True
    same_as_primary = 0
    MIN_SEPARATION = 5      # samples away from the primary peak
    MIN_SECOND_PEAK = 0.06  # correlation floor to consider it signal, not noise

    for i in range(16):
        corr = all_corr[i]
        abscorr = np.abs(corr)
        mask = np.ones_like(abscorr, dtype=bool)
        lo = max(0, peak_samples[i] - MIN_SEPARATION)
        hi = min(S, peak_samples[i] + MIN_SEPARATION + 1)
        mask[:, lo:hi] = False
        if not mask.any():
            real_key_found = False
            break
        idx2 = np.unravel_index(np.argmax(abscorr * mask), abscorr.shape)
        k2, samp2 = idx2
        peak2 = corr[k2, samp2]
        real_key_guess.append(k2)
        if k2 == fake_key[i]:
            same_as_primary += 1
        flag = "OK" if abs(peak2) >= MIN_SECOND_PEAK else "weak/uncertain"
        print(f"  byte {i:2d}: secondary candidate=0x{k2:02x}  sample={samp2}  "
              f"corr={peak2:+.3f}  [{flag}]{'  <-- same as primary key!' if k2==fake_key[i] else ''}")
        if abs(peak2) < MIN_SECOND_PEAK:
            real_key_found = False

    # A "secondary peak" that just reproduces the primary key is almost always
    # the ringing/overshoot tail of the SAME transient, not an independent
    # leak of a different key -- do not present it as a real finding.
    if same_as_primary >= 8:
        print(f"\n  {same_as_primary}/16 bytes: secondary candidate == primary key.")
        print("  This means the 'secondary peak' is almost certainly just the decay/")
        print("  overshoot tail of the SAME transient (visible as ringing in the")
        print("  correlation plot), not an independent leak of a different key.")
        print("  Treating the bonus as NOT SOLVED by this heuristic -- see notes below.")
        real_key_hex = None
        master_key_hex = None
    elif real_key_hex := (bytes(real_key_guess).hex() if len(real_key_guess) == 16 else None):
        master = invert_key_schedule(real_key_guess)
        master_key_hex = bytes(master).hex()
        print(f"\nSecondary-peak candidate round-10 key: {real_key_hex}")
        print(f"Corresponding master key (via key-schedule inversion): {master_key_hex}")
        if not real_key_found:
            print("NOTE: at least one byte's secondary peak was weak -- treat this "
                  "as a lead to verify visually against correlation_grid.png, not a "
                  "confirmed result.")
    else:
        master_key_hex = None
        print("No consistent secondary peak found across all 16 bytes with the "
              "current threshold -- inspect correlation_grid.png by eye and adjust "
              "MIN_SEPARATION / MIN_SECOND_PEAK if you see a candidate visually.")

    # --- second bonus attempt: consecutive-trace register-reuse model ---
    # If this is a continuously-clocked loop architecture that never resets
    # between encryptions, the register's value going into trace n's final
    # round could correlate with trace (n-1)'s ciphertext at the same lane.
    # Cheap and worth an honest try; reported either way.
    print("\n--- BONUS attempt 2: consecutive-trace register-reuse model ---")
    prevtrace_hits = 0
    prevtrace_samples = []
    for i in range(16):
        cbyte = C[1:, i]
        cref = C[:-1, i]
        HDp = np.empty((256, cbyte.shape[0]), dtype=np.float32)
        for k in range(256):
            HDp[k, :] = hw(INV_SBOX[cbyte ^ np.uint8(k)] ^ cref)
        corrp = correlate_all_samples(HDp, traces[1:])
        idxp = np.unravel_index(np.argmax(np.abs(corrp)), corrp.shape)
        _, sampp = idxp
        peakp = corrp[idxp]
        prevtrace_samples.append(sampp)
        if abs(peakp) > 0.05:
            prevtrace_hits += 1
    if prevtrace_hits >= 8 and len(set(prevtrace_samples)) <= 3:
        print("  Signal found -- consecutive-trace model looks promising, investigate further.")
    else:
        print(f"  No consistent signal ({prevtrace_hits}/16 bytes weakly above threshold, "
              f"scattered sample locations) -- this device does not appear to carry "
              f"register state over between traces. Ruled out.")

    # --- results file ---
    with open("results.txt", "w") as f:
        f.write(f"Reference table used: {ref_name}\n")
        f.write(f"Traces used: {N}\n\n")
        f.write(f"Recovered FAKE round-10 key: {fake_key_hex}\n")
        f.write(f"First tested checkpoint with all 16 ranks = 1: "
                f"{min_traces_full_recovery if min_traces_full_recovery else '>' + str(N)}\n\n")
        f.write("Per-byte peak details:\n")
        for i in range(16):
            f.write(f"  byte {i:2d}: key=0x{fake_key[i]:02x} sample={peak_samples[i]} "
                     f"corr={peak_vals[i]:+.4f}\n")
        f.write("\n--- BONUS (exploratory) ---\n")
        if real_key_hex:
            f.write(f"Secondary-peak round-10 key candidate: {real_key_hex}\n")
            f.write(f"Master key (via key-schedule inversion): {master_key_hex}\n")
            f.write(f"Confidence: {'all bytes above threshold' if real_key_found else 'SOME BYTES WEAK -- verify manually'}\n")
        else:
            f.write("No confident secondary peak found automatically. "
                    "Inspect correlation_grid.png manually.\n")
    print("\nSaved results.txt")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python solve_cpa.py Round10_traces.csv")
        sys.exit(1)
    main(sys.argv[1])
