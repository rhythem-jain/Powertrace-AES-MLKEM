#!/usr/bin/env python3
"""End-to-end driver.

    python run_attack.py --data <folder with the two CSVs> --out results [--budget 240]

Resumable: state is stored in <out>/checkpoint.json, so a time-limited run
(--budget seconds) can simply be repeated until it reports DONE.
"""
import argparse, csv, json, os, sys, time
import numpy as np
from pwm_sca.data import load
from pwm_sca.cpa import Engine
from pwm_sca.attack import Attack


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="results")
    ap.add_argument("--budget", type=float, default=1e9, help="seconds per invocation")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    U, T = load(a.data, cache_dir=os.path.join(a.out, "cache"))
    print(f"loaded U{U.shape} T{T.shape}  ({time.time() - t0:.1f}s)")
    atk = Attack(Engine(U, T))
    if not os.path.exists(os.path.join(a.out, "hint_validation.json")):
        v = atk.validate_hints()
        json.dump(v, open(os.path.join(a.out, "hint_validation.json"), "w"), indent=1)
        print("hint validation:", v)
    done = atk.run(os.path.join(a.out, "checkpoint.json"), a.budget)
    if not done:
        print("PARTIAL - run again to resume"); return 1
    s = atk.vector()
    alt = s                                   # full Kyber omega table for all 128 pairs
    primary = s[:128] + s[:128]               # memory/ROM wrap after 64 pairs (see report)
    rows = atk.verify()
    with open(os.path.join(a.out, "verification.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["pair", "rho_odd", "rho_m0", "rho_out"]); w.writerows(rows)
    with open(os.path.join(a.out, "chain_log.json"), "w") as f:
        json.dump(atk.log, f)
    with open(os.path.join(a.out, "sT_recovered.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["index", "coefficient_primary", "coefficient_alt_kyber_omega"])
        for i in range(256): w.writerow([i, primary[i], alt[i]])
    weak = [r for r in rows[1:] if min(r[1:]) < 0.04]
    print("pairs with a register correlation < 0.04:", weak)
    print("DONE  s[0:6] =", primary[:6], " total %.0fs" % (time.time() - t0))
    return 0


if __name__ == "__main__":
    sys.exit(main())
