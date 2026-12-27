# Round 2: Chained CPA on ML-KEM (Kyber) pointwise multiplication

## Problem

ML-KEM is the NIST post-quantum key encapsulation standard. It is designed to resist quantum computers, but a hardware implementation can still leak through power. During decryption the secret polynomial is multiplied with the ciphertext coefficient by coefficient. Given the power traces, the known ciphertext coefficients and the first two secret values, the task was to recover all 256 secret coefficients.

## Approach

1. **Timing:** correlating the known inputs with the traces showed one coefficient pair per clock cycle, at 4 samples per cycle.
2. **Leakage model:** using the two hint values, we tested which internal registers of the Montgomery multiplier leak.
3. **Chained CPA:** each guess (3329 options) is scored by the Hamming distance from the previous register value, so recovery proceeds one pair at a time. Odd coefficients are recovered first, then even ones.
4. **Cross-checks:** recovered values were re-scored on other registers and checked for repeating structure.

A wrong value early in such a chain can affect later steps, and a strong correlation alone does not prove a coefficient is correct.

## Contents
- `pwm_sca/` -- the attack package (`kyber.py`, `data.py`, `cpa.py`, `attack.py`)
- `run_attack.py` -- end-to-end driver
- `make_figures.py` -- regenerates every figure in `report.pdf` from `results/`
- `report.tex` / `report.pdf` -- the IEEE conference paper (double-column, 9pt)
- `results/` -- outputs of a full run: `sT_recovered.csv`, `verification.csv`,
  `chain_log.json`, `checkpoint.json`, `hint_validation.json`
- `figures/` -- the 4 PDF figures used in the report

## Reproducing the attack
```bash
pip install -r requirements.txt   # run these from this folder
python run_attack.py --data <folder containing the two challenge CSVs> --out run1
python make_figures.py run1            # optional, rewrites figures/
```
The driver checkpoints after every recovered coefficient
(`run1/checkpoint.json`), so if it is interrupted (or run with
`--budget <seconds>` to cap wall-clock time per invocation), simply run the
same command again to resume. The data files are `polynomials_U.csv` and
`cw305_traces_ML_KEM_PWM.csv` (not included). `results/` holds the saved
outputs of our run; use a new `--out` folder to redo the attack from scratch.
A full run takes about 3 minutes single-threaded.

## Result
**130 of the 256 coefficients were correct.** The attack outputs a candidate for
all 256, and `report.pdf` (as submitted) describes them all as recovered, so
read that claim with this score in mind.

`results/sT_recovered.csv` has 256 rows, `index,coefficient_primary,
coefficient_alt_kyber_omega`. The primary column is our submitted candidate
(period-64 secret, see report Section IV-G (hypotheses H1 and H2) for the one residual ambiguity
the dataset leaves open); the alternate column differs at 64 odd indices
(128-255) under the alternative hypothesis.

## Report
`report.pdf` is built with `pdflatex` (requires `texlive-publishers` for
`IEEEtran.cls`, plus `texlive-latex-extra`, `cite`, `booktabs`, `algorithm*`,
`listings`). Rebuild with:
```bash
pdflatex report.tex && pdflatex report.tex && pdflatex report.tex
```
