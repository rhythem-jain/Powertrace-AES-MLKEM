# Round 1: CPA on AES-128 with a fake-key countermeasure

## Problem

An iterative AES-128 core replaces its round-10 key with a fake one. A small precomputed lookup table then cancels the fake key, so the output is still correct AES under the real key. A standard CPA attack on the last round should therefore land on a key the device never effectively uses. We had only ciphertexts and power traces.

## Approach

1. **Leakage model:** the number of bits that flip (Hamming distance) when the state register changes from the round-9 state to the ciphertext.
2. **Correlation:** all 256 guesses for each of the 16 key bytes against all 200 samples, using Pearson correlation.
3. **Wiring check:** the task did not say whether ShiftRows or its inverse matched the register wiring, so the script tests both on the data.
4. **Validation:** the code was tested on synthetic traces with a known key before we trusted the results.
5. **Bonus search:** we tried second-best guesses, secondary peaks, a whole-window scan, register carry-over between traces and window sums. None revealed a second key.

A joint search over rounds 10 and 9 was estimated to be far beyond our hardware, so we did not run it.

## Run

```bash
python solve_cpa.py /path/to/Round10_traces.csv
```

The script writes `results.txt`, `correlation_grid.png` and `traces_needed.png` to the current folder, replacing the copies here.

## Results

- Data: 100,000 traces of 200 samples each
- Recovered fake round-10 key: `91dec068e3face4599ce38f420863a30`
- All 16 bytes ranked first from the 2,000-trace checkpoint (counts between 1,000 and 2,000 were not tested)
- Peak correlations of 0.12 to 0.18, at sample 49 or 50
- Real key: **not recovered** after five approaches

![Rank of the recovered key byte against number of traces](traces_needed.png)

Full method and limitations: [report.pdf](report.pdf)
