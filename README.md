# PowerTrace: Side-Channel Attacks on AES-128 and ML-KEM (Kyber)

Correlation power analysis (CPA) work by **Team Imperial X** for the IIT Kanpur Innovation Challenge on Hardware Security.

Rhythem Jain, Siddharth Vishwakarma, Shaswat Singh
Department of Mechatronics Engineering, Jabalpur Engineering College (JEC), Jabalpur

## Overview

A chip's power consumption depends on the data it is processing. Side-channel analysis uses this: instead of breaking the cipher mathematically, we guess a small part of the secret key, predict the power each guess would cause, and keep the guess that correlates best with the measured traces. This repository applies that idea to two hardware targets, one classical and one post-quantum.

## Problem statements

### Round 1: AES-128 protected by a fake key

- **Target:** an AES-128 core that computes its final round with a decoy key, then corrects the result through a lookup table so the ciphertext is still standard AES.
- **Given:** 100,000 rows, each a ciphertext and 200 power samples. No plaintext.
- **Task:** recover the key that a last-round CPA converges on and, as a bonus, the real AES key.
- **Challenge:** the countermeasure is designed to lead an attacker to the wrong key.

### Round 2: ML-KEM (Kyber) pointwise multiplication

- **Target:** the pointwise multiplication of the secret polynomial with the ciphertext during decryption, on a ChipWhisperer CW305 FPGA.
- **Given:** 30,001 power traces of 1,500 samples, the 256 known ciphertext coefficients for each trace, and the first two secret coefficients as a hint.
- **Task:** recover all 256 coefficients of the secret polynomial (each modulo 3329).
- **Challenge:** beyond the first pair, the usable leakage depends on the previous coefficient, so they have to be recovered as a chain.

## Highlights

- Cleared Round 1 and were among the 20 shortlisted for Round 2
- The only shortlisted entry from Madhya Pradesh
- Explained our solution to the judges, professors from IIT Kanpur
- Attended the 3-day Hardware Security Bootcamp at IIT Kanpur

## Results

| Round | Target | Result | Details |
|---|---|---|---|
| 1 | AES-128 with a fake-key final round | All 16 bytes of the round-10 key targeted by CPA (the **fake** key in our report) recovered. AES master key **not** recovered. | [round1-aes-cpa](round1-aes-cpa/) |
| 2 | ML-KEM (Kyber) pointwise multiplication on CW305 FPGA | **130 of 256** secret coefficients correct | [round2-mlkem-cpa](round2-mlkem-cpa/) |

![Round 1: correlation for all 256 guesses of each key byte](round1-aes-cpa/correlation_grid.png)

## Setup

```bash
pip install -r requirements.txt
```

Run instructions are in each round's README.

## Data

The challenge datasets are **not included** in this repository. They were provided by the challenge organisers.
