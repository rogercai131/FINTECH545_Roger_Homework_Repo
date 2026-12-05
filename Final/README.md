# FinTech 545 — Final Exam (Take Home)

My solution to the take-home part of the final: options on ABC, the risk of a stock-and-option book, a Fama–French factor
model with portfolio construction and attribution, and risk parity on a simulation. The exam is graded on the numbers in the
answer sheet. This README explains how to run the code and how each number was produced.

## Contents

| File | What it is |
|---|---|
| `final.ipynb` | **Main file.** All code, labelled by problem and part (`# Problem 2(c)` etc.). Writes the answer sheet. |
| `hc436_cai.csv` | **The filled answer sheet** (written by the notebook). |
| `answer_sheet.csv` | The blank answer sheet from the exam (the notebook reads it as a template and leaves it unchanged). |
| `problem1.csv`, `problem2.csv`, `problem2_holdings.csv`, `problem3_insample.csv`, `problem3_outsample.csv` | Exam data. |
| `Library/` | My risk library (a copy of the course-long `Library/` package), imported by the notebook through a relative path. |
| `verify_answers.py` | Independent check of every answer, not part of the graded solution (see *Verification*). |
| `Library_Gap_Report.md` | Calculations the Library is missing, which were written inline in the notebook. |
| `requirements.txt` | Package versions used. |
| `Final.pdf` | The exam. |

## How to run

**Environment:** Python 3.12.3, numpy 2.5.3, pandas 3.0.5, scipy 1.18.1, and Jupyter (nbconvert 7.17.1, ipykernel 7.3.0).

```bash
cd Final                                   # this folder; all data files are read by relative name
pip install -r requirements.txt            # if needed
jupyter nbconvert --to notebook --execute --inplace final.ipynb
```

Or open `final.ipynb` and use **Run All** on a fresh kernel. A full run takes about 6 seconds and writes the answer sheet to the
file named by `ANSWER_FILE` in the first code cell.

The folder runs on its own. The notebook puts `./Library` at the front of `sys.path`, so it never uses files outside this
folder.

**Reproducibility:** every simulation uses `SEED = 545` and `N_PATHS = 100,000` five-day paths (the exam asks for at least
10,000). Re-running gives exactly the same numbers.

## Method by problem

Conventions follow the exam: arithmetic returns, 255 days per year, r = 4.5% (continuously compounded for options, 0.045/255
daily), sample covariances divided by n − 1, and VaR/ES at 5% reported as positive losses. ES is the average loss at or
beyond the VaR.

**Problem 1: Options on ABC** (S = 100, T = 30/255)

- (a) Implied vols: Brent root-finding on the GBSM price with b = r.
- (b) Put–call parity residual: C − P − (S − Ke^{−rT}).
- (c) CRR tree with N = 30, at the 100 call's IV. The dividend case uses the non-recombining method: at each step-15 node the
  value is max(exercise at the pre-dividend price, a new 15-step tree from price − 1.50).
- (d) Closed-form GBSM Greeks, each option at its own IV, summed over +200 shares, +200 × 95 put and −200 × 110 call. Theta is
  the change in value per year of time passing. Vega is per 1.00 of vol. The hedge is −round(book delta).

**Problem 2: Book risk** (5-day horizon, valued at the last prices)

- (a) Normal (sample mean, sample SD) versus a t fitted by MLE, picked by AICc with k = 2 and k = 3. The mean is not removed.
- (b) Gaussian copula correlation ρ = sin(πτ/2), with Kendall's τ computed on U = F(r).
- (c) 100,000 paths × 5 independent days drawn from the copula and mapped back through each stock's chosen inverse CDF. Daily
  returns are floored at −100% and compounded. Stocks are worth P₀(1 + R₅). Options are fully revalued with GBSM at 25/255
  years with unchanged IVs. VaR and ES are taken from the simulated P&L.
- (d) Delta-normal VaR: z₀.₉₅ √(δ′(5Σ)δ), using dollar deltas with ABC = book delta × $100, and a zero mean.
- (e) The hedge of −107 ABC shares is added and the same paths as (c) are reused, so the only difference is the hedge.

**Problem 3: Factor model**

- (a) OLS of r − r_f on [1, Mkt_RF, SMB, HML]. d_i = SSE/(T − 4). Systematic share = b′F_s b / (b′F_s b + d), with F_s the
  sample factor covariance.
- (b) EW factor covariance (λ = 0.97, weights ∝ (1−λ)λ^{T−t}, normalised, weighted mean removed). Σ = 255(BFB′ + D).
- (c) Long-only, fully invested max-Sharpe portfolio (r_f = 0.045) and equal-volatility-contribution risk parity, both on Σ.
- (d) Ex-ante variance shares: factor k = b_{p,k}(F b_p)_k, idiosyncratic = Σw_i²d_i, each divided by w′(BFB′ + D)w.
- (e) Buy-and-hold weights that drift with returns. Daily factor weights are w_t′B. Alpha = R_p − Σ(factor weight × factor
  return), so it includes r_f. Daily contributions are linked with Carino. Vol attribution = slope on R_p × σ(R_p).

**Problem 4: Risk parity on the 2(c) simulation** (four stocks' 5-day returns, no options)

- (a) ES risk parity. Component ES by forward difference, CES_i = w_i[ES(w + e·1_i) − ES(w)]/e with e = 10⁻⁶. SLSQP minimises
  the spread of the CES_i over long-only, fully invested weights.
- (b) Volatility risk parity on the sample covariance of the simulated returns, then each stock's CES_i/ES as in (a).

## Checkpoints from the exam

| Checkpoint | Exam | This solution |
|---|---|---|
| IV of the 100 call | ≈ 0.28 | 0.2800 |
| Book delta | ≈ 107 shares | 107.13 |
| Stock / option value of the book | $86,021 / $172.56 | $86,021.09 / $172.56 |
| S01 market beta | ≈ 1.13 | 1.1303 |

## Verification

`verify_answers.py` recomputes all 184 answers **without the Library**, using different code for each step:

- its own GBSM;
- an explicit-loop CRR tree with the dividend branch;
- finite-difference Greeks;
- its own t MLE from several starting points;
- OLS by the normal equations;
- a hand-built EW covariance;
- convex reformulations for max Sharpe and risk parity;
- a hand-written attribution loop;
- a different ES risk parity algorithm (fixed-point iteration).

It then compares each value with the answer sheet. Run it with `python verify_answers.py [sheet.csv]`; it takes about 30 seconds.

Results:

- **Deterministic answers** (1a–1d, 2a, 2b, 2d, all of Problem 3): agree within **0.05% relative**. The largest gap is the t
  location for XYZ: 0.000500233 vs 0.000500000, which is just optimiser tolerance.
- **Simulation answers** (2c, 2e, Problem 4): the check uses its own simulation code and a different seed, so these agree only
  up to Monte Carlo noise, about 0.3–1.6%.
  - One 100,000-path run has a relative standard deviation of about 0.5%.
  - Averaged over 10 seeds, the Library simulation and the independent one agree within about 0.3%, so there is no bias.
  - The seed-545 numbers are within about 2 standard deviations of those averages.

## Notes on specific answers

- **1(b):** only K = 90 breaks parity, with a residual of −0.35. The 90 put is overpriced (IV 0.380 vs 0.340 for the call). The
  other residuals are about −1e-5, which is just rounding in the quoted prices.
- **1(c):** with no dividend, the American call (4.058) should equal the European call (4.090). The gap comes from using only
  N = 30 steps.
- **2(a), XYZ and QRS:** their returns look normal, so the t likelihood keeps rising as ν → ∞. The t fit collapses to the
  normal (same location and scale), and AICc picks **Normal**. The reported ν (10⁶–10⁷) is arbitrary: any very large value
  describes the same distribution, and a different optimiser stops at a different large number (the check script got about
  10¹³).
- **2(c):** the options alone have a VaR of about $609, but they **lower** the total book's VaR from about $3,372 to about $2,939.
  The long 95 puts pay off in the paths where ABC falls.
- **3(c):** S08's max-Sharpe weight is exactly 0, because S08 sits at the long-only bound.
- **4(b):** volatility parity gives the fat-tailed stocks (ABC, LMN) about 26% of the ES each, and the normal stocks
  (XYZ, QRS) about 24%. ES parity corrects this by giving ABC and LMN less weight.

## Library use

Library functions are used wherever they fit:

- option pricing: GBSM and the American tree;
- returns, Normal and t fits, and AICc;
- Kendall correlation and the copula simulation;
- sample and EW covariance;
- historical VaR/ES;
- max Sharpe and risk parity;
- ex-post factor attribution.

Everything else is written inline and tagged *(inline: not in Library)* in the notebook. `Library_Gap_Report.md` lists the
12 missing calculations with suggested function signatures.

## Before submitting

1. The answer sheet is already named `hc436_cai.csv` (`ANSWER_FILE` in the first code cell).
2. Zip the whole `Final/` folder as `hc436_cai.zip` and email it to the TAs and the professor.
3. Do not commit this folder to the repository until everyone has finished the exam.
