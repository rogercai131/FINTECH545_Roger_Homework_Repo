# Assignment 3

Solutions for FINTECH545 Assignment 3 (Options, Option Risk, and Portfolio Construction):

- **Q1:** implied volatility from a dirty option chain (put–call parity, vega, the smile).
- **Q2:** American options with discrete dividends on a non-recombining binomial tree.
- **Q3:** VaR and ES of four option books: delta-normal vs full-revaluation Monte Carlo.
- **Q4:** a max-Sharpe portfolio that loads up on a put-writing strategy.
- **Q5:** CAPM vs Fama–French vs Carhart alphas for two funds.

## Contents

- `code.ipynb`: the notebook with all code, plots, and the full Predict / Fit / Reconcile write-up for every question.
- `Answers.md` / `Assignment3_Answers.pdf`: the written answers (the submitted PDF), built from `Answers.md`.
- `figures/`: plots saved by the notebook and embedded in the answers.
- `problem1.csv`, `problem3.csv`, `problem3_portfolios.csv`, `problem4.csv`, `problem5.csv`,
  `F-F_Research_Data_Factors_daily.CSV`, `F-F_Momentum_Factor_daily.CSV`: the data sets.
- `requirements.txt`: pinned package versions used to produce the results.
- `Library_Gap_Report.md`: which calculations had to be written inline because the shared `Library/` package lacks them.
- `pdf_header.tex`, `table_size.lua`: used only when building the PDF.
- `Assignment 3.pdf`: the assignment questions.

**Dependency on `Library/`.** The notebook imports functions from the repo's shared `Library/` folder (one level up). It does this
by adding `../Library` to `sys.path` in its first code cell. The notebook therefore has to be run **from inside this repo**, with
`Assignment3/` as the working directory. Copying the `Assignment3/` folder on its own will not work.

## How to run

1. **Get the code and data.** From the repo root:

   ```bash
   git clone <this-repo-url>
   cd FINTECH545_Roger_Homework_Repo/Assignment3
   ```

2. **Create and activate a virtual environment.** Python 3.12 was used originally; 3.10+ should work.

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate      # Windows: .venv\Scripts\activate
   ```

3. **Install dependencies:**

   ```bash
   pip install -r requirements.txt
   ```

4. **Run the notebook.** You can open it interactively:

   ```bash
   jupyter lab code.ipynb
   ```

   then choose *Run → Run All Cells*. Or you can reproduce it non-interactively from the command line. This re-executes every
   cell top to bottom, overwrites the saved outputs in place, and rewrites the plots in `figures/`:

   ```bash
   jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1200 code.ipynb
   ```

   A full run takes about **2–3 minutes**. Most of that is Problem 2: binomial trees with N = 500 steps, repriced for every
   bump and every dividend sensitivity. Run the cells **in order**, because later problems reuse helpers defined earlier
   (`aicc`, `ols` and `var_es_from_pnl` in the setup cells, and `price_european_option` throughout).

## Reproducibility

- Every number in `Answers.md` / `Assignment3_Answers.pdf` is printed by a cell in `code.ipynb`. Each problem is a section
  (`# Problem 1` … `# Problem 5`), and each cell is labelled with the question letter it answers.
- The two random procedures use a fixed seed (`SEED = 545`): the 100,000-path Monte Carlo in Problem 3(e) and the 1,000-sample
  bootstrap in Problem 4(h). Re-running gives the same numbers.
- Conventions chosen where the assignment leaves room are commented in the code, mainly:
  - **P1:** T = 35 calendar days / 365. Vega is evaluated at each quote's own mid IV. A one-cent IV move is reported in vol points.
  - **P2:** the discrete-dividend tree is our own vectorised version of the course's non-recombining tree. It matches
    `Library.price_american_option` to machine precision at N = 100 (checked in the notebook). The Library version is too slow
    for the bump studies, and it has no European mode. Main results use N = 500. The early-exercise premium is reported both
    against GBSM and tree-vs-tree.
  - **P3:** T = trading days / 255, and Library theta (per year) is divided by 255 to get theta per day. Returns are simulated
    with location 0 (zero expected return), compounded over 10 days, and every position is fully revalued with 10 fewer days to
    expiry. Delta-normal uses the sample σ.
  - **P4:** monthly risk-free = 3%/12. Sharpe ratios are annualised by √12. VaR/ES are "absolute" (measured from zero, including
    the mean).
  - **P5:** factor files are divided by 100. Daily figures are annualised with 252 days. "Last 10 years" means 2014-10-01 to
    2024-09-30. Expected return = RF + Σβλ (+ α). OLS standard errors are the classical (homoskedastic) ones.

## Rebuilding the answers PDF (optional)

`Assignment3_Answers.pdf` is generated from `Answers.md` with [pandoc](https://pandoc.org) and XeLaTeX (needs the DejaVu fonts):

```bash
pandoc Answers.md -o Assignment3_Answers.pdf --pdf-engine=xelatex --lua-filter table_size.lua -H pdf_header.tex \
  -V mainfont="DejaVu Serif" -V monofont="DejaVu Sans Mono" -V mathfont="DejaVu Math TeX Gyre" \
  -V fontsize=10pt -V geometry:margin=0.9in -V colorlinks=true -f markdown-implicit_figures
```

Run the notebook first if you want the embedded plots in `figures/` regenerated.
