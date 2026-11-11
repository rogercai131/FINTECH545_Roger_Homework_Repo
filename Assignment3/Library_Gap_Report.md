# Library Gap Report: what Assignment 3 needed that `Library/` did not provide

This report lists every calculation in `Assignment3/code.ipynb` that had to be written inline. It also lists the places where an
existing Library function was used but did not fully fit. Each item says where it came up, what the notebook did, and a suggested
home in `Library/` that follows the package conventions:
- one file per topic
- DataFrame in and DataFrame out, with numpy inside
- option strings rather than booleans
- shared helpers in `utils.py`
- every function re-exported in `Risk_Library.py`

Priority means how often this kind of calculation comes up in the course:
- **High:** needed in several problems, or a basic building block.
- **Medium:** needed once, but standard.
- **Low:** specific to this assignment.

---

## 1. Missing calculations

### 1.1 Option pricing (`option_pricing.py`)

| Calculation | Used in | Notebook helper | Priority | Suggestion |
|---|---|---|---|---|
| Implied volatility (invert GBSM) | P1 (d) | `implied_vol` | **High** | `implied_volatility(option_type, price, S, K, T, r, q=0, model="gbsm")`, using Brent on `[1e-4, 5]`. Return NaN (or raise, by an option string) when the price is outside the no-arbitrage bounds: at or below the zero-vol value, or above the infinite-vol value. Later, `model="american"` can invert the tree. |
| European option on the binomial tree (with and without discrete dividends) | P2 (c, d) | `tree_discrete_div(..., american=False)` | **High** | Add `exercise="american" \| "european"` to the tree. Today the only European pricer is closed-form GBSM, so the tree cannot be checked against itself, and early-exercise premiums cannot be computed tree-vs-tree. |
| Fast discrete-dividend tree | P2 (all) | `tree_discrete_div` | **High** | Replace the per-node Python recursion in `_binomial_tree_value_with_discrete_dividends` with the vectorised version: all sub-trees at a dividend date priced at once as rows of a matrix, and parent prices from `prices[:, :-1] / u` instead of recomputing `u**j * d**k`. It gives identical values and is about 15x faster at N = 500 (about 2 s vs about 30 s per price on this machine). It also accepts an array of spot prices, so bump-and-reprice runs in one call. |
| Greeks with user-chosen bump sizes | P2 (e) | inline | Medium | Expose `delta_bump`, `gamma_bump` (absolute or relative, by option string) in `price_american_option`. The hard-coded `0.015*S` gamma bump hides the fact that tree gamma does not converge as the bump shrinks. |
| Sensitivity to each discrete dividend | P2 (f) | inline | Low | `dividend_sensitivities(...)`: central differences in each dividend amount. |
| Early-exercise boundary just before a dividend | P2 (g) | inline (`brentq`) | Low | `exercise_boundary_before_dividend(...)`: solve S − K = continuation(S − D). |
| Put–call parity check against a bid–ask band | P1 (a) | inline | Medium | `put_call_parity_check(calls, puts, S, T, r, q)` returning gap, band and flag per strike. Useful for cleaning any option chain before fitting IVs. |

### 1.2 Option portfolios and VaR (`portfolio_risk.py` / `risk_metrics.py`)

| Calculation | Used in | Notebook helper | Priority | Suggestion |
|---|---|---|---|---|
| Value a book of stock + options at an array of prices, with time decay | P3 | `book_value` | **High** | `option_portfolio_value(positions_df, S, r, days_elapsed=0, day_count=255)`. The input DataFrame has the course's `Portfolio, Type, Strike, DaysToExpiry, ImpliedVol, Holding` layout. Vectorised over S, because GBSM is elementwise. |
| Aggregate position Greeks of a book | P3 (a) | `book_greeks` | **High** | `option_portfolio_greeks(positions_df, S, r, ...)`, returning value, delta, gamma, theta (per year and per day). |
| Delta-normal VaR/ES from a **given** σ and dollar delta | P3 (d) | inline | **High** | `var_from_params(sigma, mu=0, distribution="normal", alpha=...)`, plus an ES twin. `calculate_var` always fits σ from a return series, so it cannot take a σ scaled to 10 days or a position σ (same gap as in Assignment 2). |
| Monte Carlo full-revaluation VaR/ES for an option book | P3 (e) | inline | **High** | `simulate_option_portfolio_var_es(positions_df, returns_dist, horizon, n_sims, seed)`: simulate daily returns from a fitted distribution, compound, revalue, report mean, VaR, ES. Should reuse `fit_normal_distribution` / `fit_t_distribution`. |
| Delta-gamma-theta P&L approximation | P3 (g) | inline | Medium | `delta_gamma_pnl(dS, delta, gamma, theta, dt)`, for comparison with full revaluation. |
| Multi-day compounding of simulated t returns | P3 (e) | inline | Medium | Extend `simulation.py` with `simulate_t(...)` / `simulate_returns(dist, params, size, horizon, compound=True)`. Only `simulate_normal` exists. |

### 1.3 Regression and model selection (`distributions.py` / new `regression.py`)

| Calculation | Used in | Notebook helper | Priority | Suggestion |
|---|---|---|---|---|
| OLS with standard errors, t-stats, R², AICc | P4 (e), P5 (a, c) | `ols` | **High** | `ols_regression(y, X, output="table")` returning coefficients, SE, t, R², AICc and residuals. `fit_t_regression` exists, but it gives MLE point estimates only, with no standard errors. CAPM and factor models need inference. |
| Generic AICc (any log-likelihood, k parameters) | P3 (c), P5 (c) | `aicc` | **High** | Make `distributions._aicc` public, and add `normal_distribution_aicc(data)` to match `t_distribution_aicc`. Today the normal-vs-t comparison needs inline code for the normal side. |
| Decompose a change in alpha across models into factor contributions | P5 (f) | inline | Low | `alpha_change_attribution(y, X_small, X_big)`, an exact identity for OLS with an intercept. |

### 1.4 Portfolio construction (`portfolio_optimization.py`)

| Calculation | Used in | Notebook helper | Priority | Suggestion |
|---|---|---|---|---|
| Unconstrained tangency portfolio (closed form) | P4 (c) | inline | Medium | `tangency_weights(cov, mu, rf)`: w ∝ Σ⁻¹(μ − r_f). It serves as a check on the SLSQP result with wide bounds (they agreed to 6 decimals). |
| Efficient frontier (min variance for a target return, with bounds) | P4 (c) | `min_var_long_only` | **High** | `efficient_frontier(cov, mu, n_points, lower_bound, upper_bound)` returning (vol, mean, weights). |
| Sharpe ratio of a return series (annualised) | P4 (a, d), P5 (a) | inline | **High** | `sharpe_ratio(returns, rf, periods_per_year)`. `calculate_max_sharpe_weights` maximises it but never returns it. |
| Bootstrap of optimiser weights | P4 (h) | inline | Medium | `bootstrap_weights(returns, optimiser, n_boot, seed)` returning the weight distribution. |
| Standard error of mean returns | P4 (h) | inline | Low | Could sit in `moments.py`: σ/√T with a CI. |

### 1.5 Data loading (`utils.py` or new `data.py`)

| Calculation | Used in | Notebook helper | Priority | Suggestion |
|---|---|---|---|---|
| Fama–French daily factor loader | P5 | inline | Medium | `load_fama_french(paths)`: strips header whitespace (the momentum file's column is `"Mom   "`), parses `YYYYMMDD`, divides by 100, inner-joins the files. |

---

## 2. Library functions used, and how well they fit

| Function | Used in | Fit | Note |
|---|---|---|---|
| `price_european_option` | P1–P3 | Good | Used for all GBSM values, vega, delta, gamma and theta. Theta is per year with the calendar-time sign. Problem 3 needed theta per trading day, so it was divided by 255 by hand. Consider a `theta_unit="year" \| "day"` option with a day-count parameter. |
| `price_american_option` | P2 | Correct but slow | Used for the no-dividend American prices and as the reference to validate the vectorised tree (identical at N = 100). It was not usable for the convergence and bump studies (see 1.1). |
| `return_calculate` | P3 | Good | |
| `first_four_moments` | P3, P4 | Good | |
| `fit_normal_distribution`, `fit_t_distribution`, `t_distribution_aicc` | P3 | Good | Normal AICc missing (see 1.3). |
| `calculate_var`, `calculate_es` (`method="historical"`) | P3, P4 | Good | The historical method added after Assignment 2 worked directly on simulated P&L vectors and on portfolio return series. |
| `calculate_var`, `calculate_es` (normal, analytical) | P4 (d) | Good | Fits mean and sd from the series. Right for "a normal with the same mean and sd". Not usable for delta-normal (see 1.2). |
| `calculate_max_sharpe_weights` | P4 (c, h) | Good | Per-asset bounds made the PUTW ≤ 20% cap a one-liner. It does not return the achieved Sharpe ratio or volatility. |
