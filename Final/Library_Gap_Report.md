# Final Exam — Library Gap Report

Calculations in `final.ipynb` that were written inline because `Library/` has no function for them. Each one is tagged
*(inline: not in Library)* in the notebook.

## What the Library did cover

| Exam part | Library function |
|---|---|
| 1(a), 1(d), 2(c) | `price_european_option` (GBSM value + closed-form Greeks; works on a NumPy array of prices too) |
| 1(c) | `price_american_option` (CRR tree; the discrete-dividend method matches the exam's non-recombining tree exactly) |
| 2 | `return_calculate` (arithmetic returns) |
| 2(a) | `fit_normal_distribution`, `fit_t_distribution`, `t_distribution_aicc`, `utils.aicc` |
| 2(b) | `kendall_correlation_matrix` (sin(πτ/2) + PSD repair) |
| 2(c) | `simulate_copula` (Gaussian copula, Normal/t marginals per stock, Kendall correlation) |
| 2(c), 2(e), 4 | `calculate_var` / `calculate_es` with `method="historical"` (used on dollar P&L and portfolio return vectors) |
| 2(d), 3(a), 4(b) | `covariance_matrix` |
| 3(b) | `ew_covariance_matrix` (λ weights, weighted mean removed) |
| 3(c), 4(b) | `calculate_max_sharpe_weights`, `calculate_risk_parity_weights` |
| 3(e) | `return_attribution` with `factor_returns`/`betas` (drifting weights, Carino linking, alpha residual, vol attribution) |

## Missing calculations

| # | Calculation | Exam part | Suggested home / signature |
|---|---|---|---|
| 1 | **Implied-volatility solver**: invert GBSM for σ given a market price (Brent root-find) | 1(a) | `option_pricing.implied_volatility(option_type, S, K, T, r, price, q=0)` |
| 2 | **Put–call parity residual** C − P − (S e^{−qT} − K e^{−rT}) | 1(b) | `option_pricing.put_call_parity_residual(call, put, S, K, T, r, q=0)` |
| 3 | **Book Greeks**: sum quantity × per-contract Greeks over options plus stock (delta 1 per share); delta-hedge share count | 1(d), 2(e) | `option_pricing.portfolio_greeks(positions_df, S, r)` → Series; `hedge_shares(book_delta)` |
| 4 | **Normal AICc** (only `t_distribution_aicc` exists) and a generic "fit Normal and t, pick the lower AICc" helper | 2(a) | `distributions.normal_distribution_aicc(data)`, `distributions.select_distribution(data, candidates=("normal","t"))` |
| 5 | **Multi-day simulation**: draw *h* independent daily copula vectors per path, floor returns at −100%, compound to an *h*-day return | 2(c) | `simulate_copula(..., horizon=h, floor=-1.0)` or `simulation.compound_paths(daily, horizon)` |
| 6 | **Full-revaluation option-book P&L** under simulated underlying prices, with reduced time to expiry and fixed IVs | 2(c), 2(e) | `portfolio_risk.option_book_pnl(positions_df, S0, S_sim, T_now, T_later, r)` |
| 7 | **Delta-normal VaR** from dollar deltas and a covariance matrix, z·√(δ′Σδ) (horizon scaling, zero mean) | 2(d) | `portfolio_risk.delta_normal_var(dollar_deltas, cov, alpha=0.05, horizon=1)` |
| 8 | **OLS factor regression**: betas, alpha, residuals, residual variance SSE/(T−k−1). Only `fit_t_regression` exists | 3(a) | `regression.ols_factor_model(stock_returns, factor_returns, rf=0)` → betas, alphas, resid_var |
| 9 | **Factor-model covariance** Σ = BFB′ + D (optionally annualised) and each stock's systematic share of variance | 3(a), 3(b) | `covariance.factor_model_covariance(B, F, d, scale=1)`; `systematic_share(B, F, d)` |
| 10 | **Ex-ante variance decomposition** of a portfolio: b_p = B′w, factor parts b_{p,k}(F b_p)_k, idiosyncratic Σw_i²d_i | 3(d) | `attribution.ex_ante_factor_decomposition(w, B, F, d)` |
| 11 | **Portfolio ES on a fixed scenario matrix** for given weights, and **component ES** by forward difference (e = 1e−6) | 4(a), 4(b) | `risk_metrics.portfolio_es(scenarios, w)`, `risk_metrics.component_es(scenarios, w, e=1e-6)` |
| 12 | **ES risk parity**: long-only weights with equal component ES. `calculate_risk_parity_weights` is volatility-only | 4(a) | `portfolio_optimization.calculate_es_risk_parity_weights(scenarios, alpha=0.05)` |

## Other observations

- **`fit_t_distribution` has no cap on ν.** When the data are normal (XYZ and QRS here), `scipy.stats.t.fit` lets ν run off to
  10⁶–10⁷. The fit is still right (it collapses to the normal), but the reported ν is arbitrary. Two possible fixes: an
  optional upper bound on ν, or a flag when ν is effectively infinite.
- **`price_american_option` maps dividend days to steps with `round(day / total_days * num_steps)`.** The exam's
  "step 15 of 30" maps exactly when `day_per_year=255`, but other choices could round to a different step without warning. A
  `dividend_steps=` argument would remove that ambiguity.
- **`calculate_var` / `calculate_es` (historical) work on any 1-D vector**, including dollar P&L, but the docstrings describe
  them only for returns. Worth documenting.
- **The `Library/` folder had to be copied into `Final/`** so the submission runs by itself. The repo setup (a `.pth` file in the
  venv) only works on this machine. A pip-installable package would be the cleaner fix if the Library ever needs to travel.
