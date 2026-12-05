# Final Oral Exam — Prep Sheet

Five minutes with the professor and a TA, on **my own results and the methods behind them**. Expect them to pick a number from
my answer sheet and ask "how did you get this?" or "why is it this size?". Each section below gives what I did, the numbers to
know, why they look the way they do, and likely questions with short answers.

**How to answer:** start with the method in one sentence, then the number, then the intuition. Example: "I simulated 100,000
five-day paths from a Gaussian copula, revalued everything, and took the 5% tail. The total VaR is about $2,940, lower than the
stocks alone, because the long 95 puts pay off on exactly the paths where ABC falls."

---

## 30-second overview (if they ask "walk us through it")

1. **Options:** backed out implied vols with GBSM, checked put–call parity (only K = 90 breaks), priced American options on a
   30-step CRR tree with and without a discrete dividend, then computed the collar's Greeks and the delta hedge (sell 107 shares).
2. **Book risk:** fitted Normal vs t per stock by AICc, joined the stocks with a Gaussian copula (correlation from Kendall's τ),
   simulated 5-day P&L with full option revaluation, and compared that with delta-normal VaR and with the delta-hedged book.
3. **Factor model:** Fama–French 3-factor OLS, a factor-model covariance with EW factor covariance, max-Sharpe and risk-parity
   portfolios, an ex-ante factor variance split, and an out-of-sample ex-post attribution with Carino linking.
4. **Risk parity on the simulation:** ES risk parity with finite-difference component ES, compared with volatility risk parity.

All of it is in `final.ipynb`. Library functions are used where they fit and the rest is inline. The seed is fixed (545) with
100,000 paths. An independent re-implementation (`verify_answers.py`) matches every deterministic answer within 0.05%.

---

## Problem 1 — Options on ABC (S = 100, T = 30/255, r = 4.5%, b = r)

### 1(a) Implied vols
- **Method:** root-find σ so that GBSM price = market price (Brent's method). GBSM with b = r is plain Black–Scholes with no
  dividend.
- **Numbers:** a smile. About 0.40 at K = 85, falling to 0.275 at K = 105 (the minimum), then up to 0.30 at K = 115. The 100
  call is **0.2800** (the checkpoint).
- **The anomaly:** call and put IVs match at every strike **except K = 90**: call 0.340, put **0.380**. The 90 put is overpriced.

**Likely questions**
- *Why should call and put IVs be equal at the same strike?* European put–call parity, C − P = S − Ke^{−rT}, holds whatever the
  model. Since C − P doesn't depend on σ, one σ must price both. Different IVs mean the prices break parity.
- *Why a root-finder, not a formula?* BSM can't be inverted for σ in closed form. But price is strictly increasing in σ
  (vega > 0), so there is exactly one root and Brent's method finds it reliably.

### 1(b) Put–call parity residual C − P − (S − Ke^{−rT})
- **Numbers:** about **−1e-5** at every strike except **K = 90: −0.350**.
- **Interpretation:** −1e-5 is just rounding in the 4-decimal quoted prices. At 90 the put is about $0.35 too expensive
  relative to the call. That is the same anomaly as 1(a), seen in dollars instead of vol.

**Likely questions**
- *Is there an arbitrage at K = 90?* In principle yes. C − P is too low, so sell the put, buy the call, short the stock and lend
  Ke^{−rT}. That locks in about $0.35 per share, before transaction costs and the bid–ask spread.

### 1(c) American options, CRR tree, N = 30, σ = 0.2800

| | No dividend | $1.50 dividend at step 15 | European (GBSM) |
|---|---|---|---|
| Call | **4.0579** | **3.5284** | 4.0896 |
| Put | **3.5770** | **4.4037** | 3.5616 |

- **Tree:** Δt = T/30, u = e^{σ√Δt}, d = 1/u, p = (e^{rΔt} − d)/(u − d). Discount by e^{−rΔt}. At every node, value =
  max(exercise now, discounted expected value).
- **Dividend (non-recombining):** at each of the 16 nodes at step 15, value = max(exercise at the **pre-dividend** price,
  value of a **new 15-step tree** started at price − 1.50). Then roll back to time 0 as usual. It's non-recombining because
  subtracting a fixed $1.50 breaks the u·d = d·u symmetry, so the up–down and down–up paths no longer meet.

**Why the numbers look like this**
- *No-dividend American call (4.058) below the European call (4.090)?* With no dividend, early exercise of a call is never
  optimal, so American = European in theory. The gap is **tree discretization at only N = 30**. As N grows the tree value
  converges: N = 100 → 4.080, N = 500 → 4.0877, N = 2000 → 4.0891 → 4.0896.
- *American put (3.577) above the European put (3.562)?* Early exercise of a put can be optimal deep in the money: you get K
  now and earn interest on it. The early-exercise premium is small because there are only 30 days.
- *Dividend lowers the call by about $0.53 and raises the put by about $0.83?* The stock drops $1.50 on the ex-date, which
  hurts calls and helps puts. The call loses less than $1.50 because (i) the drop happens partway through and the option's
  delta is below 1, and (ii) the holder can exercise just before the dividend to capture it. The put gains because the price
  drop moves it toward the money.

**Likely questions**
- *Why exercise "before the dividend at the pre-dividend price"?* That's the only moment early exercise of a call can make
  sense: you exercise to receive the dividend. After the ex-date the stock is $1.50 lower.
- *Why grow a new tree instead of adjusting the stock price?* A cash dividend is a fixed dollar amount, not a percentage, so the
  tree stops recombining. The Week-7 method handles that exactly by starting a fresh tree from every post-dividend node.
- *How did you check the tree?* The Library's tree and an independent explicit-loop tree in `verify_answers.py` agree exactly.

### 1(d) Collar: +200 shares, +200 × 95 put, −200 × 110 call (closed-form GBSM, each option at its own IV)

| | 95 Put (1 contract) | 110 Call (1 contract) | **Book** |
|---|---|---|---|
| Delta | −0.274 | 0.190 | **107.13** = 200 − 54.8 − 38.0 |
| Gamma | 0.0323 | 0.0279 | **0.875** = 200(0.0323 − 0.0279) |
| Vega | 11.43 | 9.31 | **423.2** |
| Theta (per year) | −13.29 | −12.03 | **−252.0** |

**Hedge: −107 shares** (sell 107), since round(107.13) = 107.

**Why the numbers look like this**
- **Delta:** the stock gives +200. The long puts subtract 200 × 0.274 = 54.8. The short calls subtract 200 × 0.190 = 38.0.
  The collar cuts the stock's exposure roughly in half.
- **Gamma and vega are small but positive:** the long 95 put is closer to the money (more gamma and vega) than the short 110
  call, so the long option wins.
- **Theta is negative:** the long put loses more value to time decay than the short call gains.
- Units: vega is per 1.00 of vol, so a 1-point (0.01) rise in vol is worth about +$4.23. Theta per year means about
  −252/255 ≈ −$0.99 per trading day.

**Likely questions**
- *Why closed-form Greeks rather than tree Greeks?* The options are European, and the exam asked for GBSM closed forms.
- *After the hedge, is the book risk-free?* No. It's only first-order neutral. Gamma (+0.875) and vega (+423) remain, and so do
  the other three stocks, which matter most (see 2e).
- *What does positive gamma mean for the hedge?* As ABC rises, delta increases, so you'd need to sell more shares. A
  positive-gamma book gains from large moves in either direction.

---

## Problem 2 — Risk of the stock + option book (5-day horizon)

**Book:** 200 ABC, 400 XYZ, 120 LMN, 150 QRS = **$86,021 in stock**. Options +200 × 95P, −200 × 110C = **$172.56**.

### 2(a) Normal vs t by AICc

| | Normal μ / σ | t μ / scale / ν | Choice |
|---|---|---|---|
| ABC | 0.00070 / 0.01799 | 0.00025 / 0.01353 / **4.49** | **T** |
| XYZ | 0.00050 / 0.01363 | 0.00050 / 0.01362 / 1.4×10⁶ | **Normal** |
| LMN | 0.00080 / 0.02205 | 0.00038 / 0.01675 / **4.57** | **T** |
| QRS | 0.00040 / 0.00995 | 0.00040 / 0.00995 / 6.3×10⁷ | **Normal** |

- **AICc** = −2 lnL + 2k + 2k(k+1)/(n − k − 1), with k = 2 (normal) or 3 (t) and n = 750. Lower is better. It trades fit
  against the number of parameters.
- **ABC and LMN:** fat tails, ν ≈ 4.5. The t's AICc is about 66–75 lower, a decisive win.
- **XYZ and QRS:** the data look normal. The t likelihood keeps rising as ν → ∞, so the t collapses into the normal: same
  location and scale, and the same log-likelihood to 6 digits. The extra parameter costs about 2 AICc points, so **Normal
  wins**.

**Likely questions (expect this one)**
- *Why is ν a million for XYZ?* There is no finite maximum, because the likelihood is flat as ν → ∞. The optimiser stops
  wherever the improvement falls below its tolerance. Any ν above about 100 is practically normal. My independent check
  stopped near 10¹³ and gave the same fit, so the number itself means nothing. The decision (Normal) doesn't depend on it.
- *Why is the t location different from the normal mean for ABC?* The t's MLE location is a robust centre that gives less
  weight to tail observations. The sample mean is pulled by a few big up-days. Also, the t "scale" is not the standard
  deviation: SD = scale·√(ν/(ν−2)) = 0.0135 × 1.34 ≈ 0.0182, essentially the sample SD (0.0180). The t has the same overall spread as the
  normal, but more of it sits in the tails and the centre.
- *Why AICc rather than plain AIC?* The correction term penalises extra parameters more when n is small. With n = 750 it barely
  matters, but it's the course standard.

### 2(b) Gaussian copula correlation, ρ = sin(πτ/2)
- ABC–XYZ 0.486, ABC–LMN 0.377, ABC–QRS 0.261, XYZ–LMN 0.453, XYZ–QRS 0.348, LMN–QRS 0.496.
- **Why Kendall's τ:** rank-based, so it is unaffected by fat tails and by the marginal transform. τ(U) = τ(r) exactly, because
  F is strictly increasing. For an elliptical copula, ρ = sin(πτ/2) is the exact relationship.
- The matrix is positive definite (smallest eigenvalue 0.48), so no PSD repair was needed.

**Likely questions**
- *What does the copula do?* It separates each stock's own distribution (the marginals from 2a) from how the stocks move
  together (the copula). That way ABC can be fat-tailed and XYZ normal inside one joint model.
- *Weakness of the Gaussian copula?* It has no tail dependence, so joint crashes are rarer than in reality. A t copula would
  add tail dependence.

### 2(c) Monte Carlo VaR/ES

| 5-day, 95% | VaR | ES |
|---|---|---|
| Stocks only | **$3,372** | **$4,302** |
| Options only | **$609** | **$866** |
| Total book | **$2,939** | **$3,726** |

- **Simulation steps:** draw 5 × 100,000 correlated normals (Cholesky of the copula correlation) → U = Φ(z) → returns
  r = F⁻¹(U) with each stock's chosen marginal → floor at −100% → compound the 5 days, R₅ = ∏(1 + r_d) − 1.
- **Revaluation:** stocks are worth P₀(1 + R₅). Options are repriced with GBSM at 25 days left and the same IVs. P&L = new
  value − today's value at 30 days.
- **VaR** = −5th percentile of the P&L. **ES** = −mean of the P&Ls at or below that percentile.

**Why the numbers look like this**
- **Total < stocks + options (2,939 < 3,372 + 609):** VaR isn't additive. The option P&L is **negatively correlated** with
  the stock P&L in the tail: the long 95 puts pay off when ABC falls. The options *hedge* the book.
- **Options alone have a VaR of $609:** the collar's options lose when ABC **rises** (the short 110 call) and through time decay.
  Their worst 5% of outcomes are **all** ABC rallies (+6.8% or more over 5 days), which are *not* the book's bad scenarios. In the
  book's worst 5% of paths the options **gain** about $512 on average.
- **ES is about 27% above VaR:** the fat-tailed ABC and LMN make the tail beyond the VaR heavier.
- **Monte Carlo error:** about 0.5% for one 100,000-path run, so ±$15–20 on the total VaR. Averaged over 10 seeds the result is
  $2,939, matching mine.

**Likely questions**
- *Why compound daily returns instead of scaling one day by 5?* Arithmetic returns compound: (1 + r₁)…(1 + r₅). Simulating 5
  separate days also lets the fat-tailed daily draws combine properly, rather than assuming a √5 scaling that only holds for
  normal returns.
- *Why floor at −100%?* A stock can't lose more than everything. The t has unbounded tails, so a draw below −1 is possible
  (rare at ν ≈ 4.5) and would mean a negative price.
- *Why full revaluation and not delta-gamma?* Option values are non-linear in S. Repricing with GBSM captures the full shape of
  the payoff and the 5 days of time decay exactly.
- *Why the same IV after 5 days?* That's the exam's assumption (no vol risk). In reality IV moves, and the book's +423 vega
  would add risk.

### 2(d) Delta-normal VaR = **$3,136**
- Dollar deltas: ABC = 107.13 × $100 = $10,713. Others = shares × price. VaR = 1.645 × √(δ′ (5Σ) δ), with mean zero.
- **Compared with Monte Carlo ($2,939):** delta-normal is **higher** because:
  1. **It ignores gamma.** The book's gamma is positive (long the 95 put), and convexity cushions large down moves. A linear
     approximation overstates the loss.
  2. **It assumes zero mean.** The simulation keeps the positive drift (mean 5-day P&L ≈ +$165 for the book, about +$245 for the
     stocks), which shifts the whole distribution right.
  3. Partly offsetting: it uses normal tails, while ABC and LMN are fat-tailed. At the 95% level the fat-tail effect is
     smaller than the two effects above.
- For reference, the stocks alone under delta-normal give $3,569, against $3,372 from Monte Carlo. The $197 gap is smaller than
  the about $245 mean, so the drift explains it, with fat tails pushing slightly the other way.

### 2(e) Delta-hedged book (ABC 200 → 93 shares): VaR **$2,556**, ES **$3,248**
- Same simulated paths as (c), so the only change is the hedge.
- **Key insight:** the VaR of XYZ + LMN + QRS alone is **$2,563**. After the hedge the ABC part (shares plus options) has a VaR
  of only about **$20**. The hedge removes nearly all of the ABC risk, and what remains is the other three stocks.
- *Why didn't VaR fall by more?* The hedge only touches ABC. To cut the remaining VaR you'd need to hedge XYZ, LMN and QRS (for
  example with index futures, since the stocks are correlated).

---

## Problem 3 — Factor model, portfolios, attribution

### 3(a) FF3 OLS on 500 in-sample days
- r_i − r_f = α + β_M·Mkt_RF + β_S·SMB + β_H·HML + ε. Residual variance d_i = SSE/(T − 4); the 4 is the number of
  estimated coefficients including α.
- **Checkpoint:** S01's β_M = **1.130**. Market betas run from 0.59 (S06) to 1.48 (S03).
- **Systematic share** b′F_s b / (b′F_s b + d) runs from 0.44 (S05) to 0.68 (S10). Factors explain about half of each
  stock's variance.

**Likely questions**
- *Why subtract r_f from the stock but not from SMB and HML?* SMB and HML are already long–short (zero-cost) spreads, and
  Mkt_RF is already an excess return.
- *Why T − 4?* That gives an unbiased residual variance after estimating 4 coefficients.

### 3(b) EW factor covariance (λ = 0.97) and Σ = 255(BFB′ + D)
- Weights ∝ (1−λ)λ^{T−t}, normalised, around the weighted mean. Effective memory is about 1/(1−λ) ≈ 33 days.
- Recent factor vol is **higher** than the 500-day sample: Mkt daily vol is 1.34% (EW) vs 1.18% (sample), about 14% higher, and
  SMB and HML are about 13% and 20% higher. So EW-based stock vols are above the plain sample ones.
- Annual vols: S06 is lowest (0.163), S03 is highest (0.442).
- *Why a factor-model covariance?* It needs far fewer parameters (3 betas each, a 3×3 F, 10 d's) than a full 10×10 sample
  covariance, and it is guaranteed PSD. Assuming uncorrelated residuals is what makes D diagonal.

### 3(c) Portfolios (long only, fully invested)

| | Annual vol | Sharpe | Notes |
|---|---|---|---|
| Max Sharpe | **0.2147** | **0.2975** | Largest weights: S02 0.217, S09 0.198, S01 0.171, S04 0.131. S08 = **0** |
| Risk parity | **0.2093** | **0.2878** | Each stock contributes exactly 10% of vol. S06 has the largest weight (0.168) |

- E[r_i] = 4.5% + 6%·β_M + 1%·β_S + 2%·β_H, a factor-premium model of expected returns.
- **S08 gets 0 in max Sharpe:** it has the **lowest standalone Sharpe (0.172)**. It has high vol (0.396) and a negative HML
  beta (−0.70), which lowers its E[r]. It adds risk without enough return, so it hits the 0 bound.
- **Risk parity favours low-vol stocks:** S06 (vol 0.163) gets the largest weight and S03 (0.442) the smallest (0.063).
  Weights are roughly ∝ 1/vol, adjusted for correlations.
- **Risk parity's Sharpe (0.288) is close to max Sharpe's (0.298):** because E[r] comes from betas, every stock earns roughly a
  similar Sharpe (0.17–0.26), so diversifying risk alone gets close to the optimum.

**Likely questions**
- *Formula for vol contribution?* RC_i = w_i(Σw)_i/σ_p. The RC_i sum to σ_p (Euler), and risk parity sets each to σ_p/10.
- *How do you know the optimiser found the max?* I re-solved from 20 random starts and with a convex reformulation (minimise
  variance subject to unit excess return). All agree.

### 3(d) Ex-ante variance shares (EW F)

| | Mkt | SMB | HML | Idio |
|---|---|---|---|---|
| Max Sharpe | **0.827** | 0.019 | 0.065 | 0.090 |
| Risk parity | **0.905** | 0.011 | 0.017 | 0.067 |

- **Market dominates both:** every stock has a market beta near 1, so diversifying across *stocks* does not diversify across
  *factors*. Risk parity over stocks is still about 90% a market bet.
- Portfolio betas: max Sharpe b_p = (0.90, 0.22, 0.38), risk parity (0.92, 0.15, 0.17). Max Sharpe tilts more to HML and SMB
  because those premia are in E[r].
- Idiosyncratic risk is small (7–9%), because it diversifies away across 10 stocks.

### 3(e) Ex-post attribution, 60 out-of-sample days (buy and hold, weights drift)

| | Mkt | SMB | HML | Alpha | **Total** |
|---|---|---|---|---|---|
| Max Sharpe return | 0.0621 | 0.0080 | **0.0664** | 0.0035 | **0.1400** |
| Risk parity return | 0.0617 | 0.0047 | 0.0315 | −0.00003 | **0.0979** |
| Max Sharpe vol (daily) | 0.01294 | 0.00044 | −0.00014 | 0.00101 | **0.01425** |
| Risk parity vol (daily) | 0.01341 | 0.00028 | −0.00018 | 0.00067 | **0.01417** |

- **Method:** each day, the factor weight is Σ_i w_{i,t}β_{i,k} using the drifted weights. The factor contribution is
  (factor weight) × (factor return). Alpha = R_p − Σ factor contributions, so it includes r_f and stock-specific luck.
- **Carino linking:** daily contributions don't add up to the compounded total. Each day's contribution is scaled by
  k_t/K, with k_t = ln(1 + R_t)/R_t and K = ln(1 + R)/R. The linked contributions then sum exactly to the total return.
- **Vol attribution:** the slope of a component's daily return on R_p, times σ(R_p). This equals cov(component, R_p)/σ_p,
  and the components sum to σ_p.

**Why the numbers look like this**
- **Max Sharpe beat risk parity by about 4.2 points, almost all from HML.** HML returned **+17.2%** out of sample (Mkt +6.6%,
  SMB +3.5%). Max Sharpe had about twice the HML exposure (0.38 vs 0.17), which is the 0.066 vs 0.031 gap.
- **Market contribution is about the same for both:** similar market betas (0.90 vs 0.92).
- **Alpha is close to zero:** the model explains the returns. Alpha includes r_f (about 60 × 0.000176 ≈ 1.06%), so a slightly
  positive alpha (+0.35%) means stock-specific returns of about −0.7% after r_f.
- **Vol is all market:** about 91% (max Sharpe) and 95% (risk parity) of daily vol comes from Mkt. **HML's vol attribution is
  slightly negative** even though its *return* contribution was large: HML moved slightly against the portfolio day to day, so
  it reduced volatility while adding return.

**Likely questions**
- *Why use in-sample betas?* That's an ex-ante model applied ex post. It tests whether the risk model explains realised
  results. Anything it misses ends up in alpha.
- *Why drift the weights?* The portfolio isn't rebalanced, so the actual exposure each day comes from the drifted weights.

---

## Problem 4 — Risk parity on the 2(c) simulation (5-day stock returns, no options)

### 4(a) ES risk parity
- Weights: ABC **0.198**, XYZ **0.263**, LMN **0.151**, QRS **0.387**. Portfolio 5-day ES = **4.68%**.
- **Component ES:** CES_i = w_i [ES(w + e·1_i) − ES(w)]/e, with e = 10⁻⁶. This is w_i × ∂ES/∂w_i. ES is homogeneous of degree 1
  in w (doubling the position doubles the ES), so by Euler's theorem the CES_i **add up to ES**. I checked that they do.
- **Solved** by SLSQP, minimising Σ(CES_i − mean CES)² subject to Σw = 1 and 0 ≤ w ≤ 1. The CES values come out equal to about
  1e-7. An independent fixed-point algorithm on a different simulation gives the same weights within about 1% (Monte Carlo
  noise).

### 4(b) Volatility risk parity on the simulated covariance
- Weights: ABC 0.206, XYZ 0.259, LMN 0.157, QRS 0.378.
- **ES shares** under vol parity: ABC **0.261**, XYZ 0.243, LMN **0.258**, QRS 0.239. Not 25% each.

**Why the numbers look like this (the key story of Problem 4)**
- **QRS gets the most weight** because it is the least volatile (daily σ ≈ 1%). **LMN gets the least** because it is the most
  volatile (about 2.2%).
- **Vol parity understates ABC and LMN's tail risk.** These are the t-distributed, fat-tailed stocks (5-day excess kurtosis
  about 1.7 and 1.2, against about 0 for XYZ and QRS). Equal *volatility* contributions give them **more than 25% of the ES**.
- **ES parity fixes this** by cutting ABC (0.206 → 0.198) and LMN (0.157 → 0.151) and moving that weight to the normal stocks.
- The two portfolios are close because the tails are only moderately fat at the 5-day horizon. Compounding 5 days averages out
  some of the daily kurtosis.

**Likely questions**
- *Why not renormalise w + e·1_i?* The derivative we need is the partial ∂ES/∂w_i holding the other weights fixed. That's what
  makes the Euler sum come out exactly to ES.
- *Why is a fixed simulation important?* Using the same scenarios for every ES evaluation means the finite difference measures
  the effect of the weight change, not new random noise.
- *ES vs VaR as a risk measure?* ES is coherent (subadditive): diversification never increases it. It also looks at the size of
  tail losses, not just their threshold.

---

## Formula sheet

| Item | Formula |
|---|---|
| GBSM call (b = r) | C = S N(d₁) − K e^{−rT} N(d₂), d₁ = [ln(S/K) + (r + σ²/2)T]/(σ√T), d₂ = d₁ − σ√T |
| Put–call parity | C − P = S − K e^{−rT} |
| Greeks | Δ_C = N(d₁), Δ_P = N(d₁) − 1, Γ = φ(d₁)/(Sσ√T), Vega = Sφ(d₁)√T, Θ = −∂V/∂T |
| CRR | u = e^{σ√Δt}, d = 1/u, p = (e^{rΔt} − d)/(u − d) |
| AICc | −2 lnL + 2k + 2k(k+1)/(n − k − 1) |
| Copula ρ from τ | ρ = sin(πτ/2) |
| Historical VaR / ES | VaR = −q₀.₀₅(P&L); ES = −E[P&L ∣ P&L ≤ q₀.₀₅] |
| Delta-normal VaR | z₀.₉₅ √(δ′ Σ_h δ), Σ_h = h·Σ_daily |
| Factor covariance | Σ = BFB′ + D |
| Vol contribution | RC_i = w_i (Σw)_i / σ_p, Σ RC_i = σ_p |
| Max Sharpe | max (w′μ − r_f)/√(w′Σw) |
| Carino | k_t = ln(1+R_t)/R_t, K = ln(1+R)/R, linked contribution = Σ_t (k_t/K)·c_t |
| Ex-post vol attribution | β(c_k on R_p)·σ_p = cov(c_k, R_p)/σ_p |
| Component ES | CES_i = w_i ∂ES/∂w_i, Σ CES_i = ES |

---

## Quick-fire questions

- **Why 255 days?** The exam's convention. T = 30/255, and annual vol = daily vol × √255.
- **Why a fixed seed?** Reproducibility: the graders get exactly my numbers.
- **Why 100,000 paths?** To keep Monte Carlo error around 0.5% on VaR. The exam's minimum, 10,000, would give about 1.5%.
- **What would make the VaR larger?** A t copula (tail dependence), IV rising in a sell-off (vega), or a longer horizon.
- **Biggest model limitation?** Constant IV and a Gaussian copula: no vol risk and no joint crashes. Second: the betas in 3(e)
  are assumed stable out of sample.
- **What did the Library not have?** An IV solver, book Greeks, normal AICc, multi-day copula paths, option-book revaluation,
  delta-normal VaR, OLS, the factor-model covariance, the ex-ante decomposition, component ES and ES risk parity (12 gaps, in
  `Library_Gap_Report.md`).
- **How did you check your work?** The exam's four checkpoints, plus a separate re-implementation of every calculation without
  the Library. All deterministic answers match within 0.05%, and the simulation answers match within Monte Carlo noise.
