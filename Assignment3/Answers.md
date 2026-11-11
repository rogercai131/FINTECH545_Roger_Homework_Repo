---
title: "Assignment 3: Options, Option Risk, and Portfolio Construction"
subtitle: "Answers. FinTech 545"
---

> All numbers, tables and plots below come from **`code.ipynb`** in this folder, which follows the same
> Predict → Fit → Reconcile order with cells labelled by question letter. Plots are saved in `figures/`.
> VaR and ES are positive numbers for a loss. Code details and conventions are in the notebook and the README.

# Problem 1 — Implied Volatility from a Dirty Chain

Inputs: $S = 182.40$, valuation 11/13/2026, expiry 12/18/2026 (35 calendar days, $T = 35/365$), $r = 4.25\%$,
continuous dividend yield $q = 0.60\%$. Every quote is valued at its mid unless a part says otherwise.

## Predict

### (a) Put–call parity at every strike

For European options on a stock with a continuous dividend yield, no-arbitrage requires

$$C - P = S e^{-qT} - K e^{-rT}.$$

The **gap** is (call mid − put mid) − (right-hand side). A gap smaller than the bid–ask spreads cannot be traded: to capture it
you would buy one leg at the ask and sell the other at the bid. So a strike is flagged only when $|\text{gap}|$ is larger than
the **band** (call spread + put spread).

|  | C_mid - P_mid | S e\^-qT - K e\^-rT | Gap | Band | Flagged |
|---|---|---|---|---|---|
| **140** | 42.8600 | 42.8645 | -0.0045 | 1.4000 | No |
| **145** | 37.8850 | 37.8848 | 0.0002 | 1.2500 | No |
| **150** | 32.9000 | 32.9051 | -0.0051 | 1.1000 | No |
| **155** | 27.9250 | 27.9255 | -0.0005 | 0.9500 | No |
| **160** | 22.9450 | 22.9458 | -0.0008 | 0.8300 | No |
| **165** | 17.9650 | 17.9662 | -0.0012 | 0.6900 | No |
| **170** | 12.9850 | 12.9865 | -0.0015 | 0.5900 | No |
| **175** | 8.8950 | 8.0068 | 0.8882 | 0.4700 | **Yes** |
| **180** | 3.0250 | 3.0272 | -0.0022 | 0.4300 | No |
| **185** | -1.9500 | -1.9525 | 0.0025 | 0.4400 | No |
| **190** | -6.9300 | -6.9322 | 0.0022 | 0.4600 | No |
| **195** | -11.9150 | -11.9118 | -0.0032 | 0.5300 | No |
| **200** | -16.8950 | -16.8915 | -0.0035 | 0.6500 | No |
| **205** | -21.8700 | -21.8712 | 0.0012 | 0.7800 | No |
| **210** | -26.8500 | -26.8508 | 0.0008 | 0.9200 | No |
| **215** | -31.7950 | -31.8305 | 0.0355 | 1.0500 | No |
| **220** | -36.7500 | -36.8102 | 0.0602 | 1.2000 | No |
| **225** | -41.7200 | -41.7898 | 0.0698 | 1.3600 | No |

**(a) Conclusion.** Parity holds to within half a cent at 17 of the 18 strikes. That is far inside the band everywhere, and it
also confirms the inputs ($S$, $r$, $q$, $T$) are consistent with the chain. **Only $K = 175$ is flagged.** Its gap is
**+0.888** against a band of only **0.47**: the call mid is too high relative to the put mid, or the put mid is too low.

The neighbours show which leg is wrong. The call mids fall smoothly (14.535 → **10.605** → 7.23). The put mids jump
1.55 → **1.71** → 4.205, so the 175 put is barely more expensive than the 170 put. The put implied by the call plus parity is
**2.598**, which sits naturally between its neighbours. So **the 175 put quote is bad**, most likely stale or mis-keyed. It is about
\$0.89 too cheap. On paper this is an arbitrage (buy the put, sell the call, buy the stock), but a quote this far off is much more
likely a data error than a real tradeable price.

### (b) What parity implies for implied volatility

Write each market price as GBSM at its own implied vol, $C = C_{BS}(\sigma_C)$ and $P = P_{BS}(\sigma_P)$. GBSM satisfies parity
**at any common $\sigma$**: $C_{BS}(\sigma) - P_{BS}(\sigma) = S e^{-qT} - K e^{-rT}$. If the market prices also satisfy parity, then

$$C_{BS}(\sigma_C) - C_{BS}(\sigma_P) = P - P_{BS}(\sigma_P) = 0 .$$

$C_{BS}$ is strictly increasing in $\sigma$ (vega > 0), so $\sigma_C = \sigma_P$. **Where parity holds, the call and the put at the same
strike must have the same implied vol.** A gap between the call IV and the put IV is a parity violation measured in vol units.
It is not information about the smile.

### (c) Which implied vols will be least reliable?

The IV error from a price error is roughly $\Delta\sigma \approx \Delta P / \text{vega}$. Unreliable IVs come from quotes where the price
uncertainty (the spread, or the tick size) is large **relative to vega**. Before fitting anything, the cell below uses a placeholder
25% vol, only to get the size of vega at each strike, and turns each spread into vol points.

|  | Call bid | Call ask | Put bid | Put ask | Vega@25% | Call spread (vol pts) | Put spread (vol pts) | 1c (vol pts) |
|---|---|---|---|---|---|---|---|---|
| **140** | 42.28 | 43.62 | 0.06 | 0.12 | 0.05 | 2,732.70 | 122.36 | 20.39 |
| **145** | 37.42 | 38.61 | 0.10 | 0.16 | 0.22 | 550.03 | 27.73 | 4.62 |
| **150** | 32.58 | 33.62 | 0.17 | 0.23 | 0.75 | 139.26 | 8.03 | 1.34 |
| **155** | 27.80 | 28.69 | 0.29 | 0.35 | 2.06 | 43.15 | 2.91 | 0.48 |
| **160** | 23.10 | 23.86 | 0.50 | 0.57 | 4.65 | 16.35 | 1.51 | 0.22 |
| **165** | 18.57 | 19.18 | 0.87 | 0.95 | 8.70 | 7.01 | 0.92 | 0.11 |
| **170** | 14.29 | 14.78 | 1.50 | 1.60 | 13.75 | 3.56 | 0.73 | 0.07 |
| **175** | 10.42 | 10.79 | 1.66 | 1.76 | 18.60 | 1.99 | 0.54 | 0.05 |
| **180** | 7.10 | 7.36 | 4.12 | 4.29 | 21.80 | 1.19 | 0.78 | 0.05 |
| **185** | 4.46 | 4.65 | 6.38 | 6.63 | 22.41 | 0.85 | 1.12 | 0.04 |
| **190** | 2.56 | 2.68 | 9.38 | 9.72 | 20.41 | 0.59 | 1.67 | 0.05 |
| **195** | 1.32 | 1.41 | 13.06 | 13.50 | 16.63 | 0.54 | 2.65 | 0.06 |
| **200** | 0.61 | 0.68 | 17.25 | 17.83 | 12.22 | 0.57 | 4.75 | 0.08 |
| **205** | 0.25 | 0.31 | 21.79 | 22.51 | 8.16 | 0.74 | 8.82 | 0.12 |
| **210** | 0.08 | 0.14 | 26.53 | 27.39 | 4.99 | 1.20 | 17.24 | 0.20 |
| **215** | 0.05 | 0.10 | 31.37 | 32.37 | 2.81 | 1.78 | 35.58 | 0.36 |
| **220** | 0.05 | 0.10 | 36.25 | 37.40 | 1.47 | 3.41 | 78.38 | 0.68 |
| **225** | 0.05 | 0.10 | 41.14 | 42.45 | 0.71 | 7.01 | 183.54 | 1.40 |

**(c) Prediction.** Vega is largest at the money (about 22 per unit of vol near $K = 185$, where one cent ≈ 0.045 vol points). At a
flat 25% it collapses in the wings: **0.75 at 150, 0.05 at 140, 0.7 at 225**. One cent of price is then worth anywhere from 0.5 to 20
vol points. The true wing vols are probably higher than 25% (OTM puts look expensive), which would raise vega somewhat. Still,
wing vega will be **one to two orders of magnitude** smaller than at the money. Two different kinds of quote in the wings will
give unreliable IVs:

1. **Deep in-the-money options** (calls at 140–155, puts at 205–225). Their vega is just as small as the OTM option at the same
   strike, but their spreads are \$0.9–\$1.3 wide. A spread of that size spans **tens to thousands of vol points** (43 at the 155 call,
   184 at the 225 put, about 2,700 at the 140 call), so the bid, mid and ask IVs will be far apart. I also expect some **bids to be below the European lower bound** ($Se^{-qT}-Ke^{-rT}$ for a call), and those
   bids will have no implied vol at all.
2. **Far out-of-the-money options with prices of a few cents** (calls at 210–225, puts at 140–145). The 5–6 cent spread is several vol
   points (1.8–7 at the 215–225 calls, 28–122 at the 140–145 puts at this placeholder vol), and these quotes sit at or near the minimum tick. Calls at 215, 220 and 225 all show **0.05 / 0.10**. Three different
   strikes with the same price cannot all be priced at one vol, so the IV there will mostly reflect the quoting floor.

The most reliable IVs should be near the money, where vega is large and the spreads are a few cents.

## Fit

### (d) Implied vol from bid, mid and ask

Implied volatility from bid, mid and ask (— = no implied vol exists):

|  | Call Bid | Call Mid | Call Ask | Put Bid | Put Mid | Put Ask |
|---|---|---|---|---|---|---|
| **140** | — | 0.3880 | 0.5647 | 0.3704 | 0.3907 | 0.4068 |
| **145** | — | 0.3643 | 0.4997 | 0.3505 | 0.3642 | 0.3761 |
| **150** | — | 0.3395 | 0.4395 | 0.3319 | 0.3410 | 0.3494 |
| **155** | — | 0.3198 | 0.3880 | 0.3138 | 0.3199 | 0.3257 |
| **160** | 0.2344 | 0.3017 | 0.3462 | 0.2971 | 0.3018 | 0.3065 |
| **165** | 0.2550 | 0.2858 | 0.3126 | 0.2822 | 0.2859 | 0.2896 |
| **170** | 0.2550 | 0.2720 | 0.2883 | 0.2687 | 0.2722 | 0.2755 |
| **175** | 0.2506 | 0.2605 | 0.2702 | 0.2087 | 0.2116 | 0.2145 |
| **180** | 0.2442 | 0.2502 | 0.2562 | 0.2464 | 0.2503 | 0.2542 |
| **185** | 0.2377 | 0.2419 | 0.2462 | 0.2362 | 0.2418 | 0.2474 |
| **190** | 0.2321 | 0.2350 | 0.2380 | 0.2264 | 0.2349 | 0.2434 |
| **195** | 0.2266 | 0.2295 | 0.2323 | 0.2152 | 0.2297 | 0.2434 |
| **200** | 0.2220 | 0.2254 | 0.2286 | 0.1945 | 0.2257 | 0.2511 |
| **205** | 0.2179 | 0.2229 | 0.2276 | — | 0.2227 | 0.2686 |
| **210** | 0.2103 | 0.2207 | 0.2294 | — | 0.2204 | 0.2978 |
| **215** | 0.2256 | 0.2382 | 0.2483 | — | 0.2190 | 0.3359 |
| **220** | 0.2531 | 0.2669 | 0.2778 | — | 0.2206 | 0.3792 |
| **225** | 0.2796 | 0.2945 | 0.3062 | — | 0.2217 | 0.4244 |

**Missing IVs.** Every mid and every ask has an IV. The **bids of the four deepest ITM calls (140–155)** and the **five deepest ITM puts
(205–225)** have none. Each of those bids is **below the European no-arbitrage lower bound** (the option's value at zero volatility,
$S e^{-qT} - K e^{-rT}$ for calls, $K e^{-rT} - S e^{-qT}$ for puts), and no non-negative volatility can produce a price that low.
A market maker bidding under intrinsic value for a deep ITM option is normal: those bids are wide, protective quotes on contracts
that barely trade.

![Implied volatility smile](figures/p1_smile.png){width=100%}

### (e) Vega, and the IV move from a one-cent price change

Vega is evaluated at each quote's own mid IV. $\Delta\sigma_{1c} = 0.01 / \text{vega}$ is shown in **vol points** (1 vol point = 0.01).

|  | Call vega | Call 1c move (vol pts) | Put vega | Put 1c move (vol pts) |
|---|---|---|---|---|
| **140** | 1.6318 | 0.6128 | 1.6886 | 0.5922 |
| **145** | 2.3732 | 0.4214 | 2.3710 | 0.4218 |
| **150** | 3.3902 | 0.2950 | 3.4441 | 0.2904 |
| **155** | 5.0566 | 0.1978 | 5.0609 | 0.1976 |
| **160** | 7.4599 | 0.1340 | 7.4655 | 0.1339 |
| **165** | 10.7449 | 0.0931 | 10.7504 | 0.0930 |
| **170** | 14.7579 | 0.0678 | 14.7621 | 0.0677 |
| **175** | 18.8417 | 0.0531 | 17.4008 | 0.0575 |
| **180** | 21.8006 | 0.0459 | 21.8009 | 0.0459 |
| **185** | 22.3970 | 0.0446 | 22.3968 | 0.0446 |
| **190** | 20.1044 | 0.0497 | 20.1020 | 0.0497 |
| **195** | 15.6218 | 0.0640 | 15.6327 | 0.0640 |
| **200** | 10.5050 | 0.0952 | 10.5300 | 0.0950 |
| **205** | 6.1876 | 0.1616 | 6.1734 | 0.1620 |
| **210** | 3.1927 | 0.3132 | 3.1774 | 0.3147 |
| **215** | 2.2580 | 0.4429 | 1.4603 | 0.6848 |
| **220** | 2.0733 | 0.4823 | 0.6582 | 1.5193 |
| **225** | 1.9250 | 0.5195 | 0.2716 | 3.6815 |

At the money ($K = 180$–$190$), vega is about 20–22, so one cent moves IV by only **0.05 vol points**. In the wings, one cent
is worth 0.45–0.6 vol points (calls at 140 and 215–225, puts at 140). That is **less** than the placeholder in (c) suggested, because
the fitted wing IVs (35–39% at 140–145) are far above 25%, and vega in the wings rises steeply with vol. The ranking in (c) holds:
the wings are 10–80 times more sensitive than the money. For the deep ITM puts at 220–225 it is **1.5–3.7 vol points**:
their mid IV is low (≈ 22%), so their vega is tiny there.

## Reconcile

### (f) The flagged strike in the plot

**(f)** Yes. The 175 put is the obvious **downward spike** in the put curve: its IV is **21.2%**, while the put IVs on either side
are 27.2% and 25.0% and the 175 call is at 26.1%. Converting the parity gap with vega gives
$0.888 / 18.1 \approx$ **4.9 vol points**. The call–put IV gap at 175 is also **4.9 vol points**. They agree, as part (b) says
they must: a parity violation of $x$ dollars is a call–put IV gap of about $x/\text{vega}$. The call at 175 lines up with both
neighbouring curves (the interpolated put IV is about 26.1%), which confirms that the put quote is the bad leg.

### (g) The call wing above 210

|  | Call bid | Call ask | Call IV bid | Call IV mid | Call IV ask | Put IV mid | Call value @ put IV | Call 1c move (vol pts) | Parity gap | Band |
|---|---|---|---|---|---|---|---|---|---|---|
| **205** | 0.2500 | 0.3100 | 0.2179 | 0.2229 | 0.2276 | 0.2227 | 0.2788 | 0.1616 | 0.0012 | 0.7800 |
| **210** | 0.0800 | 0.1400 | 0.2103 | 0.2207 | 0.2294 | 0.2204 | 0.1092 | 0.3132 | 0.0008 | 0.9200 |
| **215** | 0.0500 | 0.1000 | 0.2256 | 0.2382 | 0.2483 | 0.2190 | 0.0395 | 0.4429 | 0.0355 | 1.0500 |
| **220** | 0.0500 | 0.1000 | 0.2531 | 0.2669 | 0.2778 | 0.2206 | 0.0148 | 0.4823 | 0.0602 | 1.2000 |
| **225** | 0.0500 | 0.1000 | 0.2796 | 0.2945 | 0.3062 | 0.2217 | 0.0052 | 0.5195 | 0.0698 | 1.3600 |

**(g)** Above 210 the call IV turns sharply **up**: 22.1% at 210, then 23.8%, 26.7% and **29.5%** at 225. The put IVs at the same
strikes stay **flat at about 22%**. This is a statement about the **quotes, not the market**:

- The calls at 215, 220 and 225 have **identical** quotes, 0.05 / 0.10. A call's price must fall as the strike rises, so three
  equal prices cannot come from a real view about each strike. They are the market maker's **minimum quote**, the price floor for
  near-worthless options.
- At the put-side IV of about 22%, the calls are worth only **4.0, 1.5 and 0.5 cents**. The quoted mid of 7.5 cents is several times fair
  value. From (e), one cent at these strikes is worth about 0.44–0.52 vol points, so the 3.6–7 cents of excess price are exactly the
  2–7 vol points of "smile" in the plot.
- Even the **bid** IVs (22.6%, 25.3%, 28.0%) lie above the put mid IVs. The whole bid–ask range has been lifted by the floor, so
  this is not noise around a fair price.

**Why parity missed it.** Parity is checked in **dollars**, and the band at those strikes is the call spread plus the
**deep ITM put spread**. That band is 1.05–1.36, dominated by the \$1.00–\$1.31 put spreads. The call wing is overpriced by only
3.5–7 cents, which is tiny next to that band. In dollars the error is a rounding error. In IV it is a big distortion, because vega
there is about 2. So parity can detect a large dollar error (the 175 put) but not a small dollar error in a low-vega wing.

### (h) Shape of the smile, ignoring the 175 put and the call wing

|  | log-moneyness ln(K/F) | OTM IV |
|---|---|---|
| **140** | -0.2681 | 0.3907 |
| **145** | -0.2330 | 0.3642 |
| **150** | -0.1991 | 0.3410 |
| **155** | -0.1663 | 0.3199 |
| **160** | -0.1345 | 0.3018 |
| **165** | -0.1038 | 0.2859 |
| **170** | -0.0739 | 0.2722 |
| **175** | -0.0449 | 0.2605 |
| **180** | -0.0167 | 0.2503 |
| **185** | 0.0107 | 0.2419 |
| **190** | 0.0373 | 0.2350 |
| **195** | 0.0633 | 0.2295 |
| **200** | 0.0886 | 0.2254 |
| **205** | 0.1133 | 0.2229 |
| **210** | 0.1374 | 0.2207 |

**(h)** Once the two problems are removed, the smile is a **monotone downward skew (a smirk)**. IV is about **39% at 140** (23% below
spot), 30% at 160, 25% at the money, and it keeps falling to about **22% at 205–210**. There is no rise on the upside. The only
"smile" on the call side was the quote floor. The slope is steep: about 17 vol points across the strikes from 140 to 210.

Out-of-the-money puts are therefore priced at much higher volatilities than OTM calls. Investors pay up for **downside
protection on XYZ**. Demand for crash insurance is strong, and the market prices a **left-skewed** return distribution: large
falls are seen as more likely than a lognormal model with ATM vol would imply, and large rallies as less likely. This is the
typical equity pattern. It reflects both hedging demand from long holders and the leverage effect (vol rises when prices fall).

---

# Problem 2 — American Options and Discrete Dividends

$S = 48.50$, $K = 50$, $T = 0.5$, $r = 4.5\%$, $\sigma = 30\%$. Discrete dividends of \$0.25 at $t = 0.10$ and \$1.50 at $t = 0.40$.
The tree uses $N$ a multiple of 5, so the steps fall exactly on $t = 0.1 = N/5 \cdot \Delta t$ and $t = 0.4 = 4N/5 \cdot \Delta t$.

## Predict

### (a) The early-exercise condition for the call

Exercising an American call just before the ex-date of dividend $n$ gains the dividend $D_n$. It gives up the interest on
the strike until expiry, $X(1 - e^{-r(T - t_n)})$ (paying $X$ now instead of at $T$). It also gives up the remaining time value of the
put-like insurance, which this condition ignores, so it is a **necessary** condition, not a sufficient one. If
$D_n \le X(1-e^{-r(T-t_n)})$, early exercise just before dividend $n$ is **never** optimal.

|  | t_n | D_n | X(1-e\^{-r(T-t_n)}) | Exercise can be optimal |
|---|---|---|---|---|
| **Dividend 1** | 0.1000 | 0.2500 | 0.8919 | No |
| **Dividend 2** | 0.4000 | 1.5000 | 0.2245 | **Yes** |

**(a)** Dividend 1: $0.25 < 50(1-e^{-0.045 \times 0.4}) = 0.892$. Early exercise of the call **cannot** be optimal before the first
dividend. The interest lost by paying the strike 0.4 years early is more than three times the dividend. Dividend 2:
$1.50 > 50(1-e^{-0.045\times 0.1}) = 0.224$. Early exercise **can** be optimal just before the second dividend, provided the call is
deep enough in the money that little time value is lost.

### (b) Predictions before computing

- **European call: lower.** The stock drops by each dividend on the ex-date, and the call holder does not receive it. The forward
  falls by PV(D) ≈ \$1.72, so with a delta of about 0.5 I expect roughly −\$0.8.
- **American call: lower, but by less than the European.** It can escape the large second dividend by exercising early,
  so part of the loss is recovered.
- **European put: higher.** A lower forward helps a put. I expect roughly +\$0.9.
- **American put: higher,** but by a bit less than the European. Dividends make waiting more attractive for a put holder (the stock
  is about to fall), so they reduce the value of early exercise.
- **Early-exercise premiums:** dividends make the **call's** premium larger (from exactly zero, since an American call on a
  non-dividend stock is never exercised early, to something positive). They make the **put's** premium smaller.

## Fit

### Tree for discrete dividends (not in Library as a fast, European-capable version)

The Library has `price_american_option(..., dividend_days, dividend_amounts)`, which implements the course's
**non-recombining** method recursively. It is correct, but it builds one sub-tree per node in a Python loop. That takes about 30 s
per price at $N = 500$, which is too slow for convergence studies and bump-and-reprice Greeks, and it has **no European mode**.
The function below implements the same algorithm, but every sub-tree started at the dividend date is priced at once as a numpy
matrix. The check below shows that it matches the Library to machine precision.

- Check, American Call, N = 100: Library 3.4726478882, vectorised tree 3.4726478882 (identical).
- Check, American Put, N = 100: Library 5.3793188132, vectorised tree 5.3793188132 (identical).

### (c) Prices with and without dividends

PV of the dividends = 1.7221.

|  | No div | No div (tree, check) | With div (tree) | GBSM on S - PV(D) | Effect of dividends |
|---|---|---|---|---|---|
| **European call** | 3.9223 | 3.9241 | 3.1763 | 3.0723 | -0.7460 |
| **American call** | 3.9241 | 3.9241 | 3.4695 | — | -0.4546 |
| **European put** | 4.3098 | 4.3116 | 5.2860 | 5.1820 | 0.9761 |
| **American put** | 4.4394 | 4.4394 | 5.3714 | — | 0.9320 |

The tree without dividends reproduces GBSM to within 0.002 (discretisation). The dividends **lower the European call by 0.75 and the American
call by 0.45, and raise the European put by 0.98 and the American put by 0.93**. These are the directions predicted in (b).

**GBSM on $S - PV(D)$ against the tree.** The escrowed model gives 3.072 (call) and 5.182 (put). The tree gives 3.176 and 5.286.
Both are **0.104 lower** in the escrowed model. The difference is the same for the call and the put because both models satisfy
parity with the same forward. They differ only in **how much volatility** they apply. The tree applies 30% to the whole stock price,
*including* the part that will be paid out as dividends. The escrowed model applies 30% only to $S - PV(D)$. So its dollar
volatility is lower by about $1.72/48.5 \approx 3.6\%$, and both options are cheaper. To match the tree, the escrowed model would need a
vol of about $30\% \times 48.5 / 46.78 \approx 31.1\%$. Neither model is "right". They make different assumptions about which part of
the stock is risky.

### (d) Convergence of the American values in $N$

|  | American call | American put | European call | European put |
|---|---|---|---|---|
| **50** | 3.4715 | 5.3680 | 3.1664 | 5.2761 |
| **55** | 3.4842 | 5.3845 | 3.1886 | 5.2983 |
| **100** | 3.4726 | 5.3793 | 3.1837 | 5.2934 |
| **105** | 3.4651 | 5.3682 | 3.1704 | 5.2801 |
| **200** | 3.4675 | 5.3711 | 3.1752 | 5.2849 |
| **205** | 3.4672 | 5.3728 | 3.1772 | 5.2869 |
| **300** | 3.4700 | 5.3721 | 3.1767 | 5.2864 |
| **305** | 3.4697 | 5.3707 | 3.1752 | 5.2849 |
| **500** | 3.4695 | 5.3714 | 3.1763 | 5.2860 |
| **505** | 3.4677 | 5.3695 | 3.1741 | 5.2838 |

![Convergence in N](figures/p2_convergence.png){width=100%}

The American values settle to about **3.469 (call)** and **5.371 (put)**. Convergence is **not monotone**. Values zig-zag between
neighbouring $N$ (odd vs even step counts, which moves where the strike falls between nodes), and the swings shrink roughly like
$1/N$. At $N=100$ vs $105$ the call differs by 0.0075 and the put by 0.011. At $N=500$ vs $505$ the differences are 0.0018 and
0.0019. So a single tree price is only good to about **±0.002 at $N = 500$**. Averaging two neighbouring $N$ is a cheap way to reduce
the oscillation.

### (e) Delta and gamma of the American options by central differences

|  | Delta American Call | Delta American Put | Gamma American Call | Gamma American Put |
|---|---|---|---|---|
| **1** | 0.5024 | -0.5474 | 0.0409 | 0.0391 |
| **0.1** | 0.5052 | -0.5488 | 0.0003 | 0.0061 |
| **0.01** | 0.5052 | -0.5488 | 0.0002 | 0.0059 |
| **0.001** | 0.5052 | -0.5488 | -0.0000 | 0.0064 |

Benchmark: GBSM on $S-PV(D)$ gives call delta 0.459, put delta −0.541, gamma 0.040.

### (f) Sensitivity to each dividend amount

Central differences with a \$0.01 bump on each dividend, holding the other fixed ($N = 500$).

|  | dV/dD1 (t=0.10) | dV/dD2 (t=0.40) |
|---|---|---|
| **European call** | -0.4411 | -0.3863 |
| **American call** | -0.4851 | -0.1055 |
| **European put** | 0.5545 | 0.5958 |
| **American put** | 0.5632 | 0.6050 |

## Reconcile

### (g) Early-exercise premiums and the exercise boundary

|  | No div (Am. tree - GBSM) | No div (Am. tree - Eu. tree) | With div |
|---|---|---|---|
| **Call** | 0.0018 | 0.0000 | 0.2932 |
| **Put** | 0.1296 | 0.1278 | 0.0854 |

Exercise boundary just before dividend 2: **S\* = 52.7168**.

**Premiums.** Without dividends the call's premium is **exactly 0** when the American and European are both priced on the same tree
(3.9241 vs 3.9241), as it must be: an American call on a non-dividend stock is worth more alive than exercised. Against GBSM it shows
0.0018, which is only the tree's discretisation error at $N = 500$. The put's premium is **0.130** against GBSM, or 0.128 tree vs tree. With dividends the call's premium rises to **0.293** and the put's
falls to **0.085**.

**Did (a) and (b) hold?** Yes, on every count.

- The signs of the dividend effects were all as predicted: both calls fall, both puts rise.
- The American call falls by less than the European (−0.45 vs −0.75), because exercise lets it avoid part of the second dividend.
- The American put rises by slightly less than the European (+0.93 vs +0.98). Its premium shrinks, because waiting for the price
  drop is worth more than exercising now.
- The magnitudes were close to my rough estimates (−0.8 / +0.9). They come out a little larger for the puts, because delta
  matters at each dividend date, not today.
- Part (a) is confirmed directly. Just before dividend 1, the gain from exercise is negative for every price up to 150, so
  exercising there is never optimal. Just before dividend 2, exercise is optimal above **$S^* \approx 52.72$**, i.e. when the call is
  about 5% in the money.

### (h) Which Greek does not settle down?

**Gamma.** Delta is stable to 4 decimals for every $h \le 0.1$ (call 0.5052, put −0.5488). Gamma, however, gives **0.041** (call) and
**0.039** (put) at $h = 1$, which is close to the GBSM benchmark of about 0.039. At smaller $h$ it collapses to **0.0003, 0.0002 and
0.0000** for the call, and **0.006, 0.006, 0.006** for the put.

The reason is what the tree's value looks like as a function of $S$ when $N$ is fixed. Every node price is $S_0 u^j d^k$ (minus a
dividend), which is **linear in $S_0$**. Payoffs and exercise decisions are piecewise linear, so the tree value $V(S_0)$ is
**piecewise linear**. Its second derivative is zero almost everywhere and infinite at the kinks, where a node crosses the strike or
the exercise boundary. A large bump averages over many kinks and recovers the "true" curvature. A small bump sees either no kink
(gamma ≈ 0, the call) or one kink inside $[S-h, S+h]$ whose contribution does not shrink with $h$ (the put). Shrinking the bump
does not converge. The bump must be at least as wide as the node spacing near the strike. The figure below shows this at $N = 100$.

![Tree value and tiny-bump gamma](figures/p2_gamma_kinks.png){width=100%}

The value curves look smooth, but the tiny-bump gamma is **zero or near zero over most of the range, with clusters of tall spikes**
(up to 2.9 when the true gamma is about 0.04). That is the signature of
a piecewise-linear function. For Greeks from a tree, a bump of about the node spacing ($S\,\sigma\sqrt{\Delta t} \approx 0.65$ at $N=500$)
or larger is needed. Alternatively, read delta and gamma directly from the tree nodes at the first steps.

### (i) Why the two dividends move the call by very different amounts

From (f), the **European** call loses 0.44 and 0.39 per dollar of dividend 1 and dividend 2. These are similar, roughly the
discounted forward delta at each date: each dollar of dividend lowers the stock path by a dollar. The **American** call loses
**0.49** per dollar of dividend 1 but only **0.11** per dollar of dividend 2.

Part (a) explains it. Before dividend 2 the call **can** be exercised early. On every path where the stock is above $S^* \approx 52.7$ at
$t = 0.4$, the holder exercises just before the ex-date and **never suffers the drop**, so the second dividend does not touch
those paths. It only matters on paths where the call is not deep in the money, and there its delta is smaller. A larger
$D_2$ also lowers the exercise boundary and moves even more paths into exercise. The first dividend is too small to justify
exercise (0.25 < 0.89), so the holder has no escape. It passes through like a European dividend, at about the call's delta.
The per-dollar effect is even slightly larger than the European's (0.49 vs 0.44): a lower stock price at $t = 0.1$ also makes it less
likely that the call ends up deep enough in the money to use the dividend-2 exercise option.

---

# Problem 3 — VaR of an Option Book

All positions are valued at the last ABC price. $r = 4.25\%$, no dividends, 255 trading days per year (`DaysToExpiry` is in trading
days, so $T = \text{days}/255$). Each option's IV is held constant. The horizon is 10 trading days with zero expected return.

## Predict

### (a) Greeks of each book

|  | Value | Delta | Gamma | Theta/day | \$ delta | ½Γ(S·sd10)² | 10-day theta |
|---|---|---|---|---|---|---|---|
| **CoveredCall** | 9,744.781 | 69.916 | -3.793 | 5.795 | 6,930.079 | -51.798 | 57.952 |
| **ShortStraddle** | -788.439 | -0.889 | -8.092 | 12.994 | -88.102 | -110.522 | 129.935 |
| **RiskReversal** | -65.793 | 61.389 | 0.536 | 0.073 | 6,084.851 | 7.320 | 0.729 |
| HedgedShortCall | 4,580.843 | -0.444 | -4.046 | 7.326 | -44.051 | -55.261 | 73.260 |

**(a) Ranking of how badly delta-normal will misstate 10-day risk.** Delta-normal only sees $\delta\,\Delta S$. The error comes
from the **gamma term relative to the delta term**: a 1-sd 10-day move is about $S\sigma\sqrt{10} \approx \$5.2$. Short gamma makes
large moves in *either* direction lose money, which delta-normal cannot see, so it **understates** risk. Long gamma cushions
losses, so delta-normal **overstates** risk.

1. **ShortStraddle: worst, understated.** Delta ≈ −0.9 (almost zero), so delta-normal VaR is almost zero. Gamma is −8.1, the most
   negative, so the quadratic term is about −\$110 per 1-sd move² and dominates entirely.
2. **HedgedShortCall: second, understated.** Delta ≈ −0.4 (hedged), gamma −4.0. Same story at half the size. Delta-normal VaR
   ≈ 0, but a big move either way loses.
3. **CoveredCall: third, understated (mildly).** Delta +70 makes the linear term large (≈ \$360 per 1 sd). Gamma −3.8 adds a loss of
   about −\$52 per sd², so delta-normal is too low by perhaps 10–15%.
4. **RiskReversal: least, slightly overstated.** Delta +61 dominates. Gamma is small and *positive* (+0.54), from the long call
   minus the short put, so the true downside is slightly smaller than linear. Delta-normal is close, a bit too high.

### (b) P&L if the price does not move, and the ES/VaR ratio

The flat-price P&L over 10 days is roughly theta × 10 days. **All four books have positive theta**, so I predict a **positive** P&L
in all four if ABC is unchanged:

- ShortStraddle ≈ +\$130 (largest: short two ATM options).
- HedgedShortCall ≈ +\$73.
- CoveredCall ≈ +\$58.
- RiskReversal ≈ +\$1. This one is almost zero: the short 95 put at 32% IV earns slightly more decay than the long 105 call at 27%
  pays.

**ES/VaR well above 1.25:** for a normal P&L the ratio is 1.25 at 5%. A book whose loss grows *faster* than linearly in the move
(short gamma, with the loss ∝ $\Delta S^2$) has a long left tail, so ES will sit far beyond VaR. I predict **ShortStraddle** and
**HedgedShortCall** will be well above 1.25 (around 1.5 or higher). CoveredCall will be a bit above (some short gamma, but delta
dominates). RiskReversal will be near or below 1.25 (long gamma trims the tail). The fat tails of the returns will push every ratio up
a little under the $t$.

## Fit

### (c) Moments and distribution fit for ABC returns

|  | Mean | Variance | Skewness | Kurtosis |
|---|---|---|---|---|
| ABC daily returns | 0.00032 | 0.00028 | 0.01912 | 2.46394 |

|  | Normal | Student t |
|---|---|---|
| **mu** | 0.00032 | 0.00000 |
| **sigma (scale)** | 0.01667 | 0.01351 |
| **nu** | — | 5.78918 |
| **implied std** | 0.01667 | 0.01669 |
| **AICc** | -2,671.92495 | -2,700.34866 |

Mean 0.03% a day, daily sd 1.67% (26.6% annualised), skew ≈ 0, **excess kurtosis 2.46**. The tails are fatter than normal. The
**$t$ wins on AICc by about 28** (−2700.3 vs −2671.9), with $\nu \approx 5.8$ and scale 0.0135. Its implied sd is 1.667%, the same as
the normal: the two fits agree on the variance and differ only in the shape of the tails.

### (d) 10-day delta-normal VaR and ES

|  | VaR 5% | ES 5% | VaR 1% | ES 1% |
|---|---|---|---|---|
| **CoveredCall** | 601.05 | 753.74 | 850.08 | 973.91 |
| **ShortStraddle** | 7.64 | 9.58 | 10.81 | 12.38 |
| **RiskReversal** | 527.75 | 661.81 | 746.40 | 855.12 |
| HedgedShortCall | 3.82 | 4.79 | 5.40 | 6.19 |

### (e) Monte Carlo with full revaluation

Draw 10 daily returns per path from each fitted distribution, **with the location set to 0** (zero expected return; the $t$ keeps its
fitted scale and $\nu$). Compound them, $S_{10} = S_0\prod_{i=1}^{10}(1+R_i)$, and revalue every position at $S_{10}$ with 10 fewer
trading days to expiry. 100,000 paths, seed 545. The same paths also give the **delta–gamma–theta** approximation
$\delta\Delta S + \tfrac12\Gamma\Delta S^2 + \Theta\Delta t$, used in (g).

**Normal returns:**

|  | Mean P&L | VaR 5% | ES 5% | VaR 1% | ES 1% | ES/VaR 5% | ES/VaR 1% |
|---|---|---|---|---|---|---|---|
| **CoveredCall** | 6.11 | 681.25 | 875.03 | 997.87 | 1,147.79 | 1.28 | 1.15 |
| **ShortStraddle** | 19.14 | 317.68 | 482.33 | 585.83 | 734.18 | 1.52 | 1.25 |
| **RiskReversal** | 8.58 | 492.41 | 642.05 | 736.02 | 863.84 | 1.30 | 1.17 |
| HedgedShortCall | 17.87 | 150.54 | 232.87 | 284.62 | 358.79 | 1.55 | 1.26 |

**t returns:**

|  | Mean P&L | VaR 5% | ES 5% | VaR 1% | ES 1% | ES/VaR 5% | ES/VaR 1% |
|---|---|---|---|---|---|---|---|
| **CoveredCall** | 6.07 | 683.65 | 902.16 | 1,035.67 | 1,229.60 | 1.32 | 1.19 |
| **ShortStraddle** | 20.07 | 322.36 | 519.32 | 636.02 | 841.71 | 1.61 | 1.32 |
| **RiskReversal** | 7.83 | 494.15 | 664.95 | 767.09 | 936.31 | 1.35 | 1.22 |
| HedgedShortCall | 18.33 | 152.88 | 251.36 | 309.71 | 412.56 | 1.64 | 1.33 |

### (f) 10-day P&L against the ABC price in 10 days

![P&L vs price](figures/p3_pnl_vs_price.png){width=100%}

## Reconcile

### (g) Books with delta-normal VaR close to zero

Normal returns (the $t$ rows are in the notebook):

|  | Delta-normal VaR 5% | Full VaR 5% | Full ES 5% | DGT VaR 5% | DGT ES 5% |
|---|---|---|---|---|---|
| **CoveredCall** | 601 | 681 | 875 | 663 | 877 |
| **ShortStraddle** | 8 | 318 | 482 | 297 | 489 |
| **RiskReversal** | 528 | 492 | 642 | 496 | 607 |
| HedgedShortCall | 4 | 151 | 233 | 140 | 236 |

|  | Full VaR 1% | Full ES 1% | DGT VaR 1% | DGT ES 1% |
|---|---|---|---|---|
| **CoveredCall** | 998 | 1,148 | 1,012 | 1,191 |
| **ShortStraddle** | 586 | 734 | 605 | 810 |
| **RiskReversal** | 736 | 864 | 677 | 759 |
| HedgedShortCall | 285 | 359 | 294 | 396 |

**(g)** The **ShortStraddle** and the **HedgedShortCall** have delta-normal VaR of only **\$7.6** and **\$3.8** at 5%. Full
revaluation gives **\$318** and **\$151** (normal), and \$586 and \$285 at 1%. Delta-normal understates the 5% risk by a factor of
roughly 40.

Write the second-order expansion: $\Delta P \approx \delta\,\Delta S + \tfrac12\Gamma(\Delta S)^2 + \Theta\,\Delta t$. Delta-normal keeps
only the first term. For these two books $\delta \approx 0$, so that term is essentially zero for any move, and the method concludes
"no risk". But $\Gamma$ is −8.1 and −4.0. The quadratic term $\tfrac12\Gamma\Delta S^2$ is **always negative**, whichever way the stock
moves, and it grows with the square of the move. A \$10 move costs the straddle about $\tfrac12 \times 8.1 \times 100 \approx \$400$.
Delta-normal cannot see a loss that depends on the **size** of the move rather than its direction. It also ignores the $\Theta\Delta t$
term (+\$130 and +\$73 over 10 days), which is a **certain gain**. The true P&L is a downward parabola shifted up by theta: small moves
make money, large moves lose.

**Does adding gamma reproduce full revaluation?** Mostly, at 5%. Delta–gamma–theta gives VaR **\$297** vs full \$318 (straddle) and
**\$140** vs \$151 (hedged short call), within about 7%. In the far tail it **over**-states the loss: the 1% ES is \$810 vs \$734 for
the straddle and \$397 vs \$359 for the hedged call. The parabola keeps bending down without limit. The real option P&L
straightens out once the option is deep in the money: gamma falls away from the strike, so the loss grows only linearly (see the
green dotted vs blue curves in (f)). For the CoveredCall, DGT is close everywhere. For the RiskReversal, DGT understates the 1% tail
(\$677 vs \$736), because the short put's gamma *grows* as the price falls toward 95, which the at-the-money $\Gamma$ misses.
That same effect corrects my prediction in (a). Delta-normal **does** overstate the RiskReversal's 5% VaR (\$528 vs \$492), as
predicted from its small positive gamma. But at 1% the two are about equal (\$746 vs \$736), and the 1% ES from full revaluation is
*higher* than delta-normal (\$864 vs \$855). The book's gamma is positive at today's price, but in a crash it is short a put that goes
into the money. Local Greeks describe local risk, and the sign of the error can flip in the tail. So the
gamma term fixes the blind spot of delta-normal, but it is still a local approximation and is not a replacement for full revaluation
in the tail.

### (h) Mean P&L vs the flat-price prediction

|  | Theta x 10d | Flat-price P&L (exact) | Mean P&L (normal) | Mean P&L (t) | Expected gamma cost ½ΓS²σ²·10 |
|---|---|---|---|---|---|
| **CoveredCall** | 57.95 | 60.55 | 6.11 | 6.07 | -51.80 |
| **ShortStraddle** | 129.94 | 143.06 | 19.14 | 20.07 | -110.52 |
| **RiskReversal** | 0.73 | 3.73 | 8.58 | 7.83 | 7.32 |
| HedgedShortCall | 73.26 | 79.83 | 17.87 | 18.33 | -55.26 |

**(h)** The signs were right: if the price does not move, every book makes money (CoveredCall +\$61, ShortStraddle +\$143,
RiskReversal +\$4, HedgedShortCall +\$80). The exact flat-price P&L is a bit larger than theta × 10, because theta itself grows as
expiry approaches.

The **mean** P&L over all simulated paths is much smaller than the flat-price P&L for the short-gamma books: **+\$19** for the
straddle (vs +\$143) and **+\$18** for the hedged short call (vs +\$80). The difference is the **expected gamma loss**
$\tfrac12\Gamma S^2\sigma^2 \cdot 10 \approx -\$110$ and $-\$55$. On average, the moves the stock does make cost almost all of the time
decay. The theta the short-gamma books collect is the **premium for selling insurance against large moves**. It pays for the
gamma losses on the paths with big moves, and those paths make up the left tail measured by VaR and ES.

What is left over after paying for gamma is positive, because the options are priced at **27–32% IV** while the simulation uses the
**realised vol of 26.6%**. The positive mean is the **variance risk premium**: you earn it by selling options priced above the
volatility that actually occurs, and you pay for it with the negatively skewed, fat left tail in (e). A positive mean is
compensation for that tail risk. It is not free money.

### (i) Normal vs $t$

Change in each number from normal to $t$ (%):

|  | VaR 5% | ES 5% | VaR 1% | ES 1% |
|---|---|---|---|---|
| **CoveredCall** | +0.4 | +3.1 | +3.8 | +7.1 |
| **ShortStraddle** | +1.5 | +7.7 | +8.6 | +14.6 |
| **RiskReversal** | +0.4 | +3.6 | +4.2 | +8.4 |
| HedgedShortCall | +1.6 | +7.9 | +8.8 | +15.0 |

**(i)** Switching to the $t$ moves the **1% numbers and the ES** far more than the 5% VaR, and it moves the **short-gamma books** most.
The ShortStraddle's 1% ES rises about **15%** (\$734 → \$842) and its 1% VaR about **9%**. The HedgedShortCall's 1% ES rises about
**15%**. The 5% VaR moves only **0.4–1.6%** in every book.

- The fitted $t$ has the **same variance** as the normal; it only moves probability mass from the shoulders into the centre and the far
  tails. Matched for variance, the two densities cross close to the 5% point, so their 5% quantiles are nearly equal
  (daily −2.64% for the $t$ vs −2.74% for the normal). Their 1% quantiles are not (−4.30% vs −3.88%).
- Compounding 10 days pulls the sum toward normal (central limit theorem). The 10-day excess kurtosis under the $t$ is only about
  0.4 (vs about 2.5 daily), so the 10-day 5% quantiles are almost identical (−8.50% vs −8.48%). What difference is left sits deep in the tail.
- ES averages over the whole tail beyond VaR, so it picks up the extra far-tail mass that a quantile ignores.
- The short-gamma books are hit hardest because their loss is **quadratic** in the move. Extra probability on large moves is
  amplified: a move 1.2 times bigger costs 1.44 times as much. The linear books (CoveredCall, RiskReversal) change only in proportion
  to the return quantile.

### (j) "The hedged short call is flat"

> Delta-hedged is not flat. The book is short gamma (−4.0 per \$), so it loses money on any large move in either direction (about −\$200 on a
> \$10 move, and our 10-day 1% VaR is about \$285–\$310 while delta-normal says \$5), and the positive theta it earns each day is the price it is paid to carry that risk.
> It needs a gamma or scenario limit and regular rehedging, not a zero in the delta-based risk report.

---

# Problem 4 — A Sharpe Ratio That Sells Insurance

240 monthly total returns for EQ, BOND, STK and PUTW. PUTW sells a one-month put on EQ 5% out of the money each month and
holds the strike in cash. Risk-free rate 3% a year, used as **0.25% a month** ($0.03/12$, a simple monthly rate; the
compounded rate of 0.247% changes nothing material). Sharpe ratios are annualised as $\sqrt{12} \times$ the monthly ratio.

## Predict

### (a) Moments and Sharpe ratios

|  | Mean | Variance | Skewness | Kurtosis | Ann. mean | Ann. vol | Sharpe (ann.) |
|---|---|---|---|---|---|---|---|
| **EQ** | 0.0079 | 0.0024 | -0.3873 | 3.5190 | 0.0948 | 0.1707 | 0.3798 |
| **BOND** | 0.0033 | 0.0002 | 0.0872 | 0.5172 | 0.0399 | 0.0466 | 0.2128 |
| **STK** | 0.0112 | 0.0087 | -0.0610 | 0.8120 | 0.1349 | 0.3231 | 0.3248 |
| **PUTW** | 0.0062 | 0.0003 | -6.5665 | 61.1418 | 0.0749 | 0.0573 | 0.7834 |

|  | Share of 4th moment from worst month | Share of 3rd moment from worst month | Skew w/o worst | Ex. kurt w/o worst | Sharpe w/o worst |
|---|---|---|---|---|---|
| **EQ** | 0.387 | 1.307 | 0.074 | 1.917 | 0.475 |
| **BOND** | 0.048 | -0.772 | 0.128 | 0.511 | 0.252 |
| **STK** | 0.334 | 4.976 | 0.217 | -0.084 | 0.399 |
| **PUTW** | 0.806 | 0.739 | -4.501 | 40.744 | 1.272 |

**(a)** EQ, BOND and STK look ordinary: Sharpe ratios of 0.38, 0.21 and 0.32, mild skew, modest kurtosis. **PUTW is out of place.**
Its Sharpe ratio is **0.78**, twice the equity index it sells puts on. Its skew is **−6.6** and its excess kurtosis **61**. Its
monthly vol is only 1.66%, while it lost **16.7% in a single month (June 2008)**. In **80% of months** PUTW returns exactly
0.639%, the premium plus cash when the put expires worthless.

The **single worst month accounts for 81% of the sum of fourth-power deviations** and 74% of the third. Drop that
one month and kurtosis falls from 61 to about 41, skew from −6.6 to −4.5, and the Sharpe ratio *rises* to **1.27**. The headline Sharpe depends on whether
one or two crash months happen to fall in the sample. The same month is also the worst for EQ and STK, so the strategy loses
exactly when equities crash. The return distribution is "many small gains, rare large losses", the profile of an insurance
seller.

### (b) Predictions before optimising

- **Weight on PUTW in the long-only max-Sharpe portfolio:** large, **more than half, probably 60–80%**. The optimiser only sees mean
  and covariance. PUTW has the best Sharpe ratio, a low vol, and a low *measured* correlation with EQ in normal months, so it looks
  like a near-free source of return.
- **Historical 1% ES vs a normal with the same mean and sd:** **not close.** The historical ES will be **several times** larger, because
  the portfolio inherits PUTW's crash months, which a normal with sd ≈ 1.5% per month treats as impossibly rare. At 5% the
  opposite may happen: historical VaR could be *smaller* than normal, because most months are the capped premium gain.

## Fit

### (c) Maximum-Sharpe portfolios and the efficient frontier

|  | Unconstrained | Long only | Long only, PUTW<=20% |
|---|---|---|---|
| **EQ** | -0.0439 | 0.0000 | 0.1463 |
| **BOND** | 0.2465 | 0.2607 | 0.6362 |
| **STK** | 0.0227 | 0.0092 | 0.0175 |
| **PUTW** | 0.7747 | 0.7301 | 0.2000 |

![Efficient frontier](figures/p4_frontier.png){width=100%}

### (d) Sharpe ratio, historical and normal VaR/ES of each portfolio

Monthly, positive = loss:

|  | Sharpe (ann.) | Skew | Ex. kurt |
|---|---|---|---|
| **Unconstrained** | 0.820 | -5.801 | 53.192 |
| **Long only** | 0.815 | -5.751 | 51.783 |
| Long only, PUTW<=20% | 0.590 | -0.968 | 5.914 |

|  | Hist VaR 5% | Hist ES 5% | Hist VaR 1% | Hist ES 1% |
|---|---|---|---|---|
| **Unconstrained** | 0.22% | 2.90% | 3.49% | 8.16% |
| **Long only** | 0.25% | 2.93% | 3.60% | 8.15% |
| Long only, PUTW<=20% | 1.55% | 2.84% | 2.97% | 5.01% |

|  | Normal VaR 5% | Normal ES 5% | Normal VaR 1% | Normal ES 1% |
|---|---|---|---|---|
| **Unconstrained** | 1.57% | 2.11% | 2.46% | 2.90% |
| **Long only** | 1.56% | 2.10% | 2.44% | 2.88% |
| Long only, PUTW<=20% | 1.67% | 2.21% | 2.56% | 3.00% |

### (e) CAPM regression of PUTW on EQ, all months and down months

|  | All months (n=240) Coef | All months (n=240) SE | All months (n=240) t | EQ excess < -5% (n=26) Coef | EQ excess < -5% (n=26) SE | EQ excess < -5% (n=26) t | Other months (n=214) Coef | Other months (n=214) SE | Other months (n=214) t |
|---|---|---|---|---|---|---|---|---|---|
| **Alpha** | 0.0027 | 0.0009 | 3.0516 | 0.0587 | 0.0039 | 15.1317 | 0.0054 | 0.0005 | 11.7089 |
| **EQ** | 0.1848 | 0.0182 | 10.1610 | 0.9428 | 0.0432 | 21.8380 | 0.0430 | 0.0110 | 3.9161 |

Full-sample $R^2$ = 0.303; down-month $R^2$ = 0.952; other months $R^2$ = 0.067.

![PUTW vs EQ](figures/p4_putw_vs_eq.png){width=100%}

## Reconcile

### (f) What has the optimiser bought?

**Prediction check.** The long-only optimiser puts **73% in PUTW** (26% BOND, 1% STK, 0% EQ). The unconstrained one puts in **77%** and
shorts a little EQ. This is in the predicted 60–80% range. The 1% historical ES of the long-only portfolio is **8.15%** per month,
against **2.88%** for a normal with the same mean and sd, **2.8 times** larger. That was also predicted. The 5% historical VaR
(0.25%) is far *below* the normal 5% VaR (1.56%), which also matches.

**What it bought:** a portfolio that is **short a crash put on the equity market**. Each month it collects a small, steady premium, and
it gives back many months of premium in the rare months when equities fall more than 5%. The Sharpe ratio of 0.82 is high because
in this sample the crash happened only about twice.

**Why the Sharpe ratio cannot see it.** The Sharpe ratio (and mean-variance optimisation) uses only the first two moments. A short put
has a **capped upside and a long left tail**. Its skew (−5.75) and kurtosis (≈ 52) do not enter mean/sd at all. The variance of PUTW is
low because most months are identical, and the rare crash adds less to the variance than it adds to the tail risk. Variance also
treats upside and downside the same, so the strategy's asymmetry is invisible. And the optimiser takes the sample mean as known,
which already includes the rarity of crashes.

**Why ES can see it (coherence, Week 5).** ES is a **coherent** risk measure. It is monotone, translation-invariant, positively
homogeneous, and **subadditive**. It is also computed from the **whole tail beyond the quantile**, not from a variance or a single
cut-off point. So:

- It is sensitive to **how large** the losses in the tail are. The 2008-type month enters the 1% ES directly, and that is why
  historical ES (8.2%) is 2.8 times the normal ES. VaR at 5% is fooled: a strategy that wins small in 95% of months has an almost
  zero 5% VaR (0.25%), and VaR is not subadditive, so it can reward concentrating into a tail risk.
- **Subadditivity** means that ES of the mix ≤ the sum of the parts' ES. So ES properly charges for concentration. Capping PUTW at 20%
  cuts the 1% ES from 8.2% to **5.0%**, while the Sharpe ratio falls (0.82 → 0.59). The Sharpe ratio scores that diversification as
  worse, and ES scores it as better.
- **Monotonicity:** a payoff that is worse in every crash state must have higher ES, so the short-put exposure cannot be hidden by
  the many small gains.

### (g) Is PUTW's CAPM alpha evidence of skill?

The single CAPM regression gives $\alpha$ = **0.27% per month (3.3% per year), $t \approx 3.05$**, with $\beta = 0.18$ and $R^2 = 0.30$.
Taken at face value that is significant "skill" with little market exposure. **It is not skill.**

Splitting the sample shows why. In the 26 months with EQ excess below −5%, **$\beta$ = 0.94** ($R^2 = 0.95$): PUTW moves almost one for one
with the market, like the short put it is, once the put is in the money. In the other months, $\beta$ is about 0.04: the put
expires worthless and PUTW just earns its fixed premium. The payoff is **non-linear** (kinked, like the plot), and a single straight
line fitted through it averages a slope near 0 with a slope near 1. That gives a beta of 0.18, which **badly understates the downside
exposure**. The intercept then soaks up the option premium that pays for that downside exposure. The "alpha" is the **insurance
premium**, i.e. compensation for crash risk that the linear CAPM does not model. It is not a return earned without risk. A model
with a downside-beta or option factor (e.g. a short-put factor) would attribute it to exposure.

### (h) How precisely do 240 months pin down the inputs?

|  | Mean (monthly) | SE of mean | SE / mean | t of mean excess | 95% CI of ann. mean |
|---|---|---|---|---|---|
| **EQ** | 0.0079 | 0.0032 | 0.4025 | 1.6985 | [2.0%, 17.0%] |
| **BOND** | 0.0033 | 0.0009 | 0.2612 | 0.9515 | [1.9%, 6.0%] |
| **STK** | 0.0112 | 0.0060 | 0.5354 | 1.4525 | [-0.7%, 27.7%] |
| **PUTW** | 0.0062 | 0.0011 | 0.1711 | 3.5034 | [5.0%, 10.0%] |

|  | Point estimate | Boot mean | Boot sd | 5th pct | Median | 95th pct | P(weight > 1%) |
|---|---|---|---|---|---|---|---|
| **EQ** | 0.000 | 0.021 | 0.066 | 0.000 | 0.000 | 0.122 | 0.234 |
| **BOND** | 0.261 | 0.255 | 0.217 | 0.000 | 0.218 | 0.652 | 0.832 |
| **STK** | 0.009 | 0.022 | 0.043 | 0.000 | 0.002 | 0.093 | 0.409 |
| **PUTW** | 0.730 | 0.702 | 0.239 | 0.231 | 0.742 | 1.000 | 0.983 |

**(h)** The standard errors of the means are large relative to the differences the optimiser is exploiting. EQ's mean (0.79% a month)
has an SE of 0.32%, so its 95% CI for the annual mean is roughly **2% to 17%**. STK's is **−1% to 28%**. Even PUTW's mean, which looks
precise (SE 0.11%), depends on how many crash months the sample happens to contain. Removing one month changed its Sharpe ratio from
0.78 to 1.27. With 240 months, EQ and STK cannot be told apart from each other, or from BOND, at any reasonable confidence. The
tangency weights are extremely sensitive to such differences in means.

The bootstrap confirms this. The long-only PUTW weight has a 90% interval of about **23% to 100%**, and BOND's is **0% to 65%**. EQ and
STK are zero in most resamples but reach 9–12% at the 95th percentile.

**Which weights would I trust?** Only the **qualitative** conclusion: PUTW gets a large weight because of its sample Sharpe ratio,
and the rest goes to BOND. That is robust in the sense that PUTW is above 1% weight in essentially every resample. But the *size* of
the PUTW weight is not pinned down at all, and the EQ/STK split is noise. Since part (f) shows that the PUTW weight is mostly a bet
that crashes stay rare, I would not trust the 73% figure. I would cap it (or use ES as the risk measure), and treat the equity and
stock weights as undetermined by the data.

---

# Problem 5 — Alpha or Factor Exposure?

Daily returns for FUND1 and FUND2 (Oct-1996 to Sep-2001), with Fama–French daily factors (Mkt-RF, SMB, HML, RF) and momentum (Mom).
The factor files are in **percent** and are divided by 100. Daily figures are annualised with **252** trading days (the
Fama–French daily convention; Problem 3's 255 applied only to that problem).

## Predict

### (a) Mean excess return, volatility, Sharpe ratio and CAPM

|  | Ann. mean excess | Ann. vol | Sharpe (ann.) | CAPM alpha (ann.) | alpha t | beta | R2 |
|---|---|---|---|---|---|---|---|
| **FUND1** | 0.1572 | 0.1865 | 0.8428 | 0.1110 | 3.2043 | 0.8469 | 0.8279 |
| **FUND2** | 0.0851 | 0.1141 | 0.7456 | 0.0617 | 1.8349 | 0.4288 | 0.5669 |

**(a)** On these numbers **FUND1 looks more skilled**. It has a higher Sharpe ratio (0.84 vs 0.75), a CAPM alpha of **11.1% a year
with $t = 3.2$**, and a market beta of only 0.85. FUND2 has a CAPM alpha of 6.2% a year, $t = 1.8$ (not significant at 5%), and a beta
of 0.43. A naive reading pays FUND1 for alpha.

### (b) Correlation of the CAPM residuals with SMB, HML and Mom

Correlation of the CAPM residual with each factor:

|  | SMB | HML | Mom |
|---|---|---|---|
| **FUND1** | -0.061 | 0.205 | 0.801 |
| **FUND2** | 0.330 | -0.121 | 0.053 |

Average factor returns in the sample (annualised):

|  | Mkt-RF | SMB | HML | Mom | RF |
|---|---|---|---|---|---|
| **Ann. mean** | 5.44% | -4.10% | 9.37% | 19.70% | 4.94% |

**(b) Prediction.** FUND1's residual has a **0.80 correlation with momentum** and 0.21 with HML. Most of what the CAPM calls
"idiosyncratic" in FUND1 is a momentum tilt. In this sample momentum earned about **19.7% a year** and HML 9.4%. A positive loading on
factors with large positive premia will pull FUND1's alpha **down sharply, likely to near zero**, once Mom and HML are in the
regression. Its $R^2$ should jump.

FUND2's residual is correlated **+0.33 with SMB**, −0.12 with HML and essentially 0 with Mom. So FUND2 has a small-cap tilt. SMB
**lost** about 4.1% a year in this sample. Controlling for it should leave FUND2's alpha **unchanged or slightly higher**, since the
CAPM alpha had been *penalised* by the small-cap drag. Adding Mom should change nothing for FUND2.

## Fit

### (c) CAPM, Fama–French 3-factor and Carhart 4-factor regressions

Daily coefficients (alpha is per day):

**FUND1** (Coef / SE per model):

|  | CAPM Coef | CAPM SE | FF3 Coef | FF3 SE | Carhart4 Coef | Carhart4 SE |
|---|---|---|---|---|---|---|
| **Alpha** | 0.00044 | 0.00014 | 0.00030 | 0.00013 | 0.00000 | 0.00007 |
| **Mkt-RF** | 0.84689 | 0.01090 | 1.00173 | 0.01716 | 0.94916 | 0.00917 |
| **SMB** | — | — | 0.08278 | 0.02050 | 0.00083 | 0.01099 |
| **HML** | — | — | 0.33461 | 0.02881 | 0.29073 | 0.01533 |
| **Mom** | — | — | — | — | 0.39355 | 0.00697 |

**FUND2** (Coef / SE per model):

|  | CAPM Coef | CAPM SE | FF3 Coef | FF3 SE | Carhart4 Coef | Carhart4 SE |
|---|---|---|---|---|---|---|
| **Alpha** | 0.00024 | 0.00013 | 0.00028 | 0.00013 | 0.00027 | 0.00013 |
| **Mkt-RF** | 0.42877 | 0.01058 | 0.44430 | 0.01656 | 0.44352 | 0.01665 |
| **SMB** | — | — | 0.21001 | 0.01978 | 0.20880 | 0.01997 |
| **HML** | — | — | -0.00380 | 0.02781 | -0.00445 | 0.02785 |
| **Mom** | — | — | — | — | 0.00583 | 0.01267 |

|  | alpha ann. | alpha t | R2 | AICc |
|---|---|---|---|---|
| **FUND1 / CAPM** | 0.1110 | 3.2043 | 0.8279 | -9,812.4177 |
| **FUND1 / FF3** | 0.0747 | 2.2604 | 0.8452 | -9,941.7019 |
| FUND1 / Carhart4 | 0.0007 | 0.0421 | 0.9563 | -11,530.4079 |
| **FUND2 / CAPM** | 0.0617 | 1.8349 | 0.5669 | -9,887.5008 |
| **FUND2 / FF3** | 0.0698 | 2.1906 | 0.6148 | -10,030.9413 |
| FUND2 / Carhart4 | 0.0687 | 2.1495 | 0.6149 | -10,029.1350 |

### (d) Expected annual return under the last 10 years of factor returns

$E[R] = \bar r_f + \sum_k \beta_k \bar\lambda_k$ (+ $\alpha$), using the Carhart betas and the average daily factor returns from the most
recent 10 years in the files (Oct-2014 to Sep-2024), annualised ×252.

Average factor premia, Oct-2014 to Sep-2024 (annualised):

|  | Mkt-RF | SMB | HML | Mom |
|---|---|---|---|---|
| **Ann. premium** | 12.35% | -1.17% | -2.36% | 2.43% |

|  | RF | Factor part sum(b\*lambda) | E[R] without alpha | alpha (ann.) | E[R] with alpha | Realised mean in sample (ann.) |
|---|---|---|---|---|---|---|
| **FUND1** | 1.55% | 11.99% | 13.54% | 0.07% | 13.62% | 20.65% |
| **FUND2** | 1.55% | 5.26% | 6.81% | 6.87% | 13.68% | 13.44% |

### (e) Repeat of the worst momentum day

|  | Mom beta | Mom beta SE | One-day loss (\$) | Daily sd (\$) | Loss / daily sd |
|---|---|---|---|---|---|
| **FUND1** | 0.3936 | 0.0070 | 725,708.5067 | 117,453.7008 | 6.1787 |
| **FUND2** | 0.0058 | 0.0127 | 10,758.4219 | 71,860.3048 | 0.1497 |

**(e)** The worst momentum day in the file is **5 September 1939** (the outbreak of WWII), at **−18.44%**. With FUND1's momentum
beta of 0.394, that day alone would cost about **\$726,000 on \$10m, about 6.2 times FUND1's daily sd** (\$117,500). Under a normal model
a 6-sigma day should essentially never happen, yet it comes from a factor exposure that never shows up as a loss in the 1996–2001
sample. FUND2's momentum beta is 0.006, not significant (SE 0.013), so the loss is about **\$10,700, 0.15 of its daily sd**.
Momentum crashes are a known tail risk (1932, 1939, 2009). FUND1's "alpha" brings that tail risk with it.

## Reconcile

### (f) Did the alphas move as predicted?

**(f)** Yes, both moved as predicted.

**FUND1:** alpha falls from **11.1% a year ($t$ = 3.2)** under the CAPM, to 7.5% ($t$ = 2.3) with FF3, to **0.07% ($t$ = 0.04)** with the
Carhart model. $R^2$ rises from 0.83 to **0.96**, and AICc drops by about 1,700. The four-factor model is overwhelmingly preferred.
Because OLS alpha is the mean excess return minus beta × mean factor return, the change can be decomposed exactly using the factor
premia during the sample:

- **Momentum explains 7.8 points.** Beta 0.39 × a 19.7% premium.
- **HML explains 2.7 points.** Beta 0.29 × 9.4%.
- The higher market beta once the other factors are in (0.95 vs 0.85) explains 0.6 points.
- SMB explains about 0.

Together these explain the 11.0-point drop. FUND1's CAPM alpha was **compensation for loading on momentum and value in a period when
both paid very well**.

**FUND2:** alpha goes from 6.2% ($t$ = 1.8) to **7.0% ($t$ = 2.2)** in FF3, and stays at **6.9% ($t$ = 2.1)** in Carhart. It *rises*, as
predicted, because its SMB loading (0.21) cost about 0.9% a year in a sample where small caps underperformed. Its Mom loading is
zero, and AICc slightly prefers FF3 over Carhart for FUND2 (the extra factor adds nothing).

### (g) APT view of alpha, and which fund deserves a fee

**APT.** Arbitrage Pricing Theory says that if returns follow a factor structure $R_i = E[R_i] + \sum_k \beta_{ik} F_k + \varepsilon_i$
with diversifiable $\varepsilon$, then no-arbitrage forces $E[R_i] - r_f \approx \sum_k \beta_{ik}\lambda_k$. Expected excess returns are
explained entirely by exposures to priced factors. Otherwise a diversified portfolio that hedges out every factor would earn a
riskless excess return. **Alpha is the part of the expected return that is not explained by the factors in the model.** It is
defined **relative to a chosen set of factors**. A positive alpha means either (i) genuine skill, i.e. a return that cannot be
replicated cheaply, or (ii) exposure to a priced factor that is missing from the model. Adding the right factors moves return
out of "alpha" into "beta". Exposure to known factors can be bought cheaply, for example through index or factor funds, so it
should not command an alpha fee.

**Which fund?** *(Opinion.)* I would pay an alpha fee to **FUND2, not FUND1**. FUND1's apparent skill is a momentum and value tilt
that the Carhart model replicates almost perfectly ($R^2$ 0.96, alpha ≈ 0). I could get the same returns from cheap factor
portfolios, and the momentum tilt adds crash risk (part e). FUND2 keeps an alpha of about 7% a year, with $t \approx 2.1$, after all
four factors. I would decide using the **Carhart four-factor model** (or FF3; they agree for FUND2), because it contains the factors
an investor can buy cheaply. Alpha is only worth a fee if it survives those factors.

Caveats, also opinion: a $t$ of 2.1 on five years of data is only modest evidence, borderline at 5%. FUND2's $R^2$ of 0.61 means much of
its return is unexplained, and that could also be an omitted factor (e.g. low-volatility, quality, or an option-like strategy as in
Problem 4). Before paying, I would want a longer track record and a check against more factors.

### (h) Factor-model expected returns vs realised returns

**(h)** Under the last ten years' factor premia, the Carhart betas give an expected return of about **13.5% a year for FUND1 without
alpha** (13.6% with alpha, since its alpha is ≈ 0) and **6.8% for FUND2 without alpha (13.7% with)**. The realised means in the sample
were **20.7%** and **13.4%**.

For FUND1, most of the gap comes from the **factor premia changing**. Momentum paid 19.7% and HML 9.4% a year in 1996–2001, but only
2.4% and **−2.4%** in 2014–2024. The market premium rose (5.4% → 12.3%) and the risk-free rate fell (4.9% → 1.6%). The fund's
exposures are unchanged, but the payoff of those exposures moved by many percentage points. For FUND2 the "with alpha" number
happens to match the sample, but only because the alpha is carried along. Its factor part alone is half of what it earned.

**What this says about building optimiser inputs from a factor model:** a factor model gives **more stable and better-grounded
estimates of covariance and exposures** than raw sample means. But the expected return it produces is only as good as the **factor
premia** plugged in. Those premia are themselves noisy sample means that change sign across decades (HML) or crash (momentum).
Problem 4 showed the optimiser is extremely sensitive to expected returns (bootstrap weights from 23% to 100%). Replacing asset
means with factor-premium forecasts therefore moves the estimation error rather than removing it. Whether to include the fitted
alpha is a further judgement call that changes FUND2's expected return by 7 points. In practice: shrink premia toward long-run or
equilibrium values, and use a risk measure such as ES or a robust or constrained optimiser, rather than trusting point estimates.
