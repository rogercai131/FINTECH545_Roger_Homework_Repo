"""
Independent check of the answer sheet (not part of the graded solution).

Recomputes every answer from scratch WITHOUT the Library (own GBSM, explicit-loop CRR tree, own t MLE,
own copula simulation with a different seed, OLS by normal equations, convex reformulations for max
Sharpe / risk parity, a hand-written attribution loop, a different ES risk parity algorithm) and
compares each number with the filled answer sheet.

Run from this folder:   python verify_answers.py [answer_sheet_file]     (~30 s)
Deterministic answers should agree to ~1e-4 relative or better; simulation-based answers (2c, 2e, 4)
use different random draws, so they only agree up to Monte Carlo noise (~1-2%).
"""
import sys
import numpy as np, pandas as pd
from scipy import stats, optimize
from scipy.stats import norm

r = 0.045; S0 = 100.0; T = 30 / 255; rf = 0.045 / 255
sheet = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else "hc436_cai.csv", dtype={"answer": str}, keep_default_na=False).set_index("id")["answer"]
mine = {}

# ---------- P1: own GBSM
def gbsm(cp, S, K, T, r, s, b=None):
    b = r if b is None else b
    d1 = (np.log(S / K) + (b + s * s / 2) * T) / (s * np.sqrt(T)); d2 = d1 - s * np.sqrt(T)
    if cp == "Call":
        return S * np.exp((b - r) * T) * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    return K * np.exp(-r * T) * norm.cdf(-d2) - S * np.exp((b - r) * T) * norm.cdf(-d1)

p1 = pd.read_csv("problem1.csv"); iv = {}
for x in p1.itertuples():
    iv[(x.Type, x.Strike)] = optimize.newton(lambda s: gbsm(x.Type, S0, x.Strike, T, r, s) - x.Price, 0.3, tol=1e-14, maxiter=200)
    mine[f"1a_iv_{x.Type.lower()}_{int(x.Strike)}"] = iv[(x.Type, x.Strike)]
for K in range(85, 120, 5):
    c = p1[(p1.Type == "Call") & (p1.Strike == K)].Price.item(); p = p1[(p1.Type == "Put") & (p1.Strike == K)].Price.item()
    mine[f"1b_parity_{K}"] = c - p - (S0 - K * np.exp(-r * T))

# own CRR tree written node-by-node (explicit loops, Week-7 style), with non-recombining dividend
def crr(cp, S, K, T, r, s, N, div_step=None, div=0.0):
    dt = T / N; u = np.exp(s * np.sqrt(dt)); d = 1 / u; p = (np.exp(r * dt) - d) / (u - d); df = np.exp(-r * dt)
    z = 1 if cp == "Call" else -1
    last = N if div_step is None else div_step
    vals = {}
    for i in range(last + 1):                     # i = number of up moves at step `last`
        price = S * u ** i * d ** (last - i)
        if div_step is None:
            vals[i] = max(0.0, z * (price - K))
        else:
            ex = max(0.0, z * (price - K))      # exercise before dividend, pre-div price
            cont = crr(cp, price - div, K, T - div_step * dt, r, s, N - div_step)
            vals[i] = max(ex, cont)
    for j in range(last - 1, -1, -1):
        new = {}
        for i in range(j + 1):
            price = S * u ** i * d ** (j - i)
            new[i] = max(max(0.0, z * (price - K)), df * (p * vals[i + 1] + (1 - p) * vals[i]))
        vals = new
    return vals[0]

s100 = iv[("Call", 100.0)]
mine["1c_am_call_nodiv"] = crr("Call", S0, 100, T, r, s100, 30)
mine["1c_am_put_nodiv"] = crr("Put", S0, 100, T, r, s100, 30)
mine["1c_am_call_div"] = crr("Call", S0, 100, T, r, s100, 30, 15, 1.5)
mine["1c_am_put_div"] = crr("Put", S0, 100, T, r, s100, 30, 15, 1.5)

# Greeks by finite differences on my own GBSM (independent of closed form)
def book_val(S, Tt, vol_shift=0.0):
    return 200 * S + 200 * gbsm("Put", S, 95, Tt, r, iv[("Put", 95.0)] + vol_shift) - 200 * gbsm("Call", S, 110, Tt, r, iv[("Call", 110.0)] + vol_shift)
h = 1e-3
mine["1d_delta"] = (book_val(S0 + h, T) - book_val(S0 - h, T)) / (2 * h)
mine["1d_gamma"] = (book_val(S0 + 0.01, T) - 2 * book_val(S0, T) + book_val(S0 - 0.01, T)) / 0.01 ** 2
mine["1d_vega"] = (book_val(S0, T, 1e-5) - book_val(S0, T, -1e-5)) / 2e-5
mine["1d_theta"] = -(book_val(S0, T + 1e-6) - book_val(S0, T - 1e-6)) / 2e-6
mine["1d_hedge"] = -round(mine["1d_delta"])

# ---------- P2
px = pd.read_csv("problem2.csv").set_index("Date"); R = px / px.shift(1) - 1; R = R.dropna(); n = len(R)
hold = pd.read_csv("problem2_holdings.csv").set_index("Stock").Holding.astype(float); P0 = px.iloc[-1]
aiccf = lambda ll, k: -2 * ll + 2 * k + 2 * k * (k + 1) / (n - k - 1)
dists = {}
for c in R:
    x = R[c].values; mu, sd = x.mean(), x.std(ddof=1)
    nll = lambda q: -stats.t.logpdf(x, 2 + np.exp(q[2]), q[0], np.exp(q[1])).sum()
    best = min((optimize.minimize(nll, [mu, np.log(sd * .8), np.log(nu0)], method="Nelder-Mead",
                                  options=dict(xatol=1e-12, fatol=1e-12, maxiter=40000)) for nu0 in [1, 3, 10, 50]), key=lambda o: o.fun)
    tm, ts, tn = best.x[0], np.exp(best.x[1]), 2 + np.exp(best.x[2])
    an = aiccf(stats.norm.logpdf(x, mu, sd).sum(), 2); at = aiccf(-best.fun, 3)
    pick = "T" if at < an else "Normal"
    mine.update({f"2a_{c}_norm_mu": mu, f"2a_{c}_norm_sd": sd, f"2a_{c}_t_mu": tm, f"2a_{c}_t_scale": ts, f"2a_{c}_t_nu": tn, f"2a_{c}_pick": pick})
    dists[c] = stats.t(tn, tm, ts) if pick == "T" else stats.norm(mu, sd)
    print(f"{c}: AICc normal {an:.3f}  t {at:.3f}  (t nu {tn:.4g})")
Ucols = pd.DataFrame({c: dists[c].cdf(R[c]) for c in R})
tick = list(R.columns); k = len(tick)
rho = np.eye(k)
for i in range(k):
    for j in range(i + 1, k):
        rho[i, j] = rho[j, i] = np.sin(np.pi * stats.kendalltau(Ucols.iloc[:, i], Ucols.iloc[:, j])[0] / 2)
for a, b in [("ABC", "XYZ"), ("ABC", "LMN"), ("ABC", "QRS"), ("XYZ", "LMN"), ("XYZ", "QRS"), ("LMN", "QRS")]:
    mine[f"2b_R_{a}_{b}"] = rho[tick.index(a), tick.index(b)]
print("min eig of copula corr:", np.linalg.eigvalsh(rho).min())

def simulate(seed, npaths):
    rng = np.random.default_rng(seed)
    Z = rng.multivariate_normal(np.zeros(k), rho, size=(npaths, 5))
    daily = np.stack([dists[c].ppf(norm.cdf(Z[..., i])) for i, c in enumerate(tick)], axis=-1)
    return pd.DataFrame(np.prod(1 + np.maximum(daily, -1), axis=1) - 1, columns=tick)

def var_es(pnl):
    q = np.quantile(pnl, 0.05); return -q, -pnl[pnl <= q].mean()

def p2_numbers(R5, hedge):
    ivp, ivc = iv[("Put", 95.0)], iv[("Call", 110.0)]
    v0 = 200 * gbsm("Put", 100, 95, T, r, ivp) - 200 * gbsm("Call", 100, 110, T, r, ivc)
    S1 = P0["ABC"] * (1 + R5.ABC.values)
    opt = 200 * gbsm("Put", S1, 95, 25 / 255, r, ivp) - 200 * gbsm("Call", S1, 110, 25 / 255, r, ivc) - v0
    stk = (R5 * hold * P0).sum(axis=1).values
    out = {}
    for nm, v in [("stocks", stk), ("options", opt), ("total", stk + opt)]:
        out[f"2c_{nm}_VaR95"], out[f"2c_{nm}_ES95"] = var_es(v)
    out["2e_hedged_VaR95"], out["2e_hedged_ES95"] = var_es(stk + opt + hedge * P0["ABC"] * R5.ABC.values)
    return out

R5_mine = simulate(2024, 100_000)
mine.update(p2_numbers(R5_mine, mine["1d_hedge"]))
dd = (hold * P0).copy(); dd["ABC"] = mine["1d_delta"] * 100
mine["2d_dn_VaR95"] = norm.ppf(.95) * np.sqrt(dd @ (R.cov() * 5) @ dd)

# MC noise: spread of P2 numbers over several seeds
mc = pd.DataFrame([p2_numbers(simulate(s, 100_000), mine["1d_hedge"]) for s in range(5)])
print("\nP2 Monte Carlo spread over 5 seeds (100k paths):\n", (mc.std() / mc.mean()).rename("rel. sd"))

# ---------- P3
ins = pd.read_csv("problem3_insample.csv"); outs = pd.read_csv("problem3_outsample.csv")
S = [f"S{i:02d}" for i in range(1, 11)]; Fc = ["Mkt_RF", "SMB", "HML"]
import numpy.linalg as la
X = np.column_stack([np.ones(500), ins[Fc]]); B = np.zeros((10, 3)); d = np.zeros(10)
for i, s in enumerate(S):
    y = ins[s].values - rf
    b = la.solve(X.T @ X, X.T @ y); e = y - X @ b
    B[i] = b[1:]; d[i] = e @ e / (500 - 4)
Fs = np.cov(ins[Fc].values.T, ddof=1)
for i, s in enumerate(S):
    sv = B[i] @ Fs @ B[i]
    mine.update({f"3a_{s}_bMkt": B[i, 0], f"3a_{s}_bSMB": B[i, 1], f"3a_{s}_bHML": B[i, 2], f"3a_{s}_sys": sv / (sv + d[i])})
lam = 0.97; Tn = 500
w = np.array([(1 - lam) * lam ** (Tn - t) for t in range(1, Tn + 1)]); w /= w.sum()
f = ins[Fc].values; fm = w @ f; F = (w[:, None] * (f - fm)).T @ (f - fm)
Cd = B @ F @ B.T + np.diag(d); Sig = 255 * Cd
for i, s in enumerate(S): mine[f"3b_{s}_vol"] = np.sqrt(Sig[i, i])
ER = 0.045 + B @ [0.06, 0.01, 0.02]
# max Sharpe via the convex reformulation: min y'Sy s.t. (ER-rf)'y = 1, y>=0 ; w = y/sum(y)
ex = ER - 0.045
res = optimize.minimize(lambda y: y @ Sig @ y, np.ones(10), jac=lambda y: 2 * Sig @ y, method="SLSQP",
                        bounds=[(0, None)] * 10, constraints=[{"type": "eq", "fun": lambda y: ex @ y - 1}], options=dict(ftol=1e-20, maxiter=5000))
wsr = res.x / res.x.sum()
# risk parity via convex log-barrier: min 0.5 y'Sy - sum log y ; w = y/sum(y)  (unique ERC solution)
res = optimize.minimize(lambda y: 0.5 * y @ Sig @ y - np.log(y).sum(), np.ones(10), jac=lambda y: Sig @ y - 1 / y,
                        method="L-BFGS-B", bounds=[(1e-12, None)] * 10, options=dict(gtol=1e-14, ftol=1e-20, maxiter=10000))
wrp = res.x / res.x.sum()
for nm, ww in [("SR", wsr), ("RP", wrp)]:
    vol = np.sqrt(ww @ Sig @ ww)
    for i, s in enumerate(S): mine[f"3c_{s}_w{nm}"] = ww[i]
    mine[f"3c_{nm}_vol"] = vol; mine[f"3c_{nm}_sharpe"] = (ww @ ER - 0.045) / vol
    bp = B.T @ ww; tot = ww @ Cd @ ww
    for j, fn in enumerate(["Mkt", "SMB", "HML"]): mine[f"3d_{nm}_{fn}"] = bp[j] * (F @ bp)[j] / tot
    mine[f"3d_{nm}_Idio"] = (ww ** 2 * d).sum() / tot
    # ex-post attribution, own loop
    Ro = outs[S].values; fo = outs[Fc].values; wt = ww.copy(); Rp = []; contrib = []
    for t in range(len(Ro)):
        rp = wt @ Ro[t]; fw = wt @ B
        cf = fw * fo[t]; contrib.append(list(cf) + [rp - cf.sum()]); Rp.append(rp)
        wt = wt * (1 + Ro[t]) / (1 + rp)
    Rp = np.array(Rp); contrib = np.array(contrib); Rtot = np.prod(1 + Rp) - 1
    kk = np.log1p(Rtot) / Rtot; kt = np.log1p(Rp) / Rp
    ret_att = (contrib * (kt / kk)[:, None]).sum(0)
    sdp = Rp.std(ddof=1)
    vol_att = [np.polyfit(Rp, contrib[:, j], 1)[0] * sdp for j in range(4)]
    for j, fn in enumerate(["Mkt", "SMB", "HML", "Alpha"]):
        mine[f"3e_{nm}_ret_{fn}"] = ret_att[j]; mine[f"3e_{nm}_vol_{fn}"] = vol_att[j]
    mine[f"3e_{nm}_ret_Total"] = Rtot; mine[f"3e_{nm}_vol_Total"] = sdp

# ---------- P4 on the notebook's own simulation would need the exact draws; here we
# re-solve P4 independently on MY simulation and compare (agreement up to MC noise).
X4 = R5_mine.values
def ES(w):
    p = X4 @ w; q = np.quantile(p, .05); return -p[p <= q].mean()
def CES(w, e=1e-6):
    b0 = ES(w); return np.array([w[i] * (ES(w + e * np.eye(4)[i]) - b0) / e for i in range(4)])
# ES-RP via fixed-point iteration w_i ∝ w_i * (target / CES_i)   (different algorithm than SLSQP)
w4 = np.ones(4) / 4
for _ in range(500):
    c = CES(w4); w4 = w4 * (c.mean() / c) ** 0.5; w4 /= w4.sum()
for i, c in enumerate(tick): mine[f"4a_wESRP_{c}"] = w4[i]
mine["4a_ES"] = ES(w4)
print("own ES-RP CES/ES:", CES(w4) / ES(w4))
C4 = np.cov(X4.T)
res = optimize.minimize(lambda y: 0.5 * y @ C4 @ y - np.log(y).sum(), np.ones(4), method="L-BFGS-B", bounds=[(1e-12, None)] * 4,
                        options=dict(gtol=1e-14, ftol=1e-20))
wv = res.x / res.x.sum()
for i, c in enumerate(tick):
    mine[f"4b_wVolRP_{c}"] = wv[i]; mine[f"4b_ESshare_{c}"] = CES(wv)[i] / ES(wv)

# ---------- compare
rows = []
for idx, a in sheet.items():
    m = mine[idx]
    if isinstance(m, str):
        rows.append((idx, a, m, 0.0 if a == m else np.inf)); continue
    a = float(a); rel = abs(a - m) / max(abs(m), 1e-8)
    rows.append((idx, a, m, rel))
cmp = pd.DataFrame(rows, columns=["id", "sheet", "independent", "rel_diff"]).set_index("id")
pd.set_option("display.width", 200); pd.set_option("display.max_rows", 300)
det = cmp[~cmp.index.str.match(r"2[ce]_|4[ab]_|2a_(XYZ|QRS)_t_nu")]
print("\nDeterministic answers: max relative diff =", det.rel_diff.max())
print(det.sort_values("rel_diff", ascending=False).head(12))
print("\nSimulation-based answers (different seed & code => differences are MC noise):")
print(cmp[cmp.index.str.match(r"2[ce]_|4[ab]_")])
print("\nUnbounded t nu rows:\n", cmp.loc[["2a_XYZ_t_nu", "2a_QRS_t_nu"]])
