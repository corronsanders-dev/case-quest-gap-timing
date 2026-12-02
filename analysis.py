
"""Case Quest onset-timing benchmark: RECONSTRUCTION from the paper's written specification.
Run from the project root:  python repro/analysis.py
Outputs: results.json, tables/*.csv, figures/fig2_timing_loss.png
NOTE: reconstructed from the paper text; numbers may differ slightly from the paper.
"""
import json, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

GRADES = np.arange(3, 9)
REF = np.array([.47, .44, .52, .41, .36, .48])
CANDS = [2, 3, 4]                      # positions of Grades 5, 6, 7
MISS = 4.0
SCEN = ["Stable", "Persistently low", "One-year dip", "Small step", "Large step", "Gradual decline"]
NEG, POS = [0, 1, 2], [3, 4, 5]

def simulate(n_campus, seed):
    rng = np.random.Generator(np.random.PCG64(seed))
    P, N, K, V, sc, on, camp, strat = [], [], [], [], [], [], [], []
    for c in range(n_campus):
        coff = rng.normal(-.02, .045)
        for s in (0, 1):
            perm = rng.permutation(6)
            for j in range(6):
                scen = perm[j]
                soff = rng.normal(0, .028)
                e = np.zeros(6); e[0] = rng.normal(0, .024 / np.sqrt(1 - .45**2))
                for t in range(1, 6):
                    e[t] = .45 * e[t - 1] + rng.normal(0, .024)
                eff = np.zeros(6); onset = 0
                if scen == 1:
                    eff[:] = -rng.uniform(.09, .17)
                elif scen == 2:
                    onset = rng.integers(4, 8); eff[onset - 3] = -rng.uniform(.09, .20)
                elif scen in (3, 4):
                    onset = rng.integers(5, 8)
                    lo, hi = (.05, .11) if scen == 3 else (.12, .23)
                    eff[onset - 3:] = -rng.uniform(lo, hi)
                elif scen == 5:
                    onset = rng.integers(5, 8); loss = rng.uniform(.025, .065)
                    eff[onset - 3:] = -loss * np.arange(1, 6 - (onset - 3) + 1)
                p = np.clip(REF + coff + soff + e + eff, .02, .98)
                n = rng.integers(80, 221, 6) if s == 0 else rng.integers(6, 56, 6)
                k = rng.binomial(n, p)
                vis = (n >= 10) & (rng.random(6) >= (.025 if s == 0 else .08))
                P.append(p); N.append(n); K.append(k); V.append(vis)
                sc.append(scen); on.append(onset); camp.append(c); strat.append(s)
    ph = np.array(K) / np.array(N)
    return dict(p=ph, vis=np.array(V), scen=np.array(sc), onset=np.array(on),
                camp=np.array(camp), strat=np.array(strat), n=np.array(N))

def features(d):
    vis, z = d["vis"], np.where(d["vis"], d["p"] - REF, np.nan)
    T = vis.shape[1]; t = np.arange(T)
    zz = np.where(vis, z, 0.0)
    nO = vis.sum(1); mean = zz.sum(1) / np.maximum(nO, 1)
    S0 = (np.where(vis, (z - mean[:, None])**2, 0)).sum(1)
    gain, diff, valid, yoy, raw = [], [], [], [], []
    for tau in CANDS:
        L, R = vis & (t < tau), vis & (t >= tau)
        nL, nR = L.sum(1), R.sum(1)
        mL = np.where(L, zz, 0).sum(1) / np.maximum(nL, 1)
        mR = np.where(R, zz, 0).sum(1) / np.maximum(nR, 1)
        S1 = np.where(L, (z - mL[:, None])**2, 0).sum(1) + np.where(R, (z - mR[:, None])**2, 0).sum(1)
        ok = (nL >= 2) & (nR >= 2) & vis[:, tau]
        gain.append(S0 - S1); diff.append(mL - mR); valid.append(ok)
        yoy.append(np.where(vis[:, tau - 1] & vis[:, tau], zz[:, tau - 1] - zz[:, tau], -9))
        raw.append(np.where(vis[:, tau], d["p"][:, tau], 9))
    f = lambda a: np.array(a).T
    return dict(gain=f(gain), diff=f(diff), valid=f(valid), yoy=f(yoy), raw=f(raw))

GRD = np.array([5, 6, 7])
def flag_cp(F, lam, delta):
    ok = F["valid"] & (F["diff"] >= delta) & (F["gain"] > lam)
    g = np.where(ok, F["gain"], -np.inf); j = g.argmax(1)      # argmax picks earlier grade on ties
    return np.where(ok.any(1), GRD[j], 0)
def flag_yoy(F, eta):
    ok = F["valid"] & (F["yoy"] >= eta - 1e-12); j = ok.argmax(1)
    return np.where(ok.any(1), GRD[j], 0)
def flag_fix(F, q):
    ok = F["valid"] & (F["raw"] <= q + 1e-12); j = ok.argmax(1)
    return np.where(ok.any(1), GRD[j], 0)

def onset_loss(flag, onset, miss=MISS):
    return np.where(flag > 0, np.abs(flag - onset), miss)

def calibrate(d, F, cap=.20):
    neg = np.isin(d["scen"], NEG); pos = np.isin(d["scen"], POS)
    grids = {
        "cp": [(l, dl) for l in np.arange(0, .0421, .003) for dl in np.arange(.04, .1401, .02)],
        "yoy": [(e,) for e in np.arange(.04, .3201, .02)],
        "fix": [(q,) for q in np.arange(.10, .5601, .02)]}
    fn = {"cp": flag_cp, "yoy": flag_yoy, "fix": flag_fix}
    best = {}
    for m, grid in grids.items():
        cand = None
        for i, par in enumerate(grid):
            fl = fn[m](F, *par)
            fpr = (fl[neg] > 0).mean(); loss = onset_loss(fl[pos], d["onset"][pos]).mean()
            if fpr <= cap and (cand is None or (loss, fpr, i) < cand[:3]):
                cand = (loss, fpr, i, par)
        best[m] = dict(params=[round(float(x), 4) for x in cand[3]], cal_fpr=float(cand[1]), cal_loss=float(cand[0]))
    return best

def evaluate(d, F, flags):
    neg = np.isin(d["scen"], NEG); pos = np.isin(d["scen"], POS); out = {}
    for m, fl in flags.items():
        tp = (fl[pos] > 0).sum(); fp = (fl[neg] > 0).sum()
        prec, rec = tp / max(tp + fp, 1), tp / pos.sum()
        det = pos & (fl > 0)
        out[m] = dict(precision=prec, recall=rec, f1=2 * prec * rec / (prec + rec), fpr=fp / neg.sum(),
                      cond_mae=float(np.abs(fl[det] - d["onset"][det]).mean()),
                      loss=float(onset_loss(fl[pos], d["onset"][pos]).mean()),
                      exact_yield=float(((fl[pos] == d["onset"][pos])).mean()),
                      events_found=int(tp), false_flags=int(fp))
    return out

if __name__ == "__main__":
    os.makedirs("tables", exist_ok=True); os.makedirs("figures", exist_ok=True)
    cal, test = simulate(240, 301), simulate(480, 733)
    Fc, Ft = features(cal), features(test)
    best = calibrate(cal, Fc)
    pc, py, pf = best["cp"]["params"], best["yoy"]["params"], best["fix"]["params"]
    flags = {"Change point": flag_cp(Ft, *pc), "Year-over-year": flag_yoy(Ft, *py), "Fixed threshold": flag_fix(Ft, *pf)}
    res = evaluate(test, Ft, flags)
    pos = np.isin(test["scen"], POS); neg = np.isin(test["scen"], NEG)
    R = {"calibration": best, "table3": res, "n_series": int(len(test["scen"])), "n_events": int(pos.sum())}
    R["coverage"] = dict(cell=float(test["vis"].mean()),
                         series_with_split=float(Ft["valid"].any(1).mean()),
                         median_n=[float(np.median(test["n"][test["strat"] == s])) for s in (0, 1)])
    # bootstrap by campus
    rng = np.random.Generator(np.random.PCG64(811))
    ncamp = 480; camp = test["camp"]
    L = {m: onset_loss(fl, test["onset"]) * pos for m, fl in flags.items()}
    cnt = np.bincount(camp, weights=pos.astype(float), minlength=ncamp)
    idx = rng.integers(0, ncamp, (4000, ncamp))
    boot = {}
    for b in ("Year-over-year", "Fixed threshold"):
        dsum = np.bincount(camp, weights=L["Change point"] - L[b], minlength=ncamp)
        dist = dsum[idx].sum(1) / cnt[idx].sum(1)
        boot[b] = dict(mean=float(dsum.sum() / cnt.sum()), lo=float(np.percentile(dist, 1.25)), hi=float(np.percentile(dist, 98.75)))
    R["bootstrap_diff_vs"] = boot
    # sensitivity
    R["sens"] = {str(c): {m: float(onset_loss(fl[pos], test["onset"][pos], c).mean()) for m, fl in flags.items()} for c in (2, 3)}
    comp = test["vis"].all(1)
    R["complete_series"] = dict(n=int(comp.sum()), loss={m: float(onset_loss(fl[pos & comp], test["onset"][pos & comp]).mean()) for m, fl in flags.items()})
    # strata audit
    rows = []
    for s, nm in ((0, "Larger"), (1, "Smaller")):
        ms = test["strat"] == s
        for m, fl in flags.items():
            rows.append(dict(stratum=nm, rule=m, visible=test["vis"][ms].mean(), scorable=Ft["valid"].any(1)[ms].mean(),
                             recall=(fl[pos & ms] > 0).mean(), fpr=(fl[neg & ms] > 0).mean(),
                             loss=onset_loss(fl[pos & ms], test["onset"][pos & ms]).mean()))
    pd.DataFrame(rows).round(3).to_csv("tables/table4_strata.csv", index=False)
    # scenario table
    rows = []
    for k, nm in enumerate(SCEN):
        ms = test["scen"] == k
        rows.append(dict(scenario=nm, series=int(ms.sum()), **{m: round(float((fl[ms] > 0).mean()), 3) for m, fl in flags.items()},
                         **{m + " loss": round(float(onset_loss(fl[ms], test["onset"][ms]).mean()), 3) if k in POS else None for m, fl in flags.items()}))
    sc = pd.DataFrame(rows); sc.to_csv("tables/table5_scenarios.csv", index=False)
    pd.DataFrame(res).T.round(3).to_csv("tables/table3_benchmark.csv")
    r, f = res["Change point"]["recall"], res["Change point"]["fpr"]
    R["ppv_at_10pct"] = float(r * .1 / (r * .1 + f * .9))
    json.dump(R, open("results.json", "w"), indent=2, default=float)
    # Figure 2
    names = ["Small step", "Large step", "Gradual decline"]
    fig, ax = plt.subplots(figsize=(7, 4), dpi=200)
    sty = {"Change point": ("#0b6e6e", ""), "Year-over-year": ("#d0d3d9", "///"), "Fixed threshold": ("white", "..")}
    w = .26
    for i, (m, (c, h)) in enumerate(sty.items()):
        v = [sc.loc[sc.scenario == n, m + " loss"].iloc[0] for n in names]
        ax.bar(np.arange(3) + (i - 1) * w, v, w, color=c, hatch=h, edgecolor="#1f2933", label=m)
    ax.set_xticks(range(3)); ax.set_xticklabels(names); ax.set_ylim(0, 4)
    ax.set_ylabel("Mean timing loss (grades)")
    ax.set_title("Change-point timing has the lowest loss for every event type", fontsize=11, fontweight="bold")
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper center")
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    plt.tight_layout(); plt.savefig("figures/fig2_timing_loss.png"); 
    print(json.dumps(R, indent=1, default=float)); print(sc.to_string())
