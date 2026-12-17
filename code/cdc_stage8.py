#!/usr/bin/env python3
"""Stage 8: published vehicle values, the proved controller, and the test of the learned wind model.

Uses the networks already trained by cdc_se3.py (tcn_seed*.pt), so nothing is trained again.
For every test window it computes the certified deadline with four wind forecasts (none, last value, ridge, TCN),
then flies the proved controller and the baselines in simulation with the recorded wind force.
"""
import os
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ[v] = "1"
import argparse, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from multiprocessing import Pool
import numpy as np, pandas as pd, torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import cdc_se3 as M, certificate as C

FMAX = 2.0*M.M_BASE*M.G                          # N. 88 % of the maker's 4 x 2100 g (DJI E800), an allowance for battery sag
GAINS = ((1.5, 200, 1.1, 25), (1.25, 200, 1.1, 12), (1.0, 150, 1.1, 12))          # position gain k, kR, damping ratio, yaw kR
T_MAX, CAPS = 4.0, (0.5, 1.0)                    # s; required certified error (m)

def par(g=GAINS[0], lag=.065, ctau=.017, J=(.072, .072, .132)):
    P = C.Par(); P.k, P.kR, z, P.kRz = g; P.lam, P.kW, P.kWz = .02, 2*z*P.kR**.5, 2*P.kRz**.5
    P.J, P.lam_m, P.ctau, P.lever = np.array(J), lag, ctau, .65/2/2**.5; return P

def deadline(e0, fc, eps, mass, P, h=.008):
    """smallest certified T found by bisection; eps: function of T. Confirmed on a grid twice as fine."""
    def ok(T, h=h):
        r = C.certify(round(T/h)*h, e0, fc, eps(T), mass, FMAX, P, h=h); return r if r is not None and r["ok"] else None
    lo, hi = .8, T_MAX
    if ok(hi) is None: return None
    while hi-lo > .05:
        m = (lo+hi)/2
        if ok(m) is not None: hi = m
        else: lo = m
    for T in (hi, hi+.05, hi+.1, hi+.2):
        if T <= T_MAX:
            r = ok(T, .004)
            if r is not None: return r
    return None

def job(a):
    i, name, e0, c, E, S, F, mass, seed = a; fc = np.zeros((3, 3)); fc[:, :2] = c; Ks = M.KS*M.DT
    ix = lambda T: min(int(np.searchsorted(Ks, T-1e-9)), 3); best = []
    for g in GAINS:
        P = par(g); r = deadline(e0, fc, lambda T: E[ix(T)], mass, P)
        if r is not None: best.append((r["T"], r["err"], g))
    s = np.linspace(0, 1, 50)[:, None]; D = np.linalg.norm(fc[0]+s*fc[1]+s*s*fc[2], axis=1).max(); d = np.linalg.norm(e0); out = []
    for cap in CAPS:
        q = min([b for b in best if b[1] <= cap], default=None); row = dict(case=i, forecast=name, cap=cap, d=d, mass=mass, eps2=E[1], certified=q is not None)
        if q is not None:
            T, err, g = q; row.update(T=T, cert=err, k=g[0], ratio=T/(2*np.sqrt(d/(FMAX/mass+D+1.044*E[ix(T)]))), held=bool(S[ix(T)] <= E[ix(T)]))
            if name == "TCN":
                def w(t):
                    x = np.clip(t/M.DT-.5, 0, M.HOR-1.001); j = int(x); f = np.zeros(3); f[:2] = F[j]*(1-x+j)+F[j+1]*(x-j); u = t/T_MAX
                    return f - (fc[0]+u*fc[1]+u*u*fc[2])
                m = C.simulate(T, e0, fc, w, mass, FMAX, par(g), np.random.default_rng(seed)); row.update(sim=m["err"], sat=m["sat"] > 0)
        out.append(row)
    return out

def sens(a):
    lag, ct = a; fc = np.array([[.8, -.4, 0], [.2, .1, 0], [-.1, .1, 0]]); b = []
    for g in GAINS:
        r = deadline(np.array([5., 0, 0]), fc, lambda T: .5, 3.93, par(g, lag, ct))
        if r is not None and r["err"] <= 1: b.append((r["T"], r["err"], g[0]))
    T, e, k = min(b, default=(np.nan,)*3); return dict(motor_lag_ms=1000*lag, torque_ratio_m=ct, deadline_s=T, certified_error_m=e, k=k)

def tune_job(a):
    ct, opt, T, d, u, F, seed = a; g, kR, bf = opt; n = len(d)
    e = M.simulate(ct, np.full(n, T), d, u, np.zeros((n, 3, 2)), F, np.full(n, M.M_BASE+.25), np.full(n, FMAX), np.random.default_rng(seed), g, kR=float(kR), kW=2.2*kR**.5, bf=bf)["err"]
    return ct, opt, float(np.nan_to_num(np.median(e), nan=1e6))

def main():
    ap = argparse.ArgumentParser()
    for a, d in (("--data", "flights.zip"), ("--params", "parameters.csv"), ("--models", "results"), ("--out", "results_stage8")): ap.add_argument(a, default=d)
    ap.add_argument("--seeds", type=int, default=5); ap.add_argument("--cases", type=int, default=100); ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); t0 = time.time(); torch.set_num_threads(1)
    P0 = par(); M.J, M.MOTOR_LAG, M.ROTOR = P0.J, P0.lam_m, (P0.lever, P0.ctau)
    fl = M.load_flights(a.data, a.params); rows, base, cov = [], [], []
    with Pool(a.workers) as pool:
        SE = pd.DataFrame(pool.map(sens, [(l, c) for l in (.03, .05, .065) for c in (.0076, .012, .017)])); print(SE.round(4).to_string(index=False), flush=True)
        for seed in range(a.seeds):
            sp = M.split(fl, seed); cat = lambda I, st: [np.concatenate(z) for z in zip(*[M.windows(fl[i], st) for i in I])]
            st = torch.load(f"{a.models}/tcn_seed{seed}.pt", map_location="cpu", weights_only=False); net = M.Net("TCN"); net.load_state_dict(st["state"]); net.eval()
            mu, sd = (torch.tensor(np.asarray(st[k]), dtype=torch.float32) for k in ("mu", "sd"))
            def tcn(X):
                x = torch.tensor(X, dtype=torch.float32)
                with torch.no_grad(): return net((x-mu)/sd, x).numpy().astype(float)
            Xt, Yt = cat(sp["train"], 5); ridge = M.train_ridge(Xt, Yt); n0 = lambda X: np.zeros((len(X), 2))
            FC = {"None": lambda X: np.zeros((len(X), 3, 2)), "Last value": lambda X: np.stack([X[:, -5:, :2].mean(1).astype(float), n0(X), n0(X)], 1), "Ridge": ridge, "TCN": tcn}
            # baselines (position gain, attitude gain, filter) are tuned on calibration flights at a 2.4 s deadline
            cx, cy = cat(sp["cal"], M.HOR); rg = np.random.default_rng(50+seed); j = rg.permutation(len(cx))[:100]; cx, cy = cx[j], cy[j]; n = len(j)
            dirs = lambda r, n: (lambda u: u/np.linalg.norm(u, axis=1)[:, None])(r.normal(size=(n, 3))*np.array([1, 1, .3]))
            d, u = rg.uniform(1, 8, n), dirs(rg, n)
            grid = {"Geometric PD": (.5, .75, 1., 1.25), "INDI": (.75, 1., 1.25, 1.5), "L1-style": (.75, 1., 1.25, 1.5), "Predefined-time": (4, 8, 12, 16, 24), "Path + INDI": (.4, .6, 1., 1.25)}
            res = pool.map(tune_job, [(ct, (g, kr, bf), 2.4, d, u, cy, 3) for ct, gs in grid.items() for g in gs for kr in (40, 70, 120, 200) for bf in ((.03,) if ct == "Path + INDI" else (.03, .1))], chunksize=1)
            gain = {ct: min((r for r in res if r[0] == ct), key=lambda r: r[2])[1] for ct in grid}
            print("seed", seed, "baseline settings (gain, kR, filter):", gain, flush=True)
            W = {i: M.windows(fl[i], M.HOR) for s in ("val", "cal", "test", "windy") for i in sp[s]}; B = {}
            for name, f in FC.items():
                P = {i: f(W[i][0]) for i in W}; SC = {i: M.scores(P[i], W[i][1])[0] for i in W}
                Z = np.concatenate([M.scale_feat(W[i][0]) for i in sp["val"]]); L = np.log(np.concatenate([SC[i][:, -1] for i in sp["val"]])+.02)
                w = np.linalg.solve(Z.T@Z+np.eye(Z.shape[1]), Z.T@L); sig = {i: np.exp(np.clip(M.scale_feat(W[i][0])@w, -4, 3)) for i in W}
                q1 = M.cq(np.concatenate([SC[i]/sig[i][:, None] for i in sp["cal"]])); B[name] = (P, SC, {i: M.run_bound(SC[i], sig[i], q1, True) for i in W})
            for gi, g in enumerate(("test", "windy")):
                rng = np.random.default_rng(100+seed); I = sp[g]; N = sum(len(W[i][0]) for i in I); j = rng.permutation(N)[:a.cases]; n = len(j)
                pick = lambda D: np.concatenate([D[i] for i in I])[j]; F = pick({i: W[i][1] for i in I}); ms = np.concatenate([np.full(len(W[i][0]), fl[i]["mass"]) for i in I])[j]
                d, u = rng.uniform(1, 8, n), dirs(rng, n); jobs = []
                for name in FC:
                    c, S, E = (pick(x) for x in B[name]); jobs += [(q, name, d[q]*u[q], c[q], E[q], S[q], F[q], ms[q], 1000*seed+q) for q in range(n)]
                    al = [np.concatenate([x[i] for i in I]) for x in B[name][1:]]
                    cov += [dict(seed=seed, group=g, forecast=name, horizon_s=K*M.DT, coverage=(al[0][:, h] <= al[1][:, h]).mean(), bound=al[1][:, h].mean()) for h, K in enumerate(M.KS)]
                R = pd.DataFrame([r for x in pool.imap_unordered(job, jobs, chunksize=2) for r in x]).sort_values(["forecast", "cap", "case"]); R["seed"], R["group"] = seed, g; rows.append(R)
                q = R[(R.forecast == "TCN") & (R.cap == 1.) & R.certified]
                if len(q):
                    cs, T = q.case.values, q["T"].values; m = len(cs); c = pick(B["TCN"][0])[cs]
                    for ct in ("Path + INDI", "Geometric PD", "INDI", "L1-style", "Predefined-time"):
                        r = M.simulate(ct, T, d[cs], u[cs], c, F[cs], ms[cs], np.full(m, FMAX), np.random.default_rng(7), gain[ct][0], kR=float(gain[ct][1]), kW=2.2*gain[ct][1]**.5, bf=gain[ct][2])
                        base.append(pd.DataFrame(dict(seed=seed, group=g, controller=ct, case=cs, err=r["err"], cert=q.cert.values, sat=r["sat"] > 0)))
                print(f"seed {seed} {g} done, {time.time()-t0:.0f} s", flush=True)
                pd.concat(rows).to_csv(f"{a.out}/stage8_cases.csv", index=False)
    R, V = pd.concat(rows), pd.DataFrame(cov); txt = []; order = ["None", "Last value", "Ridge", "TCN"]; V.to_csv(f"{a.out}/stage8_coverage.csv", index=False); SE.to_csv(f"{a.out}/stage8_sensitivity.csv", index=False)
    q = R.assign(in3=R.certified & (R.ratio <= 3), held=R.held.astype(float)).groupby(["group", "cap", "forecast"]).agg(cases=("case", "size"), mean_bound_2s=("eps2", "mean"), certified=("certified", "mean"), within_3x=("in3", "mean"), median_T=("T", "median"), median_ratio=("ratio", "median"), median_cert_error=("cert", "median"), bound_held=("held", "mean")).reindex(order, level="forecast")
    txt += ["A. CERTIFIED DEADLINE BY WIND FORECAST (cap = required certified error, m; medians over certified cases only)\n"+q.round(3).to_string()]
    pr = []
    for (g, cap), x in R.groupby(["group", "cap"]):
        t = x.pivot_table(index=["seed", "case"], columns="forecast", values="T")
        for o in order[:3]:
            z = (t["TCN"]-t[o]).dropna() if {"TCN", o} <= set(t) else pd.Series(dtype=float); pr.append(dict(group=g, cap=cap, compared_with=o, shared_cases=len(z), median_change_s=z.median(), TCN_shorter=(z < -.03).mean(), TCN_longer=(z > .03).mean()))
    txt += ["B. SAME CASES, DEADLINE WITH TCN MINUS DEADLINE WITH THE OTHER FORECAST\n"+pd.DataFrame(pr).round(3).to_string(index=False)]
    x = R[(R.forecast == "TCN") & (R.cap == 1.) & R.certified]; x = pd.DataFrame(dict(seed=x.seed, group=x.group, controller="CDC-SE(3), proved", case=x.case, err=x.sim.astype(float), cert=x.cert, sat=x.sat.astype(bool), held=x.held.astype(bool)))
    L = pd.concat([x]+base); L.to_csv(f"{a.out}/stage8_closed_loop.csv", index=False)
    txt += ["C. CLOSED LOOP at the certified deadline (TCN, cap 1 m), recorded wind force\n"+L.assign(ok=L.err <= L.cert, e10=L.err <= .1).groupby(["group", "controller"], sort=False).agg(cases=("err", "size"), within_certified=("ok", "mean"), within_10cm=("e10", "mean"), median_cm=("err", lambda v: 100*v.median()), p95_cm=("err", lambda v: 100*v.quantile(.95)), saturated=("sat", "mean")).round(3).to_string()]
    h = x[x.held]; txt += [f"Proved controller, cases where the wind bound held: {len(h)}; broke the certified error: {(h.err > h.cert).sum()}; saturated: {h.sat.sum()}"]
    txt += ["D. COVERAGE BY HORIZON (target 0.90) AND MEAN BOUND, TCN\n"+V[V.forecast == "TCN"].groupby(["group", "horizon_s"])[["coverage", "bound"]].mean().round(3).to_string()]
    txt += ["E. SENSITIVITY: 5 m, wind bound 0.5 m/s^2, required error 1 m (nan = not certified within 4 s)\n"+SE.round(4).to_string(index=False)]
    txt = "\n\n".join(txt); open(f"{a.out}/summary_stage8.txt", "w").write(txt+"\n"); print(txt)
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300, "savefig.bbox": "tight"})
    fig, ax = plt.subplots(1, 2, figsize=(6.8, 2.6), sharey=True)
    for k, (g, t) in enumerate((("test", "Similar wind"), ("windy", "Windiest flights (unseen)"))):
        for cap, mk, cl in ((.5, "o", "#1f4e79"), (1., "s", "#c55a11")):
            z = R[(R.group == g) & (R.cap == cap)].groupby(["forecast", "seed"]).certified.mean().unstack().reindex(order)
            ax[k].plot(range(4), z.mean(axis=1), mk, color=cl, label=f"error ≤ {cap:g} m"); [ax[k].plot(range(4), z[s], ".", color=cl, alpha=.35, ms=3) for s in z]
        ax[k].set_xticks(range(4)); ax[k].set_xticklabels(order); ax[k].set_title(t, loc="left", fontsize=8); ax[k].set_xlabel("Wind forecast")
    ax[0].set_ylabel("Share of cases certified within 4 s"); ax[0].set_ylim(-.03, 1.03); ax[1].legend(frameon=False); fig.savefig(f"{a.out}/fig_stage8_certified.png"); plt.close(fig)
    print(f"finished in {time.time()-t0:.0f} s; results in {a.out}")

if __name__ == "__main__": main()
