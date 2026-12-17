#!/usr/bin/env python3
"""CDC-SE(3): certified-deadline quadrotor control with conformally calibrated wind residuals.

Stages (one run does all):
  1. read the CMU flights, compute the horizontal aerodynamic force per unit mass
  2. split by WHOLE FLIGHTS; the windiest 25 % of flights are never used for training or calibration
  3. train ridge, MLP, GRU and a physics-informed TCN to predict the force over the next 4 s
  4. calibrate the error bound (fixed / scaled / online / scaled+online conformal)
  5. closed-loop SE(3) simulation driven by the recorded forces, against five baselines
Outputs go to --out: CSV tables, figures, summary.txt

Data: Rodrigues et al., Scientific Data 2021, doi:10.1038/s41597-021-00930-x (CC BY 4.0)
"""
import argparse, glob, json, os, time, zipfile
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ----------------------------------------------------------------- settings
DT = 0.1                 # s, resampling step of the flight data
HIST, HOR = 30, 40       # 3 s of history, 4 s prediction horizon
ALPHA = 0.10             # target miss rate of the bound (90 % coverage)
KS = np.array([10, 20, 30, 40])      # horizons (steps) at which the bound is calibrated
M_BASE = 3.68            # kg, take-off mass without payload (data paper)
# ASSUMED vehicle values: NOT in the dataset. Replace with identified values before publication.
TWR = 2.0                             # maximum thrust / weight at base mass
J = np.array([0.05, 0.05, 0.09])      # kg m^2
TAU_MAX = np.array([5.0, 5.0, 1.0])   # N m
MOTOR_LAG = 0.03                      # s
ROTOR = None                          # (lever m, torque/thrust ratio m): if set, limits act on each rotor, not on thrust and torque
G = 9.81
K_POS, EPS_R, ETA = 4.0, 0.05, 0.25   # position gain, tilt-error budget (rad), torque share for the path
C1 = 1 + 2 * np.exp(-2)               # peak feedback constant of the critically damped loop
SEPTIC = np.array([1, 0, 0, 0, -35, 84, -70, 20.0])

# ----------------------------------------------------------------- 1. data
def quat_R(q):
    x, y, z, w = q.T
    return np.stack([np.stack([1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)], 1),
                     np.stack([2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)], 1),
                     np.stack([2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)], 1)], 1)

def load_flights(zip_path, par_path):
    par = pd.read_csv(par_path, dtype={"altitude": str}).set_index("flight")
    out, skipped, kern = [], 0, np.hanning(9)[1:-1]
    kern = kern / kern.sum()
    with zipfile.ZipFile(zip_path) as zf:
        names = [n for n in zf.namelist() if n.endswith(".csv") and "__MACOSX" not in n]
        for nm in sorted(names, key=lambda s: int(os.path.basename(s)[:-4])):
            fid = int(os.path.basename(nm)[:-4])
            d = pd.read_csv(zf.open(nm)).drop_duplicates("time")
            t = d.time.values
            spd = np.hypot(d.velocity_x, d.velocity_y)
            if fid not in par.index or np.percentile(spd, 95) < 3 or np.diff(t).max() > 1.0:
                skipped += 1; continue
            R = quat_R(d[["orientation_x", "orientation_y", "orientation_z", "orientation_w"]].values)
            yaw = np.arctan2(R[:, 1, 0], R[:, 0, 0])
            th = np.deg2rad(d.wind_angle.values) + yaw
            # IMU axes are (y, x, -z) of the attitude frame; gravity is included in the z reading
            A = np.c_[d.linear_acceleration_y, d.linear_acceleration_x, -d.linear_acceleration_z - G,
                      d.velocity_x, d.velocity_y, d.velocity_z, R[:, 2, 0], R[:, 2, 1],
                      d.angular_y, d.angular_x, -d.angular_z, d.battery_current*d.battery_voltage/500,
                      d.wind_speed*np.sin(th), d.wind_speed*np.cos(th), d.position_z - d.position_z.iloc[0]]
            tt = np.arange(t[0], t[-1], DT)
            X = A[np.searchsorted(t, tt, side="right") - 1]           # last known sample: causal
            lab = np.stack([np.interp(tt, t, A[:, j]) for j in (0, 1)], 1)
            lab = np.stack([np.convolve(lab[:, j], kern, "same") for j in (0, 1)], 1)
            air = np.where(X[:, 14] > 5)[0]
            if len(air) < 600: skipped += 1; continue
            X, lab = X[air[0]:air[-1]], lab[air[0]:air[-1]]
            cr = np.hypot(X[:, 3], X[:, 4]) > 3
            wind = np.median(np.linalg.norm(X[cr][:, 12:14] - X[cr][:, 3:5], axis=1)) if cr.any() else np.nan
            out.append(dict(id=fid, mass=M_BASE + par.loc[fid, "payload"]/1000, date=par.loc[fid, "date"],
                            wind=wind, X=X[:, :12].astype(np.float32), y=lab.astype(np.float32)))
    out = [o for o in out if np.isfinite(o["wind"])]
    print(f"flights used {len(out)}, skipped {skipped} (hover, idle, short, or recording gap over 1 s)")
    return out

def windows(o, stride):
    s = np.arange(HIST, len(o["X"]) - HOR - 4, stride)
    return (np.stack([o["X"][i-HIST:i] for i in s]), np.stack([o["y"][i:i+HOR] for i in s]))

def split(fl, seed):
    order = sorted(range(len(fl)), key=lambda i: fl[i]["wind"])
    n = int(.75*len(fl)); lo, hi = np.array(order[:n]), np.array(order[n:])
    np.random.default_rng(seed).shuffle(lo)
    c = (np.cumsum([.55, .10, .17])*n).astype(int)
    return dict(train=lo[:c[0]], val=lo[c[0]:c[1]], cal=lo[c[1]:c[2]], test=lo[c[2]:], windy=hi)

# ----------------------------------------------------------------- 2. models
# every model returns a quadratic in time per axis, so the planned attitude command is smooth
TAUH = (np.arange(HOR)+.5)/HOR
BASIS = np.stack([np.ones(HOR), TAUH, TAUH**2], 1)          # HOR x 3
PROJ = np.linalg.pinv(BASIS)

class Net(nn.Module):
    def __init__(self, kind, nin=12, h=48):
        super().__init__()
        self.kind = kind
        if kind == "MLP":
            self.b = nn.Sequential(nn.Flatten(), nn.Linear(nin*HIST, 128), nn.GELU(), nn.Dropout(.1), nn.Linear(128, h), nn.GELU())
        elif kind == "GRU":
            self.b = nn.GRU(nin, h, batch_first=True)
        else:
            self.c = nn.ModuleList([nn.Conv1d(nin if i == 0 else h, h, 3, dilation=2**i) for i in range(4)])
            self.drop = nn.Dropout(.1)
        self.out = nn.Linear(h, 6); nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)
        if kind == "TCN":                                    # physics part: drag + decaying last value
            self.lin, self.quad = nn.Parameter(torch.zeros(2)), nn.Parameter(torch.zeros(2))
            self.mix = nn.Parameter(torch.tensor([.5, 0., 0.]))
            self.bias = nn.Parameter(torch.zeros(2))

    def forward(self, z, x):                                 # z: normalised history, x: raw history
        if self.kind == "MLP": h = self.b(z)
        elif self.kind == "GRU": h = self.b(z)[0][:, -1]
        else:
            h = z.transpose(1, 2)
            for i, c in enumerate(self.c):
                r = nn.functional.gelu(c(nn.functional.pad(h, (2*2**i, 0))))
                h = self.drop(r) + (h if h.shape[1] == r.shape[1] else 0)
            h = h[:, :, -1]
        o = self.out(h).view(-1, 3, 2)
        if self.kind == "TCN":
            v, last = x[:, -5:, 3:5].mean(1), x[:, -5:, :2].mean(1)
            c0 = self.lin*v + self.quad*v*v.abs() + self.bias
            o = o + self.mix[None, :, None]*last[:, None] + torch.stack([c0, 0*c0, 0*c0], 1)
        return o

def train_net(kind, Xt, Yt, Xv, Yv, dev, epochs, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    mu, sd = Xt.mean((0, 1)), Xt.std((0, 1)) + 1e-4
    T = lambda a: torch.tensor(a, dtype=torch.float32, device=dev)
    B, MU, SD = T(BASIS), T(mu), T(sd)
    xt, yt, xv, yv = T(Xt), T(Yt), T(Xv), T(Yv)
    net = Net(kind).to(dev)
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-2)
    steps = epochs*(len(xt)//256 + 1); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, total_steps=steps)
    best, state, wait = 1e9, None, 0
    pred = lambda x: torch.einsum("hk,nkj->nhj", B, net((x-MU)/SD, x))
    for ep in range(epochs):
        net.train(); p = torch.randperm(len(xt), device=dev)
        for i in range(0, len(p), 256):
            j = p[i:i+256]; opt.zero_grad()
            loss = (pred(xt[j]) - yt[j]).pow(2).sum(-1).add(1e-4).sqrt().mean()
            loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step(); sch.step()
        net.eval()
        with torch.no_grad(): v = (pred(xv) - yv).norm(dim=-1).mean().item()
        if v < best - 1e-4: best, state, wait = v, {k: a.clone() for k, a in net.state_dict().items()}, 0
        else: wait += 1
        if wait >= 12: break
    net.load_state_dict(state); net.eval()
    def f(X):
        with torch.no_grad(): return net((T(X)-MU)/SD, T(X)).cpu().numpy().astype(float)
    return f, sum(p.numel() for p in net.parameters()), state, (mu, sd)

def train_ridge(Xt, Yt, lam=30.):
    def phi(X):
        m = X.reshape(len(X), 6, 5, -1).mean(2); v = m[:, -1]
        return np.c_[m.reshape(len(X), -1), v*np.abs(v)]
    P = phi(Xt); mu, sd = P.mean(0), P.std(0)+1e-6; Z = np.c_[(P-mu)/sd, np.ones(len(P))]
    C = np.einsum("kh,nhj->nkj", PROJ, Yt).reshape(len(P), -1)
    W = np.linalg.solve(Z.T@Z + lam*np.diag(np.r_[np.ones(P.shape[1]), 1e-6]), Z.T@C)
    return lambda X: (np.c_[(phi(X)-mu)/sd, np.ones(len(X))]@W).reshape(-1, 3, 2)

# ----------------------------------------------------------------- 3. conformal bounds
def scores(c, Y):                      # largest error up to each horizon in KS
    e = np.linalg.norm(Y - np.einsum("hk,nkj->nhj", BASIS, c), axis=2)
    m = np.maximum.accumulate(e, 1); return m[:, KS-1], e

def scale_feat(X):
    f, v = X[:, :, :2], X[:, :, 3:5]
    return np.c_[np.ones(len(X)), np.linalg.norm(f[:, -5:].mean(1), axis=1), f.std(1).sum(1), v.std(1).sum(1),
                 np.abs(X[:, :, 8:11]).mean((1, 2)), np.linalg.norm(X[:, -5:, 6:8].mean(1), axis=1), X[:, :, 11].std(1)]

def cq(s):                              # finite-sample conformal quantile, per horizon
    k = min(int(np.ceil((len(s)+1)*(1-ALPHA))), len(s)) - 1; return np.sort(s, 0)[k]

def run_bound(S, sig, q0, online, gam=.1):
    q, E = q0.copy(), np.empty_like(S)
    for i in range(len(S)):             # the label of window i is known before window i+1 starts
        E[i] = np.maximum.accumulate(q)*sig[i]
        if online: q = np.maximum(.05*q0, q + gam*q0*((S[i] > q*sig[i]) - ALPHA))
    return E

# ----------------------------------------------------------------- 4. certified deadline and simulation
def poly(c, t, k):                      # k-th derivative of the quadratic force forecast; t in s, c: n x 3 x 2
    H = HOR*DT; s = np.minimum(t/H, 1.0)
    b = [np.stack([np.ones_like(s), s, s*s]), np.stack([0*s, 1+0*s, 2*s])/H, np.stack([0*s, 0*s, 2+0*s])/H**2][k]
    out = np.zeros((len(c), 3)); out[:, :2] = np.einsum("kn,nkj->nj", b, c); return out

def sept(q, k): return np.polynomial.polynomial.polyval(q, np.polynomial.polynomial.polyder(SEPTIC, k) if k else SEPTIC)

def plan(t, T, d, u, c):                # planned specific thrust vector and its first two derivatives
    q = np.minimum(t/T, 1.0); on = (t < T)
    r = [(d/T**k*sept(q, k)*(on if k else 1))[:, None]*u for k in range(5)]
    a = r[2] - poly(c, t, 0) + np.array([0, 0, G]); return r, a, r[3]-poly(c, t, 1), r[4]-poly(c, t, 2)

def b3_rates(a, da, dda):
    n = np.linalg.norm(a, axis=1)[:, None]; b = a/n; dot = lambda x, y: (x*y).sum(1)[:, None]
    db = (da - b*dot(b, da))/n
    ddb = (dda - b*dot(b, dda) - 2*dot(b, da)*db)/n - b*dot(db, db)
    return b, db, ddb

def deadline(d, u, c, eps, mass, fmax, grid=np.arange(.8, HOR*DT+1e-9, .05)):
    """smallest T on the grid whose thrust and torque certificates hold; eps: n x len(KS), m/s^2"""
    best = np.full(len(d), np.nan)
    for T in grid[::-1]:
        e = eps[:, np.searchsorted(KS*DT, T-1e-9)]; wb = e + fmax/mass*np.sin(EPS_R); ok = np.ones(len(d), bool); Tn = np.full(len(d), T)
        for s in np.linspace(0, .999, 41):
            _, a, da, dda = plan(s*Tn, Tn, d, u, c); n = np.linalg.norm(a, axis=1); _, db, ddb = b3_rates(a, da, dda)
            ok &= (n + C1*wb <= fmax/mass) & (a[:, 2] > C1*wb + 1) & (J[0]*np.linalg.norm(ddb, axis=1) <= ETA*TAU_MAX[0])
        best = np.where(ok, T, best)    # overwritten downwards: ends at the smallest certified T
    return best

def attitude(b3):
    b2 = np.cross(b3, np.array([1., 0, 0])); b2 /= np.linalg.norm(b2, axis=1)[:, None]
    return np.stack([np.cross(b2, b3), b2, b3], 2)

FB_TAU = 0.05              # s, low-pass filter on the position feedback
CTRLS = ("CDC-SE(3)", "Path + INDI", "Path, no wind model", "Geometric PD", "INDI", "L1-style", "Predefined-time")
TUNE = {"Geometric PD": (.5, .75, 1, 1.5, 2), "INDI": (.5, .75, 1, 1.5, 2), "L1-style": (.5, .75, 1, 1.5, 2), "Predefined-time": (1, 2, 3, 4, 6, 8)}

def simulate(ctrl, T, d, u, c, F, mass, fmax, rng, gain=1., dt=2e-3, kR=300., kW=32., noise=True, bf=.03):
    """F: recorded force per unit mass, n x HOR x 2. All controllers share vehicle, noise, lag and attitude loop.
    INDI and L1-style are simplified outer-loop versions; Predefined-time follows Liao et al. 2024 with thrust limiting."""
    n = len(d); e, v = d[:, None]*u, np.zeros((n, 3)); tr = lambda A: np.transpose(A, (0, 2, 1))
    _, a, da, dda = plan(np.zeros(n), T, d, u, c); R = attitude(a/np.linalg.norm(a, axis=1)[:, None]); W = np.zeros((n, 3))
    fa, ta = np.linalg.norm(a, axis=1)*mass, np.zeros((n, 3)); ne, nv = np.zeros((n, 3)), np.zeros((n, 3)); b = np.exp(-dt/.01)
    err = np.full(n, np.nan); sat, tsat, tilt = np.zeros(n), np.zeros(n), np.zeros(n)
    f0 = poly(c, np.zeros(n), 0); fh, vh = f0.copy(), v.copy(); Wp = None; b3p = None; fbf = np.zeros((n, 3))
    r_ = .3; Tc = (gain*T/2**.5)[:, None]; S = lambda x, p: np.sign(x)*np.abs(x)**p
    kg = 8/r_/Tc + (2-r_)/2*2**(1-r_/2)*2/r_/Tc; kg3 = 2**(1+r_/2)*6**(r_/2)*4**(r_/2)*2/r_/Tc
    kv1, kv2, kv3 = 2/r_/Tc, .5**(1-r_/2)*2/r_/Tc, .5**(1+r_/2)*6**(r_/2)*4**(r_/2)*2/r_/Tc
    for i in range(int(np.ceil(T.max()/dt)) + 2):
        t = np.full(n, i*dt); act = t < T; hit = ~act & np.isnan(err); err[hit] = np.linalg.norm(e[hit], axis=1)
        k = np.minimum(i*dt/DT, HOR-1.001); j = int(k); fw = np.zeros((n, 3)); fw[:, :2] = F[:, j]*(1-k+j) + F[:, j+1]*(k-j)
        if noise:
            ne = b*ne + np.sqrt(1-b*b)*.005*rng.normal(size=(n, 3)); nv = b*nv + np.sqrt(1-b*b)*.03*rng.normal(size=(n, 3))
        x, y = e+ne, v+nv; path = ctrl.startswith(("CDC", "Path"))
        cc = c if ctrl == "CDC-SE(3)" else 0*c
        r, a, da, dda = plan(t, T, d, u, cc)
        if ctrl not in ("CDC-SE(3)", "Path, no wind model", "Geometric PD"):  # measured force, filtered: INDI 50 ms, others 150 ms
            fh = fh + dt/(.05 if "INDI" in ctrl else .15)*(fw + (rng.normal(size=(n, 3))*.3 if noise else 0) - fh)
        if path:
            fbf += dt/FB_TAU*(-(gain*K_POS)**2*(x-r[0]) - 2*gain*K_POS*(y-r[1]) - fbf); acmd = a + fbf; b3, db, ddb = b3_rates(a, da, dda)
            if ctrl == "Path + INDI": acmd = acmd - fh
            Wd, Wdd = np.cross(b3, db), np.cross(b3, ddb)                     # from the noise-free plan
        else:
            f_hat = 0*f0 if ctrl == "Geometric PD" else fh
            if ctrl == "Predefined-time":
                xi = -kg*x - kg3*S(x, 1+r_); z = y-xi
                fb = -x - kg*y - (1+r_)*kg3*np.abs(x)**r_*y - kv1*z - kv2*S(z, 1-r_) - kv3*S(z, 1+r_)
            else:
                w = gain*np.maximum(6./T, 1.5)[:, None]; fb = -w*w*x - 2*w*y
            fbf += dt/FB_TAU*(fb - fbf); fb = fbf; base = np.array([0, 0, G]) - f_hat; A_, B_, C_ = (fb**2).sum(1), 2*(base*fb).sum(1), (base**2).sum(1)-(fmax/mass)**2
            lam = np.clip((-B_+np.sqrt(np.maximum(B_*B_-4*A_*C_, 0)))/(2*A_+1e-9), 0, 1)
            acmd = base + lam[:, None]*fb; acmd[:, 2] = np.maximum(acmd[:, 2], 1.)
            bn = acmd/np.linalg.norm(acmd, axis=1)[:, None]
            b3p = bn if b3p is None else b3p + dt/bf*(bn-b3p); Wr = np.cross(b3p, (bn-b3p)/bf); Wd, Wdd = np.clip(Wr, -8, 8), 0*Wr
        an = np.linalg.norm(acmd, axis=1); Rd = attitude(acmd/an[:, None]); RT = tr(Rd)@R
        eR = .5*np.stack([RT[:, 2, 1]-RT[:, 1, 2], RT[:, 0, 2]-RT[:, 2, 0], RT[:, 1, 0]-RT[:, 0, 1]], 1)
        Wb, Wdb = np.einsum("nji,nj->ni", R, Wd), np.einsum("nji,nj->ni", R, Wdd)
        tau = J*(-kR*eR - kW*(W-Wb) + Wdb) + np.cross(W, J*W); f = mass*np.einsum("ni,ni->n", acmd, R[:, :, 2])
        if ROTOR is not None:
            mix = np.array([[1, 1, 1, 1], [1, 1, -1, -1], [1, -1, 1, -1], [1, -1, -1, 1.]]); w4 = np.c_[f, tau[:, 0]/ROTOR[0], tau[:, 1]/ROTOR[0], tau[:, 2]/ROTOR[1]]@mix.T/4
            rs = ((w4 > fmax[:, None]/4) | (w4 < 0)).any(1); top = fmax/4
            # usual flight-controller priority when a rotor would saturate: roll and pitch first, then thrust, then yaw
            lat = np.c_[0*f, tau[:, 0]/ROTOR[0], tau[:, 1]/ROTOR[0], 0*f]@mix.T/4; lat *= np.minimum(1, .45*top/np.maximum(np.abs(lat).max(1), 1e-9))[:, None]
            dl = np.abs(lat).max(1); th = np.clip(f/4, dl, top-dl); room = np.maximum(np.minimum(th-dl, top-th-dl), 0); yw = np.clip(tau[:, 2]/ROTOR[1]/4, -room, room)
            w4 = (th[:, None] + lat + yw[:, None]*mix[:, 3])@mix; f0_, t0_ = w4[:, 0], w4[:, 1:]*np.array([ROTOR[0], ROTOR[0], ROTOR[1]])
        sat += act*((f > fmax) | (f < 0) if ROTOR is None else rs)*dt; tsat += act*(np.abs(tau) > TAU_MAX).any(1)*dt
        tilt = np.where(act, np.maximum(tilt, np.arccos(np.clip((acmd/an[:, None]*R[:, :, 2]).sum(1), -1, 1))), tilt)
        f, tau = (np.clip(f, 0, fmax), np.clip(tau, -TAU_MAX, TAU_MAX)) if ROTOR is None else (f0_, t0_)
        fa += dt/MOTOR_LAG*(f-fa); ta += dt/MOTOR_LAG*(tau-ta)
        v += dt*((fa/mass)[:, None]*R[:, :, 2] + fw - np.array([0, 0, G])); e += dt*v
        W += dt*(ta - np.cross(W, J*W))/J; ang = np.linalg.norm(W, axis=1)*dt; ax = W*dt/np.maximum(ang, 1e-12)[:, None]
        K = np.zeros((n, 3, 3)); K[:, 0, 1], K[:, 0, 2], K[:, 1, 2] = -ax[:, 2], ax[:, 1], -ax[:, 0]; K -= tr(K)
        R = R@(np.eye(3) + np.sin(ang)[:, None, None]*K + (1-np.cos(ang))[:, None, None]*(K@K))
    return dict(err=err, sat=sat, tsat=tsat, tilt=tilt)

# ----------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="flights.zip"); ap.add_argument("--params", default="parameters.csv")
    ap.add_argument("--out", default="results"); ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=80); ap.add_argument("--max-cases", type=int, default=1500)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); t0 = time.time()
    dev = "cuda" if torch.cuda.is_available() else "cpu"; print("device", dev, "torch", torch.__version__, flush=True)
    fl = load_flights(a.data, a.params); pred_rows, bound_rows, sim_rows, keep = [], [], [], None
    print("mean wind per flight (m/s): min %.1f median %.1f max %.1f" % tuple(np.percentile([o["wind"] for o in fl], [0, 50, 100])))
    for seed in range(a.seeds):
        sp = split(fl, seed); cat = lambda I, st: [np.concatenate(z) for z in zip(*[windows(fl[i], st) for i in I])]
        Xt, Yt = cat(sp["train"], 5); Xv, Yv = cat(sp["val"], 10)
        M = {"No prediction": (lambda X: np.zeros((len(X), 3, 2)), 0),
             "Last value": (lambda X: np.stack([X[:, -5:, :2].mean(1).astype(float)] + [np.zeros((len(X), 2))]*2, 1), 0),
             "Ridge": (train_ridge(Xt, Yt), 0)}
        for kind in ("MLP", "GRU", "TCN"):
            f, npar, state, norm = train_net(kind, Xt, Yt, Xv, Yv, dev, a.epochs, seed); M[kind] = (f, npar)
            if kind == "TCN": torch.save(dict(state=state, mu=norm[0], sd=norm[1]), f"{a.out}/tcn_seed{seed}.pt")
        cx, cy = cat(sp["cal"], HOR); rg = np.random.default_rng(50+seed); j = rg.permutation(len(cx))[:150]; cx, cy = cx[j], cy[j]; n = len(j)
        d = rg.uniform(1, 8, n); u = rg.normal(size=(n, 3)); u[:, 2] *= .3; u /= np.linalg.norm(u, axis=1)[:, None]
        fm, mm, cc = np.full(n, TWR*M_BASE*G), np.full(n, M_BASE+.25), M["Ridge"][0](cx); T = deadline(d, u, cc, np.full((n, len(KS)), 1.), mm, fm); q = np.isfinite(T)
        gains = {k: min(v, key=lambda g_: np.median(simulate(k, T[q], d[q], u[q], cc[q], cy[q], mm[q], fm[q], np.random.default_rng(3), g_)["err"])) for k, v in TUNE.items()}
        print("seed", seed, "baseline gains tuned on calibration flights:", gains, flush=True)
        W = {i: windows(fl[i], HOR) for s in ("val", "cal", "test", "windy") for i in sp[s]}
        for name, (f, npar) in M.items():
            P = {i: f(W[i][0]) for i in W}; SC = {i: scores(P[i], W[i][1]) for i in W}
            for g in ("test", "windy"):
                pred_rows.append(dict(seed=seed, model=name, params=npar, group=g, error=np.concatenate([SC[i][1] for i in sp[g]]).mean(),
                                      error_2s=np.concatenate([SC[i][1][:, :20] for i in sp[g]]).mean()))
            # scale model: fitted on validation flights only, calibration flights stay untouched
            Z = np.concatenate([scale_feat(W[i][0]) for i in sp["val"]]); L = np.log(np.concatenate([SC[i][0][:, -1] for i in sp["val"]])+.02)
            w = np.linalg.solve(Z.T@Z + 1.*np.eye(Z.shape[1]), Z.T@L); sig = {i: np.exp(np.clip(scale_feat(W[i][0])@w, -4, 3)) for i in W}
            q0 = cq(np.concatenate([SC[i][0] for i in sp["cal"]])); q1 = cq(np.concatenate([SC[i][0]/sig[i][:, None] for i in sp["cal"]]))
            for g in ("test", "windy"):
                for bn, sc, on in (("Fixed", 0, 0), ("Scaled", 1, 0), ("Online", 0, 1), ("Scaled + online", 1, 1)):
                    E = {i: run_bound(SC[i][0], sig[i] if sc else np.ones(len(sig[i])), q1 if sc else q0, on) for i in sp[g]}
                    for h, K in enumerate(KS):
                        bound_rows.append(dict(seed=seed, model=name, group=g, bound=bn, horizon_s=K*DT,
                            coverage=np.concatenate([SC[i][0][:, h] <= E[i][:, h] for i in sp[g]]).mean(), mean_bound=np.concatenate([E[i][:, h] for i in sp[g]]).mean()))
                    if name == "TCN" and bn == "Scaled + online":
                        # ---------------- closed loop on these recorded windows
                        rng = np.random.default_rng(100+seed); C, F, EP = [np.concatenate([q[i] for i in sp[g]]) for q in (P, {i: W[i][1] for i in W}, E)]
                        ms = np.concatenate([np.full(len(P[i]), fl[i]["mass"]) for i in sp[g]]); S_ = np.concatenate([SC[i][0] for i in sp[g]])
                        j = rng.permutation(len(C))[:a.max_cases]; C, F, EP, ms, S_ = C[j], F[j], EP[j], ms[j], S_[j]; n = len(j)
                        d = rng.uniform(1, 8, n); u = rng.normal(size=(n, 3)); u[:, 2] *= .3; u /= np.linalg.norm(u, axis=1)[:, None]
                        fmax = np.full(n, TWR*M_BASE*G); T = deadline(d, u, C, EP, ms, fmax); ok = np.isfinite(T)
                        C, F, EP, ms, S_, d, u, fmax, T = [z[ok] for z in (C, F, EP, ms, S_, d, u, fmax, T)]; h = np.searchsorted(KS*DT, T-1e-9); rr = np.arange(len(T))
                        eb = (EP[rr, h] + fmax/ms*np.sin(EPS_R))/K_POS**2; valid = S_[rr, h] <= EP[rr, h]
                        low = 2*np.sqrt(d/(fmax/ms + np.abs(F).max((1, 2))))
                        for ctrl in CTRLS:
                            for fac in (1., 1.5, 2.):
                                if fac > 1:
                                    q = T*fac <= HOR*DT
                                else: q = np.ones(len(T), bool)
                                if not q.any(): continue
                                r = simulate(ctrl, T[q]*fac, d[q], u[q], C[q], F[q], ms[q], fmax[q], np.random.default_rng(7), gains.get(ctrl, 1.))
                                sim_rows.append(dict(seed=seed, group=g, controller=ctrl, deadline=fac, cases=int(q.sum()), certified=ok.mean(),
                                    in_bound=(r["err"] <= eb[q]).mean(), in_bound_when_residual_bound_held=(r["err"] <= eb[q])[valid[q]].mean(),
                                    median_error_cm=100*np.median(r["err"]), p95_error_cm=100*np.percentile(r["err"], 95), median_bound_cm=100*np.median(eb[q]),
                                    no_thrust_sat=(r["sat"] == 0).mean(), no_torque_sat=(r["tsat"] == 0).mean(), tilt_ok=(r["tilt"] <= EPS_R).mean(),
                                    residual_bound_held=valid[q].mean(), median_T_s=np.median(T[q])*fac, median_T_over_lower=np.median(T/low)))
                                if seed == 0 and g == "windy" and fac == 1: keep = keep or {}; keep[ctrl] = 100*r["err"]
        print(f"seed {seed} done, {time.time()-t0:.0f} s", flush=True)
    # ------------------------------------------------------------- tables and figures
    P, B, S = map(pd.DataFrame, (pred_rows, bound_rows, sim_rows)); P.to_csv(f"{a.out}/prediction.csv", index=False); B.to_csv(f"{a.out}/bounds.csv", index=False); S.to_csv(f"{a.out}/closed_loop.csv", index=False)
    pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30); txt = []
    ms = lambda D, by, v, r=3: D.groupby(by, sort=False)[v].agg(["mean", "std"]).round(r).unstack("group")
    txt += ["PREDICTION ERROR over 4 s (m/s^2), mean and std over seeds\n" + ms(P, ["model", "group"], "error").to_string()]
    b = B[(B.model == "TCN") & (B.horizon_s == 2)]; txt += ["COVERAGE of the 2 s bound, TCN, target %.2f\n" % (1-ALPHA) + ms(b, ["bound", "group"], "coverage").to_string(), "MEAN BOUND (m/s^2)\n" + ms(b, ["bound", "group"], "mean_bound").to_string()]
    cols = ["certified", "in_bound", "in_bound_when_residual_bound_held", "median_error_cm", "p95_error_cm", "median_bound_cm", "no_thrust_sat", "no_torque_sat", "tilt_ok", "residual_bound_held", "median_T_s", "median_T_over_lower"]
    txt += ["CLOSED LOOP, mean over seeds\n" + S.groupby(["group", "deadline", "controller"], sort=False)[cols].mean().round(3).to_string()]
    txt += ["ASSUMED, not from the dataset: thrust/weight %.1f, inertia %s, torque limit %s, motor lag %.0f ms" % (TWR, J, TAU_MAX, 1000*MOTOR_LAG)]
    open(f"{a.out}/summary.txt", "w").write("\n\n".join(txt)+"\n"); print("\n\n".join(txt))
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300, "savefig.bbox": "tight"})
    def bars(D, x, val, yl, fn, line=None, lab={"test": "Similar wind", "windy": "Windiest flights (unseen)"}):
        names = list(dict.fromkeys(D[x])); fig, ax = plt.subplots(figsize=(4.8, 2.8))
        for k, (g, hatch, col) in enumerate((("test", "", "#7fa8d1"), ("windy", "//", "#1f4e79"))):
            G_ = [D[(D[x] == n) & (D.group == g)][val].values for n in names]; xs = np.arange(len(names)) + (k-.5)*.36
            ax.plot(xs, [z.mean() for z in G_], "o" if k == 0 else "s", color=col, label=lab[g], ms=6)
            for xx, z in zip(xs, G_): ax.plot(np.full(len(z), xx), z, ".", color="#888", ms=3, zorder=0)
        if line: ax.axhline(line, color="k", lw=.8, ls="--"); ax.text(len(names)-.45, line, " target", va="center", fontsize=7)
        ax.set_xticks(range(len(names))); ax.set_xticklabels(names, rotation=20, ha="right"); ax.set_ylabel(yl); ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(.5, 1.0), ncol=2, fontsize=7); fig.savefig(f"{a.out}/{fn}"); plt.close(fig)
    bars(P, "model", "error", "Mean force error over 4 s (m/s²)", "fig_prediction.png")
    bars(b, "bound", "coverage", "Share of 2 s windows inside bound", "fig_coverage.png", 1-ALPHA)
    bars(S[S.deadline == 1], "controller", "in_bound", "Share of runs within the certified error", "fig_closed_loop.png")
    json.dump(dict(args=vars(a), seconds=time.time()-t0, device=dev), open(f"{a.out}/run.json", "w")); print(f"finished in {time.time()-t0:.0f} s; results in {a.out}")

if __name__ == "__main__": main()
