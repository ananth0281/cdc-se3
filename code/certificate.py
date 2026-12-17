#!/usr/bin/env python3
"""Stage 7: computable certificate for the CDC-SE(3) theorem, and the matching nonlinear simulation.

State of the deviation from the plan (all in SI units, forces and torques per mass / inertia):
  xi, v      position and velocity deviation (world)       phi   filtered position feedback
  chi        INDI estimate minus forecast                  eta   attitude deviation, R = R_p exp(eta^)
  varpi      Omega - R' R_p Omega_p                        mu    J^-1 (tau - tau_p)
  da         thrust deviation                              np, nv, na  coloured sensor noise
"""
import numpy as np

G = 9.81
E3 = np.array([0, 0, 1.0])
SEPTIC = np.array([1, 0, 0, 0, -35, 84, -70, 20.0])
SL = dict(xi=slice(0, 3), v=slice(3, 6), phi=slice(6, 9), chi=slice(9, 12), eta=slice(12, 15), varpi=slice(15, 18),
          mu=slice(18, 21), da=slice(21, 22), np=slice(22, 25), nv=slice(25, 28), na=slice(28, 31))
NX = 31
DEBUG = None
MIX = np.array([[1, 1, 1, 1], [1, 1, -1, -1], [1, -1, 1, -1], [1, -1, -1, 1.]])           # X-configuration allocation, rows = rotors

class Par:
    k = 2.0; lam = 0.035; lam_i = 0.05; lam_m = 0.03; kR = 600.0; kW = 49.0; kRz = 50.0; kWz = 14.0
    J = np.array([0.05, 0.05, 0.09]); tau_max = np.array([5.0, 5.0, 1.0])
    sp, sv, sa, tn = 0.005, 0.03, 0.10, 0.01          # noise std (m, m/s, m/s^2) and correlation time (s)
    lever = 0.2298; ctau = 0.017; ff = True            # rotor lateral lever (m), rotor torque/thrust ratio (m), lag feedforward
    beta = 0.05                                       # probability left for sensor noise
    indi = False
    ev = 0.3                                          # vertical residual bound as a share of the horizontal one (ASSUMED)

def hat(a): return np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
def sept(q, k): return np.polynomial.polynomial.polyval(q, np.polynomial.polynomial.polyder(SEPTIC, k) if k else SEPTIC)
def expm3(w):
    th = np.linalg.norm(w); K = hat(w)
    return np.eye(3) + K + K@K/2 if th < 1e-7 else np.eye(3) + np.sin(th)/th*K + (1-np.cos(th))/th**2*(K@K)

def log3(R):
    v = .5*np.array([R[2, 1]-R[1, 2], R[0, 2]-R[2, 0], R[1, 0]-R[0, 1]]); sn = np.linalg.norm(v); th = np.arctan2(sn, (np.trace(R)-1)/2)
    return v if sn < 1e-9 else v*th/sn

def plan(T, e0, fc, H, h, J):
    """fc: 3x3 quadratic forecast of the force per mass over H seconds. Returns arrays on the grid t = 0..T."""
    n = int(round(T/h)); t = np.arange(n+1)*h; q = t/T; s = t/H
    r = [sept(q, k)[:, None]*e0/T**k for k in range(6)]
    d0 = fc[0] + s[:, None]*fc[1] + (s**2)[:, None]*fc[2]; d1 = (fc[1] + 2*s[:, None]*fc[2])/H; d2 = np.tile(2*fc[2]/H**2, (n+1, 1))
    a, da, dda = G*E3 + r[2] - d0, r[3] - d1, r[4] - d2
    al = np.linalg.norm(a, axis=1); b = a/al[:, None]; dot = lambda x, y: (x*y).sum(1)[:, None]; N = al[:, None]
    db = (da - b*dot(b, da))/N; ddb = (dda - b*dot(b, dda) - 2*dot(b, da)*db)/N - b*dot(db, db)
    Ww, dWw = np.cross(b, db), np.cross(b, ddb)
    x = np.cross(E3, b[0]); R = np.zeros((n+1, 3, 3))                # minimal rotation to b(0), then parallel transport
    sn = np.linalg.norm(x); R[0] = expm3(x/sn*np.arctan2(sn, b[0, 2])) if sn > 1e-12 else np.eye(3)
    for i in range(n):
        R[i+1] = expm3((Ww[i]+Ww[i+1])/2*h)@R[i]
        c = np.cross(R[i+1][:, 2], b[i+1]); R[i+1] = expm3(c)@R[i+1]
    Om, dOm = np.einsum("nji,nj->ni", R, Ww), np.einsum("nji,nj->ni", R, dWw)
    tp = dOm + np.cross(Om, J*Om)/J                                  # J^-1 tau_p
    return dict(t=t, h=h, n=n, r=r, d=d0, dd=d1, a=a, al=al, b=b, dal=(b*da).sum(1), R=R, Om=Om, dOm=dOm, tp=tp, dtp=np.gradient(tp, h, axis=0), T=T)

def linear(p, P):
    """Linearised closed loop A(t), command map for torque, and known forcing g(t)."""
    n = p["n"]+1; A = np.zeros((n, NX, NX)); g = np.zeros((n, NX)); Yt = np.zeros((n, 3, NX)); U = np.zeros((3, NX))
    U[:, SL["phi"]] = np.eye(3)
    if P.indi: U[:, SL["chi"]] = -np.eye(3)
    I = np.eye(3); s = SL; Jm, Ji = np.diag(P.J), np.diag(1/P.J)
    for i in range(n):
        R, b, al, Om, dOm = p["R"][i], p["b"][i], p["al"][i], p["Om"][i], p["dOm"][i]; a = A[i]
        a[s["xi"], s["v"]] = I
        a[s["v"], s["da"]] = b[:, None]; a[s["v"], s["eta"]] = -al*R@hat(E3)
        a[s["phi"], s["phi"]] = -I/P.lam
        for x, y in (("xi", "np"), ): a[s["phi"], s[x]] = a[s["phi"], s[y]] = -P.k**2*I/P.lam
        a[s["phi"], s["v"]] = a[s["phi"], s["nv"]] = -2*P.k*I/P.lam
        if P.indi: a[s["chi"], s["chi"]] = -I/P.lam_i; a[s["chi"], s["na"]] = I/P.lam_i; g[i, s["chi"]] = -p["dd"][i]
        a[s["eta"], s["varpi"]] = I
        DQ = Ji@(hat(Om)@Jm - hat(Jm@Om))                            # derivative of J^-1 (W x J W)
        Le = -DQ@hat(Om) - hat(dOm); Lw = -DQ - hat(Om)              # x_lin = varpi + Om x eta
        a[s["varpi"], s["mu"]] = I; a[s["varpi"], s["eta"]] = Le; a[s["varpi"], s["varpi"]] = Lw
        Y = Yt[i]; Y[:, s["eta"]] = -np.diag([P.kR, P.kR, P.kRz]) - Le; Y[:, s["varpi"]] = -np.diag([P.kW, P.kW, P.kWz]) - Lw; Y += P.kR/al*hat(E3)@R.T@U
        a[s["mu"]] = Y/P.lam_m; a[s["mu"], s["mu"]] -= I/P.lam_m; g[i, s["mu"]] = -p["dtp"][i]*(not P.ff)
        a[s["da"]] = (b@U)[None]/P.lam_m; a[s["da"], s["da"]] -= 1/P.lam_m; g[i, s["da"]] = -p["dal"][i]*(not P.ff)
        for x in ("np", "nv", "na"): a[s[x], s[x]] = -I/P.tn
    return A, g, Yt, U

def chi3q(p):                                                         # upper quantile of the norm of a 3-D standard normal
    from math import erfc, exp, pi, sqrt
    lo, hi = 0., 12.
    for _ in range(80):
        x = (lo+hi)/2; tail = erfc(x/sqrt(2)) + sqrt(2/pi)*x*exp(-x*x/2); lo, hi = (x, hi) if tail > p else (lo, x)
    return hi

def certify(T, e0, fc, eps, mass, fmax, P, H=4.0, h=0.004, full=False, hover=False):
    """Returns the certificate for deadline T, or None if the remainder iteration does not close.
    eps bounds the horizontal residual force per mass, P.ev*eps the vertical one. Needs J1 = J2."""
    p = plan(T, e0, fc, H, h, P.J); n, al = p["n"], p["al"]; fm = fmax/mass; s = SL
    if (al.max() > fm and not hover) or p["a"][:, 2].min() < 1: return None
    A, g, Yt, U = linear(p, P); I = np.eye(NX); Am = (A[:-1]+A[1:])/2*h
    Ad = I + Am@(I + Am/2@(I + Am/3@(I + Am/4)))
    C = np.zeros((9, 3, NX))                                         # xi, eta_l, eta_z, varpi_l, varpi_z, da, b.u, torque_l, torque_z
    C[0][:, s["xi"]] = np.eye(3); C[1][:2, 12:14] = np.eye(2); C[2][0, 14] = 1; C[3][:2, 15:17] = np.eye(2); C[4][0, 17] = 1; C[5][0, 21] = 1
    C = np.tile(C, (n+1, 1, 1, 1)); C[:, 6, 0] = np.einsum("ti,ij->tj", p["b"], U); C[:, 7, :2] = Yt[:, :2]; C[:, 8, 0] = Yt[:, 2]
    # inputs: w_h(2) w_v(1) | force remainder(3) | tilt loss s(1) | kinematic lateral(2) z(1) | gyroscopic lateral(2) z(1)
    B = np.zeros((n+1, NX, 13)); B[:, 3:6, 0:3] = np.eye(3); B[:, 3:6, 3:6] = np.eye(3)
    if P.indi: B[:, 9:12, 0:3] = np.eye(3)/P.lam_i
    B[:, 3:6, 6] = -p["b"]; B[:, 21, 6] = 1/P.lam_m
    B[:, 12:15, 7:10] = np.eye(3); B[:, 15:18, 10:13] = np.eye(3); B[:, 18:21, 10:13] = -np.eye(3)/P.lam_m
    bl = [slice(0, 2), slice(2, 3), slice(3, 6), slice(6, 7), slice(7, 9), slice(9, 10), slice(10, 12), slice(12, 13)]; NO, NC = 9, len(bl)
    z = np.zeros(NX); z[s["mu"]] = -p["tp"][0]; z[s["varpi"]] = -p["Om"][0]
    S, Qn = np.zeros((NX, NX)), np.zeros((NX, NX))
    for k, sd in (("np", P.sp), ("nv", P.sv), ("na", P.sa)): S[s[k], s[k]] = np.eye(3)*sd**2; Qn[s[k], s[k]] = np.eye(3)*sd**2*h/P.tn        # half of the continuous noise intensity times h
    det, sig, stride = np.zeros((n+1, NO)), np.zeros((n+1, NO)), 8; idx = sorted(set(range(0, n+1, stride)) | {n}); gi = []; M = np.zeros((n, NX, 13))
    for i in range(n+1):
        o = C[i]; det[i] = np.linalg.norm(o@z, axis=1); sig[i] = np.sqrt(np.maximum(np.linalg.eigvalsh(o@S@np.swapaxes(o, 1, 2))[:, -1], 0))
        if i % stride == 0 or i == n:
            Z = np.einsum("jak,tkc->jtac", o, M[:i], optimize=True); gm = np.zeros((NO, NC))
            for c, b in enumerate(bl):
                V = Z[:, :, :, b]; W = np.einsum("jtac,jtad->jtcd", V, V)
                gm[:, c] = np.sqrt(np.maximum(np.linalg.eigvalsh(W)[..., -1], 0)).sum(1) if b.stop-b.start > 1 else np.sqrt(W[..., 0, 0]).sum(1)
            gi.append(gm)
        if i < n:
            z = Ad[i]@z + h*(g[i]+g[i+1])/2; S = Ad[i]@(S+Qn)@Ad[i].T + Qn
            if i: M[:i] = np.einsum("ab,tbc->tac", Ad[i], M[:i], optimize=True)
            M[i] = h*(B[i+1] + Ad[i]@B[i])/2
    gi = np.array(gi); gam = np.stack([np.stack([np.interp(np.arange(n+1), idx, gi[:, j, c]) for c in range(NC)], 1) for j in range(NO)], 1)
    q = chi3q(P.beta/(NO*(n+1))); wind = gam[:, :, 0]*eps + gam[:, :, 1]*eps*P.ev; base = det + wind + q*sig
    am, Ob, dOb, jj = al.max(), np.linalg.norm(p["Om"], axis=1).max(), np.linalg.norm(p["dOm"], axis=1).max(), abs(P.J[2]-P.J[0])/P.J[0]
    bound, rho = base.copy(), np.zeros(6)
    if DEBUG is not None: DEBUG.update(det=det.max(0), wind=wind.max(0), noise=(q*sig).max(0), gam=gam.max(0))
    for it in range(200):                                             # monotone iteration, Lemma 3
        m = bound.max(0)*(1+1e-6); el, ez, wl, wz, da = m[1:6]; e, w = np.hypot(el, ez), np.hypot(wl, wz)
        if e > .6: return None
        xz, xl = wz + el*Ob, wl + ez*Ob + .5*e*e*Ob; qz = .5*e*e*dOb + w*e*Ob
        new = np.array([da*el + (am+da)*(.5*ez*el + e**3/6) + .5*da*el*el, .5*am*el*el, .5*(el*wz+ez*wl)+.085*e*e*w, .5*el*wl+.085*e*e*w, qz + jj*(xz*xl + .5*e*e*Ob*Ob), qz])
        nb = base + np.einsum("tjc,c->tj", gam[:, :, 2:], new); done = np.abs(nb-bound).max() < 1e-7; rho, bound = new, nb
        if done: break
    else: return None
    ac, tc = al + P.ff*P.lam_m*p["dal"], p["tp"] + P.ff*P.lam_m*p["dtp"]      # planned commands, with the lag feedforward
    thrust, low = ac + bound[:, 6] + rho[1], ac - bound[:, 6]
    txy = P.J[0]*(np.linalg.norm(tc[:, :2], axis=1) + bound[:, 7] + rho[4]); tz = P.J[2]*(np.abs(tc[:, 2]) + bound[:, 8] + rho[5])
    diff = (2**.5*txy/P.lever + tz/P.ctau)/4                          # largest rotor-to-rotor share of the torques (N)
    hi_r, lo_r = (mass*thrust/4 + diff).max()/(fmax/4), (mass*low/4 - diff).min()/(fmax/4)
    res = dict(ok=bool(hi_r <= 1 and lo_r >= 0), rotor_hi=hi_r, rotor_lo=lo_r, txy=txy.max(), tz=tz.max(), T=T, err=bound[n, 0], thrust=thrust.max()/fm, torque=txy.max()/P.tau_max[0],
               torque_z=tz.max()/P.tau_max[2], tilt=bound[:, 1].max(), yaw=bound[:, 2].max(), varpi=np.hypot(bound[:, 3].max(), bound[:, 4].max()), rho=rho,
               parts=dict(known=det[n, 0], wind=wind[n, 0], noise=q*sig[n, 0], nonlinear=bound[n, 0]-base[n, 0]))
    if full: res.update(plan=p, bound=bound)
    return res

def min_deadline(e0, fc, eps, mass, fmax, P, lo=0.8, hi=4.0, tol=0.04, h=0.004):
    g = lambda T: certify(round(T/h)*h, e0, fc, eps, mass, fmax, P, h=h)
    best = g(hi)
    if best is None or not best["ok"]: return None
    while hi-lo > tol:
        mid = (lo+hi)/2; r = g(mid)
        if r is not None and r["ok"]: hi, best = mid, r
        else: lo = mid
    return best

def simulate(T, e0, fc, wfun, mass, fmax, P, rng, H=4.0, h=0.001, noise=True):
    """Full nonlinear closed loop with saturation. wfun(t): residual force, true minus forecast."""
    p = plan(T, e0, fc, H, h, P.J); J = P.J; fm = fmax/mass; n = p["n"]
    e, v, phi, chi = e0.copy(), np.zeros(3), np.zeros(3), np.zeros(3); dI = p["d"][0].copy(); R = p["R"][0].copy(); W = np.zeros(3); al, tq = p["al"][0], np.zeros(3)
    sd = np.array([P.sp, P.sv, P.sa])*noise; N = sd[:, None]*rng.normal(size=(3, 3)); c = np.exp(-h/P.tn); m = dict(thrust=0, torque=0, torque_z=0, tilt=0, yaw=0, u=0, varpi=0, sat=0)
    for i in range(n):
        w = wfun(i*h); d = p["d"][i] + w; r = p["r"]
        phi = phi + h/P.lam*(-P.k**2*(e+N[0]-r[0][i]) - 2*P.k*(v+N[1]-r[1][i]) - phi); dI = dI + h/P.lam_i*(d+N[2]-dI)
        u = phi - (dI - p["d"][i] if P.indi else 0); Rp = p["R"][i]
        E = Rp.T@R; lg = log3(E); eR = lg - np.cross(E3, Rp.T@u)/p["al"][i]; Wp = E.T@p["Om"][i]; vp = W - Wp
        tc = J*(-np.array([P.kR, P.kR, P.kRz])*eR - np.array([P.kW, P.kW, P.kWz])*vp + E.T@p["dOm"][i] - np.cross(W, Wp) + P.ff*P.lam_m*p["dtp"][i]) + np.cross(W, J*W); fc_ = p["al"][i] + P.ff*P.lam_m*p["dal"][i] + p["b"][i]@u + .5*p["al"][i]*(lg[0]**2+lg[1]**2)
        for k, val in (("thrust", fc_/fm), ("torque", np.hypot(tc[0], tc[1])/P.tau_max[0]), ("torque_z", abs(tc[2])/P.tau_max[2]), ("tilt", np.hypot(lg[0], lg[1])), ("yaw", abs(lg[2])), ("u", np.linalg.norm(u)), ("varpi", np.linalg.norm(vp))): m[k] = max(m[k], val)
        rot = MIX@np.array([mass*fc_, tc[0]/P.lever, tc[1]/P.lever, tc[2]/P.ctau])/4; m["sat"] += bool((rot > fmax/4).any() or (rot < 0).any())
        w4 = MIX.T@np.clip(rot, 0, fmax/4); fs, ts = w4[0]/mass, np.array([w4[1]*P.lever, w4[2]*P.lever, w4[3]*P.ctau])      # limits act on each rotor
        al += h/P.lam_m*(fs-al); tq = tq + h/P.lam_m*(ts-tq)
        v = v + h*(al*R[:, 2] - G*E3 + d); e = e + h*v; W = W + h*(tq - np.cross(W, J*W))/J; R = R@expm3(W*h)
        N = c*N + np.sqrt(1-c*c)*sd[:, None]*rng.normal(size=(3, 3))
    m["err"] = np.linalg.norm(e); return m

if __name__ == "__main__":                            # example: 5 m error, wind bound 0.5 m/s^2
    P = Par(); fc = np.array([[.8, -.4, 0], [.2, .1, 0], [-.1, .1, 0]]); e0 = np.array([5., 0, 0]); fmax = 2*3.68*G
    r = min_deadline(e0, fc, 0.5, 3.93, fmax, P)
    print("certified deadline %.2f s, certified error %.3f m, thrust %.0f%%, torque %.0f%%" % (r["T"], r["err"], 100*r["thrust"], 100*r["torque"]))
    m = simulate(r["T"], e0, fc, lambda t: np.array([0.5, 0, 0.15]), 3.93, fmax, P, np.random.default_rng(0))
    print("simulated error %.3f m, saturated steps %d" % (m["err"], m["sat"]))
