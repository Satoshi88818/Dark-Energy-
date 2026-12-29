"""
Kinks form only where tension lands (author's statement), so kink fraction = fill f.
Assumed: random landing from the bulk, and H^2 proportional to 1/(filled surface).
    dln f / dln a = 3(1+w_bulk) (1-f)^p
p=1: a landing needs one free site (algebraically LCDM). p=4: site and its z=3
neighbours free (mean-field guess). Run after hde_full.py (same data).
"""
import math, numpy as np, hde_full as H
orig = H.background; X = H.X.tolist(); dx = float(H.dx)

def background(model, q):
    if not model.startswith("land"): return orig(model, q)
    f0,h,wb = q[:3]; p = q[3] if model=="land" else float(model[4:])
    if not (0.05 < f0 < 0.99 and 0.05 < p < 12): raise ValueError
    K = 2.5e4*h*h*(2.7255/2.7)**-4; Om = 0.31
    for _ in range(3):
        k = 1/(K*Om)                                   # Omega_r / Omega_m
        def F(x,g):
            r = k*math.exp(-x)
            return 3*(1+r/(3*(1+r)))*max(1-math.exp(g),0.0)**p
        G = [0.0]*len(X); g = math.log(f0); G[-1] = g
        for i in range(len(X)-1,0,-1):
            x=X[i]; a=F(x,g); b=F(x-dx/2,g-dx*a/2); c=F(x-dx/2,g-dx*b/2); d=F(x-dx,g-dx*c)
            g -= dx*(a+2*b+2*c+d)/6; G[i-1] = g
        Om = f0*math.exp(-G[0])*H.A[0]**3/(1+k/H.A[0])   # early-time matter density
        if not 0.01 < Om < 2: raise ValueError
    return np.sqrt(f0*np.exp(-np.array(G))), Om
H.background = background
H.START.update(land=[.69,.68,.02236,1.0], land1=[.69,.68,.02236], land4=[.3,.68,.02236])

c_l = H.best("lcdm")[0]; c1 = H.best("land1")[0]
print(f"LCDM {c_l:.1f} | p=1 {c1:.1f} (check: must agree)"); assert abs(c1-c_l) < 0.5
c4,x4 = H.best("land4"); print(f"p=4: chi2={c4:.1f} dchi2={c4-c_l:.1f}  f0={x4[0]:.3f} h={x4[1]:.3f}")
c,x = H.best("land")
N = len(H.SN["base"][0])+len(H.zc)+len(H.by)+3
print(f"p free: chi2={c:.1f} dchi2={c-c_l:.1f} dBIC={c-c_l+math.log(N):.1f}")
print(f"best p={x[3]:.3f}  f0={x[0]:.3f} h={x[1]:.4f}")
for dp in (-.15,-.1,-.05,.05,.1,.15):             # profile likelihood in p
    H.START["land%.3f"%(x[3]+dp)] = x[:3]
    print(f"  p={x[3]+dp:.3f}  dchi2 from best={H.best('land%.3f'%(x[3]+dp))[0]-c:.1f}")
