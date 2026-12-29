"""
Persistent-kink stopping rule, tested against late-time data.
ASSUMED (not in the source document): m = 2(1-delta)^n; delta = 0.00085 chosen to
hit ln S = 282; layer number n = n0 + kappa*ln a; H^2 is proportional to 1/S.
Run after hde_full.py (same data). BAO sound horizon is left free, CMB not used.
"""
import math, numpy as np, hde_full as H
from scipy.optimize import minimize
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

d = 0.00085
ln_new = np.concatenate([[0], np.cumsum(math.log(2) + np.arange(3000)*math.log1p(-d))])
ln_cum = np.logaddexp.accumulate(ln_new); lnf = ln_cum - ln_cum[-1]; n = np.arange(len(lnf), dtype=float)
print(f"final ln N = {ln_cum[-1]:.1f}; layers from 1% to 99% full: {np.interp(math.log(.99),lnf,n)-np.interp(math.log(.01),lnf,n):.0f}")

za = H.Z[::-1]
def E_kink(f0, kappa):
    n0 = np.interp(math.log(f0), lnf, n)
    lf = np.interp(n0 + kappa*H.X, n, lnf)
    return np.exp((math.log(f0)-lf)/2)
def E_lcdm(Om): return np.sqrt(Om*H.A**-3 + 1-Om)

def chi2(E, h, rd):
    H0 = 100*h; f = 1/(H.A*E); I = np.concatenate([[0], np.cumsum((f[1:]+f[:-1])/2*H.dx)])
    chi = (I[-1]-I)[::-1]; Ea = E[::-1]
    DM = H.CL/H0*np.interp(H.bz,za,chi); DH = H.CL/(H0*np.interp(H.bz,za,Ea))
    m = {"DM_over_rs":DM/rd, "DH_over_rs":DH/rd, "DV_over_rs":(H.bz*DM**2*DH)**(1/3)/rd}
    r = np.array([m[t][i] for i,t in enumerate(H.bt)]) - H.by; out = r@H.bci@r
    zz,zh,mb,Ci,v,vv = H.SN["base"]; r = mb - 5*np.log10((1+zh)*np.interp(zz,za,chi)); out += r@Ci@r-(v@r)**2/vv
    r = H0*np.interp(H.zc,za,Ea) - H.Hc; return float(out + r@H.cci["base"]@r)

def fit(fun, x0, step):
    for _ in range(3):
        r = minimize(fun, x0, method="Nelder-Mead", options={"initial_simplex":np.vstack([x0,x0+np.diag(step)]),"maxiter":3000,"fatol":1e-5})
        x0 = r.x
    return r
l = fit(lambda p: chi2(E_lcdm(p[0]),p[1],p[2]) if .05<p[0]<.7 else 1e12, np.array([.3,.68,147.]), [.03,.02,3])
def obj(p):
    f0,k,h,rd = p
    return chi2(E_kink(f0,k),h,rd) if (.05<f0<.99 and 0<k<500 and .4<h<1 and 100<rd<200) else 1e12
runs = [fit(obj, np.array([.7,k,.68,147.]), [.05,k*.3,.02,3]) for k in (5,20,60)]
k = min(runs, key=lambda r:r.fun)
N = len(H.SN["base"][0])+len(H.zc)+len(H.by)
print(f"LCDM  chi2={l.fun:.1f}  Om={l.x[0]:.3f}")
print(f"kink  chi2={k.fun:.1f}  dchi2={k.fun-l.fun:.1f}  dBIC={k.fun-l.fun+math.log(N):.1f}")
print(f"      filled today f0={k.x[0]:.3f}, layers per e-fold={k.x[1]:.2f}, h={k.x[2]:.3f}, rd={k.x[3]:.1f}")
Ek, El = E_kink(*k.x[:2]), E_lcdm(l.x[0])
print("   z   E_kink   E_lcdm")
for z in (0.5,1,2,3,10,1100):
    x = -math.log1p(z); print(f"{z:6}  {np.interp(x,H.X,Ek):9.3g} {np.interp(x,H.X,El):9.3g}")
z = np.linspace(0,3,200)
plt.figure(figsize=(6,4)); plt.plot(z,np.interp(-np.log1p(z),H.X,Ek),label="kink model"); plt.plot(z,np.interp(-np.log1p(z),H.X,El),label="ΛCDM")
plt.errorbar(H.zc,H.Hc/(100*k.x[2]),H.sc/(100*k.x[2]),fmt=".",color="gray",label="H(z) data / H0")
plt.xlabel("z"); plt.ylabel("H(z)/H0"); plt.legend(); plt.tight_layout(); plt.savefig("hde_kink.png",dpi=150)
