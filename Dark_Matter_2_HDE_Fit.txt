"""
Fit flat LCDM and future-event-horizon holographic DE (a MODIFICATION of the
source framework) to Pantheon+ supernovae and cosmic chronometer H(z).

Data (place in ./d or set HDE_DATA):
  Pantheon+SH0ES.dat (saved as pp.dat) and Pantheon+SH0ES_STAT+SYS.cov from
  github.com/PantheonPlusSH0ES/DataRelease
  H(z): Table 1.1 of Moresco, arXiv:2307.09501 (two z=0.75 points that share a
  sample with z=0.8 omitted). DIAGONAL errors only, not the full covariance.
SN absolute magnitude and H0 are degenerate: M is marginalised, so H0 comes
from H(z) alone. No BAO, no CMB, no radiation.
"""
import os, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.linalg import cholesky, solve_triangular
from scipy.optimize import minimize

D = os.environ.get("HDE_DATA", "/home/claude/d")
cc = np.array("""0.07 69 19.6;0.09 69 12;0.12 68.6 26.2;0.17 83 8;0.179 75 4;0.199 75 5;0.2 72.9 29.6;0.27 77 14;0.28 88.8 36.6;0.352 83 14;0.38 83 13.5;0.4 95 17;0.4004 77 10.2;0.425 87.1 11.2;0.445 92.8 12.9;0.47 89 49.6;0.4783 80.9 9;0.48 97 62;0.593 104 13;0.68 92 8;0.781 105 12;0.8 113.1 25.22;0.875 125 17;0.88 90 40;0.9 117 23;1.037 154 20;1.26 135 65;1.3 168 17;1.363 160 33.6;1.43 177 18;1.53 140 14;1.75 202 40;1.965 186.5 50.4""".replace(";", " ").split(), float).reshape(-1,3)
zc, Hc, sc = cc.T

tab = np.genfromtxt(f"{D}/pp.dat", names=True, dtype=None, encoding=None)
raw = np.fromfile(f"{D}/Pantheon%2BSH0ES_STAT%2BSYS.cov", sep=" ")
N = int(raw[0]); assert N == len(tab)
keep = tab["zHD"] > 0.01
L = cholesky(raw[1:].reshape(N,N)[np.ix_(keep,keep)], lower=True)
zs, zh, mb = tab["zHD"][keep], tab["zHEL"][keep], tab["m_b_corr"][keep]
u = solve_triangular(L, np.ones_like(zs), lower=True); uu = u@u

zg = np.expm1(np.linspace(0, np.log(3.5), 401))
def E_of_z(model, Om, c):
    if model == "lcdm": return np.sqrt(Om*(1+zg)**3 + 1-Om)
    if model == "hubble": return (1+zg)**1.5
    x = -np.log1p(zg)
    f = lambda O: O*(1-O)*(1+2*np.sqrt(O)/c)
    O = np.empty_like(x); O[0] = 1-Om
    for i in range(len(x)-1):
        h = x[i+1]-x[i]; y = O[i]; k1=f(y); k2=f(y+h*k1/2); k3=f(y+h*k2/2); k4=f(y+h*k3)
        O[i+1] = y+h*(k1+2*k2+2*k3+k4)/6
    # H^2 (1-Ode) = H0^2 Om (1+z)^3
    return np.sqrt(Om*(1+zg)**3/(1-O))

def parts(model, Om, c):
    E = E_of_z(model, Om, c); inv = 1/E
    Dc = np.concatenate([[0], np.cumsum((inv[1:]+inv[:-1])/2*np.diff(zg))])
    r = solve_triangular(L, sn_data - 5*np.log10((1+zh)*np.interp(zs,zg,Dc)), lower=True)
    sn = r@r - (u@r)**2/uu                      # M marginalised
    e = np.interp(zc,zg,E)/sc; h = H_data/sc
    F = e@e; H0 = e@h/F
    return sn + h@h - F*H0**2, H0, F            # chi2 at best H0

def unpack(model, p):
    if model == "lcdm": return p[0], 1.0
    if model == "hde":  return p[0], p[1]
    if model == "hde07":return p[0], np.sqrt(0.7)
    return 1.0, 1.0

def fit(model):
    if model == "hubble":
        c2,H0,_ = parts("hubble",1,1); return c2, [], H0
    m = "lcdm" if model == "lcdm" else "hde"
    start = [0.3, 0.8] if model == "hde" else [0.3]
    def obj(p):
        Om,c = unpack(model,p)
        if not (0.05 < Om < 0.7 and 0.4 < c < 2): return 1e12
        return parts(m,Om,c)[0]
    r = minimize(obj, start, method="Nelder-Mead", options={"xatol":1e-5,"fatol":1e-7})
    return r.fun, r.x, parts(m,*unpack(model,r.x))[1]

# --- recovery test: noiseless mock from known parameters must be recovered
E = E_of_z("hde", 0.28, 0.85); inv=1/E
Dc = np.concatenate([[0], np.cumsum((inv[1:]+inv[:-1])/2*np.diff(zg))])
sn_data = 5*np.log10((1+zh)*np.interp(zs,zg,Dc)) + 23.8
H_data = 70*np.interp(zc,zg,E)
c2,p,H0 = fit("hde")
print(f"recovery: Om={p[0]:.4f} c={p[1]:.4f} H0={H0:.3f} (truth .28 .85 70)")
assert np.allclose([p[0],p[1],H0],[0.28,0.85,70],rtol=2e-3)

sn_data, H_data = mb, Hc
n = len(zs)+len(zc)
print(f"\nN_SN={len(zs)}  N_Hz={len(zc)}")
best = {}
for m,k in [("lcdm",3),("hde",4),("hde07",3),("hubble",2)]:   # k includes H0, M
    c2,p,H0 = fit(m); best[m] = (c2,p,H0,c2+2*k, c2+k*np.log(n))
ref = best["lcdm"]
print("model    chi2     dAIC    dBIC    H0    params")
for m,(c2,p,H0,a,b) in best.items():
    print(f"{m:7s} {c2:8.1f} {a-ref[3]:7.1f} {b-ref[4]:7.1f} {H0:6.1f}  {np.round(p,3)}")

# --- posterior grid for (Om, c), H0 marginalised with flat prior
Oms = np.linspace(0.10,0.50,101); cs = np.linspace(0.4,2.0,121)
chi = np.array([[ (lambda t: t[0]+np.log(t[2]))(parts("hde",o,c)) for o in Oms] for c in cs])
P = np.exp(-(chi-chi.min())/2); P /= P.sum()
def q(x, marg):
    return np.interp([.16,.5,.84], np.cumsum(marg), x)
qo, qc = q(Oms,P.sum(0)), q(cs,P.sum(1))
for name,v in [("Om",qo),("c",qc)]:
    print(f"{name} = {v[1]:.3f} +{v[2]-v[1]:.3f} -{v[1]-v[0]:.3f}")
print(f"posterior mass at grid edges: {P[[0,-1]].sum()+P[:,[0,-1]].sum():.1e}")
s = np.sort(P.ravel())[::-1]; cum = np.cumsum(s)
lv = [s[np.searchsorted(cum,f)] for f in (0.95,0.68)]

fig, ax = plt.subplots(2,1,figsize=(6,8))
ax[0].contourf(Oms,cs,P,levels=lv+[P.max()],colors=["#aac8ee","#4a7fc4"])
ax[0].axhline(np.sqrt(0.7),ls="--",color="k",label="document c² = 0.70"); ax[0].legend()
ax[0].set_xlabel("Ωm"); ax[0].set_ylabel("c"); ax[0].set_title("Horizon model, 68% and 95%")
ax[1].errorbar(zc,Hc,sc,fmt=".",color="gray",label="H(z) data")
for m,l in [("lcdm","ΛCDM"),("hde","horizon HDE"),("hubble","Hubble cutoff (document)")]:
    c2,p,H0,*_ = best[m]; Om,c = unpack(m,p)
    ax[1].plot(zg,H0*E_of_z(m,Om,c),label=l)
ax[1].set_xlim(0,2.1); ax[1].set_ylim(40,260); ax[1].set_xlabel("z"); ax[1].set_ylabel("H(z)"); ax[1].legend()
plt.tight_layout(); plt.savefig("/mnt/user-data/outputs/hde_fit.png",dpi=150)
