"""
Full Boltzmann test of the frozen honeycomb rule: CAMB + Planck 2018 plik-lite
(TT,TE,EE, two low-l TT bins) + tau prior 0.054+-0.007 (stands in for low-l EE)
+ DESI DR2 BAO + Pantheon+ + H(z). No CMB lensing reconstruction.
Perturbations: the dark energy is treated as a smooth PPF fluid (ASSUMED).
Needs hde_full.py, hde_jamming.py's rule, and github.com/heatherprince/planck-lite-py
(set PLITE to its folder).  Usage: python3 hde_camb.py lcdm|hex|cpl|report
"""
import os, sys, json, math, numpy as np, camb
from scipy.linalg import cholesky
from scipy.optimize import brentq
import hde_full as H
L = os.environ.get("PLITE","/home/claude/planck-lite-py"); sys.path.insert(0,L)
from planck_lite_py import PlanckLitePy

# ---- the frozen rule: same simulation and seed as hde_jamming.py
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)),"hde_jamming.py")).read()
ns_ = {"math":math,"np":np}; exec(src[src.index("def honeycomb"):src.index("hj, he, hphi")], ns_)
if os.path.exists("jam_phi.npy"): PHI = np.load("jam_phi.npy")
else:
    PHI = ns_["curve"](lambda r: ns_["honeycomb"](600).tolist(), 6, 1)[2]; np.save("jam_phi.npy",PHI)
T = PHI.tolist()
def phi(f):
    y = f*2000
    if y >= 2000: return 0.0
    i = int(y); return T[i]+(y-i)*(T[i+1]-T[i])
xg = np.linspace(math.log(.02),0,801); dx = xg[1]-xg[0]

def w_table(h, om):
    """w_DE(a) for a universe whose early matter density is om (fixes today's fill f0)."""
    Or = 4.18e-5/h**2; k = Or/om
    def solve(f0):
        g = math.log(f0); G=[g]
        def D(x,g):
            r = k*math.exp(-x); return 3*(1+r/(3*(1+r)))*phi(math.exp(g))
        for x in xg[:0:-1].tolist():
            a=D(x,g); b=D(x-dx/2,g-dx*a/2); c=D(x-dx/2,g-dx*b/2); d=D(x-dx,g-dx*c)
            g -= dx*(a+2*b+2*c+d)/6; G.append(g)
        return np.array(G[::-1])
    a = np.exp(xg)
    def miss(f0):
        E2 = f0*np.exp(-solve(f0)[0]); c1 = -(T[1]-T[0])*2000
        return (E2 - Or*a[0]**-4 - f0*c1)*a[0]**3 - om
    f0 = brentq(miss, .05, .95, xtol=1e-7)
    G = solve(f0); E2 = f0*np.exp(-G); rde = E2 - om*a**-3 - Or*a**-4
    rate = np.array([3*(1+(k/q)/(3*(1+k/q)))*phi(math.exp(g)) for q,g in zip(a,G)])
    w = -1 - (-rate*E2 + 3*om*a**-3 + 4*Or*a**-4)/(3*rde)
    return a, w, f0

lite = PlanckLitePy(data_directory=L+"/data", year=2018, spectra="TTTEEE", use_low_ell_bins=True)
Uc = cholesky(lite.fisher, lower=False)
def binned(D):
    ls = np.arange(2,2509); fac = ls*(ls+1)/(2*np.pi); out=[]
    for col,nb,lo,hi,w,pm in ((0,lite.nbintt,lite.blmin_TT,lite.blmax_TT,lite.bin_w_TT,lite.plmin_TT),
                        (3,lite.nbinte,lite.blmin,lite.blmax,lite.bin_w,30),(1,lite.nbinee,lite.blmin,lite.blmax,lite.bin_w,30)):
        C = D[2:2509,col]/fac
        out += [C[lo[i]+pm-2:hi[i]+pm-1]@w[lo[i]:hi[i]+1] for i in range(nb)]
    return np.array(out)
Ub = cholesky(H.bci, lower=False)
zz,zh,mb,Ci,_,_ = H.SN["base"]; Us = cholesky(Ci, lower=False); us = Us.sum(1)

S = dict(h=(.677,.004), wb=(.02241,.00014), wc=(.1193,.0009), lnAs=(3.046,.014), ns=(.967,.0038),
         tau=(.055,.0065), cal=(1.0,.0025), w0=(-.85,.055), wa=(-.55,.21))
def names(m): return list(S)[:9 if m=="cpl" else 7]

def resid(model, q):
    p = {n:S[n][0]+S[n][1]*v for n,v in zip(names(model),q)}
    pars = camb.CAMBparams()
    pars.set_cosmology(H0=100*p["h"], ombh2=p["wb"], omch2=p["wc"], mnu=.06, tau=p["tau"])
    pars.InitPower.set_params(As=1e-10*math.exp(p["lnAs"]), ns=p["ns"])
    pars.set_for_lmax(2600, lens_potential_accuracy=1)
    if model!="lcdm":
        if model=="cpl": a = np.logspace(-4,0,500); w = p["w0"]+p["wa"]*(1-a)
        else:
            a,w,_ = w_table(p["h"], (p["wb"]+p["wc"]+.00064)/p["h"]**2)
            a = np.r_[1e-4,.01,a]; w = np.r_[-1,-1,w]
        de = camb.dark_energy.DarkEnergyPPF(); de.set_w_a_table(a,w); pars.DarkEnergy = de
    r = camb.get_results(pars)
    D = r.get_cmb_power_spectra(pars, CMB_unit="muK", spectra=["total"])["total"]
    cmb = Uc@(lite.X_data - binned(D)/p["cal"]**2)
    chi = r.comoving_radial_distance(H.bz); DH = H.CL/r.hubble_parameter(H.bz); rd = r.get_derived_params()["rdrag"]
    m = {"DM_over_rs":chi/rd,"DH_over_rs":DH/rd,"DV_over_rs":(H.bz*chi**2*DH)**(1/3)/rd}
    bao = Ub@(np.array([m[t][i] for i,t in enumerate(H.bt)])-H.by)
    sn = Us@(mb - 5*np.log10((1+zh)*r.comoving_radial_distance(zz))); sn -= us*(us@sn)/(us@us)
    cc = (r.hubble_parameter(H.zc)-H.Hc)/H.sc
    pri = [(p["tau"]-.054)/.007, (p["cal"]-1)/.0025]
    parts = dict(cmb=cmb, bao=bao, sn=sn, cc=cc, prior=np.array(pri))
    return np.concatenate(list(parts.values())), {k:float(v@v) for k,v in parts.items()}

def fit(model):
    path = f"camb_{model}.json"; n = len(names(model))
    q = np.array(json.load(open(path))["q"]) if os.path.exists(path) else np.zeros(n)
    r,parts = resid(model,q); chi = r@r; lam = 1e-3
    for it in range(12):                                  # Levenberg-Marquardt
        J = np.array([(resid(model,q+.3*e)[0]-r)/.3 for e in np.eye(n)]).T
        while True:
            step = -np.linalg.solve(J.T@J+lam*np.eye(n), J.T@r)
            r2,p2 = resid(model,q+step)
            if r2@r2 < chi or lam>100: break
            lam *= 10
        gain = chi - r2@r2
        if gain>0: q,r,parts,chi,lam = q+step,r2,p2,r2@r2,lam/10
        sig = np.sqrt(np.diag(np.linalg.inv(J.T@J)))
        json.dump(dict(q=q.tolist(), chi2=float(chi), parts=parts, done=bool(gain<.1),
            p={k:S[k][0]+S[k][1]*v for k,v in zip(names(model),q)},
            err={k:S[k][1]*s for k,s in zip(names(model),sig)}), open(path,"w"))
        print(model,it,round(float(chi),2),flush=True)
        if gain<.1: break

def report():
    R = {m:json.load(open(f"camb_{m}.json")) for m in ("lcdm","hex","cpl")}
    for m,v in R.items():
        print(f"{m:5s} chi2={v['chi2']:.1f} dchi2={v['chi2']-R['lcdm']['chi2']:.1f} converged={v['done']}",
              {k:round(x,1) for k,x in v["parts"].items()})
    p,e = R["hex"]["p"],R["hex"]["err"]; om = lambda p:(p["wb"]+p["wc"]+.00064)/p["h"]**2
    a,w,f0 = w_table(p["h"],om(p)); z = [0,.25,.5,.75,1,1.5,2,3]
    wz = np.interp(-np.log1p(z), xg, w)
    hi = dict(p, wc=p["wc"]+e["wc"]); w2 = w_table(p["h"],om(hi))[1]
    err = np.abs(np.interp(-np.log1p(z),xg,w2)-wz)
    np.savetxt("frozen_wz.csv", np.c_[z,wz], fmt="%.4f", delimiter=",", header="z,w_DE  (frozen 2026-12-29)", comments="")
    print(f"f0={f0:.3f}  h={p['h']:.4f}+-{e['h']:.4f}  Om={om(p):.4f}")
    for i,v in enumerate(z): print(f"  z={v:<5} w={wz[i]:.4f} (+-{err[i]:.4f} from wc)")

if __name__=="__main__":
    report() if sys.argv[1]=="report" else fit(sys.argv[1])
