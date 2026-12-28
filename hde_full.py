"""
Joint test: Planck 2018 distance priors + DESI DR2 BAO + Pantheon+ SNe + H(z).
Flat universe with radiation. 'hde' (future event horizon) is a MODIFICATION of
the source framework; 'hubble' is the framework as written.

Extra data in ./d (or HDE_DATA): desi_gaussian_bao_ALL_GCcomb_{mean,cov}.txt from
github.com/CobayaSampler/bao_data/tree/master/desi_bao_dr2
CMB priors (R, l_A, w_b; base LCDM chains): Chen, Huang & Wang, arXiv:1808.05724
r_d: fitting formula of Aubourg et al. 2015.  H(z): same table as hde_fit.py.

PRE-SET DECISION RULE: |dBIC| < 2 no preference; 2-6 positive; 6-10 strong; >10 decisive.
Usage: python3 hde_full.py check | fit | mcmc | plot
"""
import os, sys, json, math, re, numpy as np
from multiprocessing import Pool
from scipy.linalg import cholesky, solve_triangular
from scipy.optimize import minimize

D = os.environ.get("HDE_DATA", "/home/claude/d"); OUT = os.path.dirname(os.path.abspath(__file__))
src = open(f"{OUT}/hde_fit.py").read()
zc,Hc,sc = np.array(re.search(r'cc = np.array\("""(.*?)"""',src,re.S)[1].replace(";"," ").split(),float).reshape(-1,3).T
tab = np.genfromtxt(f"{D}/pp.dat", names=True, dtype=None, encoding=None)
raw = np.fromfile(f"{D}/Pantheon%2BSH0ES_STAT%2BSYS.cov", sep=" "); C = raw[1:].reshape(len(tab),len(tab))
def snset(zmin):
    k = tab["zHD"]>zmin; Ci = np.linalg.inv(C[np.ix_(k,k)]); v = Ci.sum(1)
    return tab["zHD"][k], tab["zHEL"][k], tab["m_b_corr"][k], Ci, v, v.sum()
SN = {"base":snset(0.01), "hiz":snset(0.023)}
bl = [l.split() for l in open(f"{D}/desi_gaussian_bao_ALL_GCcomb_mean.txt") if l[0]!="#"]
bz = np.array([float(l[0]) for l in bl]); by = np.array([float(l[1]) for l in bl]); bt=[l[2] for l in bl]
bci = np.linalg.inv(np.loadtxt(f"{D}/desi_gaussian_bao_ALL_GCcomb_cov.txt"))
cmb = np.array([1.7502,301.471,0.02236]); sig = np.array([0.0046,0.0895,0.00015])
corr = np.array([[1,.46,-.66],[.46,1,-.33],[-.66,-.33,1]]); cmbi = np.linalg.inv(corr*np.outer(sig,sig))
# correlated-systematic stress test for H(z): 5% fully correlated term (assumed, not measured)
cci = {"base":np.diag(1/sc**2), "corr":np.linalg.inv(np.diag(sc**2)+np.outer(.05*Hc,.05*Hc))}

X = np.linspace(math.log(1e-8), 0, 3001); A = np.exp(X); Z = 1/A-1; dx = X[1]-X[0]; CL = 299792.458

def background(model, p):
    """Return E(a) on grid A, plus Omega_m."""
    Om,h,wb = p[:3]; zeq = 2.5e4*Om*h*h*(2.7255/2.7)**-4; Or = Om/(1+zeq)
    mr = Om*A**-3 + Or*A**-4; Ode = 1-Om-Or
    if model=="lcdm": E2 = mr+Ode
    elif model=="wcdm": E2 = mr+Ode*A**(-3*(1+p[3]))
    elif model=="cpl": E2 = mr+Ode*A**(-3*(1+p[3]+p[4]))*np.exp(-3*p[4]*(1-A))
    elif model=="hubble": Or = 4.18e-5/h**2; Om = 1-Or; E2 = Om*A**-3+Or*A**-4
    else:
        c = p[3] if model=="hde" else math.sqrt(0.7); k = Or/Om
        def f(x,O):
            r = k*math.exp(-x)
            return O*(1-O)*(1+2*math.sqrt(max(O,0))/c + r/(1+r))
        o = [0.0]*len(X); y = Ode; o[-1] = y; d = -float(dx); xs = X.tolist()
        for i in range(len(X)-1,0,-1):
            x = xs[i]; k1=f(x,y); k2=f(x+d/2,y+d*k1/2); k3=f(x+d/2,y+d*k2/2); k4=f(x+d,y+d*k3)
            y += d*(k1+2*k2+2*k3+k4)/6; o[i-1]=y
        E2 = mr/(1-np.array(o))
    if np.any(E2<=0): raise ValueError
    return np.sqrt(E2), Om

def _zhs(wb,wm):
    g1 = .0783*wb**-.238/(1+39.5*wb**.763); g2 = .560/(1+21.1*wb**1.81)
    return 1048*(1+.00124*wb**-.738)*(1+g1*wm**g2)
# calibrate the Hu-Sugiyama z* to Planck 2018's z* = 1089.92 at its best fit
ZCAL = 1089.92/_zhs(.02237,.3153*.6736**2)

def observables(model, p):
    E,Om = background(model,p); h,wb = p[1],p[2]; H0 = 100*h
    f = 1/(A*E)                                  # dchi/dx in units c/H0
    I = np.concatenate([[0], np.cumsum((f[1:]+f[:-1])/2*dx)])
    chi = I[-1]-I                                # comoving distance from today
    g = f/np.sqrt(3*(1+31500*wb*(2.7255/2.7)**-4*A))
    S = g[0] + np.concatenate([[0], np.cumsum((g[1:]+g[:-1])/2*dx)])   # g[0]: a<1e-8 tail
    wm = Om*h*h
    g1 = .0783*wb**-.238/(1+39.5*wb**.763); g2 = .560/(1+21.1*wb**1.81)
    zs = 1048*(1+.00124*wb**-.738)*(1+g1*wm**g2); zs *= ZCAL
    xs = -math.log1p(zs)
    Ds = np.interp(xs,X,chi); R = math.sqrt(Om)*Ds; lA = math.pi*Ds/np.interp(xs,X,S)
    nu = .00064
    rd = 55.154*math.exp(-72.3*(nu+.0006)**2)/((wm-nu)**.25351*wb**.12807)
    return E, chi, H0, rd, np.array([R,lA,wb])

def chi2(model, p, use=("cmb","bao","sn","cc"), sn="base", cc="base", data=None):
    Om,h,wb = p[:3]
    lim = 0.02<Om<0.99 and 0.3<h<1.0 and 0.018<wb<0.027
    if model=="hde": lim &= 0.35<p[3]<2.5
    if model=="wcdm": lim &= -2<p[3]<-0.3
    if model=="cpl": lim &= -2<p[3]<0.5 and -3<p[4]<2 and p[3]+p[4]<0
    if not lim: return 1e12
    try: E,chi,H0,rd,pri = observables(model,p)
    except (ValueError,OverflowError): return 1e12
    za = Z[::-1]; ch = chi[::-1]; Ea = E[::-1]; tot = {}
    d = data or {}
    if "cmb" in use:
        r = pri-d.get("cmb",cmb); tot["cmb"] = r@cmbi@r
    if "bao" in use:
        DM = CL/H0*np.interp(bz,za,ch); DH = CL/(H0*np.interp(bz,za,Ea))
        m = {"DM_over_rs":DM/rd, "DH_over_rs":DH/rd, "DV_over_rs":(bz*DM**2*DH)**(1/3)/rd}
        r = np.array([m[t][i] for i,t in enumerate(bt)])-d.get("bao",by); tot["bao"] = r@bci@r
    if "sn" in use:
        zz,zh,mb,Ci,v,vv = SN[sn]
        r = d.get("sn",mb) - 5*np.log10((1+zh)*np.interp(zz,za,ch)); tot["sn"] = r@Ci@r-(v@r)**2/vv
    if "cc" in use:
        r = H0*np.interp(zc,za,Ea)-d.get("cc",Hc); tot["cc"] = r@cci[cc]@r
    return float(sum(tot.values()))

START = {"lcdm":[.31,.68,.02236], "wcdm":[.31,.68,.02236,-1], "cpl":[.31,.68,.02236,-.9,-.3],
         "hde":[.29,.68,.02236,.75], "hde07":[.30,.68,.02236], "hubble":[.99-1e-3,.45,.02236]}
NAMES = ["Om","h","wb"]

def best(model, **kw):
    if model=="hubble": fun = lambda q: chi2(model,[.5,q[0],q[1]],**kw); x0 = np.array(START[model][1:])
    else: fun = lambda q: chi2(model,q,**kw); x0 = np.array(START[model])
    step = np.r_[[.02,.015,.0002],[.15,.3]][:len(x0)] if model!="hubble" else np.array([.03,.0005])
    res = None
    for it in range(3):                          # restarts guard against stalling
        sim = np.vstack([x0, x0+np.diag(step/(it+1))])
        res = minimize(fun,x0,method="Nelder-Mead",options={"initial_simplex":sim,"xatol":1e-5,"fatol":1e-4,"maxiter":4000})
        x0 = res.x
    return res.fun, res.x.tolist()

def job(t):
    tag, model, kw = t
    return tag, model, best(model, **kw)

def check():
    E,chi,H0,rd,pri = observables("lcdm",[.3153,.6736,.02237])
    print(f"Planck best-fit point: R={pri[0]:.4f} (1.7502) lA={pri[1]:.3f} (301.471) r_d={rd:.2f} (147.1)")
    print("pulls", np.round((pri-cmb)/sig,2))
    a = chi2("lcdm",START["lcdm"]); b = chi2("wcdm",START["lcdm"]+[-1]); c = chi2("cpl",START["lcdm"]+[-1,0])
    assert max(abs(a-b),abs(a-c))<1e-6; print("nested-model limits agree")

def fit():
    jobs = [("all",m,{}) for m in START]
    variants = {"cmb+bao":dict(use=("cmb","bao")), "cmb+bao+sn":dict(use=("cmb","bao","sn")),
        "bao+sn+cc (no CMB)":dict(use=("bao","sn","cc")), "cmb+sn+cc (no BAO)":dict(use=("cmb","sn","cc")),
        "SN z>0.023":dict(sn="hiz"), "H(z) 5% correlated":dict(cc="corr")}
    jobs += [(k,m,v) for k,v in variants.items() for m in ("lcdm","cpl","hde","hde07")]
    path = f"{OUT}/hde_full_results.json"      # cached: delete to refit from scratch
    R = json.load(open(path)) if os.path.exists(path) else {}
    for t in jobs:
        if t[1] in R.get(t[0],{}): continue
        tag,m,r = job(t); R.setdefault(tag,{})[m] = r
        json.dump(R,open(path,"w"),indent=1)
    N = len(SN["base"][0])+len(zc)+len(by)+3
    k = {"lcdm":4,"wcdm":5,"cpl":6,"hde":5,"hde07":4,"hubble":3}   # incl. SN offset M
    ref = R["all"]["lcdm"][0]
    print(f"\nALL DATA, N={N}\nmodel    chi2    dchi2   dAIC   dBIC   best fit (Om,h,wb,extra)")
    for m,(c2,x) in R["all"].items():
        print(f"{m:7s}{c2:8.1f}{c2-ref:8.1f}{c2-ref+2*(k[m]-4):7.1f}{c2-ref+(k[m]-4)*math.log(N):7.1f}  {np.round(x,4)}")
    print("\nROBUSTNESS: chi2 minus LCDM, and fitted c")
    for tag,v in R.items():
        if tag=="all": continue
        l = v["lcdm"][0]
        print(f"{tag:22s} cpl {v['cpl'][0]-l:7.1f} | hde {v['hde'][0]-l:7.1f} | hde07 {v['hde07'][0]-l:7.1f} | c={v['hde'][1][3]:.3f}")
    print("\nchi2 by dataset at joint best fit")
    for m in R["all"]:
        x = R["all"][m][1]; x = [.5]+x if m=="hubble" else x
        print(f"{m:7s}", {d:round(chi2(m,x,use=(d,)),1) for d in ("cmb","bao","sn","cc")})
    # discrimination power: noise-free mock from one model, fitted with the other
    print("\nEXPECTED dchi2 if a model were true (noise-free mocks)")
    for truth,other in (("hde","lcdm"),("lcdm","hde")):
        x = R["all"][truth][1]; E,chi,H0,rd,pri = observables(truth,x)
        za,ch,Ea = Z[::-1],chi[::-1],E[::-1]
        DM = CL/H0*np.interp(bz,za,ch); DH = CL/(H0*np.interp(bz,za,Ea))
        m = {"DM_over_rs":DM/rd,"DH_over_rs":DH/rd,"DV_over_rs":(bz*DM**2*DH)**(1/3)/rd}
        zz,zh = SN["base"][:2]
        mock = dict(cmb=pri, bao=np.array([m[t][i] for i,t in enumerate(bt)]),
                    sn=5*np.log10((1+zh)*np.interp(zz,za,ch))+23.8, cc=H0*np.interp(zc,za,Ea))
        assert chi2(truth,x,data=mock)<1e-8
        print(f"  truth={truth}, fit={other}: {best(other,data=mock)[0]:.1f}")

def chain(t):
    model, seed, x0, cov, n = t
    rng = np.random.default_rng(seed); d=len(x0)
    x = rng.multivariate_normal(x0,cov); c = chi2(model,x); S=[]; prop = cov*2.4**2/d
    for i in range(n):
        y = rng.multivariate_normal(x,prop); cy = chi2(model,y)
        if math.log(rng.random()) < (c-cy)/2: x,c = y,cy
        S.append(x.copy())
        if i and i<n//4 and i%500==0:             # adapt during burn-in only
            prop = np.cov(np.array(S[i//2:]).T)*2.4**2/d + np.eye(d)*1e-12
    return np.array(S[n//4:])

def hess_cov(model, x0):
    """Proposal covariance from the numerical curvature of chi2 at the best fit."""
    s = np.r_[[.002,.002,.00006],[.012,.06]][:len(x0)]; d = len(x0); H = np.zeros((d,d)); E = np.diag(s)
    for i in range(d):
        for j in range(i,d):
            H[i,j] = H[j,i] = sum(a*b*chi2(model,x0+a*E[i]+b*E[j]) for a in (1,-1) for b in (1,-1))/(4*s[i]*s[j])
    cov = np.linalg.inv(H/2); assert np.all(np.linalg.eigvalsh(cov)>0); return cov

def mcmc(model, n):
    R = json.load(open(f"{OUT}/hde_full_results.json")); x0 = np.array(R["all"][model][1])
    cov = hess_cov(model,x0)
    with Pool(4) as P: ch = P.map(chain,[(model,s,x0,cov,n) for s in range(4)])
    ch = np.array(ch); m = ch.shape[1]
    W = ch.var(1,ddof=1).mean(0); B = m*ch.mean(1).var(0,ddof=1); Rhat = np.sqrt((m-1)/m+B/(m*W))
    s = ch.reshape(-1,len(x0)); np.save(f"/home/claude/{model}.npy",s)
    print(model,"max Rhat",round(float(Rhat.max()),3))
    for i,nm in enumerate((NAMES+(["c"] if model=="hde" else ["w0","wa"]))):
        lo,md,hi = np.percentile(s[:,i],[16,50,84]); print(f"  {nm} = {md:.5f} +{hi-md:.5f} -{md-lo:.5f}")
    if model=="hde": print(f"  P(c^2 < 0.70) = {np.mean(s[:,3]**2<.7):.3f}")

def plot():
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    R = json.load(open(f"{OUT}/hde_full_results.json"))
    fig,ax = plt.subplots(3,1,figsize=(6,12))
    c = np.load("/home/claude/hde.npy")[:,3]
    ax[0].hist(c,60,density=True,color="#4a7fc4"); ax[0].axvline(math.sqrt(.7),color="k",ls="--",label="document c² = 0.70")
    ax[0].set_xlabel("c (horizon model)"); ax[0].legend()
    def wz(m,z):
        x = R["all"][m][1]
        if m=="cpl": return x[3]+x[4]*z/(1+z)
        cc = x[3] if m=="hde" else math.sqrt(.7); E,Om = background(m,x); a=1/(1+z)
        h = x[1]; Or = Om/(1+2.5e4*Om*h*h*(2.7255/2.7)**-4)
        O = 1-(Om*a**-3+Or*a**-4)/np.interp(np.log(a),X,E)**2
        return -1/3-2*np.sqrt(O)/(3*cc)
    z = np.linspace(0,2.5,200)
    for m in ("cpl","hde","hde07"): ax[1].plot(z,wz(m,z),label=m)
    ax[1].axhline(-1,color="k",lw=.8,label="ΛCDM"); ax[1].set_ylabel("w(z) at best fit"); ax[1].set_xlabel("z"); ax[1].legend()
    base = observables("lcdm",R["all"]["lcdm"][1])
    def dm(o,zz): return CL/o[2]*np.interp(zz,Z[::-1],o[1][::-1])/o[3]
    k = [i for i,t in enumerate(bt) if t=="DM_over_rs"]; err = np.sqrt(np.diag(np.linalg.inv(bci)))
    ref = dm(base,bz[k]); ax[2].errorbar(bz[k],by[k]/ref-1,err[k]/ref,fmt="ko",label="DESI DR2 DM/rd")
    z = np.linspace(.25,2.4,200)
    for m in ("cpl","hde","hde07"): ax[2].plot(z,dm(observables(m,R["all"][m][1]),z)/dm(base,z)-1,label=m)
    ax[2].axhline(0,color="k",lw=.8); ax[2].set_ylabel("difference from ΛCDM"); ax[2].set_xlabel("z"); ax[2].legend()
    plt.tight_layout(); plt.savefig(f"{OUT}/hde_full.png",dpi=150)

if __name__=="__main__":
    cmd = sys.argv[1]
    if cmd=="mcmc": mcmc(sys.argv[2], int(sys.argv[3]))
    else: {"check":check,"fit":fit,"plot":plot}[cmd]()
