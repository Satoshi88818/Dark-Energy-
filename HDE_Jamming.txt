"""
Random landing with nearest-neighbour blocking on a z=3 surface (honeycomb),
simulated, then tested against all data. No adjustable exponent.
    dln f / dln a = 3(1+w_bulk) * phi(f),   f = coverage / jamming coverage
phi = fraction of sites still open. Run after hde_full.py (same data).
ASSUMED: honeycomb, landings at random, H^2 proportional to 1/(filled surface).
"""
import math, numpy as np, hde_full as H

def honeycomb(L):
    i,j = np.divmod(np.arange(L*L), L)
    a = lambda i,j: 2*((i%L)*L+(j%L)); b = lambda i,j: a(i,j)+1
    nb = np.empty((2*L*L,3), int)
    nb[0::2] = np.stack([b(i,j), b(i-1,j), b(i,j-1)],1)
    nb[1::2] = np.stack([a(i,j), a(i+1,j), a(i,j+1)],1)
    return nb

def cubic_random(n, rng):                 # random 3-regular graph (robustness check)
    while True:
        s = rng.permutation(np.repeat(np.arange(n),3)).reshape(-1,2)
        deg = [[] for _ in range(n)]
        for u,v in s.tolist(): deg[u].append(v); deg[v].append(u)
        return deg                        # rare self/multi-edges are negligible

def rsa(nb, rng):
    n = len(nb); open_ = bytearray([1])*n; left = n; th=[0.0]; ph=[1.0]; taken=0
    for s in rng.permutation(n).tolist():
        if open_[s]:
            for t in (s,*nb[s]):
                if open_[t]: open_[t]=0; left-=1
            taken+=1; th.append(taken/n); ph.append(left/n)
    return np.array(th), np.array(ph)

F = np.linspace(0,1,2001)
def curve(graph, runs, seed):
    rng = np.random.default_rng(seed); tj=[]; ph=[]
    for _ in range(runs):
        t,p = rsa(graph(rng), rng); tj.append(t[-1]); ph.append(np.interp(F*t[-1],t,p))
    return np.mean(tj), np.std(tj)/math.sqrt(runs), np.mean(ph,0)

hj, he, hphi = curve(lambda r: honeycomb(600).tolist(), 6, 1)
rj, re_, rphi = curve(lambda r: cubic_random(500000, r), 4, 2)
print(f"jamming coverage: honeycomb {hj:.4f}+-{he:.4f} | random cubic graph {rj:.4f}+-{re_:.4f}")
print("f, phi honeycomb, (1-f):", [(x, round(float(np.interp(x,F,hphi)),3), round(1-x,2)) for x in (.25,.5,.75,.95)])

orig = H.background; X = H.X.tolist(); dx = float(H.dx); TAB = {"hex":hphi.tolist(), "rand":rphi.tolist()}
def background(model, q):
    if model not in TAB: return orig(model, q)
    f0,h,wb = q; T = TAB[model]
    if not 0.05 < f0 < 0.99: raise ValueError
    def phi(g):
        y = math.exp(g)*2000
        if y >= 2000: return 0.0
        i = int(y); return T[i] + (y-i)*(T[i+1]-T[i])
    K = 2.5e4*h*h*(2.7255/2.7)**-4; Om = 0.31
    for _ in range(3):
        k = 1/(K*Om)
        def D(x,g):
            r = k*math.exp(-x); return 3*(1+r/(3*(1+r)))*phi(g)
        G = [0.0]*len(X); g = math.log(f0); G[-1]=g
        for i in range(len(X)-1,0,-1):
            x=X[i]; a=D(x,g); b=D(x-dx/2,g-dx*a/2); c=D(x-dx/2,g-dx*b/2); d=D(x-dx,g-dx*c)
            g -= dx*(a+2*b+2*c+d)/6; G[i-1]=g
        Om = f0*math.exp(-G[0])*H.A[0]**3/(1+k/H.A[0])
        if not 0.01 < Om < 2: raise ValueError
    return np.sqrt(f0*np.exp(-np.array(G))), Om
H.background = background
H.START.update(hex=[.6,.68,.02236], rand=[.6,.68,.02236])

N = len(H.SN["base"][0])+len(H.zc)+len(H.by)+3
c_l, x_l = H.best("lcdm"); print(f"LCDM      chi2={c_l:.1f}")
for m in TAB:
    c,x = H.best(m)
    print(f"{m:9s} chi2={c:.1f} dchi2={c-c_l:.1f} (=dBIC)  f0={x[0]:.3f} h={x[1]:.4f}")
    E,Om = background(m,x); Or = 1/(2.5e4*x[1]**2*(2.7255/2.7)**-4)
    rde = E**2 - Om*H.A**-3 - Or*H.A**-4
    for z in (0,0.5,1):
        i = np.searchsorted(H.X, -math.log1p(z)); i = min(i, len(H.X)-2)
        w = -1 - np.log(rde[i+1]/rde[i-1 if i else 0])/(2*dx)/3
        print(f"     w_DE(z={z}) = {w:.3f}   Om_early={Om:.3f}")
    for name,use in [("CMB+BAO",("cmb","bao")),("no CMB",("bao","sn","cc"))]:
        print(f"     {name}: dchi2={H.best(m,use=use)[0]-H.best('lcdm',use=use)[0]:.1f}")
