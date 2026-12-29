"""
EXPERIMENT: how much does each landing resolve, and does the leftover tension
behave like the dark energy required by the frozen honeycomb rule?
Run after hde_jamming.py / hde_camb.py (needs jam_phi.npy).
ASSUMED definitions: tension lives either on SITES (closed by occupation or
blocking) or on LINKS (resolved when an endpoint is filled).
"""
import math, numpy as np
src = open("hde_jamming.py").read(); ns={"math":math,"np":np}
exec(src[src.index("def honeycomb"):src.index("def cubic_random")], ns)

L=600; nb=ns["honeycomb"](L).tolist(); n=len(nb); rng=np.random.default_rng(7)
open_=bytearray([1])*n; used=set(); sites=[]; links=[]
for s in rng.permutation(n).tolist():
    if not open_[s]: continue
    k=0
    for t in (s,*nb[s]):
        if open_[t]: open_[t]=0; k+=1
    new=[(min(s,t),max(s,t)) for t in nb[s]]
    links.append(sum(e not in used for e in new)); used.update(new); sites.append(k)
sites=np.array(sites); links=np.array(links); M=len(sites); th=M/n
print(f"landings={M}  jamming coverage={th:.4f}")
print("filled   sites closed per landing: mean  [share closing 1,2,3,4]     links")
for lo in (0,.2,.4,.6,.8,.95):
    a=slice(int(lo*M), int(min(lo+.05,1)*M))
    print(f"{lo:5.2f}  {sites[a].mean():.2f}  {np.round(np.bincount(sites[a],minlength=5)[1:]/len(sites[a]),2)}   {links[a].min()}-{links[a].max()}")
print(f"average sites per landing={sites.mean():.3f} (=1/theta_J)  links ever resolved={len(used)/(1.5*n):.3f}")

# --- does leftover tension equal the required dark energy?
P=np.load("jam_phi.npy"); F=np.linspace(0,1,2001); phi=lambda f: float(np.interp(f,F,P))
c1=-(P[1]-P[0])*2000; f0=0.509
def walk(end,h):
    g=math.log(f0); x=0.0; out=[(x,g)]
    k=lambda g: 3*phi(math.exp(g))
    while abs(x)<abs(end)-1e-9:
        a=k(g);b=k(g+h*a/2);c=k(g+h*b/2);d=k(g+h*c); g+=h*(a+2*b+2*c+d)/6; x+=h; out.append((x,g))
    return out
pts=walk(-6,-.002)[::-1]+walk(6,.002)[1:]
x,g=np.array(pts).T; f=np.exp(g)
Om=(f0*math.exp(-g[0])-f0*c1)*math.exp(3*x[0])
rde=f0/f - Om*np.exp(-3*x)
i0=np.argmin(abs(x))
print(f"\nrequired dark energy (units of today's critical density): early {f0*c1:.3f}, today {rde[i0]:.3f}, final {f0:.3f}")
print(f"early/final = {c1:.3f}  (compare 4*theta_J = {4*th:.3f}); today's share = {rde[i0]:.3f}")
U={"open sites":np.array([phi(v) for v in f]), "sites with no area":1-th*f, "unresolved links":1-2*th*f}
w=(x>-math.log(4))&(x<=0)                # observed range z=0..3
print("\ncandidate (energy ∝ leftover)  share today  rho(z=1)/rho0  early/final  max error z<3")
i1=np.argmin(abs(x+math.log(2)))
print(f"{'REQUIRED':30s} {'-':>8s} {rde[i1]/rde[i0]:12.3f} {c1:12.2f}")
for name,u in U.items():
    err=np.max(np.abs((u[w]/u[i0])/(rde[w]/rde[i0])-1))
    print(f"{name:30s} {u[i0]:8.2f} {u[i1]/u[i0]:12.3f} {u[0]/max(u[-1],1e-9):12.2f} {100*err:11.1f}%")
