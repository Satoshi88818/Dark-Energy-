"""
What could hold a standing wave on the network?
A  interference: waves on LINKS (two links couple if they share a site)
B  self-attraction: tension attracts tension (ASSUMED nonlinearity), strength g
Networks: honeycomb and random planar (Voronoi).
"""
import math, numpy as np
from scipy.sparse.csgraph import connected_components
src=open("hde_distance.py").read(); exec(src[:src.index('nets = {')])
rng=np.random.default_rng(4)

def build(G):
    lab=connected_components(G)[1]; k=lab==np.bincount(lab).argmax(); G=G[k][:,k].toarray()
    E=np.argwhere(np.triu(G)>0); B=np.zeros((len(G),len(E)))
    for j,(u,v) in enumerate(E): B[u,j]=B[v,j]=1
    return G,B

for name,(G,pos) in (("honeycomb",honeycomb(24)),("Voronoi",voronoi(576))):
    G,B=build(G); V,nE=B.shape; L=B.T@B-2*np.eye(nE)
    w,U=np.linalg.eigh(L); trap=np.abs(w+2)<1e-8; P=U[:,trap]
    deg=B.sum(1); core=np.flatnonzero(deg==3)
    print(f"{name}: sites {V}, links {nE}")
    print(f"  A  trapped standing waves: {trap.sum()} of {nE} link modes ({100*trap.sum()/nE:.0f}%)")
    for label,ph in (("in step",[0,0,0]),("one third apart",[0,1,2])):
        frac=[]
        for v in core:
            x=np.zeros(nE,complex); x[np.flatnonzero(B[v])]=np.exp(2j*math.pi*np.array(ph)/3)/math.sqrt(3)
            frac.append(np.linalg.norm(P.T@x)**2)
        print(f"     one landing on 3 links, {label:15s}: {100*np.mean(frac):.0f}% stays trapped")
    # how robust: random energy shifts on links
    v=core[len(core)//2]; x=np.zeros(nE,complex); x[np.flatnonzero(B[v])]=np.exp(2j*math.pi*np.arange(3)/3)/math.sqrt(3)
    near=(B.T@(np.linalg.matrix_power(G+np.eye(V),3)[v]>0))>0
    for eps in (0,0.1,0.5):
        we,Ue=np.linalg.eigh(L+np.diag(eps*(rng.random(nE)-.5))); c=Ue.conj().T@x
        stay=np.mean([np.sum(np.abs(Ue[near]@(np.exp(-1j*we*t)*c))**2) for t in np.linspace(200,2000,60)])
        print(f"     disorder {eps}: fraction still within 3 steps at late times = {100*stay:.0f}%")
    # B: self-attracting ground state on sites
    print("  B  self-attraction g -> number of sites the wave occupies")
    for g in (0,2,4,5,6,8):
        psi=np.exp(-((pos[:V]-pos[:V].mean(0))**2).sum(1)/8) if name=="honeycomb" else 1+0.1*rng.random(V)
        psi/=np.linalg.norm(psi)
        for _ in range(6000):
            psi=psi+0.05*(G@psi+g*psi**3); psi/=np.linalg.norm(psi)
        print(f"     g={g}: {1/np.sum(psi**4):7.1f}")
