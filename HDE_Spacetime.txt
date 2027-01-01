"""
Adapter: apply the spacetime3d tools to the HDE surface networks.
Needs spacetime3d_experiment.py and hde_distance.py in the same folder.
  dimension(G, centre, radii)  corrected ball-growth dimension
  entanglement(G, pos, radii)  ground-state entropy of free fermions in discs
"""
import math, numpy as np, scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
import spacetime3d_experiment as ST
src=open("hde_distance.py").read(); exec(src[:src.index('nets = {')])

def dimension(G, centre, radii):
    order=np.r_[centre, np.delete(np.arange(G.shape[0]),centre)]     # ST starts at node 0
    return ST.graph_ball_dimension(G.tocsr()[order][:,order], radii)[0]

def entanglement(G, pos, radii, shift=(0,0)):
    """Half-filled hopping model H=-A. Returns (sites inside, links cut, entropy)."""
    A=G.toarray(); w,V=np.linalg.eigh(-A); occ=V[:,:len(w)//2]
    r=np.hypot(*(pos-np.median(pos,0)-shift).T); out=[]
    for R in radii:
        inn=r<R; C=occ[inn]@occ[inn].T
        out.append((int(inn.sum()), int(A[inn][:,~inn].sum()), ST.entropy_of(C)))
    return np.array(out,float)

if __name__=="__main__":
    for name,(G,pos) in (("honeycomb",honeycomb(40)),("Voronoi",voronoi(1600))):
        lab=connected_components(G)[1]; k=lab==np.bincount(lab).argmax(); G,pos=G[k][:,k],pos[k]
        if name=="honeycomb": pos=pos.copy()
        R=[4,5,6,7,8,9,10]; res=sum(entanglement(G,pos,R,s) for s in ((0,0),(2,1),(-1,2),(1,-2)))/4
        n,cut,S=res.T
        p=lambda y: np.polyfit(np.log(R),np.log(y),1)[0]
        print(f"{name:10s} exponents vs radius: sites {p(n):.2f}, links cut {p(cut):.2f}, entropy {p(S):.2f}")
        print(f"{'':10s} entropy per cut link {np.round(S/cut,3)}")
