"""
Re-test network dimension with the corrected ball-growth fit from the uploaded
spacetime script: |B(r)| = a r^D (1 + b/r). Networks from hde_distance.py.
Control: honeycomb (true D = 2).
"""
import math, numpy as np
from scipy.sparse.csgraph import dijkstra
from scipy.optimize import curve_fit
src=open("hde_distance.py").read(); exec(src[:src.index('nets = {')])

def dims(G,s,radii):
    d=dijkstra(G,indices=s,unweighted=True,limit=radii[-1]); r=np.array(radii,float)
    N=np.array([np.sum(d<=x) for x in radii],float)
    D0=np.polyfit(np.log(r),np.log(N),1)[0]
    p,_=curve_fit(lambda x,a,D,b:a*x**D*(1+b/x),r,N,p0=[N[-1]/r[-1]**D0,D0,.5],maxfev=20000)
    return D0,p[1]

for name,(G,pos) in (("honeycomb",honeycomb()),("Voronoi",voronoi())):
    mid=np.median(pos,0)
    S=[int(np.argmin(((pos-mid-o)**2).sum(1))) for o in rng.uniform(-30,30,(12,2))]
    print(name)
    for radii in ([10,15,20,30,40],[30,45,60,80,100],[80,110,150,190,230]):
        v=np.array([dims(G,s,radii) for s in S])
        print(f"  radii {radii[0]:3d}-{radii[-1]:3d}: plain D={v[:,0].mean():.3f}  corrected D={v[:,1].mean():.3f} +- {v[:,1].std()/math.sqrt(len(S)):.3f}")
