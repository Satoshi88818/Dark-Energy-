"""
Which stretching rule stretches free waves but not bound systems?
Bound system: Kepler orbit (GM=1, r=1, period 2 pi) with expansion rate H=0.002.
 A  stretch positions only:             x' = v + H x,  v' = F
 B  stretch every wavelength (so momentum ∝ 1/lambda also falls): v' = F - H v
"""
import math, numpy as np
from scipy.integrate import solve_ivp
H=0.002; T=math.log(3)/H          # run until the scale factor has tripled
def run(mode, bound):
    def f(t,y):
        x=y[:2]; v=y[2:]; F=-x/np.linalg.norm(x)**3 if bound else 0*x
        return np.r_[v+H*x, F-(H*v if mode=="B" else 0*v)]
    y0=[1,0,0,1] if bound else [1,0,0.3,0]
    return solve_ivp(f,(0,T),y0,rtol=1e-10,atol=1e-12,t_eval=np.linspace(0,T,4000))
print("scale factor grows x3")
for m in "AB":
    s=run(m,True); r=np.hypot(*s.y[:2]); free=run(m,False); v=np.linalg.norm(free.y[2:,-1])/0.3
    print(f"  rule {m}: bound orbit size x{r[-300:].mean()/r[:300].mean():.3f}   free particle momentum x{v:.3f}")
print("free light wave: wavelength x3.000 under both (its two ends are stretched apart)")

H0=0.6743*100e3/3.0857e22; q=-1+1.5*0.348; k=-q*H0**2
print(f"\nToday (q={q:.2f}): fractional pull of expansion against binding = -q H^2 / omega^2")
for nm,w in (("hydrogen atom",4.13e16),("Earth orbit",1.99e-7),("Sun in the Milky Way",2.2e5/2.47e20)):
    print(f"  {nm:22s} {k/w**2:.1e}")
r=(6.674e-11*3e12*1.989e30/k)**(1/3)
print(f"radius where binding loses, Local Group (3e12 solar masses): {r/3.0857e22:.1f} Mpc")
