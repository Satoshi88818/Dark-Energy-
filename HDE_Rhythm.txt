"""
EXPANSION TEST for the wave-phase rule. Run after hde_camb.py (needs jam_phi.npy).
1) Which rhythm wavelength rule grows like the scale factor (dln lambda/dln a = 1)?
2) Does changing the rhythm AT THE SITES give the observed redshift and time dilation?
Units: today a=1, H0=1, c=1.
"""
import math, numpy as np
P=np.load("jam_phi.npy"); phi=lambda f: np.interp(f,np.linspace(0,1,2001),P)
f0=0.509
# filling history: dln f/dln a = 3 phi(f)
x=np.linspace(0,-math.log(20),20001); g=np.empty_like(x); g[0]=math.log(f0); h=x[1]-x[0]
F=lambda g: 3*phi(math.exp(g))
for i in range(len(x)-1):
    y=g[i];a=F(y);b=F(y+h*a/2);c=F(y+h*b/2);d=F(y+h*c); g[i+1]=y+h*(a+2*b+2*c+d)/6
f=np.exp(g); a=np.exp(x); H=np.sqrt(f0/f)

print("1) dln(wavelength)/dln(a)      (required: 1 at every epoch)")
rules={"fixed (Planck)":np.ones_like(f), "horizon radius ∝ N^1/2":f**.5, "slows with each landing ∝ N":f,
       "per open fraction ∝ 1/phi":1/phi(f), "cube root of filled ∝ N^1/3":f**(1/3)}
print(f"{'rule':30s}"+"".join(f"  z={z:<4}" for z in (0,1,3,10)))
for nm,L in rules.items():
    n=np.gradient(np.log(L),x)
    print(f"{nm:30s}"+"".join(f"{np.interp(-math.log1p(z),x[::-1],n[::-1]):8.2f}" for z in (0,1,3,10)))
print("required rhythm from the filling law: dln(lambda) = dln(N) / (3 phi)")

# 2) signals. cosmic time, and comoving distance
t=np.concatenate([[0],np.cumsum((1/H[1:]+1/H[:-1])/2*h)])           # t<0 in the past
chi=np.concatenate([[0],np.cumsum((1/(a*H))[1:]/2+(1/(a*H))[:-1]/2)*(-h)])
print("\n2) two pulses sent one period apart, received today   (observed: z>0 and stretch = 1+z)")
for z in (0.1,0.5,1.0):
    ae=1/(1+z); te=np.interp(math.log(ae),x[::-1],t[::-1]); D=-te   # static flat interior: travel time = distance
    # A: static interior, site rhythm follows lambda ∝ a (slows); observer's standard is today's rhythm
    zA=(1/ae)**-1-1                      # local period today / received period - 1
    zA=(ae/1.0)-1                        # received period / local period today - 1
    # B: static interior, rhythm speeds up instead (period ∝ 1/a)
    zB=(1/ae)-1
    # C: waves stretch in flight with the interior (FLRW): solve arrival of two emissions
    def arrive(tem):
        k=t[::-1]; ch=np.interp(tem,k,chi[::-1]); return ch
    dt=1e-4; ch1=arrive(te); target=arrive(te+dt); gap=ch1-target     # second pulse arrives this much comoving distance later
    stretch=gap/(dt)                     # a0 = 1: arrival delay / emission delay
    print(f"  z={z:<4} A slowing sites: z={zA:+.3f}, stretch 1.000 | B speeding sites: z={zB:+.3f}, stretch 1.000 | C stretching interior: z={stretch-1:+.3f}, stretch {stretch:.3f}")
