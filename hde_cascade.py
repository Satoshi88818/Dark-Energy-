"""
No-cutoff 'cascade' test (MY interpretation, not in the source document).
Run after hde_full.py (same data).

A) Thermodynamics only: T = H/2pi, S = A/4G at the apparent horizon.
   Energy produced per volume: T dS/V = -d(3H^2/8 pi G). Integrating returns
   H^2 = 8 pi G rho/3 + constant: LCDM with a FREE constant. Nothing to fit anew.
B) Self-cascade: existing tension seeds more, drawn from matter:
     drho_x/dlna = 3 b rho_x ;  drho_m/dlna + 3 rho_m = -3 b rho_x
   b = 0 is LCDM. One extra parameter.
"""
import math, numpy as np, hde_full as H
A = H.A; orig = H.background

def background(model, p):
    if model != "casc": return orig(model, p)
    Om,h,wb,b = p                                  # Om = matter today
    k = 2.5e4*h*h*(2.7255/2.7)**-4; Or = 1/k
    for _ in range(4):                             # same radiation rule as LCDM
        X0 = 1-Om-Or; early = Om + b/(1+b)*X0      # early = a^3 rho_m at early times
        Or = early/(1+k*early)
    X0 = 1-Om-Or
    rm = (early - b/(1+b)*X0*A**(3*(1+b)))*A**-3
    E2 = rm + Or*A**-4 + X0*A**(3*b)
    if early <= 0 or np.any(rm <= 0): raise ValueError
    return np.sqrt(E2), early                      # early density sets r_d, z*, R
H.background = background
H.START["casc"] = [.30,.68,.02236,0.001]

# check: b=0 reproduces LCDM
p = [.3,.68,.02236]
assert abs(H.chi2("casc",p+[0]) - H.chi2("lcdm",p)) < 0.5

c_l, x_l = H.best("lcdm"); c, x = H.best("casc")
N = len(H.SN["base"][0])+len(H.zc)+len(H.by)+3
C = H.hess_cov("casc", np.array(x))
print(f"LCDM chi2={c_l:.1f}\ncascade chi2={c:.1f}  dchi2={c-c_l:.1f}  dBIC={c-c_l+math.log(N):.1f}")
print(f"b = {x[3]:.4f} +- {math.sqrt(C[3,3]):.4f}   Om={x[0]:.4f} h={x[1]:.4f}")
for name,use in [("no CMB",("bao","sn","cc")),("CMB+BAO",("cmb","bao"))]:
    cl = H.best("lcdm",use=use)[0]; cc,xx = H.best("casc",use=use)
    print(f"{name}: dchi2={cc-cl:.1f} b={xx[3]:.4f}")
