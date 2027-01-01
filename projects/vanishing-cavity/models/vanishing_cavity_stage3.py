"""Stage 3: isothermal iron benchmark and ideal cavity collapse.
Requires Python 3, scipy. Two deliberately DECOUPLED models:
(1) hydrostatic third-order Birch-Murnaghan EOS on alpha-Fe branch;
(2) incompressible, rigid-perfectly-plastic, spherical shell, zero
internal pressure, fully yielded, no surface energy or buckling.
Model 2 is a quasistatic collapse-path estimate, NOT a calibrated
high-pressure atomistic model. Do not continue it physically after
a phase transition or below atomic spacing. No experimental advice.
Sources: EOS parameters from CMC 16(2), 175–194 (2010), table 1
(Jephcoat, Mao & Bell 1986); magnetic onset 13.5 GPa from ESRF
'simultaneous magnetic and structural study ...' (2004);
mechanics equilibrium and von Mises yield; compare Bower,
Applied Mechanics of Solids, sec 6.1 (internal pressure case).
"""
from math import sqrt, log, exp, expm1
from scipy.optimize import brentq

# GPa / angstrom / nm; temperature nominally 300 K.
B0, BP, A0 = 172.0, 5.0, 2.866
P_MAG_ONSET, P_MAG_END = 13.5, 15.7
RC = 20.0 # nm; uncompressed equivalent solid radius (stage 2)
YIELDS = (0.5, 1.0, 2.0) # assumed GPa, sensitivity only

def pressure(v):
    eta=v**(-1/3)
    return 1.5*B0*(eta**7-eta**5)*(1+0.75*(BP-4)*(eta**2-1))

def eos(p):
    v=brentq(lambda v:pressure(v)-p,0.5,1.0)
    return v, A0*v**(1/3), sqrt(3)/2*A0*v**(1/3)

def outer(a):
    return (RC**3+a**3)**(1/3)

def collapse(a,Y):
    # radial stress=-2Y log(r/a), hoop stress=radial stress-Y
    # mean compression = 2Y log(r/a)+2Y/3.
    P=2*Y*log(outer(a)/a)
    return P,P+2*Y/3

def onset_a(Y,Pcrit=P_MAG_ONSET):
    # max mean pressure is at outer wall; solve P+2Y/3=Pcrit.
    P=Pcrit-2*Y/3
    if P<=0: return float('inf')
    return RC/expm1(3*P/(2*Y))**(1/3)

def main():
    print('300 K hydrostatic bcc iron branch: GPa, V/V0, cell side A, nearest neighbor A')
    for p in (0,2,5,8,10,12,13.5):
        v,a,d=eos(p)
        assert abs(pressure(v)-p)<1e-7
        print(f'{p:5.1f}  {v:.6f}  {a:.6f}  {d:.6f}')
    print('Magnetic phase transition benchmark: onset 13.5 GPa; loss of XMCD by 15.7 GPa.')
    print('Separate ideal plastic shell: cavity nm, external/outer mean pressure GPa, for Y=0.5,1,2 GPa')
    for a in (20,10,5,3,2,1,.5,.3,.1,.01):
        vals=[collapse(a,Y) for Y in YIELDS]
        print(f'{a:7.3f} '+ ' '.join(f'{p:7.3f}/{q:7.3f}'+('*' if q>=P_MAG_ONSET else ' ') for p,q in vals))
    print('* Formal extrapolation where outer mean pressure exceeds benchmark. No phase or strength update.')
    print('First outer mean pressure reaches 13.5 GPa: cavity radius in nm (conditional only)')
    for Y in YIELDS:
        a=onset_a(Y)
        assert abs(collapse(a,Y)[1]-P_MAG_ONSET)<1e-7
        print(f'Y={Y:g}: a={a:.6g}; nearest wall mean pressure={2*Y/3:.4g} GPa')
    print('Atomic scale cutoff: bcc nearest-neighbor spacing ~0.24–0.25 nm. Continuum invalid below it.')
if __name__=='__main__':
    main()
