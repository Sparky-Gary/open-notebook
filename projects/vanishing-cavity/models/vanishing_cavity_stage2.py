"""Stage 2: collective orientation relaxation of a spherical magnetic shell.
Run with Python 3, numpy, scipy. This is a restricted variational model:
f(r) relaxed first on radial branch, then held fixed as every spin is
rotated about an arbitrary axis, first collectively and then by a radius-dependent angle with a pinned outer surface. No
pressure-dependent parameters or atomistic dynamics.
Lengths are scaled by L=sqrt(A/K_L), energies by 4*pi*A*L.
"""
import numpy as np
from scipy.integrate import solve_bvp
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve, eigsh
from scipy.optimize import brentq

A, KL, MS, MU0 = 1e-11, 1e7, 1e6, 4*np.pi*1e-7
L = np.sqrt(A/KL)
D = MU0*MS**2/(2*KL)
R_FINAL = 20.0 # units of L, fixed magnetic material volume
CAVITIES = (20,10,5,3,2,1,.5,.3,.1,.01,0)
RATIOS = (0,.5,.9,1.1)

def radial(a,R):
    lo=max(a,1e-6)
    x=np.geomspace(lo,R,600)
    def ode(x,y):
        f,fp=y
        return np.vstack((fp,-2*fp/x+2*f/x**2-2*f*(1-f*f)))
    def bc(ya,yb):
        return np.array((ya[1] if a else ya[1]-ya[0]/lo,yb[0]-1))
    f=x/np.sqrt(1+x*x)
    s=solve_bvp(ode,bc,x,np.vstack((f,(1+x*x)**-1.5)),
                tol=1e-7,max_nodes=30000)
    if not s.success: raise RuntimeError(s.message)
    # Landau core regularity at x=0.
    def profile(x):
        return s.sol(np.maximum(x,lo))[0]*np.minimum(1,x/lo)
    profile.derivative=lambda x:s.sol(np.maximum(x,lo))[1]
    return profile

def coefficients(a,R,f,N=1200):
    """Compute V=integral x² f² and quadrupolar stray-field coefficient J.
    For u=1-cos(gamma), M_r,l2=(2/3)u*f, M_theta,l2=(1/3)u*f*dP2/dtheta.
    Solve scalar potential l=2 by linear FEM, with analytic interior/
    exterior vacuum continuation (Robin energy terms 2a and 3R).
    Assemble weak form S phi=b with b=integral M dot grad(test).
    """
    x=np.linspace(a,R,N+1)
    h=np.diff(x)
    t=np.array([.5-.5/np.sqrt(3),.5+.5/np.sqrt(3)])
    z=x[:-1,None]+h[:,None]*t
    w=h[:,None]/2
    zz=z*z
    q=f(z.flatten()).reshape(z.shape)
    v=np.sum(w*zz*q*q)
    n0,n1=1-t,t
    # S=int (x² phi' test' + 6 phi test)
    ed=np.sum(w*zz,axis=1)/h**2
    s00=ed+np.sum(w*6*n0*n0,axis=1)
    s11=ed+np.sum(w*6*n1*n1,axis=1)
    s01=-ed+np.sum(w*6*n0*n1,axis=1)
    main=np.r_[s00,0]+np.r_[0,s11]
    main[0]+=2*a; main[-1]+=3*R
    S=diags([s01,main,s01],[-1,0,1],format='csc')
    # b=integral (x²*(2/3)f*test' + 6*x*(1/3)f*test)
    base=np.sum(w*zz*(2/3)*q,axis=1)/h
    b0=-base+np.sum(w*2*z*q*n0,axis=1)
    b1=base+np.sum(w*2*z*q*n1,axis=1)
    b=np.r_[b0,0]+np.r_[0,b1]
    phi=spsolve(S,b)
    return v,float(b@phi)

def minimum(V,J,ratio):
    # relative energy per V: p*u+q*u², u in [0,2]
    p=(4/3)*D*(ratio-1)
    q=D*(4/9+J/(5*V)-(8/15)*ratio)
    us=[0.,2.]
    if q>0: us.append(float(np.clip(-p/(2*q),0,2)))
    u=min(us,key=lambda u:p*u+q*u*u)
    angle=np.degrees(np.arccos(1-u))
    # return relative energy density in units of baseline radial demag
    return angle,(p*u+q*u*u)/D

def pinned(a,R,f,ratio):
    """Allow a radius-dependent helicity, pin gamma(R)=0; free inner
    boundary. The l=2 magnetostatic identity is J/V=4/9 for any radial
    profile; equivalently a Fourier-space longitudinal projection gives
    local angular factor g=(3+4*cos(gamma)+8*cos(gamma)^2)/15.
    Solve Euler equation, try multiple nonzero seeds, compare to radial.
    """
    lo=max(a,1e-5)
    x=np.geomspace(lo,R,600)
    def g(b):
        c=np.cos(b)
        return (3+4*c+8*c*c)/15
    def dg(b):
        return -(4+16*np.cos(b))*np.sin(b)/15
    def ode(x,y):
        b,bp=y
        return np.vstack((bp,-(2/x+2*f.derivative(x)/f(x))*bp
                          +(3/4)*D*(1-ratio)*dg(b)))
    def bc(ya,yb): return np.array([ya[1],yb[0]])
    best=(0.,0.)
    xx=np.geomspace(lo,R,3000)
    w=xx**2*f(xx)**2
    for scale in (0.5,1.,1.6):
        guess=scale*np.arccos(-.25)*np.cos(np.pi*(x-lo)/(2*(R-lo)))
        gp=-scale*np.arccos(-.25)*np.pi/(2*(R-lo))*np.sin(np.pi*(x-lo)/(2*(R-lo)))
        sol=solve_bvp(ode,bc,x,np.vstack((guess,gp)),tol=2e-7,max_nodes=15000)
        if not sol.success: continue
        b,bp=sol.sol(xx)
        energy=np.trapezoid(w*((2/3)*bp*bp+D*(1-ratio)*(g(b)-1)),x=xx)
        frac=energy/(D*np.trapezoid(w,x=xx))
        if frac<best[1]-1e-9:
            best=(float(abs(np.degrees(b[0]))),float(frac))
    return best

def radial_stability(a,N=700):
    """Small-angle quadratic form, pinned outer surface. Return minimum
    eigenvalue of -1/w (w beta')', w=x²f², free inner wall.
    Radial instability occurs when lambda_min < D*(1-ratio).
    """
    R=(R_FINAL**3+a**3)**(1/3)
    f=radial(a,R)
    x=np.linspace(a,R,N+1)
    h=np.diff(x)
    t=np.array([.5-.5/np.sqrt(3),.5+.5/np.sqrt(3)])
    z=x[:-1,None]+h[:,None]*t
    w=h[:,None]/2*z*z*f(z.ravel()).reshape(z.shape)**2
    st=np.sum(w,axis=1)/h**2
    n0,n1=1-t,t
    d0=np.sum(w*n0*n0,axis=1)
    d1=np.sum(w*n1*n1,axis=1)
    off=np.sum(w*n0*n1,axis=1)
    main=np.r_[st,0]+np.r_[0,st]
    mass=np.r_[d0,0]+np.r_[0,d1]
    S=diags([-st[:-1],main[:-1],-st[:-1]],[-1,0,1],format='csc')
    M=diags([off[:-1],mass[:-1],off[:-1]],[-1,0,1],format='csc')
    val=eigsh(S,k=1,M=M,sigma=0,which='LM',return_eigenvectors=False)[0]
    return float(val)

def transitions():
    print('Pinned radial linear instability thresholds, cavity radius (nm):')
    for k in RATIOS:
        target=D*(1-k)
        if radial_stability(0)>=target:
            print(f'ratio={k:g}: no loss of linear stability at closure')
        elif radial_stability(20)<target:
            print(f'ratio={k:g}: already unstable at a=20 nm')
        else:
            root=brentq(lambda a:radial_stability(a)-target,0,20,xtol=1e-5)
            root2=brentq(lambda a:radial_stability(a,1400)-target,0,20,xtol=1e-5)
            assert abs(root-root2)<.01
            print(f'ratio={k:g}: {root2:.4f} nm')

def main():
    v,j=coefficients(0,R_FINAL,lambda x:np.ones_like(x))
    ref,_=minimum(v,j,0)
    assert abs(ref-np.degrees(np.arccos(-.25)))<.02,(ref,j/v)
    print('Validation: uniformly magnetized-magnitude full hedgehog, free rotation optimum',round(ref,5),'deg (analytic 104.4775)')
    print(f'L={L*1e9:g} nm; fixed-volume closure radius={R_FINAL*L*1e9:g} nm, Ms={MS:g} A/m')
    print(f'Demagnetizing density={D*KL:g} J/m^3; anisotropy ratios K_r / demag = {RATIOS}')
    print('Cavity nm  Outer nm  Mwall/Mref  J/V      angles at four anisotropy ratios (deg)   fraction energy reduction free')
    for a in CAVITIES:
        R=(R_FINAL**3+a**3)**(1/3)
        f=radial(a,R)
        v,j=coefficients(a,R,f)
        v2,j2=coefficients(a,R,f,2400)
        assert abs(j/v-j2/v2)<2e-5
        results=[minimum(v2,j2,k) for k in RATIOS]
        print(f'{a:8.3f} {R:9.4f} {f(np.array([a]))[0]:10.5f} {j2/v2:8.5f}    '+ ' '.join(f'{x[0]:7.2f}' for x in results)+f'   {-results[0][1]:.5f}')
    print('Pinned outer surface: variable helicity; angle at inner wall (deg), energy reduction normalized to radial demag')
    for a in CAVITIES:
        R=(R_FINAL**3+a**3)**(1/3)
        f=radial(a,R)
        results=[pinned(a,R,f,k) for k in RATIOS]
        print(f'{a:8.3f} '+ ' '.join(f'{z[0]:7.2f}/{-z[1]:.4f}' for z in results))
    print('At a=0, angle is the limiting core orientation, not the angle of a nonzero central moment.')
    transitions()
    print('No claim of equilibrium outside this restricted orientation family.')
if __name__=='__main__': main()
