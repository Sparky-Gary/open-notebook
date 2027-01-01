"""Radially constrained spherical magnetic cavity, quasistatic toy model.
Requires numpy and scipy. Run: python sphere_cavity_model.py
All parameters illustrative, not calibrated to a specific magnet.
No mechanical pressure law, crystal anisotropy, thermal dynamics, or
nonradial magnetic states. Lengths below lattice spacing are formal.
"""
import numpy as np
from scipy.integrate import solve_bvp, simpson

A = 1e-11  # J/m, exchange stiffness
K = 1e7    # J/m^3, effective longitudinal energy coefficient
L = np.sqrt(A/K)  # m
CAVITIES = [20, 10, 5, 3, 2, 1, .5, .3, .1, .01, 0]  # units of L

def solve(a, far=40., tol=1e-7):
    """Dimensionless x=r/L. Minimize radial energy; free inner wall,
    fixed magnitude at distant outer boundary. At zero cavity, f~c*x."""
    xmin = a if a > 0 else 1e-6
    xmax = max(far, a+far/2)
    x = np.geomspace(xmin, xmax, 900)
    def ode(x, y):
        f, fp = y
        return np.vstack((fp, -2*fp/x + 2*f/x**2 - 2*f*(1-f*f)))
    def bc(ya, yb):
        return np.array([ya[1] if a > 0 else ya[1]-ya[0]/xmin,
                         yb[0]-1])
    f = x / np.sqrt(1+x*x)
    s = solve_bvp(ode, bc, x, np.vstack((f, (1+x*x)**-1.5)),
                  tol=tol, max_nodes=50000)
    if not s.success:
        raise RuntimeError(s.message)
    xx = np.geomspace(xmin, xmax, 15000)
    g, gp = s.sol(xx)
    # E-E_fixed, in units 4*pi*A*L; same shell geometry.
    delta = simpson(xx**2*gp**2 + 2*(g*g-1)
                   + xx**2*(1-g*g)**2, x=xx)
    if a == 0:
        delta -= 2*xmin  # omitted origin contribution to leading order
    return (float(s.sol(xmin)[0]) if a else 0.0), delta, s

def main():
    print(f'Length scale L = {L*1e9:.6g} nm; A={A:g} J/m, K={K:g} J/m^3')
    print('a (nm)      Mwall/Mref    energy improvement (eV)*   numerical check')
    for a in CAVITIES:
        f, de, _ = solve(a)
        f2, de2, _ = solve(a, far=80., tol=2e-8)
        assert abs(f-f2) < 2e-4
        assert de < 0
        print(f'{a*L*1e9:7.3f}      {f:9.6f}      {-de*4*np.pi*A*L/1.602176634e-19:12.6f}             {abs(f-f2):.2e}')
    print('* Relative to forced f=1 on same cavity; far-field truncation at 40L.')
    print('Zero cavity: central value, not a wall. No true monopole.')
if __name__ == '__main__':
    main()
