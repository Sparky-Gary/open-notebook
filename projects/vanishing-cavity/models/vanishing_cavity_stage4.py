"""Stage 4: exploratory discrete BCC spin model, zero-temperature energy
relaxation (not a pressure trajectory, finite-T equilibrium, DFT or MD).
Python 3 + NumPy/SciPy. J=1 units; separate site masks represent cavity
geometries; sites do not move, and atom count is not conserved between
geometries. A fixed radial outer layer imposes topological degree +1.
Nearest-neighbor Heisenberg exchange, local radial easy-axis anisotropy;
no dipolar energy, variable moment lengths, lattice elasticity, or pressure-
dependent exchange. Multiple initializations compare local minima only.
"""
import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial import ConvexHull

R=5.0 # conventional lattice cell units
LATTICE_NM=.2866
K_VALUES=(0.,.25)
CAVITIES=(2.,1.1,.9,.6,.45,.40,.1,0.)
SEEDS=('radial','twist','core-z','random')
rng=np.random.default_rng(20270101)

def unit(v):
    n=np.linalg.norm(v,axis=1)
    return v/np.maximum(n[:,None],1e-30)

def build(a,shift):
    coords=np.array([(i,j,k) for i in range(-12,13) for j in range(-12,13)
        for k in range(-12,13) if i%2==j%2==k%2])
    xyz=coords/2-np.asarray(shift)
    r=np.linalg.norm(xyz,axis=1)
    keep=(r<=R+1e-9)&(r>=a-1e-9)
    coords,xyz,r=coords[keep],xyz[keep],r[keep]
    radial=unit(xyz)
    pin=r>=R-1.
    lookup={tuple(c):i for i,c in enumerate(coords)}
    pairs=[]
    for i,c in enumerate(coords):
        for d in ((x,y,z) for x in (-1,1) for y in (-1,1) for z in (-1,1)):
            j=lookup.get(tuple(c+np.asarray(d)))
            if j is not None and j>i: pairs.append((i,j))
    i,j=np.asarray(pairs).T
    adj=csr_matrix((np.ones(2*len(i)),(np.r_[i,j],np.r_[j,i])),shape=(len(r),len(r)))
    groups=[np.flatnonzero((coords[:,0]%2==p)&~pin) for p in (0,1)]
    return xyz,r,radial,pin,adj,groups,i,j

def degree(xyz,spins,subset):
    ix=np.flatnonzero(subset)
    if len(ix)<4: return np.nan
    try: hull=ConvexHull(xyz[ix])
    except Exception: return np.nan
    if np.max(hull.equations[:,-1])>=-1e-8: return np.nan # origin not enclosed
    tr=ix[hull.simplices].copy()
    p,q,r=xyz[tr[:,0]],xyz[tr[:,1]],xyz[tr[:,2]]
    reverse=np.einsum('ij,ij->i',np.cross(q-p,r-p),p)<0
    tr[reverse]=tr[reverse][:,[0,2,1]]
    u,v,w=(spins[tr[:,k]] for k in range(3))
    det=np.einsum('ij,ij->i',u,np.cross(v,w))
    den=1+np.sum(u*v+v*w+w*u,axis=1)
    if np.any(np.hypot(det,den)<1e-9):return np.nan
    return np.sum(2*np.arctan2(det,den))/(4*np.pi)

def energy(s,radial,K,i,j):
    # excess energy over aligned bonds plus radial anisotropy minimum.
    # no radial anisotropy assigned at exact geometric center.
    mask=np.linalg.norm(radial,axis=1)>.5
    return np.sum(1-np.sum(s[i]*s[j],axis=1))+K*np.sum(1-np.sum(s[mask]*radial[mask],axis=1)**2)

def seed(kind,xyz,r,radial,pin):
    s=radial.copy()
    central=r<1e-10
    s[central]=[0,0,1]
    if kind=='twist':
        angle=1.83*np.clip((R-1-r)/(R-1),0,1)
        c,t=np.cos(angle),np.sin(angle)
        s[:,0]=c*radial[:,0]-t*radial[:,1]
        s[:,1]=t*radial[:,0]+c*radial[:,1]
        s[central]=[0,0,1]
    elif kind=='core-z':
        w=np.clip((R-1-r)/2.5,0,1)
        s=unit((1-w[:,None])*s+w[:,None]*np.array([0.,0.,1.]))
        s[np.linalg.norm(s,axis=1)<.5]=[1,0,0]
    elif kind=='random':
        s=unit(rng.normal(size=s.shape))
    # deterministic tiny asymmetry prevents exact stationary saddles.
    s=unit(s+1e-4*rng.normal(size=s.shape))
    s[pin]=radial[pin]
    return s

def relax(s,g,K):
    xyz,r,radial,pin,adj,groups,i,j=g
    last=energy(s,radial,K,i,j)
    for it in range(6000):
        change=0.
        for idx in groups:
            h=(adj@s)[idx]+2*K*np.sum(s[idx]*radial[idx],axis=1)[:,None]*radial[idx]
            good=np.linalg.norm(h,axis=1)>1e-14
            new=s[idx].copy()
            new[good]=unit(h[good])
            change=max(change,float(np.max(np.linalg.norm(new-s[idx],axis=1),initial=0)))
            s[idx]=new
        if it%50==0:
            e=energy(s,radial,K,i,j)
            assert e<=last+1e-8
            last=e
        if change<2e-7:break
    e=energy(s,radial,K,i,j)
    # torque residual, not an equilibrium guarantee
    h=adj@s+2*K*np.sum(s*radial,axis=1)[:,None]*radial
    torque=np.max(np.linalg.norm(np.cross(s[~pin],h[~pin]),axis=1),initial=0)
    return e,s,torque

def run():
    print(f'BCC lattice edge {LATTICE_NM} nm; outer R={R*LATTICE_NM:.4f} nm; K/J={K_VALUES}')
    print('site offset  cavity nm  atoms   K/J   best seed  E_rad-E_best/J   min bond dot   Q_inner   Q_outer   torque')
    for name,shift in [('site',(0,0,0)),('bond',(.25,.25,.25))]:
      for a in CAVITIES:
        g=build(a,shift)
        xyz,r,radial,pin,adj,groups,i,j=g
        for K in K_VALUES:
            initial=radial.copy();initial[r<1e-10]=[0,0,1]
            e0=energy(initial,radial,K,i,j)
            results=[(kind,*relax(seed(kind,xyz,r,radial,pin),g,K)) for kind in SEEDS]
            kind,e,s,torque=min(results,key=lambda z:z[1])
            assert e<=e0+1e-7
            qi=degree(xyz,s,r<=max(a+1,1.05)+1e-9)
            qo=degree(xyz,s,r>0)
            assert abs(qo-1)<1e-8
            dot=np.min(np.sum(s[i]*s[j],axis=1))
            print(f'{name:4} {a*LATTICE_NM:9.4f} {len(r):6d} {K:6.2f} {kind:8} {e0-e:14.6f} {dot:13.6f} {qi:9.4f} {qo:8.4f} {torque:10.2e}',flush=True)
if __name__=='__main__':run()
