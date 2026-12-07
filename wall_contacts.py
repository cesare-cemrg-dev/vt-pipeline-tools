"""Heart mesh (native tags): classify the myocardium+valve boundary by what lies across it
(LV_BP, RV_BP, OUTSIDE). Vertices/edges shared by two classes = zero-thickness wall points."""
import sys, numpy as np
from pathlib import Path
base=Path(sys.argv[1]); out=sys.argv[2] if len(sys.argv)>2 else None
pts=np.loadtxt(base.with_suffix('.pts'),skiprows=1)
el=np.loadtxt(base.with_suffix('.elem'),skiprows=1,usecols=(1,2,3,4,5),dtype=np.int64)
tets,tag=el[:,:4],el[:,4]
solid=~np.isin(tag,[1,3])
idx=np.array([[0,1,2],[0,1,3],[0,2,3],[1,2,3]])
f=np.sort(tets[:,idx].reshape(-1,3),1); own=np.repeat(np.arange(len(tets)),4)
o=np.lexsort(f.T[::-1]); f,own=f[o],own[o]
same=np.all(f[1:]==f[:-1],1); ia=np.where(same)[0]
inter=np.zeros(len(f),bool); inter[ia]=True; inter[ia+1]=True
cls={}  # face -> class of the non-solid side
for i in ia:
    a,b=own[i],own[i+1]
    if solid[a]!=solid[b]:
        cls[tuple(f[i])]= tag[b] if solid[a] else tag[a]
for i in np.where(~inter)[0]:
    if solid[own[i]]: cls[tuple(f[i])]=0
name={0:'OUTSIDE',1:'LV_cavity',3:'RV_cavity'}
vcls={}
for fc,c in cls.items():
    for v in fc: vcls.setdefault(v,set()).add(c)
shared=[v for v,s in vcls.items() if len(s)>1]
scale=1e-3 if np.abs(pts).max()>5000 else 1
print(f'  boundary faces: '+', '.join(f"{name[c]}={sum(1 for x in cls.values() if x==c)}" for c in (0,1,3)))
from collections import Counter
print(f'  vertices shared by two sides (zero-thickness wall): {len(shared)}', dict(Counter('+'.join(name[c] for c in sorted(vcls[v])) for v in shared)))
if shared:
    P=pts[shared]*scale
    keys,inv=np.unique(np.floor(P/10).astype(int),axis=0,return_inverse=True)
    for k in range(len(keys)):
        sel=np.array(shared)[inv.ravel()==k]
        print(f'    site ~{np.round(P[inv.ravel()==k].mean(0),1)} mm (mesh frame): {len(sel)} vertices, tags of touching tets {sorted(set(tag[np.isin(tets,sel).any(1)]))}')
    if out:
        import pyvista as pv; pv.PolyData(P).save(out)
