"""Voxel-level topology of the wall (all labels except 0, LV_BP=1, RV_BP=3).
Expected for a clean biventricular wall: 1 piece, 2 enclosed cavities (LV, RV), 0 tunnels.
Also reports thin parts: wall voxels removed by an opening with a ball of diameter T."""
import sys, numpy as np, nrrd
from scipy import ndimage as ndi
from skimage.measure import euler_number
a,_=nrrd.read(sys.argv[1]); sp=0.25; T=float(sys.argv[2]) if len(sys.argv)>2 else 1.5
solid=~np.isin(a,[0,1,3])
# crop to bounding box + margin
idx=np.argwhere(solid); lo=np.maximum(idx.min(0)-3,0); hi=idx.max(0)+4
s=solid[lo[0]:hi[0],lo[1]:hi[1],lo[2]:hi[2]]
pieces=ndi.label(s,structure=np.ones((3,3,3)))[1]               # 26-connected solid
bg,nb=ndi.label(~s,structure=ndi.generate_binary_structure(3,1))  # 6-connected complement
outside_lab=bg[0,0,0]; voids=[i for i in range(1,nb+1) if i!=outside_lab]
sizes=ndi.sum(np.ones_like(bg),bg,voids) if voids else []
chi=euler_number(s,connectivity=3)
tunnels=pieces+len(voids)-chi
print(f'solid pieces={pieces}  enclosed cavities={len(voids)} (sizes in voxels: {sorted(map(int,sizes),reverse=True)[:6]})  Euler={chi}  tunnels={tunnels}')
# 6-connectivity pieces: if more than 26-connected pieces -> parts joined only by edges/corners
p6=ndi.label(s,structure=ndi.generate_binary_structure(3,1))[1]
print(f'pieces with face-only connectivity={p6} (more than {pieces} means corner/edge-only contacts)')
r=int(round(T/2/sp)); ball=np.sum(np.indices((2*r+1,)*3)-r)**0 if False else (np.sum((np.indices((2*r+1,)*3)-r)**2,0)<=r*r)
thin=s & ~ndi.binary_opening(s,structure=ball)
lab,k=ndi.label(thin,structure=np.ones((3,3,3)))
print(f'thin wall (< {T} mm): {int(thin.sum())} voxels in {k} patches; largest patches: {sorted(map(int,ndi.sum(thin,lab,range(1,k+1))),reverse=True)[:5] if k else []}')
ok=pieces==1 and len(voids)==2 and tunnels==0 and p6==pieces
print('RESULT: '+('clean' if ok else 'NOT CLEAN'))
sys.exit(0 if ok else 1)
