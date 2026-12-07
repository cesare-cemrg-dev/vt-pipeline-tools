"""Find where a blood pool comes within r mm of the outside or the other blood pool (native labels)."""
import sys, numpy as np, SimpleITK as sitk
from scipy import ndimage as ndi
img=sitk.ReadImage(sys.argv[1]); a=sitk.GetArrayFromImage(img)  # z,y,x
sp=np.array(img.GetSpacing())[::-1]
LVBP,RVBP=1,3
targets={'LV_cavity':(a==LVBP),'RV_cavity':(a==RVBP)}
outside=(a==0)
for r in [float(x) for x in sys.argv[2:]] or [0.36,1.0]:
    print(f' r = {r} mm')
    for name,bp in targets.items():
        # distance from every voxel to this blood pool (mm)
        d=ndi.distance_transform_edt(~bp,sampling=sp)
        for oname,other in [('OUTSIDE',outside),('LV_cavity' if name=='RV_cavity' else 'RV_cavity', a==(LVBP if name=='RV_cavity' else RVBP))]:
            if name=='RV_cavity' and oname=='LV_cavity': continue
            hit=other&(d<=r)
            n=int(hit.sum())
            if not n: print(f'   {name:9s}-{oname:9s}: none'); continue
            lab,k=ndi.label(hit,structure=np.ones((3,3,3)))
            sizes=ndi.sum(hit,lab,range(1,k+1)); com=ndi.center_of_mass(hit,lab,range(1,k+1))
            sites=sorted(zip(sizes,com),reverse=True)
            desc='; '.join(f"{int(s)}vox @xyz~{np.round(np.array(c)[::-1]*sp[::-1],1)}" for s,c in sites[:4])
            print(f'   {name:9s}-{oname:9s}: {n} voxels in {k} sites  [{desc}{" ..." if k>4 else ""}]')
