#!/usr/bin/env python3
"""Close the wall around the blood pools in the refined segmentation, before smoothing.

CardioForm's segmentation (1.28 mm voxels) can leave a blood pool touching the
background (a hole in a thin wall, often the RV free wall at the base), split a
pool into pieces, or leave loose wall pieces. Smoothing and fix_thin_walls cannot
repair many of these, and the walls step then stops with tunnels.

Repair, in order:
  1. pools: keep the largest face-connected piece of LV_BP (1) and RV_BP (3);
     smaller pieces become the wall of that pool (2 or 103)
  2. shell: every background voxel closer than --shell mm to a pool becomes the
     wall of that pool (LV -> 2, RV -> 103); so no pool touches the background
     and every wall is at least --shell mm thick
  3. pieces: keep the largest solid piece (all labels except 0); drop the rest
  4. bubbles: background enclosed in the solid becomes wall (2)
  5. tunnels through the whole heart (--tunnels):
       cut  remove the thinnest tissue next to the channel, then re-shell
       cap  fill the channel with wall
       auto (default) cap if most of the channel (>= --cap-outside %) lies
            outside the SAX stack (no image there: the shape there comes from
            CardioForm's prior, so cutting would remove invented tissue for
            nothing); cut otherwise. Without --sax, auto = cut.
Trade-off: where the wall was thinner than --shell (or missing), its thickness
now comes from this rule, not from the image.

--sax SAX.nii.gz also reports the share of the heart outside the SAX stack and
prints "WARNING base reconstructed ..." when it is >= --warn-outside %.

Usage: shell_repair.py IN.nii.gz OUT.nii.gz [--shell 2.5] [--tunnels auto|cut|cap|off]
                       [--sax SAX.nii.gz] [--warn-outside 3] [--cap-outside 50] [--report-only]
Labels: 0 background, 1 LV_BP, 2 LV wall, 3 RV_BP, 103 RV wall, 201-204 valves.
"""
import argparse
import sys

import nibabel as nb
import numpy as np
from scipy import ndimage as ndi
from skimage.measure import euler_number

LV_BP, LV_W, RV_BP, RV_W = 1, 2, 3, 103
FACE = ndi.generate_binary_structure(3, 1)
FULL = np.ones((3, 3, 3), bool)


def tunnels_of(s):
    pieces = ndi.label(s, FULL)[1]
    voids = ndi.label(np.pad(~s, 1), FACE)[1] - 1
    return pieces + voids - euler_number(s, connectivity=3)


def shell(arr, sp, mm):
    bg = arr == 0
    d_lv, d_rv = (ndi.distance_transform_edt(arr != p, sampling=sp) for p in (LV_BP, RV_BP))
    add_lv = bg & (d_lv < mm) & (d_lv <= d_rv)
    add_rv = bg & (d_rv < mm) & (d_rv < d_lv)
    arr[add_lv], arr[add_rv] = LV_W, RV_W
    return int(add_lv.sum()), int(add_rv.sum())


def keep_largest(arr):
    lab, k = ndi.label(arr > 0, FULL)
    if k <= 1:
        return 0
    sizes = ndi.sum(np.ones_like(lab), lab, range(1, k + 1))
    drop = (lab > 0) & (lab != 1 + int(np.argmax(sizes)))
    arr[drop] = 0
    return int(drop.sum())


def closing_fill(heart, max_vox):
    """Background added by the smallest closing (face-connected structure grown
    up to max_vox) that removes all tunnels of `heart`; and that radius."""
    for rv in range(1, max_vox + 1):
        pad = rv + 1
        c = ndi.binary_closing(np.pad(heart, pad), FACE, iterations=rv)[pad:-pad, pad:-pad, pad:-pad]
        if tunnels_of(c) == 0:
            break
    return c & ~heart, rv, tunnels_of(c) == 0


def sax_coverage(sax_path, ref):
    """Boolean array on the grid of `ref` (nibabel image): inside the SAX stack
    (each slice covers +- half its thickness)."""
    import SimpleITK as sitk
    im = sitk.ReadImage(str(sax_path))
    if im.GetDimension() == 4:
        im = im[:, :, :, 0]
    one = sitk.Image(im.GetSize(), sitk.sitkUInt8) + 1
    one.CopyInformation(im)
    grid = sitk.ReadImage(ref)
    cov = sitk.GetArrayFromImage(sitk.Resample(one, grid, sitk.Transform(), sitk.sitkNearestNeighbor, 0)) > 0
    return np.transpose(cov, (2, 1, 0))   # SimpleITK z,y,x -> nibabel x,y,z


def topology(a):
    s = ~np.isin(a, [0, LV_BP, RV_BP])
    pieces = ndi.label(s, FULL)[1]
    bg, n = ndi.label(~s, FACE)
    voids = n - 1 if bg[0, 0, 0] else n
    tunnels = pieces + voids - euler_number(s, connectivity=3)
    leak = {p: int((ndi.binary_dilation(a == p, FACE) & (a == 0)).sum()) for p in (LV_BP, RV_BP)}
    return f"solid pieces={pieces} cavities={voids} tunnels={tunnels} " \
           f"pool voxels touching background: LV {leak[LV_BP]}, RV {leak[RV_BP]}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inp")
    ap.add_argument("out")
    ap.add_argument("--shell", type=float, default=2.5, help="minimum wall around each pool, mm (default 2.5)")
    ap.add_argument("--close", type=float, default=2.5,
                    help="closing radius for each pool, mm (default 2.5; 0 = off)")
    ap.add_argument("--cap", type=float, default=15.0,
                    help="largest radius (mm) tried to cap or cut tunnels through the whole heart "
                         "(default 15)")
    ap.add_argument("--tunnels", choices=["auto", "cut", "cap", "off"], default="auto",
                    help="how to remove tunnels through the whole heart (default auto)")
    ap.add_argument("--sax", help="cine SAX image: measure the heart outside the stack")
    ap.add_argument("--warn-outside", type=float, default=3.0,
                    help="warn when this %% of the heart is outside the SAX stack (default 3)")
    ap.add_argument("--cap-outside", type=float, default=50.0,
                    help="auto: cap when this %% of the channel is outside the SAX stack (default 50)")
    ap.add_argument("--report-only", action="store_true")
    a = ap.parse_args()

    img = nb.load(a.inp)
    arr = np.asarray(img.dataobj).astype(np.int32)
    sp = np.array(img.header.get_zooms()[:3], float)
    print("before:", topology(arr))
    cov = None
    if a.sax:
        cov = sax_coverage(a.sax, a.inp)
        out_pct = 100 * (arr > 0)[~cov].sum() / max((arr > 0).sum(), 1)
        print(f"outside SAX stack: {out_pct:.1f}% of the heart")
        if out_pct >= a.warn_outside:
            print(f"WARNING base reconstructed: {out_pct:.0f}% of the heart is outside the SAX stack "
                  "(no image; shape from CardioForm's prior)")
    if a.report_only:
        return
    n = {}

    # 1. one piece per pool
    for pool, wall in ((LV_BP, LV_W), (RV_BP, RV_W)):
        lab, k = ndi.label(arr == pool, FACE)
        if k > 1:
            sizes = ndi.sum(np.ones_like(lab), lab, range(1, k + 1))
            keep = 1 + int(np.argmax(sizes))
            extra = (lab > 0) & (lab != keep)
            arr[extra] = wall
            n[f"pool {pool} pieces to wall"] = int(extra.sum())

    # 1b. close each pool: thin wall strands inside the cavity (trabeculae, bands)
    #     become blood pool; only that chamber's own wall can change
    if a.close > 0:
        r = np.maximum(np.round(a.close / sp).astype(int), 1)
        ball = (sum(((np.indices(2 * r + 1)[i] - r[i]) / r[i]) ** 2 for i in range(3)) <= 1)
        for pool, wall in ((LV_BP, LV_W), (RV_BP, RV_W)):
            m = arr == pool
            pad = r.max() + 1
            c = ndi.binary_closing(np.pad(m, pad), ball)[pad:-pad, pad:-pad, pad:-pad]
            grow = c & ~m & (arr == wall)
            arr[grow] = pool
            n[f"pool {pool} closing: wall to pool"] = int(grow.sum())

    # 2. shell: background near a pool becomes that pool's wall (nearest pool wins)
    n["shell voxels added (LV, RV wall)"] = shell(arr, sp, a.shell)

    # 3. largest solid piece (pools count as part of it)
    n["loose solid voxels removed"] = keep_largest(arr)

    # 4. enclosed background
    bgl, k = ndi.label(arr == 0, FACE)
    outside = set(np.unique(np.concatenate([bgl[0].ravel(), bgl[-1].ravel(), bgl[:, 0].ravel(),
                                            bgl[:, -1].ravel(), bgl[:, :, 0].ravel(), bgl[:, :, -1].ravel()])))
    enclosed = (bgl > 0) & ~np.isin(bgl, list(outside))
    arr[enclosed] = LV_W
    n["enclosed background filled"] = int(enclosed.sum())

    # 5. tunnels through the whole heart (usually at the base, where the atria and
    #    great vessels were removed, or at the RV insertion grooves)
    #    cap: fill the channel with wall (adds tissue where the image has fat/atria)
    #    cut: remove the thinnest tissue next to the channel, so the channel becomes
    #         an open notch; the pools are then re-shelled (removes a little tissue)
    heart = arr > 0
    if a.tunnels != "off" and tunnels_of(heart):
        vox = lambda m: f"{int(m.sum())} vox ({m.sum() * sp.prod() / 1000:.1f} ml)"
        C, rc, ok = closing_fill(heart, int(np.ceil(a.cap / sp.min())))
        mode = a.tunnels
        if mode == "auto":
            ch_out = 100 * C[~cov].sum() / max(C.sum(), 1) if cov is not None else 0.0
            mode = "cap" if cov is not None and ch_out >= a.cap_outside else "cut"
            print(f"tunnels: auto -> {mode} ({ch_out:.0f}% of the channel outside the SAX stack)")
        if mode == "cap":
            d_lv, d_rv = (ndi.distance_transform_edt(arr != p, sampling=sp) for p in (LV_BP, RV_BP))
            arr[C & (d_lv <= d_rv)] = LV_W
            arr[C & (d_rv < d_lv)] = RV_W
            n[f"cap (closing {rc} vox)"] = vox(C) + ("" if ok else ", NOT all tunnels closed")
        else:
            done = False
            for rv in range(1, int(np.ceil(a.cap / sp.min())) + 1):
                pad = rv + 1
                # rv iterations with FACE = one pass with the radius-rv diamond (iterate_structure(FACE, rv)),
                # same result, much faster
                o = ndi.binary_opening(np.pad(heart, pad), FACE, iterations=rv)[pad:-pad, pad:-pad, pad:-pad]
                cut = heart & ~o & ndi.binary_dilation(C, FACE, iterations=rv + 2)
                trial = arr.copy()
                trial[cut] = 0
                shell(trial, sp, a.shell)
                keep_largest(trial)
                if tunnels_of(trial > 0) == 0:
                    done = True
                    break
            lost = (arr > 0) & (trial == 0)
            kinds = {nm: lost & np.isin(arr, L) for nm, L in
                     (("pool", [LV_BP, RV_BP]), ("wall", [LV_W, RV_W]), ("valve", [201, 202, 203, 204]))}
            gained = (arr == 0) & (trial > 0)
            arr[:] = trial
            n[f"cut (opening {rv} vox)"] = "removed " + ", ".join(f"{k} {vox(m)}" for k, m in kinds.items()) \
                + f"; re-shell added {vox(gained)}" + ("" if done else ", NOT all tunnels removed")

    print("repair:", ", ".join(f"{k} {v}" for k, v in n.items()))
    print("after: ", topology(arr))
    out = nb.Nifti1Image(arr.astype(np.asarray(img.dataobj).dtype), img.affine, img.header)
    nb.save(out, a.out)
    print("wrote", a.out)


if __name__ == "__main__":
    sys.exit(main())
