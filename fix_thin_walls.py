#!/usr/bin/env python3
"""Enforce a minimum wall thickness around the blood pools of a biventricular label map.

Labels (native refine scheme): 0 outside, 1 LV_BP, 2 LV_myo, 3 RV_BP, 103 RV_myo,
201-204 valve planes.

Repairs:
  * outside voxels closer than T mm to a blood pool -> label of the nearest wall voxel
    (wall grows outward, cavity volume kept);
  * blood-pool voxels closer than T/2 mm to the other blood pool -> LV_myo (septum);
  * fins (--fin F mm, 0 = off): wall or valve tissue thinner than F that is not
    held by a blood pool (e.g. the rim of RV wall at a valve ring) -> outside.
    The mesher (0.8 mm) cannot fill such a fin with a layer of tets, and the two
    sides then touch at one vertex (pinch). Found as: solid (all labels except
    outside, pools included) minus its opening with a ball of diameter F.
The NRRD header is copied unchanged (bivbuilder's frame step reads it).

Usage: fix_thin_walls.py IN.nrrd OUT.nrrd [--min-wall 1.5] [--spacing 0.25]
"""
import argparse

import nrrd
import numpy as np
from scipy import ndimage as ndi

OUT, LV_BP, LV_MYO, RV_BP = 0, 1, 2, 3


def edt(mask, sp, **kw):
    return ndi.distance_transform_edt(mask, sampling=sp, **kw)


def violations(a, sp, t):
    dlv, drv = edt(a != LV_BP, sp), edt(a != RV_BP, sp)
    out = a == OUT
    return {"LV-outside": int((out & (dlv < t)).sum()),
            "RV-outside": int((out & (drv < t)).sum()),
            "LV-RV": int(((a == RV_BP) & (dlv < t)).sum())}


def fix(a, sp, t):
    a = a.copy()
    changes = {}
    # septum / LV-RV contact: carve the LV side by T/2, then re-measure and carve
    # the RV side until the gap is T. Both become LV_myo.
    drv = edt(a != RV_BP, sp)
    lv_side = (a == LV_BP) & (drv < t / 2)
    a[lv_side] = LV_MYO
    dlv = edt(a != LV_BP, sp)
    rv_side = (a == RV_BP) & (dlv < t)
    a[rv_side] = LV_MYO
    changes["LV_BP -> LV_myo (septum)"] = int(lv_side.sum())
    changes["RV_BP -> LV_myo (septum)"] = int(rv_side.sum())
    # blood pool too close to outside: grow the nearest wall outward
    dbp = np.minimum(edt(a != LV_BP, sp), edt(a != RV_BP, sp))
    grow = (a == OUT) & (dbp < t)
    wall = ~np.isin(a, [OUT, LV_BP, RV_BP])
    _, idx = edt(~wall, sp, return_indices=True)
    new = a[tuple(i[grow] for i in idx)]
    a[grow] = new
    for lab, n in zip(*np.unique(new, return_counts=True)):
        changes[f"outside -> {int(lab)}"] = int(n)
    return a, changes


def close_slits(a, sp, t):
    """Fill background slits narrower than T (wall surfaces closer than T across
    the outside) with the nearest wall label: morphological closing of the wall
    with a ball of diameter T, applied to background voxels only."""
    a = a.copy()
    wall = ~np.isin(a, [OUT, LV_BP, RV_BP])
    r = max(1, int(round(t / 2 / sp[0])))
    ball = np.sum((np.indices((2 * r + 1,) * 3) - r) ** 2, 0) <= r * r
    pad = r + 2
    w = np.pad(wall, pad)
    closed = ndi.binary_closing(w, ball)[pad:-pad, pad:-pad, pad:-pad]
    slit = closed & (a == OUT)
    if slit.any():
        _, idx = edt(~wall, sp, return_indices=True)
        a[slit] = a[tuple(i[slit] for i in idx)]
    return a, {"background slits filled": int(slit.sum())}


def remove_fins(a, sp, fin):
    """Wall/valve voxels in parts of the solid thinner than `fin` mm -> outside."""
    a = a.copy()
    solid = a != OUT
    r = max(1, int(round(fin / 2 / sp[0])))
    ball = np.sum((np.indices((2 * r + 1,) * 3) - r) ** 2, 0) <= r * r
    pad = r + 2
    opened = ndi.binary_opening(np.pad(solid, pad), ball)[pad:-pad, pad:-pad, pad:-pad]
    fins = solid & ~opened & ~np.isin(a, [LV_BP, RV_BP])
    # keep a fin when removing it changes the topology of the wall (opens a tunnel,
    # e.g. a thin membrane closing a loop, 032a7; or splits a piece off): the Euler
    # number of the wall in a box around the fin must not change
    from skimage.measure import euler_number
    wall = ~np.isin(a, [OUT, LV_BP, RV_BP])
    lab, n = ndi.label(fins, np.ones((3, 3, 3), bool))
    kept = 0
    for i, sl in enumerate(ndi.find_objects(lab), start=1):
        box = tuple(slice(max(s.start - 2, 0), s.stop + 2) for s in sl)
        w = np.pad(wall[box], 1)
        f = np.pad(lab[box] == i, 1)
        if euler_number(w, connectivity=3) != euler_number(w & ~f, connectivity=3):
            fins[box] &= lab[box] != i
            kept += 1
    labs, cnt = np.unique(a[fins], return_counts=True)
    a[fins] = OUT
    out = {f"fin voxels {int(l)} -> outside": int(c) for l, c in zip(labs, cnt)}
    out["fin pieces kept (topology)"] = kept
    out["fin pieces removed"] = n - kept
    return a, out


def clean_specks_and_bubbles(a, sp, min_pool=1.0):
    """Keep only the largest face-connected wall piece (drops islands and specks
    joined by an edge/corner only); fill blood-pool islands and enclosed
    background bubbles with the nearest wall label."""
    a = a.copy()
    face = ndi.generate_binary_structure(3, 1)
    wall = ~np.isin(a, [OUT, LV_BP, RV_BP])
    lab, n = ndi.label(wall, face)
    dropped = 0
    if n > 1:
        sizes = ndi.sum(wall, lab, range(1, n + 1))
        keep = 1 + int(np.argmax(sizes))
        drop = wall & (lab != keep)
        dropped = int(drop.sum())
        a[drop] = OUT
    # blood-pool slivers: parts of a pool thinner than min_pool (e.g. the 1-voxel
    # tip of the RV wedge at the septal insertion, 032a4) break into pieces
    # joined by edges, which gives handles and pinch vertices. Opening each pool
    # with a ball of diameter min_pool removes them; they become wall.
    slivers = np.zeros(a.shape, bool)
    if min_pool > 0:
        r = max(1, int(round(min_pool / 2 / sp[0])))
        ball = np.sum((np.indices((2 * r + 1,) * 3) - r) ** 2, 0) <= r * r
        for bp in (LV_BP, RV_BP):
            m = a == bp
            slivers |= m & ~ndi.binary_opening(m, ball)
        if slivers.any():
            wall = ~np.isin(a, [OUT, LV_BP, RV_BP])
            _, idx = edt(~wall, sp, return_indices=True)
            a[slivers] = a[tuple(i[slivers] for i in idx)]
    # blood-pool islands: keep the largest face-connected piece of each pool,
    # fill the rest (single voxels trapped in the wall, e.g. 032a4) with wall
    islands = np.zeros(a.shape, bool)
    for bp in (LV_BP, RV_BP):
        lab, n = ndi.label(a == bp, face)
        if n > 1:
            sizes = ndi.sum(np.ones(a.shape), lab, range(1, n + 1))
            islands |= (lab > 0) & (lab != 1 + int(np.argmax(sizes)))
    if islands.any():
        wall = ~np.isin(a, [OUT, LV_BP, RV_BP])
        _, idx = edt(~wall, sp, return_indices=True)
        a[islands] = a[tuple(i[islands] for i in idx)]
    bg = a == OUT
    lab, n = ndi.label(bg, face)
    # background touching the volume border is the real outside
    border = np.unique(np.concatenate([lab[0].ravel(), lab[-1].ravel(), lab[:, 0].ravel(),
                                       lab[:, -1].ravel(), lab[:, :, 0].ravel(), lab[:, :, -1].ravel()]))
    bubble = bg & ~np.isin(lab, border)
    filled = int(bubble.sum())
    if filled:
        wall = ~np.isin(a, [OUT, LV_BP, RV_BP])
        _, idx = edt(~wall, sp, return_indices=True)
        a[bubble] = a[tuple(i[bubble] for i in idx)]
    return a, {"wall specks removed": dropped, "blood-pool slivers": int(slivers.sum()),
                "blood-pool islands filled": int(islands.sum()),
                "bubbles filled": filled}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inp")
    ap.add_argument("out")
    ap.add_argument("--min-wall", type=float, default=1.5, help="T, mm")
    ap.add_argument("--spacing", type=float, default=None,
                    help="voxel size in mm (segsmooth NRRDs carry no usable spacing)")
    ap.add_argument("--min-pool", type=float, default=1.0,
                    help="blood-pool parts thinner than this (mm) become wall; 0 = off")
    ap.add_argument("--fin", type=float, default=0.0,
                    help="remove wall/valve fins thinner than this (mm) not held by a pool; 0 = off")
    ap.add_argument("--max-iter", type=int, default=3)
    a_ = ap.parse_args()

    data, hdr = nrrd.read(a_.inp)
    sp = (a_.spacing,) * 3 if a_.spacing else tuple(np.abs(np.diag(hdr["space directions"])))
    t = a_.min_wall
    print(f"{a_.inp}\n  shape {data.shape}, spacing {sp} mm, min wall {t} mm")
    print("  before:", violations(data, sp, t))
    a = data
    for it in range(a_.max_iter):
        a, ch = fix(a, sp, t)
        v = violations(a, sp, t)
        print(f"  pass {it + 1}: changed {ch}\n          after: {v}")
        if not any(v.values()):
            break
    a, ch = close_slits(a, sp, t)
    print(f"  slits: {ch}")
    if a_.fin > 0:
        a, ch = remove_fins(a, sp, a_.fin)
        print(f"  fins: {ch}")
    a, ch = clean_specks_and_bubbles(a, sp, a_.min_pool)
    print(f"  cleanup: {ch}\n          after: {violations(a, sp, t)}")
    a = a.astype(data.dtype)
    nrrd.write(a_.out, a, header=hdr)
    print(f"  total voxels changed: {int((a != data).sum())} "
          f"({(a != data).sum() * np.prod(sp):.0f} mm^3)  -> {a_.out}")


if __name__ == "__main__":
    main()
