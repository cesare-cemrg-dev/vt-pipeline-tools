#!/usr/bin/env python3
"""Compare the size of VentriScar's LV ring (LGE) with CardioForm's (SAX cine).

    python ring_check.py LGE_SEG SAX_2D_SEG [--max 1.3]

For each LGE slice that lies within 4 mm of a cine slice (slice normals within
10 deg), take the largest connected piece of the LV myocardium in both
segmentations and its outer radius (95th percentile of the distance from its
centre). Print the median ratio VentriScar / CardioForm.

Exit 3 if the ratio is above --max (default 1.3); exit 0 otherwise, also when
no slice could be matched (printed as "not checked").

Labels: VentriScar LV myo + scar = 2, 3, 4; CardioForm SAX LV = 1 + 2 (pool and
wall together give the outer radius, whatever the label meaning).

Stanford 2026-12-15 (48 cases): median 1.02 (middle half 0.98-1.05), highest
normal case 1.15; 0331f 1.71 (VentriScar outlined something larger than the LV).
A different cardiac phase (LGE in mid diastole, cine frame 0) changes the LV
radius by a few mm, not by 30 %.
"""
import argparse
import sys

import numpy as np
import SimpleITK as sitk
from scipy import ndimage as nd


def outer_radius(mask: np.ndarray, spacing) -> float | None:
    lab, n = nd.label(mask)
    if n == 0:
        return None
    sizes = nd.sum(mask, lab, range(1, n + 1))
    yx = np.argwhere(lab == int(np.argmax(sizes)) + 1)
    if len(yx) < 20:
        return None
    d = (yx - yx.mean(0)) * [spacing[1], spacing[0]]
    return float(np.percentile(np.sqrt((d ** 2).sum(1)), 95))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("lge_seg")
    ap.add_argument("sax_seg")
    ap.add_argument("--max", type=float, default=1.3)
    a = ap.parse_args()

    li, ci = sitk.ReadImage(a.lge_seg), sitk.ReadImage(a.sax_seg)
    L, C = sitk.GetArrayFromImage(li), sitk.GetArrayFromImage(ci)
    n = np.array(ci.GetDirection()).reshape(3, 3)[:, 2]
    nl = np.array(li.GetDirection()).reshape(3, 3)[:, 2]
    angle = np.degrees(np.arccos(min(1.0, abs(float(n @ nl)))))
    cpos = np.array([np.dot(ci.TransformIndexToPhysicalPoint((0, 0, k)), n)
                     for k in range(C.shape[0])])
    ratios = []
    if angle <= 10:
        for k in range(L.shape[0]):
            rl = outer_radius(np.isin(L[k], [2, 3, 4]), li.GetSpacing())
            if rl is None:
                continue
            pos = np.dot(li.TransformIndexToPhysicalPoint((0, 0, k)), n)
            j = int(np.argmin(abs(cpos - pos)))
            if abs(cpos[j] - pos) > 4:
                continue
            rc = outer_radius(np.isin(C[j], [1, 2]), ci.GetSpacing())
            if rc:
                ratios.append(rl / rc)
    if not ratios:
        print(f"ring: not checked (no LGE slice matches a cine slice; angle {angle:.0f} deg)")
        return 0
    r = float(np.median(ratios))
    print(f"ring: VentriScar/CardioForm LV radius {r:.2f} ({len(ratios)} slices; limit {a.max})")
    return 3 if r > a.max else 0


if __name__ == "__main__":
    sys.exit(main())
