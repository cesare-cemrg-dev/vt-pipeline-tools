#!/usr/bin/env python3
"""Is the LGE stack upside-down (flip_lge)?

The refined anatomy segmentation (built from the cine, already in the right
apex-base order) is resampled onto each LGE slice, once for the LGE as-is and
once for the LGE with its slice order reversed (what flip_lge does).

Score per version: mean LGE intensity in the LV blood pool minus mean in the
LV myocardium, divided by the LGE std. Healthy myocardium is nulled (dark) in
LGE and blood is brighter, so the right version gives the larger score.
The PNG shows every LGE slice with the LV contours on top (both versions).

Header rule (needs no image match): if the LGE slices are parallel to the cine
SAX slices (within 10 degrees) and stacked in the same direction, the LGE
needs the same flip as the SAX: flip_lge = flip_sax (from subject.yaml, set in
arm 1 by check_sax_flip.py from image content). Assumption: both series went
through the same DICOM-to-NIfTI conversion, so a reversed slice order affects
both. Held for all 48 Stanford cases (all flip_sax = flip_lge = true; the
picture check was undecided for 7 of them because cine and LGE did not match
well). Otherwise the rule gives "none" (eye check).

Usage: check_lge_flip.py SUBJECT_DIR OUT.png
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import SimpleITK as sitk

d, out = Path(sys.argv[1]), sys.argv[2]
pid = d.name
lge = sitk.ReadImage(str(d / "lge" / f"{pid}_lge.nii.gz"), sitk.sitkFloat32)
seg = sitk.ReadImage(str(d / "anatomy" / f"{pid}_anatomy_refined.nii.gz"))
LV_BP, LV_MYO = 1, 2


def version(flip):
    arr = sitk.GetArrayFromImage(lge)            # (slice, row, col)
    if flip:
        arr = arr[::-1]
    img = sitk.GetImageFromArray(arr)
    img.CopyInformation(lge)                      # same geometry, content moved
    s = sitk.Resample(seg, img, sitk.Transform(), sitk.sitkNearestNeighbor, 0)
    return arr, sitk.GetArrayFromImage(s)


rows, scores = [], {}
for flip in (False, True):
    arr, lab = version(flip)
    bp, myo = lab == LV_BP, lab == LV_MYO
    scores[flip] = (arr[bp].mean() - arr[myo].mean()) / arr.std() if bp.any() and myo.any() else np.nan
    rows.append((flip, arr, lab))
    print(f"flip_lge={str(flip):5s}  blood-minus-myo contrast = {scores[flip]:5.2f}")
print("-> suggested flip_lge:", max(scores, key=scores.get))


def header_rule():
    import re
    sax_path = d / "anatomy" / "CINE_image_SAX.nii.gz"
    y = d / "subject.yaml"
    if not sax_path.exists() or not y.exists():
        return "none", "no CINE_image_SAX or subject.yaml"
    m = re.search(r"^flip_sax:\s*(\S+)", y.read_text(), re.M)
    if not m:
        return "none", "no flip_sax in subject.yaml"
    sax = sitk.ReadImage(str(sax_path))
    nl = np.array(lge.GetDirection()).reshape(3, 3)[:, 2]
    ns = np.array(sax.GetDirection()).reshape(3, 3)[:, 2]
    dot = float(nl @ ns / np.linalg.norm(nl) / np.linalg.norm(ns))
    ang = float(np.degrees(np.arccos(min(1.0, abs(dot)))))
    info = f"LGE vs SAX slice normals: angle {ang:.1f} deg, {'same' if dot > 0 else 'opposite'} direction; flip_sax {m.group(1)}"
    if ang > 10 or dot <= 0:
        return "none", info
    return ("True" if m.group(1).lower() == "true" else "False"), info


rule, info = header_rule()
print("header:", info)
print("-> header rule flip_lge:", rule)

n = rows[0][1].shape[0]
fig, ax = plt.subplots(2, n, figsize=(2.2 * n, 5))
for r, (flip, arr, lab) in enumerate(rows):
    for k in range(n):
        a = ax[r, k]
        sl = arr[k]
        a.imshow(sl, cmap="gray", vmin=np.percentile(sl, 1), vmax=np.percentile(sl, 99))
        if (lab[k] == LV_BP).any():
            a.contour(lab[k] == LV_BP, [0.5], colors="r", linewidths=0.7)
        if (lab[k] == LV_MYO).any():
            a.contour(lab[k] == LV_MYO, [0.5], colors="y", linewidths=0.7)
        a.set_xticks([]); a.set_yticks([])
        if k == 0:
            a.set_ylabel(f"flip_lge={flip}\nscore {scores[flip]:.2f}")
        if r == 0:
            a.set_title(f"slice {k}", fontsize=8)
fig.suptitle(f"{pid}: LGE with cine-based LV contours (red blood pool, yellow wall)")
fig.tight_layout()
fig.savefig(out, dpi=110)
print("picture:", out)
