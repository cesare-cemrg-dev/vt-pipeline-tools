#!/usr/bin/env python3
"""Compare CardioForm's label volumes with the Stanford reference cases.

    python cardioform_check.py ANATOMY_DIR PID

Reads <PID>_2D_seg_{sax,lax_2ch,lax_4ch}.nii.gz and, if present,
<PID>_whole_heart_segmentation.nii.gz, and prints every label whose volume
(ml; 2D views: voxel volume x slice thickness) is outside the range of the 50
Stanford cases that finished arm 1 in the 2026-12-07 batch. Exit 0 always:
this is information for the summary and the stop message, not a stop.

2D labels are given by number (CardioForm's 2D label meaning is not checked
here; check_lv_labels.py decides LV wall vs pool later). 3D names are
CardioForm 0.3.0's (config/anatomy/anatomy_labels.yaml).

Seen 2026-12-14: 0329c (2CH label 3 missing, CardioForm failed), 03323 (SAX
labels 1/2 small, broken 3D), 0332f (4CH from an inversion-recovery cine; SAX
label 3 large, broken 3D).
"""
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk

# (min, max) over the 50 finished Stanford cases, ml
REF = {
    "sax":     {1: (96.5, 349.4), 2: (50.5, 193.6), 3: (49.8, 263.5)},
    "lax_2ch": {1: (24.8, 57.2), 2: (7.1, 19.2), 3: (0.9, 23.4)},
    "lax_4ch": {1: (24.1, 61.2), 2: (6.6, 20.3), 3: (14.3, 39.3), 4: (6.1, 25.1), 5: (6.3, 27.6)},
    "3d":      {1: (94.6, 349.2), 2: (32.9, 192.4), 3: (61.2, 259.2), 4: (12.4, 74.9),
                5: (2.3, 87.1), 6: (7.8, 104.1)},
}
NAMES_3D = {1: "LV_myo", 2: "LV_bp", 3: "RV_bp", 4: "septum", 5: "LA_bp", 6: "RA_bp"}


def volumes(path: Path) -> dict:
    img = sitk.ReadImage(str(path))
    arr = sitk.GetArrayFromImage(img)
    v = float(np.prod(img.GetSpacing())) / 1000.0
    lab, cnt = np.unique(arr, return_counts=True)
    return {int(k): float(n) * v for k, n in zip(lab, cnt) if k}


def main() -> int:
    a, pid = Path(sys.argv[1]), sys.argv[2]
    files = {vw: a / f"{pid}_2D_seg_{vw}.nii.gz" for vw in ("sax", "lax_2ch", "lax_4ch")}
    files["3d"] = a / f"{pid}_whole_heart_segmentation.nii.gz"
    out = []
    for vw, f in files.items():
        if not f.exists():
            if vw != "3d":
                out.append(f"{vw}: no 2D segmentation")
            continue
        vol = volumes(f)
        for k, (lo, hi) in REF[vw].items():
            x = vol.get(k, 0.0)
            if x < lo or x > hi:
                name = f"{NAMES_3D[k]} ({k})" if vw == "3d" else f"label {k}"
                out.append(f"{vw} {name} {x:.0f} ml (ref {lo:.0f}-{hi:.0f})")
    print("cardioform volumes: " + ("all within the reference range" if not out else
                                    "OUT OF RANGE: " + "; ".join(out)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
