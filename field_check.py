#!/usr/bin/env python3
"""Check that the CardioScar maps did not collapse to a constant.

Usage: field_check.py CASE_DIR      (run_scar.sh: after `apply`)

CardioScar training can diverge without an error; the map is then the same
value at (almost) every node. Per result, on the LV nodes (elemTag 1):
  spread = p95 - p5 of raw_lge on the mesh / p95 - p5 of the training values.
lge: spread < 0.2 -> FAILED, exit 1.
seg: a warning only, when the training data has scar (label >= 3) and the map
     range is < 0.01. Exit 2: files missing.
"""
import sys
from pathlib import Path

import numpy as np
import pyvista as pv

MIN_SPREAD = 0.2


def values(case, arm):
    pid, scar = case.name, case / "scar"
    mesh = pv.read(scar / f"{pid}_myo_scar_{arm}_masked.vtk")
    tags = np.asarray(mesh.cell_data["elemTag"]).ravel()
    nodes = np.unique(mesh.cells.reshape(-1, 5)[tags == 1, 1:])
    field = np.asarray(mesh.point_data["raw_lge"], float).ravel()[nodes]
    z = np.load(scar / f"training_{arm}_masked.npz")
    lo, hi = float(z["intensity_min"]), float(z["intensity_max"])
    return field, z["intensities"].ravel().astype(float) * (hi - lo) + lo


def width(x):
    return float(np.subtract(*np.percentile(x, [95, 5])))


def main():
    if len(sys.argv) != 2 or sys.argv[1] in ("-h", "--help"):
        print(__doc__)
        return 2
    case = Path(sys.argv[1]).resolve()
    try:
        lge, lge_train = values(case, "lge")
        seg, seg_train = values(case, "seg")
    except (OSError, KeyError) as err:
        print(f"field_check: cannot read the maps: {err}")
        return 2
    target = width(lge_train)
    spread = width(lge) / target if target > 0 else 0.0
    ok = bool(np.isfinite(lge).all()) and spread >= MIN_SPREAD
    print(f"lge map: spread {spread:.2f} of the training data"
          + ("" if ok else f" (< {MIN_SPREAD}): FAILED, the map is almost constant"))
    n_scar = int((seg_train > 2.5).sum())
    if n_scar and np.ptp(seg) < 0.01:
        print(f"seg map: WARNING constant, but {n_scar} training points have a scar label")
    else:
        print(f"seg map: range {np.ptp(seg):.2f}, {n_scar} training points with a scar label")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
