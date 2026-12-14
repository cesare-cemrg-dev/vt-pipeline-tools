#!/usr/bin/env python3
"""Keep only the ventricular walls (elemTag 1 = LV, 2 = RV) of a scar mesh.

    python lvonly.py <ROOT>/<PID> [--tags 1 2] [--force]

Reads  scar/<PID>_myo_scar_lge_masked_lvfield.vtk  (tags 1-6: LV, RV, valves)
writes scar/<PID>_myo_scar_lge_masked_lvonly.vtk   (tags 1 and 2 only)

Same result as ParaView's Threshold on elemTag 1..2 (checked against a mesh
made that way, AJR5d03319: points, cells and all arrays identical, including
the vtkOriginalCellIds / vtkOriginalPointIds arrays ParaView adds). Points
used only by valve elements are removed; point and cell data are kept.
Run in the cemrg-bivbuilder env (pyvista).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pyvista as pv


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("case_dir", type=Path, help="<ROOT>/<PID>")
    ap.add_argument("--tags", type=int, nargs="+", default=[1, 2])
    ap.add_argument("--force", action="store_true", help="overwrite the output")
    a = ap.parse_args()

    pid = a.case_dir.resolve().name
    src = a.case_dir / "scar" / f"{pid}_myo_scar_lge_masked_lvfield.vtk"
    dst = a.case_dir / "scar" / f"{pid}_myo_scar_lge_masked_lvonly.vtk"
    if not src.exists():
        print(f"ERROR no {src}")
        return 1
    if dst.exists() and not a.force:
        print(f"exists (use --force): {dst}")
        return 0

    mesh = pv.read(src)
    if "elemTag" not in mesh.cell_data:
        print(f"ERROR no elemTag cell array in {src}")
        return 1
    tag = np.asarray(mesh.cell_data["elemTag"])
    keep = np.isin(tag, a.tags)
    out = mesh.extract_cells(keep)
    out.save(dst, binary=True)

    tags, counts = np.unique(tag, return_counts=True)
    removed = {int(t): int(c) for t, c in zip(tags, counts) if t not in a.tags}
    print(f"lvonly: kept {out.n_cells}/{mesh.n_cells} elements, {out.n_points}/{mesh.n_points} points; "
          f"removed tags {removed or 'none'} -> {dst.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
