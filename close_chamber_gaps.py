#!/usr/bin/env python3
"""Close small gaps between a ventricle and its atrium / great vessel in the
CardioForm whole-heart segmentation, so that `refine` can build the valve.

Run after `segment` (and after check_lv_labels.py), before `refine`.
Replaces the manual ITK-SNAP painting of NOTES step 3.A3 (e.g. the 032d7
mitral gap).

How refine builds a valve (pycemrg_image_analysis/logic/valves.py): the valve
is the part of the ventricle blood pool (B) that lies within valve_WT (4 mm,
config/anatomy/parameters.json) of the atrium or vessel (A). So a valve is
missing or tiny when A and B are further apart than valve_WT.

Per valve (pairs from config/anatomy/semantic_maps/*_valve.json):
  A or B absent          -> report "missing structure"; not repaired (a whole
                            vessel cannot be invented safely)
  gap <= valve_WT        -> OK; reports the expected valve size
  valve_WT < gap <= --max-gap
                         -> bridge: voxels on the short path between A and B
                            (dA + dB <= gap + --tol), within --radius of the
                            closest point, and currently background or the
                            ventricle's own wall, become ventricle blood (B)
  gap > --max-gap        -> report "too far, check by eye"; not repaired

Default is a dry run (report only). With --apply the original is kept as
<PID>_whole_heart_segmentation_cardioform.nii.gz (if not there already) and
the fixed map is written to <PID>_whole_heart_segmentation.nii.gz. Then run
`bivbuilder-anatomy refine --force`.

Exit code: 0 = nothing to do or repaired, 2 = something needs a look
(missing structure, too far, or a repair not applied in a dry run).

Usage: close_chamber_gaps.py -r ROOT -p PID [--apply] [--max-gap 10]
                             [--radius 12.5] [--tol 4]

Tested on 032d7 raw CardioForm output (mitral gap 5.3 mm): default settings
bridge 1266 voxels, MV after refine 694 voxels (manual ITK-SNAP fix 595,
Jose corrected 899). --tol widens the bridge more than --radius.
"""
import argparse
import json
import shutil
import sys

import numpy as np
import SimpleITK as sitk
import yaml
from scipy import ndimage as ndi

from cemrg_bivbuilder.config import load_subject_cli

VALVES = ("mitral_valve", "tricuspid_valve", "aortic_valve", "pulmonary_valve")
# CardioForm label 4 (septum) is merged into the RV blood pool by refine
SEPTUM = 4


def edt_to(mask, sp):
    """Distance in mm from every voxel to the nearest voxel of mask."""
    return ndi.distance_transform_edt(~mask, sampling=sp)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-r", "--root", required=True)
    ap.add_argument("-p", "--patient-id", required=True)
    ap.add_argument("-c", "--config", default=None)
    ap.add_argument("--apply", action="store_true", help="write the repaired map")
    ap.add_argument("--max-gap", type=float, default=10.0, help="largest gap to bridge, mm")
    ap.add_argument("--radius", type=float, default=12.5,
                    help="bridge radius around the closest point, mm (about a valve opening)")
    ap.add_argument("--tol", type=float, default=4.0,
                    help="path tolerance, mm: how far a bridge voxel may be off the shortest path")
    a = ap.parse_args()

    subj = load_subject_cli(config_override=a.config, root=a.root, patient_id=a.patient_id)
    seg_path = subj.paths.seg_whole_heart
    cfg = subj.paths.anatomy_config_dir
    lab_path = (subj.paths.anatomy_labels_subject if subj.paths.anatomy_labels_subject.exists()
                else subj.paths.anatomy_labels_project)
    labels = yaml.safe_load(lab_path.read_text())["labels"]
    valve_wt = json.loads((cfg / "parameters.json").read_text())["valve_WT"]
    print(f"{seg_path.name}\n  labels from {lab_path}\n  valve_WT {valve_wt} mm")

    img = sitk.ReadImage(str(seg_path))
    arr = sitk.GetArrayFromImage(img)                     # (z, y, x)
    sp = tuple(reversed(img.GetSpacing()))                # spacing in array order
    vox_mm3 = float(np.prod(sp))
    new = arr.copy()
    need_look = False

    for v in VALVES:
        smap = json.loads((cfg / "semantic_maps" / f"{v}.json").read_text())
        a_name, b_name = smap["STRUCTURE_A_NAME"], smap["STRUCTURE_B_NAME"]
        la, lb = int(labels[a_name]), int(labels[b_name])
        A, B = new == la, new == lb
        tag = f"  {v:16s} ({a_name}={la}, {b_name}={lb}):"
        if not A.any() or not B.any():
            missing = [n for n, m in ((a_name, A), (b_name, B)) if not m.any()]
            print(f"{tag} MISSING {', '.join(missing)}; not repaired")
            need_look = True
            continue
        dA = edt_to(A, sp)
        gap = float(dA[B].min())
        valve_vox = int((B & (dA <= valve_wt)).sum())
        if gap <= valve_wt:
            print(f"{tag} gap {gap:4.1f} mm, OK; expected valve {valve_vox} vox "
                  f"({valve_vox * vox_mm3:.0f} mm3)")
            continue
        if gap > a.max_gap:
            print(f"{tag} gap {gap:4.1f} mm > {a.max_gap} mm; TOO FAR, check by eye")
            need_look = True
            continue
        # bridge: near-shortest-path voxels around the closest point
        dB = edt_to(B, sp)
        zb = np.array(np.unravel_index(np.argmin(np.where(B, dA, np.inf)), arr.shape))
        grid = np.indices(arr.shape, sparse=True)
        r2 = sum(((g - c) * s) ** 2 for g, c, s in zip(grid, zb, sp))
        allowed = new == 0
        if b_name == "LV_BP_label":
            allowed |= new == int(labels["LV_myo_label"])
        if b_name == "RV_BP_label":
            allowed |= new == SEPTUM
        bridge = allowed & (dA + dB <= gap + a.tol) & (r2 <= a.radius ** 2)
        new[bridge] = lb
        gap_after = float(edt_to(new == la, sp)[new == lb].min())
        valve_after = int(((new == lb) & (edt_to(new == la, sp) <= valve_wt)).sum())
        changed = dict(zip(*[x.tolist() for x in np.unique(arr[bridge], return_counts=True)]))
        print(f"{tag} gap {gap:4.1f} mm -> BRIDGE {int(bridge.sum())} vox "
              f"(from labels {changed}); gap after {gap_after:.1f} mm, "
              f"expected valve {valve_after} vox ({valve_after * vox_mm3:.0f} mm3)")
        if not a.apply:
            need_look = True

    n = int((new != arr).sum())
    if n and a.apply:
        backup = seg_path.with_name(seg_path.name.replace(".nii.gz", "_cardioform.nii.gz"))
        if not backup.exists():
            shutil.copyfile(seg_path, backup)
            print(f"  original kept as {backup.name}")
        out = sitk.GetImageFromArray(new.astype(arr.dtype))
        out.CopyInformation(img)
        sitk.WriteImage(out, str(seg_path))
        print(f"  wrote {seg_path.name} ({n} voxels changed). "
              "Next: bivbuilder-anatomy refine --force")
    elif n:
        print(f"  dry run: {n} voxels would change; add --apply to write")
    else:
        print("  nothing to change")
    sys.exit(2 if need_look else 0)


if __name__ == "__main__":
    main()
