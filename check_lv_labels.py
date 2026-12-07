#!/usr/bin/env python3
"""Find which CardioForm label is the LV wall and which is the LV blood pool,
and write the patient label override when they differ from the project default.

Replaces NOTES step 3.A2 (ITK-SNAP check + `bivbuilder labels override` +
manual edit). Run after `bivbuilder-anatomy segment`, before `refine`.

Rule: the wall touches the background on its outer side; the blood pool is
wrapped by the wall. So the label whose surface touches the background more is
the wall. Seen so far: 032d7 8% vs 50%, 032e1 6% vs 45%.

Result
  gap between the two shares >= --min-gap (percentage points):
    same as project default -> nothing written
    different               -> <PID>/anatomy_labels.yaml = copy of the project
                               file with only LV_myo_label / LV_BP_label changed
    patient file already there and it disagrees -> warning, file NOT changed
  gap too small -> CHECK BY EYE, picture written, nothing changed

Exit code: 0 = done, 2 = check by eye, 4 = existing patient file disagrees.
Paths come from bivbuilder itself (same config as the pipeline).

Usage: check_lv_labels.py -r ROOT -p PID [--min-gap 20] [--dry-run] [--png out.png]
"""
import argparse
import re
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import yaml
from scipy import ndimage as ndi

from cemrg_bivbuilder.config import load_subject_cli

KEYS = ("LV_myo_label", "LV_BP_label")


def read_labels(path: Path) -> dict:
    return (yaml.safe_load(path.read_text()) or {}).get("labels", {})


def touch_share(a: np.ndarray, label: int) -> float:
    m = a == label
    if not m.any():
        return float("nan")
    surface = m & ~ndi.binary_erosion(m)
    bg = ndi.binary_dilation(a == 0)
    return 100.0 * (surface & bg).sum() / surface.sum()


def set_labels(text: str, values: dict) -> str:
    """Change only the integer on each KEYS line; keep indent and comment."""
    for key, val in values.items():
        text, n = re.subn(rf"^(\s*{key}:\s*)\d+", rf"\g<1>{val}", text, count=1, flags=re.M)
        if n != 1:
            sys.exit(f"could not find '{key}:' in the label file")
    return text


def picture(a, labels, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    both = np.isin(a, labels)
    k = int(np.argmax(both.sum(axis=(1, 2))))             # slice with most LV
    sl = a[k]
    ys, xs = np.nonzero(np.isin(sl, labels))
    pad = 15
    sl = sl[max(ys.min() - pad, 0):ys.max() + pad, max(xs.min() - pad, 0):xs.max() + pad]
    show = np.zeros(sl.shape + (3,))
    show[sl == labels[0]] = (1, 0.2, 0.2)
    show[sl == labels[1]] = (0.2, 0.6, 1)
    show[(sl != 0) & ~np.isin(sl, labels)] = (0.4, 0.4, 0.4)
    plt.figure(figsize=(5, 5))
    plt.imshow(show)
    plt.title(f"red = label {labels[0]}, blue = label {labels[1]}, grey = other\n"
              "the ring is the wall, the disc is the blood pool", fontsize=9)
    plt.axis("off")
    plt.savefig(out, dpi=100, bbox_inches="tight")
    print(f"picture: {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-r", "--root", required=True)
    ap.add_argument("-p", "--patient-id", required=True)
    ap.add_argument("-c", "--config", default=None)
    ap.add_argument("--min-gap", type=float, default=20.0,
                    help="minimum difference in percentage points to decide (default 20)")
    ap.add_argument("--dry-run", action="store_true", help="report only, write nothing")
    ap.add_argument("--png", type=Path, help="always write the picture here")
    a = ap.parse_args()

    subj = load_subject_cli(config_override=a.config, root=a.root, patient_id=a.patient_id)
    seg_path = subj.paths.seg_whole_heart
    proj_path = subj.paths.anatomy_labels_project
    subj_path = subj.paths.anatomy_labels_subject
    if not seg_path.exists():
        sys.exit(f"no segmentation: {seg_path} (run `bivbuilder-anatomy segment` first)")
    proj = read_labels(proj_path)
    default = {k: int(proj[k]) for k in KEYS}
    pair = sorted(set(default.values()))
    if len(pair) != 2:
        sys.exit(f"project file {proj_path} has the same value for {KEYS}")

    arr = sitk.GetArrayFromImage(sitk.ReadImage(str(seg_path)))
    share = {L: touch_share(arr, L) for L in pair}
    for L in pair:
        print(f"label {L}: {share[L]:.0f}% of its surface touches background")
    if any(np.isnan(v) for v in share.values()):
        sys.exit(f"label(s) missing from the segmentation: {[L for L in pair if np.isnan(share[L])]}")

    gap = abs(share[pair[0]] - share[pair[1]])
    if a.png:
        picture(arr, pair, a.png)
    if gap < a.min_gap:
        print(f"CHECK BY EYE (gap {gap:.0f} points < {a.min_gap:.0f}); nothing written")
        if not a.png:
            picture(arr, pair, seg_path.parent / "check_lv_labels.png")
        sys.exit(2)

    wall = max(pair, key=share.get)
    found = {"LV_myo_label": wall, "LV_BP_label": min(pair, key=share.get)}
    print(f"found: LV_myo_label {found['LV_myo_label']}, LV_BP_label {found['LV_BP_label']} "
          f"(gap {gap:.0f} points)")

    if subj_path.exists():
        have = {k: int(read_labels(subj_path)[k]) for k in KEYS}
        if have == found:
            print(f"patient file agrees: {subj_path}")
            sys.exit(0)
        print(f"WARNING: patient file {subj_path} says {have}, the check says {found}; "
              "NOT changed. Check by eye and edit it yourself.")
        sys.exit(4)

    if found == default:
        print(f"same as the project default ({proj_path.name}); no patient file needed")
        sys.exit(0)

    if a.dry_run:
        print(f"dry run: would write {subj_path}")
        sys.exit(0)
    text = set_labels(proj_path.read_text(), found)
    subj_path.write_text(text)
    print(f"wrote {subj_path} (copy of the project file, LV labels changed)")


if __name__ == "__main__":
    main()
