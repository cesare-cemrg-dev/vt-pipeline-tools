#!/usr/bin/env python3
"""Find which CardioForm label is the LV wall and which is the LV blood pool,
and write the patient label override when they differ from the project default.

Replaces NOTES step 3.A2 (ITK-SNAP check + `bivbuilder labels override` +
manual edit). Run after `bivbuilder-anatomy segment`, before `refine`.

Two rules, each gives a vote or no vote:
  surface: the wall touches the background on its outer side; the pool is
           wrapped by the wall. The label whose surface touches the background
           more is the wall, if the two shares differ by >= --min-gap points.
           Weak when the wall has gaps (the pool leaks to the background).
           Seen: 032d7 8% vs 50%; 032eb 44% vs 45% (no vote).
  inside:  the pool lies inside the wall (endocardium inside epicardium), so
           its mean distance from the LV centre is smaller. The label with the
           smaller distance is the pool, if the ratio of the two distances is
           <= --max-ratio. Not affected by gaps in the wall.
           Seen: 0.70-0.79 on 9 Stanford cases; 1.93 on a failed CardioForm output.
Decision: the inside rule votes and the surface rule agrees or does not vote.
Otherwise (rules disagree, or the inside rule does not vote): CHECK BY EYE.
Guard: either label smaller than --min-ml -> CHECK BY EYE (broken segmentation;
seen: 2-16 ml on failed CardioForm outputs, >= 49 ml on good ones).

Result
  decided:
    same as project default -> nothing written
    different               -> <PID>/anatomy_labels.yaml = copy of the project
                               file with only LV_myo_label / LV_BP_label changed
    patient file already there and it disagrees -> warning, file NOT changed
  not decided -> CHECK BY EYE, picture written, nothing changed

  not decided but a patient file exists -> use it (it was written after a
                               check by eye with --bp)
After a check by eye: check_lv_labels.py -r ROOT -p PID --bp <blood-pool label>
Exit code: 0 = done, 2 = check by eye, 4 = existing patient file disagrees.
Paths come from bivbuilder itself (same config as the pipeline).

Usage: check_lv_labels.py -r ROOT -p PID [--min-gap 20] [--max-ratio 0.9] [--dry-run] [--png out.png]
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


def centre_distance(a: np.ndarray, pair, spacing) -> dict:
    """Mean distance (mm) of each label's voxels from the centre of both labels."""
    sp = np.asarray(spacing, float)
    c = np.argwhere(np.isin(a, pair)).mean(0)
    return {L: float(np.linalg.norm((np.argwhere(a == L) - c) * sp, axis=1).mean()) for L in pair}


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
                    help="surface rule: minimum difference in percentage points to vote (default 20)")
    ap.add_argument("--min-ml", type=float, default=30.0,
                    help="smallest volume (ml) of each LV label for an automatic decision (default 30)")
    ap.add_argument("--max-ratio", type=float, default=0.9,
                    help="inside rule: largest pool/wall distance ratio to vote (default 0.9)")
    ap.add_argument("--dry-run", action="store_true", help="report only, write nothing")
    ap.add_argument("--png", type=Path, help="always write the picture here")
    ap.add_argument("--bp", type=int, default=None,
                    help="after a check by eye: the label you saw as the LV blood pool; "
                         "writes the patient file without measuring")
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

    if a.bp is not None:
        if a.bp not in pair:
            sys.exit(f"--bp {a.bp}: must be one of {pair}")
        found = {"LV_myo_label": [L for L in pair if L != a.bp][0], "LV_BP_label": a.bp}
        print(f"set by hand (--bp): LV_myo_label {found['LV_myo_label']}, LV_BP_label {a.bp}")
        if found == default:
            subj_path.unlink(missing_ok=True)
            print(f"same as the project default ({proj_path.name}); no patient file needed")
        else:
            subj_path.write_text(set_labels(proj_path.read_text(), found))
            print(f"wrote {subj_path} (copy of the project file, LV labels changed)")
        sys.exit(0)

    img = sitk.ReadImage(str(seg_path))
    arr = sitk.GetArrayFromImage(img)
    share = {L: touch_share(arr, L) for L in pair}
    if any(np.isnan(v) for v in share.values()):
        sys.exit(f"label(s) missing from the segmentation: {[L for L in pair if np.isnan(share[L])]}")
    for L in pair:
        print(f"label {L}: {share[L]:.0f}% of its surface touches background")
    gap = abs(share[pair[0]] - share[pair[1]])
    bp_surface = min(pair, key=share.get) if gap >= a.min_gap else None
    print(f"surface rule: " + (f"pool = label {bp_surface} (gap {gap:.0f} points)" if bp_surface
                               else f"no vote (gap {gap:.0f} points < {a.min_gap:.0f})"))

    dist = centre_distance(arr, pair, img.GetSpacing()[::-1])
    near, far = sorted(pair, key=dist.get)
    ratio = dist[near] / dist[far]
    bp_inside = near if ratio <= a.max_ratio else None
    print(f"inside rule: mean distance from LV centre: " +
          ", ".join(f"label {L} {dist[L]:.1f} mm" for L in pair) + f"; ratio {ratio:.2f}; " +
          (f"pool = label {bp_inside}" if bp_inside else f"no vote (ratio > {a.max_ratio})"))

    if a.png:
        picture(arr, pair, a.png)
    ml = {L: float((arr == L).sum() * np.prod(img.GetSpacing()) / 1000) for L in pair}
    small = [L for L in pair if ml[L] < a.min_ml]
    if small or bp_inside is None or bp_surface not in (None, bp_inside):
        why = (f"label(s) {small} smaller than {a.min_ml:.0f} ml: segmentation looks broken" if small
               else "rules disagree" if bp_inside else "inside rule has no vote")
        if subj_path.exists():
            have = {k: int(read_labels(subj_path)[k]) for k in KEYS}
            print(f"not decided ({why}); using the patient file written after a check by eye: {have}")
            sys.exit(0)
        print(f"CHECK BY EYE ({why}); nothing written")
        if not a.png:
            picture(arr, pair, seg_path.parent / "check_lv_labels.png")
        sys.exit(2)

    found = {"LV_myo_label": far, "LV_BP_label": bp_inside}
    print(f"found: LV_myo_label {far}, LV_BP_label {bp_inside} "
          f"({'both rules agree' if bp_surface else 'inside rule; surface rule no vote'})")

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
