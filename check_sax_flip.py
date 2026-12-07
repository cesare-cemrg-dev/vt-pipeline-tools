#!/usr/bin/env python3
"""Decide flip_sax: is the cine SAX stack upside-down (apex <-> base)?

The SAX is resampled onto each long-axis plane (2CH, 4CH) in scanner
coordinates, once as-is and once with its slice order reversed (made in
memory, the same flip bivbuilder applies). Each version is correlated with
the long-axis image where the two overlap. The right version agrees better.

Decision
  both views prefer the same version, and the mean gap is at least --min-gap
  (tested on 6 cases: one view can be weak, e.g. 032a4 CH2 +0.11, CH4 +0.34)
      -> prints "flip_sax: true" or "flip_sax: false"
  otherwise
      -> prints "CHECK BY EYE" and writes a picture (also with --png)

Exit code: 0 = decided, 2 = check by eye, 3 = wrong inputs (usable in a pipeline).

Usage: check_sax_flip.py ANATOMY_DIR [--min-gap 0.15] [--png out.png]
       ANATOMY_DIR holds CINE_image_SAX/CH2/CH4.nii.gz
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk

NAMES = {"SAX": "CINE_image_SAX.nii.gz", "CH2": "CINE_image_CH2.nii.gz",
         "CH4": "CINE_image_CH4.nii.gz"}


def flipped(img):
    arr = sitk.GetArrayFromImage(img)[::-1]          # (slice, row, col): reverse slices
    out = sitk.GetImageFromArray(arr)
    out.CopyInformation(img)                         # same geometry, content moved
    return out


def on_plane(sax, lax):
    s = sitk.Resample(sax, lax, sitk.Transform(), sitk.sitkLinear, -1.0)
    return sitk.GetArrayFromImage(s)[0], sitk.GetArrayFromImage(lax)[0]


def corr(sax, lax):
    a, b = on_plane(sax, lax)
    m = a >= 0                                       # where the SAX stack covers the plane
    return float(np.corrcoef(a[m], b[m])[0, 1]), int(m.sum())


def normal(img):
    return np.array(img.GetDirection()).reshape(3, 3)[:, 2]


def check_inputs(sax, laxes, max_cos=0.9):
    """Catch wrong files before they reach CardioForm: a long-axis image must be
    a single slice, and its plane must not be parallel to the SAX plane
    (|cos| of the angle between the plane normals below max_cos, about 25 deg)."""
    bad = []
    if sax.GetSize()[2] < 3:
        bad.append(f"SAX has {sax.GetSize()[2]} slice(s); expected a stack")
    n_sax = normal(sax)
    for v, lax in laxes.items():
        if lax.GetSize()[2] != 1:
            bad.append(f"{v} has {lax.GetSize()[2]} slices; expected 1 (is it a copy of the SAX?)")
        c = abs(float(np.dot(n_sax, normal(lax))))
        if c > max_cos:
            bad.append(f"{v} plane is almost parallel to the SAX (|cos| = {c:.2f})")
    if len(laxes) == 2:
        n2, n4 = (normal(l) for l in laxes.values())
        if abs(float(np.dot(n2, n4))) > 0.99:
            bad.append("CH2 and CH4 have the same plane (same file twice?)")
    return bad


def picture(versions, laxes, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    def norm(x, m):
        lo, hi = np.percentile(x[m], [1, 99])
        return np.clip((x - lo) / (hi - lo + 1e-9), 0, 1)

    fig, ax = plt.subplots(len(laxes), 3, figsize=(10, 3.4 * len(laxes)), squeeze=False)
    for r, (vn, lax) in enumerate(laxes.items()):
        _, b = on_plane(versions["as-is"], lax)
        m = on_plane(versions["as-is"], lax)[0] >= 0
        ys, xs = np.nonzero(m)
        crop = (slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1))
        lb = norm(b, m)
        ax[r, 0].imshow(lb[crop], cmap="gray")
        ax[r, 0].set_title(f"{vn} long axis (SAX-covered part)", fontsize=9)
        for c, (label, sax) in enumerate(versions.items(), 1):
            a, _ = on_plane(sax, lax)
            sa = norm(np.where(m, a, 0), m)
            rgb = np.stack([lb, sa, lb], -1)          # long axis magenta, SAX green
            ax[r, c].imshow(rgb[crop])
            ax[r, c].set_title(f"SAX {label} (green) on {vn} (magenta)", fontsize=9)
        for c in range(3):
            ax[r, c].set_xticks([]); ax[r, c].set_yticks([])
    fig.suptitle("Right version: the two images line up (grey/white). Wrong: green and magenta split.")
    fig.tight_layout()
    fig.savefig(out, dpi=100)
    print(f"picture: {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("anatomy_dir", type=Path)
    ap.add_argument("--min-gap", type=float, default=0.15,
                    help="minimum mean r difference over the views to decide (default 0.15)")
    ap.add_argument("--png", type=Path, help="always write the picture here")
    a = ap.parse_args()

    sax = sitk.ReadImage(str(a.anatomy_dir / NAMES["SAX"]), sitk.sitkFloat32)
    versions = {"as-is": sax, "flipped": flipped(sax)}
    laxes = {}
    for v in ("CH2", "CH4"):
        p = a.anatomy_dir / NAMES[v]
        if p.exists():
            laxes[v] = sitk.ReadImage(str(p), sitk.sitkFloat32)
    if not laxes:
        sys.exit("no long-axis image (CINE_image_CH2/CH4) found")
    bad = check_inputs(sax, laxes)
    if bad:
        print("INPUT ERROR:\n  " + "\n  ".join(bad))
        sys.exit(3)

    gaps = []
    for v, lax in laxes.items():
        r0, n = corr(sax, lax)
        r1, _ = corr(versions["flipped"], lax)
        gaps.append(r1 - r0)
        print(f"{v}: r as-is {r0:5.2f}   r flipped {r1:5.2f}   gap {r1 - r0:+5.2f}   ({n} px overlap)")

    same_sign = all(g > 0 for g in gaps) or all(g < 0 for g in gaps)
    mean_gap = abs(sum(gaps)) / len(gaps)
    clear = mean_gap >= a.min_gap
    if same_sign and clear:
        print(f"mean gap {mean_gap:.2f}")
        print(f"flip_sax: {'true' if gaps[0] > 0 else 'false'}")
        code = 0
    else:
        why = "views disagree" if not same_sign else f"mean gap {mean_gap:.2f} below {a.min_gap}"
        print(f"CHECK BY EYE ({why})")
        code = 2
        if a.png is None:
            a.png = a.anatomy_dir / "check_sax_flip.png"
    if a.png:
        picture(versions, laxes, a.png)
    sys.exit(code)


if __name__ == "__main__":
    main()
