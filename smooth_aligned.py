#!/usr/bin/env python3
"""PROTOTYPE. `bivbuilder-anatomy smooth`, but with the refined seg resampled
onto an axis-aligned grid, so segsmooth reads the true voxel size.

The problem (documented in pycemrg_image_analysis/utilities/frames.py):
segtools takes diag(space directions) as the voxel size. For an oblique scan
that is spacing*cos(angle), with a sign. So the "0.25 mm" smoothing grid and
the mesh cells are really different sizes on each axis (03339: true smoothing
voxel about 0.65 x 0.92 x 0.39 mm). bivbuilder undoes the distortion for the
world frame, but the mesh resolution stays wrong.

The fix here: resample with an identity direction (world-aligned axes) and
positive isotropic spacing. Then diag(space directions) = the true spacing,
segsmooth works in true mm, and the frame recovery math is unchanged (its
rotation is the identity). Nothing in the repos is changed: this script calls
bivbuilder's own smooth() with only the resample step replaced.

Cost: the grid holds the heart's bounding box in world axes (a few more voxels
than the oblique box). Nearest-neighbour resampling, as before.

Usage: smooth_aligned.py -r ROOT -p PID [--force] [--margin 5]
Then run fix_thin_walls / mesh / model / world as usual.
"""
import argparse

import numpy as np
import SimpleITK as sitk

import pycemrg_image_analysis.utilities as pu
from cemrg_bivbuilder.config import smooth_params_from_cli


def aligned_resampler(margin_mm):
    def resample(image, target_spacing=1.0, interpolator=pu.PyCemrgInterp.linear):
        arr = sitk.GetArrayFromImage(image)
        z, y, x = np.nonzero(arr)
        corners = [image.TransformContinuousIndexToPhysicalPoint((float(i), float(j), float(k)))
                   for i in (x.min() - 0.5, x.max() + 0.5)
                   for j in (y.min() - 0.5, y.max() + 0.5)
                   for k in (z.min() - 0.5, z.max() + 0.5)]
        lo = np.min(corners, axis=0) - margin_mm
        hi = np.max(corners, axis=0) + margin_mm
        size = [int(np.ceil(v)) for v in (hi - lo) / target_spacing]
        r = sitk.ResampleImageFilter()
        r.SetOutputSpacing((target_spacing,) * 3)
        r.SetSize(size)
        r.SetOutputDirection((1, 0, 0, 0, 1, 0, 0, 0, 1))
        r.SetOutputOrigin(tuple(float(v) for v in lo))
        r.SetTransform(sitk.Transform())
        r.SetDefaultPixelValue(0)
        r.SetInterpolator(interpolator.value)
        out = r.Execute(image)
        print(f"aligned resample: {image.GetSize()} @ {np.round(image.GetSpacing(), 3)} "
              f"-> {tuple(size)} @ {target_spacing} mm, identity direction")
        return out
    return resample


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-r", "--root", required=True)
    ap.add_argument("-p", "--patient-id", required=True)
    ap.add_argument("-c", "--config", default=None)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--margin", type=float, default=5.0, help="mm around the heart")
    a = ap.parse_args()

    from cemrg_bivbuilder.config import load_subject_cli
    from cemrg_bivbuilder.pipeline import anatomy as pipe
    subj = load_subject_cli(config_override=a.config, root=a.root, patient_id=a.patient_id)
    params = smooth_params_from_cli(subj.config_file)
    pu.resample_to_isotropic = aligned_resampler(a.margin)   # smooth() imports it at call time
    out = pipe.smooth(subj, params, force=a.force)
    import json
    side = json.loads(subj.paths.anatomy_frame_sidecar.read_text())
    print("segsmooth believed spacing:", side["segsmooth_believed_spacing"])
    print("done:", out)


if __name__ == "__main__":
    main()
