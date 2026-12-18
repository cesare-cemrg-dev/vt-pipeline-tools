#!/usr/bin/env python3
"""Check a NIfTI input and cut a 4D cine to one frame.

    python nii_frame.py IN.nii.gz OUT.nii.gz --kind cine|lge [--frame 0]

3D input: copied byte by byte. 4D cine: only --frame is kept (default 0, as in
dicom_to_nii.py: earliest trigger time, normally end-diastole). 4D LGE: error.
"""
import argparse
import shutil
import sys

import SimpleITK as sitk


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--kind", choices=["cine", "lge"], required=True)
    ap.add_argument("--frame", type=int, default=0)
    a = ap.parse_args()
    r = sitk.ImageFileReader()
    r.SetFileName(a.src)
    try:
        r.ReadImageInformation()
    except RuntimeError:
        print(f"ERROR cannot read {a.src}")
        return 1
    size = r.GetSize()
    if len(size) == 3:
        shutil.copyfile(a.src, a.dst)
        return 0
    if len(size) != 4 or a.kind == "lge":
        print(f"ERROR {a.kind} is {len(size)}D (size {size})")
        return 1
    if not 0 <= a.frame < size[3]:
        print(f"ERROR frame {a.frame} not in 0..{size[3] - 1}")
        return 1
    img = sitk.ReadImage(a.src)
    sitk.WriteImage(img[:, :, :, a.frame], a.dst, useCompression=True)
    print(f"nifti: 4D cine {size}, kept frame {a.frame} of {size[3]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
