#!/usr/bin/env python3
"""Convert one DICOM series folder to the NIfTI the pipeline reads.

    python dicom_to_nii.py SERIES_DIR OUT.nii.gz --kind cine|lge [--frame 0]

- SERIES_DIR holds the files of ONE series (a numbered folder of a DICOMDIR /
  PACS export, or a seriesNNNN folder of a 3D Slicer export). Other files
  (DICOMDIR, Slicer's ctkDICOMTagCache.sql) are ignored.
- Conversion: dcm2niix (slices sorted by their DICOM position; no JSON
  sidecar, so no patient fields leave the DICOM). dcm2niix is found on PATH
  or via the DCM2NIIX environment variable.
- cine: the 4D result is cut to one frame (default 0 = earliest trigger time,
  normally end-diastole; the Stanford inputs are frame 0 of the cine).
  lge: must be 3D.
- Stops (exit 1) when the folder holds more than one series, holds Secondary
  Capture images (screen captures / reformats, not scanner images), or
  dcm2niix gives more than one volume file.

Checked on Siemens Sola exports (DICOMDIR and Slicer layouts): every sampled
DICOM pixel lands at the same physical point in the NIfTI with the same value;
cine frame 0 = earliest trigger time. Run in the cemrg-bivbuilder env.
"""
import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pydicom
import SimpleITK as sitk

SCANNER_SOP = {"MR Image Storage", "Enhanced MR Image Storage"}


def fail(msg: str) -> int:
    print(f"ERROR {msg}")
    return 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("series_dir", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--kind", choices=["cine", "lge"], required=True)
    ap.add_argument("--frame", type=int, default=0, help="cine frame to keep (default 0)")
    a = ap.parse_args()

    exe = os.environ.get("DCM2NIIX") or shutil.which("dcm2niix")
    if not exe:
        return fail("dcm2niix not found (install it, or set DCM2NIIX=/path/to/dcm2niix)")

    uids, sops, desc, n = set(), set(), "?", 0
    for f in sorted(p for p in a.series_dir.iterdir() if p.is_file()):
        try:
            ds = pydicom.dcmread(f, stop_before_pixels=True)
        except Exception:
            continue
        if not hasattr(ds, "SeriesInstanceUID"):
            continue          # DICOMDIR and other non-image files
        n += 1
        uids.add(ds.SeriesInstanceUID)
        sops.add(ds.SOPClassUID.name if hasattr(ds, "SOPClassUID") else "?")
        desc = str(getattr(ds, "SeriesDescription", "?")).strip()
    if n == 0:
        if any(p.is_dir() for p in a.series_dir.iterdir()):
            return fail(f"{a.series_dir} has subfolders but no images: give the folder of ONE series "
                        f"(list them with dicom_series.py)")
        return fail(f"no DICOM images in {a.series_dir}")
    if len(uids) > 1:
        return fail(f"{a.series_dir} holds {len(uids)} series; give the folder of one series")
    if not sops <= SCANNER_SOP:
        return fail(f"{a.series_dir} ({desc}) is {', '.join(sorted(sops))}, not scanner images")

    with tempfile.TemporaryDirectory() as tmp:
        r = subprocess.run([exe, "-b", "n", "-z", "y", "-f", "series", "-o", tmp, str(a.series_dir)],
                           capture_output=True, text=True)
        outs = sorted(Path(tmp).glob("*.nii.gz"))
        if r.returncode != 0 or len(outs) != 1:
            print(r.stdout[-2000:])
            return fail(f"dcm2niix gave {len(outs)} files (exit {r.returncode}) for {a.series_dir}")
        img = sitk.ReadImage(str(outs[0]))

    size = img.GetSize()
    info = ""
    if a.kind == "cine":
        if img.GetDimension() == 4:
            if not 0 <= a.frame < size[3]:
                return fail(f"frame {a.frame} not in 0..{size[3] - 1}")
            img = sitk.Extract(img, list(size[:3]) + [0], [0, 0, 0, a.frame])
            info = f", frame {a.frame} of {size[3]}"
        elif img.GetDimension() != 3:
            return fail(f"cine is {img.GetDimension()}D")
    elif img.GetDimension() != 3:
        return fail(f"LGE is {img.GetDimension()}D (size {size}); expected one 3D volume")

    a.out.parent.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(img, str(a.out), useCompression=True)
    sp = ", ".join(f"{x:.2f}" for x in img.GetSpacing())
    print(f"dicom: '{desc}', {n} files -> {a.out.name}, size {img.GetSize()}, spacing ({sp}){info}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
