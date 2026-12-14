#!/usr/bin/env python3
"""Make an LGE safe for the cardioscar arm, and restore raw_lge units afterwards.

Why: `mask` writes 0 outside the LV and CardioScar `prepare` drops zeros only
AFTER rescaling to [0, 1] by the sampled minimum. If the LGE has negative
values (phase-sensitive / PS series), 0 is no longer the minimum, the
"outside" nodes are kept, and training sees a fake signal.

Fix: shift the LGE so its minimum is 1 (offset = 1 - min, 0 if min >= 1),
run the pipeline, then subtract the offset from raw_lge. The shift is linear,
so raw_lge comes back in the scanner units exactly. The n-SD threshold does
not change with a shift. VentriScar DOES change slightly (tested on 032d7:
scar Dice 0.90), so run `segment` on the scanner image and shift afterwards.

Commands
  shift   SCANNER_LGE  SUBJECT_DIR      AFTER `segment`, before `align`/`mask`
          writes lge/<PID>_lge.nii.gz and lge/<PID>_lge_offset.json
  unshift SUBJECT_DIR                   after `apply`, BEFORE `zero`
          raw_lge -= offset in scar/<PID>_myo_scar_lge_*.vtk (lge result only,
          not *_lvfield.vtk)
          (after `zero`, the outside nodes would become -offset)

A VTK field-data flag stops a second unshift on the same file.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

FLAG = "raw_lge_offset_removed"


def cmd_shift(src: Path, subj: Path, force: bool) -> None:
    import nibabel as nib
    pid = subj.name
    out = subj / "lge" / f"{pid}_lge.nii.gz"
    meta = subj / "lge" / f"{pid}_lge_offset.json"
    if out.exists() and not force:
        sys.exit(f"{out} exists; use --force to overwrite")
    img = nib.load(str(src))
    a = img.get_fdata(dtype=np.float32)
    vmin = float(a.min())
    offset = 1.0 - vmin if vmin < 1.0 else 0.0
    hdr = img.header.copy()
    hdr.set_data_dtype(np.float32)
    hdr.set_slope_inter(1, 0)
    out.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(a + offset, img.affine, hdr), str(out))
    meta.write_text(json.dumps({"source": str(src.resolve()), "source_min": vmin,
                                "source_max": float(a.max()), "offset": offset}, indent=2))
    print(f"{src.name}: range [{vmin:g}, {a.max():g}], offset {offset:g}")
    print(f"  wrote {out}\n  wrote {meta}")


def cmd_unshift(subj: Path) -> None:
    import pyvista as pv
    pid = subj.name
    meta = subj / "lge" / f"{pid}_lge_offset.json"
    if not meta.exists():
        sys.exit(f"no {meta}: was `shift` run for this subject?")
    offset = json.loads(meta.read_text())["offset"]
    # lge result only: the seg result also has a "raw_lge" field, but it holds
    # label values (VentriScar classes), not LGE intensity
    files = [f for f in sorted((subj / "scar").glob(f"{pid}_myo_scar_lge_*.vtk"))
             if not f.name.endswith("_lvfield.vtk")]
    if not files:
        sys.exit("no apply output in scar/: run `bivbuilder-scar apply` first")
    for f in files:
        m = pv.read(f)
        if "raw_lge" not in m.point_data:
            print(f"  {f.name}: no raw_lge field, skipped")
            continue
        if FLAG in m.field_data:
            print(f"  {f.name}: already unshifted, skipped")
            continue
        m.point_data["raw_lge"] = np.asarray(m.point_data["raw_lge"]) - offset
        m.field_data[FLAG] = np.array([offset])
        m.save(f, binary=True)
        r = m.point_data["raw_lge"]
        print(f"  {f.name}: raw_lge -= {offset:g} -> range [{r.min():.1f}, {r.max():.1f}]")
    print("now run `bivbuilder-scar zero --force` so the _lvfield files are rebuilt")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("shift")
    s.add_argument("scanner_lge", type=Path)
    s.add_argument("subject_dir", type=Path)
    s.add_argument("--force", action="store_true")
    u = sub.add_parser("unshift")
    u.add_argument("subject_dir", type=Path)
    a = ap.parse_args()
    if a.cmd == "shift":
        cmd_shift(a.scanner_lge, a.subject_dir, a.force)
    else:
        cmd_unshift(a.subject_dir)


if __name__ == "__main__":
    main()
