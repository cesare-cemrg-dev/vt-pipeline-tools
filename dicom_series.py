#!/usr/bin/env python3
"""List the DICOM series under a patient folder, to fill in run_local_batch's list.

    python dicom_series.py PATIENT_DICOM_DIR

One line per series: folder (give this folder in the list), series number and
description, number of files, number of slice positions, number of trigger
times (cine frames), and the image type. Headers only: no pixel data and no
patient fields are read or printed. Secondary Capture series are screen
captures / reformats, not scanner images: do not use them. A series with
several frames and an InversionTime (TI scout, CineIR) is flagged "IR, not a
standard cine": do not use it as a cine (Stanford 0332f: a 4CH CineIR gave a
broken CardioForm result; the standard bSSFP/FIESTA cine of the same view
worked better).
Run in the cemrg-bivbuilder env.
"""
import collections
import os
import sys

import pydicom

base = sys.argv[1]
series = collections.OrderedDict()
for root, _, files in sorted(os.walk(base)):
    for f in sorted(files):
        try:
            ds = pydicom.dcmread(os.path.join(root, f), stop_before_pixels=True)
        except Exception:
            continue
        if not hasattr(ds, "SeriesInstanceUID"):
            continue
        s = series.setdefault(ds.SeriesInstanceUID, {"dir": set(), "n": 0, "pos": set(), "t": set(), "ds": ds, "ti": False})
        if getattr(ds, "InversionTime", None) not in (None, ""):
            s["ti"] = True
        s["dir"].add(os.path.relpath(root, base)); s["n"] += 1
        if hasattr(ds, "ImagePositionPatient"):
            s["pos"].add(tuple(round(float(x), 1) for x in ds.ImagePositionPatient))
        if hasattr(ds, "TriggerTime"):
            s["t"].add(round(float(ds.TriggerTime)))
print("folder\tseries\tdescription\tfiles\tpositions\tframes\ttype\tnote")
for s in sorted(series.values(), key=lambda s: int(getattr(s["ds"], "SeriesNumber", 0) or 0)):
    ds = s["ds"]
    sop = ds.SOPClassUID.name if hasattr(ds, "SOPClassUID") else "?"
    kind = "SECONDARY CAPTURE (do not use)" if "Secondary" in sop else sop
    folder = ",".join(sorted(s["dir"])) + ("  (MORE THAN ONE FOLDER)" if len(s["dir"]) > 1 else "")
    print(f"{folder}\t{getattr(ds, 'SeriesNumber', '?')}\t{str(getattr(ds, 'SeriesDescription', '?')).strip()}"
          f"\t{s['n']}\t{len(s['pos'])}\t{len(s['t'])}\t{kind}"
          f"\t{'IR, not a standard cine' if s['ti'] and len(s['t']) > 1 else ''}")
