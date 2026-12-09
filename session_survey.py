#!/usr/bin/env python3
"""Diagnostic (not part of the pipeline): list the scan sessions of each patient
and choose one session for BOTH the anatomy (cine) and the scar (LGE).

A patient can have more than one session (<PID>/<PID>-<SESSION>/), most likely
separate exams. The anatomy and the scar must come from the same session.

Per session: cine SAX, 2CH and 4CH (slices x slice spacing @ in-plane), the LGE
SAX series, and (with --lge-csv, the arm-2 LGE selection file) the scar
fraction of each LGE series and the current choice (WINNER).

Choice of the session (* and first row):
  1. candidates: sessions with cine SAX, 2CH and 4CH
  2. adequate cine: SAX slice spacing <= --max-gap mm (default 10)
     (0331f: 12 mm gave missing vessels and valves; 8 mm gave a clean model)
  3. among the adequate sessions (or all candidates if none is adequate):
     the session of the current LGE choice (WINNER in the selection file);
     else the highest scar fraction of its LGE series; if no scar fraction is
     known, the larger SAX coverage (slices x spacing)
The LGE of the chosen session = the WINNER if it is in that session, else the
series with the highest scar fraction. (The WINNER is NOT always the highest
scar fraction, e.g. 032f4 and 03332; its criterion is not recorded in the file,
so it is kept wherever its session is usable.)

"used" = staged views <PID>/<PID>_{SAX,2CH,4CH}.nii.gz that match this
session's cine (same size, spacing, origin): S = SAX, 2 = 2CH, 4 = 4CH.
Flags on the chosen row:
  CHANGE cine  the pipeline used another session's cine
  CHANGE LGE   the chosen LGE differs from the WINNER of the selection file
  MIXED        the staged views come from different sessions
  4CH stack    only a stack of 4CH slices (pick one slice before staging)

Reads only NIfTI headers (Python standard library only; runs on any server):
  ssh HOST python3 - SOURCE_ROOT --lge-csv FILE < session_survey.py
Usage: session_survey.py SOURCE_ROOT [--lge-csv FILE] [--only PID ...] [--all]
                         [--max-gap 10] [--csv]
  default: only patients with more than one session; --all for every patient;
  --csv: one line per patient (the chosen session and files) instead of the table
"""
import argparse
import csv
import gzip
import re
import struct
import sys
from pathlib import Path


def header(path):
    """dim, pixdim and qoffset from a NIfTI-1 header (gz or not)."""
    op = gzip.open if str(path).endswith(".gz") else open
    with op(path, "rb") as f:
        h = f.read(348)
    end = "<" if struct.unpack("<i", h[:4])[0] == 348 else ">"
    dim = struct.unpack(end + "8h", h[40:56])
    pix = struct.unpack(end + "8f", h[76:108])
    off = struct.unpack(end + "3f", h[268:280])
    n = dim[0]
    return {"shape": dim[1:1 + n], "spacing": tuple(round(x, 2) for x in pix[1:1 + n]),
            "origin": tuple(round(x, 1) for x in off)}


def cines(folder):
    """Cine series in a raw folder (name has FIESTA or cine; no localisers)."""
    return [f for f in sorted(folder.glob("*.nii.gz"))
            if re.search(r"fiesta|cine", f.name, re.I) and not re.match(r"(loc|LOC)", f.name)]


def describe(f):
    h = header(f)
    sh, sp = h["shape"], h["spacing"]
    return {"file": f.name, "path": f, "slices": sh[2] if len(sh) > 2 else 1, "inplane": sp[0],
            "gap": sp[2] if len(sp) > 2 else 0, "h": h}


def fmt(d):
    return "-" if d is None else f"{d['slices']}x{d['gap']:g}mm @{d['inplane']:g}"


def read_lge_csv(path):
    """{(pid, session, file name): scar fraction} and {pid: (session, file name)} of the WINNER."""
    frac, winner = {}, {}
    for r in csv.DictReader(open(path, newline="")):
        m = re.search(r"/inbox/[^/]*?-([^/]+)/raw/(.+)$", r["source_path"])
        if not m:
            continue
        sid, name = m.group(1), m.group(2)
        try:
            frac[(r["subject_id"], sid, name)] = float(r.get("scar_fraction") or "nan")
        except ValueError:
            pass
        if (r.get("chosen_by") or "").strip().upper() == "WINNER":
            winner[r["subject_id"]] = (sid, name)
    return frac, winner


def survey(pdir, frac, winner, max_gap):
    pid = pdir.name
    sessions = sorted(s for s in pdir.iterdir() if s.is_dir() and s.name.startswith(pid + "-"))
    st = {v: header(pdir / f"{pid}_{v}.nii.gz") for v in ("SAX", "2CH", "4CH")
          if (pdir / f"{pid}_{v}.nii.gz").exists()}

    def same(v, d):
        return bool(v in st and d and st[v]["shape"][:3] == d["h"]["shape"][:3]
                    and st[v]["spacing"][:3] == d["h"]["spacing"][:3] and st[v]["origin"] == d["h"]["origin"])

    def pick(folder, view):
        """(series, matches the staged view): the staged one if found, else the
        first single-slice series (not a repeat) for LAX, the first for SAX."""
        c = [describe(f) for f in cines(folder)]
        for d in c:
            if same(view, d):
                return d, True
        if view != "SAX":
            c = sorted(c, key=lambda d: (d["slices"] != 1, d["file"].startswith("RPT")))
        return (c[0] if c else None), False

    rows = []
    for s in sessions:
        sid = s.name.split("-", 1)[1]
        sax, uS = pick(s / "SAX" / "raw", "SAX")
        ch2, u2 = pick(s / "LAX" / "2CH" / "raw", "2CH")
        ch4, u4 = pick(s / "LAX" / "4CH" / "raw", "4CH")
        lge = [f.name for f in sorted((s / "SAX" / "raw").glob("*.nii.gz"))
               if re.search(r"IrP|PSMDE|PSIR|MDE|LGE|DELAY", f.name)]
        scored = sorted(((frac[(pid, sid, n)], n) for n in lge if (pid, sid, n) in frac
                         and frac[(pid, sid, n)] == frac[(pid, sid, n)]), reverse=True)
        if winner.get(pid, ("",))[0] == sid:       # keep the current choice in its session
            w = winner[pid][1]
            scored = [x for x in scored if x[1] == w] + [x for x in scored if x[1] != w]
        rows.append({
            "sid": sid, "sax": sax, "ch2": ch2, "ch4": ch4, "lge": lge,
            "best_lge": scored[0] if scored else None,
            "used": "".join(k for k, u in (("S", uS), ("2", u2), ("4", u4)) if u),
            "win": winner.get(pid, ("",))[0] == sid,
            "cover": (sax["slices"] * sax["gap"]) if sax else 0,
            "complete": bool(sax and ch2 and ch4),
            "adequate": bool(sax and ch2 and ch4 and sax["gap"] <= max_gap),
        })
    pool = [r for r in rows if r["adequate"]] or [r for r in rows if r["complete"]] or rows
    if any(r["win"] for r in pool):
        best = next(r for r in pool if r["win"])
        why = ("adequate cine" if best["adequate"] else "no adequate cine") + "; session of the current LGE choice"
    elif any(r["best_lge"] for r in pool):
        best = max(pool, key=lambda r: (r["best_lge"][0] if r["best_lge"] else -1, r["cover"]))
        why = ("adequate cine" if best["adequate"] else "no adequate cine") + "; highest scar fraction" + \
            ("; current LGE session has inadequate cine" if any(r["win"] for r in rows) else "")
    else:
        best = max(pool, key=lambda r: (r["cover"], -(r["sax"]["gap"] if r["sax"] else 99)))
        why = "no scored LGE; largest SAX coverage" if len(rows) > 1 else "only session"

    flags = []
    if any(r["used"] for r in rows) and best["used"] != "S24":
        flags.append("CHANGE cine")
    if pid in winner and best["best_lge"] and (best["sid"], best["best_lge"][1]) != winner[pid]:
        flags.append("CHANGE LGE")
    if sum(bool(r["used"]) for r in rows) > 1:
        flags.append("MIXED")
    if best["ch4"] and best["ch4"]["slices"] > 1:
        flags.append("4CH stack")
    if not best["adequate"]:
        flags.append(f"SAX spacing > {max_gap:g} mm" if best["complete"] else "missing views")
    return rows, best, why, flags


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", type=Path)
    ap.add_argument("--lge-csv", type=Path)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--max-gap", type=float, default=10.0)
    ap.add_argument("--csv", action="store_true")
    a = ap.parse_args()
    frac, winner = read_lge_csv(a.lge_csv) if a.lge_csv else ({}, {})

    out = csv.writer(sys.stdout) if a.csv else None
    if out:
        out.writerow(["subject_id", "session", "reason", "flags", "sax", "ch2", "ch4", "lge", "scar_fraction",
                      "n_sessions"])
    else:
        print(f"{'':1} {'PID':11} {'session':11} {'SAX cine':18} {'2CH':14} {'4CH':14} "
              f"{'LGE':4} {'best LGE (scar fraction)':34} {'WIN':3} {'used':4} note")
    for pdir in sorted(p for p in a.root.iterdir() if p.is_dir()):
        pid = pdir.name
        if a.only and pid not in a.only:
            continue
        n = sum(1 for s in pdir.iterdir() if s.is_dir() and s.name.startswith(pid + "-"))
        if n == 0 or (n < 2 and not a.all and not a.only):
            continue
        rows, best, why, flags = survey(pdir, frac, winner, a.max_gap)
        if out:
            rel = lambda d: str(d["path"].relative_to(a.root)) if d else ""
            lge = best["best_lge"]
            lge_path = f"{pid}/{pid}-{best['sid']}/SAX/raw/{lge[1]}" if lge else ""
            out.writerow([pid, best["sid"], why, "; ".join(flags), rel(best["sax"]), rel(best["ch2"]),
                          rel(best["ch4"]), lge_path, f"{lge[0]:.4f}" if lge else "", n])
            continue
        for r in sorted(rows, key=lambda r: r is not best):
            bl = r["best_lge"]
            note = (why + ("; " + "; ".join(flags) if flags else "")) if r is best else \
                ("" if r["complete"] else "missing " + ",".join(
                    v for v, d in (("SAX", r["sax"]), ("2CH", r["ch2"]), ("4CH", r["ch4"])) if d is None))
            print(f"{'*' if r is best else ' ':1} {pid:11} {r['sid']:11} {fmt(r['sax']):18} {fmt(r['ch2']):14} "
                  f"{fmt(r['ch4']):14} {len(r['lge']):<4} "
                  f"{(f'{bl[1][:26]} ({bl[0]:.3f})' if bl else '-'):34} {'yes' if r['win'] else '':3} "
                  f"{r['used']:4} {note}")


if __name__ == "__main__":
    main()
