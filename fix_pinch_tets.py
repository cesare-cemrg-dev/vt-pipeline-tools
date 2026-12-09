#!/usr/bin/env python3
"""Remove pinch vertices from a CARP tet mesh by re-tagging tiny loose pieces.

A pinch vertex: the solid tets (--tags) around a vertex split into more than one
face-connected group, i.e. the solid touches itself at a point or an edge.
Seen after meshing (032a4): one LV_myo tet that touches the RV wall only at a
vertex, at the RV insertion line; it moves when the mesh size or the voxels change.

Fix: at each pinch vertex, every group except the largest one that has at most
--max-tets tets gets the tag of the most common non-solid face neighbour (a
blood pool: the heart mesh contains the pools, tags 1 and 3). The model step
extracts only the solid tags, so the piece is left out of the model. With no
pool neighbour (piece faces only the outside), the tets are deleted.
Nodes are never renumbered: .pts and .vtx stay valid; .elem (and .lon, .vtk when
tets are deleted) are rewritten. Originals are kept as *.prepinch.

Usage: fix_pinch_tets.py MESH_BASE [--tags 2 103 201 202 203 204] [--max-tets 2] [--rounds 3]
Exit 0 when no pinch vertex is left, 1 otherwise.
"""
import argparse
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


def read_elem(path):
    el = np.loadtxt(path, skiprows=1, usecols=(1, 2, 3, 4, 5), dtype=np.int64)
    return el[:, :4], el[:, 4]


def face_pairs(tets):
    idx = np.array([[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]])
    f = np.sort(tets[:, idx].reshape(-1, 3), axis=1)
    owner = np.repeat(np.arange(len(tets)), 4)
    order = np.lexsort(f.T[::-1])
    fs, os_ = f[order], owner[order]
    same = np.all(fs[1:] == fs[:-1], axis=1)
    return os_[:-1][same], os_[1:][same]


def small_groups(tets, tags, solid_tags, max_tets):
    """Tet ids (global) of the small groups at pinch vertices, and the pinch count."""
    sid = np.flatnonzero(np.isin(tags, solid_tags))
    st = tets[sid]
    a, b = face_pairs(st)
    adj = defaultdict(list)
    for x, y in zip(a, b):
        adj[x].append(y)
        adj[y].append(x)
    v2t = defaultdict(list)
    for t, row in enumerate(st):
        for v in row:
            v2t[v].append(t)
    pinches, pick = 0, set()
    for v, ts in v2t.items():
        s, seen, groups = set(ts), set(), []
        for t0 in ts:
            if t0 in seen:
                continue
            g, stack = [t0], [t0]
            seen.add(t0)
            while stack:
                t = stack.pop()
                for u in adj[t]:
                    if u in s and u not in seen:
                        seen.add(u)
                        stack.append(u)
                        g.append(u)
            groups.append(g)
        if len(groups) > 1:
            pinches += 1
            groups.sort(key=len, reverse=True)
            for g in groups[1:]:
                if len(g) <= max_tets:
                    pick.update(sid[g])
    return sorted(pick), pinches


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mesh")
    ap.add_argument("--tags", type=int, nargs="*", default=[2, 103, 201, 202, 203, 204])
    ap.add_argument("--max-tets", type=int, default=2)
    ap.add_argument("--rounds", type=int, default=3)
    a = ap.parse_args()
    base = Path(a.mesh)
    elem = base.with_suffix(".elem")
    tets, tags = read_elem(elem)
    tags0 = tags.copy()
    delete = np.zeros(len(tets), bool)
    retag = Counter()
    pinches = 0
    for r in range(a.rounds):
        live = ~delete
        lid = np.flatnonzero(live)
        pick, pinches = small_groups(tets[live], tags[live], a.tags, a.max_tets)
        print(f"  round {r + 1}: pinch vertices {pinches}, small pieces: {len(pick)} tets")
        if not pick:
            break
        pick = lid[pick]
        # face neighbours in the whole mesh (all tags)
        fa, fb = face_pairs(tets[live])
        nb = defaultdict(list)
        for x, y in zip(lid[fa], lid[fb]):
            nb[x].append(y)
            nb[y].append(x)
        for t in pick:
            other = [tags[u] for u in nb[t] if tags[u] not in a.tags]
            if other:
                new = Counter(other).most_common(1)[0][0]
                retag[(int(tags[t]), int(new))] += 1
                tags[t] = new
            else:
                delete[t] = True
                retag[(int(tags[t]), "deleted")] += 1
    if not retag:
        print("  nothing to fix")
        sys.exit(0 if pinches == 0 else 1)
    print("  changed:", {f"{k[0]} -> {k[1]}": v for k, v in retag.items()})

    # write: backups first
    for suf in (".elem", ".lon", ".vtk"):
        p = base.with_suffix(suf)
        if p.exists() and not Path(str(p) + ".prepinch").exists():
            shutil.copy2(p, str(p) + ".prepinch")
    keep = ~delete
    lines = elem.read_text().splitlines()
    body = lines[1:]
    out = [str(int(keep.sum()))]
    for i, ln in enumerate(body):
        if not keep[i]:
            continue
        f = ln.split()
        if tags[i] != tags0[i]:
            f[5] = str(int(tags[i]))
        out.append(" ".join(f))
    elem.write_text("\n".join(out) + "\n")
    lon = base.with_suffix(".lon")
    if delete.any() and lon.exists():
        ll = lon.read_text().splitlines()
        lon.write_text("\n".join([ll[0]] + [x for i, x in enumerate(ll[1:]) if keep[i]]) + "\n")
    vtk = base.with_suffix(".vtk")
    if vtk.exists():
        import pyvista as pv
        m = pv.read(vtk)
        if len(m.cell_data.get("elemTag", [])) == len(tags):
            m.cell_data["elemTag"] = tags.astype(m.cell_data["elemTag"].dtype)
            if delete.any():
                m = m.extract_cells(np.flatnonzero(keep)).cast_to_unstructured_grid()
            m.save(vtk)
        else:
            print(f"  WARNING {vtk.name} not updated (cell count differs from .elem)")
    print(f"  wrote {elem.name}" + (", .lon" if delete.any() else "") + ", .vtk; originals *.prepinch")
    sys.exit(0 if pinches == 0 or retag else 1)


if __name__ == "__main__":
    main()
