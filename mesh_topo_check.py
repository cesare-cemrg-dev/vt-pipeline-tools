#!/usr/bin/env python3
"""Topology check for a tetrahedral myocardium mesh.

Reports, for the tets whose tag is in --tags:
  * volume pinches: vertices / edges whose incident tets split into more than
    one face-connected group (the solid touches itself only at a point/edge);
  * boundary surface defects: non-manifold edges (>2 faces; surfaces touching
    along an edge), surface pinch vertices (the triangle fan around a boundary
    vertex splits into more than one fan: surfaces touching at one point, which
    the volume check misses when the solid around it is face-connected);
  * per surface component: V, E, F, boundary loops b, Euler characteristic
    chi = V - E + F and genus g = (2 - chi - b) / 2.  Each tunnel through the
    wall adds 1 to g.  A clean shell has g = 0.

Usage: mesh_topo_check.py MESH(.vtk|.vtu or CARP basename) [--tags 1 2] [--tag-field elemTag]
"""
import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


def load(path: str, tag_field: str):
    p = Path(path)
    if p.suffix in (".vtk", ".vtu"):
        import pyvista as pv
        m = pv.read(p)
        cells = m.cells_dict[10]
        tags = np.asarray(m.cell_data[tag_field]).astype(int)
        if len(tags) != len(cells):
            sys.exit("mesh holds non-tet cells; tags do not line up")
        return np.asarray(m.points), cells.astype(np.int64), tags
    pts = np.loadtxt(p.with_suffix(".pts"), skiprows=1)
    el = np.loadtxt(p.with_suffix(".elem"), skiprows=1, usecols=(1, 2, 3, 4, 5), dtype=np.int64)
    return pts, el[:, :4], el[:, 4]


class DSU:
    def __init__(self, n):
        self.p = np.arange(n)

    def find(self, a):
        p = self.p
        r = a
        while p[r] != r:
            r = p[r]
        while p[a] != r:
            p[a], a = r, p[a]
        return r

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[ra] = rb


def tet_faces(tets):
    idx = np.array([[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]])
    f = np.sort(tets[:, idx].reshape(-1, 3), axis=1)
    owner = np.repeat(np.arange(len(tets)), 4)
    return f, owner


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mesh")
    ap.add_argument("--tags", type=int, nargs="*", default=None)
    ap.add_argument("--tag-field", default="elemTag")
    ap.add_argument("--surfaces", type=int, default=None,
                    help="expected number of closed surfaces (3 for a biventricular solid)")
    ap.add_argument("--save-defects", help="write defect vertices as .vtk point cloud")
    a = ap.parse_args()

    pts, tets, tags = load(a.mesh, a.tag_field)
    if a.tags:
        keep = np.isin(tags, a.tags)
        tets, tags = tets[keep], tags[keep]
    print(f"{a.mesh}\n  tets={len(tets)} tags={dict(zip(*[x.tolist() for x in np.unique(tags, return_counts=True)]))}")

    # ---- face adjacency -------------------------------------------------
    f, owner = tet_faces(tets)
    order = np.lexsort(f.T[::-1])
    fs, os_ = f[order], owner[order]
    same = np.all(fs[1:] == fs[:-1], axis=1)
    pair_a, pair_b = os_[:-1][same], os_[1:][same]
    # faces shared by >2 tets would be a broken mesh
    triple = same[1:] & same[:-1] if len(same) > 1 else np.array([], bool)
    if triple.any():
        print(f"  !! {int(triple.sum())} faces shared by >2 tets (invalid mesh)")
    interior = np.zeros(len(fs), bool)
    interior[1:][same] = True
    interior[:-1][same] = True
    bfaces = fs[~interior]

    # face-connected components of the solid
    dsu = DSU(len(tets))
    for x, y in zip(pair_a, pair_b):
        dsu.union(x, y)
    roots = np.array([dsu.find(i) for i in range(len(tets))])
    ncomp = len(np.unique(roots))
    print(f"  solid face-connected components: {ncomp}")

    # ---- volume pinches (vertex) ----------------------------------------
    # For each vertex: incident tets, grouped by face adjacency restricted to tets
    # sharing that vertex.  >1 group = pinch vertex.
    adj = defaultdict(list)
    for x, y in zip(pair_a, pair_b):
        adj[x].append(y)
        adj[y].append(x)
    v2t = defaultdict(list)
    for t, row in enumerate(tets):
        for v in row:
            v2t[v].append(t)
    pinch_v = []
    for v, ts in v2t.items():
        s = set(ts)
        seen, groups = set(), 0
        for t0 in ts:
            if t0 in seen:
                continue
            groups += 1
            stack = [t0]
            seen.add(t0)
            while stack:
                t = stack.pop()
                for u in adj[t]:
                    if u in s and u not in seen:
                        # neighbour must also share v via the common face: it does if u in s
                        seen.add(u)
                        stack.append(u)
        if groups > 1:
            pinch_v.append(v)
    print(f"  volume pinch vertices (tets meet only at a point/edge): {len(pinch_v)}")

    # ---- boundary surface ----------------------------------------------
    e = np.sort(np.vstack([bfaces[:, [0, 1]], bfaces[:, [1, 2]], bfaces[:, [0, 2]]]), axis=1)
    ue, ecount = np.unique(e, axis=0, return_counts=True)
    nm_edges = ue[ecount > 2]
    bd_edges = ue[ecount == 1]
    print(f"  boundary: F={len(bfaces)}  non-manifold edges={len(nm_edges)}  open edges={len(bd_edges)}")

    # surface pinch vertices: the boundary triangles around a vertex split into
    # more than one fan (groups joined through edges that contain the vertex).
    # E.g. two closed surfaces touching at one vertex (chi = 3, genus -0.5);
    # the solid around it can still be face-connected, so the volume check misses it.
    v2f = defaultdict(list)
    for i, tri in enumerate(bfaces):
        for v in tri:
            v2f[v].append(i)
    surf_pinch_v = []
    for v, fl in v2f.items():
        # in the fan of v, two triangles are linked if they share an edge (v, w)
        by_w = defaultdict(list)
        for i in fl:
            for w in bfaces[i]:
                if w != v:
                    by_w[w].append(i)
        d = DSU(len(fl))
        pos = {i: k for k, i in enumerate(fl)}
        for tris in by_w.values():
            for i in tris[1:]:
                d.union(pos[tris[0]], pos[i])
        if len({d.find(k) for k in range(len(fl))}) > 1:
            surf_pinch_v.append(v)
    print(f"  surface pinch vertices (surface fans touch only at a point): {len(surf_pinch_v)}")

    # surface components (edge-connected triangles via manifold edges + shared verts)
    sv = np.unique(bfaces)
    dv = DSU(int(sv.max()) + 1)
    for tri in bfaces:
        dv.union(tri[0], tri[1]); dv.union(tri[1], tri[2])
    comp_of_tri = np.array([dv.find(t[0]) for t in bfaces])
    print("  surface components (vertex-connected):")
    genus_ok = True
    for c in np.unique(comp_of_tri):
        F = bfaces[comp_of_tri == c]
        V = len(np.unique(F))
        ee = np.sort(np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [0, 2]]]), axis=1)
        uee, cc = np.unique(ee, axis=0, return_counts=True)
        E = len(uee)
        # boundary loops: components of the open-edge graph
        open_e = uee[cc == 1]
        b = 0
        if len(open_e):
            d2 = DSU(int(open_e.max()) + 1)
            for x, y in open_e:
                d2.union(x, y)
            b = len({d2.find(x) for x in open_e[:, 0]})
        chi = V - E + len(F)
        g = (2 - chi - b) / 2
        print(f"    V={V:7d} E={E:8d} F={len(F):8d} loops={b} chi={chi:5d} genus={g:g}")
        genus_ok &= (g == 0 and b == 0)

    if a.save_defects and (pinch_v or surf_pinch_v or len(nm_edges)):
        import pyvista as pv
        ids = np.unique(np.concatenate([np.array(pinch_v, int), np.array(surf_pinch_v, int),
                                        nm_edges.ravel()]))
        pv.PolyData(pts[ids]).save(a.save_defects)
        print(f"  defects written: {a.save_defects} ({len(ids)} vertices)")

    nsurf = len(np.unique(comp_of_tri))
    clean = (ncomp == 1 and not pinch_v and not surf_pinch_v and not len(nm_edges) and not len(bd_edges)
             and genus_ok and (a.surfaces is None or nsurf == a.surfaces))
    print("  RESULT: " + ("clean" if clean else "NOT CLEAN"))
    sys.exit(0 if clean else 1)


if __name__ == "__main__":
    main()
