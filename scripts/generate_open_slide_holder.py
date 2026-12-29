"""
generate_open_slide_holder.py
=============================
Procedurally build an open microscope-slide holder and write it as a binary STL.

Slide_holder.stl is a solid block. This model keeps its outer profile, its size
(75.1 x 34.4 x 64 mm) and the oval hole in both ends, and adds what the real part has:

    open top and open bottom
    two end panels with the oval hole
    two side walls with 24 vertical slots between an upper rim and a middle ledge
    one long opening in each side, below the ledge
    a toothed rail along the bottom of each side

The file is Y-up like the other models, in the pose seen in real photos: the wide, slotted
part on top and the 75 mm side horizontal. The generator turns Y-up into Z-up on import.
The mesh is a union of closed parts that overlap slightly (fine for an opaque material).

    python scripts/generate_open_slide_holder.py        # -> stl_models/Slide_Holder_Open.stl
"""

import argparse
import math
import struct
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent

LENGTH = 75.1            # long side (mm)
END_THICKNESS = 2.4
EMBED = 0.6              # how far a part reaches into its neighbour
SLOTS = 24
TOOTH = 1.35             # width of the solid part between two slots
# Right half of the end profile as (half width, height); the left half is its mirror image.
# Same corners as Slide_holder.stl, seen the right way up.
HALF_PROFILE = [(11.1, 0.0), (11.1, 31.0), (17.2, 38.4), (13.6, 42.0), (13.6, 56.3), (17.2, 59.9), (13.6, 64.05)]
HOLE_HALF_WIDTH, HOLE_Z0, HOLE_Z1, HOLE_CORNER = 5.0, 42.0, 47.0, 2.0
# Cross-sections (half width, height) of the parts of the right side wall.
RIM = [(13.4, 56.3), (17.0, 59.9), (13.4, 63.95), (11.9, 63.95), (11.9, 56.3)]
LEDGE = [(11.0, 31.0), (17.0, 38.4), (13.4, 41.9), (11.9, 41.9), (11.9, 39.0), (9.4, 31.0)]
WALL_TOOTH = [(13.2, 38.0), (13.2, 63.8), (10.0, 63.0), (10.0, 38.5), (8.2, 31.2), (10.0, 31.2)]
RAIL = [(10.95, 0.0), (10.95, 4.6), (7.0, 4.6), (7.0, 0.0)]
RAIL_TOOTH = [(10.8, 0.5), (10.8, 6.6), (6.2, 6.0), (6.2, 0.5)]


def area2(p):
    return sum(p[i - 1][0] * p[i][1] - p[i][0] * p[i - 1][1] for i in range(len(p)))


def ear_clip(points):
    """Triangulate a simple counter-clockwise polygon (index triples)."""
    def cross(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    left, triangles = list(range(len(points))), []
    while len(left) > 3:
        for k in range(len(left)):
            i, j, m = left[k - 1], left[k], left[(k + 1) % len(left)]
            a, b, c = points[i], points[j], points[m]
            if cross(a, b, c) <= 1e-9:
                continue
            if any(points[q] not in (a, b, c) and min(cross(a, b, points[q]), cross(b, c, points[q]),
                                                      cross(c, a, points[q])) >= -1e-9 for q in left):
                continue
            triangles.append((i, j, m))
            left.pop(k)
            break
        else:
            raise RuntimeError("polygon could not be triangulated")
    return triangles + [tuple(left)]


def prism(section, y0, y1, hole=None):
    """Extrude a (width, height) section along the length; `hole` is an optional inner loop."""
    outer = section if area2(section) > 0 else section[::-1]
    loops, flat = [outer], outer
    if hole:
        inner = hole if area2(hole) < 0 else hole[::-1]                # clockwise
        i, j = min(((i, j) for i in range(len(outer)) for j in range(len(inner))),
                   key=lambda ij: math.dist(outer[ij[0]], inner[ij[1]]))
        flat = outer[:i + 1] + inner[j:] + inner[:j + 1] + outer[i:]    # one loop with a bridge
        loops.append(inner)
    out = []
    for a, b, c in ear_clip(flat):
        a, b, c = flat[a], flat[b], flat[c]
        out.append([(a[0], y0, a[1]), (b[0], y0, b[1]), (c[0], y0, c[1])])
        out.append([(a[0], y1, a[1]), (c[0], y1, c[1]), (b[0], y1, b[1])])
    for loop in loops:
        for p, q in zip(loop, loop[1:] + loop[:1]):
            a, b, c, d = (p[0], y0, p[1]), (q[0], y0, q[1]), (q[0], y1, q[1]), (p[0], y1, p[1])
            out += [[a, d, c], [a, c, b]]
    tri = np.array(out)
    edges = {}
    for t in tri.round(6).tolist():
        for k in range(3):
            edge = (tuple(t[k]), tuple(t[(k + 1) % 3]))
            edges[edge] = edges.get(edge, 0) + 1
    if any(n != edges.get((b, a), 0) for (a, b), n in edges.items()):
        raise RuntimeError("part is not closed")
    if np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])).sum() < 0:
        tri = tri[:, ::-1]
    return tri


def oval_hole(steps=6):
    loop, r = [], HOLE_CORNER
    for cx, cz, start in ((HOLE_HALF_WIDTH - r, HOLE_Z1 - r, 0), (-HOLE_HALF_WIDTH + r, HOLE_Z1 - r, 90),
                          (-HOLE_HALF_WIDTH + r, HOLE_Z0 + r, 180), (HOLE_HALF_WIDTH - r, HOLE_Z0 + r, 270)):
        for k in range(steps + 1):
            a = math.radians(start + 90 * k / steps)
            loop.append((cx + r * math.cos(a), cz + r * math.sin(a)))
    return loop


def build():
    profile = HALF_PROFILE + [(-x, z) for x, z in reversed(HALF_PROFILE)]
    half = LENGTH / 2
    parts = [prism(profile, -half, -half + END_THICKNESS, oval_hole()),
             prism(profile, half - END_THICKNESS, half, oval_hole())]
    inner = half - END_THICKNESS
    pitch = (2 * inner + TOOTH) / SLOTS
    for side in (1, -1):
        def mirrored(section):
            return [(side * x, z) for x, z in section]
        for section in (RIM, LEDGE, RAIL):
            parts.append(prism(mirrored(section), -inner - EMBED, inner + EMBED))
        for k in range(1, SLOTS):                                      # SLOTS slots -> SLOTS - 1 teeth
            y0 = -inner - TOOTH + k * pitch
            parts.append(prism(mirrored(WALL_TOOTH), y0, y0 + TOOTH))
            parts.append(prism(mirrored(RAIL_TOOTH), y0, y0 + TOOTH))
    tri = np.concatenate(parts)
    return np.stack([tri[..., 0], tri[..., 2], -tri[..., 1]], axis=-1), len(parts)   # Z-up -> Y-up


def write_binary_stl(path, tri):
    normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    rec = np.zeros(len(tri), dtype=[("n", "<3f4"), ("v", "<9f4"), ("a", "<u2")])
    rec["n"], rec["v"] = normals, tri.reshape(-1, 9)
    with path.open("wb") as fh:
        fh.write(b"Slide_Holder_Open procedural (scripts/generate_open_slide_holder.py)".ljust(80, b" "))
        fh.write(struct.pack("<I", len(tri)))
        fh.write(rec.tobytes())


def main():
    ap = argparse.ArgumentParser(description="Generate the open slide holder STL")
    ap.add_argument("--out", type=Path, default=PROJECT_ROOT / "stl_models" / "Slide_Holder_Open.stl")
    args = ap.parse_args()
    tri, parts = build()
    write_binary_stl(args.out, tri)
    size = np.ptp(tri.reshape(-1, 3), axis=0)
    print(f"wrote {args.out}  {len(tri)} tris, {parts} closed parts")
    print(f"length {size[2]:.1f} x width {size[0]:.1f} x height {size[1]:.1f} mm")


if __name__ == "__main__":
    main()
