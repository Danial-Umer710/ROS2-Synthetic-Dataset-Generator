"""
generate_synthetic_dataset.py
=============================
Headless Blender (bpy) pipeline that turns a handful of labware STL files into a
domain-randomised, YOLOv8-OBB-labelled synthetic dataset for Sim2Real training
of the UR16e labware detector.

Pipeline (one run)
------------------
1. Scene setup   : wipe the default scene, import every STL, scale mm -> m, fix the
                   up-axis, re-centre each mesh so it stands on z = 0.
2. Assembly      : find the tube holes in the TubeHolder by ray-casting a grid down
                   onto it (trying every face as "up"), keep the holes the tube body
                   actually fits, fill selected holes, place loose tubes and objects,
                   and scatter unlabelled translucent Eppendorf distractors.
3. Materials     : Principled BSDF glass and translucent distractors, matte plastic for
                   the holder, a configurable bench plane and world background.
4. Randomisation : per frame -> camera on a dome around the holder (distance, lens,
                   roll), 1-3 point lights sharing a bounded power budget (pose / colour
                   / softness), a procedurally textured bench (wood grain, brushed metal,
                   noise, tiles, fine grain - or your own images via --textures-dir),
                   a mottled or HDRI world, plastic colour, glass tint, camera exposure,
                   loose tube poses, and distractor placement and appearance. Frames
                   outside the exposure bounds are re-rendered.
5. Label export  : every rendered object is projected through the camera, the convex
                   hull of the projected points is clipped to the frame and wrapped in
                   its minimum-area rotated rectangle. Written as
                   `cls x1 y1 x2 y2 x3 y3 x4 y4` with coordinates normalised to [0, 1].
                   --label-mode visible (default) boxes only the part of an object the
                   camera can actually see (glass counts as see-through); amodal boxes
                   the whole object even when it is buried inside an opaque rack.
6. Debug export  : --scene-json writes per-frame object poses and exact label membership.

Output layout
-------------
<out_dir>/
    images/train/000000.png ...
    labels/train/000000.txt ...
    data.yaml                      (class names, ready for `yolo obb train`)

Running (headless / background mode)
------------------------------------
Everything after the bare `--` belongs to this script, everything before it to Blender.

Windows (PowerShell or cmd, from the project root):
    & "C:\\Program Files\\Blender Foundation\\Blender 4.3\\blender.exe" -b -P blender\\generate_synthetic_dataset.py -- --num-images 1000

Linux / macOS:
    blender -b -P blender/generate_synthetic_dataset.py -- --num-images 1000

Quick smoke test (5 fast frames into a scratch folder), then eyeball the labels:
    blender -b -P blender/generate_synthetic_dataset.py -- --num-images 5 --samples 16 --out-dir dataset_smoke
    python scripts/visualize_obb_labels.py --dataset dataset_smoke --all

Flags: --stl-dir --out-dir --num-images --start-index --resolution --samples
       --engine {cycles,eevee} --label-mode {visible,amodal} --seed
       --textures-dir --hdri-dir --overwrite --scene-json
       --realistic-tubes --solid-slide-holder --glass-slide (new looks, all off by default)
       --open-slide-holder --skirted-tubes --clear-rack (new shapes, all off by default)
Frames are seeded individually, so re-running with the same --seed reproduces the same
frames and a crashed run can be resumed (existing frames are skipped unless --overwrite).
"""

import argparse
import colorsys
import json
import math
import random
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import bmesh
import bpy
import numpy as np
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Matrix, Quaternion, Vector
from mathutils.bvhtree import BVHTree
from mathutils.geometry import convex_hull_2d

# =============================================================================== #
# 0. CONFIGURATION                                                                #
# =============================================================================== #

# This file lives in <project>/blender/, so the project root is two levels up.
PROJECT_ROOT = Path(__file__).resolve().parent.parent if "__file__" in globals() else Path.cwd()

# Which STL plays which role.
#   role     : 'holder' -> the rack whose holes are detected and filled
#              'tube'   -> instanced once per fitting hole, stands upright inside it
#              'loose'  -> stands on the bench next to the holder
#   material : 'glass' (transparent) or 'plastic' (matte, randomly coloured)
#   class_id : YOLO class index written to the label files
#   pre_rotate_deg : optional extra rotation (X, Y, Z degrees) applied after the global
#                    up-axis fix, for files exported with an unusual orientation.
# Geometry of the shipped files (measured): TubeHolder.stl is a 3-way rack (4 x 30 mm,
# 12 x 17 mm and 32 x 12 mm holes on different faces), Falcon_Tube.stl is a procedural
# unskirted 50 ml conical tube (29 mm body, pointed conical tip, 34 mm ribbed screw cap;
# scripts/generate_falcon_tube.py) that replaces the skirted Tube.stl so the synthetic tubes
# match the real ones, eppendorf_tarto.stl is a 96-well PCR rack lying flat and
# Slide_holder.stl is a small stand. The last two are rack-shaped, so they cannot sit in a
# tube hole and are placed on the bench; they render as glass as requested - switch
# material to 'plastic' if the real parts are opaque.
OBJECT_SPECS = [
    dict(file="TubeHolder.stl",      class_id=0, name="Tube_Holder",    role="holder", material="plastic"),
    dict(file="Falcon_Tube.stl",     class_id=1, name="Glass_Tube",     role="tube",   material="glass"),
    dict(file="Slide_holder.stl",    class_id=2, name="Slide_Holder",   role="loose",  material="glass"),
    dict(file="eppendorf_tarto.stl", class_id=3, name="Eppendorf_Rack", role="loose",  material="glass"),
]

DISTRACTOR_SPECS = [
    dict(file="distractors/eppendorf_big.stl", name="Distractor_Eppendorf_Big"),
    dict(file="distractors/eppendorf0p5ml.stl", name="Distractor_Eppendorf_0p5ml"),
]
DISTRACTOR_COUNT_RANGE = (2, 6)
DISTRACTOR_LYING_PROB = 0.7
DISTRACTOR_HINDER_PROB = 0.35
DISTRACTOR_MAX_DIST = 0.20

# STL carries no unit or axis metadata. These files are in millimetres with +Y as "up"
# (CAD convention). The holder's up-face and the tube's up-end are verified geometrically
# below, so a wrong guess here is corrected automatically for those two; loose objects
# rely on this setting (plus pre_rotate_deg).
STL_UNIT_SCALE = 0.001            # mm -> m (Blender works in metres)
SOURCE_UP_AXIS = "Y"              # 'Y' or 'Z'

# Camera dome around the holder (metres / degrees)
CAM_DIST_RANGE = (0.50, 0.95)
CAM_ELEV_RANGE_DEG = (12.0, 80.0)
CAM_ROLL_MAX_DEG = 8.0
CAM_LENS_RANGE_MM = (35.0, 55.0)
CAM_TARGET_JITTER = 0.04          # look-at point jitter so the holder is not always centred

# Lighting. Power is a budget for the WHOLE frame: it is split across the 1-3 lights, so
# three lights never add up to three times the exposure of one.
NUM_LIGHTS_RANGE = (1, 3)
LIGHT_DIST_RANGE = (0.5, 1.3)
LIGHT_ELEV_RANGE_DEG = (20.0, 85.0)
LIGHT_TOTAL_POWER_RANGE_W = (20.0, 75.0)     # summed over all lights, normalised to 0.8 m distance
LIGHT_RADIUS_RANGE = (0.01, 0.25)            # point-light radius -> hard vs soft shadows
WORLD_STRENGTH_RANGE = (0.04, 0.20)          # ambient fill from the world background
EXPOSURE_RANGE_EV = (-1.5, 0.0)              # camera auto-exposure variation, biased dark
MAX_ALBEDO = 0.75                            # no near-white bench/world: glass silhouettes stay readable
# Auto-exposure guard, evaluated on the saved PNG (display space, 0-1): a frame is accepted
# when its mean brightness is inside TARGET_MEAN_RANGE and few pixels are blown out;
# otherwise the exposure is stepped and the frame re-rendered (labels are unaffected).
TARGET_MEAN_RANGE = (0.28, 0.60)
MAX_CLIPPED_FRACTION = 0.10
MAX_EXPOSURE_RETRIES = 3

# Scene composition
# Each hole is filled independently, so on average half the holes are empty and some racks
# are completely empty, as in the real captures (a model trained on always-full racks
# hallucinates tubes in empty holes).
HOLE_FILL_PROB = 0.5
LOOSE_PRESENT_PROB = 0.85         # chance each loose object is in the scene at all
LOOSE_MAX_DIST = 0.08             # metres beyond touching distance a loose object may lie
LOOSE_TUBE_COUNT_RANGE = (1, 3)
# A pointed tube cannot stand on its tip: loose tubes lie on their side or stand upside
# down on the flat cap.
LOOSE_TUBE_LYING_PROB = 0.8
LYING_TILT_RANGE_DEG = 30.0       # search range for the physical rest tilt of lying objects
CAP_PALETTE = [                   # screw-cap colours (linear RGB): blue, red, orange, white, yellow, green, purple, black
    (0.02, 0.18, 0.75), (0.75, 0.03, 0.03), (0.90, 0.30, 0.02), (0.85, 0.85, 0.85),
    (0.90, 0.70, 0.03), (0.04, 0.45, 0.10), (0.30, 0.05, 0.55), (0.03, 0.03, 0.03),
]
CAP_MIN_STEP = 0.001              # cap = everything above where the radius steps out >= 1 mm
LOOSE_TUBE_MAX_DIST = LOOSE_MAX_DIST
HOLE_GRID_STEP = 0.001            # ray-cast grid resolution for hole detection (1 mm)
HOLE_MIN_DEPTH = 0.004            # a depression must be >= 4 mm deep to count as a hole
HOLE_FIT_TOLERANCE = 0.001        # tube body may exceed the hole radius by this much (1 mm)
PLASTIC_PALETTE = [               # typical lab-rack colours (linear RGB)
    (0.90, 0.90, 0.90), (0.05, 0.15, 0.70), (0.70, 0.05, 0.05), (0.05, 0.45, 0.12),
    (0.90, 0.70, 0.05), (0.02, 0.02, 0.02), (0.85, 0.30, 0.03), (0.35, 0.05, 0.60), (0.40, 0.40, 0.42),
]

# Optional looks (--realistic-tubes, --solid-slide-holder, --glass-slide). They are all off by
# default and draw from their own random generators, so they never move the camera, the lights
# or an existing object. Ranges are deliberately wider than the few real objects seen so far.
TUBE_MILK_RANGE = (0.15, 0.55)               # opacity of one tube wall
TUBE_INK_PALETTE = [(0.03, 0.10, 0.45), (0.02, 0.02, 0.03), (0.05, 0.25, 0.50), (0.35, 0.03, 0.03),
                    (0.03, 0.22, 0.10)]      # printed scale (linear RGB): blue, black, light blue, red, green
TUBE_SCALE_PROB = 0.85
TUBE_LABEL_PROB = 0.75
TUBE_LABEL_TEXT_PROB = 0.4                   # share of the labels that carry printed lines
SLIDE_SIZE = (0.076, 0.026, 0.001)           # standard microscope slide (metres)
SLIDE_PAPER_RANGE = (0.014, 0.026)           # length of the paper on each end
SLIDE_STAIN_PROB = 0.75
SLIDE_MAX_DIST = 0.20
SLIDE_FRAME_MARGIN = 0.05                    # keep the slide centre this far inside the image

# Optional shapes (--open-slide-holder, --skirted-tubes, --clear-rack), also off by default.
OPEN_HOLDER_FILE = "Slide_Holder_Open.stl"   # made by scripts/generate_open_slide_holder.py
SKIRTED_TUBE_FILE = "Tube.stl"               # 50 ml tube with a flat skirt around the cone
SKIRTED_EXTRA_TUBES = 2                      # loose tubes on top of the usual three
SKIRTED_TUBE_COUNT_RANGE = (2, 5)
SKIRTED_POSES = (("lying", 0.70), ("upright", 0.15), ("inverted", 0.15))
SKIRTED_HIDE_PROB = 0.5                      # share of loose tubes placed behind an opaque object
SKIRTED_HIDDEN_RANGE = (0.15, 0.75)          # how much of such a tube must be covered
SKIRTED_MAX_DIST = 0.16                      # metres beyond the rack footprint
LAYOUT_CLEARANCE = 0.003
GLIMPSE_RADIUS = 0.008                       # new shapes: when less than this share of the surface around
GLIMPSE_MIN_SHARE = 0.25                     # a visible point is visible, the point must fill a real pixel
RACK_MILK_RANGE = (0.08, 0.24)               # opacity of one wall of the clear rack

# Labelling
MIN_VISIBLE_FRACTION = 0.25       # drop labels for objects mostly outside the frame
MIN_BOX_AREA = 2e-5               # normalised area (~8 px^2 at 640x640); drops edge-on slivers
VISIBILITY_SAMPLES = 800          # surface points per object tested for occlusion (visible mode)

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}
HDRI_EXTS = IMAGE_EXTS | {".hdr", ".exr"}


# =============================================================================== #
# 1. GENERIC HELPERS                                                              #
# =============================================================================== #

def log(msg):
    print(f"[synth] {msg}", flush=True)


def parse_args():
    """Blender consumes its own CLI flags; everything after a bare `--` is ours."""
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    p = argparse.ArgumentParser(
        prog="blender -b -P blender/generate_synthetic_dataset.py --",
        description="Render a domain-randomised YOLOv8-OBB dataset from labware STL files.")
    p.add_argument("--stl-dir", default=str(PROJECT_ROOT / "stl_models"),
                   help="folder containing the .stl files listed in OBJECT_SPECS")
    p.add_argument("--out-dir", default=str(PROJECT_ROOT / "dataset"),
                   help="dataset root; images/train and labels/train are created inside")
    p.add_argument("--num-images", type=int, default=1000)
    p.add_argument("--start-index", type=int, default=0, help="first frame index (resume / shard runs)")
    p.add_argument("--resolution", type=int, default=640, help="square render size in pixels")
    p.add_argument("--samples", type=int, default=64, help="render samples per pixel (denoised)")
    p.add_argument("--engine", choices=("cycles", "eevee"), default="cycles",
                   help="cycles gives physically correct glass; eevee is a fast preview")
    p.add_argument("--label-mode", choices=("visible", "amodal"), default="visible",
                   help="visible: box only what the camera sees; amodal: box the whole object")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--textures-dir", default=None, help="optional folder of images used as bench textures")
    p.add_argument("--hdri-dir", default=None, help="optional folder of HDRIs/images used as world backgrounds")
    p.add_argument("--overwrite", action="store_true", help="re-render frames whose outputs already exist")
    p.add_argument("--scene-json", action="store_true", help="write per-frame scene and label membership JSON")
    p.add_argument("--export-passes", action="store_true",
                   help="also write Depth (Z), Normal and Object-Index EXR passes to <out>/passes/ "
                        "(ControlNet conditioning; Cycles only). Labels and geometry are unchanged.")
    p.add_argument("--realistic-tubes", action="store_true",
                   help="milky plastic tubes with a printed scale and a white label (default: clear glass)")
    p.add_argument("--solid-slide-holder", action="store_true",
                   help="solid beige slide holder that hides what is behind it (default: clear glass)")
    p.add_argument("--glass-slide", action="store_true",
                   help="add one unlabelled glass microscope slide with paper ends")
    p.add_argument("--open-slide-holder", action="store_true",
                   help="open slide holder with slotted walls, standing as in real photos "
                        "(use with --solid-slide-holder for the beige plastic)")
    p.add_argument("--skirted-tubes", action="store_true",
                   help="50 ml tubes with a flat skirt; more loose tubes, lying, cap up or cap down, "
                        "some partly hidden (use with --realistic-tubes for the see-through skirt)")
    p.add_argument("--keep-tube-layout", action="store_true",
                   help="with --skirted-tubes: change only the tube model and keep the number, places and "
                        "poses of the usual loose tubes (separates shape from layout)")
    p.add_argument("--clear-rack", action="store_true",
                   help="clear plastic Eppendorf rack instead of solid glass")
    args = p.parse_args(argv)
    if args.keep_tube_layout and not args.skirted_tubes:
        p.error("--keep-tube-layout needs --skirted-tubes")
    return args


def set_input(node, candidate_names, value):
    """Set a shader socket by trying several names (Blender 4.x renamed Principled inputs)."""
    for name in candidate_names:
        sock = node.inputs.get(name)
        if sock is not None:
            sock.default_value = value
            return True
    return False


def list_images(folder, exts):
    if not folder:
        return []
    return sorted(p for p in Path(folder).rglob("*") if p.suffix.lower() in exts)


def load_image(S, path):
    """Load an image datablock once and cache it for the rest of the run."""
    key = str(path)
    if key not in S.image_cache:
        S.image_cache[key] = bpy.data.images.load(key, check_existing=True)
    return S.image_cache[key]


# =============================================================================== #
# 2. SCENE SETUP & STL IMPORT                                                     #
# =============================================================================== #

def reset_scene():
    """Start from a truly empty file: no default cube, camera, light or world."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    for ob in list(bpy.data.objects):                      # belt and braces
        bpy.data.objects.remove(ob, do_unlink=True)
    for coll in (bpy.data.meshes, bpy.data.materials, bpy.data.lights,
                 bpy.data.cameras, bpy.data.images, bpy.data.worlds):
        for block in list(coll):
            if block.users == 0:
                coll.remove(block)


def import_stl(path, pre_rotate_deg=(0.0, 0.0, 0.0)):
    """Import one STL, bake its transform into the mesh (local == world), fix the up axis."""
    before = {o.name for o in bpy.data.objects}
    if hasattr(bpy.ops.wm, "stl_import"):                  # Blender >= 4.0 (C++ importer)
        bpy.ops.wm.stl_import(filepath=str(path), global_scale=STL_UNIT_SCALE)
    else:                                                   # Blender 3.x legacy add-on
        bpy.ops.import_mesh.stl(filepath=str(path), global_scale=STL_UNIT_SCALE)
    new = [o for o in bpy.data.objects if o.name not in before]
    if len(new) != 1:
        raise RuntimeError(f"expected exactly one object from {path.name}, got {len(new)}")
    obj = new[0]
    obj.data.transform(obj.matrix_world)                    # bake any object-level transform
    obj.matrix_world = Matrix.Identity(4)
    if SOURCE_UP_AXIS.upper() == "Y":                       # Y-up (CAD) -> Z-up (Blender)
        obj.data.transform(Matrix.Rotation(math.radians(90.0), 4, "X"))
    rx, ry, rz = (math.radians(a) for a in pre_rotate_deg)
    if rx or ry or rz:
        obj.data.transform(Matrix.Rotation(rz, 4, "Z") @ Matrix.Rotation(ry, 4, "Y") @ Matrix.Rotation(rx, 4, "X"))
    clean_mesh(obj)
    return obj


def clean_mesh(obj, sharp_angle_deg=30.0):
    """Weld the STL triangle soup, fix normals, smooth-shade with sharp creases preserved."""
    me = obj.data
    bm = bmesh.new()
    bm.from_mesh(me)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-6)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    limit = math.radians(sharp_angle_deg)
    for f in bm.faces:
        f.smooth = True
    for e in bm.edges:
        angle = e.calc_face_angle(-1.0)                     # -1 when the edge is not 2-manifold
        e.smooth = 0.0 <= angle <= limit                    # smooth=False marks the edge sharp
    bm.to_mesh(me)
    bm.free()
    if hasattr(me, "use_auto_smooth"):                      # Blender <= 4.0 needs this flag
        me.use_auto_smooth = True
        me.auto_smooth_angle = math.pi
    me.update()


def mesh_arrays(obj):
    """Vertex positions (N, 3) and polygon index tuples of a mesh, in local coordinates."""
    me = obj.data
    co = np.empty(len(me.vertices) * 3, dtype=np.float64)
    me.vertices.foreach_get("co", co)
    return co.reshape(-1, 3), [tuple(p.vertices) for p in me.polygons]


def mesh_bounds(obj):
    co, _ = mesh_arrays(obj)
    return co.min(axis=0), co.max(axis=0)


def footprint_radius(obj):
    """Radius of the circle enclosing the object's XY footprint (used for collision checks)."""
    lo, hi = mesh_bounds(obj)
    return 0.5 * math.hypot(hi[0] - lo[0], hi[1] - lo[1])


def recenter_on_ground(obj):
    """Translate the mesh so its bbox centre is on the Z axis and its lowest point is at z = 0."""
    lo, hi = mesh_bounds(obj)
    obj.data.transform(Matrix.Translation(Vector((-(lo[0] + hi[0]) / 2.0, -(lo[1] + hi[1]) / 2.0, -lo[2]))))


def convex_hull_vertices(obj):
    """3-D convex-hull vertices of a mesh (local coords).

    Under perspective projection the 2-D silhouette hull is spanned by images of 3-D hull
    vertices, so projecting only these (tens to hundreds of points instead of tens of
    thousands) gives exactly the same oriented bounding box, much faster.
    """
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    try:
        res = bmesh.ops.convex_hull(bm, input=bm.verts)
        pts = np.array([v.co[:] for v in res["geom"] if isinstance(v, bmesh.types.BMVert)], dtype=np.float64)
    except Exception:                                       # degenerate mesh -> fall back to all verts
        pts = mesh_arrays(obj)[0]
    bm.free()
    return pts


def shell_centroid(obj):
    """Area-weighted centroid of the surface (local coords): centre of mass of a thin shell."""
    me = obj.data
    centers = np.empty(len(me.polygons) * 3, dtype=np.float64)
    areas = np.empty(len(me.polygons), dtype=np.float64)
    me.polygons.foreach_get("center", centers)
    me.polygons.foreach_get("area", areas)
    return (centers.reshape(-1, 3) * areas[:, None]).sum(axis=0) / max(areas.sum(), 1e-12)


def surface_samples(obj, hull, n, seed):
    """Hull vertices plus up to `n` random mesh vertices: the point set tested for occlusion."""
    co = mesh_arrays(obj)[0]
    if len(co) > n:
        co = co[np.random.default_rng(seed).choice(len(co), n, replace=False)]
    return np.vstack([hull, co])


# =============================================================================== #
# 3. ASSEMBLY: HOLE DETECTION & ORIENTATION                                       #
# =============================================================================== #

def insertion_radius(tube_co, depth):
    """Widest radial extent of the tube over the part that goes into a hole `depth` deep.

    Ignoring everything above the hole means a wide screw cap on a slim tube body does
    not stop the body from fitting.
    """
    part = tube_co[tube_co[:, 2] <= depth + 1e-6]
    return float(np.hypot(part[:, 0], part[:, 1]).max()) if len(part) else 0.0


def probe_hole_radius(bvh, cx, cy, z_levels, n_dirs=24):
    """Inscribed radius of a hole measured with horizontal rays from its centre.

    Exact against the mesh (unlike the grid estimate). Directions where the ray escapes
    through a side opening are ignored. Returns None if nothing was hit.
    """
    best = None
    for z in z_levels:
        for k in range(n_dirs):
            a = 2.0 * math.pi * k / n_dirs
            hit = bvh.ray_cast(Vector((cx, cy, z)), Vector((math.cos(a), math.sin(a), 0.0)), 0.5)
            if hit[0] is not None and (best is None or hit[3] < best):
                best = hit[3]
    return best


def detect_holes(co, polys, tube_co):
    """Find holes the tube body fits in a holder given its vertices (Z-up, standing on z = 0).

    A regular XY grid of rays is cast straight down onto the mesh. The 'deck' is the highest
    1 mm height band that covers >= 10 % of the hits (so small raised features are ignored).
    Cells whose ray misses, or lands >= HOLE_MIN_DEPTH below the deck, are hole cells; they
    are grouped by 4-connectivity. Groups touching the grid border are the outside world /
    side cut-outs and are discarded. Each remaining group's radius is refined with
    horizontal probe rays and compared with the tube's insertion radius for that depth.
    Returns a list of dicts: center, floor_z, radius, tube_r, fits.
    """
    lo, hi = co.min(axis=0), co.max(axis=0)
    bvh = BVHTree.FromPolygons(co.tolist(), polys, all_triangles=True)
    xs = np.arange(lo[0] + HOLE_GRID_STEP / 2, hi[0], HOLE_GRID_STEP)
    ys = np.arange(lo[1] + HOLE_GRID_STEP / 2, hi[1], HOLE_GRID_STEP)
    nx, ny = len(xs), len(ys)
    height = np.full((nx, ny), np.nan)
    down = Vector((0.0, 0.0, -1.0))
    for i, x in enumerate(xs):
        for j, y in enumerate(ys):
            loc = bvh.ray_cast(Vector((x, y, hi[2] + 0.01)), down)[0]
            if loc is not None:
                height[i, j] = loc.z

    hits = height[~np.isnan(height)]
    if hits.size == 0:
        return []
    counts, edges = np.histogram(hits, bins=np.arange(lo[2], hi[2] + 0.002, 0.001))
    big = np.nonzero(counts >= 0.10 * hits.size)[0]
    deck_z = float(edges[big[-1] + 1]) if big.size else float(hi[2])   # top edge of the deck band
    is_hole = np.isnan(height) | (height < deck_z - HOLE_MIN_DEPTH)

    # Flood-fill connected hole cells.
    label = np.zeros((nx, ny), dtype=np.int32)
    n_regions = 0
    for i in range(nx):
        for j in range(ny):
            if is_hole[i, j] and label[i, j] == 0:
                n_regions += 1
                label[i, j] = n_regions
                stack = [(i, j)]
                while stack:
                    a, b = stack.pop()
                    for c, d in ((a + 1, b), (a - 1, b), (a, b + 1), (a, b - 1)):
                        if 0 <= c < nx and 0 <= d < ny and is_hole[c, d] and label[c, d] == 0:
                            label[c, d] = n_regions
                            stack.append((c, d))

    si, sj = np.nonzero(~is_hole)
    solid_xy = np.c_[xs[si], ys[sj]]
    holes = []
    for k in range(1, n_regions + 1):
        ii, jj = np.nonzero(label == k)
        if ii.min() == 0 or jj.min() == 0 or ii.max() == nx - 1 or jj.max() == ny - 1:
            continue                                        # touches the border -> not a hole
        cx, cy = float(xs[ii].mean()), float(ys[jj].mean())
        r_grid = float(np.hypot(solid_xy[:, 0] - cx, solid_xy[:, 1] - cy).min()) if len(solid_xy) else 0.0
        r_equiv = math.sqrt(len(ii) * HOLE_GRID_STEP ** 2 / math.pi)
        hz = height[ii, jj]
        floor_z = float(lo[2]) if np.isnan(hz).mean() > 0.5 else float(np.nanmedian(hz))
        depth = deck_z - floor_z
        r_probe = probe_hole_radius(bvh, cx, cy, (deck_z - 0.006, deck_z - 0.5 * depth))
        radius = r_probe if r_probe is not None else r_grid
        tube_r = insertion_radius(tube_co, depth)
        roundish = r_equiv <= 1.3 * radius                  # rejects slots / open shell ends
        holes.append(dict(center=(cx, cy), floor_z=floor_z, radius=radius, tube_r=tube_r,
                          fits=roundish and tube_r <= radius + HOLE_FIT_TOLERANCE))
    return holes


def orient_holder(holder, tube_co):
    """Try all six axis-aligned 'which way is up' options and keep the one exposing the most
    holes the tube body fits (ties -> the configured up axis, which is tried first). Applies
    the winning rotation to the mesh, stands it on z = 0 and returns the detected holes."""
    candidates = [
        ("+Z", Matrix.Identity(4)),
        ("-Z", Matrix.Rotation(math.pi, 4, "X")),
        ("+Y", Matrix.Rotation(math.radians(90.0), 4, "X")),
        ("-Y", Matrix.Rotation(math.radians(-90.0), 4, "X")),
        ("+X", Matrix.Rotation(math.radians(-90.0), 4, "Y")),
        ("-X", Matrix.Rotation(math.radians(90.0), 4, "Y")),
    ]
    co0, polys = mesh_arrays(holder)
    best = None
    for name, R in candidates:
        co = co0 @ np.array(R.to_3x3(), dtype=np.float64).T
        lo, hi = co.min(axis=0), co.max(axis=0)
        co -= np.array([(lo[0] + hi[0]) / 2.0, (lo[1] + hi[1]) / 2.0, lo[2]])
        holes = detect_holes(co, polys, tube_co)
        score = sum(h["fits"] for h in holes)
        radii = sorted({round(h["radius"] * 1e3, 1) for h in holes}, reverse=True)
        log(f"holder orientation {name:>2} up -> {len(holes):2d} holes (radii {radii} mm), {score} fit the tube")
        if best is None or score > best[0]:
            best = (score, name, R, holes)
    score, name, R, holes = best
    holder.data.transform(R)
    recenter_on_ground(holder)
    log(f"holder: using {name} as up ({score} tube holes)")
    for h in holes:
        if h["fits"]:
            log("  hole at ({:+.1f}, {:+.1f}) mm  r={:.1f} mm  floor z={:.1f} mm  tube body r={:.1f} mm".format(
                h["center"][0] * 1e3, h["center"][1] * 1e3, h["radius"] * 1e3, h["floor_z"] * 1e3, h["tube_r"] * 1e3))
    return holes


def longest_axis_rotation(dims):
    longest = int(np.argmax(dims))
    rotation = {0: Matrix.Rotation(math.radians(-90.0), 4, "Y"),
                1: Matrix.Rotation(math.radians(90.0), 4, "X"),
                2: Matrix.Identity(4)}[longest]
    return longest, rotation


def orient_tube(tube):
    """Stand the tube upright (longest bbox axis -> Z) with the right end down.

    Rule 1: the narrower end goes down (conical / rounded bottoms, wide screw caps up).
    Rule 2 (ends equally wide): an open end goes up - a ray cast down the axis from above
            falls into an open tube and hits the inner floor near z ~ 0, but hits a closed
            top near z ~ height.
    Returns the oriented vertex array (bottom at z = 0, axis on Z) and the bbox radius.
    """
    lo, hi = mesh_bounds(tube)
    dims = hi - lo
    longest, to_z = longest_axis_rotation(dims)
    tube.data.transform(to_z)
    recenter_on_ground(tube)
    radius = 0.5 * max(dims[(longest + 1) % 3], dims[(longest + 2) % 3])

    co, polys = mesh_arrays(tube)
    height = co[:, 2].max()
    band = 0.12 * height
    radial = np.hypot(co[:, 0], co[:, 1])
    r_bottom, r_top = radial[co[:, 2] <= band].mean(), radial[co[:, 2] >= height - band].mean()
    flip, why = False, ""
    if abs(r_bottom - r_top) > 0.05 * max(r_bottom, r_top):
        flip, why = r_bottom > r_top, "narrower end goes down"
    else:
        bvh = BVHTree.FromPolygons(co.tolist(), polys, all_triangles=True)
        hit = bvh.ray_cast(Vector((0.25 * radius, 0.0, height + 0.01)), Vector((0.0, 0.0, -1.0)))[0]
        flip, why = hit is not None and hit.z > 0.5 * height, "open end goes up"
    if flip:
        tube.data.transform(Matrix.Rotation(math.pi, 4, "X"))
        recenter_on_ground(tube)
        co = mesh_arrays(tube)[0]
        log(f"tube: flipped ({why})")
    log(f"tube: bbox radius {radius * 1e3:.1f} mm, height {height * 1e3:.1f} mm, "
        f"end radii bottom {min(r_bottom, r_top) * 1e3:.1f} / top {max(r_bottom, r_top) * 1e3:.1f} mm")
    return co, radius


def add_cap_material(S, tube):
    """Give the screw cap (everything above the point where the upright tube's radius steps
    out by >= CAP_MIN_STEP) its own opaque plastic material in slot 1. The colour comes from
    a constant ColorRamp driven by Object Info > Random, so every linked tube instance gets
    its own cap colour while sharing one mesh; the ramp's colours are re-drawn per frame."""
    co, _ = mesh_arrays(tube)
    height = co[:, 2].max()
    radial = np.hypot(co[:, 0], co[:, 1])
    mid = (co[:, 2] > 0.3 * height) & (co[:, 2] < 0.7 * height)
    body_r = float(np.median(radial[mid])) if mid.any() else 0.0
    wide = radial > body_r + CAP_MIN_STEP
    if not mid.any() or not wide.any():
        log("tube: no cap step found - the whole tube keeps the glass material")
        S.cap_ramp = None
        return
    cap_z = float(co[wide, 2].min())
    mat, bsdf = make_material("Glass_Tube_cap_mat", "plastic")
    nt = mat.node_tree
    info = nt.nodes.new("ShaderNodeObjectInfo")
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.interpolation = "CONSTANT"
    for pos in (0.25, 0.5, 0.75):
        ramp.color_ramp.elements.new(pos)
    nt.links.new(info.outputs["Random"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    tube.data.materials.append(mat)
    cap_faces = 0
    for p in tube.data.polygons:
        if p.center.z >= cap_z - 1e-5:
            p.material_index = 1
            cap_faces += 1
    S.cap_ramp, S.cap_bsdf = ramp, bsdf
    log(f"tube: cap from z = {cap_z * 1e3:.1f} mm (body r {body_r * 1e3:.1f} mm), "
        f"{cap_faces} faces -> opaque cap material")


# =============================================================================== #
# 4. MATERIALS, BENCH, WORLD, CAMERA, RENDER SETTINGS                             #
# =============================================================================== #

def make_material(name, kind):
    """Create clear glass, translucent polymer, or matte plastic."""
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    if kind == "glass":
        set_input(bsdf, ["Base Color"], (1.0, 1.0, 1.0, 1.0))
        set_input(bsdf, ["Roughness"], 0.03)
        set_input(bsdf, ["IOR"], 1.5)
        set_input(bsdf, ["Transmission Weight", "Transmission"], 1.0)   # 4.x name, then 3.x
        set_input(bsdf, ["Specular IOR Level", "Specular"], 0.5)
    elif kind == "translucent":
        set_input(bsdf, ["Base Color"], (1.0, 1.0, 1.0, 1.0))
        set_input(bsdf, ["Roughness"], 0.4)
        set_input(bsdf, ["IOR"], 1.49)
        set_input(bsdf, ["Transmission Weight", "Transmission"], 1.0)
    else:
        set_input(bsdf, ["Base Color"], (0.8, 0.1, 0.1, 1.0))
        set_input(bsdf, ["Roughness"], 0.55)
        set_input(bsdf, ["Specular IOR Level", "Specular"], 0.4)
    return mat, bsdf


def make_bench(S):
    """Large ground plane with a procedural material: one shared Mapping node feeds a Wave
    (wood grain), Noise, Voronoi and Brick texture plus an optional Image texture. Each
    frame one of them is wired into a 3-stop ColorRamp -> Base Color and into a Bump node,
    and its parameters are randomised, so no two floors look alike."""
    me = bpy.data.meshes.new("Bench")
    s = 2.0
    me.from_pydata([(-s, -s, 0), (s, -s, 0), (s, s, 0), (-s, s, 0)], [], [(0, 1, 2, 3)])
    me.update()
    plane = bpy.data.objects.new("Bench", me)
    plane.location.z = -0.0002                              # avoid z-fighting with object bases
    S.scene.collection.objects.link(plane)
    mat = bpy.data.materials.new("Bench_mat")
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    coords = nt.nodes.new("ShaderNodeTexCoord")
    mapping = nt.nodes.new("ShaderNodeMapping")
    nt.links.new(coords.outputs["Generated"], mapping.inputs["Vector"])   # no UVs needed
    wave, noise, voronoi, brick, image = (nt.nodes.new(t) for t in (
        "ShaderNodeTexWave", "ShaderNodeTexNoise", "ShaderNodeTexVoronoi", "ShaderNodeTexBrick", "ShaderNodeTexImage"))
    for node in (wave, noise, voronoi, brick, image):
        nt.links.new(mapping.outputs["Vector"], node.inputs["Vector"])
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements.new(0.5)                       # dark / mid / light stops
    bump = nt.nodes.new("ShaderNodeBump")
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    me.materials.append(mat)
    S.bench = SimpleNamespace(obj=plane, bsdf=bsdf, mapping=mapping, wave=wave, noise=noise, voronoi=voronoi,
                              brick=brick, image=image, ramp=ramp, bump=bump, links=nt.links)


def make_world(S):
    """World background: a mottled two-colour noise gradient by default (never a flat sterile
    colour), or an HDRI/image when --hdri-dir is given."""
    world = bpy.data.worlds.new("World")
    world.use_nodes = True
    S.scene.world = world
    nt = world.node_tree
    bg = nt.nodes["Background"]
    env = nt.nodes.new("ShaderNodeTexEnvironment")
    noise = nt.nodes.new("ShaderNodeTexNoise")
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements.new(0.5)
    mapping = nt.nodes.new("ShaderNodeMapping")
    coords = nt.nodes.new("ShaderNodeTexCoord")
    nt.links.new(coords.outputs["Generated"], mapping.inputs["Vector"])
    nt.links.new(mapping.outputs["Vector"], env.inputs["Vector"])
    nt.links.new(mapping.outputs["Vector"], noise.inputs["Vector"])
    nt.links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
    S.world = SimpleNamespace(bg=bg, env=env, noise=noise, ramp=ramp, mapping=mapping, links=nt.links)


def make_camera(S):
    cam_data = bpy.data.cameras.new("Camera")
    cam_data.sensor_fit = "AUTO"
    cam_data.clip_start = 0.01
    cam_data.clip_end = 50.0
    cam = bpy.data.objects.new("Camera", cam_data)
    S.scene.collection.objects.link(cam)
    S.scene.camera = cam
    S.cam = cam


def enable_gpu(scene):
    """Cycles only enables GPUs through the preferences, which must be done explicitly in -b mode."""
    try:
        cprefs = bpy.context.preferences.addons["cycles"].preferences
    except KeyError:
        scene.cycles.device = "CPU"
        return "CPU"
    for backend in ("OPTIX", "CUDA", "HIP", "ONEAPI", "METAL"):
        try:
            cprefs.compute_device_type = backend
        except TypeError:                                   # backend not compiled in / unsupported
            continue
        (cprefs.refresh_devices if hasattr(cprefs, "refresh_devices") else cprefs.get_devices)()
        gpus = [d for d in cprefs.devices if d.type == backend]
        if gpus:
            for d in cprefs.devices:
                d.use = d.type == backend
            scene.cycles.device = "GPU"
            return f"GPU/{backend}: " + ", ".join(d.name for d in gpus)
    cprefs.compute_device_type = "NONE"
    scene.cycles.device = "CPU"
    return "CPU"


def setup_render(S, args):
    r = S.scene.render
    r.resolution_x = r.resolution_y = args.resolution
    r.resolution_percentage = 100
    r.image_settings.file_format = "PNG"
    r.image_settings.color_mode = "RGB"
    r.image_settings.compression = 40
    r.film_transparent = False
    r.use_persistent_data = True                            # keep BVH between frames (geometry is static)
    try:
        S.scene.view_settings.view_transform = "AgX"        # Blender 4.x default filmic curve
    except TypeError:
        S.scene.view_settings.view_transform = "Filmic"
    if args.engine == "cycles":
        r.engine = "CYCLES"
        cy = S.scene.cycles
        cy.samples = args.samples
        cy.use_adaptive_sampling = True
        cy.use_denoising = True
        cy.caustics_reflective = False                      # noisy with glass + point lights
        cy.caustics_refractive = False
        cy.blur_glossy = 1.0
        cy.max_bounces = 12
        cy.transmission_bounces = 12
        cy.transparent_max_bounces = 8
        log(f"render device: {enable_gpu(S.scene)}")
    else:
        for engine in ("BLENDER_EEVEE_NEXT", "BLENDER_EEVEE"):
            try:
                r.engine = engine
                break
            except TypeError:
                continue
        S.scene.eevee.taa_render_samples = args.samples
        if hasattr(S.scene.eevee, "use_raytracing"):
            S.scene.eevee.use_raytracing = True             # needed for refraction in EEVEE Next


# =============================================================================== #
# 4b. OPTIONAL LOOKS (all off by default)                                         #
# =============================================================================== #

class NodeMath:
    """Small helper that writes shader maths as function calls."""

    def __init__(self, nt):
        self.nt = nt

    def node(self, kind, **settings):
        node = self.nt.nodes.new(kind)
        for key, value in settings.items():
            setattr(node, key, value)
        return node

    def put(self, socket, value):
        if isinstance(value, bpy.types.NodeSocket):
            self.nt.links.new(value, socket)
        else:
            socket.default_value = value

    def op(self, operation, *values):
        node = self.node("ShaderNodeMath", operation=operation)
        for socket, value in zip(node.inputs, values):
            self.put(socket, value)
        return node.outputs[0]

    def between(self, value, low, high):
        return self.op("MULTIPLY", self.op("GREATER_THAN", value, low), self.op("LESS_THAN", value, high))

    def color(self, factor, a, b):
        node = self.node("ShaderNodeMix", data_type="RGBA")
        self.put(node.inputs[0], factor)
        self.put(node.inputs[6], a)
        self.put(node.inputs[7], b)
        return node.outputs[2]

    def shader(self, factor, a, b):
        node = self.node("ShaderNodeMixShader")
        self.put(node.inputs[0], factor)
        self.nt.links.new(a, node.inputs[1])
        self.nt.links.new(b, node.inputs[2])
        return node.outputs[0]

    def prop(self, name, output="Fac"):
        """A custom property of the rendered object, so linked tubes can look different."""
        return self.node("ShaderNodeAttribute", attribute_type="OBJECT", attribute_name=name).outputs[output]

    def object_xyz(self):
        coords = self.node("ShaderNodeTexCoord")
        split = self.node("ShaderNodeSeparateXYZ")
        self.nt.links.new(coords.outputs["Object"], split.inputs[0])
        return split.outputs


def thin_wall_shader(m, color, opacity, roughness, edge_gain=0.35):
    """Thin translucent wall. The meshes are closed solids, so refraction would turn a hollow
    tube into a solid glass rod; here each wall instead lets part of the light straight through,
    scatters the rest, and adds a reflection that grows towards the silhouette."""
    clear = m.node("ShaderNodeBsdfTransparent")
    diffuse = m.node("ShaderNodeBsdfDiffuse")
    translucent = m.node("ShaderNodeBsdfTranslucent")
    gloss = m.node("ShaderNodeBsdfAnisotropic")             # the Glossy BSDF node since Blender 4.0
    for node in (diffuse, translucent):
        m.put(node.inputs["Color"], color)
    m.put(gloss.inputs["Roughness"], roughness)
    facing = m.node("ShaderNodeLayerWeight").outputs["Facing"]
    edge = m.op("POWER", facing, 3.0)
    body = m.shader(0.45, diffuse.outputs[0], translucent.outputs[0])
    wall = m.op("MINIMUM", m.op("ADD", opacity, m.op("MULTIPLY", edge, edge_gain)), 1.0)
    mixed = m.shader(wall, clear.outputs[0], body)
    return m.shader(m.op("ADD", 0.04, m.op("MULTIPLY", edge, 0.35)), mixed, gloss.outputs[0])


def text_lines(m, along, across, pitch, seed):
    """1 where a printed text line has ink: rows of word-like dashes, not readable text."""
    row = m.op("DIVIDE", across, pitch)
    words = m.node("ShaderNodeTexWhiteNoise", noise_dimensions="2D")
    cell = m.node("ShaderNodeCombineXYZ")
    m.put(cell.inputs[0], m.op("ADD", m.op("FLOOR", m.op("DIVIDE", along, pitch * 0.8)), seed))
    m.put(cell.inputs[1], m.op("FLOOR", row))
    m.nt.links.new(cell.outputs[0], words.inputs["Vector"])
    return m.op("MULTIPLY", m.between(m.op("FRACT", row), 0.3, 0.7),
                m.op("GREATER_THAN", words.outputs["Value"], 0.3))


def make_realistic_tube_material(tube, cap_z):
    """Milky wall + printed scale + white label, all placed by the tube's own coordinates
    (z along the axis, angle around it). Everything that varies per tube is read from the
    look_* object properties set by randomize_tube_look()."""
    mat = bpy.data.materials.new("Glass_Tube_realistic_mat")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    m = NodeMath(nt)
    x, y, z = m.object_xyz()
    angle = m.op("ARCTAN2", y, x)

    def around(name):                                       # signed angle from a direction, in (-pi, pi)
        return m.op("WRAP", m.op("SUBTRACT", angle, m.prop(name)), math.pi, -math.pi)

    on_body = m.op("LESS_THAN", z, cap_z - 0.002)
    # Scale: a line every 2.5 mm, longer every 10 mm, with a small number-like mark beside it.
    a = around("look_scale_angle")
    step = m.op("FRACT", m.op("DIVIDE", z, 0.0025))
    major = m.op("FRACT", m.op("DIVIDE", z, 0.010))
    minor_line = m.op("MULTIPLY", m.op("LESS_THAN", step, 0.22), m.between(a, -0.16, 0.16))
    major_line = m.op("MULTIPLY", m.op("LESS_THAN", major, 0.07), m.between(a, -0.16, 0.42))
    digits = m.op("MULTIPLY", m.between(a, 0.50, 0.78), m.op("MULTIPLY", m.op("LESS_THAN", major, 0.26),
                  m.op("GREATER_THAN", m.op("FRACT", m.op("DIVIDE", a, 0.14)), 0.3)))
    ink = m.op("MAXIMUM", m.op("MAXIMUM", minor_line, major_line), digits)
    ink = m.op("MULTIPLY", m.op("MULTIPLY", ink, m.between(z, 0.024, 0.092)), m.prop("look_scale_on"))
    # Label: a white patch that covers part of the way round.
    b = around("look_label_angle")
    half = m.prop("look_label_half")
    label = m.op("MULTIPLY", m.op("LESS_THAN", m.op("ABSOLUTE", b), half),
                 m.between(z, m.prop("look_label_z0"), m.prop("look_label_z1")))
    label = m.op("MULTIPLY", label, m.prop("look_label_on"))
    text = m.op("MULTIPLY", text_lines(m, z, m.op("MULTIPLY", b, 0.0145), 0.0035, m.prop("look_label_seed")),
                m.op("MULTIPLY", m.prop("look_label_text"),
                     m.op("LESS_THAN", m.op("ABSOLUTE", b), m.op("SUBTRACT", half, 0.12))))
    ink = m.op("MULTIPLY", ink, m.op("SUBTRACT", 1.0, label))    # the label covers the scale

    wall = thin_wall_shader(m, m.prop("look_tint", "Color"), m.prop("look_milk"), m.prop("look_rough"))
    paint = m.node("ShaderNodeBsdfPrincipled")
    set_input(paint, ["Roughness"], 0.55)
    m.put(paint.inputs["Base Color"], m.color(m.op("MULTIPLY", label, m.op("SUBTRACT", 1.0, text)),
                                              m.prop("look_ink", "Color"), m.prop("look_paper", "Color")))
    cover = m.op("MULTIPLY", on_body, m.op("MAXIMUM", m.op("MULTIPLY", label, 0.96), m.op("MULTIPLY", ink, 0.85)))
    out = m.node("ShaderNodeOutputMaterial")
    nt.links.new(m.shader(cover, wall, paint.outputs[0]), out.inputs["Surface"])
    tube.data.materials[0] = mat                            # slot 0 only: the cap keeps its material
    return mat


def randomize_tube_look(S, rng):
    """Every tube gets its own milkiness, tint, scale colour and label. All tubes are drawn for,
    hidden or not, so the look of one tube does not depend on how many are in the scene."""
    for obj in S.tube_instances + S.loose_tubes + S.extra_tubes:
        z0 = rng.uniform(0.024, 0.050)
        look = {
            "look_milk": rng.uniform(*TUBE_MILK_RANGE),
            "look_rough": rng.uniform(0.12, 0.40),
            "look_tint": colorsys.hsv_to_rgb(rng.random(), rng.uniform(0.0, 0.10), rng.uniform(0.75, 0.95)),
            "look_scale_on": float(rng.random() < TUBE_SCALE_PROB),
            "look_scale_angle": rng.uniform(-math.pi, math.pi),
            "look_ink": rng.choice(TUBE_INK_PALETTE),
            "look_label_on": float(rng.random() < TUBE_LABEL_PROB),
            "look_label_angle": rng.uniform(-math.pi, math.pi),
            "look_label_half": rng.uniform(0.35, 1.10),
            "look_label_z0": z0,
            "look_label_z1": min(z0 + rng.uniform(0.018, 0.065), 0.096),
            "look_label_text": float(rng.random() < TUBE_LABEL_TEXT_PROB),
            "look_label_seed": float(rng.randrange(1000)),
            "look_paper": colorsys.hsv_to_rgb(rng.uniform(0.05, 0.16), rng.uniform(0.0, 0.18), rng.uniform(0.70, 0.90)),
        }
        for key, value in look.items():
            obj[key] = value
        obj.update_tag()


def randomize_slide_holder_look(S, rng):
    """Solid off-white to tan plastic. Runs after randomize_materials and only overrides it."""
    bsdf = S.bsdf[S.slide_holder.data.name]
    color = colorsys.hsv_to_rgb(rng.uniform(0.045, 0.12), rng.uniform(0.10, 0.45), rng.uniform(0.45, 0.85))
    set_input(bsdf, ["Base Color"], (*color, 1.0))
    set_input(bsdf, ["Transmission Weight", "Transmission"], 0.0)
    set_input(bsdf, ["Roughness"], rng.uniform(0.35, 0.70))


def box_geometry(x0, x1, half_y, z0, z1):
    verts = [(x, y, z) for z in (z0, z1) for x, y in ((x0, -half_y), (x1, -half_y), (x1, half_y), (x0, half_y))]
    faces = [(3, 2, 1, 0), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
    return verts, faces


def set_slide_mesh(S, paper_left, paper_right):
    """Glass strip (slot 0) with a slightly thicker paper sleeve on each end (slot 1)."""
    length, width, thick = SLIDE_SIZE
    half, lap, paper = length / 2, 0.0002, 0.0001
    verts, faces, slots = [], [], []
    for (x0, x1, hy, z0, z1), slot in (
            ((-half + paper_left - lap, half - paper_right + lap, width / 2, paper, paper + thick), 0),
            ((-half, -half + paper_left, width / 2 + paper, 0.0, thick + 2 * paper), 1),
            ((half - paper_right, half, width / 2 + paper, 0.0, thick + 2 * paper), 1)):
        v, f = box_geometry(x0, x1, hy, z0, z1)
        faces += [tuple(i + len(verts) for i in face) for face in f]
        verts += v
        slots += [slot] * len(f)
    me = S.glass_slide.data
    me.clear_geometry()
    me.from_pydata(verts, [], faces)
    me.polygons.foreach_set("material_index", slots)
    me.update()


def make_glass_slide(S):
    """One microscope slide. It is a negative: no class_id, never in S.labelled, and kept out
    of S.distractors so the existing distractor draws do not change."""
    glass = bpy.data.materials.new("Glass_Slide_mat")
    paper = bpy.data.materials.new("Glass_Slide_paper_mat")
    S.slide_nodes = {}
    for mat in (glass, paper):
        mat.use_nodes = True
        mat.node_tree.nodes.clear()
        m = NodeMath(mat.node_tree)
        x, y, _z = m.object_xyz()
        knobs = {}

        def knob(name, kind="ShaderNodeValue"):             # a value that is re-drawn every frame
            knobs[name] = m.node(kind)
            return knobs[name].outputs[0]

        if mat is glass:
            wall = thin_wall_shader(m, knob("tint", "ShaderNodeRGB"), knob("milk"), 0.05)
            noise = m.node("ShaderNodeTexNoise")
            set_input(noise, ["Scale"], 260.0)
            m.nt.links.new(m.node("ShaderNodeTexCoord").outputs["Object"], noise.inputs["Vector"])
            dx = m.op("DIVIDE", m.op("SUBTRACT", x, knob("stain_x")), knob("stain_rx"))
            dy = m.op("DIVIDE", m.op("SUBTRACT", y, knob("stain_y")), knob("stain_ry"))
            dist = m.op("ADD", m.op("MULTIPLY", dx, dx), m.op("MULTIPLY", dy, dy))
            edge = m.op("ADD", dist, m.op("MULTIPLY", noise.outputs["Fac"], 0.8))
            stain = m.node("ShaderNodeBsdfDiffuse")
            m.put(stain.inputs["Color"], knob("stain", "ShaderNodeRGB"))
            surface = m.shader(m.op("MULTIPLY", m.op("LESS_THAN", edge, 1.0), knob("stain_on")), wall, stain.outputs[0])
        else:
            half_x, half_y = SLIDE_SIZE[0] / 2, SLIDE_SIZE[1] / 2
            side = m.op("SUBTRACT", half_x, m.op("ABSOLUTE", x))          # distance from the short edge
            inner = m.op("MULTIPLY", m.between(side, 0.003, knob("text_end")),
                         m.op("LESS_THAN", m.op("ABSOLUTE", y), half_y - 0.004))
            ink = m.op("MULTIPLY", inner, m.op("MULTIPLY", text_lines(m, y, side, 0.0032, knob("seed")), knob("text_on")))
            rim = m.op("MINIMUM", m.op("MINIMUM", side, m.op("SUBTRACT", half_y, m.op("ABSOLUTE", y))),
                       m.op("SUBTRACT", m.op("ADD", knobs["text_end"].outputs[0], 0.002), side))
            ink = m.op("MAXIMUM", ink, m.op("MULTIPLY", m.between(rim, 0.0014, 0.0020), knob("border_on")))
            bsdf = m.node("ShaderNodeBsdfPrincipled")
            set_input(bsdf, ["Roughness"], 0.8)
            m.put(bsdf.inputs["Base Color"], m.color(ink, knob("paper", "ShaderNodeRGB"), knob("ink", "ShaderNodeRGB")))
            surface = bsdf.outputs[0]
        out = m.node("ShaderNodeOutputMaterial")
        m.nt.links.new(surface, out.inputs["Surface"])
        S.slide_nodes.update(knobs)

    me = bpy.data.meshes.new("Glass_Slide")
    me.materials.append(glass)
    me.materials.append(paper)
    obj = bpy.data.objects.new("Glass_Slide", me)
    S.scene.collection.objects.link(obj)
    obj["material_kind"] = "glass"                          # see-through for labels, except the paper (slot 1)
    obj["distractor"] = True
    S.glass_slide = obj
    set_slide_mesh(S, 0.02, 0.02)
    set_hidden(obj, True)


def randomize_glass_slide(S, rng):
    """Look and position of the slide. It is placed last, on free bench space inside the image."""
    paper_left, paper_right = rng.uniform(*SLIDE_PAPER_RANGE), rng.uniform(*SLIDE_PAPER_RANGE)
    set_slide_mesh(S, paper_left, paper_right)
    tint = colorsys.hsv_to_rgb(rng.uniform(0.35, 0.55), rng.uniform(0.0, 0.12), rng.uniform(0.75, 0.95))
    paper = colorsys.hsv_to_rgb(rng.uniform(0.04, 0.16), rng.uniform(0.03, 0.30), rng.uniform(0.60, 0.88))
    stain = colorsys.hsv_to_rgb(rng.uniform(0.70, 0.97), rng.uniform(0.3, 0.8), rng.uniform(0.15, 0.55))
    ink = [rng.uniform(0.01, 0.10)] * 3
    values = {"tint": (*tint, 1.0), "paper": (*paper, 1.0), "stain": (*stain, 1.0), "ink": (*ink, 1.0),
              "milk": rng.uniform(0.06, 0.20), "stain_on": 0.6 * float(rng.random() < SLIDE_STAIN_PROB),
              "stain_x": rng.uniform(-0.005, 0.005), "stain_y": rng.uniform(-0.004, 0.004),
              "stain_rx": rng.uniform(0.004, 0.011), "stain_ry": rng.uniform(0.004, 0.010),
              "seed": float(rng.randrange(1000)), "text_on": float(rng.random() < 0.8),
              "border_on": float(rng.random() < 0.6),
              "text_end": min(paper_left, paper_right) - 0.002}
    for name, value in values.items():
        S.slide_nodes[name].outputs[0].default_value = value

    obj, radius = S.glass_slide, 0.5 * math.hypot(SLIDE_SIZE[0], SLIDE_SIZE[1])
    obj.rotation_euler = (0.0, 0.0, rng.uniform(0.0, 2.0 * math.pi))
    obj["pose"] = "flat"
    set_hidden(obj, True)
    bpy.context.view_layer.update()                         # the camera matrix must be current
    S.projector.refresh()
    for _ in range(200):
        angle = rng.uniform(0.0, 2.0 * math.pi)
        distance = rng.uniform(S.holder_radius + radius + 0.005, S.holder_radius + radius + SLIDE_MAX_DIST)
        x, y = distance * math.cos(angle), distance * math.sin(angle)
        if S.footprints is None:
            clear = circles_clear(x, y, radius, S.placed, 0.003)
        else:                                               # a new layout: test the real outlines
            obj.location = (x, y, 0.0)
            clear = outline_clear(outline(obj, mesh_arrays(obj)[0]), S.footprints)
        if not clear:
            continue
        uv, depth = S.projector.project(np.array([[x, y, 0.0]]))
        if depth[0] > 0 and SLIDE_FRAME_MARGIN < uv[0].min() and uv[0].max() < 1.0 - SLIDE_FRAME_MARGIN:
            obj.location = (x, y, 0.0)
            set_hidden(obj, False)
            return


# ---- new shapes ---------------------------------------------------------------------------

def area_samples(obj, hull, n, seed):
    """Hull vertices plus `n` points spread evenly over the surface. The new models have long
    faces without inner vertices, so vertices alone would miss the visible middle of a tube
    whose ends are covered."""
    co, polys = mesh_arrays(obj)
    tri = co[np.array([(p[0], p[k], p[k + 1]) for p in polys for k in range(1, len(p) - 1)])]
    area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    rng = np.random.default_rng(seed)
    pick = tri[rng.choice(len(tri), n, p=area / area.sum())]
    a, b = np.sqrt(rng.random((n, 1))), rng.random((n, 1))
    return np.vstack([hull, pick[:, 0] * (1 - a) + pick[:, 1] * (a * (1 - b)) + pick[:, 2] * (a * b)])


def register_shape(S, objects, template, old_mesh, seed):
    """Remember that `objects` use the mesh of `template` instead of `old_mesh`."""
    new_mesh = template.data
    S.bsdf[new_mesh.name] = S.bsdf[old_mesh.name]
    S.hulls[new_mesh.name] = convex_hull_vertices(template)
    S.coms[new_mesh.name] = shell_centroid(template)
    S.samples[new_mesh.name] = area_samples(template, S.hulls[new_mesh.name], 2 * VISIBILITY_SAMPLES, seed)
    pts = S.samples[new_mesh.name]
    S.sample_neighbours[new_mesh.name] = np.linalg.norm(pts[:, None] - pts[None], axis=2) < GLIMPSE_RADIUS
    S.shape_swaps.append((objects, old_mesh, new_mesh))
    bpy.data.objects.remove(template, do_unlink=True)


def build_new_shapes(S, args, stl_dir):
    if S.looks["open_holder"]:
        holder = next(o for o in S.loose if o.name == "Slide_Holder")
        template = import_stl(stl_dir / OPEN_HOLDER_FILE)
        recenter_on_ground(template)
        template.data.materials.append(holder.data.materials[0])
        register_shape(S, [holder], template, holder.data, args.seed)
    if S.looks["skirted"]:
        tube = (S.tube_instances + S.loose_tubes)[0]
        for i in range(SKIRTED_EXTRA_TUBES):
            extra = S.loose_tubes[0].copy()
            extra.name = f"Glass_Tube.extra.{i:03d}"
            S.scene.collection.objects.link(extra)
            S.extra_tubes.append(extra)
        S.labelled += S.extra_tubes
        template = import_stl(stl_dir / SKIRTED_TUBE_FILE)
        co, _ = orient_tube(template)
        for mat in tube.data.materials:                     # slot 0 wall, slot 1 cap, as on the usual tube
            template.data.materials.append(mat)
        radial, middle = np.hypot(co[:, 0], co[:, 1]), 0.5 * co[:, 2].max()
        body_r = insertion_radius(co, middle)
        cap_z = float(co[(radial > body_r + CAP_MIN_STEP) & (co[:, 2] > middle), 2].min())
        bm = bmesh.new()                                    # close the cap from below, so its colour shows
        bm.from_mesh(template.data)
        bmesh.ops.create_circle(bm, cap_ends=True, segments=48, radius=body_r - 0.0002,
                                matrix=Matrix.Translation((0.0, 0.0, cap_z + 0.0005)))
        bm.to_mesh(template.data)
        bm.free()
        for p in template.data.polygons:
            p.material_index = int(p.center.z >= cap_z - 1e-5)
        log(f"skirted tube: body r {body_r * 1e3:.1f} mm, cap from z = {cap_z * 1e3:.1f} mm")
        register_shape(S, S.tube_instances + S.loose_tubes + S.extra_tubes, template, tube.data, args.seed)
    if S.looks["clear_rack"]:
        make_clear_rack_material(S)


def use_shapes(S, new):
    """Switch between the usual and the new meshes. The normal randomisation always runs on the
    usual ones, so it draws the same numbers and gives the same camera, lights and bench."""
    for objects, old_mesh, new_mesh in S.shape_swaps:
        for obj in objects:
            obj.data = new_mesh if new else old_mesh
    if not new:
        for obj in S.extra_tubes:
            set_hidden(obj, True)


def make_clear_rack_material(S):
    rack = next(o for o in S.loose if o.name == "Eppendorf_Rack")
    mat = bpy.data.materials.new("Eppendorf_Rack_clear_mat")
    mat.use_nodes = True
    mat.node_tree.nodes.clear()
    m = NodeMath(mat.node_tree)
    S.rack_nodes = {"tint": m.node("ShaderNodeRGB"), "milk": m.node("ShaderNodeValue"),
                    "rough": m.node("ShaderNodeValue"), "edge": m.node("ShaderNodeValue")}
    wall = thin_wall_shader(m, *(S.rack_nodes[k].outputs[0] for k in ("tint", "milk", "rough", "edge")))
    m.nt.links.new(wall, m.node("ShaderNodeOutputMaterial").inputs["Surface"])
    rack.data.materials[0] = mat


def randomize_rack_look(S, rng):
    tint = colorsys.hsv_to_rgb(rng.random(), rng.uniform(0.0, 0.08), rng.uniform(0.80, 0.97))
    for name, value in (("tint", (*tint, 1.0)), ("milk", rng.uniform(*RACK_MILK_RANGE)),
                        ("rough", rng.uniform(0.05, 0.25)), ("edge", rng.uniform(0.7, 1.2))):
        S.rack_nodes[name].outputs[0].default_value = value


def outline(obj, hull):
    """Convex outline of an object on the bench, seen from above (uses its current pose)."""
    M = np.array(Matrix.LocRotScale(obj.location, obj.rotation_euler, obj.scale), dtype=np.float64)
    xy = (hull @ M[:3, :3].T + M[:3, 3])[:, :2]
    return xy[convex_hull_2d(xy.tolist())]


def outline_clear(poly, others, clearance=LAYOUT_CLEARANCE):
    """True when the convex outline keeps `clearance` to all others (separating axis test)."""
    for other in others:
        for pts in (poly, other):
            edge = np.roll(pts, -1, axis=0) - pts
            axes = np.c_[edge[:, 1], -edge[:, 0]]
            length = np.linalg.norm(axes, axis=1)
            axes = axes[length > 1e-9] / length[length > 1e-9, None]
            a, b = poly @ axes.T, other @ axes.T
            gap = np.maximum(a.min(axis=0) - b.max(axis=0), b.min(axis=0) - a.max(axis=0))
            if gap.max() >= clearance:
                break
        else:
            return False
    return True


def hidden_fraction(S, obj, points):
    """(share of the object inside the image, share of that part covered by opaque objects)."""
    bpy.context.view_layer.update()
    M = np.array(obj.matrix_world, dtype=np.float64)
    pts = points @ M[:3, :3].T + M[:3, 3]
    uv, depth = S.projector.project(pts)
    inside = (depth > 0) & (uv.min(axis=1) > 0.0) & (uv.max(axis=1) < 1.0)
    if not inside.any():
        return 0.0, 1.0
    seen = visible_points(S, obj, pts[inside], bpy.context.evaluated_depsgraph_get())
    return float(inside.mean()), 1.0 - len(seen) / int(inside.sum())


def settle_loose_tubes(S):
    """--keep-tube-layout: the usual loose tubes keep their centre, pose, turn and roll. Only the
    height and the lying tilt change, so that the new model rests on the bench."""
    hull = S.hulls[S.loose_tubes[0].data.name]
    for obj in S.loose_tubes:
        if obj.hide_render:
            continue
        R = obj.rotation_euler.to_matrix()
        if obj["pose"] == "lying":                          # R = turn(Z) @ tilt(X) @ roll(Z), see random_rest_pose
            turn, roll = math.atan2(R[0][2], -R[1][2]), math.atan2(R[2][0], R[2][1])
            R = (Matrix.Rotation(turn, 3, "Z") @ Matrix.Rotation(math.pi / 2.0 + S.skirted_tilt, 3, "X")
                 @ Matrix.Rotation(roll, 3, "Z"))
        z, _radius, centre = rest_pose(hull, R)
        x, y = S.target_centres[obj.name]
        obj.rotation_euler = R.to_euler()
        obj.location = (x - centre[0], y - centre[1], z)


def randomize_layout(S, rng):
    """Place the new slide holder and all loose tubes again. Tube rack, Eppendorf rack and
    distractors stay where the normal randomisation put them. With --keep-tube-layout the loose
    tubes stay in their usual places too, and no tube is added."""
    if S.keep_tube_layout:
        settle_loose_tubes(S)
    bpy.context.view_layer.update()
    S.projector.refresh()
    slide_holder = next(o for o in S.loose if o.name == "Slide_Holder")
    tubes = S.loose_tubes + S.extra_tubes if S.looks["skirted"] and not S.keep_tube_layout else []
    moved = tubes + ([slide_holder] if S.looks["open_holder"] else [])
    hulls = {**S.hulls, **S.distractor_hulls}
    S.footprints = [outline(o, hulls[o.data.name]) for o in [S.holder] + S.loose + S.loose_tubes + S.distractors
                    if not o.hide_render and o not in moved]

    def try_pose(obj, location):
        obj.location = location
        poly = outline(obj, S.hulls[obj.data.name])
        return poly if outline_clear(poly, S.footprints) else None

    if S.looks["open_holder"] and not slide_holder.hide_render:
        x, y, _z = slide_holder.location
        reach = S.holder_radius + footprint_radius(slide_holder)
        for _ in range(200):
            poly = try_pose(slide_holder, (x, y, 0.0))      # first try: where the old one stood
            if poly is not None:
                S.footprints.append(poly)
                break
            angle, d = rng.uniform(0.0, 2.0 * math.pi), reach + rng.uniform(0.0, 2.0 * LOOSE_MAX_DIST)
            x, y = d * math.cos(angle), d * math.sin(angle)
            slide_holder.rotation_euler = (0.0, 0.0, rng.uniform(0.0, 2.0 * math.pi))
        else:
            set_hidden(slide_holder, True)
            log("open slide holder: no free space, left out")
    if not tubes:
        return

    for obj in tubes:
        set_hidden(obj, True)
    count = rng.randint(*SKIRTED_TUBE_COUNT_RANGE)
    S.loose_tube_requested, S.loose_tube_hidden = count, 0
    covers = [S.holder] + ([slide_holder] if slide_holder.get("look_solid") and not slide_holder.hide_render else [])
    name = tubes[0].data.name
    hull, com, points = S.hulls[name], S.coms[name], S.samples[name][-160:]
    for obj in rng.sample(tubes, count):
        pose = rng.choices([p for p, _ in SKIRTED_POSES], [w for _, w in SKIRTED_POSES])[0]
        cover = rng.choice(covers) if rng.random() < SKIRTED_HIDE_PROB else None
        placed = False
        for attempt in range(240):
            behind = cover is not None and attempt < 160    # then give up hiding, place it anywhere
            yaw, spin = rng.uniform(0.0, 2.0 * math.pi), rng.uniform(0.0, 2.0 * math.pi)
            rotation = Matrix.Rotation(yaw, 3, "Z")
            if pose == "lying":
                rotation = rotation @ Matrix.Rotation(math.pi / 2.0 + S.skirted_tilt, 3, "X") @ Matrix.Rotation(spin, 3, "Z")
            elif pose == "inverted":
                rotation = rotation @ Matrix.Rotation(math.pi, 3, "X")
            z, radius, centre = rest_pose(hull, rotation)
            if behind:                                      # on the far side of the cover, seen from the camera
                away = math.atan2(cover.location.y - S.cam.location.y, cover.location.x - S.cam.location.x)
                angle, d = away + rng.uniform(-1.2, 1.2), rng.uniform(0.02, 0.18)
                x, y = cover.location.x + d * math.cos(angle), cover.location.y + d * math.sin(angle)
            else:
                angle, d = rng.uniform(0.0, 2.0 * math.pi), rng.uniform(0.03, S.holder_radius + SKIRTED_MAX_DIST)
                x, y = d * math.cos(angle), d * math.sin(angle)
            obj.rotation_euler = rotation.to_euler()
            poly = try_pose(obj, (x - centre[0], y - centre[1], z))
            if poly is None:
                continue
            set_hidden(obj, False)
            in_frame, hidden = hidden_fraction(S, obj, points)
            low, high = SKIRTED_HIDDEN_RANGE if behind else (0.0, SKIRTED_HIDDEN_RANGE[1])
            if in_frame >= 0.5 and low <= hidden <= high:
                placed = True
                break
            set_hidden(obj, True)
        if not placed:
            S.loose_tube_hidden += 1
            continue
        obj["pose"] = pose
        S.footprints.append(poly)


def build_optional_looks(S, args, stl_dir):
    S.looks = {"tubes": args.realistic_tubes, "slide_holder": args.solid_slide_holder, "slide": args.glass_slide,
               "open_holder": args.open_slide_holder, "skirted": args.skirted_tubes, "clear_rack": args.clear_rack}
    S.keep_tube_layout = args.keep_tube_layout
    S.shape_swaps, S.extra_tubes, S.footprints, S.see_through_steps = [], [], None, 8
    S.sample_neighbours = {}
    if not any(S.looks.values()):
        return
    build_new_shapes(S, args, stl_dir)
    use_shapes(S, True)
    if S.looks["skirted"]:
        name = S.loose_tubes[0].data.name
        S.skirted_tilt = lying_tilt(S.hulls[name], S.coms[name], 0.0)
    if S.looks["open_holder"] or S.looks["skirted"] or S.looks["clear_rack"]:
        S.see_through_steps = 64                            # a ray along the rack crosses many wells
    if S.looks["tubes"]:
        tube = (S.tube_instances + S.loose_tubes)[0]
        co = mesh_arrays(tube)[0]
        caps = [p.vertices for p in tube.data.polygons if p.material_index == 1]
        cap_z = float(co[np.concatenate([np.array(v) for v in caps]), 2].min()) if caps else float(co[:, 2].max())
        make_realistic_tube_material(tube, cap_z)
    if S.looks["slide_holder"]:
        S.slide_holder = next(o for o in S.loose if o.name == "Slide_Holder")
        S.slide_holder["look_solid"] = True                 # opaque for the visibility rays too
    if S.looks["slide"]:
        make_glass_slide(S)
        if S.glass_slide in S.labelled:
            raise AssertionError("The glass slide must not be labelled")
    if S.scene.render.engine == "CYCLES":
        # each thin wall uses one transparent bounce; a view along the clear rack crosses many
        S.scene.cycles.transparent_max_bounces = 96 if S.looks["clear_rack"] else 32
    # Data passes skip surfaces that are more transparent than this; 0 = always the first surface.
    S.scene.view_layers[0].pass_alpha_threshold = 0.0


def randomize_optional_looks(S, look_seed):
    """Runs after the normal randomisation. One generator per option, seeded by name, so an
    option looks the same alone and together with the others."""
    use_shapes(S, True)
    if S.looks["open_holder"] or S.looks["skirted"]:
        randomize_layout(S, random.Random(f"{look_seed}:layout"))
    if S.looks["clear_rack"]:
        randomize_rack_look(S, random.Random(f"{look_seed}:rack"))
    if S.looks["tubes"]:
        randomize_tube_look(S, random.Random(f"{look_seed}:tubes"))
    if S.looks["slide_holder"]:
        randomize_slide_holder_look(S, random.Random(f"{look_seed}:slide_holder"))
    if S.looks["slide"]:
        randomize_glass_slide(S, random.Random(f"{look_seed}:slide"))
    if any(S.looks.values()):
        bpy.context.view_layer.update()


# =============================================================================== #
# 5. SCENE BUILD                                                                  #
# =============================================================================== #

def build_scene(args, stl_dir):
    S = SimpleNamespace(lights=[], image_cache={}, bsdf={}, label_mode=args.label_mode)
    reset_scene()
    S.scene = bpy.context.scene

    # ---- import -----------------------------------------------------------------
    holder, tube, loose = None, None, []
    for spec in OBJECT_SPECS:
        path = stl_dir / spec["file"]
        if not path.exists():
            raise FileNotFoundError(path)
        obj = import_stl(path, spec.get("pre_rotate_deg", (0.0, 0.0, 0.0)))
        obj.name = spec["name"]
        obj["class_id"] = spec["class_id"]
        obj["material_kind"] = spec["material"]
        mat, bsdf = make_material(f"{spec['name']}_mat", spec["material"])
        obj.data.materials.append(mat)
        S.bsdf[obj.data.name] = bsdf                        # keyed by mesh so instances share it
        log(f"imported {spec['file']:<22} -> class {spec['class_id']} '{spec['name']}' "
            f"({len(obj.data.vertices)} verts, {spec['material']})")
        if spec["role"] == "holder":
            holder = obj
        elif spec["role"] == "tube":
            tube = obj
        else:
            loose.append(obj)
    if holder is None or tube is None:
        raise RuntimeError("OBJECT_SPECS needs exactly one 'holder' and one 'tube' role")

    S.distractor_groups = []
    S.distractors = []
    S.distractor_hulls = {}
    for spec in DISTRACTOR_SPECS:
        path = stl_dir / spec["file"]
        if not path.exists():
            raise FileNotFoundError(path)
        obj = import_stl(path)
        bounds = mesh_bounds(obj)
        dims = (bounds[1] - bounds[0]) * 1000.0
        log(f"imported distractor {spec['file']} bbox {dims[0]:.1f} x {dims[1]:.1f} x {dims[2]:.1f} mm")
        _, rotation = longest_axis_rotation(dims)
        obj.data.transform(rotation)
        recenter_on_ground(obj)
        obj.name = spec["name"]
        obj["material_kind"] = "glass"
        obj["distractor"] = True
        mat, bsdf = make_material(f"{spec['name']}_mat", "translucent")
        obj.data.materials.append(mat)
        S.bsdf[obj.data.name] = bsdf
        S.distractor_hulls[obj.data.name] = convex_hull_vertices(obj)
        instances = [obj]
        for i in range(1, 6):
            inst = obj.copy()
            inst.data = obj.data
            inst.name = f"{spec['name']}.{i:03d}"
            S.scene.collection.objects.link(inst)
            instances.append(inst)
        for inst in instances:
            inst["material_kind"] = "glass"
            inst["distractor"] = True
            set_hidden(inst, True)
        S.distractor_groups.append(instances)
        S.distractors.extend(instances)

    # ---- orientation + assembly ---------------------------------------------------
    tube_co, S.tube_radius = orient_tube(tube)
    add_cap_material(S, tube)
    holes = orient_holder(holder, tube_co)
    for obj in loose:
        recenter_on_ground(obj)
    S.holes = [h for h in holes if h["fits"]]
    if S.holes:
        S.tube_instances = [tube]
        for i in range(1, len(S.holes)):                    # linked duplicates share the mesh/material
            inst = tube.copy()
            inst.data = tube.data
            inst.name = f"{tube.name}.{i:03d}"
            S.scene.collection.objects.link(inst)
            S.tube_instances.append(inst)
    else:
        log("WARNING: no hole fits the tube body - the tube will stand loose on the bench instead")
        S.tube_instances = []
        loose.append(tube)
    S.holder, S.loose = holder, loose
    S.holder_radius = footprint_radius(holder)
    S.loose_radius = {o.name: footprint_radius(o) for o in loose}
    S.loose_tubes = []
    for i in range(3):
        inst = tube.copy()
        inst.data = tube.data
        inst.name = f"Glass_Tube.loose.{i:03d}"
        inst["class_id"] = 1
        inst["material_kind"] = "glass"
        S.scene.collection.objects.link(inst)
        set_hidden(inst, True)
        S.loose_tubes.append(inst)
    S.labelled = [holder] + S.tube_instances + loose + S.loose_tubes
    if any(obj in S.labelled for obj in S.distractors):
        raise AssertionError("Distractors must not be labelled")
    S.hulls = {o.data.name: convex_hull_vertices(o) for o in S.labelled}
    S.coms = {o.data.name: shell_centroid(o) for o in S.labelled + S.distractors}
    S.samples = {o.data.name: surface_samples(o, S.hulls[o.data.name], VISIBILITY_SAMPLES, args.seed)
                 for o in S.labelled}

    # ---- environment --------------------------------------------------------------
    make_bench(S)
    make_world(S)
    make_camera(S)
    setup_render(S, args)
    S.textures = list_images(args.textures_dir, IMAGE_EXTS)
    S.hdris = list_images(args.hdri_dir, HDRI_EXTS)
    log(f"bench textures: {len(S.textures)}, HDRIs: {len(S.hdris)} (procedural backgrounds are used when none)")
    S.projector = Projector(S.scene, S.cam)
    build_optional_looks(S, args, stl_dir)
    return S


# =============================================================================== #
# 6. PER-FRAME DOMAIN RANDOMISATION                                               #
# =============================================================================== #

def random_light_color(rng):
    """Mostly near-white with random colour temperature; sometimes a strongly tinted lamp."""
    sat = rng.uniform(0.0, 0.12) if rng.random() < 0.8 else rng.uniform(0.25, 0.6)
    return colorsys.hsv_to_rgb(rng.random(), sat, 1.0)


def hsv(h, s, v):
    """HSV -> linear RGB with the value capped so nothing in the background is near-white."""
    return colorsys.hsv_to_rgb(h % 1.0, min(max(s, 0.0), 1.0), min(max(v, 0.0), MAX_ALBEDO))


def random_surface_color(rng):
    sat = rng.uniform(0.0, 0.5) if rng.random() < 0.7 else rng.uniform(0.5, 1.0)
    return hsv(rng.random(), sat, rng.uniform(0.15, MAX_ALBEDO))


def random_plastic_color(rng):
    return rng.choice(PLASTIC_PALETTE) if rng.random() < 0.8 else random_surface_color(rng)


def relink(links, socket_in, socket_out):
    """Make `socket_out` the only thing driving `socket_in`."""
    for link in list(socket_in.links):
        links.remove(link)
    links.new(socket_out, socket_in)


def unlink(links, socket_in):
    for link in list(socket_in.links):
        links.remove(link)


def set_ramp(ramp, colors, positions=(0.0, 0.5, 1.0), interpolation="LINEAR"):
    """Program the 3-stop ColorRamp (colours are RGB tuples)."""
    ramp.color_ramp.interpolation = interpolation
    for el, pos, col in zip(ramp.color_ramp.elements, positions, colors):
        el.position = pos
        el.color = (*col, 1.0)


def set_hidden(obj, hidden):
    """Hide from the render AND from ray casts (hide_render alone still occludes rays)."""
    obj.hide_render = hidden
    obj.hide_viewport = hidden


def clear_lights(S):
    for ob in S.lights:
        data = ob.data
        bpy.data.objects.remove(ob, do_unlink=True)
        bpy.data.lights.remove(data)
    S.lights = []


def spawn_lights(S, rng):
    """1-3 point lights on a dome above the bench.

    One power budget is drawn per frame and split between the lights with random weights,
    then each light is scaled by distance^2 so its contribution at the bench matches the
    budget regardless of where it sits. The total illumination is therefore bounded by
    LIGHT_TOTAL_POWER_RANGE_W no matter how many lights there are.
    """
    clear_lights(S)
    n = rng.randint(*NUM_LIGHTS_RANGE)
    budget = rng.uniform(*LIGHT_TOTAL_POWER_RANGE_W)
    weights = [rng.uniform(0.3, 1.0) for _ in range(n)]
    for i, w in enumerate(weights):
        elev = math.radians(rng.uniform(*LIGHT_ELEV_RANGE_DEG))
        azim = rng.uniform(0.0, 2.0 * math.pi)
        dist = rng.uniform(*LIGHT_DIST_RANGE)
        ld = bpy.data.lights.new(f"RandLight{i}", "POINT")
        ld.energy = budget * (w / sum(weights)) * (dist / 0.8) ** 2
        ld.color = random_light_color(rng)
        ld.shadow_soft_size = rng.uniform(*LIGHT_RADIUS_RANGE)
        ob = bpy.data.objects.new(ld.name, ld)
        ob.location = (dist * math.cos(elev) * math.cos(azim),
                       dist * math.cos(elev) * math.sin(azim),
                       dist * math.sin(elev))
        S.scene.collection.objects.link(ob)
        S.lights.append(ob)


def randomize_bench(S, rng):
    """Give the bench a fresh procedural (or image) texture. Never a flat colour.

    Texture coordinates are 'Generated' (0..1 across the 4 m plane), so a texture scale of
    40 means ~40 repetitions over the plane, i.e. a ~10 cm feature size.
    """
    b = S.bench
    families = ["wood", "metal", "noise", "tiles", "grain"] + (["image"] if S.textures else [])
    weights = [2.0, 1.5, 2.0, 1.5, 1.5] + ([3.0] if S.textures else [])
    family = rng.choices(families, weights)[0]
    scale, metallic, rough = (1.0, 1.0, 1.0), 0.0, rng.uniform(0.3, 0.8)
    color_out, height_out = b.ramp.outputs["Color"], None

    if family == "wood":                                    # planks: distorted bands in two tones
        b.wave.wave_type, b.wave.bands_direction = "BANDS", "X"
        b.wave.wave_profile = rng.choice(["SIN", "SAW"])
        set_input(b.wave, ["Scale"], rng.uniform(15.0, 60.0))
        set_input(b.wave, ["Distortion"], rng.uniform(3.0, 12.0))
        set_input(b.wave, ["Detail"], rng.uniform(2.0, 8.0))
        set_input(b.wave, ["Detail Scale"], rng.uniform(1.0, 3.0))
        set_input(b.wave, ["Phase Offset"], rng.uniform(0.0, 100.0))
        hue = rng.uniform(0.04, 0.11)
        sat = rng.uniform(0.3, 0.75) if rng.random() < 0.8 else rng.uniform(0.0, 0.15)   # bleached/grey wood
        dark, light = rng.uniform(0.05, 0.3), rng.uniform(0.3, 0.75)
        set_ramp(b.ramp, [hsv(hue, sat, dark), hsv(hue + rng.uniform(-0.02, 0.02), sat * 0.8, (dark + light) / 2),
                          hsv(hue, sat, light)])
        height_out, scale, rough = b.wave.outputs["Fac"], (1.0, rng.uniform(1.0, 3.0), 1.0), rng.uniform(0.3, 0.65)
    elif family == "metal":                                 # brushed metal: noise stretched along one axis
        set_input(b.noise, ["Scale"], rng.uniform(5.0, 30.0))
        set_input(b.noise, ["Detail"], rng.uniform(10.0, 16.0))
        set_input(b.noise, ["Roughness"], rng.uniform(0.6, 0.9))
        set_input(b.noise, ["Distortion"], 0.0)
        hue, tint, grey = rng.random(), rng.uniform(0.0, 0.08), rng.uniform(0.3, 0.7)
        set_ramp(b.ramp, [hsv(hue, tint, grey - 0.12), hsv(hue, tint, grey), hsv(hue, tint, grey + 0.12)])
        height_out, scale = b.noise.outputs["Fac"], (1.0, rng.uniform(30.0, 80.0), 1.0)
        metallic, rough = rng.uniform(0.7, 1.0), rng.uniform(0.15, 0.45)
    elif family == "noise":                                 # speckle / terrazzo / mottled paint
        if rng.random() < 0.5:
            set_input(b.noise, ["Scale"], rng.uniform(10.0, 120.0))
            set_input(b.noise, ["Detail"], rng.uniform(5.0, 15.0))
            set_input(b.noise, ["Roughness"], rng.uniform(0.4, 0.9))
            set_input(b.noise, ["Distortion"], rng.uniform(0.0, 3.0))
            height_out = b.noise.outputs["Fac"]
        else:
            b.voronoi.feature = rng.choice(["F1", "SMOOTH_F1", "DISTANCE_TO_EDGE"])
            set_input(b.voronoi, ["Scale"], rng.uniform(20.0, 150.0))
            set_input(b.voronoi, ["Randomness"], rng.uniform(0.6, 1.0))
            height_out = b.voronoi.outputs["Distance"]
        set_ramp(b.ramp, [random_surface_color(rng) for _ in range(3)],
                 interpolation=rng.choice(["LINEAR", "CONSTANT", "EASE"]))
    elif family == "tiles":                                 # floor tiles / bricks with mortar lines
        set_input(b.brick, ["Scale"], rng.uniform(5.0, 25.0))
        set_input(b.brick, ["Mortar Size"], rng.uniform(0.01, 0.05))
        set_input(b.brick, ["Mortar Smooth"], rng.uniform(0.0, 0.5))
        set_input(b.brick, ["Bias"], rng.uniform(-0.3, 0.3))
        set_input(b.brick, ["Brick Width"], rng.uniform(0.3, 0.8))
        set_input(b.brick, ["Row Height"], rng.uniform(0.15, 0.5))
        b.brick.offset, b.brick.squash = rng.choice([0.0, 0.5]), rng.choice([1.0, 1.0, 2.0])
        c = random_surface_color(rng)
        set_input(b.brick, ["Color1"], (*c, 1.0))
        set_input(b.brick, ["Color2"], (*[min(v * rng.uniform(0.7, 1.3), MAX_ALBEDO) for v in c], 1.0))
        set_input(b.brick, ["Mortar"], (*hsv(0.0, 0.0, rng.uniform(0.05, 0.3)), 1.0))
        color_out, height_out, rough = b.brick.outputs["Color"], b.brick.outputs["Fac"], rng.uniform(0.2, 0.6)
    elif family == "grain":                                 # near-plain bench with fine grain
        set_input(b.noise, ["Scale"], rng.uniform(60.0, 400.0))
        set_input(b.noise, ["Detail"], rng.uniform(3.0, 8.0))
        set_input(b.noise, ["Roughness"], rng.uniform(0.4, 0.8))
        set_input(b.noise, ["Distortion"], 0.0)
        c, d = random_surface_color(rng), rng.uniform(0.05, 0.2)
        set_ramp(b.ramp, [[v * (1 - d) for v in c], c, [min(v * (1 + d), MAX_ALBEDO) for v in c]])
        height_out = b.noise.outputs["Fac"]
    else:                                                   # photo texture from --textures-dir
        b.image.image = load_image(S, rng.choice(S.textures))
        s = rng.uniform(1.0, 6.0)
        set_input(b.noise, ["Scale"], rng.uniform(100.0, 300.0))
        color_out, height_out, scale = b.image.outputs["Color"], b.noise.outputs["Fac"], (s, s, 1.0)

    b.mapping.inputs["Scale"].default_value = scale
    b.mapping.inputs["Rotation"].default_value = (0.0, 0.0, rng.uniform(0.0, 2.0 * math.pi))
    relink(b.links, b.ramp.inputs["Fac"], height_out)
    relink(b.links, b.bump.inputs["Height"], height_out)
    relink(b.links, b.bsdf.inputs["Base Color"], color_out)
    set_input(b.bump, ["Strength"], rng.uniform(0.05, 0.35))
    set_input(b.bump, ["Distance"], rng.uniform(0.01, 0.1))
    set_input(b.bsdf, ["Roughness"], rough)
    set_input(b.bsdf, ["Metallic"], metallic)


def randomize_world(S, rng):
    w = S.world
    unlink(w.links, w.bg.inputs["Color"])
    if S.hdris and rng.random() < 0.6:
        w.env.image = load_image(S, rng.choice(S.hdris))
        w.mapping.inputs["Rotation"].default_value = (0.0, 0.0, rng.uniform(0.0, 2.0 * math.pi))
        w.links.new(w.env.outputs["Color"], w.bg.inputs["Color"])
        w.bg.inputs["Strength"].default_value = rng.uniform(0.3, 1.0)
    else:                                                   # mottled two-colour gradient, never flat
        set_input(w.noise, ["Scale"], rng.uniform(1.0, 6.0))
        set_input(w.noise, ["Detail"], rng.uniform(2.0, 6.0))
        set_input(w.noise, ["Distortion"], rng.uniform(0.0, 1.0))
        w.mapping.inputs["Rotation"].default_value = (0.0, 0.0, rng.uniform(0.0, 2.0 * math.pi))
        c1, c2 = random_surface_color(rng), random_surface_color(rng)
        set_ramp(w.ramp, [c1, [(a + b) / 2 for a, b in zip(c1, c2)], c2])
        w.links.new(w.ramp.outputs["Color"], w.bg.inputs["Color"])
        w.bg.inputs["Strength"].default_value = rng.uniform(*WORLD_STRENGTH_RANGE)


def randomize_materials(S, rng):
    seen = set()
    for obj in S.labelled + S.distractors:
        key = obj.data.name
        if key in seen:
            continue
        seen.add(key)
        bsdf = S.bsdf[key]
        if obj.get("distractor"):
            if rng.random() < 0.3:
                tint = [rng.uniform(0.9, 1.0) for _ in range(3)]
                roughness = rng.uniform(0.0, 0.1)
            else:
                tint = colorsys.hsv_to_rgb(rng.random(), rng.uniform(0.05, 0.3), rng.uniform(0.85, 1.0))
                roughness = rng.uniform(0.25, 0.6)
            set_input(bsdf, ["Base Color"], (*tint, 1.0))
            set_input(bsdf, ["Roughness"], roughness)
        elif obj["material_kind"] == "plastic":
            set_input(bsdf, ["Base Color"], (*random_plastic_color(rng), 1.0))
            set_input(bsdf, ["Roughness"], rng.uniform(0.35, 0.75))
        else:                                               # glass: clear or a faint tint
            tint = [rng.uniform(0.9, 1.0) for _ in range(3)] if rng.random() < 0.3 else [1.0, 1.0, 1.0]
            set_input(bsdf, ["Base Color"], (*tint, 1.0))
            set_input(bsdf, ["Roughness"], rng.uniform(0.0, 0.1))
    if S.cap_ramp is not None:
        colors = rng.sample(CAP_PALETTE, len(S.cap_ramp.color_ramp.elements))
        for el, col in zip(S.cap_ramp.color_ramp.elements, colors):
            el.color = (*(min(1.0, c * rng.uniform(0.85, 1.1)) for c in col), 1.0)
        set_input(S.cap_bsdf, ["Roughness"], rng.uniform(0.3, 0.6))


def lying_tilt(hull, com, spin):
    """Tilt about the horizontal axis at which an object lying on its side really rests.

    A body whose ends differ in width (a tube with a wide cap and a pointed tip) does not lie
    with its axis horizontal: it settles where its centre of mass is lowest. For each tilt
    phi the lowest hull point touches the bench, so the COM height is
    h(phi) = z_com(phi) - min_i z_i(phi); the stable resting tilt minimises h.
    """
    spin_m = Matrix.Rotation(spin, 3, "Z")
    best_phi, best_h = 0.0, None
    for phi in np.radians(np.arange(-LYING_TILT_RANGE_DEG, LYING_TILT_RANGE_DEG + 1e-9, 0.25)):
        R = np.array(Matrix.Rotation(math.pi / 2.0 + phi, 3, "X") @ spin_m, dtype=np.float64)
        h = (R @ com)[2] - (hull @ R.T)[:, 2].min()
        if best_h is None or h < best_h - 1e-9:
            best_phi, best_h = float(phi), h
    return best_phi


def rest_pose(hull_pts_local, R):
    rotated = np.asarray(hull_pts_local, dtype=np.float64) @ np.asarray(R, dtype=np.float64).T
    lo, hi = rotated[:, :2].min(axis=0), rotated[:, :2].max(axis=0)
    centre = (lo + hi) / 2.0
    radius = np.hypot(rotated[:, 0] - centre[0], rotated[:, 1] - centre[1]).max()
    return float(-rotated[:, 2].min()), float(radius), (float(centre[0]), float(centre[1]))


def random_rest_pose(obj, hull, rng, lying_probability, com=None, stand_inverted=False):
    """Lying (physically tilted when `com` is given) or standing; `stand_inverted` stands the
    object upside down, for tubes that can only stand on their flat cap."""
    yaw = rng.uniform(0.0, 2.0 * math.pi)
    if rng.random() < lying_probability:
        spin = rng.uniform(0.0, 2.0 * math.pi)
        tilt = lying_tilt(hull, com, spin) if com is not None else 0.0
        rotation = (Matrix.Rotation(yaw, 3, "Z") @ Matrix.Rotation(math.pi / 2.0 + tilt, 3, "X")
                    @ Matrix.Rotation(spin, 3, "Z"))
        pose = "lying"
    elif stand_inverted:
        rotation = Matrix.Rotation(yaw, 3, "Z") @ Matrix.Rotation(math.pi, 3, "X")
        pose = "inverted"
    else:
        rotation = Matrix.Rotation(yaw, 3, "Z")
        pose = "upright"
    z_offset, radius, centre = rest_pose(hull, rotation)
    obj.rotation_euler = rotation.to_euler()
    return z_offset, radius, centre, pose


def circles_clear(x, y, radius, placed, clearance):
    return all(math.hypot(x - px, y - py) > radius + pr + clearance for px, py, pr in placed)


def place_objects(S, rng):
    """Yaw the holder, fill a random subset of its holes, and place loose objects and tubes."""
    yaw = rng.uniform(0.0, 2.0 * math.pi)
    S.holder.rotation_euler = (0.0, 0.0, yaw)
    S.holder.location = (0.0, 0.0, 0.0)
    S.holder["pose"] = "upright"
    yaw_m = Matrix.Rotation(yaw, 4, "Z")
    S.target_radii = {S.holder.name: S.holder_radius}
    S.target_centres = {S.holder.name: (0.0, 0.0)}

    if S.tube_instances:
        chosen = [h for h in S.holes if rng.random() < HOLE_FILL_PROB]   # may be empty: empty rack
        S.holes_filled = len(chosen)
        for inst in S.tube_instances:
            set_hidden(inst, True)
        for inst, hole in zip(S.tube_instances, chosen):
            clearance = max(hole["radius"] - hole["tube_r"], 0.0) * 0.7   # keep the tube off the wall
            ang, d = rng.uniform(0.0, 2.0 * math.pi), rng.uniform(0.0, clearance)
            local = Vector((hole["center"][0] + d * math.cos(ang),
                            hole["center"][1] + d * math.sin(ang),
                            hole["floor_z"]))                            # rests on the hole floor
            inst.location = yaw_m @ local
            inst.rotation_euler = (0.0, 0.0, rng.uniform(0.0, 2.0 * math.pi))
            inst["pose"] = "hole"
            set_hidden(inst, False)
            S.target_radii[inst.name] = S.tube_radius
            S.target_centres[inst.name] = (inst.location.x, inst.location.y)

    placed = [(0.0, 0.0, S.holder_radius)]
    for obj in S.loose:
        r = S.loose_radius[obj.name]
        if rng.random() > LOOSE_PRESENT_PROB:
            set_hidden(obj, True)
            continue
        x = y = 0.0
        for _ in range(60):                                 # rejection sampling against overlaps
            ang = rng.uniform(0.0, 2.0 * math.pi)
            d = rng.uniform(S.holder_radius + r + 0.01, S.holder_radius + r + LOOSE_MAX_DIST)
            x, y = d * math.cos(ang), d * math.sin(ang)
            if all(math.hypot(x - px, y - py) > r + pr + 0.01 for px, py, pr in placed):
                break
        placed.append((x, y, r))
        obj.location = (x, y, 0.0)
        obj.rotation_euler = (0.0, 0.0, rng.uniform(0.0, 2.0 * math.pi))
        obj["pose"] = "upright"
        set_hidden(obj, False)
        S.target_radii[obj.name] = r
        S.target_centres[obj.name] = (x, y)

    for obj in S.loose_tubes:
        set_hidden(obj, True)
    tube_count = rng.randint(*LOOSE_TUBE_COUNT_RANGE)
    S.loose_tube_requested = tube_count
    S.loose_tube_hidden = 0
    for obj in rng.sample(S.loose_tubes, tube_count):
        hull = S.hulls[obj.data.name]
        z, radius, centre, pose = random_rest_pose(obj, hull, rng, LOOSE_TUBE_LYING_PROB,
                                                   com=S.coms[obj.data.name], stand_inverted=True)
        placed_ok = False
        for _ in range(60):
            angle = rng.uniform(0.0, 2.0 * math.pi)
            distance = rng.uniform(S.holder_radius + radius + 0.005,
                                   S.holder_radius + radius + LOOSE_TUBE_MAX_DIST)
            x, y = distance * math.cos(angle), distance * math.sin(angle)
            if circles_clear(x, y, radius, placed, 0.003):
                placed_ok = True
                break
        if not placed_ok:
            S.loose_tube_hidden += 1
            continue
        obj.location = (x - centre[0], y - centre[1], z)
        obj["pose"] = pose
        set_hidden(obj, False)
        placed.append((x, y, radius))
        S.target_radii[obj.name] = radius
        S.target_centres[obj.name] = (x, y)
    S.placed = placed


def place_camera(S, rng):
    """Random point on a dome around the holder, looking at (a jittered) holder centre."""
    j = CAM_TARGET_JITTER
    target = Vector((rng.uniform(-j, j), rng.uniform(-j, j), rng.uniform(0.0, 0.06)))
    elev = math.radians(rng.uniform(*CAM_ELEV_RANGE_DEG))
    azim = rng.uniform(0.0, 2.0 * math.pi)
    dist = rng.uniform(*CAM_DIST_RANGE)
    S.cam.location = target + Vector((dist * math.cos(elev) * math.cos(azim),
                                      dist * math.cos(elev) * math.sin(azim),
                                      dist * math.sin(elev)))
    look = (target - S.cam.location).normalized()
    roll = Quaternion((0.0, 0.0, 1.0), math.radians(rng.uniform(-CAM_ROLL_MAX_DEG, CAM_ROLL_MAX_DEG)))
    S.cam.rotation_euler = (look.to_track_quat("-Z", "Y") @ roll).to_euler()   # roll about the view axis
    S.cam.data.lens = rng.uniform(*CAM_LENS_RANGE_MM)
    S.scene.view_settings.exposure = rng.uniform(*EXPOSURE_RANGE_EV)


def place_distractors(S, rng):
    for obj in S.distractors:
        set_hidden(obj, True)
    count = rng.randint(*DISTRACTOR_COUNT_RANGE)
    S.distractor_requested = count
    S.distractor_hidden = 0
    available = [list(group) for group in S.distractor_groups]
    for _ in range(count):
        group = rng.choice([items for items in available if items])
        obj = group.pop(rng.randrange(len(group)))
        hull = S.distractor_hulls[obj.data.name]
        z, radius, centre, pose = random_rest_pose(obj, hull, rng, DISTRACTOR_LYING_PROB,
                                                   com=S.coms[obj.data.name])
        placed_ok = False
        if rng.random() < DISTRACTOR_HINDER_PROB:
            targets = [target for target in S.labelled
                       if not target.hide_render and target.name in S.target_radii]
            if targets:
                target = rng.choice(targets)
                tx, ty = S.target_centres[target.name]
                dx, dy = S.cam.location.x - tx, S.cam.location.y - ty
                length = math.hypot(dx, dy)
                if length < 1e-9:
                    angle = rng.uniform(0.0, 2.0 * math.pi)
                    dx, dy = math.cos(angle), math.sin(angle)
                else:
                    dx, dy = dx / length, dy / length
                gap = rng.uniform(0.002, 0.03)
                lateral = rng.uniform(-0.5, 0.5) * S.target_radii[target.name]
                x = tx + dx * (S.target_radii[target.name] + radius + gap) - dy * lateral
                y = ty + dy * (S.target_radii[target.name] + radius + gap) + dx * lateral
                placed_ok = circles_clear(x, y, radius, S.placed, 0.003)
        if not placed_ok:
            for _ in range(60):
                angle = rng.uniform(0.0, 2.0 * math.pi)
                distance = rng.uniform(S.holder_radius + radius + 0.005,
                                       S.holder_radius + radius + DISTRACTOR_MAX_DIST)
                x, y = distance * math.cos(angle), distance * math.sin(angle)
                if circles_clear(x, y, radius, S.placed, 0.003):
                    placed_ok = True
                    break
        if not placed_ok:
            S.distractor_hidden += 1
            continue
        obj.location = (x - centre[0], y - centre[1], z)
        obj["pose"] = pose
        set_hidden(obj, False)
        S.placed.append((x, y, radius))


def randomize_frame(S, rng):
    use_shapes(S, False)                                    # does nothing unless a new shape is on
    place_objects(S, rng)
    place_camera(S, rng)
    place_distractors(S, rng)
    randomize_materials(S, rng)
    randomize_bench(S, rng)
    randomize_world(S, rng)
    spawn_lights(S, rng)
    bpy.context.view_layer.update()                         # make every matrix_world current


# =============================================================================== #
# 7. YOLOv8-OBB LABELS                                                            #
# =============================================================================== #

class Projector:
    """Vectorised twin of bpy_extras.object_utils.world_to_camera_view for perspective cameras.

    Returns normalised image coordinates with x to the right and y DOWN (image convention,
    which is what YOLO expects) plus the depth of every point along the view axis.
    """

    def __init__(self, scene, cam):
        self.scene, self.cam = scene, cam

    def refresh(self):
        f = self.cam.data.view_frame(scene=self.scene)      # sensor frame corners in camera space
        self.depth = -f[0].z
        self.x0, self.x1, self.y0, self.y1 = f[2].x, f[1].x, f[1].y, f[0].y
        self.view = np.array(self.cam.matrix_world.normalized().inverted(), dtype=np.float64)

    def project(self, pts_world):
        local = np.c_[pts_world, np.ones(len(pts_world))] @ self.view.T
        depth = -local[:, 2]                                # Blender cameras look down -Z
        with np.errstate(divide="ignore", invalid="ignore"):
            s = depth / self.depth                          # frame grows linearly with depth
            u = (local[:, 0] - self.x0 * s) / ((self.x1 - self.x0) * s)
            v = (local[:, 1] - self.y0 * s) / ((self.y1 - self.y0) * s)
        return np.c_[u, 1.0 - v], depth

    def pixel_centres(self, pts_world, distance=10.0):
        """Far points on the rays through the centres of the pixels that `pts_world` fall in."""
        r = self.scene.render
        size = np.array([r.resolution_x, r.resolution_y], dtype=np.float64)
        uv = (np.floor(self.project(pts_world)[0] * size) + 0.5) / size
        rays = np.c_[self.x0 + uv[:, 0] * (self.x1 - self.x0), self.y0 + (1.0 - uv[:, 1]) * (self.y1 - self.y0),
                     np.full(len(uv), -self.depth)]
        rays *= distance / np.linalg.norm(rays, axis=1, keepdims=True)
        M = np.array(self.cam.matrix_world.normalized(), dtype=np.float64)
        return rays @ M[:3, :3].T + M[:3, 3]

    def self_test(self, pts_world):
        """Max deviation from Blender's reference implementation (should be ~1e-7)."""
        uv, _ = self.project(pts_world)
        ref = np.array([world_to_camera_view(self.scene, self.cam, Vector(p))[:2] for p in pts_world])
        ref[:, 1] = 1.0 - ref[:, 1]
        return float(np.abs(uv - ref).max())


def visible_mask(S, obj, pts_world, depsgraph, must_hit=False):
    """True for the points of `obj` whose line of sight to the camera is not blocked by an opaque
    object. Glass objects are stepped through (S.see_through_steps surfaces, usually 8) except
    their opaque faces (material slot > 0, e.g. a tube's plastic cap); hitting `obj` itself
    counts as visible because that ray still lands inside the object's visible silhouette.
    With `must_hit` the ray has to meet `obj`; a free line of sight is not enough."""
    cam_pos = S.cam.matrix_world.translation
    seen = np.zeros(len(pts_world), dtype=bool)
    for i, p in enumerate(pts_world):
        target = Vector(p)
        origin = cam_pos.copy()
        direction = target - origin
        remaining = direction.length - 1e-4                 # stop just short of the point itself
        direction.normalize()
        ok = False
        for _ in range(S.see_through_steps):
            hit, loc, _n, face, hit_obj, _m = S.scene.ray_cast(depsgraph, origin, direction, distance=remaining)
            if not hit or hit_obj.name == obj.name:
                ok = hit or not must_hit
                break
            if (hit_obj.get("material_kind") == "glass"    # see-through: continue behind it
                    and not hit_obj.get("look_solid")       # only set by --solid-slide-holder
                    and hit_obj.data.polygons[face].material_index == 0):
                step = (loc - origin).length + 1e-4
                origin, remaining = loc + direction * 1e-4, remaining - step
                continue
            break                                           # opaque occluder
        seen[i] = ok
    return seen


def visible_points(S, obj, pts_world, depsgraph):
    return pts_world[visible_mask(S, obj, pts_world, depsgraph)]


def polygon_area(poly):
    a = 0.0
    for i in range(len(poly)):
        x0, y0 = poly[i - 1]
        x1, y1 = poly[i]
        a += x0 * y1 - x1 * y0
    return abs(a) * 0.5


def clip_to_unit_square(poly):
    """Sutherland-Hodgman clip of a convex polygon against the image rectangle [0,1]x[0,1]."""
    for axis in (0, 1):
        for bound, keep_greater in ((0.0, True), (1.0, False)):
            if not poly:
                return []
            out = []
            for i in range(len(poly)):
                p, q = poly[i - 1], poly[i]
                p_in = p[axis] >= bound if keep_greater else p[axis] <= bound
                q_in = q[axis] >= bound if keep_greater else q[axis] <= bound
                if p_in != q_in:                            # edge crosses the boundary
                    t = (bound - p[axis]) / (q[axis] - p[axis])
                    out.append((p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])))
                if q_in:
                    out.append(q)
            poly = out
    return poly


def min_area_rect(poly):
    """Smallest-area rectangle enclosing a convex polygon.

    One side of the optimal rectangle is always collinear with a polygon edge, so each edge
    direction is tried in turn. Returns (4 corners in order, area).
    """
    pts = np.asarray(poly, dtype=np.float64)
    best = None
    for i in range(len(pts)):
        edge = pts[(i + 1) % len(pts)] - pts[i]
        n = math.hypot(*edge)
        if n < 1e-12:
            continue
        u = edge / n
        v = np.array([-u[1], u[0]])
        pu, pv = pts @ u, pts @ v
        area = (pu.max() - pu.min()) * (pv.max() - pv.min())
        if best is None or area < best[0]:
            best = (area, u, v, pu.min(), pu.max(), pv.min(), pv.max())
    if best is None:
        return None, 0.0
    area, u, v, u0, u1, v0, v1 = best
    corners = np.array([u0 * u + v0 * v, u1 * u + v0 * v, u1 * u + v1 * v, u0 * u + v1 * v])
    return corners, area


def obb_for_object(S, obj, depsgraph):
    """Tight oriented box of `obj` in normalised image coordinates, or None if (almost) unseen."""
    M = np.array(obj.matrix_world, dtype=np.float64)
    if S.label_mode == "visible":
        pts = S.samples[obj.data.name] @ M[:3, :3].T + M[:3, 3]
        near = S.sample_neighbours.get(obj.data.name)       # only the new shapes have this
        if near is None:
            pts = visible_points(S, obj, pts, depsgraph)
        else:
            seen = visible_mask(S, obj, pts, depsgraph)
            glimpse = np.nonzero(seen & ((near & seen).sum(axis=1) < GLIMPSE_MIN_SHARE * near.sum(axis=1)))[0]
            if len(glimpse):                                # a sliver thinner than a pixel must not stretch the box
                rays = S.projector.pixel_centres(pts[glimpse])
                seen[glimpse] = visible_mask(S, obj, rays, depsgraph, must_hit=True)
            pts = pts[seen]
    else:
        pts = S.hulls[obj.data.name] @ M[:3, :3].T + M[:3, 3]
    if len(pts) < 3:
        return None
    uv, depth = S.projector.project(pts)
    uv = uv[depth > 1e-6]                                   # drop anything behind the camera
    if len(uv) < 3:
        return None
    hull = [tuple(uv[i]) for i in convex_hull_2d(uv.tolist())]
    if len(hull) < 3:
        return None
    full_area = polygon_area(hull)
    inside = clip_to_unit_square(hull)                      # only the part inside the frame
    if len(inside) < 3 or full_area <= 0.0 or polygon_area(inside) / full_area < MIN_VISIBLE_FRACTION:
        return None
    corners, area = min_area_rect(inside)
    if corners is None or area < MIN_BOX_AREA:
        return None
    return np.clip(corners, 0.0, 1.0)                       # Ultralytics rejects coords outside [0,1]


def compute_labels(S):
    S.projector.refresh()
    depsgraph = bpy.context.evaluated_depsgraph_get()
    lines, labelled_names = [], []
    for obj in S.labelled:
        if obj.hide_render:
            continue
        corners = obb_for_object(S, obj, depsgraph)
        if corners is not None:
            lines.append(f"{int(obj['class_id'])} " + " ".join(f"{c:.6f}" for c in corners.ravel()))
            labelled_names.append(obj.name)
    return lines, labelled_names


def frame_stats(path):
    """(mean brightness, blown-out fraction) of a saved render, in display space 0-1.
    Image.pixels of an 8-bit PNG are the sRGB-encoded values, i.e. what a viewer shows."""
    img = bpy.data.images.load(str(path), check_existing=False)
    try:
        px = np.empty(img.size[0] * img.size[1] * img.channels, dtype=np.float32)
        img.pixels.foreach_get(px)
        rgb = px.reshape(-1, img.channels)[:, :3]
        return float(rgb.mean()), float((rgb.min(axis=1) > 0.95).mean())
    finally:
        bpy.data.images.remove(img)


def render_with_exposure_guard(S, img_path, stem):
    """Render, then act like a camera's auto-exposure: if the frame is too bright, too dark
    or has too many blown-out pixels, step the exposure and re-render (a few times at most).
    Geometry is untouched, so the labels computed beforehand stay valid."""
    S.scene.render.filepath = str(img_path)
    bpy.ops.render.render(write_still=True)
    lo, hi = TARGET_MEAN_RANGE
    for _ in range(MAX_EXPOSURE_RETRIES):
        mean, clipped = frame_stats(img_path)
        if lo <= mean <= hi and clipped <= MAX_CLIPPED_FRACTION:
            break
        # Display values follow roughly a gamma-2.2 curve, so a brightness ratio maps to
        # about 2.2x as many EV stops; clamp to sensible steps.
        step = max(0.5, min(2.0, abs(math.log2(max(mean, 0.02) / ((lo + hi) / 2))) * 2.2))
        if mean > hi or clipped > MAX_CLIPPED_FRACTION:
            step = -step
        S.scene.view_settings.exposure += step
        log(f"frame {stem}: mean brightness {mean:.2f}, {clipped:.0%} blown out -> re-rendering at "
            f"{S.scene.view_settings.exposure:+.1f} EV")
        bpy.ops.render.render(write_still=True)


PASS_SPECS = (                    # (folder, Render Layers socket, EXR bit depth)
    ("depth", "Depth", "32"),     # camera-space Z distance in metres, first surface hit
    ("normal", "Normal", "16"),   # world-space shading normal, first surface hit
    ("index", "IndexOB", "32"),   # Object.pass_index of the first surface hit (0 = bench / world)
)


def assign_pass_indices(S):
    """Unique Object.pass_index per labelled object and distractor (1, 2, ...); the bench and
    world stay 0. The per-frame scene JSON maps every index back to its object and class."""
    usual = [obj for obj in S.labelled if obj not in S.extra_tubes] + S.distractors
    for i, obj in enumerate(usual, start=1):
        obj.pass_index = i
    if S.looks["slide"]:
        S.glass_slide.pass_index = len(usual) + 1
    for i, obj in enumerate(S.extra_tubes, start=len(usual) + 2):
        obj.pass_index = i                                  # optional objects never shift the usual numbers


def setup_pass_export(S, passes_dir):
    """Enable the Z / Normal / IndexOB view-layer passes and route them through the compositor
    into one File Output node (one sub-folder per pass). The Combined image is routed to the
    Composite node unchanged, so the saved RGB PNG is the same as without pass export.
    File names come from the frame number, so main() sets scene.frame_current = frame index."""
    if S.scene.render.engine != "CYCLES":
        raise RuntimeError("--export-passes needs --engine cycles (EEVEE has no object-index pass)")
    layer = S.scene.view_layers[0]
    layer.use_pass_z = layer.use_pass_normal = layer.use_pass_object_index = True
    S.scene.use_nodes = True
    S.scene.render.use_compositing = True
    tree = S.scene.node_tree
    tree.nodes.clear()
    rl = tree.nodes.new("CompositorNodeRLayers")
    comp = tree.nodes.new("CompositorNodeComposite")
    tree.links.new(rl.outputs["Image"], comp.inputs["Image"])
    out = tree.nodes.new("CompositorNodeOutputFile")
    out.base_path = str(passes_dir)
    out.format.file_format = "OPEN_EXR"                     # EXR stores raw linear data (no view transform)
    out.format.exr_codec = "ZIP"
    out.file_slots.clear()
    for folder, socket, depth in PASS_SPECS:
        out.file_slots.new(f"{folder}/######")              # returns the input socket in 4.x
        slot = out.file_slots[len(out.file_slots) - 1]
        slot.use_node_format = False
        slot.format.file_format = "OPEN_EXR"
        slot.format.color_depth = depth
        slot.format.exr_codec = "ZIP"
        slot.format.color_mode = "RGB" if folder == "normal" else "BW"
        tree.links.new(rl.outputs[socket], out.inputs[-1])
        (passes_dir / folder).mkdir(parents=True, exist_ok=True)
    log(f"pass export: {', '.join(f'{f} ({s}, {d}-bit EXR)' for f, s, d in PASS_SPECS)} -> {passes_dir}")


def write_data_yaml(out_dir):
    names = {s["class_id"]: s["name"] for s in OBJECT_SPECS}
    text = (f"path: {out_dir.as_posix()}\n"
            "train: images/train\n"
            "val: images/train   # TODO: carve out a validation split (e.g. scripts/yolo_dataset_splitter.py)\n"
            "\nnames:\n" + "".join(f"  {k}: {v}\n" for k, v in sorted(names.items())))
    (out_dir / "data.yaml").write_text(text)


# =============================================================================== #
# 8. MAIN LOOP                                                                    #
# =============================================================================== #

def main():
    args = parse_args()
    # Absolute paths: Blender resolves relative render paths against its own base, not the cwd.
    stl_dir, out_dir = Path(args.stl_dir).resolve(), Path(args.out_dir).resolve()
    if (out_dir / "split_manifest.json").exists():
        raise RuntimeError("Output already contains a frozen train/val/test split; choose a new --out-dir.")
    images_dir, labels_dir = out_dir / "images" / "train", out_dir / "labels" / "train"
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)
    scene_dir = out_dir / "scene" if args.scene_json else None
    if scene_dir:
        scene_dir.mkdir(parents=True, exist_ok=True)
    log(f"Blender {bpy.app.version_string} | STLs: {stl_dir} | output: {out_dir} | labels: {args.label_mode}")

    S = build_scene(args, stl_dir)
    assign_pass_indices(S)
    if args.export_passes:
        setup_pass_export(S, out_dir / "passes")
    write_data_yaml(out_dir)

    # Sanity-check the vectorised projector against Blender's reference once per run.
    randomize_frame(S, random.Random(args.seed))
    randomize_optional_looks(S, f"{args.seed}:self-test")
    S.projector.refresh()
    M = np.array(S.holder.matrix_world, dtype=np.float64)
    err = S.projector.self_test(S.hulls[S.holder.data.name][:16] @ M[:3, :3].T + M[:3, 3])
    log(f"projection self-test: max deviation {err:.2e}")
    if err > 1e-5:
        raise RuntimeError("projection mismatch vs. world_to_camera_view - aborting before writing labels")

    t0, done = time.time(), 0
    first, last = args.start_index, args.start_index + args.num_images
    for idx in range(first, last):
        stem = f"{idx:06d}"
        img_path, lbl_path = images_dir / f"{stem}.png", labels_dir / f"{stem}.txt"
        if img_path.exists() and lbl_path.exists() and not args.overwrite:
            continue
        rng = random.Random(args.seed * 1_000_003 + idx)   # per-frame seed -> reproducible & resumable
        randomize_frame(S, rng)
        randomize_optional_looks(S, f"{args.seed}:{idx}")
        lines, labelled_names = compute_labels(S)
        S.scene.frame_current = idx                         # names the pass EXRs <stem>.exr
        render_with_exposure_guard(S, img_path, stem)
        lbl_path.write_text("\n".join(lines) + ("\n" if lines else ""))
        if scene_dir:
            labelled_names = set(labelled_names)
            objects = []
            for obj in S.scene.objects:
                if obj.type != "MESH" or obj.hide_render:
                    continue
                class_id = None if obj.get("distractor") else obj.get("class_id")
                objects.append({
                    "name": obj.name,
                    "class_id": int(class_id) if class_id is not None else None,
                    "distractor": bool(obj.get("distractor", False)),
                    "pose": obj.get("pose"),
                    "location": [float(value) for value in obj.location],
                    "labelled": obj.name in labelled_names,
                    "pass_index": int(obj.pass_index),
                })
            (scene_dir / f"{stem}.json").write_text(json.dumps({
                "objects": objects,
                "placement": {
                    "holes_total": len(S.holes),
                    "holes_filled": getattr(S, "holes_filled", 0),
                    "loose_tubes_requested": S.loose_tube_requested,
                    "loose_tubes_hidden": S.loose_tube_hidden,
                    "distractors_requested": S.distractor_requested,
                    "distractors_hidden": S.distractor_hidden,
                },
            }, indent=2) + "\n")
        done += 1
        per = (time.time() - t0) / done
        eta = per * (last - idx - 1)
        log(f"frame {stem} | {len(lines):2d} labels | {per:5.1f} s/frame | ETA {int(eta // 3600):02d}:"
            f"{int(eta % 3600 // 60):02d}:{int(eta % 60):02d}")

    log(f"done: {done} frames rendered in {time.time() - t0:.0f} s -> {out_dir}")


if __name__ == "__main__":
    main()
