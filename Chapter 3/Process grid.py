"""
Build grid topology meshes from geospatial MV-grid data inside Blender.

Inputs (static meshes with the following names):
    'MV lines underground',
    'Primary substations',
    'Secondary substations',
    'MV lines overhead' (optional)

Outputs (new static meshes):
    'Grid geospatial'             - overhead and underground lines are joined,
                                    overlapping vertices of degree <= 1 are merged,
                                    primary and secondary substations are added
                                    (vertex groups 'Primary substations' / 'Secondary substations'),
                                    substations are connected to the line endpoints in their Voronoi cells.
    'Grid GCC geospatial'         - copy of 'Grid geospatial' keeping only its largest connected component.
    'Grid GCC physical topology'  - copy of 'Grid GCC geospatial' reduced by iteratively removing
                                    non-substation vertices of degree <= 1 and dissolving non-substation
                                    vertices of degree 2.
    'Grid GCC DG-kernel'          - copy of the physical topology, reduced by the same
                                    rules applied to all vertices.

The input meshes aren't modified or removed during the execution of this script.
"""

import os
from collections import deque

import bpy
import bmesh
from mathutils import Vector
from mathutils.kdtree import KDTree

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
PRIMARY_NAME = "Primary substations"
SECONDARY_NAME = "Secondary substations"
UNDERGROUND_NAME = "MV lines underground"
OVERHEAD_NAME = "MV lines overhead"

GEOSPATIAL_NAME = "Grid geospatial"
GCC_GEOSPATIAL_NAME = "Grid GCC geospatial"
PHYSICAL_NAME = "Grid GCC physical topology"
KERNEL_NAME = "Grid GCC DG-kernel"

# Vertices closer than this (in world units) are treated as overlapping.
MERGE_DISTANCE = 1e-7

# Compute Voronoi cells in the XY plane (ignore Z). Usual for geospatial data.
VORONOI_2D = True

# Secondary substations: distances to the endpoints in the Voronoi cell decide
# which endpoints are connected. If their standard deviation is below
# SECONDARY_STD_THRESHOLD, all are connected. Otherwise the sorted distances
# are scanned prefix by prefix, and only the longest prefix whose standard
# deviation does not exceed the same threshold is connected.
SECONDARY_STD_THRESHOLD = 1e-4

# If output objects already exist (e.g. from a previous run): True deletes and
# rebuilds them, False aborts. Input objects are never touched either way.
REPLACE_EXISTING_OUTPUTS = True

# OBJ export of the four output meshes ('<object name>.obj').
# '//' = folder of the saved .blend file; any absolute path works too.
EXPORT_DIR = "//"
# False keeps Blender's Z-up coordinates exactly (x, y stay geospatial).
# True converts to the OBJ convention Y-up (x, z, -y), like Blender's exporter.
EXPORT_Y_UP = False


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def get_input(name, required=True):
    obj = bpy.data.objects.get(name)
    if obj is None:
        if required:
            raise RuntimeError(f"Required mesh object '{name}' not found in the scene.")
        return None
    if obj.type != 'MESH':
        raise RuntimeError(f"Object '{name}' exists but is not a mesh.")
    return obj


def prepare_outputs(input_names):
    for name in (GEOSPATIAL_NAME, GCC_GEOSPATIAL_NAME, PHYSICAL_NAME, KERNEL_NAME):
        if name in input_names:
            raise RuntimeError(f"Output name '{name}' collides with an input object.")
        existing = bpy.data.objects.get(name)
        if existing is None:
            continue
        if not REPLACE_EXISTING_OUTPUTS:
            raise RuntimeError(
                f"Object '{name}' already exists. Delete it or set "
                f"REPLACE_EXISTING_OUTPUTS = True.")
        mesh = existing.data
        bpy.data.objects.remove(existing, do_unlink=True)
        if mesh is not None and mesh.users == 0:
            bpy.data.meshes.remove(mesh)


def new_object(name, collection):
    mesh = bpy.data.meshes.new(name)
    obj = bpy.data.objects.new(name, mesh)
    collection.objects.link(obj)
    return obj


def duplicate_object(src, name, collection):
    obj = src.copy()
    obj.data = src.data.copy()
    obj.name = name
    obj.data.name = name
    collection.objects.link(obj)
    return obj


def append_mesh(bm, src_obj, deform_layer=None, group_index=None):
    """Append src_obj's geometry (in world space) to bm.

    Copies vertices, edges and faces. Returns the list of new BMVerts. If a
    deform layer and group index are given, every new vertex gets weight 1.0
    in that vertex group.
    """
    mw = src_obj.matrix_world
    me = src_obj.data
    vmap = []
    for v in me.vertices:
        nv = bm.verts.new(mw @ v.co)
        if deform_layer is not None:
            nv[deform_layer][group_index] = 1.0
        vmap.append(nv)
    for e in me.edges:
        a, b = vmap[e.vertices[0]], vmap[e.vertices[1]]
        if a is not b and bm.edges.get((a, b)) is None:
            bm.edges.new((a, b))
    for p in me.polygons:
        try:
            bm.faces.new([vmap[i] for i in p.vertices])
        except ValueError:
            pass  # duplicate / degenerate face
    return vmap


def voronoi_key(co):
    return Vector((co.x, co.y, 0.0)) if VORONOI_2D else co.copy()


def closer_cluster_size(sorted_dists):
    """How many of the smallest distances to connect for a secondary substation.

    - Standard deviation of all distances < SECONDARY_STD_THRESHOLD:
      connect all endpoints.
    - Otherwise grow a prefix of the ascending distances one element at a
      time and stop as soon as its standard deviation exceeds
      SECONDARY_STD_THRESHOLD; the prefix before that step (the longest one
      within the threshold) is connected. A 1-element prefix has standard
      deviation 0, so at least the closest endpoint is always connected.

    Population standard deviation is used (divide by n). The running variance
    comes from Welford's online algorithm, which stays accurate when distances
    are large compared with the tiny threshold (sum-of-squares formulas would
    lose precision).
    """
    threshold = SECONDARY_STD_THRESHOLD
    n = len(sorted_dists)
    if n == 0:
        return 0

    # Running mean / M2 (sum of squared deviations) over growing prefixes.
    mean = 0.0
    m2 = 0.0
    keep = n
    for k, d in enumerate(sorted_dists, start=1):
        delta = d - mean
        mean += delta / k
        m2 += delta * (d - mean)
        if keep == n and (m2 / k) ** 0.5 > threshold:
            keep = k - 1  # first prefix over the limit -> keep the one before

    total_std = (m2 / n) ** 0.5
    if total_std < threshold:
        return n
    return keep


def connect_substations(bm, substation_verts, filter_by_distance):
    """Connect substations to the line endpoints in their Voronoi cells.

    The Voronoi cell of substation s is the set of points nearer to s than to
    any other substation, so 'endpoint e lies in the cell of s' is the same as
    's is e's nearest substation' - a nearest-neighbour query per endpoint.

    If filter_by_distance[i] is False, substation_verts[i] is attached to all
    endpoints in its cell. If True, only the closest endpoints selected by
    closer_cluster_size (spread of the distances) are attached.
    """
    if not substation_verts:
        return 0
    sub_ids = {v.index for v in substation_verts}

    # Endpoints: line vertices of degree 1 (computed before adding new edges).
    endpoints = [v for v in bm.verts
                 if v.index not in sub_ids and len(v.link_edges) == 1]

    kd = KDTree(len(substation_verts))
    for i, v in enumerate(substation_verts):
        kd.insert(voronoi_key(v.co), i)
    kd.balance()

    # Group endpoints by Voronoi cell, remembering their distance to the site.
    cells = [[] for _ in substation_verts]
    for e in endpoints:
        _co, i, dist = kd.find(voronoi_key(e.co))
        cells[i].append((dist, e))

    added = 0
    for i, cell in enumerate(cells):
        if filter_by_distance[i] and cell:
            cell.sort(key=lambda item: item[0])
            cell = cell[:closer_cluster_size([d for d, _e in cell])]
        s = substation_verts[i]
        for _dist, e in cell:
            if bm.edges.get((s, e)) is None:
                bm.edges.new((s, e))
                added += 1
    return added


def keep_largest_component(obj):
    """Delete every connected component of obj's mesh except the largest one.

    Components are found by a breadth-first search over edges (vertices with
    no edges are components of their own). 'Largest' means most vertices;
    on a tie, the component found first is kept.
    """
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.verts.index_update()

    n = len(bm.verts)
    seen = [False] * n
    components = []
    for start in bm.verts:
        if seen[start.index]:
            continue
        seen[start.index] = True
        comp = [start]
        queue = deque([start])
        while queue:
            v = queue.popleft()
            for e in v.link_edges:
                w = e.other_vert(v)
                if not seen[w.index]:
                    seen[w.index] = True
                    comp.append(w)
                    queue.append(w)
        components.append(comp)

    if len(components) > 1:
        largest = max(components, key=len)
        keep = {v.index for v in largest}
        doomed = [v for v in bm.verts if v.index not in keep]
        bmesh.ops.delete(bm, geom=doomed, context='VERTS')

    bm.to_mesh(obj.data)
    obj.data.update()
    bm.free()
    print(f"[{obj.name}] {len(components)} connected components; kept the "
          f"largest with {len(obj.data.vertices)} vertices, "
          f"{len(obj.data.edges)} edges")


def reduce_topology(bm, is_protected):
    """Iteratively remove unprotected vertices of degree <= 1 and dissolve
    unprotected vertices of degree 2 until neither operation applies.

    Dissolving v with neighbours a, b replaces edges a-v and v-b by a-b. If a-b
    already exists (a triangle), the parallel edge cannot be represented in a
    mesh, so the two edges collapse into one and a, b lose one degree each.

    A work queue is used instead of repeated full sweeps: only neighbours of a
    changed vertex can change degree, so the result is the same fixed point.
    """
    # Topology is defined on edges; drop faces so they don't distort degrees.
    if bm.faces:
        bmesh.ops.delete(bm, geom=list(bm.faces), context='FACES_ONLY')

    bm.verts.index_update()
    verts = list(bm.verts)  # indices stay stable: no vertices are created
    protected = [is_protected(v) for v in verts]
    queue = deque(range(len(verts)))
    in_queue = [True] * len(verts)
    removed = dissolved = 0

    while queue:
        i = queue.popleft()
        in_queue[i] = False
        v = verts[i]
        if not v.is_valid or protected[i]:
            continue

        edges = list(v.link_edges)
        degree = len(edges)
        if degree <= 1:
            neighbours = [e.other_vert(v) for e in edges]
            bm.verts.remove(v)
            removed += 1
        elif degree == 2:
            a, b = edges[0].other_vert(v), edges[1].other_vert(v)
            bm.verts.remove(v)
            if bm.edges.get((a, b)) is None:
                bm.edges.new((a, b))
            neighbours = [a, b]
            dissolved += 1
        else:
            continue

        for n in neighbours:
            j = n.index
            if not in_queue[j]:
                queue.append(j)
                in_queue[j] = True

    return removed, dissolved


def reduce_object(obj, protect_substations):
    bm = bmesh.new()
    bm.from_mesh(obj.data)

    if protect_substations:
        deform = bm.verts.layers.deform.active
        group_ids = {obj.vertex_groups[n].index
                     for n in (PRIMARY_NAME, SECONDARY_NAME)
                     if n in obj.vertex_groups}
        if deform is None or not group_ids:
            def is_protected(v):
                return False
        else:
            def is_protected(v):
                w = v[deform]
                return any(g in w for g in group_ids)
    else:
        def is_protected(v):
            return False

    removed, dissolved = reduce_topology(bm, is_protected)
    bm.to_mesh(obj.data)
    obj.data.update()
    bm.free()
    print(f"[{obj.name}] removed {removed}, dissolved {dissolved}; "
          f"{len(obj.data.vertices)} vertices, {len(obj.data.edges)} edges left")


def resolve_export_dir():
    if EXPORT_DIR.startswith("//") and not bpy.data.filepath:
        raise RuntimeError(
            "EXPORT_DIR is relative to the .blend file, but the file has not "
            "been saved. Save it or set EXPORT_DIR to an absolute path.")
    path = bpy.path.abspath(EXPORT_DIR)
    os.makedirs(path, exist_ok=True)
    return path


def export_obj(obj, directory, group_names=(PRIMARY_NAME, SECONDARY_NAME)):
    """Write obj as a plain OBJ file: vertices, edges, faces and vertex groups.
    If obj is a GCC physical topology or a DG-kernel, write it as a GR file as well.

    No materials (no mtllib/usemtl), no UVs (vt) and no normals (vn).
    Blender's built-in OBJ exporter only stores vertex groups as face groups,
    which loses them on wire/point meshes like these, so the file is written
    directly:
        o <object name>
        v x y z            one per vertex (world space)
        l a b              one per edge that isn't part of a face
        f a b c ...        one per face
        g <vertex group>   followed by
        p i j k ...        point elements listing that group's vertices
    'g' + 'p' is standard OBJ grouping, so the substation membership of
    every vertex is stored in the file.
    """
    me = obj.data
    mw = obj.matrix_world
    path = os.path.join(directory, f"{obj.name}")

    groups = [(name, obj.vertex_groups[name].index)
              for name in group_names if name in obj.vertex_groups]
    members = {name: [] for name, _ in groups}
    for v in me.vertices:
        ids = {g.group for g in v.groups if g.weight > 0.0}
        for name, gi in groups:
            if gi in ids:
                members[name].append(v.index + 1)  # OBJ indices are 1-based

    face_edges = {ek for p in me.polygons for ek in p.edge_keys}

    with open(f"{path}.obj", "w", encoding="utf-8", newline="\n") as f:
        f.write(f"# These processed data are provided by Andrei (Andrew) Eliseev\n")
        f.write(f"o {obj.name}\n")
        for v in me.vertices:
            co = mw @ v.co
            x, y, z = (co.x, co.z, -co.y) if EXPORT_Y_UP else (co.x, co.y, co.z)
            f.write(f"v {x:.9g} {y:.9g} {z:.9g}\n")
        for e in me.edges:
            if e.key not in face_edges:
                f.write(f"l {e.vertices[0] + 1} {e.vertices[1] + 1}\n")
        for p in me.polygons:
            f.write("f " + " ".join(str(i + 1) for i in p.vertices) + "\n")
        for name, _gi in groups:
            idx = members[name]
            f.write(f"g {name}\n")
            # Wrap long point lists so lines stay readable for other tools.
            for k in range(0, len(idx), 32):
                f.write("p " + " ".join(map(str, idx[k:k + 32])) + "\n")

    if obj.name in (PHYSICAL_NAME, KERNEL_NAME):
        with open(f"{path}.gr", "w", encoding="utf-8", newline="\n") as f:
            f.write(f"c These processed data are provided by Andrei (Andrew) Eliseev\n")
            f.write(f"p tw {len(me.vertices)} {len(me.edges)}\n")
            for e in me.edges:
                if e.key not in face_edges:
                    f.write(f"{e.vertices[0] + 1} {e.vertices[1] + 1}\n")

    counts = ", ".join(f"{len(members[n])} in '{n}'" for n, _ in groups) or "no groups"
    print(f"[{obj.name}] exported to {path} "
          f"({len(me.vertices)} vertices, {len(me.edges)} edges; {counts})")
    return path


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    # Make sure mesh data is up to date (edit-mode changes are flushed).
    if bpy.context.object is not None and bpy.context.object.mode != 'OBJECT':
        bpy.ops.object.mode_set(mode='OBJECT')

    primary = get_input(PRIMARY_NAME)
    secondary = get_input(SECONDARY_NAME)
    underground = get_input(UNDERGROUND_NAME)
    overhead = get_input(OVERHEAD_NAME, required=False)  # optional
    prepare_outputs({PRIMARY_NAME, SECONDARY_NAME, UNDERGROUND_NAME, OVERHEAD_NAME})
    export_dir = resolve_export_dir()  # fail early if the path is unusable

    collection = bpy.context.scene.collection

    # --- Grid geospatial -------------------------------------------------- #
    geo = new_object(GEOSPATIAL_NAME, collection)
    vg_primary = geo.vertex_groups.new(name=PRIMARY_NAME)
    vg_secondary = geo.vertex_groups.new(name=SECONDARY_NAME)

    bm = bmesh.new()
    deform = bm.verts.layers.deform.verify()

    # 1) Join the two line meshes (world space; result has identity transform).
    #    Without overhead lines this is simply a copy of the underground lines.
    append_mesh(bm, underground)
    if overhead is not None:
        append_mesh(bm, overhead)
    else:
        print(f"[{GEOSPATIAL_NAME}] '{OVERHEAD_NAME}' not found; "
              f"using '{UNDERGROUND_NAME}' only")

    # 2) Merge overlapping vertices - only line ends and loose vertices
    #    (degree <= 1, measured in the joined line mesh). Interior vertices of
    #    a line (degree >= 2) are never merged, not even with an endpoint
    #    lying on top of them. remove_doubles only merges vertices within the
    #    given set, so restricting the set is enough.
    mergeable = [v for v in bm.verts if len(v.link_edges) <= 1]
    n_before = len(bm.verts)
    bmesh.ops.remove_doubles(bm, verts=mergeable, dist=MERGE_DISTANCE)
    print(f"[{GEOSPATIAL_NAME}] merged {n_before - len(bm.verts)} overlapping "
          f"vertices (of {len(mergeable)} with degree <= 1)")

    # 3) + 4) Add substations, each set in its own vertex group.
    prim_verts = append_mesh(bm, primary, deform, vg_primary.index)
    sec_verts = append_mesh(bm, secondary, deform, vg_secondary.index)

    # 5) Connect substations to line endpoints in their Voronoi cells.
    bm.verts.index_update()
    #    Primary: all endpoints in the cell; secondary: only the closest
    #    endpoints, chosen by the spread of their distances.
    filter_by_distance = [False] * len(prim_verts) + [True] * len(sec_verts)
    added = connect_substations(bm, prim_verts + sec_verts, filter_by_distance)
    print(f"[{GEOSPATIAL_NAME}] added {added} substation-endpoint edges")

    bm.to_mesh(geo.data)
    geo.data.update()
    bm.free()

    # --- Grid GCC geospatial (largest connected component) ----------------- #
    gcc = duplicate_object(geo, GCC_GEOSPATIAL_NAME, collection)
    keep_largest_component(gcc)

    # --- Grid GCC physical topology --------------------------------------- #
    phys = duplicate_object(gcc, PHYSICAL_NAME, collection)
    reduce_object(phys, protect_substations=True)

    # --- Grid GCC DG-kernel ------------------------------------------------ #
    kernel = duplicate_object(phys, KERNEL_NAME, collection)
    reduce_object(kernel, protect_substations=False)

    # --- Export all four outputs as separate OBJ files -------------------- #
    for obj in (geo, gcc, phys, kernel):
        export_obj(obj, export_dir)

    print("Done.")


if __name__ == "__main__":
    main()
