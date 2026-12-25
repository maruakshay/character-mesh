"""Shared Blender toolkit: shapes, materials, skin weights, baked shading and the .npz exporter.

Blender axes: +x = screen right, -y = toward the camera, +z = up. The exporter converts to the
app's axes (x right, y up, z toward the camera).
"""
import math
import os
import random

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector, noise
from mathutils.bvhtree import BVHTree

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MATS = {}
SKIN_FLAG = 1.0     # material flag: colour is replaced by the user's own skin tone
POWER_FLAG = 2.0    # material flag: glow rises when the power gesture is used
HEAD_SCALE, HEAD_PIVOT = .77, np.array([0, .012, 1.435], np.float32)   # keep the scale equal to FACE_SCALE in facemesh.py
WATER_FLAG = 3.0    # material flag: animated ripples


def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    MATS.clear()
    random.seed(7)


def mat(name, color, rough=.7, metal=0., glow=0., flag=0., vary=0.):
    """Register a material. `color` is sRGB hex; `glow` is emissive strength; `vary` adds colour noise."""
    if name not in MATS:
        c = color.lstrip('#')
        srgb = [int(c[i:i + 2], 16) / 255 for i in (0, 2, 4)]
        lin = tuple(v / 12.92 if v <= .04045 else ((v + .055) / 1.055) ** 2.4 for v in srgb)
        m = bpy.data.materials.new(name)
        m.use_nodes = True
        b = m.node_tree.nodes.get('Principled BSDF')
        if b:
            b.inputs['Base Color'].default_value = (*lin, 1)
            b.inputs['Roughness'].default_value = rough
            b.inputs['Metallic'].default_value = metal
            b.inputs['Emission Color'].default_value = (*lin, 1)
            b.inputs['Emission Strength'].default_value = glow
        m.diffuse_color = (*lin, 1)
        m['flag'] = flag
        MATS[name] = dict(m=m, color=lin, rough=rough, metal=metal, glow=glow, flag=flag, vary=vary)
    return name


def _finish(bm, name, material, smooth=True, bind=None):
    me = bpy.data.meshes.new(name)
    bm.normal_update()
    bm.to_mesh(me)
    bm.free()
    o = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(o)
    me.materials.append(MATS[material]['m'])
    for p in me.polygons:
        p.use_smooth = smooth
    if bind:
        o['bind'] = bind
    return o


def ball(name, loc, r, material, seg=24, rot=None, **k):
    """Ellipsoid. `r` is a number or (x, y, z) radii."""
    r = (r, r, r) if isinstance(r, (int, float)) else r
    bm = bmesh.new()
    m = Matrix.Translation(loc) @ (rot or Matrix()) @ Matrix.Diagonal((*r, 1))
    bmesh.ops.create_uvsphere(bm, u_segments=seg, v_segments=max(6, seg * 2 // 3), radius=1, matrix=m)
    return _finish(bm, name, material, **k)


def rock(name, loc, r, material, seed=0, sub=2, rough=.35, smooth=False, **k):
    r = (r, r, r) if isinstance(r, (int, float)) else r
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=sub, radius=1)
    for v in bm.verts:
        n = noise.noise(v.co * 1.3 + Vector((seed * 7.1, seed * 3.3, 0)))
        v.co = Vector(a * b for a, b in zip(v.co * (1 + n * rough * 2), r)) + Vector(loc)
    return _finish(bm, name, material, smooth=smooth, **k)


def box(name, loc, size, material, bevel=.02, rot=(0, 0, 0), smooth=False, seg=2, **k):
    from mathutils import Euler
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1, matrix=Matrix.Diagonal((*size, 1)))
    if bevel:
        bmesh.ops.bevel(bm, geom=bm.edges[:], offset=min(bevel, min(size) * .45), segments=seg, affect='EDGES', profile=.6)
    bmesh.ops.transform(bm, matrix=Matrix.Translation(loc) @ Euler(rot).to_matrix().to_4x4(), verts=bm.verts)
    return _finish(bm, name, material, smooth=smooth, **k)


def tube(name, points, radii, material, seg=14, caps=True, squash=None, up=(0, -1, 0), **k):
    """Smooth tube through points. `squash` scales the ring on its second axis (per point or one number)."""
    pts = [Vector(p) for p in points]
    n = len(pts)
    radii = [radii] * n if isinstance(radii, (int, float)) else list(radii)
    squash = [squash or 1] * n if not isinstance(squash, (list, tuple)) else squash
    bm = bmesh.new()
    rings = []
    ref = Vector(up)
    for i, p in enumerate(pts):
        t = (pts[min(i + 1, n - 1)] - pts[max(i - 1, 0)]).normalized()
        a = ref - t * ref.dot(t)
        if a.length < 1e-3:
            a = t.orthogonal()
        a.normalize()
        ref = a
        b = t.cross(a)
        rings.append([bm.verts.new(p + (b * math.cos(q) + a * math.sin(q) * squash[i]) * radii[i])
                      for q in (2 * math.pi * j / seg for j in range(seg))])
    for r0, r1 in zip(rings, rings[1:]):
        for j in range(seg):
            bm.faces.new((r0[j], r0[(j + 1) % seg], r1[(j + 1) % seg], r1[j]))
    if caps:
        bm.faces.new(rings[0][::-1])
        bm.faces.new(rings[-1])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return _finish(bm, name, material, **k)


def capsule(name, a, b, ra, rb, material, seg=14, **k):
    a, b = Vector(a), Vector(b)
    d = (b - a).normalized()
    pts, rad = [], []
    for q in (0, 25, 50, 75, 90):
        q = math.radians(q)
        pts.append(a - d * ra * math.cos(q)); rad.append(max(ra * math.sin(q), .001))
    for t in (.33, .66):
        pts.append(a.lerp(b, t)); rad.append(ra + (rb - ra) * t)
    for q in (90, 75, 50, 25, 0):
        q = math.radians(q)
        pts.append(b + d * rb * math.cos(q)); rad.append(max(rb * math.sin(q), .001))
    return tube(name, pts, rad, material, seg=seg, **k)


def torus(name, loc, R, r, material, rot=None, seg=40, ring=12, scale=(1, 1, 1), **k):
    bm = bmesh.new()
    m = Matrix.Translation(loc) @ (rot or Matrix()) @ Matrix.Diagonal((*scale, 1))
    vs = [[bm.verts.new(m @ Vector(((R + r * math.cos(v)) * math.cos(u), (R + r * math.cos(v)) * math.sin(u), r * math.sin(v))))
           for v in (2 * math.pi * j / ring for j in range(ring))] for u in (2 * math.pi * i / seg for i in range(seg))]
    for i in range(seg):
        for j in range(ring):
            bm.faces.new((vs[i][j], vs[(i + 1) % seg][j], vs[(i + 1) % seg][(j + 1) % ring], vs[i][(j + 1) % ring]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return _finish(bm, name, material, **k)


def lathe(name, loc, profile, material, seg=32, rot=None, **k):
    """Spin a list of (radius, z) around z."""
    bm = bmesh.new()
    m = Matrix.Translation(loc) @ (rot or Matrix())
    rings = [[bm.verts.new(m @ Vector((max(r, .0005) * math.cos(a), max(r, .0005) * math.sin(a), z)))
              for a in (2 * math.pi * j / seg for j in range(seg))] for r, z in profile]
    for r0, r1 in zip(rings, rings[1:]):
        for j in range(seg):
            bm.faces.new((r0[j], r0[(j + 1) % seg], r1[(j + 1) % seg], r1[j]))
    bm.faces.new(rings[0][::-1])
    bm.faces.new(rings[-1])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return _finish(bm, name, material, **k)


def grid(name, x0, x1, y0, y1, nx, ny, height, material, smooth=True, **k):
    """Terrain: `height(x, y)` returns z."""
    bm = bmesh.new()
    vs = [[bm.verts.new((x, y, height(x, y))) for x in np.linspace(x0, x1, nx)] for y in np.linspace(y0, y1, ny)]
    for j in range(ny - 1):
        for i in range(nx - 1):
            bm.faces.new((vs[j][i], vs[j][i + 1], vs[j + 1][i + 1], vs[j + 1][i]))
    return _finish(bm, name, material, smooth=smooth, **k)


def poly(name, pts, depth, material, axis='y', at=0, bevel=0, **k):
    """Extrude a 2D outline (x, z) by `depth` along y, starting at y=`at`."""
    bm = bmesh.new()
    f = bm.faces.new([bm.verts.new((x, at, z)) for x, z in pts])
    e = bmesh.ops.extrude_face_region(bm, geom=[f])
    bmesh.ops.translate(bm, vec=(0, depth, 0), verts=[v for v in e['geom'] if isinstance(v, bmesh.types.BMVert)])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    if bevel:
        bmesh.ops.bevel(bm, geom=bm.edges[:], offset=bevel, segments=2, affect='EDGES')
    k.setdefault('smooth', False)
    return _finish(bm, name, material, **k)


def fuse(name, objs, material, voxel=.02, smooth=6, bind=None):
    """Join shapes into one smooth body with a voxel remesh."""
    for o in bpy.context.scene.objects:
        o.select_set(o in objs)
    bpy.context.view_layer.objects.active = objs[0]
    bpy.ops.object.join()
    o = bpy.context.view_layer.objects.active
    o.name = name
    r = o.modifiers.new('r', 'REMESH'); r.mode = 'VOXEL'; r.voxel_size = voxel; r.use_smooth_shade = True
    s = o.modifiers.new('s', 'SMOOTH'); s.factor = .5; s.iterations = smooth
    bpy.ops.object.modifier_apply(modifier='r')
    bpy.ops.object.modifier_apply(modifier='s')
    o.data.materials.clear()
    o.data.materials.append(MATS[material]['m'])
    for p in o.data.polygons:
        p.use_smooth = True
    if bind:
        o['bind'] = bind
    return o


def carve(o, keep):
    """Delete vertices where keep(co) is False (used for hood and helmet openings)."""
    bm = bmesh.new(); bm.from_mesh(o.data)
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if not keep(v.co)], context='VERTS')
    bm.to_mesh(o.data); bm.free()
    return o


def shell(o, thickness):
    s = o.modifiers.new('s', 'SOLIDIFY'); s.thickness = thickness; s.offset = -1
    return o


def group(prefix, objs):
    """Name objects as one movable prop: exported as its own mesh."""
    for o in objs:
        o['prop'] = prefix
    return objs


def tag(objs, bind):
    for o in objs:
        o['bind'] = bind
    return objs


# ---------------------------------------------------------------- export

def _shade(co, no, bvh, rays, reach):
    """Baked ambient occlusion for each vertex, by casting rays in the scene."""
    dirs = []
    for i in range(rays):       # cosine-weighted directions around +z
        u, v = (i + .5) / rays, (i * .618034) % 1
        r = math.sqrt(u)
        dirs.append(Vector((r * math.cos(6.28318 * v), r * math.sin(6.28318 * v), math.sqrt(1 - u))))
    out = np.ones(len(co), np.float32)
    for i, (p, n) in enumerate(zip(co, no)):
        n = Vector(n)
        if n.length < .5:
            continue
        q = Vector((0, 0, 1)).rotation_difference(n)
        o = Vector(p) + n * .006
        hit = 0.
        for d in dirs:
            h = bvh.ray_cast(o, q @ d, reach)
            if h[0] is not None:
                hit += 1 - h[3] / reach
        out[i] = 1 - hit / rays
    return out


def export(path, weights=None, rays=20, reach=.8, meta=None):
    """Write every mesh to one .npz. Objects tagged with `prop` become separate meshes.

    v_<mesh>: float32 [n, 13] = position 3, normal 3, linear colour 3, rough, metal, glow, flag
    a_<mesh>: float32 [n]     = baked ambient occlusion
    i_<mesh>: uint32 [m]      = triangle indices
    j_/w_<mesh>              = bone indices / weights (characters only)
    """
    dg = bpy.context.evaluated_depsgraph_get()
    info = {v['m'].name: v for v in MATS.values()}
    parts = {}
    allv, allf, base = [], [], 0
    for o in bpy.context.scene.objects:
        if o.type != 'MESH':
            continue
        ev = o.evaluated_get(dg)
        me = ev.to_mesh()
        me.calc_loop_triangles()
        nv, nt = len(me.vertices), len(me.loop_triangles)
        if not nt:
            continue
        co = np.empty(nv * 3, np.float32); me.vertices.foreach_get('co', co); co = co.reshape(-1, 3)
        mw = np.array(o.matrix_world, np.float32)
        co = co @ mw[:3, :3].T + mw[:3, 3]
        lv = np.empty(nt * 3, np.int32); me.loop_triangles.foreach_get('vertices', lv)
        ll = np.empty(nt * 3, np.int32); me.loop_triangles.foreach_get('loops', ll)
        ln = np.empty(len(me.loops) * 3, np.float32); me.corner_normals.foreach_get('vector', ln)
        nn = ln.reshape(-1, 3)[ll] @ np.linalg.inv(mw[:3, :3])
        nn /= np.maximum(np.linalg.norm(nn, axis=1, keepdims=True), 1e-6)
        m = info[o.data.materials[0].name]
        key = np.concatenate([lv[:, None], np.round(nn * 100).astype(np.int32)], 1)
        _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
        inv = inv.reshape(-1)
        P, N = co[lv[first]], nn[first]
        col = np.tile(np.array(m['color'], np.float32), (len(P), 1))
        if m['vary']:
            k = np.array([noise.noise(Vector(p) * 2.3) + .5 * noise.noise(Vector(p) * 9) for p in P], np.float32)
            col *= (1 + k * m['vary'])[:, None]
        V = np.concatenate([P, N, np.clip(col, 0, 1), np.tile(np.array([m['rough'], m['metal'], m['glow'], m['flag']], np.float32), (len(P), 1))], 1)
        if o.get('bind') == 'head' and weights:      # natural head size
            P = (P - HEAD_PIVOT) * HEAD_SCALE + HEAD_PIVOT
        part = parts.setdefault(o.get('prop', 'main'), dict(V=[], I=[], J=[], W=[], n=0))
        part['V'].append(V); part['I'].append(inv + part['n']); part['n'] += len(P)
        if weights:
            j, wt = weights(o.get('bind', 'chest'), P)
            part['J'].append(j); part['W'].append(wt)
        if m['glow'] < 3 and not o.get('prop'):
            allv.append(co); allf.append(lv.reshape(-1, 3) + base); base += nv
        ev.to_mesh_clear()
    bvh = BVHTree.FromPolygons(np.concatenate(allv).tolist(), np.concatenate(allf).tolist())
    out, total = {}, 0
    for name, p in parts.items():
        V = np.concatenate(p['V']).astype(np.float32)
        ao = _shade(V[:, :3], V[:, 3:6], bvh, rays, reach) if name == 'main' else np.ones(len(V), np.float32)
        V[:, [1, 2]] = V[:, [2, 1]] * (1, -1)      # Blender z-up -> app y-up
        V[:, [4, 5]] = V[:, [5, 4]] * (1, -1)
        out['v_' + name] = V.astype(np.float16) if name != 'main' or weights else V
        out['a_' + name] = (ao * 255).astype(np.uint8)
        out['i_' + name] = np.concatenate(p['I']).astype(np.uint32)
        if weights:
            out['j_' + name] = np.concatenate(p['J']).astype(np.uint8)
            out['w_' + name] = np.concatenate(p['W']).astype(np.float32)
        total += len(out['i_' + name]) // 3
    for k, v in (meta or {}).items():
        out[k] = v
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(path, **out)
    print(f'EXPORTED {os.path.basename(path)}: {total} triangles, meshes {sorted(parts)}, {os.path.getsize(path) // 1024} KB')


def save_blend(name):
    p = os.path.join(ROOT, 'blender', name + '.blend')
    bpy.ops.wm.save_as_mainfile(filepath=p, compress=True)
