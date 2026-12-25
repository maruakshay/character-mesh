"""Cinematic render: replays a recorded take with realistic materials, film cameras and traced light.

Normally started by `python -m character_mesh.cinematic <take>`. By hand:
  blender -b --python blender/cinematic.py -- <take folder> <frames folder> '{"quality": "high", "fps": 24}'
"""
import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import bpy
import numpy as np
from mathutils import Euler, Matrix, Vector, noise

import build_characters as bc
import realism
from kit import HEAD_PIVOT, HEAD_SCALE, ROOT, SKIN_FLAG

take, out, opt = sys.argv[-3], sys.argv[-2], json.loads(sys.argv[-1])
Q = {'draft': dict(samples=20, scale=50), 'medium': dict(samples=36, scale=75), 'high': dict(samples=80, scale=100)}[opt.get('quality', 'medium')]
info = json.load(open(os.path.join(take, 'take.json'))); D = dict(np.load(os.path.join(take, 'motion.npz'))); N = info['frames']; FPS = opt.get('fps', 24)
C = Matrix(((1, 0, 0, 0), (0, 0, -1, 0), (0, 1, 0, 0), (0, 0, 0, 1))); CI = C.inverted()      # app axes -> Blender axes
conv = lambda m: C @ Matrix([[float(v) for v in r] for r in m]) @ CI
P = lambda v: Vector((float(v[0]), -float(v[2]), float(v[1])))
row = lambda f: min(N - 1, int(f * info['fps'] / FPS))
TOTAL = int(N * FPS / info['fps'])
sys.path.insert(0, os.path.join(ROOT, 'character_mesh'))
TRI = json.load(open(os.path.join(take, 'face_topology.json')))
os.makedirs(out, exist_ok=True)


JOINTS = [np.array(bc.REST[n]) for n in bc.NAMES if n[:-2] in ('fore', 'shin', 'thigh', 'arm', 'foot')] + [np.array((x, -.05, .97)) for x in (-.1, 0, .1)]


def smooth_rows(a, k=2):
    """Small time blur that removes the last tracking jitter."""
    w = np.exp(-np.arange(-k, k + 1) ** 2 / (k * .9) ** 2 / 2); w /= w.sum(); p = np.pad(a, [(k, k)] + [(0, 0)] * (a.ndim - 1), 'edge')
    return sum(w[i] * p[i:i + len(a)] for i in range(2 * k + 1))


def load_character(name):
    with bpy.data.libraries.load(os.path.join(HERE, name + '.blend')) as (src, dst): dst.objects = src.objects
    objs = [o for o in dst.objects if o and o.type == 'MESH']; dg_col = bpy.context.scene.collection
    for o in objs: dg_col.objects.link(o)
    bpy.context.view_layer.update(); dg = bpy.context.evaluated_depsgraph_get()
    ad = bpy.data.armatures.new('rig'); rig = bpy.data.objects.new('rig', ad); dg_col.objects.link(rig); bpy.context.view_layer.objects.active = rig; bpy.ops.object.mode_set(mode='EDIT')
    for n in bc.NAMES: b = ad.edit_bones.new(n); b.head = bc.REST[n]; b.tail = bc.REST[n] + Vector((0, 0, .05))
    bpy.ops.object.mode_set(mode='OBJECT'); made = []
    for o in objs:
        me = bpy.data.meshes.new_from_object(o.evaluated_get(dg)); mw = np.array(o.matrix_world, np.float32); co = np.empty(len(me.vertices) * 3, np.float32); me.vertices.foreach_get('co', co); co = co.reshape(-1, 3) @ mw[:3, :3].T + mw[:3, 3]
        if o.get('bind') == 'head': co = (co - HEAD_PIVOT) * HEAD_SCALE + HEAD_PIVOT
        me.vertices.foreach_set('co', co.reshape(-1)); me.update()
        if realism.KIND.get(me.materials[0].name.split('.')[0]) in ('canvas', 'wool', 'nylon', 'denim') and o.get('bind') != 'head' and len(me.vertices) > 700:
            no = np.empty(len(co) * 3, np.float32); me.vertices.foreach_get('normal', no); co = realism.folds(co, no.reshape(-1, 3), JOINTS).astype(np.float32); me.vertices.foreach_set('co', co.reshape(-1)); me.update()
        q = bpy.data.objects.new(o.name, me); dg_col.objects.link(q); J, W = bc.weights(o.get('bind', 'chest'), co)
        for b in np.unique(J[W > 0]):
            g = q.vertex_groups.new(name=bc.NAMES[b]); k = (W * (J == b)).sum(1)
            for i in np.nonzero(k > .001)[0]: g.add([int(i)], float(k[i]), 'REPLACE')
        realism.rest_attribute(q); q.modifiers.new('arm', 'ARMATURE').object = rig
        if len(me.polygons) < 9000: s = q.modifiers.new('sub', 'SUBSURF'); s.levels = s.render_levels = 1
        bpy.data.objects.remove(o); made.append(q)
    return rig, made


def face_object():
    """The live face: the recorded camera picture on the tracked mesh, shaded as skin."""
    me = bpy.data.meshes.new('face'); me.from_pydata([(0, 0, 0)] * 468, [], TRI['triangles']); o = bpy.data.objects.new('face', me); bpy.context.scene.collection.objects.link(o)
    for p in me.polygons: p.use_smooth = True
    me.uv_layers.new(name='uv'); a = me.attributes.new('blend', 'FLOAT', 'POINT'); a.data.foreach_set('value', TRI['alpha'])
    m = bpy.data.materials.new('face'); me.materials.append(m); T = realism.Nodes(m); uv = T.n('ShaderNodeUVMap', uv_map='uv'); im = T.n('ShaderNodeTexImage', extension='EXTEND', interpolation='Cubic'); T.link(uv, 0, im, 0)
    hs = T.n('ShaderNodeHueSaturation'); hs.inputs['Value'].default_value = opt.get('face_light', .80); hs.inputs['Saturation'].default_value = 1.04; T.link(im, 0, hs, 'Color')
    T.set(Base_Color=hs.outputs[0], Roughness=T.rng(T.tex(60, 5), .36, .56), Subsurface_Weight=.12, Subsurface_Radius=(1., .30, .15), Subsurface_Scale=.006, Specular_IOR_Level=.45)
    T.t.links.new(hs.outputs[0], T.b.inputs['Emission Color']); T.b.inputs['Emission Strength'].default_value = .10      # keeps the eyes readable in dark places
    T.bump((T.tex(620, 2, kind='cells'), .16, .0004), (T.tex(90, 5), .12, .0006))
    at = T.n('ShaderNodeAttribute'); at.attribute_name = 'blend'; clear = T.n('ShaderNodeBsdfTransparent'); mx = T.n('ShaderNodeMixShader'); sm = T.n('ShaderNodeMapRange', interpolation_type='SMOOTHERSTEP'); T.link(at, 'Fac', sm, 0); T.link(sm, 0, mx, 0); T.link(clear, 0, mx, 1); T.link(T.b, 0, mx, 2); T.link(mx, 0, T.out, 'Surface')
    s = o.modifiers.new('s', 'SUBSURF'); s.levels = s.render_levels = 2; s.boundary_smooth = 'PRESERVE_CORNERS'
    cols = np.zeros((468, 3), np.float32); realism.rest_attribute(o); return o, im


def lights(place, env):
    sc = bpy.context.scene; w = bpy.data.worlds.new('w'); sc.world = w; w.use_nodes = True; t = w.node_tree; n = t.nodes; bg = n['Background']; s = env['sky']
    co = n.new('ShaderNodeTexCoord'); sp = n.new('ShaderNodeSeparateXYZ'); t.links.new(co.outputs['Generated'], sp.inputs[0]); r = n.new('ShaderNodeValToRGB'); t.links.new(sp.outputs[2], r.inputs[0]); e = r.color_ramp.elements
    e[0].position, e[0].color = 0., (*s['horizon'], 1); e[1].position, e[1].color = .62, (*s['top'], 1); m = e.new(.16); m.color = (*[a * .62 + b * .38 for a, b in zip(s['horizon'], s['top'])], 1); last = r.outputs[0]
    mixn = lambda a, b, f, mode: (lambda q: ([t.links.new(x, y) if hasattr(x, 'is_output') else setattr(y, 'default_value', x) for x, y in zip((f, a, b), [i for i in q.inputs if i.enabled])], next(o for o in q.outputs if o.enabled))[1])(n.new('ShaderNodeMix') if False else _mix(n, mode))
    if place in ('forest', 'castle', 'rooftop', 'market', 'crystals'):       # clouds
        mp = n.new('ShaderNodeMapping'); mp.inputs['Scale'].default_value = (1.6, 1.6, 6.5); t.links.new(co.outputs['Generated'], mp.inputs[0]); c = n.new('ShaderNodeTexNoise'); c.inputs['Scale'].default_value = 1.7; c.inputs['Detail'].default_value = 13; c.inputs['Roughness'].default_value = .60; c.inputs['Distortion'].default_value = .5; t.links.new(mp.outputs[0], c.inputs['Vector']); cr = n.new('ShaderNodeValToRGB'); cr.color_ramp.elements[0].position, cr.color_ramp.elements[1].position = .47, .74; t.links.new(c.outputs[0], cr.inputs[0])
        g = s.get('glow', s['horizon']); last = mixn(last, (*[min(1.6, a * .55 + b * .45 + .05) for a, b in zip(g, s['horizon'])], 1), cr.outputs[0], 'MIX')
    if s.get('stars'):
        v = n.new('ShaderNodeTexVoronoi'); v.inputs['Scale'].default_value = 190; t.links.new(co.outputs['Generated'], v.inputs['Vector']); sr = n.new('ShaderNodeValToRGB'); sr.color_ramp.elements[0].color = (6, 6.3, 7, 1); sr.color_ramp.elements[1].color = (0, 0, 0, 1); sr.color_ramp.elements[1].position = .075; t.links.new(v.outputs['Distance'], sr.inputs[0]); k = n.new('ShaderNodeTexNoise'); k.inputs['Scale'].default_value = 60; t.links.new(co.outputs['Generated'], k.inputs['Vector']); kr = n.new('ShaderNodeValToRGB'); kr.color_ramp.elements[0].position, kr.color_ramp.elements[1].position = .52, .68; t.links.new(k.outputs[0], kr.inputs[0])
        last = mixn(last, mixn(sr.outputs[0], kr.outputs[0], 1., 'MULTIPLY'), min(1., s['stars'] * .8), 'ADD')
    t.links.new(last, bg.inputs[0]); bg.inputs[1].default_value = dict(ship=.55, crystals=.62, forest=1.15, castle=.55, market=.55, rooftop=.55)[place]
    d = P(env['sun']).normalized(); L = bpy.data.lights.new('sun', 'SUN'); o = bpy.data.objects.new('sun', L); sc.collection.objects.link(o); o.rotation_euler = d.to_track_quat('Z', 'Y').to_euler(); c = np.array(env['sun_color'], float); L.color = c / c.max(); L.energy = float(c.max()) * dict(ship=.9, crystals=2.2, forest=6.5, castle=3.2, market=.35, rooftop=5.6)[place]; L.angle = math.radians(1.2 if place in ('forest', 'rooftop', 'crystals') else 6)
    for i, (p, col, r) in enumerate(env['lamps']):
        c = np.array(col, float); L = bpy.data.lights.new(f'lamp{i}', 'POINT'); L.color = c / c.max(); L.energy = float(c.max()) * 13; L.shadow_soft_size = .16; o = bpy.data.objects.new(f'lamp{i}', L); o.location = P(p); o.visible_camera = o.visible_glossy = False; sc.collection.objects.link(o)
    # Film lights that travel with the actor: large soft key, cool fill, rim from behind.
    tint = np.array(env['rim'], float); tint /= tint.max(); rigs = []
    for n_, loc, size, e, col in (('key', (-1.7, -2.3, 2.7), 1.3, 34, (1., .93, .85)), ('fill', (2.2, -2.2, 1.6), 1.8, 9, (.80, .88, 1.)), ('rimA', (1.5, 1.7, 2.6), .7, 46, tuple(tint)), ('rimB', (-1.6, 1.6, 2.2), .6, 24, tuple(tint * .7 + .3))):
        L = bpy.data.lights.new(n_, 'AREA'); L.size = size; L.energy = e * dict(ship=.8, market=.85, forest=1., castle=.9, crystals=.95, rooftop=1.)[place]; L.color = col; o = bpy.data.objects.new(n_, L); sc.collection.objects.link(o); o.location = loc; o.rotation_euler = (Vector(loc) - Vector((0, 0, 1.45))).to_track_quat('Z', 'Y').to_euler(); o.visible_camera = o.visible_volume_scatter = False; rigs.append((o, Vector(loc)))
    haze = dict(ship=.012, crystals=.010, forest=.013, castle=.012, market=.016, rooftop=.007)[place]
    if haze and opt.get('haze', opt.get('quality') == 'high'):
        bpy.ops.mesh.primitive_cube_add(size=1, location=(0, 14, 7)); v = bpy.context.object; v.name = 'haze'; v.scale = (60, 50, 16) if place != 'ship' else (12.4, 8, 9); v.location = (0, 14, 7) if place != 'ship' else (0, .2, 2); m = bpy.data.materials.new('haze'); m.use_nodes = True; t = m.node_tree; t.nodes.clear(); a = t.nodes.new('ShaderNodeVolumeScatter'); a.inputs['Density'].default_value = haze; a.inputs['Anisotropy'].default_value = .45; f = np.array(env['fog_color'], float); a.inputs['Color'].default_value = (*(f / f.max() * .4 + .6), 1); q = t.nodes.new('ShaderNodeOutputMaterial'); t.links.new(a.outputs[0], q.inputs['Volume']); v.data.materials.append(m)
    return rigs


def _mix(n, mode): m = n.new('ShaderNodeMix'); m.data_type = 'RGBA'; m.blend_type = mode; return m


# name: (lens mm, distance, height of camera, height of aim, side, dolly per second, side drift per second, f-stop)
ANGLES = {'establish': (32, 4.3, 1.15, 1.40, -.9, -.16, .10, 4.0), 'medium': (55, 3.3, 1.50, 1.36, .35, -.06, .03, 2.2), 'close': (80, 2.05, 1.60, 1.545, -.22, -.03, .02, 1.8),
          'hero': (38, 2.9, .62, 1.30, .7, -.07, -.05, 2.8), 'side': (65, 2.9, 1.55, 1.44, -1.35, 0, .05, 2.0), 'action': (40, 3.7, 1.30, 1.32, .2, -.10, .02, 3.2)}


def plan_shots():
    """Choose a camera for each moment: wide at the start of a place, wide for powers and walking, close for talking."""
    shots = []; pw = D['power']; x = D['bones'][:, 0, 0, 3]; order = ['medium', 'close', 'hero', 'side', 'close']
    for i, (a, who, place) in enumerate(info['shots']):
        b = info['shots'][i + 1][0] if i + 1 < len(info['shots']) else N; f, k = a, 0
        while f < b:
            left = (b - f) / info['fps']; dur = 3.2 if f == a else 3.6
            if left - dur < 1.6: dur = left
            g = min(b, f + max(1, round(dur * info['fps']))); seg = slice(f, g)
            kind = 'establish' if f == a else 'action' if pw[seg].max() > .8 or abs(x[g - 1] - x[f]) > .5 else order[k % len(order)]
            k += kind not in ('establish', 'action'); shots.append((f, g, kind if opt.get('camera', 'film') == 'film' else 'recorded', who, place)); f = g
    return shots


def setup(who, place):
    bpy.ops.wm.open_mainfile(filepath=os.path.join(HERE, place + '.blend')); sc = bpy.context.scene; env = json.load(open(os.path.join(ROOT, 'assets', 'places', place + '.json')))
    scenery = [o for o in sc.objects if o.type == 'MESH']; bpy.context.view_layer.update()
    for o in scenery: realism.rest_attribute(o); realism.refine(o, realism.KIND.get(f"{o.data.materials[0].name.split('.')[0]}@{place}", realism.KIND.get(o.data.materials[0].name.split('.')[0])))
    realism.dress(place, scenery); scenery = [o for o in sc.objects if o.type == 'MESH']; rig, body = load_character(who); face, tex = face_object(); rigs = lights(place, env)
    glow, skins = [], []
    for m in list(bpy.data.materials):
        if 'flag' not in m: continue
        b = next((n for n in m.node_tree.nodes if n.type == 'BSDF_PRINCIPLED'), None)
        g = dict(color=tuple(b.inputs['Base Color'].default_value)[:3], rough=b.inputs['Roughness'].default_value, metal=b.inputs['Metallic'].default_value, glow=b.inputs['Emission Strength'].default_value, size=1.); fl = m['flag']; owner = place if any(o.data.materials[0] == m for o in scenery) else who
        s = realism.material(m, g, owner)
        if fl == 2. and s: glow.append((s, s.default_value))
        if fl == SKIN_FLAG: skins.append((m, g['color']))
    empties = {}
    for o in list(sc.objects):
        p = o.get('prop')
        if p:
            if p not in empties: e = bpy.data.objects.new('move_' + p, None); sc.collection.objects.link(e); empties[p] = e
            o.parent = empties[p]
    cam = bpy.data.objects.new('cam', bpy.data.cameras.new('cam')); sc.collection.objects.link(cam); sc.camera = cam; cam.data.dof.use_dof = True; cam.data.dof.aperture_blades = 7; cam.data.sensor_width = 36; cam.data.sensor_fit = 'HORIZONTAL'
    # keyframes for everything that moves, so that motion blur is right
    first = min(f for f in range(TOTAL) if any(s[0] <= row(f) < s[1] and (s[3], s[4]) == (who, place) for s in SHOTS)); bones = BONES
    for b in rig.pose.bones: b.rotation_mode = 'QUATERNION'
    rest = {n: rig.data.bones[n].matrix_local.copy() for n in bc.NAMES}; frames = [f for f in FRAMES if (lambda s: (s[3], s[4]) == (who, place))(shot_at(f))]; keys = sorted({k for f in frames for k in (f - 1, f, f + 1)})
    face.rotation_mode = 'QUATERNION'
    for f in keys:
        r = row(max(0, f)); glob = {n: conv(bones[r, i]) @ rest[n] for i, n in enumerate(bc.NAMES)}
        for n in bc.NAMES:
            pb = rig.pose.bones[n]; pb.matrix_basis = rest[n].inverted() @ glob[n]; pb.keyframe_insert('location', frame=f); pb.keyframe_insert('rotation_quaternion', frame=f)
        face.matrix_world = conv(FACE_M[r]); face.keyframe_insert('location', frame=f); face.keyframe_insert('rotation_quaternion', frame=f)
        for p, e in empties.items():
            e.rotation_mode = 'QUATERNION'; e.matrix_world = conv(D['prop_' + p][r]) if 'prop_' + p in D else Matrix.Translation((0, 0, -50)); e.keyframe_insert('location', frame=f); e.keyframe_insert('rotation_quaternion', frame=f)
    burst = bpy.data.lights.new('burst', 'POINT'); burst.color = [v / max(env['flash']) for v in env['flash']]; burst.shadow_soft_size = .12; bo = bpy.data.objects.new('burst', burst); bo.visible_camera = False; sc.collection.objects.link(bo)
    r = sc.render; r.engine = 'CYCLES'; c = sc.cycles; c.samples = opt.get('samples', Q['samples']); c.use_adaptive_sampling = True; c.adaptive_threshold = opt.get('threshold', .02); c.use_denoising = True; c.max_bounces = 8; c.diffuse_bounces = 3; c.glossy_bounces = 4; c.transmission_bounces = 6; c.volume_bounces = 0; c.sample_clamp_indirect = 4; c.caustics_reflective = c.caustics_refractive = False
    pref = bpy.context.preferences.addons['cycles'].preferences
    for dev in ('METAL', 'OPTIX', 'CUDA', 'HIP', 'ONEAPI'):
        try: pref.compute_device_type = dev; pref.get_devices(); gpu = [d for d in pref.devices if d.type == dev]
        except TypeError: continue
        if gpu:
            for d in pref.devices: d.use = d.type == dev
            c.device = 'GPU'; break
    try: c.denoiser = 'OPENIMAGEDENOISE'; c.denoising_use_gpu = c.device == 'GPU'
    except (TypeError, AttributeError): pass
    w, h = info['shape']; big = max(w, h); w, h = round(w * 1920 / big), round(h * 1920 / big); r.resolution_x, r.resolution_y, r.resolution_percentage = w, h, opt.get('scale', Q['scale']); r.fps = FPS; r.use_motion_blur = True; r.motion_blur_shutter = .5; r.use_persistent_data = True; r.image_settings.file_format = 'PNG'
    sc.view_settings.view_transform = 'AgX'; sc.view_settings.look = 'AgX - Medium High Contrast'; sc.view_settings.exposure = dict(ship=.45, crystals=.25, forest=.10, castle=.25, market=.65, rooftop=.0)[place]
    return dict(sc=sc, env=env, rig=rig, face=face, tex=tex, glow=glow, skins=skins, cam=cam, lights=rigs, burst=bo, who=who, place=place)


def shot_at(f):
    r = row(f); return next(s for s in SHOTS if s[0] <= r < s[1])


def aim(W, f, s):
    r = row(f); t = (r - s[0]) / info['fps']; cam = W['cam']; tall = W['sc'].render.resolution_y > W['sc'].render.resolution_x; head = conv(FACE_M[r]).translation; x = float(CAMX[r])
    if s[2] == 'recorded': v = D['view'][r]; loc, at = P(v[:3]), P(v[3:6]); h = (20.25 if tall else 36) * (W['sc'].render.resolution_y / W['sc'].render.resolution_x); lens = h / 2 / math.tan(v[6] / 2); stop = 2.8
    else:
        lens, dist, h, ah, side, dolly, drift, stop = ANGLES[s[2]]; dist *= 1.0 if tall else 1.12; lens *= 1.2 if tall else 1.; near = s[2] in ('close', 'side'); fx = head.x if near else x
        flip = -1 if (s[0] // 7) % 2 else 1; loc = Vector((fx + side * flip + drift * flip * t, -(dist + dolly * t), h)); at = Vector((fx + (0 if tall else .18 * flip), 0, ah + (head.z - 1.57) * .5 * near))
    q = t * .55 + s[0]; loc += Vector((noise.noise((q, 0, 0)), noise.noise((q, 5, 0)), noise.noise((q, 9, 0)))) * .022        # a person holds this camera
    d = (loc - at).to_track_quat('Z', 'Y').to_euler(); d.rotate_axis('Z', noise.noise((q, 13, 0)) * .006)
    cam.data.sensor_width = 20.25 if tall else 36; cam.location, cam.rotation_euler = loc, d; cam.data.lens = lens; cam.data.dof.focus_distance = max(.3, (loc - head - Vector((0, -.09, 0))).length); cam.data.dof.aperture_fstop = stop


def frame(W, f):
    t0 = time.time(); r = row(f); sc = W['sc']; me = W['face'].data; v = FACE_V[r]; co = np.stack([v[:, 0], -v[:, 2], v[:, 1]], 1); me.vertices.foreach_set('co', co.astype(np.float32).reshape(-1)); uv = D['uv'][r]; li = np.empty(len(me.loops), np.int32); me.loops.foreach_get('vertex_index', li); u = uv[li].copy(); u[:, 1] = 1 - u[:, 1]; me.uv_layers[0].data.foreach_set('uv', u.astype(np.float32).reshape(-1)); me.update()
    p = os.path.join(take, 'face_frames', f"{int(D['picture'][r]) + 1:05d}.jpg"); old = W['tex'].image; W['tex'].image = bpy.data.images.load(p, check_existing=True)
    if old and old != W['tex'].image: bpy.data.images.remove(old)
    pw = float(D['power'][r])
    for s, b in W['glow']: s.default_value = b * (.75 + pw * 2.4)
    for m, c in W['skins']:
        for n in m.node_tree.nodes:
            if n.type == 'MIX':
                e = [i for i in n.inputs if i.enabled]; k = [float(q) for q in D['skin'][r]]; e[1].default_value, e[2].default_value = (*[q * .82 for q in k], 1), (*[min(1, q * 1.06) for q in k], 1)
    hand = P(D['hands'][r][0] if D['hands'][r][0][1] > D['hands'][r][1][1] else D['hands'][r][1]); W['burst'].location = hand + Vector((0, -.12, .04)); W['burst'].data.energy = max(0, pw - .05) ** 2 * 90
    sc.frame_set(f); s = shot_at(f)
    for g in (-1, 1): aim(W, f, s)
    bx = float(CAMX[r])
    for o, l in W['lights']: o.location = l + Vector((bx, 0, 0))
    W['face'].hide_render = bool(D['has_face'][r] < .5)
    sc.render.filepath = os.path.join(out, f'{f:05d}.png'); bpy.ops.render.render(write_still=True); print(f'FRAME {f} {s[2]} {time.time() - t0:.1f}s', flush=True)


SHOTS = plan_shots(); FRAMES = opt.get('frames') or list(range(*opt.get('range', [0, TOTAL]))); FRAMES = [f for f in FRAMES if f < TOTAL and not os.path.exists(os.path.join(out, f'{f:05d}.png'))]
FACE_V = smooth_rows(D['face'], 1); BONES, FACE_M = smooth_rows(D['bones']), smooth_rows(D['face_matrix']); CAMX = smooth_rows(D['bones'][:, 0, 0, 3], 14)
for i, s in enumerate(info['shots'][1:]):        # do not blur across a change of place
    a = s[0]; k = slice(max(0, a - 3), a + 3); BONES[k], FACE_M[k], FACE_V[k] = D['bones'][k], D['face_matrix'][k], D['face'][k]; CAMX[max(0, a - 15):a] = D['bones'][max(0, a - 15):a, 0, 0, 3]; CAMX[a:a + 15] = D['bones'][a:a + 15, 0, 0, 3]
print('SHOTS', [(round(a / info['fps'], 1), k, p) for a, b, k, w, p in SHOTS], flush=True)
W = None
for f in FRAMES:
    s = shot_at(f)
    if W is None or (W['who'], W['place']) != (s[3], s[4]): W = setup(s[3], s[4])
    frame(W, f)
print('DONE', flush=True)
