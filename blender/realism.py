"""Turn the simple game materials into realistic ones, and add leaves, grass and surface detail."""
import math
import random

import bpy
import numpy as np
from mathutils import Vector, noise

# material name -> kind of surface. Names come from build_characters.py and build_places.py.
KIND = {}
for kind, names in {
    'canvas': 'suit cloth shirt clothC cap', 'wool': 'cloak lining tunic trousers pink banner', 'nylon': 'jacket capm teal clothA clothB sA sB sC', 'denim': 'jeans',
    'leather': 'leather leather2 seat', 'rubber': 'glove dark rubber sole', 'paint': 'trim shellw hull orange white autoY autoG tank wall@ship wall2@ship trim@ship',
    'metal': 'metal steel gold brass iron coin pipe', 'floor': 'floor floor2', 'stone': 'stone stone2 tileA tileB road road2 path ter ter2 dome', 'rock': 'rockp rockd hill', 'ground': 'sand moss soil',
    'bark': 'bark bark2', 'wood': 'wood wood2 stick shut', 'plaster': 'plA plB plC plD trim@market wall@rooftop wall2@rooftop cA@rooftop cB@rooftop cC@rooftop cD@rooftop',
    'leaf': 'leaf leaf2 leaf3', 'skin': 'skin skin2', 'hair': 'hair', 'crystal': 'cA cB cC gem orb', 'soft': 'stem cap@forest gcap flower mari belly horn', 'scale': 'scale', 'wing': 'wing', 'paper': 'k1 k2 k3 k4 k5 k6 k7 k8',
    'glass': 'glass', 'liquid': 'chai', 'clay': 'pot', 'planet': 'planet ring', 'screen': 'screen screen2'}.items():
    for n in names.split(): KIND[n] = kind


class Nodes:
    """Short way to build a shader."""

    def __init__(self, m):
        m.use_nodes = True; self.t = m.node_tree; self.t.nodes.clear()
        self.out = self.n('ShaderNodeOutputMaterial'); self.b = self.n('ShaderNodeBsdfPrincipled'); self.link(self.b, 0, self.out, 'Surface')
        a = self.n('ShaderNodeAttribute'); a.attribute_name = 'rest'; self.co = a.outputs['Vector']

    def n(self, kind, **k):
        o = self.t.nodes.new(kind)
        for a, v in k.items(): setattr(o, a, v)
        return o

    def link(self, a, i, b, j): self.t.links.new(a.outputs[i] if not hasattr(a, 'is_output') else a, b.inputs[j])

    def tex(self, scale, detail=6, rough=.6, stretch=(1, 1, 1), kind='noise', distort=0.):
        m = self.n('ShaderNodeMapping'); m.inputs['Scale'].default_value = [scale * s for s in stretch]; self.t.links.new(self.co, m.inputs[0])
        if kind == 'noise':
            t = self.n('ShaderNodeTexNoise'); t.inputs['Detail'].default_value = detail; t.inputs['Roughness'].default_value = rough; t.inputs['Distortion'].default_value = distort; out = t.outputs[0]
        elif kind == 'wave': t = self.n('ShaderNodeTexWave'); t.inputs['Distortion'].default_value = distort; t.inputs['Detail'].default_value = detail; out = t.outputs['Factor' if 'Factor' in t.outputs else 'Fac']
        else: t = self.n('ShaderNodeTexVoronoi', feature='DISTANCE_TO_EDGE' if kind == 'cells' else 'F1'); out = t.outputs['Distance']
        t.inputs['Scale'].default_value = 1.; self.t.links.new(m.outputs[0], t.inputs['Vector']); return out

    def ramp(self, x, a, b, ca=(0, 0, 0), cb=(1, 1, 1)):
        r = self.n('ShaderNodeValToRGB'); e = r.color_ramp.elements; e[0].position, e[1].position = a, b; e[0].color, e[1].color = (*ca, 1), (*cb, 1); self.t.links.new(x, r.inputs[0]); return r.outputs[0]

    def rng(self, x, a, b):
        r = self.n('ShaderNodeMapRange'); r.inputs['From Min'].default_value, r.inputs['From Max'].default_value = .25, .75; r.inputs['To Min'].default_value, r.inputs['To Max'].default_value = a, b; self.t.links.new(x, r.inputs[0]); return r.outputs[0]

    def mix(self, f, a, b, mode='MIX'):
        m = self.n('ShaderNodeMix', data_type='RGBA', blend_type=mode); s = [i for i in m.inputs if i.enabled]
        for sock, v in zip(s, (f, a, b)):
            if hasattr(v, 'is_output'): self.t.links.new(v, sock)
            else: sock.default_value = v if isinstance(v, (int, float)) else (*v[:3], 1)
        return next(o for o in m.outputs if o.enabled)

    def bump(self, *layers):
        """layers: (texture, strength, depth in metres)"""
        last = None
        for x, s, d in layers:
            b = self.n('ShaderNodeBump'); b.inputs['Strength'].default_value = s; b.inputs['Distance'].default_value = d; self.t.links.new(x, b.inputs['Height'])
            if last: self.t.links.new(last, b.inputs['Normal'])
            last = b.outputs[0]
        self.t.links.new(last, self.b.inputs['Normal'])

    def set(self, **k):
        for a, v in k.items():
            s = self.b.inputs[a.replace('_', ' ')]
            if hasattr(v, 'is_output'): self.t.links.new(v, s)
            else: s.default_value = v if isinstance(v, (int, float)) or len(v) == 4 or s.type == 'VECTOR' else (*v, 1)


def mul(c, k): return tuple(min(1, v * k) for v in c)


def material(m, info, place):
    """info: colour (linear), rough, metal, glow from the game material. Returns the glow socket, or None."""
    name = m.name.split('.')[0]; kind = KIND.get(f'{name}@{place}', KIND.get(name, 'paint')); c, ro = info['color'], info['rough']; N = Nodes(m); glow = info['glow']; k = info['size']
    big, fine = N.tex(3.1, 8), N.tex(38, 6)
    if kind in ('canvas', 'wool', 'nylon', 'denim'):
        s = dict(canvas=900, wool=520, nylon=1100, denim=760)[kind]
        wa, wb = N.tex(s / 6.28, 0, stretch=(1, 0, .35), kind='wave'), N.tex(s / 6.28, 0, stretch=(.0, 0, 1), kind='wave')
        folds = N.tex(6, 3, .45, (1, 1, .32), distort=.5); weave = N.mix(.5, wa, wb)
        col = N.mix(N.ramp(big, .35, .7), mul(c, .62), mul(c, 1.06)); col = N.mix(N.ramp(fine, .3, .75), col, mul(c, .8))
        if kind == 'denim': col = N.mix(N.ramp(folds, .52, .72), col, mul(c, 2.6))
        N.set(Base_Color=col, Roughness=.96 if kind != 'nylon' else .62, Sheen_Weight=.10 if kind != 'nylon' else .04, Sheen_Roughness=.5, Specular_IOR_Level=.12 if kind != 'nylon' else .3)
        N.bump((folds, 1., .055), (N.tex(13, 4, .5, (1, 1, .6), distort=.7), .6, .010), (N.tex(24, 5, .6, distort=.6), .35, .004), (weave, .12, .0005))
    elif kind == 'leather':
        N.set(Base_Color=N.mix(N.ramp(N.tex(5, 7, .6), .30, .80), mul(c, .60), mul(c, 1.15)), Roughness=N.rng(fine, .38, .68)); N.bump((N.tex(9, 5), .4, .006), (N.tex(260, 2, kind='cells'), .45, .0011))
    elif kind == 'rubber': N.set(Base_Color=N.mix(N.ramp(big, .4, .75), mul(c, .5), mul(c, 1.1)), Roughness=N.rng(fine, .45, .78)); N.bump((N.tex(16, 4), .35, .004), (N.tex(300, 2), .25, .0006))
    elif kind in ('paint', 'floor'):
        wear = N.ramp(N.tex(5.5, 12, .74), .60, .66); scr = N.ramp(N.tex(26, 4, .5, (1, 14, 1), distort=.3), .66, .70); d = N.mix(.35, wear, scr, 'ADD'); dirt = N.ramp(N.tex(2.4, 10, .7), .35, .72)
        N.set(Base_Color=N.mix(d, N.mix(dirt, mul(c, .74), c), (.20, .19, .18)), Roughness=N.rng(fine, max(.16, ro - .18), min(.8, ro + .2)), Coat_Weight=.35 if kind == 'paint' else .1, Coat_Roughness=.18, Metallic=.55 if kind == 'floor' else 0.)
        N.bump((d, -.25, .0012), (N.tex(420, 2), .10, .0004))
    elif kind == 'metal':
        N.set(Base_Color=N.mix(N.ramp(N.tex(8, 10, .7), .42, .74), c, mul(c, .30)), Metallic=1., Roughness=N.rng(N.tex(14, 10, .7), .14, .52), Anisotropic=.3); N.bump((N.tex(60, 6, .6, (1, 9, 1)), .12, .0008), (N.tex(10, 4), .15, .003))
    elif kind in ('stone', 'plaster', 'clay'):
        cr = N.mix(N.ramp(N.tex(1.7, 6, .6), .50, .60), (1, 1, 1), N.ramp(N.tex(1.5, 3, kind='cells'), .0, .012)); pit = N.tex(55, 8, .7); stain = N.ramp(N.tex(1.1, 10, .68, (1, 1, .28)), .36, .70)
        col = N.mix(stain, mul(c, .42), mul(c, 1.05)); col = N.mix(N.ramp(pit, .34, .62), mul(c, .55), col); col = N.mix(cr, mul(c, .25), col) if kind == 'stone' else col
        wet = place == 'market' and name.startswith('road')
        N.set(Base_Color=col, Roughness=N.rng(big, .06, .55) if wet else N.rng(pit, .62, .96), Specular_IOR_Level=.5)
        N.bump((N.tex(7, 10, .62), .7, .018 if kind == 'stone' else .007), (pit, .5, .003), *(((cr, .5, .006),) if kind == 'stone' else ()))
    elif kind == 'rock':
        N.set(Base_Color=N.mix(N.ramp(N.tex(2.2, 12, .72), .36, .68), mul(c, .30), mul(c, 1.45)), Roughness=.9); N.bump((N.tex(3.2, 12, .66), 1., .09), (N.tex(26, 10, .7), .6, .008), (N.tex(1.3, 4, stretch=(1, 1, 5)), .5, .05))
    elif kind == 'ground':
        N.set(Base_Color=N.mix(N.ramp(N.tex(1.6, 12, .7), .36, .66), mul(c, .34), mul(c, 1.05)), Roughness=.95); N.bump((N.tex(2.1, 6, stretch=(.5, 1.6, 1), distort=1.2), .8, .05), (N.tex(18, 12, .75), .8, .012), (N.tex(140, 4), .5, .002))
    elif kind == 'bark':
        r = N.tex(6.5, 10, .68, (1, 1, .16), distort=.9); moss = N.ramp(N.tex(2.3, 8, .7), .55, .66)
        N.set(Base_Color=N.mix(moss, N.mix(N.ramp(r, .36, .64), mul(c, .22), mul(c, 1.3)), (.07, .13, .035)), Roughness=.95); N.bump((r, 1., .06), (N.tex(48, 8, .7, (1, 1, .3)), .6, .006))
    elif kind == 'wood':
        g = N.tex(5, 8, .6, (1, 7, 7) if name != 'shut' else (7, 7, 1), distort=1.1); N.set(Base_Color=N.mix(N.ramp(g, .34, .66), mul(c, .30), mul(c, 1.2)), Roughness=N.rng(g, .72, .42)); N.bump((g, .45, .003), (N.tex(90, 6, .7, (1, 9, 9)), .3, .0008))
    elif kind == 'leaf': N.set(Base_Color=mul(c, .35), Roughness=.8)
    elif kind == 'skin': N.set(Base_Color=N.mix(N.ramp(N.tex(14, 6), .35, .7), mul(c, .82), mul(c, 1.08)), Roughness=N.rng(fine, .36, .56), Subsurface_Weight=.22, Subsurface_Radius=(1., .28, .14), Subsurface_Scale=.012); N.bump((N.tex(420, 3, kind='cells'), .22, .0006), (N.tex(34, 5), .2, .0015)); m['skin'] = 1
    elif kind == 'hair': N.set(Base_Color=mul(c, .7), Roughness=.34, Anisotropic=.7, Specular_IOR_Level=.6); N.bump((N.tex(150, 3, .6, (1, .25, .25), distort=.5), .9, .0035))
    elif kind == 'crystal': N.set(Base_Color=N.mix(.25, c, (1, 1, 1)), Roughness=N.rng(N.tex(5, 8), .02, .20), Transmission_Weight=.86, IOR=1.55, Subsurface_Weight=0.); N.bump((N.tex(4, 5, distort=2), .25, .02)); glow *= .30
    elif kind == 'soft': N.set(Base_Color=N.mix(N.ramp(N.tex(12, 8), .38, .68), mul(c, .6), mul(c, 1.1)), Roughness=N.rng(fine, .3, .6), Subsurface_Weight=.35, Subsurface_Radius=(1, .5, .3), Subsurface_Scale=.02); N.bump((N.tex(34, 6), .4, .003))
    elif kind == 'scale':
        s = N.tex(7.5, 0, kind='voronoi'); s2 = N.tex(24, 0, kind='voronoi'); N.set(Base_Color=N.mix(N.ramp(s, .1, .62), mul(c, 1.3), mul(c, .16)), Roughness=N.rng(N.tex(9, 8), .22, .52), Coat_Weight=.3, Coat_Roughness=.25); N.bump((s, -1., .055), (s2, -.6, .010), (N.tex(80, 6), .3, .002))
    elif kind == 'wing': v = N.tex(3.2, 4, kind='cells'); N.set(Base_Color=N.mix(N.ramp(v, .0, .035), mul(c, .50), mul(c, .95)), Roughness=.5, Transmission_Weight=.0, Subsurface_Weight=.5, Subsurface_Radius=(1, .3, .15), Subsurface_Scale=.05); N.bump((v, -.3, .006), (N.tex(30, 8), .5, .004))
    elif kind == 'paper': N.set(Base_Color=c, Roughness=.55, Transmission_Weight=.25, Subsurface_Weight=.3, Subsurface_Scale=.01); N.bump((N.tex(9, 5, distort=1), .4, .006)); glow *= .4
    elif kind == 'glass': N.set(Base_Color=(1, 1, 1), Roughness=.03, Transmission_Weight=1., IOR=1.5)
    elif kind == 'liquid': N.set(Base_Color=c, Roughness=.06, Transmission_Weight=.45, IOR=1.36, Coat_Weight=.8)
    elif kind == 'planet':
        bands = N.tex(.085, 12, .62, (1, 1, 4.5), distort=1.4); N.set(Base_Color=N.mix(N.ramp(bands, .32, .68), mul(c, .30), mul(c, 1.35)), Roughness=1., Specular_IOR_Level=0.)
        N.t.links.new(N.mix(N.ramp(bands, .32, .68), mul(c, .25), mul(c, 1.3)), N.b.inputs['Emission Color']); N.b.inputs['Emission Strength'].default_value = glow * .7; return None
    elif kind == 'screen': N.set(Base_Color=(.01, .01, .012), Roughness=.12, Coat_Weight=1.)
    if glow <= 0: return None
    flat = kind in ('paint', 'screen')
    if kind == 'screen':
        ln = N.ramp(N.tex(60, 0, stretch=(0, 0, 1), kind='wave'), .2, .8, (.55,) * 3, (1, 1, 1)); N.t.links.new(N.mix(1., c, ln, 'MULTIPLY'), N.b.inputs['Emission Color'])
    else: N.set(Emission_Color=c)
    if flat and kind == 'paint' and glow >= 4: N.set(Base_Color=mul(c, .8))
    s = N.b.inputs['Emission Strength']; s.default_value = glow * (2.2 if glow >= 4 else 1.); return s


def rest_attribute(o):
    """Surface patterns use the rest position, so that they stay on the cloth when the body moves."""
    me = o.data; co = np.empty(len(me.vertices) * 3, np.float32); me.vertices.foreach_get('co', co)
    mw = np.array(o.matrix_world, np.float32); co = (co.reshape(-1, 3) @ mw[:3, :3].T + mw[:3, 3]) if not o.get('prop') else co.reshape(-1, 3)
    a = me.attributes.get('rest') or me.attributes.new('rest', 'FLOAT_VECTOR', 'POINT'); a.data.foreach_set('vector', co.reshape(-1))


def folds(co, no, rest_joints, amount=1.):
    """Real cloth folds: ridges that run round the limb, deeper near elbows, knees and waist."""
    out = co.copy()
    for i, (p, n) in enumerate(zip(co, no)):
        near = max(math.exp(-float(np.sum((p - j) ** 2)) / .011) for j in rest_joints); v = Vector(p); warp = noise.noise(v * 5) * .05
        a = noise.noise(Vector((p[0] * 5 + warp * 8, p[1] * 5, (p[2] + warp) * 17))); b = noise.noise(Vector((p[0] * 14, p[1] * 11 + 7, p[2] * 25 + warp * 40)))
        out[i] += n * ((1 - abs(a)) ** 4 * (.0050 + .0100 * near) + (1 - abs(b)) ** 5 * (.0016 + .0040 * near) - .0035) * amount
    return out


def refine(o, kind):
    """Give simple shapes a finer, rougher surface."""
    if kind not in ('rock', 'bark', 'stone', 'ground') or o.get('prop'): return
    size = max(o.dimensions)
    if kind == 'stone' and (size > 7 or min(o.dimensions) < .06): return
    t = bpy.data.textures.get('rough_' + kind)
    if not t: t = bpy.data.textures.new('rough_' + kind, 'CLOUDS'); t.noise_scale = dict(rock=.55, bark=.22, stone=.16, ground=.35)[kind]; t.noise_depth = 5
    if kind == 'rock' and len(o.data.polygons) < 2000: s = o.modifiers.new('sub', 'SUBSURF'); s.subdivision_type = 'SIMPLE'; s.levels = s.render_levels = 3 if size > .6 else 2
    elif kind == 'bark': s = o.modifiers.new('sub', 'SUBSURF'); s.levels = s.render_levels = 3 if size > 3 else 2
    elif kind == 'stone' and size > .35 and len(o.data.polygons) < 400: s = o.modifiers.new('sub', 'SUBSURF'); s.subdivision_type = 'SIMPLE'; s.levels = s.render_levels = 3
    elif kind == 'ground': s = o.modifiers.new('sub', 'SUBSURF'); s.levels = s.render_levels = 1
    d = o.modifiers.new('rough', 'DISPLACE'); d.texture = t; d.texture_coords = 'GLOBAL'; d.mid_level = .5; d.strength = dict(rock=min(.45, size * .22), bark=.10, stone=.022, ground=.05)[kind]


def leaf_mesh(name, length, width, color, bend=.25, translucent=.45, rough=.5):
    n = 5; v, f = [], []
    for i in range(n + 1):
        t = i / n; w = width * math.sin(math.pi * min(1, t * .93 + .05)) ** .8 * .5; z = bend * length * (t - t * t * 1.6)
        v += [(-w, t * length, z + w * .35), (0, t * length, z), (w, t * length, z + w * .35)]
        if i: a = 3 * (i - 1); f += [(a, a + 1, a + 4, a + 3), (a + 1, a + 2, a + 5, a + 4)]
    me = bpy.data.meshes.new(name); me.from_pydata(v, [], f)
    for p in me.polygons: p.use_smooth = True
    m = bpy.data.materials.new(name); N = Nodes(m); r = N.n('ShaderNodeObjectInfo').outputs['Random']
    N.set(Base_Color=N.mix(r, mul(color, .45), mul((color[0] * 1.35, color[1] * 1.1, color[2] * .8), 1.25)), Roughness=rough, Specular_IOR_Level=.4)
    tr = N.n('ShaderNodeBsdfTranslucent'); N.t.links.new(N.mix(r, mul(color, .8), mul(color, 1.7)), tr.inputs[0]); mx = N.n('ShaderNodeMixShader'); mx.inputs[0].default_value = translucent
    N.link(N.b, 0, mx, 1); N.link(tr, 0, mx, 2); N.link(mx, 0, N.out, 'Surface'); me.materials.append(m)
    o = bpy.data.objects.new(name, me); bpy.context.scene.collection.objects.link(o); o.location = (0, 0, -500); return o


def scatter(o, leaf, density, smin, smax, upright=False, keep=True, zone=None):
    """Instance `leaf` all over `o` with geometry nodes."""
    g = bpy.data.node_groups.new('scatter', 'GeometryNodeTree'); g.interface.new_socket('Geometry', in_out='INPUT', socket_type='NodeSocketGeometry'); g.interface.new_socket('Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry')
    A = g.nodes.new; L = g.links.new; gi, go = A('NodeGroupInput'), A('NodeGroupOutput'); d = A('GeometryNodeDistributePointsOnFaces'); d.inputs['Density'].default_value = density; L(gi.outputs[0], d.inputs['Mesh'])
    if zone:       # only near the stage, away from the walking path
        p, x = A('GeometryNodeInputPosition'), A('ShaderNodeSeparateXYZ'); L(p.outputs[0], x.inputs[0]); far = A('FunctionNodeCompare'); far.data_type = 'FLOAT'; far.operation = 'LESS_THAN'; far.inputs[1].default_value = zone[1]; L(x.outputs[1], far.inputs[0])
        ab = A('ShaderNodeMath'); ab.operation = 'ABSOLUTE'; L(x.outputs[1], ab.inputs[0]); path = A('FunctionNodeCompare'); path.data_type = 'FLOAT'; path.operation = 'GREATER_THAN'; path.inputs[1].default_value = zone[0]; L(ab.outputs[0], path.inputs[0])
        both = A('FunctionNodeBooleanMath'); both.operation = 'AND'; L(far.outputs[0], both.inputs[0]); L(path.outputs[0], both.inputs[1]); L(both.outputs[0], d.inputs['Selection'])
    ob = A('GeometryNodeObjectInfo'); ob.inputs['Object'].default_value = leaf; ins = A('GeometryNodeInstanceOnPoints'); L(d.outputs['Points'], ins.inputs['Points']); L(ob.outputs['Geometry'], ins.inputs['Instance'])
    r = A('FunctionNodeRandomValue'); r.data_type = 'FLOAT_VECTOR'; lo, hi = ((1.05, -.35, 0), (1.55, .35, 6.283)) if upright else ((-1.2, -1.2, 0), (1.2, 1.2, 6.283)); r.inputs[0].default_value, r.inputs[1].default_value = lo, hi
    if upright: L(r.outputs[0], ins.inputs['Rotation'])
    else: q = A('FunctionNodeRotateRotation'); e = A('FunctionNodeEulerToRotation'); L(r.outputs[0], e.inputs[0]); L(d.outputs['Rotation'], q.inputs[0]); L(e.outputs[0], q.inputs[1]); q.rotation_space = 'LOCAL'; L(q.outputs[0], ins.inputs['Rotation'])
    s = A('FunctionNodeRandomValue'); s.data_type = 'FLOAT'; fl = [i for i in s.inputs if i.type == 'VALUE' and i.enabled]; fl[0].default_value, fl[1].default_value = smin, smax; L(next(x for x in s.outputs if x.enabled), ins.inputs['Scale'])
    if keep: j = A('GeometryNodeJoinGeometry'); L(ins.outputs[0], j.inputs[0]); L(gi.outputs[0], j.inputs[0]); L(j.outputs[0], go.inputs[0])
    else: L(ins.outputs[0], go.inputs[0])
    m = o.modifiers.new('scatter', 'NODES'); m.node_group = g


def dress(place, objects):
    """Leaves on every bush and tree, and grass on the forest floor."""
    leaves = {}
    for o in objects:
        n = o.data.materials[0].name.split('.')[0]
        if KIND.get(n) != 'leaf' or o.get('prop'): continue
        if o.name.startswith('g') and o.name[1:2].isdigit(): bpy.data.objects.remove(o); continue       # the simple grass blades
        if n not in leaves: leaves[n] = leaf_mesh('leaf_' + n, .13 if place == 'forest' else .085, .062 if place == 'forest' else .045, tuple(bpy.data.materials[o.data.materials[0].name].diffuse_color)[:3])
        size = max(o.dimensions); tree = place == 'forest' and size > .9
        o.scale = o.scale * .86; scatter(o, leaves[n], 150 if tree else 1100, 1.1 if tree else .5, 2.1 if tree else 1.0)
    if place == 'forest':
        g = next(o for o in objects if o.name.startswith('ground')); blade = leaf_mesh('blade', .20, .011, (.10, .22, .035), bend=.5, translucent=.35); fern = leaf_mesh('fern', .26, .05, (.05, .17, .04), bend=.7)
        litter = leaf_mesh('litter', .07, .04, (.28, .14, .045), bend=.3, translucent=.2)
        scatter(g, blade, 650, .5, 1.35, True, True, (.85, 9)); f = g.copy(); f.data = g.data; bpy.context.scene.collection.objects.link(f); f.modifiers.clear(); scatter(f, fern, 16, .6, 1.5, True, False, (1.2, 12))
        q = g.copy(); q.data = g.data; bpy.context.scene.collection.objects.link(q); q.modifiers.clear(); scatter(q, litter, 45, .6, 1.3, False, False, (0., 10))
