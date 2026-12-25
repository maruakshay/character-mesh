"""Render a rigged CG person performing every gesture, as a webcam would see them.

It lets the full pipeline (camera -> tracking -> gestures -> video) be tested without filming anyone.
Needs a .blend with a MakeHuman-style armature (upperarm_l, hand_l, index_01_l ...).

  blender -b person.blend --python tools/fake_webcam.py -- <outdir> <part> <parts>
"""
import math, os, sys
import bpy
from mathutils import Matrix, Quaternion, Vector

out, part, parts = sys.argv[-3], int(sys.argv[-2]), int(sys.argv[-1])
os.makedirs(out, exist_ok=True)
sc = bpy.context.scene
arm = next(o for o in bpy.data.objects if o.type == 'ARMATURE')
arm.animation_data_clear()
sc.render.engine = 'BLENDER_EEVEE'
sc.render.resolution_x, sc.render.resolution_y = 960, 720
sc.render.resolution_percentage = 100
sc.eevee.taa_render_samples = 4
sc.render.image_settings.file_format = 'JPEG'
sc.view_settings.view_transform = 'Standard'
w = bpy.data.worlds.new('w'); sc.world = w; w.use_nodes = True
w.node_tree.nodes['Background'].inputs[0].default_value = (.62, .64, .68, 1)
sun = bpy.data.objects.new('sun', bpy.data.lights.new('sun', 'SUN'))
sun.data.energy = 1.6; sun.rotation_euler = (.8, .35, 0); sc.collection.objects.link(sun)
for o in bpy.data.objects:
    if o.type == 'LIGHT' and o != sun: o.hide_render = True

B, P = arm.data.bones, arm.pose.bones
for b in P: b.rotation_mode = 'QUATERNION'; b.matrix_basis = Matrix()
bpy.context.view_layer.update()
eye = arm.matrix_world @ B['head'].head_local + Vector((0, 0, .08))
cam = bpy.data.objects.new('cam', bpy.data.cameras.new('cam')); sc.collection.objects.link(cam); sc.camera = cam
cam.data.angle = 1.134; cam.location = (0, -1.15, eye.z + .02)
cam.rotation_euler = (Vector((0, 0, eye.z - .08)) - cam.location).to_track_quat('-Z', 'Y').to_euler()

# --- mouth: a jaw-open shape key built around the teeth
teeth = next((o for o in bpy.data.objects if 'teeth' in o.name), None)
body = max((o for o in bpy.data.objects if o.type == 'MESH'), key=lambda o: len(o.data.vertices))
jaw = None
if teeth:
    pts = [teeth.matrix_world @ v.co for v in teeth.data.vertices]
    front = min(p.y for p in pts); mz = sum(p.z for p in pts) / len(pts)
    body.shape_key_add(name='Basis') if not body.data.shape_keys else None
    jaw = body.shape_key_add(name='jaw')
    inv = body.matrix_world.inverted()
    for i, v in enumerate(body.data.vertices):
        p = body.matrix_world @ v.co
        if p.y < front + .09 and abs(p.x) < .075 and mz - .085 < p.z < mz + .002:
            k = min(1, (mz + .002 - p.z) / .004) * max(0, 1 - (abs(p.x) / .075) ** 2) * min(1, (p.z - mz + .085) / .03)
            jaw.data[i].co = inv @ (p + Vector((0, .004, -.022)) * k)

def basis(f, a):
    f = f.normalized(); n = f.cross(a).normalized(); a = n.cross(f)
    return Matrix((f, a, n)).transposed()

rest = {}
for s in 'lr':
    wrist, mid = B[f'hand_{s}'].head_local, B[f'middle_01_{s}'].head_local
    a = B[f'index_01_{s}'].head_local - B[f'pinky_01_{s}'].head_local
    rest[s] = basis(mid - wrist, a), a.normalized()

def limb(name, d_new):
    """Point a bone along d_new (armature space), keeping its roll."""
    b = P[name]; bpy.context.view_layer.update()
    m = b.matrix.copy(); d = m.to_3x3().col[1]
    r = d.rotation_difference(d_new).to_matrix().to_4x4()
    b.matrix = Matrix.Translation(m.translation) @ r @ Matrix.Translation(-m.translation) @ m
    bpy.context.view_layer.update()

FINGERS = {'open': (0, 0, 0, 0, 0), 'fist': (.8, 1, 1, 1, 1), 'one': (.8, 0, 1, 1, 1), 'two': (.8, 0, 0, 1, 1),
           'three': (.8, 0, 0, 0, 1), 'pinch': (.2, .45, .15, .1, .05, -.8, 0), 'relax': (.2, .3, .3, .35, .4)}
FINGERS = {k: (v + (0, 0))[:7] for k, v in FINGERS.items()}

def pose_arm(s, target, fdir, thumb, fingers):
    sg = 1 if s == 'l' else -1
    up, lo = P[f'upperarm_{s}'], P[f'lowerarm_{s}']
    sh = up.head.copy(); la = (lo.head - up.head).length; lb = (P[f'hand_{s}'].head - lo.head).length
    v = target - sh; d = min(v.length, (la + lb) * .995); u = v.normalized()
    pole = Vector((sg * .7, .25, -1)); pole = (pole - u * pole.dot(u)).normalized()
    ca = (la * la + d * d - lb * lb) / (2 * la * d); ca = max(-1, min(1, ca))
    elbow = sh + u * la * ca + pole * la * math.sqrt(1 - ca * ca)
    limb(f'upperarm_{s}', elbow - sh); limb(f'lowerarm_{s}', sh + u * d - elbow)
    rb, a0 = rest[s]; hb = P[f'hand_{s}']
    m = (basis(fdir, thumb) @ rb.inverted() @ B[f'hand_{s}'].matrix_local.to_3x3()).to_4x4()
    m.translation = hb.matrix.translation; hb.matrix = m
    for f, c in zip(('thumb', 'index', 'middle', 'ring', 'pinky'), fingers):
        d1, d3 = (B[f'{f}_0{j}_{s}'].matrix_local.to_3x3().col[1] for j in (1, 3))
        axis = d1.cross(d3).normalized()     # fingers rest slightly bent, so this is the natural curl axis
        for j in (1, 2, 3):
            b = P[f'{f}_0{j}_{s}']
            ang = c * ((1.25, 1.5, .8) if f != 'thumb' else (.3, .5, .7))[j - 1]
            b.rotation_quaternion = Quaternion(B[b.name].matrix_local.to_3x3().inverted() @ axis, ang)
            if f == 'thumb' and j == 1 and len(fingers) > 5:      # swing the thumb across the palm to pinch
                q = B[b.name].matrix_local.to_3x3().inverted()
                b.rotation_quaternion = Quaternion(q @ rb.col[0], fingers[5]) @ Quaternion(q @ rb.col[2], fingers[6]) @ b.rotation_quaternion

H = arm.matrix_world.inverted() @ eye
DOWN = {'l': Vector((.28, .02, -.75)), 'r': Vector((-.28, .02, -.75))}
UP = Vector((0, -.12, 1))
# time, right hand (x, y, z from the head, fingers), left hand
K = [
    (0.0, None, None), (1.4, None, None),
    (1.9, (-.40, -.22, -.10, 'open'), None), (3.6, (-.42, -.22, -.10, 'open'), None),      # hold at the side: walk
    (4.1, None, None), (4.6, None, None),
    (5.1, (-.26, -.28, -.20, 'open'), None), (5.5, (-.26, -.28, -.20, 'pinch'), None),     # pinch and carry
    (6.4, (-.20, -.30, -.02, 'pinch'), None), (6.9, (-.24, -.28, -.20, 'pinch'), None),
    (7.1, (-.32, -.32, .10, 'open'), None), (7.6, None, None), (8.0, None, None),          # throw
    (8.5, (-.27, -.26, -.10, 'fist'), None), (10.0, (-.27, -.26, -.10, 'fist'), None),     # charge
    (10.2, (-.27, -.32, -.06, 'open'), None), (10.8, (-.27, -.32, -.06, 'open'), None),    # release
    (11.3, None, None), (11.6, None, None),
    (12.1, (-.20, -.26, -.14, 'open'), (.20, -.26, -.14, 'open')), (12.5, (-.20, -.26, -.14, 'open'), (.20, -.26, -.14, 'open')),
    (13.4, (-.40, -.24, -.10, 'open'), (.40, -.24, -.10, 'open')), (14.4, (-.18, -.26, -.14, 'open'), (.18, -.26, -.14, 'open')),
    (14.9, None, None), (15.3, None, None),
    (15.8, (-.27, -.24, -.06, 'two'), None), (17.6, (-.27, -.24, -.06, 'two'), None),      # character 2
    (18.1, None, None), (18.4, None, None),
    (18.9, (-.36, -.26, -.12, 'open'), None), (19.0, (-.36, -.26, -.12, 'open'), None),
    (19.3, (.10, -.36, -.14, 'open'), None), (19.8, None, None), (20.3, None, None),       # swipe
    (20.8, (-.27, -.24, -.06, 'three'), None), (22.6, (-.27, -.24, -.06, 'three'), None),  # character 3
    (23.1, None, None), (24.0, None, None)]
FPS = 30; N = int(K[-1][0] * FPS)

def hand(v, s):
    return (DOWN[s], FINGERS['relax'], 0.) if v is None else (Vector(v[:3]), FINGERS[v[3]], 1.)

def smooth(t): return t * t * (3 - 2 * t)

for i in range(N):
    if i % parts != part: continue
    t = i / FPS
    k = max(j for j in range(len(K)) if K[j][0] <= t); k = min(k, len(K) - 2)
    u = smooth((t - K[k][0]) / (K[k + 1][0] - K[k][0]))
    for b in P: b.matrix_basis = Matrix()
    yaw, pitch = .22 * math.sin(t * .9), .07 * math.sin(t * 1.7)
    hb = B['head'].matrix_local.to_3x3().inverted()
    P['head'].rotation_quaternion = Quaternion(hb @ Vector((0, 0, 1)), yaw) @ Quaternion(hb @ Vector((1, 0, 0)), pitch)
    bpy.context.view_layer.update()
    for s, c in (('r', 1), ('l', 2)):
        (p0, f0, r0), (p1, f1, r1) = hand(K[k][c], s), hand(K[k + 1][c], s)
        r = r0 + (r1 - r0) * u; sg = 1 if s == 'l' else -1
        f = (Vector((0, 0, -1)).lerp(UP, r) + Vector((sg * .35 * (1 - r) * r * 4, -.4 * (1 - r) * r * 4, 0))).normalized()
        thumb = Vector((-sg, -.25, 0)).lerp(Vector((-sg, 0, 0)), r)
        pose_arm(s, H + p0.lerp(p1, u), f, thumb, [a + (b - a) * u for a, b in zip(f0, f1)])
    if jaw: jaw.value = max(0, math.sin(t * 11) * .6 + math.sin(t * 7.3) * .5)
    sc.render.filepath = f'{out}/{i:04d}.jpg'
    bpy.ops.render.render(write_still=True)
