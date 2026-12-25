"""Build the three characters.  blender -b --python blender/build_characters.py -- [astronaut|hero|kite]"""
import json, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from mathutils import Matrix, Vector
from kit import *

SKEL = json.load(open(os.path.join(ROOT, 'character_mesh', 'skeleton.json')))
NAMES = [n for n, _, _ in SKEL]
REST = {n: Vector((x, -z, y)) for n, _, (x, y, z) in SKEL}     # Blender axes
HEAD = Vector((0, 0, 1.615))                                   # face anchor: between the temples


def chain(P, bones, joints, r):
    """Blend each point along a chain. bones[0] is the parent, bones[i] starts at joints[i-1]."""
    left, W = np.ones(len(P)), np.zeros((len(P), len(bones)))
    for i, jn in enumerate(joints):
        prev = np.array(joints[i - 1] if i else joints[0]); nxt = np.array(joints[i + 1] if i + 1 < len(joints) else joints[i])
        d = nxt - prev; d /= np.linalg.norm(d)
        s = np.clip(((P - np.array(jn)) @ d + r) / (2 * r), 0, 1); s = s * s * (3 - 2 * s)
        W[:, i] = left * (1 - s); left = left * s
    W[:, len(joints)] = left
    return [NAMES.index(b) for b in bones], W


def weights(bind, P):
    P = np.asarray(P, float)
    side = bind[-1]
    if bind.startswith('arm*'):
        b, W = chain(P, ['chest', f'arm.{side}', f'fore.{side}', f'hand.{side}'], [REST[f'arm.{side}'], REST[f'fore.{side}'], REST[f'hand.{side}']], .05)
    elif bind.startswith('leg*'):
        b, W = chain(P, ['hips', f'thigh.{side}', f'shin.{side}', f'foot.{side}'], [REST[f'thigh.{side}'], REST[f'shin.{side}'], REST[f'foot.{side}']], .06)
    elif bind == 'torso*':
        b, W = chain(P, ['hips', 'spine', 'chest'], [REST['spine'], REST['chest']], .09)
    elif bind == 'neck*':
        b, W = chain(P, ['chest', 'neck', 'head'], [REST['neck'], REST['head']], .04)
    elif bind == 'cape*':
        b, W = chain(P, ['chest', 'cape1', 'cape2', 'cape3'], [REST['cape1'], REST['cape2'], REST['cape3']], .12)
    elif bind == 'skirt*':
        k = np.clip((.90 - P[:, 2]) / .25, 0, 1) * .75; x = np.clip(P[:, 0] / .16 + .5, 0, 1)
        b, W = [NAMES.index(n) for n in ('hips', 'thigh.L', 'thigh.R')], np.stack([1 - k, k * x, k * (1 - x)], 1)
    else:
        b, W = [NAMES.index(bind)], np.ones((len(P), 1))
    J = np.zeros((len(P), 4), np.uint8); w = np.zeros((len(P), 4), np.float32)
    J[:, :len(b)] = b; w[:, :len(b)] = W
    return J, w / w.sum(1, keepdims=True)


def along(s, d, z=0, up=0):
    """Point at distance d down the arm. z = toward the camera."""
    g = 1 if s == 'L' else -1; c, n = math.cos(math.radians(40)), math.sin(math.radians(40))
    return Vector((g * (.185 + c * d + n * up), -z, 1.30 - n * d + c * up))


def hand(s, m, r=.0165):
    capsule('palm' + s, along(s, .52), along(s, .565), .036, .040, m, squash=1.0, bind='hand.' + s)
    box('palmb' + s, along(s, .545), (.10, .088, .036), m, bevel=.016, rot=(0, math.radians(40 if s == 'L' else -40), 0), smooth=True, seg=3, bind='hand.' + s)
    for f, z in (('index', .036), ('middle', .012), ('ring', -.012), ('pinky', -.035)):
        a, b = REST[f'{f}1.{s}'], REST[f'{f}2.{s}']
        k = .85 if f == 'pinky' else 1
        capsule(f + '1' + s, a, b, r * k, r * k * .95, m, seg=10, bind=f'{f}1.{s}')
        capsule(f + '2' + s, b, b + (b - a) * .85, r * k * .95, r * k * .82, m, seg=10, bind=f'{f}2.{s}')
    a, b = REST['thumb1.' + s], REST['thumb2.' + s]
    capsule('th1' + s, a, b, r * 1.15, r * 1.05, m, seg=10, bind='thumb1.' + s)
    capsule('th2' + s, b, b + (b - a) * .8, r * 1.05, r * .85, m, seg=10, bind='thumb2.' + s)


def skull(top=True):
    """Head behind the live face. Takes the user's skin tone."""
    mat('skin', '#c98f6b', .55, flag=SKIN_FLAG)
    a = ball('cr', HEAD + Vector((0, .052, .035)), (.118, .112, .135), 'skin')
    b = ball('jaw', HEAD + Vector((0, .035, -.075)), (.088, .082, .075), 'skin')
    fuse('skull', [a, b], 'skin', voxel=.012, smooth=8, bind='head')
    tube('neck', [(0, .018, 1.32), (0, .018, 1.42), (0, .02, 1.52)], [.068, .058, .062], 'skin', bind='neck*')
    for g in (1, -1):
        ball(f'ear{g}', HEAD + Vector((g * .124, .035, -.012)), (.016, .028, .038), 'skin', seg=14, bind='head')


def limbs(m_arm, m_leg, ra=(.066, .054, .044), rl=(.092, .070, .058), voxel=.013):
    for s, g in (('L', 1), ('R', -1)):
        S, E, Wr = along(s, -.015), along(s, .25), along(s, .475)
        parts = [ball('a', along(s, .0), ra[0] * 1.12, m_arm), capsule('b', S, E, ra[0], ra[1], m_arm), capsule('c', E, Wr, ra[1], ra[2], m_arm)]
        fuse('sleeve' + s, parts, m_arm, voxel=voxel, bind='arm*' + s)
        H, K, A = REST['thigh.' + s], REST['shin.' + s], REST['foot.' + s]
        parts = [capsule('a', H, K, rl[0], rl[1], m_leg), capsule('b', K, A + Vector((0, 0, .04)), rl[1], rl[2], m_leg)]
        fuse('trouser' + s, parts, m_leg, voxel=voxel, bind='leg*' + s)


def torso(m, w=1., voxel=.014, hem=.86):
    parts = [ball('h', (0, 0, .90), (.150 * w, .115 * w, .10), m), ball('w', (0, 0, 1.04), (.135 * w, .105 * w, .13), m),
             ball('c', (0, 0, 1.18), (.170 * w, .125 * w, .13), m), capsule('sh', (-.15, .01, 1.29), (.15, .01, 1.29), .066, .066, m),
             tube('fill', [(0, 0, hem), (0, 0, 1.25)], [.14 * w, .15 * w], m, squash=.75)]
    return fuse('torso', parts, m, voxel=voxel, smooth=10, bind='torso*')


def ring_on_arm(name, s, d0, d1, r, m, bind, squash=1.):
    n = 5
    return tube(name + s, [along(s, d0 + (d1 - d0) * i / (n - 1)) for i in range(n)], [r * .96, r, r, r, r * .96], m, seg=20, bind=bind)


def shoe(s, sole, upper, toe=None, h=.16):
    g = 1 if s == 'L' else -1; x = g * .102
    a = ball('a', (x, -.045, .062), (.058, .125, .050), upper); b = capsule('b', (x, .02, .07), (x, .012, h), .056, .060, upper)
    fuse('shoe' + s, [a, b], upper, voxel=.011, smooth=5, bind='foot.' + s)
    o = ball('sole' + s, (x, -.042, .030), (.064, .134, .030), sole, bind='foot.' + s)
    if toe: ball('toe' + s, (x, -.128, .058), (.048, .044, .036), toe, bind='foot.' + s)


# ------------------------------------------------------------------ astronaut
def astronaut():
    mat('suit', '#e9e6df', .75, vary=.05); mat('trim', '#e8743b', .5); mat('dark', '#2b3140', .5); mat('shellw', '#f6f5f0', .22)
    mat('metal', '#a9b2bf', .3, .9); mat('lamp', '#59d8ff', .4, glow=4, flag=POWER_FLAG); mat('red', '#ff5a4a', .4, glow=2.5); mat('cap', '#39424f', .8); mat('glove', '#4a5364', .7)
    skull(); torso('suit', 1.12); limbs('suit', 'suit', (.078, .068, .056), (.105, .086, .074))
    rx = Matrix.Rotation(math.radians(90), 4, 'X')
    # comms cap over the hair line
    cap = ball('cap', HEAD + Vector((0, .055, .035)), (.134, .128, .150), 'cap', seg=40, bind='head')
    carve(cap, lambda c: c.y > HEAD.y - .012 or c.z > HEAD.z + .108)
    for g in (1, -1): lathe(f'ear{g}', HEAD + Vector((g * .137, .03, -.01)), [(.01, -.012), (.036, -.012), (.040, 0), (.034, .014), (.01, .016)], 'trim', rot=Matrix.Rotation(math.radians(90 * g), 4, 'Y'), bind='head')
    tube('mic', [HEAD + Vector((-.150, .02, -.02)), HEAD + Vector((-.150, -.06, -.07)), HEAD + Vector((-.115, -.125, -.105))], .006, 'dark', seg=8, bind='head')
    ball('micb', HEAD + Vector((-.108, -.132, -.107)), .013, 'dark', seg=12, bind='head')
    # open helmet
    C = HEAD + Vector((0, .045, .010)); R = .235
    h = ball('helmet', C, (R, R * .98, R * 1.02), 'shellw', seg=72, bind='head')
    op = lambda c: ((c.x - C.x) / .190) ** 2 + ((c.z - C.z + .004) / .200) ** 2 > 1 or c.y > C.y
    carve(h, op); shell(h, .016)
    y = C.y - R * .98 * math.sqrt(max(0, 1 - (.190 / R) ** 2)) + .004
    pts = [(C.x + .193 * math.cos(a), C.y - R * .98 * math.sqrt(max(0, 1 - (.193 * math.cos(a) / R) ** 2 - (.203 * math.sin(a) / (R * 1.02)) ** 2)) , C.z - .004 + .203 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 65)]
    tube('rim', pts, .013, 'trim', seg=10, caps=False, bind='head')
    for g in (1, -1):
        lathe(f'pod{g}', C + Vector((g * .228, .03, .0)), [(.01, -.02), (.052, -.02), (.058, 0), (.048, .020), (.01, .024)], 'metal', rot=Matrix.Rotation(math.radians(90 * g), 4, 'Y'), bind='head')
        lathe(f'podl{g}', C + Vector((g * .246, .03, .0)), [(.005, 0), (.022, 0), (.020, .010), (.004, .011)], 'lamp', rot=Matrix.Rotation(math.radians(90 * g), 4, 'Y'), bind='head')
    tube('antenna', [C + Vector((.228, .05, .03)), C + Vector((.250, .07, .22)), C + Vector((.252, .075, .30))], [.007, .005, .004], 'metal', seg=8, bind='head'); ball('ant', C + Vector((.252, .075, .31)), .014, 'red', seg=12, bind='head')
    torus('collar', (0, .012, 1.372), .135, .030, 'metal', bind='chest'); torus('collar2', (0, .012, 1.342), .145, .030, 'trim', bind='chest')
    # chest unit, belt, backpack
    box('panel', (0, -.150, 1.175), (.185, .060, .125), 'shellw', .018, smooth=True, seg=3, bind='chest'); box('screen', (-.032, -.181, 1.190), (.078, .008, .052), 'lamp', .003, bind='chest')
    for i, m in enumerate(('red', 'trim', 'lamp')): ball(f'btn{i}', (.045 + .0 * i, -.182, 1.212 - i * .034), .0105, m, seg=12, bind='chest')
    for g in (1, -1): tube(f'hose{g}', [(g * .08, -.165, 1.13), (g * .15, -.17, 1.06), (g * .185, -.06, 1.05), (g * .15, .10, 1.10)], .013, 'dark', seg=10, bind='torso*')
    tube('belt', [(0, 0, .945), (0, 0, .985)], .172, 'trim', squash=.79, seg=36, bind='spine'); box('buckle', (0, -.140, .965), (.07, .025, .05), 'metal', .008, bind='spine')
    box('pack', (0, .195, 1.17), (.34, .16, .42), 'shellw', .04, smooth=True, seg=4, bind='chest')
    for g in (1, -1):
        capsule(f'tank{g}', (g * .10, .29, 1.03), (g * .10, .29, 1.28), .052, .052, 'trim', bind='chest'); torus(f'tk{g}', (g * .10, .29, 1.15), .054, .008, 'metal', bind='chest')
    for s, g in (('L', 1), ('R', -1)):
        ring_on_arm('band', s, .10, .135, .080, 'trim', 'arm.' + s); ring_on_arm('cuff', s, .44, .485, .063, 'metal', 'fore.' + s); ring_on_arm('elb', s, .225, .275, .074, 'dark', 'arm*' + s)
        hand(s, 'glove', .0185); shoe(s, 'dark', 'shellw', 'trim', .20)
        torus('bk' + s, (g * .10, .008, .225), .072, .018, 'metal', bind='shin.' + s); ball('knee' + s, (g * .10, -.066, .49), (.052, .034, .060), 'trim', bind='shin.' + s)
        box('patch' + s, along(s, .055, .072, .02), (.06, .012, .045), 'lamp' if g > 0 else 'trim', .004, rot=(0, g * math.radians(40), 0), bind='arm.' + s)


# ------------------------------------------------------------------ hooded hero
def hero():
    mat('tunic', '#2f5d50', .85, vary=.12); mat('cloak', '#7a1f2b', .9, vary=.10); mat('lining', '#3a1016', .95); mat('leather', '#5b3a24', .6, vary=.12); mat('leather2', '#8a5a34', .55)
    mat('gold', '#e2b04a', .28, .95); mat('cloth', '#d9c9a3', .9); mat('trousers', '#3b3f3a', .9, vary=.1); mat('hair', '#3a241a', .6); mat('gem', '#7dffb0', .2, glow=4, flag=POWER_FLAG); mat('steel', '#b9c0c8', .3, .95)
    skull(); torso('tunic', 1.0); limbs('cloth', 'trousers', (.066, .056, .043), (.090, .068, .055))
    # hood: outer shell and dark lining with an opening that frames the face
    C = HEAD + Vector((0, .055, .020))
    def hood(name, k, m, th):
        o = ball(name, C, (.172 * k, .180 * k, .192 * k), m, seg=64, bind='head')
        for v in o.data.vertices:                     # peak at the back, cowl at the neck
            q = v.co - C
            if q.z > 0 and q.y > 0: v.co.y += q.y * q.z * 2.4; v.co.z += q.y * .18
            if q.z < -.05: v.co.x *= 1 + (-.05 - q.z) * 1.1
        carve(o, lambda c: ((c.x - C.x) / (.136 * k)) ** 2 + ((c.z - C.z + .022) / (.172 * k)) ** 2 > 1 or c.y > C.y - .02)
        if th: shell(o, th)
        return o
    hood('hood', 1.0, 'cloak', .014)
    pts = []
    for a in np.linspace(0, 2 * math.pi, 65):
        x, z = .139 * math.cos(a), .175 * math.sin(a) - .022
        q = 1 - (x / .172) ** 2 - (z / .192) ** 2
        pts.append((C.x + x * (1 + max(0, -.05 - z) * 1.1), C.y - .180 * math.sqrt(max(.02, q)), C.z + z))
    tube('hoodrim', pts, .0115, 'gold', seg=10, caps=False, bind='head')
    for i in range(9):                                 # fringe
        a = (i - 4) / 4; x = a * .088
        tube(f'lock{i}', [HEAD + Vector((x * .8, .0, .150)), HEAD + Vector((x, -.068, .135 - abs(a) * .012)), HEAD + Vector((x * 1.15 + .012, -.088 + abs(a) * .03, .098 - abs(a) * .02))], [.020, .018, .003], 'hair', seg=8, bind='head')
    # cowl and cape
    tube('cowl', [(0, .015, 1.26), (0, .012, 1.32), (0, .012, 1.375), (0, .015, 1.41)], [.225, .195, .145, .115], 'cloak', squash=[.80, .84, .92, 1], seg=40, bind='chest')
    nx, nz = 25, 22; import bmesh
    bm = bmesh.new(); vs = []
    for j in range(nz):
        t = j / (nz - 1); row = []
        for i in range(nx):
            u = i / (nx - 1) * 2 - 1; wd = .20 + .17 * t
            row.append(bm.verts.new((u * wd, .115 + .10 * t + .028 * math.cos(u * 13) * t - .085 * u * u * (1 - t * .3), 1.34 - .92 * t)))
        vs.append(row)
    for j in range(nz - 1):
        for i in range(nx - 1): bm.faces.new((vs[j][i], vs[j + 1][i], vs[j + 1][i + 1], vs[j][i + 1]))
    from kit import _finish
    shell(_finish(bm, 'cape', 'cloak', bind='cape*'), .012)
    ball('clasp', (0, -.150, 1.315), (.030, .016, .030), 'gold', bind='chest'); ball('claspg', (0, -.166, 1.315), .016, 'gem', seg=14, bind='chest')
    # skirt, belts, bracers
    lathe('skirt', (0, 0, 0), [(.158, .99), (.196, .90), (.212, .78), (.226, .68), (.217, .68), (.200, .78), (.15, .90)], 'tunic', seg=40, bind='skirt*').scale = (1, .82, 1)
    lathe('hem', (0, 0, 0), [(.221, .702), (.231, .680), (.227, .668), (.215, .680)], 'gold', seg=40, bind='skirt*').scale = (1, .82, 1)
    tube('belt', [(0, 0, .945), (0, 0, .995)], .160, 'leather', squash=.79, seg=36, bind='spine'); torus('buckle', (0, -.130, .97), .026, .007, 'gold', rot=Matrix.Rotation(math.radians(90), 4, 'X'), bind='spine')
    tube('strap', [(-.15, -.05, 1.31), (-.06, -.128, 1.20), (.05, -.128, 1.09), (.13, -.08, .99)], .018, 'leather', squash=.4, seg=10, bind='torso*')
    box('pouch', (.13, -.085, .93), (.075, .05, .085), 'leather2', .014, smooth=True, bind='hips')
    for s, g in (('L', 1), ('R', -1)):
        o = ball('pauldron' + s, along(s, .015, 0, .012), (.092, .092, .070), 'steel', rot=Matrix.Rotation(g * math.radians(25), 4, 'Y'), bind='arm.' + s); carve(o, lambda c: c.z > along(s, .015).z - .025)
        shell(o, .008); torus('prim' + s, along(s, .015, 0, -.010), .089, .008, 'gold', bind='arm.' + s)
        ring_on_arm('bracer', s, .30, .455, .057, 'leather', 'fore.' + s); ring_on_arm('br1', s, .30, .318, .061, 'gold', 'fore.' + s); ring_on_arm('br2', s, .440, .458, .060, 'gold', 'fore.' + s)
        hand(s, 'leather2', .0170); shoe(s, 'leather', 'leather', None, .20)
        tube('boot' + s, [(g * .10, .008, .16), (g * .10, .004, .26), (g * .10, 0, .37), (g * .10, 0, .40)], [.064, .070, .080, .086], 'leather', seg=22, bind='shin.' + s); torus('cuff' + s, (g * .10, 0, .395), .080, .014, 'leather2', bind='shin.' + s)


# ------------------------------------------------------------------ kite runner
def kite():
    mat('jacket', '#f2a11f', .6, vary=.05); mat('teal', '#0f8b8d', .65); mat('shirt', '#fdf3e0', .9); mat('jeans', '#2c3e68', .9, vary=.14); mat('pink', '#e0386b', .75); mat('white', '#f7f5ef', .5)
    mat('hair', '#1a1412', .5); mat('capm', '#d6304f', .7); mat('sole', '#fbfaf6', .6); mat('metal', '#d6dbe2', .25, .95); mat('led', '#ffd34d', .4, glow=3, flag=POWER_FLAG)
    skull(); torso('jacket', 1.07); limbs('jacket', 'jeans', (.076, .066, .054), (.100, .084, .072))
    # hair and backwards-tilted cap
    h = ball('hair', HEAD + Vector((0, .062, .030)), (.137, .125, .146), 'hair', seg=40, bind='head'); carve(h, lambda c: c.y > HEAD.y - .004 or c.z > HEAD.z + .140)
    for i in range(13):
        a = math.radians(-105 + i * 17.5); p = HEAD + Vector((.124 * math.sin(a), .070 + .110 * math.cos(a), -.035))
        rock(f'curl{i}', p, .021, 'hair', seed=i, sub=3, rough=.12, smooth=True, bind='head')
    c = ball('cap', HEAD + Vector((0, .055, .060)), (.146, .146, .130), 'capm', seg=48, bind='head'); carve(c, lambda q: q.z > HEAD.z + .072 + (q.y - HEAD.y) * -.18)
    shell(c, .008)
    bill = lathe('bill', (0, 0, 0), [(.001, 0), (.10, .003), (.122, .002), (.122, -.006), (.10, -.005), (.001, -.004)], 'capm', seg=36, bind='head')
    bill.matrix_world = Matrix.Translation(HEAD + Vector((0, -.075, .092))) @ Matrix.Rotation(math.radians(10), 4, 'X') @ Matrix.Diagonal((1.0, .95, 1, 1)); carve(bill, lambda q: q.y < .035)
    ball('capbtn', HEAD + Vector((0, .055, .190)), .012, 'led', seg=12, bind='head'); box('capbadge', HEAD + Vector((0, -.082, .128)), (.050, .010, .036), 'white', .006, rot=(-.35, 0, 0), bind='head')
    # headphones round the neck, scarf, shirt
    tube('scarf', [(0, .012, 1.325), (0, .010, 1.355), (0, .010, 1.385), (0, .014, 1.405)], [.120, .124, .114, .092], 'pink', seg=30, bind='chest')
    for k, (x, l) in enumerate(((.045, .22), (.085, .16))): box(f'scarft{k}', (x, -.148 - .004 * k, 1.31 - l / 2), (.050, .014, l), 'pink', .005, rot=(-.10, .10 - k * .25, 0), bind='chest'); box(f'scarfe{k}', (x + (-.011 if k == 0 else .012), -.160 + .012 * k, 1.312 - l), (.054, .016, .020), 'white', .004, rot=(-.1, .10 - k * .25, 0), bind='chest')
    box('zip', (0, -.137, 1.13), (.010, .012, .30), 'metal', .003, rot=(.02, 0, 0), bind='torso*')
    pts = [(.150 * math.cos(a), .02 + .115 * math.sin(a), 1.345 + .03 * math.sin(a)) for a in np.linspace(math.radians(-20), math.radians(200), 24)]
    tube('phones', pts, .012, 'white', seg=10, bind='chest')
    for g in (1, -1): capsule(f'cup{g}', (g * .118, -.090, 1.315), (g * .135, -.110, 1.310), .036, .034, 'teal', bind='chest'); ball(f'cupl{g}', (g * .141, -.132, 1.308), .014, 'led', seg=12, bind='chest')
    tube('hem', [(0, 0, .845), (0, 0, .895)], [.163, .166], 'teal', squash=.80, seg=36, bind='hips')
    for g in (1, -1): box(f'pocket{g}', (g * .092, -.121, 1.00), (.072, .012, .010), 'teal', .003, rot=(0, g * .5, 0), bind='torso*'); box(f'stripe{g}', (g * .09, -.128, 1.17), (.085, .010, .030), 'teal', .004, rot=(0, 0, g * .28), bind='chest')
    ball('spool', (-.185, -.02, .83), (.032, .032, .050), 'pink', bind='hips'); torus('spool1', (-.185, -.02, .87), .030, .007, 'led', bind='hips')
    mat('skin2', '#c98f6b', .55, flag=SKIN_FLAG)
    for s, g in (('L', 1), ('R', -1)):
        ring_on_arm('cuff', s, .435, .478, .061, 'teal', 'fore.' + s); ring_on_arm('stripe', s, .085, .125, .080, 'teal', 'arm.' + s); hand(s, 'skin2', .0155)
        ring_on_arm('thread', s, .488, .500, .041, 'pink', 'hand.' + s)
        shoe(s, 'sole', 'teal', 'white', .14); tube('turnup' + s, [(g * .10, .004, .125), (g * .10, .004, .170)], [.078, .080], 'white', seg=24, bind='shin.' + s)


if __name__ == '__main__':
    for which in (sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else ['astronaut', 'hero', 'kite']):
        reset(); globals()[which]()
        export(os.path.join(ROOT, 'assets', 'characters', which + '.npz'), weights=weights, rays=28, reach=.35)
        save_blend(which)
