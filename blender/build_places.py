"""Build the six places.  blender -b --python blender/build_places.py -- [ship|crystals|forest|castle|market|rooftop]

The character walks along x at y = 0 and faces -y. Each function returns the place's lighting and props
in the app's axes: x right, y up, z toward the camera.
"""
import json, math, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mathutils import Matrix, Vector, noise
from kit import *

RX = lambda d: Matrix.Rotation(math.radians(d), 4, 'X')
RY = lambda d: Matrix.Rotation(math.radians(d), 4, 'Y')
RZ = lambda d: Matrix.Rotation(math.radians(d), 4, 'Z')
R = random.uniform


def move(objs, loc, rot=Matrix(), s=1.):
    m = Matrix.Translation(loc) @ rot @ Matrix.Scale(s, 4)
    for o in objs: o.matrix_world = m @ o.matrix_world
    return objs


def clump(name, loc, r, m, n=7, seed=0, flat=.75):
    """Leafy mass from several soft lumps."""
    random.seed(seed)
    return [rock(f'{name}{i}', Vector(loc) + Vector((R(-1, 1) * r * .75, R(-1, 1) * r * .6, R(-.5, .6) * r * flat)), r * R(.45, .75), m, seed=seed + i, sub=3, rough=.28) for i in range(n)]


def diamond(s=1., m1='k1', m2='k2'):
    """A patang (fighter kite), facing the camera."""
    a, b = .42 * s, .50 * s
    o = [poly('kA', [(0, b), (-a, 0), (0, -b)], .008, m1), poly('kB', [(0, b), (0, -b), (a, 0)], .008, m2)]
    o.append(tube('kv', [(0, .012, b), (0, .012, -b)], .007 * s, 'stick', seg=6))
    o.append(tube('kh', [(-a, .012, 0), (-a * .5, .012, .11 * s), (0, .012, .15 * s), (a * .5, .012, .11 * s), (a, .012, 0)], .006 * s, 'stick', seg=6))
    o.append(poly('kt', [(0, -b + .02), (-.09 * s, -b - .12 * s), (.09 * s, -b - .12 * s)], .008, m1))
    return o


# ------------------------------------------------------------------ 1. starship bridge
def ship():
    mat('floor', '#39424f', .35, .3); mat('floor2', '#2a313c', .5, .3); mat('wall', '#c9d0d8', .45); mat('wall2', '#7f8b99', .5, .2); mat('dark', '#1d232d', .5); mat('orange', '#e8743b', .5)
    mat('cyan', '#58d4ff', .4, glow=3.2, flag=POWER_FLAG); mat('warm', '#ffb067', .4, glow=3); mat('screen', '#1c5f86', .3, glow=1.6, flag=POWER_FLAG); mat('screen2', '#66f0c8', .3, glow=2); mat('seat', '#a8432f', .7)
    mat('planet', '#d98c5a', .9, glow=.30, vary=.35); mat('ring', '#e8cfa6', .9, glow=.45); mat('red', '#ff5a4a', .4, glow=2.5)
    for i in range(-6, 7):
        for j in range(-4, 5): box(f'f{i}{j}', (i * 1.0, j * 1.0, -.05), (.97, .97, .1), 'floor' if (i + j) % 2 else 'floor2', .02)
    box('base', (0, 0, -.12), (14, 10, .04), 'dark', 0)
    box('strip', (0, .92, .004), (12, .05, .02), 'cyan', 0); box('strip2', (0, -.92, .004), (12, .05, .02), 'cyan', 0)
    # window wall
    for x in (-5.4, -1.8, 1.8, 5.4):
        box(f'rib{x}', (x, 4.3, 1.9), (.34, .55, 4.2), 'wall', .06, smooth=True); box(f'ribl{x}', (x, 4.0, 1.9), (.07, .03, 3.0), 'cyan', .005)
        tube(f'arch{x}', [(x, 4.1, 3.5), (x, 3.0, 4.1), (x, 0, 4.3), (x, -3, 4.3)], .17, 'wall', seg=10)
    box('sill', (0, 4.2, .42), (13, .8, .85), 'wall2', .06); box('silltop', (0, 4.05, .87), (13, .95, .07), 'wall', .02); box('lintel', (0, 4.2, 3.75), (13, .8, .7), 'wall2', .06)
    for i in range(14): box(f'sb{i}', (-5.6 + i * .86, 3.78, .55), (.5, .02, .16), ('screen', 'screen2', 'warm')[i % 3], .004)
    box('ceil', (0, .2, 4.45), (13, 9, .2), 'dark', 0)
    for i in range(-3, 4): box(f'cl{i}', (i * 1.8 + .9, .6, 4.32), (.9, .25, .05), 'warm', .01)
    # planet outside
    ball('planet', (5.5, 34, 6.5), 9.5, 'planet', seg=64); torus('pring', (5.5, 34, 6.5), 14.5, .9, 'ring', rot=RX(74) @ RY(12), seg=90, ring=6, scale=(1, 1, .05)); ball('moon', (-13, 40, 13), 1.7, 'wall2')
    # consoles
    for g in (-1, 1):
        x = g * 3.1
        poly(f'con{g}', [(x - .75, 0), (x + .75, 0), (x + .65, .85), (x - .65, .85)], .55, 'wall', at=1.35, bevel=.03)
        box(f'cont{g}', (x, 1.45, .95), (1.4, .75, .06), 'dark', .02, rot=(.42, 0, 0))
        for i in range(4):
            box(f'cs{g}{i}', (x - .48 + i * .32, 1.38, .965), (.25, .22, .02), ('screen2', 'cyan', 'warm', 'screen')[i], .004, rot=(.42, 0, 0))
            for k in range(3): ball(f'cb{g}{i}{k}', (x - .54 + i * .32 + k * .07, 1.68, 1.09), .018, ('red', 'warm', 'cyan')[(i + k) % 3], seg=10)
        box(f'holo{g}', (x, 1.75, 1.62), (1.05, .02, .62), 'screen', .01); box(f'holof{g}', (x, 1.77, 1.62), (1.13, .03, .70), 'dark', .02); tube(f'holos{g}', [(x, 1.8, .95), (x, 1.8, 1.35)], .03, 'wall2')
        for k in range(5): box(f'hb{g}{k}', (x - .38 + k * .19, 1.73, 1.42 + .05 * k), (.10, .01, .12 + .10 * k), 'screen2', 0)
        # pilot chairs
        X = g * 1.35
        box(f'st{g}', (X, 2.5, .55), (.62, .62, .16), 'seat', .05, smooth=True, seg=4); box(f'sb_{g}', (X, 2.22, 1.05), (.60, .16, .95), 'seat', .06, smooth=True, seg=4); box(f'sh{g}', (X, 2.22, 1.62), (.36, .14, .22), 'orange', .05, smooth=True); tube(f'sp{g}', [(X, 2.5, 0), (X, 2.5, .5)], .09, 'wall2')
        for k, y in enumerate((-.2, .5, 3.2)):
            tube(f'pipe{g}{k}', [(g * (5.6 + .2 * k), y, 0), (g * (5.6 + .2 * k), y, 4.3)], .09 + .03 * k, ('orange', 'wall2', 'wall')[k])
        box(f'side{g}', (g * 6.3, 0, 2), (.2, 9, 4.4), 'wall2', 0); box(f'sidel{g}', (g * 6.15, .5, 1.5), (.04, 4, .08), 'cyan', 0)
    # pedestal for the energy core
    lathe('ped', (1.15, .30, 0), [(.26, 0), (.26, .06), (.12, .14), (.10, .74), (.20, .84), (.20, .90)], 'wall'); torus('pedr', (1.15, .30, .90), .17, .018, 'cyan')
    core = [ball('core', (0, 0, 0), .062, 'cyan', seg=20)] + [torus(f'cr{i}', (0, 0, 0), .098, .012, 'orange', rot=RX(a) @ RY(b)) for i, (a, b) in enumerate(((90, 0), (0, 0)))]
    group('core', core)
    return dict(title='Starship Aster', sun=(-.45, .9, .75), sun_color=(1.25, 1.2, 1.2), sky_up=(.42, .50, .62), sky_down=(.22, .24, .30), fog_color=(.05, .07, .12), fog=.004, rim=(.3, .6, .9), exposure=1.0, flash=(.4, .8, 1.),
                sky=dict(top=(.004, .006, .02), horizon=(.02, .03, .08), ground=(.01, .01, .03), stars=1.6), dust='motes', bounds=(-3.2, 3.2),
                lamps=[((3.1, 1.5, -1.2), (.5, 1.6, 2.2), 3.5), ((-3.1, 1.5, -1.2), (.5, 1.6, 2.2), 3.5), ((0, 3.6, .8), (2.2, 1.6, 1.1), 6), ((1.15, 1.2, -.1), (.2, .7, 1.), 1.6)],
                props=dict(core=dict(at=(1.15, 1.07, -.30), anim='spin')))


# ------------------------------------------------------------------ 2. crystal planet
def crystals():
    mat('sand', '#7a4a78', .95, vary=.16); mat('rockp', '#4d3560', .9, vary=.2); mat('rockd', '#33264a', .95, vary=.2)
    mat('cA', '#5ff0ff', .15, glow=1.5, flag=POWER_FLAG); mat('cB', '#ff6bd6', .15, glow=1.4, flag=POWER_FLAG); mat('cC', '#a48bff', .15, glow=1.3, flag=POWER_FLAG)
    mat('planet', '#5f8fd6', .9, glow=.55, vary=.3); mat('ring', '#bfe0ff', .9, glow=.8); mat('hull', '#e9e6df', .4); mat('trim', '#e8743b', .5); mat('dark', '#22283a', .4); mat('metal', '#a9b2bf', .3, .9); mat('beam', '#7dffe6', .3, glow=3, flag=POWER_FLAG)
    H = lambda x, y: (0 if abs(y) < 1.3 else min(1, (abs(y) - 1.3) / 5)) * (1.3 * noise.noise(Vector((x * .16, y * .16, 3))) + .35 * noise.noise(Vector((x * .6, y * .6, 1)))) + .025 * noise.noise(Vector((x * 2, y * 2, 0))) + max(0, y - 14) * .06
    grid('ground', -26, 26, -5, 42, 150, 130, H, 'sand')
    def crystal(n, x, y, h, r, m, tx=0, ty=0):
        lathe(n, (0, 0, 0), [(r * .75, -.2), (r, h * .55), (r * .72, h * .78), (.002, h)], m, seg=6, smooth=False).matrix_world = Matrix.Translation((x, y, H(x, y) - .05)) @ RX(tx) @ RY(ty) @ RZ(R(0, 60))
    random.seed(4); n = 0
    for x, y, s in ((-2.6, 1.9, 1.1), (-4.6, 3.6, 2.0), (3.7, 2.4, 1.3), (5.4, 5, 2.4), (-1.2, 6, 1.5), (1.6, 8, 1.9), (-7.5, 8, 3.4), (9, 10, 3.6), (-3, 13, 3), (4, 16, 4), (-12, 16, 5), (14, 20, 6), (-5, 24, 5), (-1.9, -1.5, .32), (2.1, -1.5, .3)):
        for k in range(7):
            a = k * .9; d = s * R(.12, .34) * (k > 0)
            crystal(f'c{n}', x + d * math.cos(a), y + d * math.sin(a), s * (1.25 if k == 0 else R(.4, .85)), s * (.15 if k == 0 else R(.07, .11)), ('cA', 'cB', 'cC')[(n + k // 3) % 3], R(-22, 22) * (k > 0), R(-24, 24) * (k > 0)); n += 1
    for i in range(46):
        x, y = R(-17, 17), R(1.8, 26); s = R(.12, .45) * (1 + y * .06); rock(f'r{i}', (x, y, H(x, y)), (s * 1.3, s, s * .8), 'rockp', seed=i)
    for i in range(16): x, y = R(-4, 4), R(-1.9, 1.7); rock(f'p{i}', (x, y if abs(y) > .5 else 1.1, .0), R(.03, .08), 'rockd', seed=i + 60, sub=1)
    # stone arch and far spires
    pts = [(-9 + 9 * t, 18 + math.sin(t * 3) * 1.2, 7.4 * math.sin(math.pi * t) ** .75 - .3) for t in [i / 16 for i in range(17)]]
    a = tube('arch', pts, [1.5 - .75 * math.sin(math.pi * i / 16) + .16 * math.sin(i * 2.1) for i in range(17)], 'rockp', seg=9, smooth=False)
    for i in range(12): x, y = -24 + i * 4.4, R(30, 40); h = R(4, 11); lathe(f'sp{i}', (x, y, 0), [(h * .26, -1), (h * .20, h * .3), (h * .13, h * .6), (h * .09, h * .85), (.01, h)], 'rockd', seg=7, smooth=False)
    ball('planet', (-15, 75, 27), 13, 'planet', seg=64); torus('pring', (-15, 75, 27), 20, 1.4, 'ring', rot=RX(70) @ RY(-18), seg=90, ring=6, scale=(1, 1, .04)); ball('moon', (17, 80, 34), 2.6, 'ring')
    # lander
    L = [lathe('l1', (0, 0, 1.3), [(.2, -.5), (.95, -.35), (1.15, .1), (.95, .7), (.5, 1.25), (.05, 1.45)], 'hull', seg=40), torus('l2', (0, 0, 1.35), 1.13, .07, 'trim'), ball('l3', (0, -.78, 1.85), (.42, .30, .34), 'dark'), lathe('l4', (0, 0, .55), [(.42, -.1), (.30, .3)], 'metal')]
    for k in range(4): a = math.radians(45 + 90 * k); L += [tube(f'lg{k}', [(.7 * math.cos(a), .7 * math.sin(a), 1.1), (1.35 * math.cos(a), 1.35 * math.sin(a), .08)], .055, 'metal'), lathe(f'lf{k}', (1.35 * math.cos(a), 1.35 * math.sin(a), 0), [(.22, 0), (.22, .06), (.08, .1)], 'trim')]
    move(L, (-6.3, 6.4, H(-6.3, 6.4) + .1), RZ(20), 1.15)
    # signal beacon
    B = [lathe('b1', (0, 0, 0), [(.42, 0), (.42, .10), (.28, .18), (.16, .35), (.12, 1.5), (.20, 1.6), (.20, 1.68)], 'dark', seg=8, smooth=False), torus('b2', (0, 0, .24), .30, .025, 'beam'), torus('b3', (0, 0, 1.68), .22, .025, 'beam'), ball('b4', (0, 0, 2.0), .13, 'beam')]
    for k in range(3): a = k * 2.094 + .5; B.append(tube(f'bp{k}', [(.18 * math.cos(a), .18 * math.sin(a), 1.6), (.34 * math.cos(a), .34 * math.sin(a), 1.95), (.16 * math.cos(a), .16 * math.sin(a), 2.34)], [.03, .024, .008], 'metal', seg=8))
    move(B, (2.55, .95, 0))
    lathe('ped', (.95, .32, 0), [(.24, -.1), (.20, .3), (.13, .7), (.18, .84), (.02, .86)], 'rockp', seg=7, smooth=False)
    group('shard', [lathe('s1', (0, 0, 0), [(.002, -.11), (.045, -.03), (.045, .06), (.002, .16)], 'cA', seg=6, smooth=False), lathe('s2', (.03, .01, -.03), [(.002, -.05), (.022, 0), (.002, .08)], 'cB', seg=6, smooth=False, rot=RY(24))])
    return dict(title='The Crystal World', sun=(-.6, .75, .55), sun_color=(1.5, 1.15, 1.35), sky_up=(.36, .34, .66), sky_down=(.36, .20, .38), fog_color=(.34, .20, .46), fog=.022, rim=(.5, .7, 1.), exposure=1.05, flash=(.5, 1., 1.),
                sky=dict(top=(.02, .02, .10), horizon=(.55, .25, .55), ground=(.30, .16, .36), stars=1.3, glow=(.9, .5, .6), glow_size=14., glow_dir=(-.3, .12, -1)), dust='spores', bounds=(-3.4, 3.4),
                lamps=[((2.55, 2.0, -.7), (.5, 2., 1.8), 3.2), ((-2.6, .9, -1.5), (.4, 1.4, 1.8), 3), ((3.7, 1., -2), (1.8, .5, 1.5), 3), ((.95, 1.3, 0), (.3, .9, 1.), 1.5), ((-1.2, 1.4, -5.4), (1.4, .7, 1.8), 4)],
                props=dict(shard=dict(at=(.95, 1.02, -.32), anim='float')))


# ------------------------------------------------------------------ 3. forest
def forest():
    mat('soil', '#4a4a2c', .98, vary=.3); mat('moss', '#4f7a35', .95, vary=.3); mat('bark', '#5a4030', .95, vary=.28); mat('bark2', '#3a2d2a', .95, vary=.2); mat('leaf', '#3f7d3c', .9, vary=.3); mat('leaf2', '#7a9a3a', .9, vary=.3); mat('leaf3', '#24544a', .95, vary=.2)
    mat('stone', '#8a8d86', .9, vary=.2); mat('path', '#a39a84', .95, vary=.2); mat('rune', '#7dffb0', .3, glow=1.8, flag=POWER_FLAG); mat('cap', '#e2574c', .5, glow=.12); mat('stem', '#f0e6d2', .8); mat('gcap', '#5fe0ff', .4, glow=1.6, flag=POWER_FLAG)
    mat('metal', '#5b4a35', .4, .8); mat('flame', '#ffb347', .4, glow=5); mat('wood', '#7a5233', .85, vary=.2); mat('flower', '#ffd1ec', .7, glow=.15)
    H = lambda x, y: min(1, max(0, abs(y) - 1) / 5) * (.9 * noise.noise(Vector((x * .2, y * .2, 5))) + .3) + .03 * noise.noise(Vector((x * 1.8, y * 1.8, 2))) + max(0, y - 8) * .05
    grid('ground', -22, 22, -5, 32, 130, 110, H, 'moss')
    random.seed(2)
    for i in range(44): x = -6 + i * .28 + R(-.08, .08); y = R(-.55, .55); rock(f'ps{i}', (x, y, -.012), (R(.13, .22), R(.12, .2), .045), 'path', seed=i, sub=2, rough=.12)
    def tree(n, x, y, h, r, seed):
        random.seed(seed); z = H(x, y); bx = R(-.5, .5)
        pts = [(x + bx * math.sin(t * 2) * t, y, z - .2 + h * t) for t in [i / 7 for i in range(8)]]
        tube(n, pts, [r * (1.7 if i == 0 else 1.15 if i == 1 else 1 - .07 * i) for i in range(8)], 'bark' if seed % 3 else 'bark2', seg=11)
        for k in range(6): a = k * 1.05 + R(0, .5); tube(f'{n}r{k}', [(x + r * .6 * math.cos(a), y + r * .6 * math.sin(a), z + r * 1.1), (x + r * 1.6 * math.cos(a), y + r * 1.6 * math.sin(a), z + r * .3), (x + r * 2.7 * math.cos(a), y + r * 2.7 * math.sin(a), z - .08)], [r * .42, r * .28, r * .08], 'bark', seg=7)
        top = Vector(pts[-1])
        for k in range(4): a = k * 1.57 + R(0, .8); e = top + Vector((math.cos(a) * r * 5, math.sin(a) * r * 4, R(-.6, .5))); tube(f'{n}b{k}', [top - Vector((0, 0, h * .18)), top.lerp(e, .5), e], [r * .5, r * .32, r * .1], 'bark', seg=7); clump(f'{n}l{k}', e, r * 3.4, ('leaf', 'leaf2', 'leaf3')[(seed + k) % 3], 5, seed * 10 + k)
        clump(f'{n}t', top + Vector((0, 0, .4)), r * 4, 'leaf', 6, seed * 10 + 9)
    for i, (x, y, h, r) in enumerate(((-3.4, 2.2, 5.2, .42), (4.3, 3.0, 5.6, .5), (-6.6, 4.4, 6.4, .6), (-1.4, 6.6, 6.5, .5), (7.6, 6.5, 7, .62), (2.0, 9.5, 7.2, .55), (-5.2, 10.5, 7.5, .6), (-10, 9, 8, .7), (12, 11, 8, .7), (5.6, 15, 9, .7), (-2, 17, 9, .7), (-9, 18, 9, .8), (0.8, 23, 10, .9), (10, 21, 10, .8), (-15, 15, 9, .8), (16, 17, 9, .8))): tree(f't{i}', x, y, h, r, i + 1)
    random.seed(12)
    for i in range(330):                               # grass and ferns
        x, y = R(-8, 8), R(-1.9, 9)
        if abs(y) < .75: y += math.copysign(.8, y)
        z = H(x, y); h = R(.10, .28) * (1 if y > 0 else .6); tube(f'g{i}', [(x, y, z - .03), (x + R(-.06, .06), y, z + h * .6), (x + R(-.16, .16), y + R(-.05, .05), z + h)], [.016, .011, .001], ('leaf', 'leaf2', 'leaf3')[i % 3], seg=4, caps=False)
    for i in range(26):
        x, y = R(-6, 6), R(1.0, 6) if i % 5 else R(-1.7, -1.2); s = R(.5, 1.5) * (.6 if y < 0 else 1); z = H(x, y); m = 'gcap' if i % 2 else 'cap'
        tube(f'ms{i}', [(x, y, z - .02), (x + .01, y, z + .10 * s), (x, y, z + .19 * s)], [.028 * s, .02 * s, .018 * s], 'stem', seg=9); lathe(f'mc{i}', (x, y, z + .165 * s), [(.10 * s, 0), (.105 * s, .015 * s), (.085 * s, .06 * s), (.045 * s, .09 * s), (.002, .10 * s)], m, seg=18)
    for i in range(40): x, y = R(-6, 6), R(.9, 5); ball(f'fl{i}', (x, y, H(x, y) + R(.1, .2)), .022, 'flower', seg=8)
    # rune gate
    X = 2.55
    for g in (-1, 1):
        for k in range(4): box(f'gp{g}{k}', (X + g * .85 + R(-.02, .02), 1.5, .32 + k * .60), (.46 - k * .02, .50, .58), 'stone', .05, rot=(R(-.03, .03), R(-.03, .03), R(-.06, .06)))
        for k in range(3): box(f'gr{g}{k}', (X + g * .85, 1.24, .42 + k * .60), (.05, .03, .26), 'rune', .01); box(f'gq{g}{k}', (X + g * .85 + .05, 1.24, .50 + k * .60), (.13, .03, .045), 'rune', .01, rot=(0, .6 * (-1) ** k, 0))
    for k in range(7): a = math.pi * (k + .5) / 7; box(f'ga{k}', (X + .87 * math.cos(a), 1.5, 2.46 + .72 * math.sin(a)), (.44, .52, .44), 'stone', .05, rot=(0, math.pi / 2 - a, 0))
    ball('gem', (X, 1.24, 3.17), .09, 'rune'); clump('gm', (X - .8, 1.55, 2.9), .28, 'leaf', 5, 77); clump('gm2', (X + 1.0, 1.6, 1.0), .22, 'leaf2', 4, 78)
    lathe('stump', (1.05, .34, 0), [(.32, -.05), (.24, .10), (.21, .72), (.20, .74), (.002, .745)], 'wood', seg=16)
    group('lantern', [lathe('ln1', (0, 0, -.10), [(.062, 0), (.066, .015), (.050, .03)], 'metal', seg=8, smooth=False), lathe('ln2', (0, 0, .075), [(.066, 0), (.050, .025), (.012, .055)], 'metal', seg=8, smooth=False), ball('ln3', (0, 0, -.01), (.034, .034, .052), 'flame', seg=14), torus('ln4', (0, 0, .145), .028, .005, 'metal', rot=RX(90))] + [tube(f'lnb{k}', [(.055 * math.cos(k * 1.571), .055 * math.sin(k * 1.571), -.08), (.055 * math.cos(k * 1.571), .055 * math.sin(k * 1.571), .08)], .005, 'metal', seg=6) for k in range(4)])
    return dict(title='The Whispering Forest', sun=(.45, .85, .35), sun_color=(2.0, 1.65, 1.05), sky_up=(.44, .58, .52), sky_down=(.20, .22, .12), fog_color=(.42, .56, .46), fog=.040, rim=(.6, .7, .4), exposure=1.05, flash=(.4, 1., .6),
                sky=dict(top=(.35, .55, .60), horizon=(.62, .74, .56), ground=(.25, .32, .22), glow=(1., .85, .5), glow_size=8.), dust='fireflies', bounds=(-3.4, 3.2),
                lamps=[((2.55, 1.4, -.9), (.5, 1.8, 1.0), 3), ((1.05, 1.1, -.1), (2.0, 1.1, .4), 2.2), ((-2.4, .6, -1.6), (.3, 1., 1.3), 2.5)], props=dict(lantern=dict(at=(1.05, .87, -.34), anim='still', lamp=((2.0, 1.1, .4), 2.4))))


# ------------------------------------------------------------------ 4. dragon keep
def castle():
    mat('tileA', '#7c7480', .7, vary=.15); mat('tileB', '#635c6c', .75, vary=.15); mat('stone', '#8d8492', .9, vary=.18); mat('stone2', '#6d6577', .9, vary=.18); mat('banner', '#8c1f33', .9, vary=.08); mat('gold', '#e2b04a', .3, .95); mat('iron', '#3a3740', .5, .7); mat('fire', '#ff9b3d', .4, glow=5)
    mat('scale', '#2f7f78', .45, vary=.25); mat('belly', '#e0c088', .6, vary=.1); mat('wing', '#b5523c', .7, vary=.15); mat('horn', '#efe3c8', .5); mat('eye', '#ffd84a', .2, glow=3.5, flag=POWER_FLAG); mat('pupil', '#120d0a', .3); mat('hill', '#4a3f5e', .98); mat('coin', '#f0c040', .3, .95); mat('orb', '#b28bff', .15, glow=3.5, flag=POWER_FLAG)
    for i in range(-8, 9):
        for j in range(-4, 11): box(f't{i}_{j}', (i * .9, j * .9, -.05 + R(-.008, .008)), (.875, .875, .1), 'tileA' if (i + j) % 2 else 'tileB', .02)
    box('base', (0, 3, -.12), (17, 14, .04), 'iron', 0)
    for g in (-1, 1):
        for k, y in enumerate((2.2, 5.2, 8.2)):
            x = g * (3.5 + k * .35); h = 5.2 if (g, k) != (1, 1) else 2.6
            lathe(f'col{g}{k}', (x, y, 0), [(.55, 0), (.55, .22), (.42, .34), (.36, .5), (.33, h - .5), (.42, h - .3), (.52, h - .1), (.52, h)], 'stone', seg=12, smooth=False)
            if h > 3: box(f'cab{g}{k}', (x, y, h + .2), (1.2, 1.2, .4), 'stone2', .05); poly(f'ban{g}{k}', [(x - .30, 4.4), (x + .30, 4.4), (x + .30, 2.0), (x, 1.65), (x - .30, 2.0)], .02, 'banner', at=y - .46); box(f'bang{g}{k}', (x, y - .47, 4.42), (.72, .05, .05), 'gold', .01); torus(f'bane{g}{k}', (x, y - .475, 3.3), .15, .022, 'gold', rot=RX(90))
        for k in range(5): box(f'wl{g}{k}', (g * 6.4, k * 2.2, 1.6 + .5 * math.sin(k * 2.2)), (.7, 2.15, 3.6 + math.sin(k * 2.2)), 'stone2', .06)
        X = g * 2.35; lathe(f'br{g}', (X, 1.25, 0), [(.20, 0), (.20, .05), (.05, .12), (.05, .78), (.22, .92), (.26, 1.06), (.20, 1.05), (.02, 1.0)], 'iron', seg=16)
        for k in range(6): a = k * 1.05; tube(f'fl{g}{k}', [(X + .09 * math.cos(a), 1.25 + .09 * math.sin(a), 1.0), (X + .11 * math.cos(a), 1.25 + .11 * math.sin(a), 1.16), (X + .02 * math.cos(a), 1.25 + .02 * math.sin(a), 1.34 + .06 * (k % 3))], [.07, .055, .004], 'fire', seg=8)
    # back wall with a large broken arch
    for g in (-1, 1): box(f'bw{g}', (g * 5.6, 10.4, 2.6), (3.6, .9, 5.4), 'stone2', .08)
    for k in range(9): a = math.pi * (k + .5) / 9; box(f'ba{k}', (3.95 * math.cos(a), 10.4, 5.0 + 2.5 * math.sin(a)), (1.25, 1.0, .85), 'stone', .06, rot=(0, math.pi / 2 - a, 0)) if k not in (2, 3) else None
    for i in range(26): rock(f'rb{i}', (R(-6, 6), R(2.2, 9.6), .02), R(.06, .28), 'stone2', seed=i, sub=1)
    for i in range(13): x = -48 + i * 8; h = R(7, 17); lathe(f'mt{i}', (x, R(48, 66), -4), [(h * .95, 0), (h * .55, h * .5), (h * .22, h * .85), (.1, h)], 'hill', seg=8, smooth=False)
    # dragon, curled behind the hero
    S = [(3.9, 5.6, .30), (2.9, 7.0, .50), (1.1, 7.7, .95), (-1.0, 7.2, 1.25), (-2.2, 6.2, 1.55), (-2.35, 5.2, 2.10), (-1.80, 4.5, 2.55), (-1.05, 4.05, 2.62)]
    P = []; V = [Vector(p) for p in S]
    for i in range(len(V) - 1):
        p0, p1, p2, p3 = V[max(i - 1, 0)], V[i], V[i + 1], V[min(i + 2, len(V) - 1)]
        for t in (0, .2, .4, .6, .8): P.append(.5 * ((2 * p1) + (p2 - p0) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t + (3 * p1 - p0 - 3 * p2 + p3) * t ** 3))
    P.append(V[-1]); n = len(P); rad = lambda q: .06 + 1.02 * math.exp(-((q - .46) / .20) ** 2) + .27 * min(1, q * 3) * (1 - .15 * q)
    tube('dbody', P, [rad(i / (n - 1)) for i in range(n)], 'scale', seg=26)
    for i in range(3, n - 1):
        q = i / (n - 1); r = rad(q); d = (P[i] - P[i - 1]).normalized(); up = (Vector((0, 0, 1)) - d * d.z).normalized(); b = P[i] + up * r * .92; s = .10 + r * .26
        tube(f'dsp{i}', [b - up * .04, b + up * s - d * s * .5], [s * .42, .004], 'horn', seg=6, squash=.5)
    h = Vector((-.65, 3.75, 2.60)); hd = [ball('dh1', h + Vector((-.1, .1, .02)), (.42, .46, .36), 'scale'), ball('dh2', h + Vector((.04, -.40, -.10)), (.29, .46, .21), 'scale'), ball('dh3', h + Vector((.06, -.72, -.04)), (.21, .17, .14), 'scale')]
    fuse('dhead', hd, 'scale', voxel=.035, smooth=5); ball('djaw', h + Vector((.03, -.36, -.27)), (.23, .42, .09), 'belly')
    for g in (-1, 1):
        ball(f'dbr{g}', h + Vector((g * .26 - .02, -.18, .22)), (.12, .19, .07), 'scale'); ball(f'de{g}', h + Vector((g * .27, -.26, .11)), .092, 'eye', seg=20); ball(f'dp{g}', h + Vector((g * .285, -.337, .112)), (.017, .024, .060), 'pupil', seg=12); ball(f'dn{g}', h + Vector((g * .10 + .06, -.86, .03)), .030, 'pupil', seg=10)
        tube(f'dho{g}', [h + Vector((g * .22 - .08, .22, .24)), h + Vector((g * .40 - .1, .55, .50)), h + Vector((g * .42 - .1, .92, .56)), h + Vector((g * .36 - .1, 1.18, .80))], [.11, .085, .05, .006], 'horn', seg=10)
        for k in range(3): tube(f'df{g}{k}', [h + Vector((g * .34 - .06, .02 + k * .13, -.02 - k * .06)), h + Vector((g * (.58 - k * .05) - .06, .22 + k * .15, .02 - k * .10))], [.05, .004], 'wing', seg=6)
        # wings
        W0 = Vector((-.6 + g * .75, 7.0, 2.1)); tips = [W0 + Vector((g * a, b, c)) for a, b, c in ((1.3, .3, 2.7), (3.5, .5, 3.6), (4.3, .7, 1.8), (3.6, .8, .5), (2.3, .7, -.3))]
        tube(f'wa{g}', [W0, tips[0]], [.16, .10], 'scale'); bm = bmesh.new()
        for k in range(1, 5): tube(f'wf{g}{k}', [tips[0], tips[0].lerp(tips[k], .5) + Vector((0, -.15, .12)), tips[k]], [.075, .05, .012], 'scale', seg=8)
        fan = tips[1:] + [W0 + Vector((g * .2, 0, -.6))]
        for a, b in zip(fan, fan[1:]):
            m = a.lerp(b, .5).lerp(tips[0], .22); q = [bm.verts.new(v) for v in (tips[0], a, m, b)]; bm.faces.new(q[:3]); bm.faces.new((q[0], q[2], q[3]))
        from kit import _finish
        shell(_finish(bm, f'wm{g}', 'wing', smooth=False), .02)
        for k in range(1): ball(f'dfo{g}', (-1.0 + g * .8, 5.75, .18), (.34, .50, .20), 'scale'); [tube(f'dcl{g}{c}', [(-1.0 + g * .8 + (c - 1) * .2, 5.35, .16), (-1.0 + g * .8 + (c - 1) * .22, 5.08, .03)], [.07, .006], 'horn', seg=7) for c in range(3)]
    for i in range(150): a, r = R(0, 6.28), abs(random.gauss(0, .55)); lathe(f'coin{i}', (2.9 + r * math.cos(a), 4.2 + r * math.sin(a) * .7, max(0, .42 - r * .5) * R(.5, 1)), [(.055, 0), (.055, .012)], 'coin', seg=10, rot=RX(R(-35, 35)) @ RY(R(-35, 35)), smooth=False)
    lathe('ped', (1.1, .32, 0), [(.26, 0), (.26, .08), (.15, .16), (.12, .70), (.20, .80), (.20, .86), (.02, .84)], 'stone', seg=8, smooth=False)
    group('orb', [ball('o1', (0, 0, 0), .072, 'orb'), torus('o2', (0, 0, 0), .098, .007, 'gold', rot=RX(70)), torus('o3', (0, 0, 0), .110, .006, 'gold', rot=RY(65))])
    return dict(title="The Dragon's Keep", sun=(-.55, .6, .60), sun_color=(1.75, 1.15, .85), sky_up=(.40, .34, .52), sky_down=(.26, .17, .18), fog_color=(.62, .36, .36), fog=.013, rim=(1., .55, .35), exposure=1.05, flash=(.8, .6, 1.),
                sky=dict(top=(.10, .09, .26), horizon=(1.0, .48, .30), ground=(.30, .18, .22), stars=.35, glow=(1.2, .6, .3), glow_size=10., glow_dir=(-.25, .08, -1)), dust='embers', bounds=(-3.0, 3.0),
                lamps=[((2.35, 1.5, -1.1), (3.0, 1.5, .5), 4.5), ((-2.35, 1.5, -1.1), (3.0, 1.5, .5), 4.5), ((-.4, 3.3, -2.6), (1.2, .8, .3), 2.5), ((1.1, 1.25, 0), (.7, .4, 1.3), 1.6), ((0, 2.6, -4.5), (1.8, 1., .6), 5)], props=dict(orb=dict(at=(1.1, 1.02, -.32), anim='spin')))


KITES = (('k1', '#ff4d6d', 'k2', '#ffd23f'), ('k3', '#26c6da', 'k4', '#f7f5ef'), ('k5', '#7e57c2', 'k6', '#ff8a3d'), ('k7', '#43a047', 'k8', '#ffe082'))


# ------------------------------------------------------------------ 5. night market
def market():
    mat('road', '#4b4650', .75, vary=.12); mat('road2', '#5a5360', .75, vary=.12); mat('plA', '#c9774f', .9, vary=.1); mat('plB', '#3f8c8c', .9, vary=.1); mat('plC', '#d9a441', .9, vary=.1); mat('plD', '#b2507c', .9, vary=.1); mat('trim', '#f0e4cf', .8); mat('win', '#ffc873', .5, glow=1.5); mat('shut', '#2f5d62', .8); mat('dark', '#231f2a', .7)
    mat('wood', '#7a4a2c', .8, vary=.15); mat('wood2', '#a5683c', .75, vary=.12); mat('steel', '#c9ced4', .25, .9); mat('brass', '#d9a441', .3, .9); mat('chai', '#b8733c', .3); mat('glass', '#dfeee8', .1); mat('clothA', '#e23e57', .85); mat('clothB', '#ffd23f', .85); mat('clothC', '#f7f5ef', .85); mat('bulb', '#ffd58a', .4, glow=6, flag=POWER_FLAG); mat('fire', '#5aa8ff', .4, glow=4)
    mat('autoY', '#f4c430', .4); mat('autoG', '#2e7d4f', .4); mat('rubber', '#1a1a1e', .8); mat('lampw', '#fff0c8', .4, glow=4); mat('leaf', '#3d7a3a', .9, vary=.2); mat('stick', '#caa56a', .8); mat('wire', '#17151c', .8); mat('mari', '#ff9a1f', .8, glow=.15)
    for a, ca, b, cb in KITES: mat(a, ca, .7, glow=.12); mat(b, cb, .7, glow=.12)
    random.seed(5)
    for i in range(-14, 15):
        for j in range(-6, 24): box(f'c{i}_{j}', (i * .52 + (j % 2) * .26, j * .52, -.05 + R(-.006, .006)), (.50, .50, .1), 'road' if R(0, 1) > .4 else 'road2', .025, seg=1)
    box('base', (0, 10, -.14), (40, 40, .1), 'dark', 0)
    def house(n, x, y, w, d, floors, m, face):
        """face: 0 = front to the camera, +1/-1 = front looks along +x/-x."""
        h = floors * 1.75 + .5; o = [box(n, (0, d / 2, h / 2), (w, d, h), m, .03), box(n + 'p', (0, d / 2, h + .08), (w + .18, d + .18, .18), 'trim', .03)]
        for f in range(floors):
            z = .25 + f * 1.75; k = max(1, int(w / 1.05))
            o.append(box(f'{n}b{f}', (0, -.03, z + 1.62), (w + .08, .12, .09), 'trim', .02))
            for i in range(k):
                u = (i - (k - 1) / 2) * (w / k)
                if f == 0: o += [box(f'{n}s{i}', (u, -.02, .80), (w / k * .78, .10, 1.45), 'win' if (i + len(n)) % 2 else 'shut', .02), poly(f'{n}aw{i}', [(u - w / k * .46, 1.72), (u + w / k * .46, 1.72), (u + w / k * .46, 1.67), (u - w / k * .46, 1.67)], .02, 'dark')]
                else:
                    o += [box(f'{n}w{f}{i}', (u, -.01, z + .82), (.46, .06, .82), 'win' if R(0, 1) > .3 else 'dark', .01), box(f'{n}wf{f}{i}', (u, .0, z + .82), (.58, .05, .95), 'trim', .02), box(f'{n}wb{f}{i}', (u, -.05, z + .82), (.03, .04, .82), 'trim', 0), box(f'{n}ws{f}{i}', (u, -.09, z + .34), (.66, .20, .06), 'trim', .015)]
                    for g in (-1, 1): o.append(box(f'{n}wh{f}{i}{g}', (u + g * .36, -.12, z + .82), (.20, .03, .82), 'shut', .01, rot=(0, 0, g * -.7)))
            if f: o += [box(f'{n}bl{f}', (0, -.30, z + .02), (w * .8, .55, .07), 'trim', .02), box(f'{n}rl{f}', (0, -.55, z + .46), (w * .8, .03, .04), 'dark', .005)] + [box(f'{n}rb{f}{i}', (-w * .4 + i * w * .8 / 12, -.55, z + .24), (.018, .018, .44), 'dark', 0) for i in range(13)]
        return move(o, (x, y, 0), RZ(90 * face))
    P = ('plA', 'plB', 'plC', 'plD')
    for i in range(5):
        house(f'hl{i}', -4.6 - .2 * (i % 2), 2.4 + i * 3.1, 2.9, 2.6, 2 + (i * 7 + 1) % 3, P[i % 4], 1); house(f'hr{i}', 4.8 + .2 * (i % 2), 3.6 + i * 3.1, 2.9, 2.6, 2 + (i * 5) % 3, P[(i + 2) % 4], -1)
    house('hb', 0, 18.5, 5.4, 3, 3, 'plC', 0); house('hb2', -5, 19, 4, 3, 4, 'plD', 0); house('hb3', 5.2, 19, 4, 3, 3, 'plA', 0)
    # chai stall
    X = 2.15; Y = 1.15
    box('st1', (X, Y, .45), (1.7, .62, .9), 'wood', .02); [box(f'stp{i}', (X - .72 + i * .29, Y - .32, .45), (.25, .03, .74), 'wood2', .01) for i in range(6)]; box('st2', (X, Y - .03, .93), (1.85, .80, .06), 'wood2', .015)
    for g in (-1, 1): tube(f'stq{g}', [(X + g * .84, Y + .25, .9), (X + g * .84, Y + .25, 2.35)], .032, 'wood', seg=8); tube(f'stf{g}', [(X + g * .84, Y - .30, .9), (X + g * .84, Y - .30, 2.12)], .028, 'wood', seg=8)
    for i in range(10): box(f'aw{i}', (X - .945 + i * .21, Y - .10, 2.28), (.208, 1.25, .025), ('clothA', 'clothC')[i % 2], .005, rot=(.24, 0, 0)); lathe(f'as{i}', (X - .945 + i * .21, Y - .705, 2.135), [(.10, 0), (.085, -.05), (.03, -.085)][::-1], ('clothA', 'clothC')[i % 2], seg=12).scale = (1, .14, 1)
    box('shelf', (X, Y + .30, 1.45), (1.6, .2, .04), 'wood2', .01); [lathe(f'jar{i}', (X - .62 + i * .25, Y + .28, 1.47), [(.07, 0), (.08, .03), (.08, .16), (.05, .19), (.055, .22)], ('clothB', 'chai', 'clothA', 'mari')[i % 4], seg=14) for i in range(6)]
    box('stove', (X + .42, Y - .05, 1.02), (.42, .36, .12), 'steel', .02); torus('flm', (X + .42, Y - .05, 1.095), .085, .012, 'fire')
    lathe('pot', (X + .42, Y - .05, 1.11), [(.12, 0), (.165, .04), (.17, .15), (.13, .21), (.09, .235), (.03, .26), (.02, .29)], 'brass', seg=26); tube('spout', [(X + .28, Y - .05, 1.20), (X + .19, Y - .06, 1.27), (X + .15, Y - .06, 1.36)], [.035, .024, .016], 'brass', seg=10); torus('hnd', (X + .42, Y - .05, 1.38), .10, .013, 'dark', rot=RX(90))
    for i in range(3): lathe(f'cup{i}', (X - .10 + i * .11 - .1, Y - .10 + .07 * (i % 2), .965), [(.028, 0), (.036, .09), (.03, .082), (.002, .08)], 'chai', seg=14)
    box('bench', (-1.9, 1.15, .42), (1.3, .34, .06), 'wood2', .015); [box(f'bl{i}', (-1.9 + (-.55, .55)[i % 2], 1.15 + (-.12, .12)[i // 2], .20), (.06, .06, .40), 'wood', .01) for i in range(4)]
    # auto rickshaw
    A = [poly('a1', [(-.95, .32), (.75, .32), (1.0, .55), (.92, .95), (.62, 1.0), (.55, .52), (-.2, .52), (-.25, .95), (-.95, .95)], 1.05, 'autoG', at=-.52, bevel=.04), poly('a2', [(-1.0, .95), (-1.0, 1.55), (-.85, 1.72), (.45, 1.72), (.62, 1.62), (.50, 1.60), (-.80, 1.60), (-.88, .95)], 1.10, 'autoY', at=-.55, bevel=.03), box('a3', (-.55, 0, .72), (.6, .9, .25), 'dark', .05), ball('a7', (1.0, 0, .80), .08, 'lampw', seg=14)]
    for g in (-1, 1): A += [tube(f'a4{g}', [(.86, g * .48, .95), (.56, g * .50, 1.62)], .025, 'dark', seg=8), torus(f'a5{g}', (-.6, g * .50, .22), .16, .065, 'rubber', rot=RX(90)), lathe(f'a6{g}', (-.6, g * .50, .22), [(.11, -.03), (.11, .03)], 'steel', rot=RX(90))]
    A.append(torus('a8', (.78, 0, .22), .16, .06, 'rubber', rot=RX(90))); move(A, (-1.75, 4.3, 0), RZ(-28), 1.12)
    # strings of lamps, marigolds, kites on sale
    n = 0
    for y, z, a in ((1.9, 3.5, 0), (3.6, 3.8, .3), (5.6, 4.0, -.3), (7.8, 4.3, .2), (10.5, 4.6, 0), (13.5, 4.9, .2)):
        pts = [(-4.4 + 8.8 * t, y + a * (t - .5) * 3, z - .75 * math.sin(math.pi * t)) for t in [i / 18 for i in range(19)]]; tube(f'w{y}', pts, .009, 'wire', seg=5)
        for i, p in enumerate(pts[1:-1]): ball(f'bu{n}', (p[0], p[1], p[2] - .06), .045, 'bulb', seg=10); n += 1
    for i in range(30): t = i / 29; ball(f'mg{i}', (X - .92 + 1.84 * t, Y - .74, 2.12 - .16 * abs(math.sin(t * math.pi * 3))), .036, 'mari' if i % 3 else 'clothB', seg=9)
    for i, (x, y, z) in enumerate(((-3.0, 2.3, 2.5), (-2.7, 3.0, 3.1), (3.05, 3.7, 2.9), (-3.1, 5.4, 2.8), (3.2, 7, 3.2), (-2.9, 8.6, 3.2))): k = KITES[i % 4]; move(diamond(1.15, k[0], k[2]), (x, y, z), RZ(R(-20, 20)) @ RY(R(-20, 20)))
    for g in (-1, 1): lathe(f'pt{g}', (g * 3.25, 1.55, 0), [(.16, 0), (.22, .30), (.24, .32), (.20, .34)], 'plA', seg=18); clump(f'pl{g}', (g * 3.25, 1.55, .62), .30, 'leaf', 7, 30 + g)
    group('chai', [lathe('g1', (0, 0, -.06), [(.030, 0), (.040, .105), (.036, .105), (.034, .085), (.002, .083)], 'chai', seg=18), torus('g2', (0, 0, .046), .038, .004, 'glass'), torus('g3', (0, 0, -.055), .030, .005, 'glass')])
    return dict(title='The Night Market', sun=(-.35, .8, .65), sun_color=(.85, .80, 1.05), sky_up=(.30, .30, .50), sky_down=(.36, .22, .18), fog_color=(.22, .16, .30), fog=.030, rim=(1., .65, .35), exposure=1.12, flash=(1., .8, .4),
                sky=dict(top=(.02, .03, .12), horizon=(.32, .18, .36), ground=(.1, .08, .12), stars=.8), dust='motes', bounds=(-3.0, 3.0),
                lamps=[((0, 2.6, .6), (2.4, 1.5, .75), 5), ((2.1, 1.95, -.7), (3.0, 1.8, .8), 3.4), ((-2.6, 2.7, -1.9), (2.4, 1.5, .7), 4), ((2.2, 3.1, -4), (2.6, 1.6, .8), 5), ((-1.5, 3.2, -7), (3, 1.9, 1.), 6), ((0, 3.6, -11), (3, 1.9, 1.), 7)], props=dict(chai=dict(at=(1.38, 1.02, -.92), anim='still')))


# ------------------------------------------------------------------ 6. kite rooftop
def rooftop():
    mat('ter', '#c08a62', .9, vary=.12); mat('ter2', '#b07a55', .9, vary=.12); mat('wall', '#efe0c4', .9, vary=.06); mat('wall2', '#d98f5c', .9, vary=.08); mat('tank', '#2b3038', .6); mat('pipe', '#9aa1a8', .4, .6); mat('wood', '#7a4a2c', .8, vary=.15); mat('rope', '#e9dcc0', .8); mat('leaf', '#4a8a3f', .9, vary=.25); mat('pot', '#b5563a', .9); mat('stick', '#caa56a', .8)
    mat('cA', '#e8b083', .95, vary=.08); mat('cB', '#d98b6a', .95, vary=.08); mat('cC', '#c8a6a0', .95, vary=.08); mat('cD', '#f0cf9e', .95, vary=.08); mat('win', '#ffd58a', .5, glow=1.2); mat('dome', '#f7ead2', .6); mat('gold', '#e2b04a', .3, .95); mat('dark', '#3a2f38', .8); mat('diya', '#ffb347', .4, glow=5, flag=POWER_FLAG); mat('sA', '#e23e57', .85); mat('sB', '#26a69a', .85); mat('sC', '#ffd23f', .85)
    for a, ca, b, cb in KITES: mat(a, ca, .7, glow=.18); mat(b, cb, .7, glow=.18)
    random.seed(8)
    for i in range(-9, 10):
        for j in range(-6, 5): box(f't{i}_{j}', (i * .72, j * .72, -.05), (.70, .70, .1), 'ter' if (i * 3 + j) % 4 else 'ter2', .015, seg=1)
    box('base', (0, -.4, -.12), (14.5, 8, .04), 'dark', 0)
    # parapet with jali openings
    for i in range(-8, 9):
        box(f'pp{i}', (i * .80, 3.35, .46), (.16, .20, .92), 'wall', .02); [box(f'pj{i}{k}', (i * .80 + .40, 3.35, .30 + k * .24), (.66, .07, .06), 'wall', .01) for k in range(3)]; [box(f'pv{i}{k}', (i * .80 + .22 + k * .18, 3.35, .5), (.05, .06, .78), 'wall', .01, rot=(0, .55 * (-1) ** k, 0)) for k in range(3)]
    box('ptop', (0, 3.35, .96), (14, .34, .10), 'wall', .03); box('pbase', (0, 3.35, .07), (14, .28, .14), 'wall', .02)
    for i in range(9): x = -5.6 + i * 1.4; lathe(f'dy{i}', (x, 3.32, 1.01), [(.03, 0), (.075, .04), (.06, .04), (.002, .025)], 'pot', seg=14); ball(f'df{i}', (x, 3.32, 1.09), (.018, .018, .038), 'diya', seg=10)
    # stair room, water tanks, plants, washing line, antenna
    box('sr', (-4.5, 2.2, 1.25), (1.9, 1.9, 2.5), 'wall2', .03); box('srt', (-4.5, 2.2, 2.56), (2.15, 2.15, .14), 'wall', .03); box('srd', (-4.2, 1.22, .98), (.85, .08, 1.9), 'sB', .02); box('srf', (-4.2, 1.24, 1.0), (1.02, .06, 2.05), 'wall', .02); [box(f'srp{k}', (-4.2, 1.17, .58 + k * .82), (.60, .03, .62), 'wall', .01) for k in range(2)]
    for k, (x, y) in enumerate(((4.3, 2.3), (5.6, 2.5))): [tube(f'tl{k}{i}', [(x + a, y + b, 0), (x + a, y + b, .7)], .05, 'pipe', seg=8) for i, (a, b) in enumerate(((-.35, -.35), (.35, -.35), (-.35, .35), (.35, .35)))]; box(f'tb{k}', (x, y, .72), (1.1, 1.1, .08), 'wall', .02); lathe(f'tk{k}', (x, y, .76), [(.50, 0), (.54, .08), (.52, .28), (.55, .34), (.52, .40), (.55, .66), (.52, .72), (.54, .98), (.40, 1.16), (.18, 1.22), (.18, 1.30), (.02, 1.32)], 'tank', seg=28)
    for i, (x, y) in enumerate(((-2.9, 2.9), (-2.35, 2.95), (3.1, 2.9), (2.6, 3.0), (-3.2, 1.9))): s = R(.8, 1.2); lathe(f'po{i}', (x, y, 0), [(.12 * s, 0), (.17 * s, .24 * s), (.19 * s, .25 * s), (.15 * s, .27 * s)], 'pot', seg=18); clump(f'pf{i}', (x, y, .50 * s), .24 * s, 'leaf', 7, 50 + i)
    for x in (-3.3, 3.3): tube(f'wl{x}', [(x, 2.6, 0), (x, 2.6, 2.35)], .035, 'wood', seg=8)
    line = lambda t: (-3.3 + 6.6 * t, 2.6, 2.3 - .22 * math.sin(math.pi * t)); tube('wl', [line(i / 14) for i in range(15)], .008, 'rope', seg=5)
    for i, (t, w, h, m) in enumerate(((.10, .55, .95, 'sA'), (.24, .42, .60, 'sC'), (.80, .60, 1.0, 'sB'), (.93, .34, .55, 'k4'))):
        x, y, z = line(t); grid(f'cl{i}', -w / 2, w / 2, -h, 0, 14, 10, lambda a, b: .035 * math.sin(a * 22 + i) * (-b) / h, m).matrix_world = Matrix.Translation((x, y, z)) @ RX(90)
    tube('an', [(5.0, 3.1, 0), (5.0, 3.1, 3.4)], .025, 'pipe', seg=8); [tube(f'an{k}', [(5.0 - .5 + k * .06, 3.1, 2.6 + k * .16), (5.0 + .5 - k * .06, 3.1, 2.6 + k * .16)], .012, 'pipe', seg=6) for k in range(5)]
    # old city below
    for i in range(210):
        y = 6 + 60 * R(0, 1) ** 1.4; x = R(-1, 1) * (9 + y * .85); w, d = R(1.6, 3.4), R(1.6, 3.4); top = R(-2.6, .35) + (y - 6) * .035 + (R(0, 2.2) if R(0, 1) > .86 else 0); m = ('cA', 'cB', 'cC', 'cD')[i % 4]
        box(f'b{i}', (x, y, top / 2 - 4), (w, d, top + 8), m, .04, seg=1); box(f'bp{i}', (x, y, top + .06), (w + .12, d + .12, .14), 'wall', .02, seg=1)
        for k in range(int(w / .7)): [box(f'bw{i}{k}{f}', (x - w / 2 + .45 + k * .7, y - d / 2 - .01, top - .7 - f * 1.2), (.28, .04, .5), 'win' if R(0, 1) > .55 else 'dark', 0) for f in range(2)]
        if i % 5 == 0: lathe(f'bt{i}', (x + w * .2, y, top + .1), [(.3, 0), (.32, .5), (.15, .62)], 'tank', seg=12)
    for x, y, s in ((-7.5, 30, 1.6), (9.5, 38, 2.0)):
        box(f'tm{x}', (x, y, 0), (4.4 * s, 3 * s, 4.4 * s), 'cD', .1); lathe(f'dm{x}', (x, y, 2.2 * s), [(1.1 * s, 0), (1.1 * s, .3 * s), (1.35 * s, .8 * s), (1.2 * s, 1.5 * s), (.6 * s, 2.1 * s), (.1 * s, 2.5 * s), (.02, 3.0 * s)], 'dome', seg=32)
        for g in (-1, 1): lathe(f'mn{x}{g}', (x + g * 2.0 * s, y, 2.2 * s), [(.26 * s, -4), (.22 * s, 1.8 * s), (.34 * s, 1.9 * s), (.34 * s, 2.0 * s), (.2 * s, 2.05 * s), (.26 * s, 2.4 * s), (.02, 3.0 * s)], 'dome', seg=16)
    # crate that holds the hero's kite
    box('cr', (1.1, .42, .32), (.60, .42, .64), 'wood', .015); [box(f'crs{k}', (1.1, .19, .14 + k * .20), (.64, .03, .13), 'stick', .008) for k in range(3)]
    group('kite', [o for o in diamond(.62, 'k1', 'k2')])
    props = dict(kite=dict(at=(1.1, .98, -.30), anim='still', kind='kite'))
    for i, (x, y, z, s) in enumerate(((-3.6, 5.2, -9, 1.5), (3.4, 6.4, -12, 1.7), (-1.0, 7.6, -17, 2.0), (6.0, 4.4, -8, 1.3), (-7, 8.0, -19, 2.2))):
        k = KITES[(i + 1) % 4]; group(f'sky{i}', diamond(s, k[0], k[2])); props[f'sky{i}'] = dict(at=(x, y, z), anim='kite', grab=False)
    return dict(title='Kite Festival Rooftop', sun=(-.65, .45, .60), sun_color=(2.1, 1.35, .85), sky_up=(.50, .44, .56), sky_down=(.38, .24, .18), fog_color=(.80, .50, .42), fog=.0075, rim=(1., .7, .4), exposure=1.02, flash=(1., .7, .3),
                sky=dict(top=(.20, .30, .58), horizon=(.86, .46, .32), ground=(.5, .32, .28), glow=(.9, .5, .22), glow_size=26., glow_dir=(-.35, .13, -1)), dust='motes', bounds=(-3.1, 3.1),
                lamps=[((0, 1.4, -3.0), (1.8, .9, .3), 3.), ((-3, 1.4, -3.0), (1.8, .9, .3), 3.), ((3, 1.4, -3.0), (1.8, .9, .3), 3.)], props=props)


for which in (sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else ['ship', 'crystals', 'forest', 'castle', 'market', 'rooftop']):
    reset(); env = globals()[which]()
    export(os.path.join(ROOT, 'assets', 'places', which + '.npz'), rays=16, reach=1.2)
    json.dump(env, open(os.path.join(ROOT, 'assets', 'places', which + '.json'), 'w'), indent=1)
    save_blend(which)
