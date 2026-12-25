"""The scene: place, props, story progress, camera and particles. It has no window and no camera code."""
import json
import math
import os

import numpy as np

from .avatar import Avatar
from .facemesh import FaceMesh
from .gestures import Gestures
from .mathx import rigid, rot
from .render import Mesh

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STORY = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'story.json'), encoding='utf-8'))
CAST = STORY['characters']
GOAL_REACH = 2.6
GRAB_REACH = .95      # metres; the prop flies to the hand


class Prop:
    def __init__(self, name, mesh, d):
        self.name, self.mesh, self.anim, self.kind = name, mesh, d.get('anim'), d.get('kind', 'ball')
        self.home = np.array(d['at'], float); self.grab = d.get('grab', True); self.lamp = d.get('lamp')
        self.pos, self.vel, self.R = self.home.copy(), np.zeros(3), np.eye(3)
        self.held, self.free, self.flying = None, 0., False

    def matrix(self, t):
        p, R = self.pos.copy(), self.R
        if self.anim == 'kite' or self.flying:
            k = self.home[0] * 2.1
            p += (.35 * math.sin(t * .6 + k), .22 * math.sin(t * .9 + k), 0); R = rot((0, 0, 1), .30 * math.sin(t * .8 + k)) @ rot((1, 0, 0), -.35)
        elif self.held is None and self.free <= 0:
            if self.anim in ('spin', 'float'): p[1] += .025 * math.sin(t * 1.8)
            if self.anim in ('spin', 'float'): R = rot((0, 1, 0), t * .9)
        return rigid(R, p)


class Dust:
    """Ambient motes plus bursts. Row: position 3, colour 3, brightness, size, velocity 3, life, max life."""
    LOOK = {'motes': ((1., .9, .75), .012, .16), 'spores': ((.6, .9, 1.), .020, .35), 'fireflies': ((.85, 1., .35), .028, .9), 'embers': ((1., .45, .12), .022, .8)}

    def __init__(self):
        self.rng = np.random.default_rng(3); self.p = np.zeros((0, 13)); self.kind = 'motes'; self.ambient = np.zeros((0, 4))

    def set(self, kind, n=150):
        self.kind = kind; self.p = self.p[:0]
        r = self.rng; self.ambient = np.stack([r.uniform(-6, 6, n), r.uniform(.05, 3.6, n), r.uniform(-6, 1.6, n), r.uniform(0, 6.28, n)], 1)

    def burst(self, at, color, n=80, speed=1.8, life=1.2, size=.05, inward=False):
        r = self.rng; d = r.normal(size=(n, 3)); d /= np.linalg.norm(d, axis=1, keepdims=True); k = r.uniform(.3, 1, (n, 1))
        lf = r.uniform(.5, 1, n) * life; pos = np.asarray(at, float) + (d * .45 * k if inward else d * .03); vel = -d * .45 * k / lf[:, None] if inward else d * k * speed
        self.p = np.concatenate([self.p, np.concatenate([pos, np.tile(color, (n, 1)), np.full((n, 1), 1.), r.uniform(.4, 1, (n, 1)) * size, vel, lf[:, None], lf[:, None]], 1)])[-2500:]

    def step(self, dt):
        if len(self.p):
            self.p[:, 11] -= dt; self.p = self.p[self.p[:, 11] > 0]
            self.p[:, :3] += self.p[:, 8:11] * dt; self.p[:, 8:11] *= math.exp(-1.6 * dt); self.p[:, 9] -= .35 * dt

    def rows(self, t):
        c, s, b = self.LOOK[self.kind]; a = self.ambient; up = {'embers': .35, 'spores': .06}.get(self.kind, .02)
        y = (a[:, 1] + t * up * (1 + .5 * np.sin(a[:, 3] * 5))) % 3.6
        pos = np.stack([a[:, 0] + .3 * np.sin(t * .4 + a[:, 3]), y + .08 * np.sin(t * .9 + a[:, 3] * 3), a[:, 2] + .3 * np.cos(t * .3 + a[:, 3])], 1)
        w = np.clip(np.sin(t * 1.4 + a[:, 3] * 4), 0, 1) if self.kind == 'fireflies' else .6 + .4 * np.sin(t + a[:, 3] * 3)
        amb = np.concatenate([pos, np.tile(c, (len(a), 1)), (w * b)[:, None], np.full((len(a), 1), s)], 1)
        q = self.p
        if not len(q): return amb
        k = q[:, 11] / q[:, 12]
        return np.concatenate([amb, np.concatenate([q[:, :6], k[:, None] * 1.3, (q[:, 7] * (.4 + .6 * k))[:, None]], 1)])


class World:
    def __init__(self, renderer, character=0, place=0):
        self.r = renderer; self.face, self.avatar, self.gest, self.dust = FaceMesh(), Avatar(), Gestures(), Dust()
        self.t, self.power, self.flash, self.zoom, self.zoom_goal, self.fade, self.next = 0., 0., 0., 1., 1., 0., None
        self.bodies, self.meshes, self.scene_i, self.done, self.tr, self.actions = {}, {}, 0, False, None, None
        self.cam_x, self.caption_t, self.done_t, self.palms, self.last_t = 0., 0., None, {'L': [], 'R': []}, -1.
        self.wire, self.stop_walk = False, 0.
        self._load(character, place)

    # ---- places and characters
    def _load(self, c, p):
        self.c, self.p = c % len(CAST), p % len(CAST[c % len(CAST)]['places'])
        who, self.place = CAST[self.c], CAST[self.c]['places'][self.p]
        if who['id'] not in self.bodies: self.bodies[who['id']] = Mesh(self.r, np.load(os.path.join(ROOT, 'assets', 'characters', who['id'] + '.npz')), 'main')
        for m in self.meshes.values(): m.release()
        d = os.path.join(ROOT, 'assets', 'places', self.place['id'])
        self.env = json.load(open(d + '.json')); z = np.load(d + '.npz')
        self.meshes = {n[2:]: Mesh(self.r, z, n[2:]) for n in z.files if n.startswith('v_')}
        self.props = {n: Prop(n, self.meshes[n], q) for n, q in self.env['props'].items()}
        self.dust.set(self.env['dust']); self.scene_i, self.done, self.done_t, self.caption_t = 0, False, None, 0.
        self.avatar.x, self.avatar.vx, self.cam_x, self.power, self.zoom_goal, self.zoom_moved = -.35, 0., -.25, 0., 1., 0.

    def go(self, c, p):
        """Change with a short fade."""
        if self.next is None and (c, p) != (self.c, self.p): self.next = (c, p)

    def turn_page(self, d=1):
        n = [(c, p) for c in range(len(CAST)) for p in range(len(CAST[c]['places']))]
        self.go(*n[(n.index((self.c, self.p)) + d) % len(n)])

    def restart(self): self.next = (self.c, 0)

    # ---- story
    @property
    def scene(self):
        s = self.place['scenes']; return s[self.scene_i] if self.scene_i < len(s) else None

    @property
    def caption(self): return self.scene['caption'] if self.scene else ''

    def caption_alpha(self):
        a = min(1., self.caption_t / .4)
        return a if self.done_t is None else max(0., min(a, 1.6 - (self.t - self.done_t) * 2))

    @property
    def hint(self): return self.scene['hint'] if self.scene else STORY['free']

    def achieve(self, goal, **k):
        """Report something the user did. It completes the current goal when it matches."""
        s = self.scene
        if not s or self.done_t is not None or self.caption_t < .6 or s['goal'] != goal or any(s.get(n, v) != v for n, v in k.items()): return False
        self.done_t = self.t
        self.dust.burst(self.avatar.pos[2] + (0, .85, -.1), (1., .85, .4), 90, 1.9, 1.1, .045)
        return True

    # ---- frame
    def update(self, dt, tr, fresh=True, keys=None):
        """keys: optional keyboard help, dict(walk, zoom, events)."""
        self.t += dt; self.tr = tr if tr is not None else self.tr
        if fresh and tr is not None:
            seen = self.face.update(tr)
            self.actions = self.gest.update(tr, self.face, tr.t, max(0., min(.1, tr.t - self.last_t)) if self.last_t >= 0 else 0.); self.last_t = tr.t
            self.r.upload_camera(tr.image) if seen else None
            if seen: self.r.upload_face(self.face)
        a, k = self.actions, keys or {}
        events = list(k.get('events', [])) + (a.events if a and fresh else [])
        walk = k.get('walk') or (a.walk if a else 0.)
        zoom = (a.zoom if a and fresh else 1.) * k.get('zoom', 1.)
        if zoom != 1.:
            self.zoom_goal = min(1.45, max(.36, self.zoom_goal / zoom)); self.zoom_moved += abs(math.log(zoom))
            if self.zoom_moved > .25: self.achieve('zoom')
        if self.stop_walk > 0:          # stop at a goal until the hand has been down for a moment
            self.stop_walk = .5 if walk else self.stop_walk - dt; walk = 0.
        self.avatar.update(dt, self.face, self.tr, fresh, walk, self.env['bounds'])
        self._props(dt, a)
        for e, v in events:
            if e == 'swipe':
                self.achieve('swipe'); self.turn_page(v)
            elif e == 'character' and v - 1 != self.c: self.go(v - 1, 0)
            elif e == 'power': self.release(v)
        s = self.scene
        if s and s['goal'] == 'walk' and self.avatar.x >= s['x'] - .12: self.stop_walk = .5 if self.achieve('walk') else self.stop_walk
        self.caption_t += dt
        if self.done_t is not None and self.t - self.done_t > 1.3: self.scene_i += 1; self.done_t = None; self.caption_t = 0.
        if a and a.charge > .05:
            h = self.avatar.arms[a.charge_side].palm
            if int(self.t * 30) != int((self.t - dt) * 30): self.dust.burst(h, self.env['flash'], 5, life=.45, size=.05, inward=True)
        self.power = max(self.power - dt / 3.2, .35 * (a.charge if a else 0)); self.flash *= math.exp(-5 * dt)
        self.dust.step(dt)
        self.zoom += (self.zoom_goal - self.zoom) * min(1, dt * 5); self.cam_x += (self.avatar.x - self.cam_x) * min(1, dt * 2.6)
        if self.next is not None:
            self.fade = max(0., self.fade - dt / .3)
            if self.fade == 0: self._load(*self.next); self.next = None
        else: self.fade = min(1., self.fade + dt / .4)

    def release(self, side='L'):
        self.power, self.flash = 1., 1.
        self.dust.burst(self.avatar.arms[side].palm, self.env['flash'], 260, 3.4, 1.8, .075); self.achieve('power')

    @staticmethod
    def throw_speed(q, span=.12):
        """The fastest recent move of a palm. The hand often slows down before the pinch is seen to open."""
        best = np.zeros(3)
        for i, (t0, p0) in enumerate(q):
            t1, p1 = next(((t, p) for t, p in q[i:] if t - t0 >= span - 1e-6), (t0, p0))
            v = (p1 - p0) / max(t1 - t0, 1e-3)
            if np.linalg.norm(v) > np.linalg.norm(best): best = v
        return best

    def _props(self, dt, a):
        for s, arm in self.avatar.arms.items():
            self.palms[s] = [q for q in self.palms[s] if self.t - q[0] < .45] + [(self.t, arm.palm.copy())]
            pin = bool(a and a.pinch[s])
            held = next((p for p in self.props.values() if p.held == s), None)
            if pin and not held and not getattr(arm, 'was', False):
                near = [(min(np.linalg.norm((p.pos - arm.palm) * (1, 1, .35)), abs(p.pos[0] - self.avatar.x)), p.name) for p in self.props.values() if p.grab and p.held is None and not p.flying]
                asked = next((q['prop'] for q in self.place['scenes'][self.scene_i::-1] if 'prop' in q), None) if self.scene else None      # the story object comes from further away
                near = sorted((d, n) for d, n in near if d < (GOAL_REACH if n == asked else GRAB_REACH))
                if near:
                    p = self.props[near[0][1]]; p.held, p.vel = s, np.zeros(3); self.dust.burst(p.pos, self.env['flash'], 24, .8, .7, .035); self.achieve('grab', prop=p.name)
            elif held and not pin:
                v = self.throw_speed(self.palms[s])
                held.held, held.free = None, 3.2
                if np.linalg.norm(v) > .65:
                    held.vel = v * 1.5 + (0, 1.0, -.9); held.flying = held.kind == 'kite'; self.achieve('throw')
                else: held.free, held.vel = 1.1, v
            arm.was = pin
        for p in self.props.values():
            if p.held:
                arm = self.avatar.arms[p.held]; goal = arm.palm + arm.normal * .045 + (0, .02, .02)
                p.pos += (goal - p.pos) * min(1, dt * 11); p.R = np.eye(3)
            elif p.flying:
                p.pos += (np.array([self.avatar.x * .5 + .5, 3.1, -3.2]) - p.pos) * min(1, dt * .9)
            elif p.free > 0:
                p.free -= dt; p.vel[1] -= 4.5 * dt; p.pos += p.vel * dt; p.R = rot((.4, 1, .2), self.t * 5)
                if p.pos[1] < .10 and p.vel[1] < 0: p.pos[1] = .10; p.vel *= (.6, -.45, .6)
                if p.free <= 0: self.dust.burst(p.pos, self.env['flash'], 30, .9, .7, .04); p.pos, p.vel = p.home.copy(), np.zeros(3); self.dust.burst(p.home, self.env['flash'], 30, .9, .7, .04)

    def snapshot(self):
        """State of this frame for the cinematic render."""
        f = self.face; ok = f.pos is not None
        return dict(character=CAST[self.c]['id'], place=self.place['id'], caption=self.caption if self.caption_alpha() > .5 else '', bones=self.avatar.bones.copy(), face=f.out.copy() if ok else np.zeros((468, 3)), uv=f.uv.copy() if ok else np.zeros((468, 2)),
                    face_matrix=self.avatar.face_matrix.copy(), skin=f.skin.copy(), view=np.array(self.view), power=np.array(self.power), fade=np.array(self.fade), has_face=np.array(float(ok)),
                    hands=np.array([self.avatar.arms[s].palm for s in 'LR']), props={n: p.matrix(self.t) for n, p in self.props.items()})

    def draw(self):
        w, h = self.r.size; tall = h > w; z = self.zoom; near = min(1., max(0., (1 - z) / .6))
        fov, dist = (.70, 3.35) if tall else (.60, 3.6)
        y = 1.12 + .44 * near; x = self.cam_x * (1 - near * .1) + (self.avatar.x - self.cam_x) * near
        eye = (x + .10 * math.sin(self.t * .23), y + .22 - .16 * near, max(.95, dist * z)); at = (x + .02, y, 0)
        self.view = (*eye, *at, fov)
        lamps = list(self.env.get('lamps', []))
        for p in self.props.values():
            if p.lamp and (p.held or p.free > 0): lamps = [(tuple(p.pos + (0, 0, .15)), *p.lamp)] + lamps
        env = dict(self.env, lamps=lamps)
        items = [(self.meshes['main'], np.eye(4))] + [(p.mesh, p.matrix(self.t)) for p in self.props.values()]
        rows = self.dust.rows(self.t)
        for p in self.props.values():
            if p.flying:       # the kite string
                a, b = self.avatar.arms['L' if self.avatar.arms['L'].seen >= self.avatar.arms['R'].seen else 'R'].palm, p.matrix(self.t)[:3, 3]
                u = np.linspace(0, 1, 260)[:, None]; q = a * (1 - u) + b * u; q[:, 1] -= .35 * np.sin(np.pi * u[:, 0])
                rows = np.concatenate([rows, np.concatenate([q, np.tile((1., .95, .85, .5, .012), (260, 1))], 1)])
        self.r.draw(env, dict(eye=eye, at=at, fov=fov), items, self.bodies[CAST[self.c]['id']], self.avatar.bones, self.avatar.face_matrix if self.face.pos is not None else None,
                    self.face.skin, rows, self.wire, self.power, self.fade, self.flash, self.t, focus=(self.cam_x, .8, 0))
