"""The character's body: arms and fingers follow the user's hands, the head follows the face."""
import json
import math
import os

import numpy as np

from .facemesh import FACE_SCALE
from .mathx import OneEuro, basis, norm, ortho_fix, rigid, rot

HERE = os.path.dirname(os.path.abspath(__file__))
SKEL = json.load(open(os.path.join(HERE, 'skeleton.json')))
NAMES = [n for n, _, _ in SKEL]
INDEX = {n: i for i, n in enumerate(NAMES)}
PARENT = [INDEX[p] if p else -1 for _, p, _ in SKEL]
REST = np.array([p for _, _, p in SKEL], float)
_PIVOT = np.array([0, 1.435, -.012])
FACE_AT = (np.array([0, 1.622, .004]) - _PIVOT) * FACE_SCALE + _PIVOT - REST[INDEX['head']]     # face mesh origin, from the head joint
FINGERS = {'thumb': (1, 2, 3, 4), 'index': (5, 6, 7, 8), 'middle': (9, 10, 11, 12), 'ring': (13, 14, 15, 16), 'pinky': (17, 18, 19, 20)}
UPPER, LOWER = .25, .24
G = {'L': 1, 'R': -1}
ARM_DIR = {s: norm(REST[INDEX[f'hand.{s}']] - REST[INDEX[f'arm.{s}']]) for s in 'LR'}


def bend(a, b):
    return math.acos(max(-1., min(1., float(np.dot(norm(a), norm(b))))))


class Arm:
    def __init__(self, side):
        self.side, self.seen, self.goal, self.R = side, 0., np.zeros(3), np.eye(3)
        self.curl = {f: [.25, .3] for f in FINGERS}
        self.fp, self.fr = OneEuro(2.5, 1.2), OneEuro(2.5, .5)
        self.palm = np.zeros(3)

    def update(self, hand, face, dt, fresh):
        """`hand` is a tracking.Hand or None. `face` gives the user's head centre and width in pixels."""
        self.seen += (float(hand is not None) - self.seen) * min(1, dt * (12 if hand is not None else 6))
        if hand is None:
            if self.seen < .05: self.fp.reset(); self.fr.reset()
            return
        if not fresh: return
        p, g = hand.pts.astype(float), G[self.side]
        # A person's arm is about 3.6 face widths long; scale that reach onto the character's arm.
        rel = (p[0] - face.centre) / face.width - (g * 1.2, -1.55, 0)
        span = np.linalg.norm(p[9] - p[0]) / face.width
        near = max(0., min(1., (span - .45) * 1.1))
        goal = np.array([rel[0], rel[1], 0]) / 3.6 * (UPPER + LOWER) * 1.12
        goal[2] = .16 + .20 * near
        self.goal = self.fp(goal, 1 / 30)
        rest = basis(ARM_DIR[self.side], (0, 0, 1))
        now = basis(p[9] - p[0], p[5] - p[17])
        self.R = ortho_fix(self.fr(now @ rest.T, 1 / 30))
        for f, (a, b, c, d) in FINGERS.items():
            base = p[a] - p[0] if f != 'thumb' else p[2] - p[1]
            t = (min(1.5, .9 * bend(p[b] - p[a], base)), min(1.7, bend(p[d] - p[b], p[b] - p[a]))) if f != 'thumb' else \
                (min(.7, .5 * bend(p[3] - p[2], base)), min(1., bend(p[4] - p[3], p[3] - p[2])))
            for k in (0, 1): self.curl[f][k] += .55 * (t[k] - self.curl[f][k])


class Avatar:
    def __init__(self):
        self.arms = {s: Arm(s) for s in 'LR'}
        self.x, self.vx, self.yaw, self.phase, self.time = 0., 0., 0., 0., 0.
        self.head_R, self.cape = np.eye(3), np.zeros(2)
        self.pos, self.bones = REST.copy(), np.tile(np.eye(4), (len(NAMES), 1, 1))

    def update(self, dt, face, tr, fresh, walk=0., bounds=(-4, 4)):
        self.time += dt
        hands = {h.side: h for h in tr.hands} if tr is not None and tr.face is not None else {}
        for s, a in self.arms.items(): a.update(hands.get(s), face, dt, fresh)
        self.vx += (walk * 1.35 - self.vx) * min(1, dt * 7)
        nx = max(bounds[0], min(bounds[1], self.x + self.vx * dt))
        if nx != self.x + self.vx * dt: self.vx = 0
        self.x = nx
        self.phase += abs(self.vx) * dt * 5.6
        self.yaw += (math.radians(42) * max(-1, min(1, self.vx)) - self.yaw) * min(1, dt * 7)
        self.head_R = face.R
        self._pose()

    def _pose(self):
        t, go = self.time, min(1, abs(self.vx))
        Rl = [np.eye(3)] * len(NAMES)
        pos, Rg = np.zeros((len(NAMES), 3)), [None] * len(NAMES)
        breathe = math.sin(t * 1.7) * .012
        body = rot((0, 1, 0), self.yaw)
        hv = np.array([math.atan2(self.head_R[0, 2], self.head_R[2, 2]), math.asin(max(-1, min(1, self.head_R[1, 0])))])
        swing = math.sin(self.phase)
        glob = {'hips': body @ rot((0, 0, 1), .03 * math.sin(self.phase) * go),
                'spine': body @ rot((0, 1, 0), .10 * hv[0] - .10 * swing * go) @ rot((0, 0, 1), .12 * hv[1]),
                'chest': body @ rot((0, 1, 0), .22 * hv[0] - .16 * swing * go) @ rot((0, 0, 1), .28 * hv[1]) @ rot((1, 0, 0), breathe + .05 * go)}
        glob['neck'] = ortho_fix(glob['chest'] + self.head_R)
        glob['head'] = self.head_R
        for s, g in G.items():
            a = math.sin(self.phase + (0 if g > 0 else math.pi))
            th = rot((1, 0, 0), -.55 * a * go); kn = rot((1, 0, 0), (.45 + .45 * math.cos(self.phase + (0 if g > 0 else math.pi))) * go * .9)
            glob['thigh.' + s] = body @ th; glob['shin.' + s] = body @ th @ kn; glob['foot.' + s] = body @ th @ kn @ rot((1, 0, 0), -.25 * go)
        self.cape += .12 * (np.array([.10 + .38 * go + .05 * math.sin(t * 2.1), -.3 * self.vx * .4 + .04 * math.sin(t * 1.3)]) - self.cape)
        for i in (1, 2, 3):
            glob[f'cape{i}'] = glob['chest'] @ rot((1, 0, 0), self.cape[0] * i * .45 + .03 * math.sin(t * 2.4 - i)) @ rot((0, 0, 1), self.cape[1] * i * .4)
        root = np.array([self.x, .018 * abs(swing) * go + .004 * math.sin(t * 1.7), 0])
        for i, n in enumerate(NAMES):
            q = PARENT[i]
            if q < 0: pos[i] = REST[i] + root
            else: pos[i] = pos[q] + Rg[q] @ (REST[i] - REST[q])
            side = n[-1]
            if n.startswith('arm.'): self._arm(side, pos[i], glob, body, swing * go)
            if n[:-3] in FINGERS or n[:-3] == 'thumb': glob[n] = self._finger(n, Rg[q])
            Rg[i] = glob[n]
            self.bones[i] = rigid(Rg[i], pos[i] - Rg[i] @ REST[i])
        self.pos, self.Rg = pos, Rg
        self.face_matrix = rigid(self.head_R, pos[INDEX['head']] + self.head_R @ FACE_AT)
        for s, a in self.arms.items():
            i = INDEX['hand.' + s]; a.palm = pos[i] + Rg[i] @ (ARM_DIR[s] * .10 + np.array([0, 0, 0]))
            f = basis(ARM_DIR[s], (0, 0, 1)); a.normal = Rg[i] @ f[:, 2] * -G[s]

    def _arm(self, s, sh, glob, body, swing):
        a, g, d0 = self.arms[s], G[s], ARM_DIR[s]
        k = a.seen * a.seen * (3 - 2 * a.seen)
        idle = body @ np.array([g * .13, -.455, .05 + .13 * swing * g * -1])
        arc = np.array([g * .10, 0, .10]) * (4 * k * (1 - k))
        v = idle * (1 - k) + a.goal * k + arc
        inward = max(0, .20 - abs(sh[0] + v[0] - self.x)); v[2] += inward * .55 * k     # keep clear of the chest and face
        d = float(np.clip(np.linalg.norm(v), .12, (UPPER + LOWER) * .995)); u = norm(v)
        pole = np.array([g * .55, -1, -.45]); pole = norm(pole - u * np.dot(pole, u))
        ca = np.clip((UPPER ** 2 + d * d - LOWER ** 2) / (2 * UPPER * d), -1, 1)
        el = u * UPPER * ca + pole * UPPER * math.sqrt(1 - ca * ca)
        p0 = np.array([g * .55, -1, -.45]); h0 = np.cross(d0, p0); h = np.cross(u, pole)
        glob['arm.' + s] = basis(el, h) @ basis(d0, h0).T
        glob['fore.' + s] = basis(u * d - el, h) @ basis(d0, h0).T
        rest = basis(d0, (0, 0, 1))
        down = basis(norm(u * d - el) + (0, -.6, 0), body @ np.array([-g * .35, 0, 1])) @ rest.T
        glob['hand.' + s] = ortho_fix(down * (1 - k) + a.R * k + np.eye(3) * 1e-6)

    def _finger(self, n, parent):
        f, j, s = n[:-3], int(n[-3]), n[-1]
        a = self.arms[s]
        idle = (.30, .35) if f != 'thumb' else (.1, .2)
        c = a.curl[f][j - 1] * a.seen + idle[j - 1] * (1 - a.seen)
        if f == 'thumb': return parent @ rot(np.cross(REST[INDEX[f'thumb2.{s}']] - REST[INDEX[f'thumb1.{s}']], (0, 0, -1)) , c)
        return parent @ rot((0, 0, 1), -G[s] * c)
