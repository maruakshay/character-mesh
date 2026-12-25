"""Hand poses and motions -> actions.

All distances are in face widths, so gestures work the same near the camera and far from it.
"""
from collections import deque

import numpy as np

from .avatar import bend

HOLD_COUNT, HOLD_WALK, CHARGE_TIME = 1.0, .25, .9
WALK_AT, SWIPE_BY, SWIPE_TIME = 1.8, 1.7, .40
COUNTS = {'one': 1, 'two': 2, 'three': 3}


def pose_of(p, pinched=False):
    """Name the pose of 21 hand points. `pinched` is the last state, so a pinch does not flicker."""
    size = max(np.linalg.norm(p[9] - p[0]), 1e-6)
    up = []
    for a in (5, 9, 13, 17):
        reach = np.linalg.norm(p[a + 3] - p[0]) / max(np.linalg.norm(p[a + 1] - p[0]), 1e-6)
        up.append(bend(p[a + 3] - p[a + 1], p[a + 1] - p[a]) < .95 and reach > 1.12)
    curled = [np.linalg.norm(p[a + 3] - p[0]) < np.linalg.norm(p[a + 1] - p[0]) * 1.05 for a in (5, 9, 13, 17)]
    gap = np.linalg.norm(p[4] - p[8]) / size
    if all(curled): return 'fist'
    if gap < (.48 if pinched else .30) and not (curled[0] and curled[1]): return 'pinch'
    return {(1, 1, 1, 1): 'open', (1, 0, 0, 0): 'one', (1, 1, 0, 0): 'two', (1, 1, 1, 0): 'three'}.get(tuple(map(int, up)), 'other')


class HandState:
    def __init__(self):
        self.pose, self.raw, self.since, self.seen, self.votes, self.first = 'none', 'none', 0., -9., 0, 0.
        self.xy, self.trail = np.zeros(2), deque(maxlen=24)

    def update(self, p, face, t):
        if t - self.seen > .25: self.first = t
        self.seen = t
        self.xy = ((p[0] + p[9]) / 2 - face.centre)[:2] / face.width
        self.trail.append((t, *self.xy))
        raw = pose_of(p, self.pose == 'pinch')
        self.votes = self.votes + 1 if raw == self.raw else 1
        self.raw = raw
        if raw != self.pose and self.votes >= 2: self.pose, self.since = raw, t     # two equal frames in a row

    def speed(self, t, span=.12):
        q = [r for r in self.trail if t - r[0] <= span]
        return 0. if len(q) < 2 else float(np.hypot(q[-1][1] - q[0][1], q[-1][2] - q[0][2]) / max(q[-1][0] - q[0][0], 1e-3))


class Actions:
    """What the user asked for in this frame."""

    def __init__(self):
        self.walk, self.zoom, self.charge, self.charge_side = 0., 1., 0., 'L'
        self.pinch = {'L': False, 'R': False}
        self.events, self.label = [], ''


class Gestures:
    def __init__(self):
        self.h = {'L': HandState(), 'R': HandState()}
        self.locked, self.charge, self.fist, self.fist_end = False, 0., None, -9.
        self.quiet_until, self.count_done, self.span, self.still = 0., None, None, {'L': 0., 'R': 0.}

    def update(self, tr, face, t, dt):
        a = Actions()
        got = {h.side: h for h in tr.hands} if tr is not None and tr.face is not None else {}
        for s, h in self.h.items():
            if s in got: h.update(got[s].pts.astype(float), face, t)
            elif t - h.seen > .25: h.pose = h.raw = 'none'; h.trail.clear()
        if self.locked:
            self.charge, self.span = 0., None; a.label = 'Gestures are locked'; return a
        live = {s: h for s, h in self.h.items() if h.pose != 'none'}
        opened = [h for h in live.values() if h.pose == 'open']
        for s, h in live.items(): a.pinch[s] = h.pose == 'pinch'
        if any(a.pinch.values()): a.label = 'Pinch'

        # Two open hands: zoom
        d = abs(self.h['L'].xy[0] - self.h['R'].xy[0])
        if len(opened) == 2 and len(got) == 2 and d > .8 and min(t - h.since for h in opened) > .25:
            if self.span: a.zoom = float(np.clip(d / self.span, .9, 1.1))
            self.span = d; a.label = 'Zoom'; self.quiet_until = t + .5
            return self._end_charge(a, t, dt, live)
        self.span = None

        for s, h in live.items():
            # Swipe: a quick sideways move
            q = [r for r in h.trail if t - r[0] <= SWIPE_TIME]
            if len(q) > 3 and t > self.quiet_until and h.pose in ('open', 'other', 'three') and len(live) == 1:
                dx, dy = q[-1][1] - q[0][1], q[-1][2] - q[0][2]
                if abs(dx) > SWIPE_BY and abs(dy) < abs(dx) * .5 and q[-1][0] - q[0][0] > .1 and t - h.first > .3 and min(r[2] for r in q) > -2.3:
                    a.events.append(('swipe', 1 if dx < 0 else -1)); a.label = 'Swipe'; self.quiet_until = t + 1.5; h.trail.clear(); break
            # Finger count: hold still
            self.still[s] = self.still[s] + dt if h.speed(t) < 1.6 else 0.
            if h.pose in COUNTS and h.xy[1] > -2.2:
                a.label = f'{COUNTS[h.pose]} finger' + 's' * (COUNTS[h.pose] > 1)
                if t - h.since > HOLD_COUNT and self.still[s] > HOLD_COUNT * .7 and self.count_done != (s, h.since):
                    self.count_done = (s, h.since); a.events.append(('character', COUNTS[h.pose]))
        # Walk: one open hand held out to the side
        if len(opened) == 1 and len(live) == 1 and t > self.quiet_until:
            h = opened[0]
            if abs(h.xy[0]) > WALK_AT and t - h.since > HOLD_WALK and h.speed(t) < 3.5:
                a.walk = float(np.sign(h.xy[0])); a.label = 'Walk ' + ('right' if a.walk > 0 else 'left')
        return self._end_charge(a, t, dt, live)

    def _end_charge(self, a, t, dt, live):
        fist = next((s for s, h in live.items() if h.pose == 'fist' and h.xy[1] > -2.4), None)
        if fist:
            self.fist, self.fist_end = fist, t; self.charge = min(1., self.charge + dt / CHARGE_TIME); a.label = 'Charging'
        elif self.charge > 0:
            h = self.h[self.fist]
            if self.charge > .6 and h.pose in ('open', 'other', 'three') and t - self.fist_end < .5 and h.raw == 'open':
                a.events.append(('power', self.fist)); a.label = 'Power!'; self.charge = 0.; self.quiet_until = t + .8
            elif t - self.fist_end > .5: self.charge = 0.
        a.charge, a.charge_side = self.charge, self.fist or 'L'
        return a
