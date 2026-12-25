"""Turn face landmarks into a textured 3D mesh in the character's head space.

MediaPipe gives 468 surface points. Its 852 triangles leave holes at the eyes and lips; these are
filled here so that the live eyes, teeth and tongue show. The outer edge fades into the head.
"""
import numpy as np
from mediapipe.tasks.python import vision

from .mathx import OneEuro, ortho_fix

FACE_SCALE = .77                        # keep equal to HEAD_SCALE in blender/kit.py
FACE_WIDTH = .260 * FACE_SCALE          # metres between the temples on a character
TEMPLES, CHEEKS = (127, 356), (50, 280, 205, 425, 101, 330)
N = 468


def _topology():
    e = vision.FaceLandmarksConnections.FACE_LANDMARKS_TESSELATION
    tris = [(e[i].start, e[i + 1].start, e[i + 2].start) for i in range(0, len(e), 3)]
    edges = {(t[i], t[(i + 1) % 3]) for t in tris for i in range(3)}
    nxt = {a: b for a, b in edges if (b, a) not in edges}
    loops, seen = [], set()
    for s in nxt:
        loop = []
        while s not in seen:
            seen.add(s); loop.append(s); s = nxt[s]
        if loop: loops.append(loop)
    oval = next(l for l in loops if 10 in l)
    for loop in loops:
        if loop is oval: continue
        c = next(v for v in (33, 263, 78) if v in loop)     # start at a corner and zip the two lids or lips
        k = loop.index(c); loop = loop[k:] + loop[:k]
        i, j = 0, len(loop) - 1
        while j - i > 1:
            tris.append((loop[i], loop[j], loop[i + 1])); i += 1
            if j - i > 1: tris.append((loop[i], loop[j], loop[j - 1])); j -= 1
    near = {v: set() for v in range(N)}
    for t in tris:
        for v in t: near[v].update(t)
    ring = np.full(N, 9); front = list(oval); ring[front] = 0; d = 0
    while front:
        d += 1; front = [w for v in front for w in near[v] if ring[w] == 9 and d < 9]; ring[front] = d
    return np.array(tris, np.uint32), ring


TRIANGLES, RING = _topology()
ALPHA = np.clip(RING / 2., 0, 1).astype(np.float32)
EDGE_BACK = np.select([RING == 0, RING == 1], [.016, .004], 0.)      # metres: tuck the edge into the head


class FaceMesh:
    def __init__(self):
        self.shape, self.turn = OneEuro(4, .8), OneEuro(2.2, .6)
        self.pos = self.normal = self.uv = None
        self.R, self.skin, self.last = np.eye(3), np.array([.50, .28, .18]), None
        self.centre, self.width = np.zeros(3), 1.

    def update(self, tr):
        """Take a new Tracked result. Returns False when no face is seen (the last face stays)."""
        if tr is None or tr.face is None: return False
        dt = 1 / 30 if self.last is None else tr.t - self.last
        if self.last is not None and dt <= 0: return True
        if dt > .5: self.shape.reset(); self.turn.reset()
        self.last = tr.t
        p = tr.face[:N].astype(float)
        a, b = p[TEMPLES[0]], p[TEMPLES[1]]
        self.centre, self.width = (a + b) / 2, float(np.linalg.norm(b - a))
        local = (p - self.centre) @ tr.R * (FACE_WIDTH / self.width)     # remove head turn and size
        self.pos = self.shape(local, dt)
        self.R = ortho_fix(self.turn(tr.R, dt))
        pos = self.pos.copy(); pos[:, 2] -= EDGE_BACK
        t = pos[TRIANGLES]; fn = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        fn[fn[:, 2] < 0] *= -1
        n = np.zeros_like(pos)
        for k in range(3): np.add.at(n, TRIANGLES[:, k], fn)
        self.normal = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
        self.uv, self.out = tr.uv[:N], pos
        self._sample_skin(tr)
        return True

    def _sample_skin(self, tr):
        h, w = tr.image.shape[:2]; px = []
        for i in CHEEKS:
            x, y = int(tr.uv[i, 0] * w), int(tr.uv[i, 1] * h)
            q = tr.image[max(0, y - 3):y + 4, max(0, x - 3):x + 4]
            if q.size: px.append(q.reshape(-1, 3).mean(0))
        if px:
            c = np.median(px, 0) / 255
            self.skin += .08 * (c ** 2.2 - self.skin)

    def vertices(self):
        """Interleaved position, normal, uv, alpha: float32 (468, 9)."""
        return np.concatenate([self.out, self.normal, self.uv, ALPHA[:, None]], 1).astype(np.float32)
