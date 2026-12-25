"""Small math helpers. Matrices are row-major numpy (transpose before sending to OpenGL)."""
import math
import numpy as np


def norm(v):
    v = np.asarray(v, float)
    return v / max(np.linalg.norm(v), 1e-9)


def ortho_fix(m):
    """Nearest rotation matrix."""
    u, _, vt = np.linalg.svd(m)
    return u @ np.diag([1, 1, np.sign(np.linalg.det(u @ vt))]) @ vt


def rot(axis, a):
    x, y, z = norm(axis)
    c, s = math.cos(a), math.sin(a)
    k = 1 - c
    return np.array([[c + x * x * k, x * y * k - z * s, x * z * k + y * s],
                     [y * x * k + z * s, c + y * y * k, y * z * k - x * s],
                     [z * x * k - y * s, z * y * k + x * s, c + z * z * k]])


def basis(f, a):
    """Rotation whose first column is f and whose second column is a made perpendicular to f."""
    f = norm(f)
    n = norm(np.cross(f, a))
    return np.stack([f, np.cross(n, f), n], 1)


def rigid(R, t):
    m = np.eye(4)
    m[:3, :3], m[:3, 3] = R, t
    return m


def look_at(eye, at, up=(0, 1, 0)):
    f = norm(np.subtract(at, eye)); s = norm(np.cross(f, up)); u = np.cross(s, f)
    m = np.eye(4)
    m[0, :3], m[1, :3], m[2, :3] = s, u, -f
    m[:3, 3] = -m[:3, :3] @ np.asarray(eye, float)
    return m


def perspective(fovy, aspect, near, far):
    f = 1 / math.tan(fovy / 2)
    return np.array([[f / aspect, 0, 0, 0], [0, f, 0, 0], [0, 0, (far + near) / (near - far), 2 * far * near / (near - far)], [0, 0, -1, 0]])


def ortho(r, near, far):
    return np.array([[1 / r, 0, 0, 0], [0, 1 / r, 0, 0], [0, 0, -2 / (far - near), -(far + near) / (far - near)], [0, 0, 0, 1]])


class OneEuro:
    """Filter that removes jitter when still and stays quick when moving."""

    def __init__(self, cutoff=1.5, beta=.02):
        self.cutoff, self.beta, self.x, self.dx = cutoff, beta, None, 0

    def __call__(self, x, dt):
        x = np.asarray(x, float)
        if self.x is None or dt <= 0:
            self.x = x if self.x is None else self.x
            return self.x
        a = 1 / (1 + 1 / (2 * math.pi * dt))
        self.dx = self.dx + a * ((x - self.x) / dt - self.dx)
        fc = self.cutoff + self.beta * np.abs(self.dx)
        self.x = self.x + (x - self.x) / (1 + 1 / (2 * math.pi * fc * dt))
        return self.x

    def reset(self):
        self.x, self.dx = None, 0
