"""Text and panel drawing with Pillow."""
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from mediapipe.tasks.python import vision

BONES = [(c.start, c.end) for c in vision.HandLandmarksConnections.HAND_CONNECTIONS]
INK, DIM, LINE, BG, ACC, RED = (240, 238, 232), (160, 163, 172), (52, 56, 66), (20, 22, 28), (255, 190, 92), (255, 92, 82)


def font(s): return ImageFont.load_default(size=s)


def wrap(d, text, f, width):
    out, line = [], ''
    for w in text.split():
        if line and d.textlength(line + ' ' + w, font=f) > width: out.append(line); line = w
        else: line = (line + ' ' + w).strip()
    return out + [line] if line else out


class Caption:
    """Story text that is part of the saved video."""

    def __init__(self): self.key, self.base = None, None

    def image(self, size, text, alpha):
        """Returns RGBA bytes when the picture changed, else None."""
        a = round(max(0., min(1., alpha)) * 12) / 12; key = (size, text if a else '', a)
        if key == self.key: return None
        if self.key is None or self.key[:2] != key[:2]:
            w, h = size; im = Image.new('RGBA', size, (0, 0, 0, 0)); d = ImageDraw.Draw(im)
            if key[1]:
                s = int(min(w, h) * .058); f = font(s); rows = wrap(d, text, f, w * .80); y = h * (.735 if h > w else .84) - len(rows) * s * .65
                for r in rows: d.text((w / 2, y), r, font=f, anchor='mm', fill=(255, 252, 244, 255), stroke_width=max(2, s // 13), stroke_fill=(16, 14, 22, 215)); y += s * 1.3
            self.base = np.array(im)
        self.key = key; out = self.base.copy(); out[..., 3] = (out[..., 3] * a).astype(np.uint8)
        return out.tobytes()


class Panel:
    """Side panel in the window. It is never in the saved video."""
    W = 330

    def __init__(self): self.key = None

    def image(self, h, scale, st):
        key = (h, scale, repr(st))
        if key == self.key: return None
        self.key = key; k = scale; im = Image.new('RGB', (int(self.W * k), int(h * k)), BG); d = ImageDraw.Draw(im); x, y = 20, 20
        T = lambda s, sz, c=INK, dy=None, xx=None: (d.text(((xx or x) * k, y * k), s, font=font(int(sz * k)), fill=c), dy or 0)[1]
        y += T('Character Mesh', 20, INK, 34); y += T(f"{st['who']}  /  {st['place']}", 13, DIM, 26)
        y += 186                                         # the camera picture goes here
        c = RED if st['warn'] else ACC
        for r in wrap(d, st['status'], font(int(14 * k)), (self.W - 40) * k): y += T(r, 14, c, 20)
        y += 8; d.line([(x * k, y * k), ((self.W - 20) * k, y * k)], fill=LINE, width=int(k)); y += 14
        y += T(f"Story {st['step']}", 12, DIM, 22)
        for r in wrap(d, st['hint'], font(int(16 * k)), (self.W - 40) * k): y += T(r, 16, INK, 23)
        y += 12; d.line([(x * k, y * k), ((self.W - 20) * k, y * k)], fill=LINE, width=int(k)); y += 14
        for a, b in st['keys']:
            if y > h - 26: break
            T(a, 13, ACC); y += T(b, 13, DIM, 20, x + 66)
        return im.tobytes(), im.size


def preview(tr, face, w, h):
    """Small camera picture with the live face mesh and hand bones."""
    out = np.full((h, w, 3), 30, np.uint8)
    if tr is None: return out
    ih, iw = tr.image.shape[:2]; s = max(w / iw, h / ih); im = cv2.resize(tr.image, (round(iw * s), round(ih * s)), interpolation=cv2.INTER_AREA)
    ox, oy = (im.shape[1] - w) // 2, (im.shape[0] - h) // 2; im = im[oy:oy + h, ox:ox + w].copy()
    q = lambda p: (int(p[0] * s - ox), int(-p[1] * s - oy))
    if tr.face is not None:
        for p in tr.face[:468:2]: cv2.circle(im, q(p), 1, (120, 255, 210), -1)
    for hd in tr.hands:
        for a, b in BONES: cv2.line(im, q(hd.pts[a]), q(hd.pts[b]), (255, 190, 92), 2, cv2.LINE_AA)
    return im
