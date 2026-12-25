"""Camera input and MediaPipe tracking. Everything runs on this computer; no image leaves it."""
import os
import threading
import time
from dataclasses import dataclass, field

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

from .private import stay_offline

from .mathx import ortho_fix

MODELS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'assets', 'models')


@dataclass
class Hand:
    side: str               # 'L' = right side of the mirrored picture = the character's left arm
    pts: np.ndarray         # (21, 3) pixels, x right, y up, z toward the camera


@dataclass
class Tracked:
    t: float
    image: np.ndarray       # RGB, mirrored like a selfie
    face: np.ndarray = None    # (478, 3) pixels, same axes as Hand.pts
    uv: np.ndarray = None      # (478, 2) position in the picture, 0..1
    R: np.ndarray = None       # head rotation
    blend: dict = field(default_factory=dict)
    hands: list = field(default_factory=list)


class Detector:
    def __init__(self):
        opt = lambda f: BaseOptions(model_asset_path=os.path.join(MODELS, f))
        run = vision.RunningMode.VIDEO
        stay_offline()
        self.face = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
            base_options=opt('face_landmarker.task'), running_mode=run, num_faces=1,
            output_face_blendshapes=True, output_facial_transformation_matrixes=True))
        self.hand = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=opt('hand_landmarker.task'), running_mode=run, num_hands=2,
            min_hand_detection_confidence=.55, min_tracking_confidence=.5))
        self.last, self.before = -1, {}

    def __call__(self, bgr, t, mirror=True):
        if mirror:
            bgr = cv2.flip(bgr, 1)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        ms = max(self.last + 1, int(t * 1000)); self.last = ms      # timestamps must always rise
        img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        out = Tracked(t, rgb)
        px = lambda lm: np.array([(p.x * w, -p.y * h, -p.z * w) for p in lm], np.float32)
        f = self.face.detect_for_video(img, ms)
        if f.face_landmarks:
            lm = f.face_landmarks[0]
            out.face = px(lm)
            out.uv = np.array([(p.x, p.y) for p in lm], np.float32)
            out.R = ortho_fix(np.array(f.facial_transformation_matrixes[0])[:3, :3])
            out.blend = {b.category_name: b.score for b in f.face_blendshapes[0]}
        hd = self.hand.detect_for_video(img, ms)
        for lm, cat in zip(hd.hand_landmarks, hd.handedness):
            out.hands.append(Hand(cat[0].category_name[0], px(lm)))
        out.hands = self._tidy(out.hands, out.face, t)
        return out

    def _tidy(self, hands, face, t):
        """Drop a hand that was found twice, and decide which arm each hand belongs to.

        The model's left/right label flips in fast moves. So first follow the hand from the last pictures,
        then use its position beside the face, and only then use the label. A hand far to one side is always that arm.
        """
        size = lambda h: float(np.linalg.norm(h.pts[9] - h.pts[0])) + 1e-6
        gap = lambda a, b: float(np.linalg.norm((a.pts[:, :2] - b.pts[:, :2]).mean(0)))
        if len(hands) == 2 and gap(*hands) < .7 * size(hands[0]): hands = hands[:1]
        self.before = {s: (h, q) for s, (h, q) in self.before.items() if t - q < .25}
        if len(hands) == 2:
            a, b = hands; old = {s: h for s, (h, _) in self.before.items()}
            straight = sum(gap(h, old[s]) for h, s in ((a, 'L'), (b, 'R')) if s in old); crossed = sum(gap(h, old[s]) for h, s in ((a, 'R'), (b, 'L')) if s in old)
            if not old: straight, crossed = b.pts[0, 0], a.pts[0, 0]
            a.side, b.side = ('L', 'R') if straight <= crossed else ('R', 'L')
        elif hands:
            h = hands[0]; near = sorted((gap(h, b), s) for s, (b, _) in self.before.items())
            x = 0. if face is None else (h.pts[0, 0] - face[[127, 356], 0].mean()) / max(abs(face[356, 0] - face[127, 0]), 1)
            if abs(x) > 1.4: h.side = 'L' if x > 0 else 'R'         # an arm does not reach this far across the body
            elif near and near[0][0] < 5 * size(h): h.side = near[0][1]
            elif abs(x) > .6: h.side = 'L' if x > 0 else 'R'
        for h in hands: self.before[h.side] = (h, t)
        return hands

    def close(self):
        self.face.close(); self.hand.close()


class Camera:
    """Webcam on a background thread. `latest()` never blocks the picture on screen."""

    def __init__(self, index=0, mirror=True):
        self.mirror, self.result, self.error, self.fps = mirror, None, None, 0.
        self.cap = cv2.VideoCapture(index)      # opened on the main thread so that macOS can ask for permission
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280); self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        ok, _ = self.cap.read() if self.cap.isOpened() else (False, None)
        if not ok:
            self.cap.release()
            raise RuntimeError(f'Camera {index} did not open. On macOS, allow the camera for your terminal in '
                               'System Settings > Privacy & Security > Camera, then restart the terminal.')
        self.stop = False
        self.thread = threading.Thread(target=self._run, daemon=True); self.thread.start()

    def _run(self):
        try:
            det = Detector(); t0 = last = time.perf_counter(); misses = 0
            while not self.stop:
                ok, bgr = self.cap.read()
                if not ok:
                    misses += 1
                    if misses > 60: raise RuntimeError('The camera stopped sending pictures.')
                    time.sleep(.02); continue
                misses = 0; now = time.perf_counter()
                self.result = det(bgr, now - t0, self.mirror)
                self.fps += .1 * (1 / max(now - last, 1e-3) - self.fps); last = now
            det.close()
        except Exception as e:      # shown on screen by the app
            self.error = str(e)

    def latest(self):
        return self.result

    def close(self):
        self.stop = True; self.thread.join(2); self.cap.release()


class Clip:
    """A video file used in place of the webcam. Frame-exact, so tests always give the same result."""

    def __init__(self, path, mirror=True):
        self.cap = cv2.VideoCapture(path)
        if not self.cap.isOpened(): raise RuntimeError(f'Cannot open {path}')
        self.rate = self.cap.get(cv2.CAP_PROP_FPS) or 30
        self.length = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.det, self.i, self.mirror, self.done, self.error, self.fps = Detector(), 0, mirror, False, None, self.rate
        self.result = None

    def step(self):
        ok, bgr = self.cap.read()
        if not ok: self.done = True; return self.result
        self.result = self.det(bgr, self.i / self.rate, self.mirror); self.i += 1
        return self.result

    latest = step

    def close(self):
        self.cap.release(); self.det.close()
