"""Make the cinematic version of a recording.   python -m character_mesh.cinematic [take folder] [--quality draft|medium|high]"""
import argparse
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import time

import numpy as np
from PIL import Image

from .facemesh import ALPHA, TRIANGLES
from .recorder import Pipe, run
from .ui import Caption
from .world import ROOT


def find_blender():
    for p in (os.environ.get('BLENDER'), shutil.which('blender'), '/Applications/Blender.app/Contents/MacOS/Blender', *sorted(glob.glob(r'C:\Program Files\Blender Foundation\*\blender.exe'), reverse=True)):
        if p and os.path.exists(p): return p
    raise SystemExit('Blender was not found. Install it from blender.org, or set the BLENDER environment variable to its path.')


def prepare(take):
    json.dump(dict(triangles=TRIANGLES.tolist(), alpha=ALPHA.tolist()), open(os.path.join(take, 'face_topology.json'), 'w'))
    d = os.path.join(take, 'face_frames')
    if not os.path.isdir(d): os.makedirs(d); run(['-i', os.path.join(take, 'face.mp4'), '-q:v', '2', os.path.join(d, '%05d.jpg')])


def render(take, quality='medium', fps=24, camera='film', frames=None, say=print, extra=None):
    """Render every frame in Blender. It can stop and start again: finished frames are kept."""
    prepare(take); info = json.load(open(os.path.join(take, 'take.json'))); out = os.path.join(take, f'frames-{quality}'); total = int(info['frames'] * fps / info['fps'])
    opt = dict(quality=quality, fps=fps, camera=camera, **(extra or {})); opt.update(frames=frames) if frames else None
    p = subprocess.Popen([find_blender(), '-b', '--python', os.path.join(ROOT, 'blender', 'cinematic.py'), '--', os.path.abspath(take), os.path.abspath(out), json.dumps(opt)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors='replace')
    tail, t0, n, todo = [], time.time(), 0, len(frames) if frames else total - len(glob.glob(os.path.join(out, '*.png')))
    try:
        for line in p.stdout:
            tail = (tail + [line])[-40:]
            if line.startswith('FRAME'):
                n += 1; print(line.strip()) if os.environ.get('CINE_DEBUG') else None; left = (time.time() - t0) / n * (todo - n); say(f'Cinematic: frame {n} of {todo}, about {left / 60:.0f} min left')
    finally:
        if p.poll() is None and sys.exc_info()[0]: p.terminate()
    if p.wait() or 'DONE' not in ''.join(tail): raise RuntimeError('Blender stopped:\n' + ''.join(tail))
    return out


def assemble(take, frames, fps, path, captions=True, bars=None):
    """Join the frames with the voice, and add captions, film bars, soft glow and grain."""
    import cv2
    info = json.load(open(os.path.join(take, 'take.json'))); files = sorted(glob.glob(os.path.join(frames, '*.png'))); first = Image.open(files[0]); size = (first.width // 2 * 2, first.height // 2 * 2)
    if bars is None: bars = size[0] > size[1]
    tmp = path + '.tmp.mp4'; pipe = Pipe(tmp, size, fps, '24M'); cap = Caption(); rng = np.random.default_rng(1); over = None; words = info.get('captions', []); D = np.load(os.path.join(take, 'motion.npz'))
    y, x = np.mgrid[-1:1:size[1] * 1j, -1:1:size[0] * 1j]; vig = (1 - .20 * np.clip(x * x + y * y - .35, 0, 2))[..., None].astype(np.float32); bar = int((size[1] - size[0] / 2.39) / 2) if bars else 0
    for f in files:
        r = min(info['frames'] - 1, int(int(os.path.basename(f)[:5]) * info['fps'] / fps)); im = np.asarray(Image.open(f).convert('RGB'), np.float32)[:size[1], :size[0]] / 255
        g = cv2.GaussianBlur(np.clip(im - .62, 0, 1), (0, 0), size[1] / 55); im = 1 - (1 - im) * (1 - np.clip(g * .75 * (.8, .75, .9), 0, 1)); im = im * vig + cv2.resize(rng.normal(0, .013, (size[1] // 2, size[0] // 2)).astype(np.float32), size)[..., None]; im *= float(D['fade'][r])
        if bar: im[:bar] = im[-bar:] = 0
        now = max([q for q in words if q[0] <= r], default=[0, ''], key=lambda q: q[0]); a = min(1., (r - now[0]) / info['fps'] / .4) if captions else 0
        b = cap.image(size, now[1], a)
        if b: over = np.frombuffer(b, np.uint8).reshape(size[1], size[0], 4).astype(np.float32) / 255
        if over is not None and now[1] and captions: im = im * (1 - over[..., 3:]) + over[..., :3] * over[..., 3:]
        pipe.write((np.clip(im, 0, 1) * 255 + .5).astype(np.uint8))
    pipe.close(); v = os.path.join(take, 'voice-final.wav')
    run(['-i', tmp, *(['-i', v] if os.path.exists(v) else []), '-c:v', 'copy', *(['-c:a', 'aac', '-b:a', '192k', '-shortest'] if os.path.exists(v) else []), '-movflags', '+faststart', path]); os.remove(tmp); return path


def main(argv=None):
    p = argparse.ArgumentParser(prog='character_mesh.cinematic', description='Render a recording again in Blender, with realistic materials, light and film cameras.')
    p.add_argument('take', nargs='?', help='a .take folder (default: the newest recording)'); p.add_argument('--quality', choices=['draft', 'medium', 'high'], default='medium', help='draft: half size, quick. medium: 810x1440. high: full size with fog, very slow'); p.add_argument('--camera', choices=['film', 'recorded'], default='film', help='film: automatic film shots. recorded: the camera of the live video')
    p.add_argument('--fps', type=int, default=24); p.add_argument('--no-captions', action='store_true'); p.add_argument('--bars', action=argparse.BooleanOptionalAction, help='black film bars (default: only for wide videos)'); a = p.parse_args(argv)
    takes = sorted(glob.glob(os.path.join(ROOT, 'recordings', '*.take')), key=os.path.getmtime); take = (a.take or (takes[-1] if takes else '')).rstrip('/')
    if not os.path.exists(os.path.join(take, 'take.json')): raise SystemExit('No recording was found. Record a video in the app first.')
    out = render(take, a.quality, a.fps, a.camera, say=lambda s: print(s, flush=True)); path = re.sub(r'\.take$', '', take) + '-cinematic.mp4'; assemble(take, out, a.fps, path, not a.no_captions, a.bars); print('Saved', path)


if __name__ == '__main__': main()
