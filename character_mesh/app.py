"""Window, keyboard and command line."""
import argparse
import os
import subprocess
import sys
import time

import moderngl
import numpy as np

from .recorder import VOICES, Recorder
from .render import Renderer
from .tracking import Camera, Clip
from .ui import Caption, Panel, preview
from .world import CAST, ROOT, World

SHAPES = {'vertical': (1080, 1920), 'wide': (1920, 1080)}
KEYS = [('R', 'Record / stop'), ('1 2 3', 'Character (or hold up fingers)'), ('N  B', 'Next / previous place'), ('Arrows', 'Walk, zoom'), ('P', 'Power'), ('V', 'Change voice'), ('K', 'Cinematic render in Blender'),
        ('O', 'Video shape'), ('L', 'Lock gestures while you talk'), ('M', 'Show the face mesh'), ('T', 'Start the story again'), ('H', 'Hide this panel'), ('C', 'Next camera'), ('Esc', 'Quit')]


def parse(argv=None):
    p = argparse.ArgumentParser(prog='character_mesh', description='Put your live face on a 3D character, act with your hands, and save the video.')
    p.add_argument('--shape', choices=SHAPES, default='vertical', help='video shape: vertical (Reels, 1080x1920) or wide (1920x1080)')
    p.add_argument('--character', choices=[c['id'] for c in CAST], default=CAST[0]['id'])
    p.add_argument('--place', choices=[q['id'] for c in CAST for q in c['places']], help='start in this place (sets the character too)')
    p.add_argument('--voice', choices=VOICES, help='voice effect (default: the voice that suits the character)')
    p.add_argument('--camera', type=int, default=0, help='camera number')
    p.add_argument('--no-mirror', action='store_true', help='do not flip the picture like a mirror')
    p.add_argument('--no-take', action='store_true', help='do not keep motion and face data for the cinematic render')
    p.add_argument('--delay', type=float, default=.07, help='seconds to move the voice later, to match the lips')
    p.add_argument('--out', default=os.path.join(ROOT, 'recordings'), help='folder for saved videos')
    p.add_argument('--video', help='use a video file in place of the camera, and save the result without a window')
    p.add_argument('--name', help='file name for --video')
    p.add_argument('--fast', action='store_true', help='half size, for tests with --video')
    a = p.parse_args(argv)
    c = next(i for i, q in enumerate(CAST) if q['id'] == a.character); a.start = (c, 0)
    if a.place: a.start = next((i, j) for i, q in enumerate(CAST) for j, r in enumerate(q['places']) if r['id'] == a.place)
    return a


def convert(a, watch=None):
    """Video file in, story video out. Always gives the same result for the same input."""
    size = tuple(v // 2 for v in SHAPES[a.shape]) if a.fast else SHAPES[a.shape]
    ctx = moderngl.create_standalone_context(require=330); r = Renderer(ctx, size); w = World(r, *a.start); clip = Clip(a.video, not a.no_mirror); cap = Caption()
    fps = 30; rec = Recorder(a.out, size, fps, a.voice or CAST[w.c]['voice'], mic=False, take=not a.no_take, name=a.name, realtime=False); i = 0
    while True:
        fresh = False; tr = None
        while clip.i / clip.rate <= i / fps and not clip.done: tr = clip.step(); fresh = not clip.done
        if clip.done: break
        w.update(1 / fps, tr, fresh)
        if (b := cap.image(size, w.caption, w.caption_alpha())): r.overlay.write(b)
        w.draw(); rec.frame(r.read, w); i += 1
        if watch: watch(i, w, r)
        if i % 150 == 0: print(f'  {i / fps:.0f} s of {clip.length / clip.rate:.0f} s', flush=True)
    clip.close(); sound = a.video if 'Audio:' in subprocess.run([__import__('imageio_ffmpeg').get_ffmpeg_exe(), '-i', a.video], capture_output=True, text=True).stderr else None
    rec.stop(sound, wait=True)
    if rec.error: raise SystemExit('Could not save the video: ' + rec.error)
    print('Saved', rec.path); return rec


class App:
    def __init__(self, a):
        import glfw
        self.g, self.a = glfw, a
        self.cam_i, self.cam, self.cam_error = a.camera, None, None
        self._open_camera(a.camera)
        if not glfw.init(): raise SystemExit('Cannot open a window.')
        for k, v in ((glfw.CONTEXT_VERSION_MAJOR, 3), (glfw.CONTEXT_VERSION_MINOR, 3), (glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE), (glfw.OPENGL_FORWARD_COMPAT, True)): glfw.window_hint(k, v)
        self.shape, self.show = a.shape, True; m = glfw.get_video_mode(glfw.get_primary_monitor()).size; self.max_h = min(900, m.height - 120)
        self.win = glfw.create_window(*self._size(), 'Character Mesh', None, None)
        if not self.win: raise SystemExit('Cannot open a window with OpenGL 3.3.')
        glfw.make_context_current(self.win); glfw.swap_interval(1); glfw.set_key_callback(self.win, self._key)
        self.ctx = moderngl.create_context(require=330); self.r = Renderer(self.ctx, SHAPES[self.shape]); self.w = World(self.r, *a.start)
        self.cap, self.panel, self.ptex, self.vtex = Caption(), Panel(), None, self.ctx.texture((580, 340), 3)
        self.voice = a.voice; self.rec, self.count, self.events, self.note, self.note_t = None, None, [], '', 0.; self.seen = -1.; self.lost = 0.

    def _open_camera(self, i):
        try: self.cam = Camera(i, not self.a.no_mirror); self.cam_i, self.cam_error = i, None; return True
        except RuntimeError as e: self.cam_error = str(e); return False

    def _size(self):
        w, h = SHAPES[self.shape]; p = Panel.W if self.show else 0
        return (int(self.max_h * w / h) + p, self.max_h) if h > w else (int(min(960, self.max_h * 1.5)) + p, int(min(960, self.max_h * 1.5) * h / w) if not self.show else max(620, int(min(960, self.max_h * 1.5) * h / w)))

    def say(self, s, t=4.): self.note, self.note_t = s, time.perf_counter() + t

    def cur_voice(self): return self.voice or CAST[self.w.c]['voice']

    def _key(self, win, key, sc, act, mods):
        g = self.g
        if act != g.PRESS: return
        busy = self.rec is not None or self.count is not None
        if key == g.KEY_ESCAPE: g.set_window_should_close(win, True)
        elif key == g.KEY_R:
            if self.rec: self._stop()
            elif self.count is not None: self.count = None
            else: self.count = time.perf_counter() + 3
        elif g.KEY_1 <= key <= g.KEY_3: self.events.append(('character', key - g.KEY_0))
        elif key == g.KEY_N: self.events.append(('swipe', 1))
        elif key == g.KEY_B: self.events.append(('swipe', -1))
        elif key == g.KEY_P: self.events.append(('power', 'L'))
        elif key == g.KEY_K: self._cinematic()
        elif key == g.KEY_T: self.w.restart()
        elif key == g.KEY_M: self.w.wire = not self.w.wire
        elif key == g.KEY_L: self.w.gest.locked = not self.w.gest.locked
        elif key == g.KEY_H: self.show = not self.show; g.set_window_size(win, *self._size())
        elif key == g.KEY_V: v = list(VOICES); self.voice = v[(v.index(self.cur_voice()) + 1) % len(v)]; self.say('Voice: ' + VOICES[self.voice][0])
        elif key in (g.KEY_O, g.KEY_C) and busy: self.say('Stop the recording first.')
        elif key == g.KEY_O: self.shape = 'wide' if self.shape == 'vertical' else 'vertical'; self.r.resize(SHAPES[self.shape]); self.cap = Caption(); g.set_window_size(win, *self._size())
        elif key == g.KEY_C:
            if self.cam: self.cam.close(); self.cam = None
            if not self._open_camera(self.cam_i + 1): self._open_camera(0)

    def _start(self):
        self.rec = Recorder(self.a.out, SHAPES[self.shape], 30, self.cur_voice(), take=not self.a.no_take, delay=self.a.delay)
        if self.rec.mic_error: self.say(self.rec.mic_error, 8)

    def _stop(self): self.saving, self.rec = self.rec, None; self.saving.stop(); self.say('Saving the video...', 60)

    saving = film = None; film_text = ''

    def _cinematic(self):
        """Start Blender in the background on the last recording. It continues when this window closes."""
        if self.film and self.film.poll() is None: return self.say('The cinematic render is already running.')
        if self.rec or self.saving: return self.say('Stop and save the recording first.')
        t = sorted((os.path.join(self.a.out, d) for d in os.listdir(self.a.out) if d.endswith('.take')), key=os.path.getmtime) if os.path.isdir(self.a.out) else []
        if not t: return self.say('Record a video first.')
        self.film_log = os.path.join(t[-1], 'cinematic.log')
        self.film = subprocess.Popen([sys.executable, '-u', '-m', 'character_mesh.cinematic', os.path.abspath(t[-1])], cwd=ROOT, stdout=open(self.film_log, 'w'), stderr=subprocess.STDOUT, start_new_session=True); self.film_t = 0.; self.say('Blender is starting. The first time takes a few minutes.', 8)

    def _film_status(self, now):
        if self.film and now > self.film_t:
            self.film_t = now + 2; rows = [r for r in open(self.film_log, errors='replace').read().splitlines() if r.startswith(('Cinematic', 'Saved', 'Blender was', 'RuntimeError'))]; self.film_text = rows[-1] if rows else 'Cinematic: Blender is starting'
            if self.film.poll() is not None: self.film = None; self.film_text = ''; self.say('Cinematic video saved.' if rows and rows[-1].startswith('Saved') else 'The cinematic render stopped. See ' + self.film_log, 20)
        return self.film_text

    def status(self, now):
        if self.count is not None: return f'Recording starts in {max(1, int(self.count - now) + 1)}', False
        if self.rec: return f'Recording {int(self.rec.seconds) // 60}:{int(self.rec.seconds) % 60:02d}  ' + '|' * int(min(1, (self.rec.mic.level if self.rec.mic else 0) * 2) * 14), True
        if self.cam_error and not self.cam: return self.cam_error, True
        if self.cam and self.cam.error: return self.cam.error, True
        if now < self.note_t: return self.note, False
        film = self._film_status(now)
        if now < self.note_t: return self.note, False
        if self.lost > 1 and not film: return 'I cannot see your face. Sit in front of the camera, with light on your face.', True
        a = self.w.actions; return (a.label if a and a.label else film or 'Voice: ' + VOICES[self.cur_voice()][0]), False

    def run(self):
        g, last = self.g, time.perf_counter()
        while not g.window_should_close(self.win):
            g.poll_events(); now = time.perf_counter(); dt = min(.1, now - last); last = now
            tr = self.cam.latest() if self.cam else None; fresh = tr is not None and tr.t != self.seen
            if fresh: self.seen = tr.t
            self.lost = 0. if tr is not None and tr.face is not None else self.lost + dt
            d = lambda k: g.get_key(self.win, k) == g.PRESS
            keys = dict(walk=float(d(g.KEY_RIGHT)) - float(d(g.KEY_LEFT)), zoom=1 + dt * (float(d(g.KEY_UP)) - float(d(g.KEY_DOWN))), events=self.events); self.events = []
            self.w.update(dt, tr, fresh, keys)
            if (b := self.cap.image(SHAPES[self.shape], self.w.caption, self.w.caption_alpha())): self.r.overlay.write(b)
            self.w.draw()
            if self.count is not None and now >= self.count: self.count = None; self._start()
            if self.rec: self.rec.frame(self.r.read, self.w)
            if self.saving and self.saving.state != 'saving':
                self.say('Saved: ' + os.path.basename(self.saving.path) if self.saving.state == 'saved' else 'Not saved: ' + self.saving.error, 10); print(self.note); self.saving = None
            self._show(now, tr); g.swap_buffers(self.win)
        if self.rec: self._stop()
        while self.saving and self.saving.state == 'saving': time.sleep(.05)
        if self.cam: self.cam.close()
        g.terminate()

    def _show(self, now, tr):
        s = self.ctx.screen; fw, fh = self.g.get_framebuffer_size(self.win); ww, wh = self.g.get_window_size(self.win); k = fw / max(ww, 1); s.use(); s.viewport = (0, 0, fw, fh); s.clear(.05, .055, .07)
        pw = int(Panel.W * k) if self.show else 0; w, h = SHAPES[self.shape]; z = min((fw - pw) / w, fh / h); vw, vh = int(w * z), int(h * z)
        self.r.blit(s, self.r.out, ((fw - pw - vw) // 2, (fh - vh) // 2, vw, vh))
        if not self.show: return
        st, warn = self.status(now); sc = self.w.place['scenes']
        im = self.panel.image(wh, k, dict(who=CAST[self.w.c]['name'], place=self.w.env['title'], status=st, warn=warn, step=f'{min(self.w.scene_i + 1, len(sc))} of {len(sc)}', hint=self.w.hint, keys=KEYS))
        if im:
            if self.ptex is None or self.ptex.size != im[1]: self.ptex = self.ctx.texture(im[1], 3, alignment=1)
            self.ptex.write(im[0])
        self.r.blit(s, self.ptex, (fw - pw, 0, pw, fh), flip=True)
        self.vtex.write(preview(tr, self.w.face, 580, 340).tobytes()); self.r.blit(s, self.vtex, (fw - pw + int(20 * k), fh - int((80 + 170) * k), int(290 * k), int(170 * k)), flip=True)


def main(argv=None):
    a = parse(argv)
    if a.video: convert(a)
    else: App(a).run()
