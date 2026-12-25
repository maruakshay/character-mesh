"""Video, voice and motion recording. A recording makes:

  recordings/<name>.mp4         the finished video, ready to post
  recordings/<name>.take/       motion, face pictures and voice, used by the cinematic Blender render
"""
import json
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
import wave

import imageio_ffmpeg
import numpy as np

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
VOICES = {
    'natural': ('Natural', 'highpass=f=70,acompressor=threshold=-20dB:ratio=3:makeup=4dB'),
    'radio': ('Astronaut radio', 'highpass=f=380,lowpass=f=3100,acompressor=threshold=-26dB:ratio=8:makeup=8dB,acrusher=bits=9:mix=0.25,volume=1.3'),
    'deep': ('Deep hero', 'asetrate=48000*0.84,aresample=48000,atempo=1.190476,bass=g=5:f=140,acompressor=threshold=-20dB:ratio=3:makeup=4dB'),
    'echo': ('Cave echo', 'highpass=f=80,aecho=0.8:0.75:90|210|360:0.35|0.22|0.12,acompressor=threshold=-20dB:ratio=3:makeup=3dB'),
    'tiny': ('Tiny helper', 'asetrate=48000*1.32,aresample=48000,atempo=0.757576,highpass=f=120'),
}
SAFE = ',alimiter=limit=0.94'


def run(args):
    r = subprocess.run([FFMPEG, '-y', '-v', 'error', *args], capture_output=True, text=True)
    if r.returncode: raise RuntimeError(r.stderr.strip()[-400:] or 'ffmpeg failed')


def encoder(bitrate='14M'):
    """Hardware encoder on a Mac, x264 elsewhere."""
    return ['-c:v', 'h264_videotoolbox', '-b:v', bitrate, '-allow_sw', '1'] if sys.platform == 'darwin' else ['-c:v', 'libx264', '-preset', 'veryfast', '-crf', '18']


class Pipe:
    """Sends raw RGB pictures to ffmpeg on its own thread."""

    def __init__(self, path, size, fps, bitrate='14M'):
        self.log = open(path + '.log', 'w+b'); self.path = path; self.error = None
        self.proc = subprocess.Popen([FFMPEG, '-y', '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{size[0]}x{size[1]}', '-r', str(fps), '-i', '-',
                                      *encoder(bitrate), '-pix_fmt', 'yuv420p', '-movflags', '+faststart', path], stdin=subprocess.PIPE, stderr=self.log)
        self.q = queue.Queue(24); self.n = 0
        self.thread = threading.Thread(target=self._run, daemon=True); self.thread.start()

    def _run(self):
        while (item := self.q.get()) is not None:
            if self.error: continue
            try:
                for _ in range(item[1]): self.proc.stdin.write(item[0])
            except OSError as e: self.error = str(e)

    def write(self, rgb, times=1):
        self.q.put((np.ascontiguousarray(rgb).tobytes(), times)); self.n += times

    def close(self):
        self.q.put(None); self.thread.join()
        try: self.proc.stdin.close()
        except OSError: pass
        code = self.proc.wait(); self.log.seek(0); text = self.log.read().decode(errors='replace').strip(); self.log.close(); os.remove(self.path + '.log')
        if code or self.error: raise RuntimeError('Video encoder: ' + (text or self.error or str(code))[-300:])


class Mic:
    """Records the microphone to a 16-bit mono WAV file."""

    def __init__(self, path):
        import sounddevice as sd
        self.rate = int(sd.query_devices(kind='input')['default_samplerate']); self.first = None; self.level = 0.; self.frames = 0
        self.q = queue.Queue(); self.wav = wave.open(path, 'wb'); self.wav.setnchannels(1); self.wav.setsampwidth(2); self.wav.setframerate(self.rate)
        self.stream = sd.InputStream(channels=1, dtype='int16', callback=self._in, blocksize=0); self.stream.start()

    def _in(self, data, n, info, status):
        if self.first is None: self.first = time.perf_counter() - n / self.rate
        self.level = max(self.level * .8, float(np.abs(data).max()) / 32768); self.q.put(data.copy().tobytes())

    def drain(self):
        while not self.q.empty(): b = self.q.get(); self.wav.writeframes(b); self.frames += len(b) // 2

    def close(self):
        self.stream.stop(); self.stream.close(); self.drain(); self.wav.close()


class Take:
    """Everything the cinematic render needs, one row per video frame."""

    def __init__(self, folder, fps, meta):
        os.makedirs(folder, exist_ok=True); self.folder, self.fps, self.meta = folder, fps, meta
        self.rows, self.cam, self.shots, self.words, self.last = [], None, [], [], None

    def add(self, world, times):
        tr = world.tr
        if tr is not None and tr.t != self.last:
            if self.cam is None: self.cam = Pipe(os.path.join(self.folder, 'face.mp4'), (tr.image.shape[1] // 2 * 2, tr.image.shape[0] // 2 * 2), self.fps, '10M')
            h, w = tr.image.shape[:2]; self.cam.write(tr.image[:h // 2 * 2, :w // 2 * 2]); self.last = tr.t
        s = world.snapshot(); s['picture'] = max(0, self.cam.n - 1) if self.cam else 0
        where = [s.pop('character'), s.pop('place')]; text = s.pop('caption')
        if not self.words or self.words[-1][1] != text: self.words.append([len(self.rows), text])
        if not self.shots or self.shots[-1][1:] != where: self.shots.append([len(self.rows), *where])
        self.rows += [s] * times

    def close(self, shape):
        if self.cam: self.cam.close()
        out = {k: np.stack([r[k] for r in self.rows]).astype(np.float32) for k in self.rows[0] if k != 'props'}
        for n in {n for r in self.rows for n in r['props']}:
            out['prop_' + n] = np.stack([r['props'].get(n, np.zeros((4, 4))) for r in self.rows]).astype(np.float32)
        np.savez_compressed(os.path.join(self.folder, 'motion.npz'), **out)
        json.dump(dict(self.meta, fps=self.fps, frames=len(self.rows), shape=shape, shots=self.shots, captions=self.words), open(os.path.join(self.folder, 'take.json'), 'w'), indent=1)


class Recorder:
    def __init__(self, folder, size, fps=30, voice='natural', mic=True, take=True, delay=.07, name=None, realtime=True):
        """delay: the camera picture is this many seconds late, so the voice is moved later to match the lips."""
        os.makedirs(folder, exist_ok=True); base = name or time.strftime('story-%Y%m%d-%H%M%S')
        self.path = os.path.join(folder, base + '.mp4'); self.dir = os.path.join(folder, base + '.take'); os.makedirs(self.dir, exist_ok=True)
        self.size, self.fps, self.voice, self.delay, self.realtime = size, fps, voice, delay, realtime
        self.mic, self.mic_error, self.state, self.error = None, None, 'recording', None
        if mic:
            try: self.mic = Mic(os.path.join(self.dir, 'voice.wav'))
            except Exception as e: self.mic_error = f'No microphone: {e}'
        self.silent = os.path.join(self.dir, 'picture.mp4'); self.video = Pipe(self.silent, size, fps)
        self.take = Take(self.dir, fps, dict(voice=voice)) if take else None; self.t0 = time.perf_counter()

    @property
    def seconds(self): return self.video.n / self.fps

    def frame(self, get_rgb, world):
        """Call once per drawn frame. Repeats or skips frames so that the video keeps real time."""
        due = int((time.perf_counter() - self.t0) * self.fps) + 1 - self.video.n if self.realtime else 1
        if self.mic: self.mic.drain()
        if due <= 0: return
        self.video.write(get_rgb(), due)
        if self.take: self.take.add(world, due)

    def stop(self, sound=None, wait=False):
        """sound: use this file's audio in place of the microphone (for video files)."""
        self.state = 'saving'
        if self.mic: self.mic.close()
        t = threading.Thread(target=self._finish, args=(sound,)); t.start()
        if wait: t.join()

    def _finish(self, sound):
        try:
            self.video.close(); wav = os.path.join(self.dir, 'voice.wav')
            if self.take: self.take.close(list(self.size))
            shift = 0.
            if self.mic and self.mic.frames: shift = self.mic.first - self.t0 + self.delay
            elif sound: run(['-i', sound, '-vn', '-ac', '1', '-ar', '48000', wav])
            else: wav = None
            if wav:
                lead = f'adelay={int(shift * 1000)}:all=1' if shift >= 0 else f'atrim=start={-shift:.4f},asetpts=PTS-STARTPTS'
                final = os.path.join(self.dir, 'voice-final.wav')
                run(['-i', wav, '-af', f'aresample=48000,{lead},{VOICES[self.voice][1]}{SAFE},aresample=48000,apad', '-t', f'{self.seconds:.4f}', '-ar', '48000', final])
                run(['-i', self.silent, '-i', final, '-c:v', 'copy', '-c:a', 'aac', '-b:a', '192k', '-shortest', '-movflags', '+faststart', self.path])
            else: run(['-i', self.silent, '-c', 'copy', '-movflags', '+faststart', self.path])
            os.remove(self.silent)
            if not self.take: shutil.rmtree(self.dir)
            self.state = 'saved'
        except Exception as e: self.error, self.state = str(e), 'failed'
