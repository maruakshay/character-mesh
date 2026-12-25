import json
import os
import subprocess
import wave

import numpy as np
import pytest
from character_mesh.recorder import FFMPEG, VOICES, Recorder
from character_mesh.world import CAST, ROOT


def test_every_story_goal_can_be_done():
    for c in CAST:
        assert c['voice'] in VOICES and os.path.exists(os.path.join(ROOT, 'assets', 'characters', c['id'] + '.npz'))
        for p in c['places']:
            env = json.load(open(os.path.join(ROOT, 'assets', 'places', p['id'] + '.json')))
            for s in p['scenes']:
                assert s['goal'] in ('walk', 'grab', 'throw', 'power', 'zoom', 'swipe') and s['caption'] and s['hint']
                if s['goal'] == 'grab': assert s['prop'] in env['props']
                if s['goal'] == 'walk': assert env['bounds'][0] < s['x'] < env['bounds'][1]


def seconds(path):
    t = subprocess.run([FFMPEG, '-i', path], capture_output=True, text=True).stderr; h, m, s = t.split('Duration: ')[1].split(',')[0].split(':'); return int(h) * 3600 + int(m) * 60 + float(s), t


@pytest.mark.parametrize('voice', VOICES)
def test_voice_and_video_have_the_same_length(tmp_path, voice):
    src = str(tmp_path / 'in.wav'); w = wave.open(src, 'wb'); w.setnchannels(1); w.setsampwidth(2); w.setframerate(44100); w.writeframes((np.sin(np.arange(88200) * .03) * 9000).astype('<i2').tobytes()); w.close()
    r = Recorder(str(tmp_path), (128, 224), voice=voice, mic=False, take=False, name='v', realtime=False)
    for i in range(60): r.frame(lambda: np.full((224, 128, 3), i * 4, np.uint8), None)
    r.stop(src, wait=True); assert r.state == 'saved', r.error
    t, text = seconds(r.path); assert abs(t - 2) < .08 and 'Audio: aac' in text and 'Video: h264' in text and os.listdir(tmp_path) and not os.path.exists(r.dir)
