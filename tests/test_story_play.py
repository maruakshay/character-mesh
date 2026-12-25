"""Plays every place from the first caption to the last one, without a window or a camera."""
import numpy as np
import pytest
from character_mesh import world
from character_mesh.gestures import Actions
from character_mesh.world import CAST, World

PLACES = [(c, p) for c in range(len(CAST)) for p in range(len(CAST[c]['places']))]
DT = 1 / 30


class NoMesh:
    def __init__(self, *a): pass
    def release(self): pass


class Player:
    def __init__(self, monkeypatch, c, p):
        monkeypatch.setattr(world, 'Mesh', NoMesh)
        self.w = World(None, c, p); self.hand = np.array([.45, 1.2, .3]); move = self.w.avatar.update
        def update(*a):
            move(*a); self.w.avatar.arms['L'].palm = self.w.avatar.pos[2] * (1, 0, 0) + self.hand
        self.w.avatar.update = update

    def run(self, seconds, walk=0., pinch=False, zoom=1., events=(), speed=(0, 0, 0)):
        for i in range(max(1, round(seconds / DT))):
            a = Actions(); a.walk, a.zoom, a.events = walk, zoom, list(events) if i == 0 else []; a.pinch['L'] = pinch
            self.hand = self.hand + np.array(speed) * DT; self.w.actions = a; self.w.update(DT, None)

    def do(self, goal):
        if goal == 'walk': self.run(7, walk=1.)          # keeps the hand up after the goal
        elif goal == 'grab': self.run(.5, pinch=True)
        elif goal == 'throw': self.run(.2, pinch=True, speed=(.5, 1.6, 0)); self.run(.15, pinch=True); self.run(.1)      # slows down, then opens
        elif goal == 'power': self.run(.1, events=[('power', 'L')])
        elif goal == 'zoom': self.run(.5, zoom=.97)
        elif goal == 'swipe': self.run(.1, events=[('swipe', 1)])


@pytest.mark.parametrize('c,p', PLACES)
def test_story_can_be_played_to_the_end(monkeypatch, c, p):
    g = Player(monkeypatch, c, p); scenes = CAST[c]['places'][p]['scenes']; g.run(1)
    for i, s in enumerate(scenes):
        assert g.w.scene is s
        g.do(s['goal']); hold = i + 1 < len(scenes) and scenes[i + 1]['goal'] == 'throw'
        if s['goal'] == 'swipe': g.run(1); assert (g.w.c, g.w.p) != (c, p); return
        g.run(2.5, pinch=hold)
    assert g.w.scene is None


def test_dropped_story_object_can_be_picked_up_again_and_thrown(monkeypatch):
    c, p = next((c, p) for c, p in PLACES if CAST[c]['places'][p]['id'] == 'crystals')
    g = Player(monkeypatch, c, p); g.run(1); g.do('walk'); g.run(1); g.do('grab'); g.run(6)
    assert g.w.scene['goal'] == 'throw'
    g.do('grab'); g.do('throw'); g.run(2)
    assert g.w.scene['goal'] == 'power'
