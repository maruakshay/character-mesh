"""Uses simple drawn hands, so it needs no camera and no model."""
import numpy as np
import pytest
from character_mesh.gestures import Gestures, pose_of
from character_mesh.tracking import Hand, Tracked


class Face: centre, width = np.zeros(3), 100.


def hand(up=(1, 1, 1, 1), pinch=False, x=0., y=0., side='L'):
    p = np.zeros((21, 3)); p[1:5] = [(-20, 15, 0), (-32, 30, 0), (-42, 42, 0), (-50, 52, 0)]
    for i, k in enumerate((5, 9, 13, 17)):
        c = -18 + i * 12
        p[k:k + 4] = [(c, 60, 0), (c, 82, 0), (c, 98, 0), (c, 112, 0)] if up[i] else [(c, 60, 0), (c, 72, 16), (c, 52, 22), (c, 38, 14)]
    if pinch: p[6:9] = [(-24, 80, 10), (-34, 78, 20), (-40, 66, 22)]; p[4] = (-42, 64, 22)
    return Hand(side, (p + (x, y, 0)).astype(np.float32))


def play(frames, g=None, fps=30):
    g = g or Gestures(); ev, last = [], None
    for i, hs in enumerate(frames):
        last = g.update(Tracked(i / fps, None, face=np.zeros((478, 3)), hands=hs), Face, i / fps, 1 / fps); ev += last.events
    return ev, last


@pytest.mark.parametrize('up,name', [((1, 1, 1, 1), 'open'), ((0, 0, 0, 0), 'fist'), ((1, 0, 0, 0), 'one'), ((1, 1, 0, 0), 'two'), ((1, 1, 1, 0), 'three')])
def test_poses(up, name): assert pose_of(hand(up).pts) == name


def test_pinch(): assert pose_of(hand(pinch=True).pts) == 'pinch'


def test_holding_two_fingers_selects_character_two_once(): assert play([[hand((1, 1, 0, 0))]] * 75)[0] == [('character', 2)]


def test_a_short_count_does_nothing(): assert play([[hand((1, 1, 0, 0))]] * 15 + [[]] * 20)[0] == []


def test_walk_direction():
    assert play([[hand(x=230)]] * 20)[1].walk == 1 and play([[hand(x=-230)]] * 20)[1].walk == -1 and play([[hand(x=60)]] * 20)[1].walk == 0


def test_swipe_left_goes_to_the_next_place():
    assert play([[hand(x=150)]] * 12 + [[hand(x=150 - 40 * i)] for i in range(8)] + [[]] * 10)[0] == [('swipe', 1)]


def test_raising_a_hand_is_not_a_swipe(): assert play([[hand(x=250 - 25 * i, y=-420 + 45 * i)] for i in range(10)] + [[hand()]] * 20)[0] == []


def test_power_needs_a_charged_fist():
    assert play([[hand((0, 0, 0, 0))]] * 35 + [[hand()]] * 8)[0] == [('power', 'L')] and play([[hand((0, 0, 0, 0))]] * 8 + [[hand()]] * 8)[0] == []


def test_two_hands_zoom_and_do_not_walk():
    f = [[hand(x=100 + 4 * i, side='L'), hand(x=-100 - 4 * i, side='R')] for i in range(30)]; a = play(f)[1]; assert a.zoom > 1 and a.walk == 0


def test_lock():
    g = Gestures(); g.locked = True; ev, a = play([[hand((1, 1, 0, 0))]] * 60, g); assert ev == [] and a.walk == 0 and not a.pinch['L']


def test_library_statistics_are_blocked_on_macos():
    import sys
    from character_mesh.private import stay_offline
    assert stay_offline() == (sys.platform == 'darwin')
