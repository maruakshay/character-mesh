"""The model's left/right label is not reliable, so the side comes from motion and position."""
import numpy as np
from character_mesh.tracking import Detector, Hand


def tidy(steps):
    d = Detector.__new__(Detector); d.before = {}; face = np.zeros((478, 3)); face[127, 0], face[356, 0] = -50, 50; out = []
    for i, hs in enumerate(steps):
        made = []
        for label, x, y in hs: p = np.zeros((21, 3)); p[:, :2] = (x, y); p[9, 1] += 60; made.append(Hand(label, p))
        out.append(sorted((h.side, float(h.pts[0, 0])) for h in d._tidy(made, face, i / 30)))
    return out


def test_wrong_label_far_to_the_side(): assert tidy([[('R', 250, 0)]])[0] == [('L', 250.)]


def test_hand_keeps_its_arm_when_it_crosses_the_body():
    assert {s for r in tidy([[('L', 250 - 30 * i, 0)] if i < 6 else [('R', 250 - 30 * i, 0)] for i in range(12)]) for s, _ in r} == {'L'}


def test_same_hand_found_twice(): assert len(tidy([[('L', 200, 0), ('R', 205, 3)]])[0]) == 1


def test_two_hands_with_the_same_label(): assert tidy([[('L', -200, 0), ('L', 200, 0)]])[0] == [('L', 200.), ('R', -200.)]
