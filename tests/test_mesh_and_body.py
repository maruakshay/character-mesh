import numpy as np
from character_mesh.avatar import FINGERS, INDEX, NAMES, REST, Avatar
from character_mesh.facemesh import ALPHA, RING, TRIANGLES, FaceMesh
from character_mesh.mathx import rot
from character_mesh.tracking import Hand, Tracked


def fake_face(yaw=0., size=100.):
    rng = np.random.default_rng(0); p = np.zeros((478, 3)); a = rng.uniform(-1, 1, (478, 2)); p[:, :2] = a * (.5, .6); p[:, 2] = .5 - (a ** 2).sum(1) * .2
    p[127], p[356] = (-.5, 0, 0), (.5, 0, 0); R = rot((0, 1, 0), yaw)
    return Tracked(0., np.full((480, 640, 3), 128, np.uint8), (p @ R.T * size + (320, -240, 0)).astype(np.float32), np.full((478, 2), .5, np.float32), R)


def test_mesh_is_closed_except_the_outer_edge():
    edges = {}
    for t in TRIANGLES:
        for i in range(3): k = tuple(sorted((int(t[i]), int(t[(i + 1) % 3])))); edges[k] = edges.get(k, 0) + 1
    open_edges = [e for e, n in edges.items() if n == 1]
    assert len(TRIANGLES) == 898 and max(edges.values()) == 2
    assert len(open_edges) == 36 and all(RING[a] == 0 and RING[b] == 0 for a, b in open_edges)
    assert (ALPHA[RING == 0] == 0).all() and (ALPHA[RING > 1] == 1).all()


def test_head_turn_and_distance_do_not_change_the_face_shape():
    a, b = FaceMesh(), FaceMesh(); a.update(fake_face()); b.update(fake_face(.6, 170.))
    assert np.allclose(a.pos, b.pos, atol=1e-4) and np.allclose(b.R, rot((0, 1, 0), .6), atol=1e-6)


def test_no_face_keeps_the_last_face():
    f = FaceMesh(); f.update(fake_face()); old = f.out.copy()
    assert f.update(Tracked(1., np.zeros((4, 4, 3), np.uint8))) is False and np.array_equal(f.out, old)


def hand_at(x, y, side):
    p = np.zeros((21, 3), np.float32); p[:, :2] = (320 + x, -240 + y)
    for i, k in enumerate((1, 5, 9, 13, 17)):
        for j in range(4): p[k + j, :2] += ((i - 2) * 12 * (-1 if side == 'L' else 1), 40 + j * 16)
    return Hand(side, p)


def test_arms_reach_to_the_users_side_and_keep_their_length():
    f = FaceMesh(); tr = fake_face(); f.update(tr); av = Avatar(); tr.hands = [hand_at(220, 20, 'L')]
    for _ in range(60): av.update(1 / 30, f, tr, True)
    sh, el, wr = (av.pos[INDEX[n + '.L']] for n in ('arm', 'fore', 'hand'))
    assert wr[0] > .3 and wr[1] > 1.2                                  # raised, on the right of the picture
    assert av.pos[INDEX['hand.R']][1] < 1.0                            # the other arm hangs down
    assert abs(np.linalg.norm(el - sh) - .25) < 1e-3 and abs(np.linalg.norm(wr - el) - .24) < 1e-3
    assert np.isfinite(av.bones).all() and all(abs(np.linalg.det(b[:3, :3]) - 1) < 1e-3 for b in av.bones)


def test_walk_stops_at_the_edge():
    f = FaceMesh(); f.update(fake_face()); av = Avatar()
    for _ in range(200): av.update(1 / 30, f, None, False, 1., (-1, 1))
    assert av.x == 1 or abs(av.x - 1) < .06
