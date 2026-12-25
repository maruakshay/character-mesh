"""Write character_mesh/skeleton.json: rest joints in app axes (x right, y up, z toward the camera), metres."""
import json, math, os
J = []
def j(n, parent, *p): J.append([n, parent, [round(v, 4) for v in p]])
j('hips', None, 0, .88, 0); j('spine', 'hips', 0, 1.02, 0); j('chest', 'spine', 0, 1.16, 0)
j('neck', 'chest', 0, 1.36, -.01); j('head', 'neck', 0, 1.43, 0)
c, s = math.cos(math.radians(40)), math.sin(math.radians(40))
for side, g in (('L', 1), ('R', -1)):
    at = lambda d, z=0, up=0: (g * (.185 + c * d + s * up), 1.30 - s * d + c * up, z)
    j('arm.' + side, 'chest', *at(0)); j('fore.' + side, 'arm.' + side, *at(.25)); j('hand.' + side, 'fore.' + side, *at(.49))
    for f, z, a, b in (('index', .036, .585, .627), ('middle', .012, .59, .635), ('ring', -.012, .585, .627), ('pinky', -.035, .575, .61)):
        j(f'{f}1.{side}', 'hand.' + side, *at(a, z)); j(f'{f}2.{side}', f'{f}1.{side}', *at(b, z))
    j('thumb1.' + side, 'hand.' + side, *at(.52, .045)); j('thumb2.' + side, 'thumb1.' + side, *at(.555, .078))
    j('thigh.' + side, 'hips', g * .095, .85, 0); j('shin.' + side, 'thigh.' + side, g * .10, .48, .01); j('foot.' + side, 'shin.' + side, g * .10, .10, 0)
j('cape1', 'chest', 0, 1.30, -.13); j('cape2', 'cape1', 0, .98, -.17); j('cape3', 'cape2', 0, .66, -.20)
p = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'character_mesh', 'skeleton.json')
json.dump(J, open(p, 'w'), indent=0); print(len(J), 'joints')
