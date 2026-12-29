"""Original schematic kitchen illustration for rule demonstrations, never training data."""

from __future__ import annotations

import math

import numpy as np


def render_kitchen(width: int, height: int, *, flame: bool, person: bool, pot: bool, seconds: float, seq: int):
    """Render a perspective illustration and exact scripted object bounds."""
    import cv2

    w, h = width, height
    canvas = np.full((h, w, 3), (224, 230, 232), dtype=np.uint8)

    def pt(x, y):
        return int(x * w), int(y * h)

    def rect(x1, y1, x2, y2, colour, line=-1):
        cv2.rectangle(canvas, pt(x1, y1), pt(x2, y2), colour, line, cv2.LINE_AA)

    def poly(points, colour):
        cv2.fillPoly(canvas, [np.array([pt(*p) for p in points], dtype=np.int32)], colour, cv2.LINE_AA)

    def ellipse(x, y, rx, ry, colour, line=-1):
        cv2.ellipse(canvas, pt(x, y), (max(1, int(rx * w)), max(1, int(ry * h))), 0, 0, 360, colour, line, cv2.LINE_AA)

    def stroke(points, colour, thickness):
        cv2.polylines(canvas, [np.array([pt(*p) for p in points], dtype=np.int32)], False, colour, max(1, int(thickness * w)), cv2.LINE_AA)

    # Tiled backsplash, cupboards and a cooker hood establish a fixed viewpoint.
    rect(0, .04, 1, .58, (216, 224, 226))
    for y in (.21, .32, .43, .54):
        stroke([(0, y), (1, y)], (196, 207, 211), .0015)
    for row, y in enumerate((.21, .32, .43)):
        for x in np.arange(.04 + (row % 2) * .13, 1, .25):
            stroke([(float(x), y), (float(x), y + .11)], (196, 207, 211), .0015)
    rect(.07, .06, .31, .26, (172, 187, 193))
    rect(.08, .07, .30, .25, (190, 202, 207))
    stroke([(.27, .13), (.27, .19)], (89, 110, 121), .004)
    rect(.63, .06, .92, .26, (172, 187, 193))
    rect(.64, .07, .91, .25, (190, 202, 207))
    stroke([(.68, .13), (.68, .19)], (89, 110, 121), .004)
    rect(.46, .04, .57, .23, (143, 159, 167))
    poly([(.40, .23), (.63, .23), (.69, .30), (.34, .30)], (156, 174, 183))
    rect(.34, .30, .69, .32, (94, 115, 127))
    # Counter, cabinet faces and floor use consistent shallow perspective.
    rect(0, .78, 1, 1, (173, 188, 195))
    poly([(.04, .55), (.93, .55), (1, .81), (0, .81)], (93, 111, 120))
    poly([(.04, .54), (.93, .54), (1, .77), (0, .77)], (193, 203, 205))
    rect(0, .81, 1, .97, (65, 89, 103))
    for x1, x2 in ((.03, .29), (.32, .65), (.68, .97)):
        rect(x1, .83, x2, .95, (77, 103, 117))
        stroke([(x1 + .05, .85), (x2 - .05, .85)], (173, 189, 197), .003)
    # Glass hob and an unlit second burner.
    poly([(.31, .59), (.83, .59), (.93, .78), (.23, .78)], (31, 44, 53))
    ellipse(.75, .68, .074, .028, (88, 104, 112), 2)
    ellipse(.75, .68, .037, .012, (11, 22, 29))
    stroke([(.67, .68), (.83, .68)], (134, 149, 154), .006)
    stroke([(.75, .643), (.75, .717)], (134, 149, 154), .006)
    cx, cy = .50, .745
    ellipse(cx, cy, .112, .037, (81, 100, 113))
    ellipse(cx, cy, .076, .023, (24, 36, 47))
    flame_box = None
    if flame:
        # Blue gas tongues remain a labelled illustration, never a detector output.
        for i in range(18):
            angle = i * math.tau / 18
            x = cx + math.cos(angle) * .087
            y = cy + math.sin(angle) * .026
            rise = .017 + .012 * (1 + math.sin(seq * .5 + i)) / 2
            poly([(x - .008, y), (x, y - rise), (x + .007, y)], (244, 142, 48))
            poly([(x - .003, y), (x, y - rise * .7), (x + .004, y)], (255, 230, 157))
        flame_box = tuple(float(v) for v in (*pt(.395, .682), *pt(.605, .775)))
    pot_box = None
    if pot:
        ellipse(cx, .709, .102, .025, (15, 24, 31))
        rect(.414, .627, .586, .709, (118, 139, 150))
        ellipse(cx, .709, .086, .022, (118, 139, 150))
        ellipse(cx, .628, .086, .022, (190, 204, 210))
        ellipse(cx, .628, .072, .015, (52, 71, 82))
        stroke([(.414, .65), (.386, .65), (.38, .68), (.414, .68)], (50, 68, 80), .009)
        stroke([(.586, .65), (.614, .65), (.62, .68), (.586, .68)], (50, 68, 80), .009)
        stroke([(.43, .65), (.43, .69)], (192, 205, 211), .003)
        pot_box = tuple(float(v) for v in (*pt(.375, .60), *pt(.625, .735)))
    # Standing cook with articulated arms and legs, separate from the hotplate.
    person_boxes = []
    if person:
        x = .23 + .012 * math.sin(seconds * .4)
        ellipse(x, .965, .095, .014, (118, 137, 147))
        stroke([(x - .035, .77), (x - .045, .94)], (38, 53, 65), .032)
        stroke([(x + .035, .77), (x + .055, .94)], (38, 53, 65), .032)
        ellipse(x - .052, .95, .031, .012, (27, 39, 48))
        ellipse(x + .06, .95, .031, .012, (27, 39, 48))
        poly([(x - .065, .45), (x + .065, .45), (x + .075, .77), (x - .08, .77)], (185, 197, 203))
        stroke([(x - .05, .48), (x - .10, .61), (x - .06, .70)], (176, 191, 200), .028)
        stroke([(x + .055, .48), (x + .12, .57), (x + .145, .66)], (176, 191, 200), .028)
        ellipse(x + .145, .66, .012, .016, (148, 177, 198))
        ellipse(x - .06, .70, .012, .016, (148, 177, 198))
        poly([(x - .037, .47), (x + .037, .47), (x + .06, .79), (x - .065, .79)], (83, 116, 125))
        rect(x - .028, .63, x + .029, .68, (102, 137, 145))
        rect(x - .018, .40, x + .018, .46, (148, 177, 198))
        ellipse(x, .36, .041, .065, (156, 186, 207))
        ellipse(x, .323, .041, .032, (43, 59, 70))
        stroke([(x - .018, .36), (x - .008, .36)], (54, 70, 79), .002)
        stroke([(x + .012, .36), (x + .023, .36)], (54, 70, 79), .002)
        person_boxes.append(tuple(float(v) for v in (*pt(x - .12, .29), *pt(x + .16, .97))))
    cv2.putText(canvas, "SCRIPTED KITCHEN / NOT MODEL INFERENCE", pt(.04, .115), cv2.FONT_HERSHEY_SIMPLEX, max(.3, w / 1800), (53, 77, 91), 1, cv2.LINE_AA)
    # A mild scripted lighting change keeps the illustration visibly live even
    # during an empty segment. Repeating the exact same frame is still a fault.
    illumination = 3 * math.sin(seq * .55)
    noise = np.random.default_rng(1000 + seq).integers(-3, 4, size=(h, w, 1), dtype=np.int16)
    canvas = np.clip(canvas.astype(np.int16) + noise + illumination, 0, 255).astype(np.uint8)
    return canvas, flame_box, pot_box, person_boxes
