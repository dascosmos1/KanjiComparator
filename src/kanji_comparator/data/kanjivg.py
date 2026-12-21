"""
KanjiVG SVG -> list of strokes (polylines), in stroke order.

KanjiVG files use a 109x109 viewBox and one <path> per stroke; the stroke
numbers live in <text> elements, so every <path> in the file is a stroke.
Path data uses M/m, C/c, S/s and occasionally L/l; the parser below also
handles H/V/Q/T/Z for safety.
"""
import re
import xml.etree.ElementTree as ET

import numpy as np

VIEWBOX = 109.0
_TOKEN = re.compile(r'[MmLlHhVvCcSsQqTtZzAa]|[-+]?(?:\d*\.\d+|\d+\.?)(?:[eE][-+]?\d+)?')
_ARGS = {'M': 2, 'L': 2, 'H': 1, 'V': 1, 'C': 6, 'S': 4, 'Q': 4, 'T': 2, 'Z': 0, 'A': 7}


def _bezier(points, n):
    t = np.linspace(0.0, 1.0, n)[:, None]
    if len(points) == 3:
        p0, p1, p2 = points
        return (1 - t) ** 2 * p0 + 2 * (1 - t) * t * p1 + t ** 2 * p2
    p0, p1, p2, p3 = points
    return ((1 - t) ** 3 * p0 + 3 * (1 - t) ** 2 * t * p1
            + 3 * (1 - t) * t ** 2 * p2 + t ** 3 * p3)


def parse_path(d, samples_per_curve=16):
    """SVG path data -> (N, 2) float array of points along the path."""
    tokens = _TOKEN.findall(d)
    pts = []
    cur = np.zeros(2)
    start = np.zeros(2)
    last_ctrl = None          # reflection point for S / T
    cmd = None
    i = 0
    while i < len(tokens):
        if tokens[i].isalpha():
            cmd = tokens[i]
            i += 1
            if cmd in 'Zz':
                pts.append(start.copy())
                cur = start.copy()
                last_ctrl = None
                continue
        if cmd is None:
            raise ValueError(f'path data does not start with a command: {d[:40]}')
        up = cmd.upper()
        if up == 'A':
            raise ValueError('arc commands are not supported')
        n = _ARGS[up]
        args = [float(x) for x in tokens[i:i + n]]
        if len(args) < n:
            break
        i += n
        rel = cmd.islower()

        if up in 'ML':
            p = np.array(args) + (cur if rel else 0)
            if up == 'M':
                start = p.copy()
                cmd = 'l' if rel else 'L'      # implicit lineto after moveto
            pts.append(p)
            cur, last_ctrl = p, None
        elif up == 'H':
            cur = np.array([args[0] + (cur[0] if rel else 0), cur[1]])
            pts.append(cur.copy()); last_ctrl = None
        elif up == 'V':
            cur = np.array([cur[0], args[0] + (cur[1] if rel else 0)])
            pts.append(cur.copy()); last_ctrl = None
        elif up == 'C':
            c1, c2, p = (np.array(args[k:k + 2]) + (cur if rel else 0) for k in (0, 2, 4))
            pts.extend(_bezier([cur, c1, c2, p], samples_per_curve)[1:])
            cur, last_ctrl = p, c2
        elif up == 'S':
            c1 = 2 * cur - last_ctrl if last_ctrl is not None else cur
            c2, p = (np.array(args[k:k + 2]) + (cur if rel else 0) for k in (0, 2))
            pts.extend(_bezier([cur, c1, c2, p], samples_per_curve)[1:])
            cur, last_ctrl = p, c2
        elif up == 'Q':
            c1, p = (np.array(args[k:k + 2]) + (cur if rel else 0) for k in (0, 2))
            pts.extend(_bezier([cur, c1, p], samples_per_curve)[1:])
            cur, last_ctrl = p, c1
        elif up == 'T':
            c1 = 2 * cur - last_ctrl if last_ctrl is not None else cur
            p = np.array(args) + (cur if rel else 0)
            pts.extend(_bezier([cur, c1, p], samples_per_curve)[1:])
            cur, last_ctrl = p, c1
    return np.array(pts, dtype=np.float64)


def load_strokes(svg_path):
    """Return the strokes of a KanjiVG file as a list of (N, 2) arrays (109x109 space)."""
    root = ET.parse(svg_path).getroot()
    strokes = []
    for el in root.iter():
        if el.tag.rsplit('}', 1)[-1] == 'path' and el.get('d'):
            pts = parse_path(el.get('d'))
            if len(pts) >= 2:
                strokes.append(pts)
    return strokes
