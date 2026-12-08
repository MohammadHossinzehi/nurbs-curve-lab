"""Minimal SVG path parsing and writing.

``parse_path`` understands M/m, L/l, H/h, V/v, C/c, S/s, Q/q, T/t and Z/z,
which covers what most editors emit apart from elliptical arcs.  Each
segment becomes a Bezier control polygon (lines are degree 1), so the rest of
the library can measure, flatten and intersect real world paths.
"""

import re

_TOKEN = re.compile(r"[MmLlHhVvCcSsQqTtZzAa]|[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")
_ARGS = {"M": 2, "L": 2, "H": 1, "V": 1, "C": 6, "S": 4, "Q": 4, "T": 2, "Z": 0}


def parse_path(d):
    """Parse an SVG path string into subpaths: [[segment, ...], ...]."""
    tokens = _TOKEN.findall(d)
    i = 0
    subpaths, cur = [], []
    pos = start = (0.0, 0.0)
    prev_cmd, prev_ctrl = None, None
    cmd = None
    while i < len(tokens):
        tok = tokens[i]
        if tok.isalpha():
            cmd = tok
            i += 1
            if cmd in "Aa":
                raise ValueError("elliptical arcs (A) are not supported")
            if cmd in "Zz":
                if pos != start:
                    cur.append([pos, start])
                if cur:
                    subpaths.append(cur)
                cur = []
                pos = start
                prev_cmd, prev_ctrl = "Z", None
                continue
        elif cmd is None:
            raise ValueError("path must start with a command")
        up = cmd.upper()
        rel = cmd.islower()
        n = _ARGS[up]
        if i + n > len(tokens) or any(t.isalpha() for t in tokens[i:i + n]):
            raise ValueError(f"not enough arguments for {cmd}")
        args = [float(t) for t in tokens[i:i + n]]
        i += n
        ox, oy = pos if rel else (0.0, 0.0)

        def P(x, y):
            return (ox + x, oy + y)

        if up == "M":
            if cur:
                subpaths.append(cur)
                cur = []
            pos = start = P(*args)
            cmd = "l" if rel else "L"   # implicit lineto for following pairs
            prev_cmd, prev_ctrl = "M", None
            continue
        if up == "L":
            seg = [pos, P(*args)]
        elif up == "H":
            seg = [pos, (args[0] + (pos[0] if rel else 0.0), pos[1])]
        elif up == "V":
            seg = [pos, (pos[0], args[0] + (pos[1] if rel else 0.0))]
        elif up == "C":
            seg = [pos, P(args[0], args[1]), P(args[2], args[3]), P(args[4], args[5])]
        elif up == "S":
            c1 = _reflect(pos, prev_ctrl) if prev_cmd in ("C", "S") else pos
            seg = [pos, c1, P(args[0], args[1]), P(args[2], args[3])]
        elif up == "Q":
            seg = [pos, P(args[0], args[1]), P(args[2], args[3])]
        else:  # T
            c1 = _reflect(pos, prev_ctrl) if prev_cmd in ("Q", "T") else pos
            seg = [pos, c1, P(args[0], args[1])]
        cur.append(seg)
        pos = seg[-1]
        prev_cmd = up if up in "CSQT" else "L"
        prev_ctrl = seg[-2] if up in "CSQT" else None
    if cur:
        subpaths.append(cur)
    return subpaths


def _reflect(p, c):
    return (2 * p[0] - c[0], 2 * p[1] - c[1])


def _fmt(x):
    s = f"{x:.4f}".rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


def to_path(segments, close=False):
    """Write Bezier segments (degree 1, 2 or 3) as an SVG path string."""
    if not segments:
        return ""
    parts = [f"M{_fmt(segments[0][0][0])} {_fmt(segments[0][0][1])}"]
    for seg in segments:
        pts = " ".join(f"{_fmt(p[0])} {_fmt(p[1])}" for p in seg[1:])
        letter = {2: "L", 3: "Q", 4: "C"}.get(len(seg))
        if letter is None:
            raise ValueError("SVG only supports Bezier degrees 1 to 3; elevate or flatten first")
        parts.append(f"{letter}{pts}")
    if close:
        parts.append("Z")
    return " ".join(parts)


def polyline_path(points):
    return "M" + " L".join(f"{_fmt(p[0])} {_fmt(p[1])}" for p in points)
