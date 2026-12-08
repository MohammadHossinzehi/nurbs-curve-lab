"""Command line interface: python -m nurbs_lab <command> ..."""

import argparse
import csv
import math
import random
import sys

from . import bezier as bz
from . import svg
from .bspline import NURBSCurve
from .fit import fit_curve, fit_error
from .intersect import bezier_bezier, nurbs_nurbs
from .measure import bezier_length


def _segments(d):
    return [seg for sub in svg.parse_path(d) for seg in sub]


def cmd_length(args):
    segs = _segments(args.path)
    total = sum(bezier_length(s) for s in segs)
    print(f"segments: {len(segs)}")
    print(f"length:   {total:.10g}")


def cmd_bbox(args):
    segs = _segments(args.path)
    boxes = [bz.tight_bbox(s) for s in segs]
    lo = (min(b[0][0] for b in boxes), min(b[0][1] for b in boxes))
    hi = (max(b[1][0] for b in boxes), max(b[1][1] for b in boxes))
    print(f"min: {lo[0]:.10g} {lo[1]:.10g}")
    print(f"max: {hi[0]:.10g} {hi[1]:.10g}")


def cmd_intersect(args):
    a, b = _segments(args.path_a), _segments(args.path_b)
    found = []
    for i, sa in enumerate(a):
        for j, sb in enumerate(b):
            for s, t, p in bezier_bezier(sa, sb):
                if any(bz.dist(p, q) < 1e-7 for q in found):
                    continue
                found.append(p)
                print(f"A[{i}] t={s:.12f}  B[{j}] t={t:.12f}  at ({p[0]:.10g}, {p[1]:.10g})")
    if not found:
        print("no intersections")


def cmd_fit(args):
    with open(args.csv, newline="") as fh:
        pts = [(float(r[0]), float(r[1])) for r in csv.reader(fh) if r and not r[0].startswith("#")]
    beziers = fit_curve(pts, args.error)
    print(svg.to_path(beziers))
    print(f"# {len(pts)} points fitted with {len(beziers)} cubic segments, "
          f"max deviation {fit_error(pts, beziers):.4g}", file=sys.stderr)


def cmd_flatten(args):
    out = []
    for seg in _segments(args.path):
        pts = bz.flatten(seg, args.tol)
        out.extend(pts if not out else pts[1:])
    print(svg.polyline_path(out))
    print(f"# {len(out)} points", file=sys.stderr)


def build_demo_svg(seed=7):
    """A self contained SVG showing the main features side by side."""
    rnd = random.Random(seed)
    W, H = 900, 420
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
             f'viewBox="0 0 {W} {H}" font-family="sans-serif" font-size="13">',
             '<rect width="100%" height="100%" fill="#fbfbfd"/>']

    # 1. exact NURBS circle and line intersections
    circ = NURBSCurve.circle((150, 210), 110)
    poly = [tuple(round(x, 1) for x in circ.point(i / 120)) for i in range(121)]
    parts.append(f'<path d="{svg.polyline_path(poly)}" fill="none" stroke="#3558d4" stroke-width="2"/>')
    parts.append(f'<path d="{svg.polyline_path(circ.ctrl)}" fill="none" stroke="#aab" stroke-dasharray="4 3"/>')
    for c in circ.ctrl:
        parts.append(f'<circle cx="{c[0]:.1f}" cy="{c[1]:.1f}" r="3" fill="#aab"/>')
    line = NURBSCurve.from_bezier([(20, 330), (300, 110)])
    parts.append('<line x1="20" y1="330" x2="300" y2="110" stroke="#e0533d" stroke-width="1.5"/>')
    for _, _, p in nurbs_nurbs(circ, line):
        parts.append(f'<circle cx="{p[0]:.1f}" cy="{p[1]:.1f}" r="5" fill="none" stroke="#e0533d" stroke-width="2"/>')
    parts.append('<text x="150" y="395" text-anchor="middle">exact NURBS circle + intersections</text>')

    # 2. curve fitting to a noisy spiral
    pts = []
    for i in range(160):
        th = i / 159 * 3.2 * math.pi
        r = 15 + 9 * th
        pts.append((450 + r * math.cos(th) + rnd.uniform(-1.2, 1.2),
                    210 + r * math.sin(th) + rnd.uniform(-1.2, 1.2)))
    beziers = fit_curve(pts, 2.5)
    for p in pts:
        parts.append(f'<circle cx="{p[0]:.1f}" cy="{p[1]:.1f}" r="1.6" fill="#999"/>')
    parts.append(f'<path d="{svg.to_path(beziers)}" fill="none" stroke="#1a9c6b" stroke-width="2"/>')
    for b in beziers:
        parts.append(f'<circle cx="{b[0][0]:.1f}" cy="{b[0][1]:.1f}" r="3.5" fill="#1a9c6b"/>')
    parts.append(f'<text x="450" y="395" text-anchor="middle">{len(pts)} noisy points fitted '
                 f'with {len(beziers)} cubics</text>')

    # 3. two cubics crossing many times, found by Bezier clipping
    A = [(625, 210), (725, -20), (805, 440), (880, 210)]
    B = [(625, 150), (765, 440), (775, -20), (880, 270)]
    for c, col in ((A, "#7d3cc8"), (B, "#d48a1c")):
        parts.append(f'<path d="{svg.to_path([c])}" fill="none" stroke="{col}" stroke-width="2"/>')
    for _, _, p in bezier_bezier(A, B):
        parts.append(f'<circle cx="{p[0]:.1f}" cy="{p[1]:.1f}" r="5" fill="none" stroke="#222" stroke-width="2"/>')
    parts.append('<text x="760" y="395" text-anchor="middle">Bezier clipping intersections</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def cmd_demo(args):
    with open(args.out, "w") as fh:
        fh.write(build_demo_svg())
    print(f"wrote {args.out}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="nurbs_lab", description="Bezier and NURBS curve tools")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("length", help="arc length of an SVG path")
    p.add_argument("path")
    p.set_defaults(fn=cmd_length)
    p = sub.add_parser("bbox", help="tight bounding box of an SVG path")
    p.add_argument("path")
    p.set_defaults(fn=cmd_bbox)
    p = sub.add_parser("intersect", help="intersections of two SVG paths")
    p.add_argument("path_a")
    p.add_argument("path_b")
    p.set_defaults(fn=cmd_intersect)
    p = sub.add_parser("fit", help="fit cubic Beziers to x,y points in a CSV file")
    p.add_argument("csv")
    p.add_argument("--error", type=float, default=1.0)
    p.set_defaults(fn=cmd_fit)
    p = sub.add_parser("flatten", help="adaptive polyline for an SVG path")
    p.add_argument("path")
    p.add_argument("--tol", type=float, default=0.25)
    p.set_defaults(fn=cmd_flatten)
    p = sub.add_parser("demo", help="write a demo SVG")
    p.add_argument("out", nargs="?", default="demo.svg")
    p.set_defaults(fn=cmd_demo)
    args = ap.parse_args(argv)
    try:
        args.fn(args)
    except (ValueError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    return 0
