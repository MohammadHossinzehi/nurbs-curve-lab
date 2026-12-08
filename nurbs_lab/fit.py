"""Fit a piecewise cubic Bezier curve to digitized points.

This is Philip J. Schneider's algorithm ("An Algorithm for Automatically
Fitting Digitized Curves", Graphics Gems, 1990), the method behind many
"smooth this pen stroke" and "trace this outline" features:

1. parameterize the points by chord length,
2. solve a 2x2 least squares problem for the two inner control point
   distances along fixed end tangents,
3. improve the parameters with a few Newton steps (reprojecting each
   point onto the curve) and refit, for as long as that keeps helping,
4. otherwise split at the worst point and recurse, with a shared tangent at
   the split so the result is G1 continuous.
"""

from . import bezier as bz


def _normalize(v):
    L = bz.norm(v)
    if L == 0:
        return v
    return tuple(x / L for x in v)


def _end_tangent(p0, p1, p2=None):
    """Unit tangent at p0 pointing towards p1.

    With a third point we differentiate the quadratic through p0, p1, p2
    (chord length parameters), which is second order accurate; the plain
    difference p1 - p0 is only first order and caps how well a single cubic
    can match points that really do come from one cubic.
    """
    if p2 is None:
        return _normalize(bz.sub(p1, p0))
    t1 = bz.dist(p0, p1)
    t2 = t1 + bz.dist(p1, p2)
    if t1 == 0 or t2 == t1:
        return _normalize(bz.sub(p1, p0))
    c0 = -(t1 + t2) / (t1 * t2)
    c1 = t2 / (t1 * (t2 - t1))
    c2 = -t1 / (t2 * (t2 - t1))
    d = tuple(c0 * a + c1 * b + c2 * c for a, b, c in zip(p0, p1, p2))
    if bz.dot(d, bz.sub(p1, p0)) <= 0:
        return _normalize(bz.sub(p1, p0))
    return _normalize(d)


def _chord_params(pts):
    u = [0.0]
    for i in range(1, len(pts)):
        u.append(u[-1] + bz.dist(pts[i], pts[i - 1]))
    total = u[-1]
    return [x / total for x in u] if total > 0 else [i / (len(pts) - 1) for i in range(len(pts))]


def _generate(pts, u, t1, t2):
    first, last = pts[0], pts[-1]
    C00 = C01 = C11 = X0 = X1 = 0.0
    for p, t in zip(pts, u):
        b0, b1, b2, b3 = ((1 - t) ** 3, 3 * t * (1 - t) ** 2, 3 * t * t * (1 - t), t ** 3)
        A1 = bz.scale(t1, b1)
        A2 = bz.scale(t2, b2)
        C00 += bz.dot(A1, A1)
        C01 += bz.dot(A1, A2)
        C11 += bz.dot(A2, A2)
        base = bz.add(bz.scale(first, b0 + b1), bz.scale(last, b2 + b3))
        tmp = bz.sub(p, base)
        X0 += bz.dot(A1, tmp)
        X1 += bz.dot(A2, tmp)
    det = C00 * C11 - C01 * C01
    seg = bz.dist(first, last)
    eps = 1e-6 * seg
    if abs(det) > 1e-12:
        al = (X0 * C11 - X1 * C01) / det
        ar = (C00 * X1 - C01 * X0) / det
    else:
        al = ar = 0.0
    if al < eps or ar < eps:
        # degenerate least squares: fall back to Wu/Barsky heuristic
        al = ar = seg / 3.0
    return [first, bz.add(first, bz.scale(t1, al)), bz.add(last, bz.scale(t2, ar)), last]


def _max_error(pts, bez, u):
    worst, idx = 0.0, len(pts) // 2
    for i in range(1, len(pts) - 1):
        d = bz.dist(bz.de_casteljau(bez, u[i]), pts[i])
        if d > worst:
            worst, idx = d, i
    return worst, idx


def _newton_reparam(bez, pts, u):
    d1 = bz.derivative(bez)
    d2 = bz.derivative(d1)
    out = []
    for p, t in zip(pts, u):
        q = bz.sub(bz.de_casteljau(bez, t), p)
        q1 = bz.de_casteljau(d1, t)
        q2 = bz.de_casteljau(d2, t)
        num = bz.dot(q, q1)
        den = bz.dot(q1, q1) + bz.dot(q, q2)
        nt = t - num / den if den != 0 else t
        out.append(min(1.0, max(0.0, nt)))
    return out


def fit_curve(points, max_error, max_iterations=20):
    """Fit points with G1 cubic Beziers so every point is within max_error.

    Returns a list of cubic control polygons [[p0, p1, p2, p3], ...].
    """
    pts = []
    for p in points:
        p = tuple(float(x) for x in p)
        if not pts or bz.dist(p, pts[-1]) > 0:
            pts.append(p)
    if len(pts) < 2:
        raise ValueError("need at least two distinct points")
    if max_error <= 0:
        raise ValueError("max_error must be positive")
    third = len(pts) >= 3
    t1 = _end_tangent(pts[0], pts[1], pts[2] if third else None)
    t2 = _end_tangent(pts[-1], pts[-2], pts[-3] if third else None)
    out = []
    _fit_cubic(pts, t1, t2, max_error, max_iterations, out)
    return out


def _fit_cubic(pts, t1, t2, err, iters, out):
    if len(pts) == 2:
        d = bz.dist(pts[0], pts[1]) / 3.0
        out.append([pts[0], bz.add(pts[0], bz.scale(t1, d)), bz.add(pts[1], bz.scale(t2, d)), pts[1]])
        return
    u = _chord_params(pts)
    bez = _generate(pts, u, t1, t2)
    e, split = _max_error(pts, bez, u)
    if e <= err:
        out.append(bez)
        return
    # Newton reparameterization: Schneider only tries it when the first fit is
    # already close (error < 4*tol).  Trying it unconditionally, and stopping
    # as soon as it stops helping, costs little and often saves a split.
    for _ in range(iters):
        u2 = _newton_reparam(bez, pts, u)
        bez2 = _generate(pts, u2, t1, t2)
        e2, split2 = _max_error(pts, bez2, u2)
        if e2 >= e:
            break
        u, bez, e, split = u2, bez2, e2, split2
        if e <= err:
            out.append(bez)
            return
    split = min(max(split, 1), len(pts) - 2)
    tc = _normalize(bz.sub(pts[split - 1], pts[split + 1]))
    if bz.norm(tc) == 0:
        tc = _normalize(bz.sub(pts[split - 1], pts[split]))
    _fit_cubic(pts[:split + 1], t1, tc, err, iters, out)
    _fit_cubic(pts[split:], tuple(-x for x in tc), t2, err, iters, out)


def fit_error(points, beziers, samples=64):
    """Largest distance from any input point to the fitted curve (uses exact
    closest point queries, so it is a true Hausdorff style check)."""
    worst = 0.0
    for p in points:
        p = tuple(float(x) for x in p)
        best = min(bz.closest_point(b, p)[2] for b in beziers)
        worst = max(worst, best)
    return worst


def to_nurbs(beziers):
    """Join fitted cubic pieces into one clamped cubic NURBS (chord length knots)."""
    from .bspline import NURBSCurve
    lengths = [max(bz.dist(b[0], b[3]), 1e-12) for b in beziers]
    total = sum(lengths)
    pieces, u = [], 0.0
    for b, L in zip(beziers, lengths):
        u1 = u + L / total
        pieces.append((u, u1, [tuple(p) + (1.0,) for p in b]))
        u = u1
    u0, _, last = pieces[-1]
    pieces[-1] = (u0, 1.0, last)
    return NURBSCurve.from_bezier_pieces(3, pieces)
