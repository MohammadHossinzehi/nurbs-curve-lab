"""Curve intersection in the plane.

* ``line_bezier``      exact algebraic approach: project the curve on the line
                       normal and find the roots of a Bernstein polynomial.
* ``bezier_bezier``    Bezier clipping with fat lines (Sederberg & Nishita
                       1990), falling back to subdivision when clipping
                       stalls, followed by Newton polishing.
* ``nurbs_nurbs``      decomposes both curves into rational Bezier pieces,
                       culls pieces with disjoint boxes, and intersects the
                       rest.  Rational pieces are handled by the same clipper
                       because a rational Bezier also lies in the convex hull
                       of its control points (for positive weights).
"""

from . import bezier as bz


def _cross(a, b):
    return a[0] * b[1] - a[1] * b[0]


def line_bezier(p0, p1, ctrl, weights=None, segment_only=True):
    """Intersections of the line p0->p1 with a 2D (rational) Bezier curve.

    Signed distance to the line, multiplied by the weight function, is a
    Bernstein polynomial whose coefficients are the weighted signed
    distances of the control points.  Returns [(t_curve, s_line, point)].
    """
    d = bz.sub(p1, p0)
    L = bz.norm(d)
    if L == 0:
        raise ValueError("degenerate line")
    if weights is None:
        weights = [1.0] * len(ctrl)
    coeffs = [w * _cross(d, bz.sub(c, p0)) / L for c, w in zip(ctrl, weights)]
    if all(abs(c) < 1e-300 for c in coeffs):
        return []          # curve lies on the line: infinitely many intersections
    out = []
    for t in bz.bernstein_roots(coeffs):
        pt = bz.rational_eval(ctrl, weights, t)
        s = bz.dot(bz.sub(pt, p0), d) / (L * L)
        if not segment_only or -1e-12 <= s <= 1 + 1e-12:
            out.append((t, s, pt))
    return out


# ----------------------------------------------------------------------------
# Bezier clipping
# ----------------------------------------------------------------------------

def _boxes_overlap(a, b, eps):
    (alo, ahi), (blo, bhi) = a, b
    return all(alo[d] <= bhi[d] + eps and blo[d] <= ahi[d] + eps for d in range(2))


def _fat_line(ctrl, pad=0.0):
    """Unit normal n and offset c so that n.x + c is the signed distance to the
    base line; plus the [dmin, dmax] band enclosing the control polygon.

    The band is widened by ``pad`` so that roundoff cannot clip away an
    intersection that sits exactly on a zero width band (a straight line, or
    a hit at a curve endpoint)."""
    a = ctrl[0]
    far = max(ctrl, key=lambda q: bz.dist(q, a))
    b = ctrl[-1] if bz.dist(ctrl[-1], a) > 1e-14 else far
    d = bz.sub(b, a)
    L = bz.norm(d)
    if L < 1e-300:
        return None
    n = (-d[1] / L, d[0] / L)
    c = -bz.dot(n, a)
    ds = [bz.dot(n, q) + c for q in ctrl]
    return n, c, min(0.0, min(ds)) - pad, max(0.0, max(ds)) + pad


def _nonneg_range(vals):
    """t-extent of the convex hull of (i/m, v_i) above or on the axis."""
    m = len(vals) - 1
    pts = [(i / m, v) for i, v in enumerate(vals)]
    lo, hi = float("inf"), float("-inf")
    for t, v in pts:
        if v >= 0:
            lo, hi = min(lo, t), max(hi, t)
    for i in range(len(pts)):
        for j in range(i + 1, len(pts)):
            (t1, v1), (t2, v2) = pts[i], pts[j]
            if (v1 < 0) != (v2 < 0):
                t = t1 + (t2 - t1) * (-v1) / (v2 - v1)
                lo, hi = min(lo, t), max(hi, t)
    return (lo, hi) if lo <= hi else None


def _clip_range(fat, hctrl):
    """Parameter interval of a (rational) Bezier that can lie inside a fat line.

    With e_i the signed distance of control point i to the base line, the
    curve's distance is sum(w_i e_i B_i) / sum(w_i B_i).  Since the
    denominator is positive, "distance >= dmin" holds exactly where the
    Bernstein polynomial with coefficients w_i (e_i - dmin) is >= 0, and
    that polynomial's graph lives in the convex hull of its control points
    (i/m, w_i (e_i - dmin)).  Same for dmax.  Checking every pair of
    control points covers all hull edges.
    """
    n, c, dmin, dmax = fat
    ws = [q[-1] for q in hctrl]
    es = [bz.dot(n, bz.from_homogeneous(q)) + c for q in hctrl]
    r1 = _nonneg_range([w * (e - dmin) for w, e in zip(ws, es)])
    r2 = _nonneg_range([w * (dmax - e) for w, e in zip(ws, es)])
    if r1 is None or r2 is None:
        return None
    lo, hi = max(r1[0], r2[0]), min(r1[1], r2[1])
    if lo > hi:
        return None
    return max(0.0, lo), min(1.0, hi)


def _newton_polish(P, wP, Q, wQ, s, t, iters=8):
    """Refine an intersection P(s) = Q(t) with Newton's method (2x2 system)."""
    def ev(ctrl, w, u):
        pw = bz.to_homogeneous(ctrl, w)
        A = bz.de_casteljau(pw, u)
        dA = bz.de_casteljau(bz.derivative(pw), u) if len(pw) > 1 else (0.0,) * 3
        x = (A[0] / A[2], A[1] / A[2])
        dx = ((dA[0] - dA[2] * x[0]) / A[2], (dA[1] - dA[2] * x[1]) / A[2])
        return x, dx

    for _ in range(iters):
        p, dp = ev(P, wP, s)
        q, dq = ev(Q, wQ, t)
        f = bz.sub(p, q)
        det = -dp[0] * dq[1] + dp[1] * dq[0]
        if abs(det) < 1e-14:
            break
        ds = (-f[0] * -dq[1] + f[1] * -dq[0]) / det
        dt = (dp[0] * -f[1] - dp[1] * -f[0]) / det
        ns, nt = s + ds, t + dt
        if not (-1e-9 <= ns <= 1 + 1e-9 and -1e-9 <= nt <= 1 + 1e-9):
            break
        s, t = min(1.0, max(0.0, ns)), min(1.0, max(0.0, nt))
        if abs(ds) + abs(dt) < 1e-16:
            break
    return s, t


def bezier_bezier(P, Q, wP=None, wQ=None, tol=1e-10, max_steps=50000):
    """All intersections of two 2D (rational) Bezier curves.

    Returns a sorted list of (s, t, point) with P(s) = Q(t).  Coincident
    (overlapping) curves have infinitely many intersections; in that case the
    step budget runs out and a dense sample of the overlap is returned.
    """
    P = [tuple(float(x) for x in p) for p in P]
    Q = [tuple(float(x) for x in q) for q in Q]
    wP = [float(w) for w in (wP or [1.0] * len(P))]
    wQ = [float(w) for w in (wQ or [1.0] * len(Q))]
    hP, hQ = bz.to_homogeneous(P, wP), bz.to_homogeneous(Q, wQ)

    def cart(h):
        return [bz.from_homogeneous(x) for x in h]

    scale = max(1.0, max(abs(x) for c in (P + Q) for x in c))
    eps = 1e-12 * scale
    hits = []
    stack = [(hP, 0.0, 1.0, hQ, 0.0, 1.0)]
    steps = 0
    while stack and steps < max_steps:
        steps += 1
        a, a0, a1, b, b0, b1 = stack.pop()
        ca, cb = cart(a), cart(b)
        if not _boxes_overlap(bz.control_bbox(ca), bz.control_bbox(cb), eps):
            continue
        if a1 - a0 < tol and b1 - b0 < tol:
            hits.append((0.5 * (a0 + a1), 0.5 * (b0 + b1)))
            continue
        # clip b against a's fat line, then a against (clipped) b's fat line
        shrunk = False
        fat = _fat_line(ca, eps)
        if fat is not None and b1 - b0 >= tol:
            r = _clip_range(fat, b)
            if r is None:
                continue
            if r[1] - r[0] < 0.8:
                shrunk = True
            b = bz.segment(b, r[0], r[1])
            b0, b1 = b0 + (b1 - b0) * r[0], b0 + (b1 - b0) * r[1]
            cb = cart(b)
        fat = _fat_line(cb, eps)
        if fat is not None and a1 - a0 >= tol:
            r = _clip_range(fat, a)
            if r is None:
                continue
            if r[1] - r[0] < 0.8:
                shrunk = True
            a = bz.segment(a, r[0], r[1])
            a0, a1 = a0 + (a1 - a0) * r[0], a0 + (a1 - a0) * r[1]
        if shrunk:
            stack.append((a, a0, a1, b, b0, b1))
            continue
        # clipping stalled (several intersections or tangency): subdivide the longer one
        if a1 - a0 >= b1 - b0:
            l, r_ = bz.split(a, 0.5)
            m = 0.5 * (a0 + a1)
            stack.append((l, a0, m, b, b0, b1))
            stack.append((r_, m, a1, b, b0, b1))
        else:
            l, r_ = bz.split(b, 0.5)
            m = 0.5 * (b0 + b1)
            stack.append((a, a0, a1, l, b0, m))
            stack.append((a, a0, a1, r_, m, b1))

    out = []
    for s, t in hits:
        s, t = _newton_polish(P, wP, Q, wQ, s, t)
        pt = bz.rational_eval(P, wP, s)
        if bz.dist(pt, bz.rational_eval(Q, wQ, t)) > 1e-6 * scale:
            continue
        if any(abs(s - s2) < 1e-7 and abs(t - t2) < 1e-7 for s2, t2, _ in out):
            continue
        out.append((s, t, pt))
    out.sort()
    return out


def nurbs_nurbs(A, B, tol=1e-10):
    """Intersections of two planar NURBS curves: [(u_A, u_B, point)]."""
    if A.dim != 2 or B.dim != 2:
        raise ValueError("intersection is implemented for planar curves")
    segA = A.bezier_segments()
    segB = B.bezier_segments()
    out = []
    for ua0, ua1, ca, wa in segA:
        boxa = bz.control_bbox(ca)
        for ub0, ub1, cb, wb in segB:
            if not _boxes_overlap(boxa, bz.control_bbox(cb), 1e-9):
                continue
            for s, t, pt in bezier_bezier(ca, cb, wa, wb, tol):
                ua = ua0 + (ua1 - ua0) * s
                ub = ub0 + (ub1 - ub0) * t
                if any(bz.dist(pt, q) < 1e-7 for _, _, q in out):
                    continue   # shared piece endpoints
                out.append((float(ua), float(ub), pt))
    out.sort()
    return out
