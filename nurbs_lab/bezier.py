"""Bezier curve primitives.

Every function here works on control polygons given as sequences of
points, where a point is a tuple of coordinates of any dimension.  The
core operations (evaluation, subdivision, degree elevation, derivative
polygons) only use +, -, * and / so they run unchanged on
``fractions.Fraction`` coordinates.  The test suite relies on that to
check identities exactly instead of "to within 1e-9".
"""

from fractions import Fraction
from math import comb, sqrt

Point = tuple


# ----------------------------------------------------------------------------
# small vector helpers
# ----------------------------------------------------------------------------

def lerp(a, b, t):
    """Point on the segment a->b at parameter t."""
    return tuple(x + (y - x) * t for x, y in zip(a, b))


def sub(a, b):
    return tuple(x - y for x, y in zip(a, b))


def add(a, b):
    return tuple(x + y for x, y in zip(a, b))


def scale(a, s):
    return tuple(x * s for x in a)


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def norm(a):
    return sqrt(float(dot(a, a)))


def dist(a, b):
    return norm(sub(a, b))


def ratio(num, den, like):
    """num/den as a Fraction when ``like`` is exact (int or Fraction), else float.

    Used wherever an algorithm needs a constant such as i/(n+1) so exact
    inputs stay exact.
    """
    if isinstance(like, (int, Fraction)) and not isinstance(like, bool):
        return Fraction(num, den)
    return num / den


# ----------------------------------------------------------------------------
# evaluation and subdivision
# ----------------------------------------------------------------------------

def de_casteljau(ctrl, t):
    """Evaluate a Bezier curve with de Casteljau's algorithm (stable, exact safe)."""
    pts = list(ctrl)
    if not pts:
        raise ValueError("empty control polygon")
    n = len(pts)
    for r in range(1, n):
        pts = [lerp(pts[i], pts[i + 1], t) for i in range(n - r)]
    return pts[0]


def bernstein(n, i, t):
    """Bernstein basis polynomial B_{i,n}(t)."""
    return comb(n, i) * t ** i * (1 - t) ** (n - i)


def evaluate_bernstein(ctrl, t):
    """Direct Bernstein sum evaluation. Used only as an independent oracle."""
    n = len(ctrl) - 1
    dim = len(ctrl[0])
    acc = [0] * dim
    for i, p in enumerate(ctrl):
        b = bernstein(n, i, t)
        for d in range(dim):
            acc[d] += b * p[d]
    return tuple(acc)


def split(ctrl, t):
    """Split at t; returns (left, right) control polygons covering [0,t] and [t,1]."""
    pts = list(ctrl)
    left = [pts[0]]
    right = [pts[-1]]
    while len(pts) > 1:
        pts = [lerp(pts[i], pts[i + 1], t) for i in range(len(pts) - 1)]
        left.append(pts[0])
        right.append(pts[-1])
    right.reverse()
    return left, right


def segment(ctrl, t0, t1):
    """Control polygon of the piece of the curve between parameters t0 < t1."""
    if t0 == 0 and t1 == 1:
        return list(ctrl)
    if t1 == 1:
        return split(ctrl, t0)[1]
    left = split(ctrl, t1)[0]
    if t0 == 0:
        return left
    return split(left, t0 / t1)[1]


def derivative(ctrl):
    """Control polygon of the hodograph B'(t) (degree n-1)."""
    n = len(ctrl) - 1
    if n == 0:
        return [tuple(0 for _ in ctrl[0])]
    return [scale(sub(ctrl[i + 1], ctrl[i]), n) for i in range(n)]


def elevate(ctrl):
    """Degree elevation by one: same curve, one more control point."""
    n = len(ctrl) - 1
    like = ctrl[0][0]
    out = [ctrl[0]]
    for i in range(1, n + 1):
        a = ratio(i, n + 1, like)
        out.append(add(scale(ctrl[i - 1], a), scale(ctrl[i], 1 - a)))
    out.append(ctrl[-1])
    return out


# ----------------------------------------------------------------------------
# rational Bezier curves (homogeneous coordinates)
# ----------------------------------------------------------------------------

def to_homogeneous(ctrl, weights):
    return [tuple(c * w for c in p) + (w,) for p, w in zip(ctrl, weights)]


def from_homogeneous(pw):
    w = pw[-1]
    return tuple(c / w for c in pw[:-1])


def rational_eval(ctrl, weights, t):
    return from_homogeneous(de_casteljau(to_homogeneous(ctrl, weights), t))


# ----------------------------------------------------------------------------
# roots of 1D Bernstein polynomials
# ----------------------------------------------------------------------------

def _eval1(c, t):
    pts = list(c)
    n = len(pts)
    for r in range(1, n):
        pts = [pts[i] + (pts[i + 1] - pts[i]) * t for i in range(n - r)]
    return pts[0]


def _split1(c, t):
    pts = list(c)
    left = [pts[0]]
    right = [pts[-1]]
    while len(pts) > 1:
        pts = [pts[i] + (pts[i + 1] - pts[i]) * t for i in range(len(pts) - 1)]
        left.append(pts[0])
        right.append(pts[-1])
    right.reverse()
    return left, right


def _sign_variations(c):
    s = [x for x in c if x != 0]
    return sum(1 for a, b in zip(s, s[1:]) if (a < 0) != (b < 0))


def bernstein_roots(coeffs, tol=1e-13):
    """All roots in [0, 1] of the polynomial with Bernstein coefficients ``coeffs``.

    Root isolation uses the variation diminishing property: the number of
    sign changes in the coefficients bounds the number of roots in (0,1),
    and a single sign change guarantees exactly one, which is then refined
    by bisection.  Intervals with more sign changes are subdivided.
    Multiple roots come back once (clustered estimates are merged).
    An identically zero polynomial raises ValueError.
    """
    c0 = [float(c) for c in coeffs]
    if all(c == 0 for c in c0):
        raise ValueError("polynomial is identically zero")
    roots = []

    def rec(c, lo, hi, depth):
        v = _sign_variations(c)
        if v == 0:
            return
        if v == 1 and c[0] != 0 and c[-1] != 0:
            a, b, fa = 0.0, 1.0, c[0]
            for _ in range(200):
                m = 0.5 * (a + b)
                fm = _eval1(c, m)
                if fm == 0 or (b - a) * (hi - lo) < tol:
                    a = b = m
                    break
                if (fm < 0) == (fa < 0):
                    a, fa = m, fm
                else:
                    b = m
            roots.append(lo + (hi - lo) * 0.5 * (a + b))
            return
        if hi - lo < tol or depth > 80:
            roots.append(0.5 * (lo + hi))
            return
        left, right = _split1(c, 0.5)
        mid = 0.5 * (lo + hi)
        if left[-1] == 0:
            roots.append(mid)
        rec(left, lo, mid, depth + 1)
        rec(right, mid, hi, depth + 1)

    if c0[0] == 0:
        roots.append(0.0)
    if c0[-1] == 0:
        roots.append(1.0)
    rec(c0, 0.0, 1.0, 0)
    roots.sort()
    merged = []
    for r in roots:
        if merged and r - merged[-1][-1] < 1e-9:
            merged[-1].append(r)
        else:
            merged.append([r])
    return [sum(g) / len(g) for g in merged]


def bernstein_product(f, g):
    """Bernstein coefficients of the product of two Bernstein polynomials."""
    m, n = len(f) - 1, len(g) - 1
    out = []
    for k in range(m + n + 1):
        acc = 0
        for i in range(max(0, k - n), min(m, k) + 1):
            acc += comb(m, i) * comb(n, k - i) * f[i] * g[k - i]
        out.append(acc / comb(m + n, k))
    return out


# ----------------------------------------------------------------------------
# geometry queries
# ----------------------------------------------------------------------------

def control_bbox(ctrl):
    """Bounding box of the control polygon (always contains the curve)."""
    dim = len(ctrl[0])
    lo = tuple(min(p[d] for p in ctrl) for d in range(dim))
    hi = tuple(max(p[d] for p in ctrl) for d in range(dim))
    return lo, hi


def tight_bbox(ctrl):
    """Exact axis aligned bounding box of a polynomial Bezier curve.

    Extremes occur at the endpoints or where a coordinate of B'(t) is zero,
    so we find the roots of each hodograph coordinate.
    """
    dim = len(ctrl[0])
    ts = {0.0, 1.0}
    hod = derivative(ctrl)
    for d in range(dim):
        coeffs = [p[d] for p in hod]
        if any(c != 0 for c in coeffs):
            ts.update(bernstein_roots(coeffs))
    pts = [de_casteljau(ctrl, t) for t in ts]
    lo = tuple(min(p[d] for p in pts) for d in range(dim))
    hi = tuple(max(p[d] for p in pts) for d in range(dim))
    return lo, hi


def flatness(ctrl):
    """Largest distance from an interior control point to the chord."""
    a, b = ctrl[0], ctrl[-1]
    ab = sub(b, a)
    L2 = float(dot(ab, ab))
    worst = 0.0
    for p in ctrl[1:-1]:
        ap = sub(p, a)
        if L2 == 0:
            d = norm(ap)
        else:
            t = max(0.0, min(1.0, float(dot(ap, ab)) / L2))
            d = dist(p, lerp(a, b, t))
        worst = max(worst, d)
    return worst


def flatten(ctrl, tol=0.25, max_depth=24):
    """Adaptive polyline approximation.

    Since the curve lies in the convex hull of its control polygon, when
    all control points are within ``tol`` of the chord, the chord is within
    ``tol`` of the curve.  Returns a list of points including both ends.
    """
    out = [tuple(float(x) for x in ctrl[0])]

    def rec(c, depth):
        if depth >= max_depth or flatness(c) <= tol:
            out.append(tuple(float(x) for x in c[-1]))
            return
        left, right = split(c, 0.5)
        rec(left, depth + 1)
        rec(right, depth + 1)

    rec(list(ctrl), 0)
    return out


def closest_point(ctrl, q):
    """Globally closest point on a polynomial Bezier curve to q.

    The squared distance |B(t)-q|^2 is stationary where (B(t)-q).B'(t) = 0.
    That is a polynomial of degree 2n-1 whose Bernstein coefficients we form
    exactly with the product rule, then all its roots in [0,1] are
    candidates along with the endpoints.  Returns (t, point, distance).
    """
    n = len(ctrl) - 1
    shifted = [sub(p, q) for p in ctrl]
    hod = derivative(ctrl)
    poly = None
    for d in range(len(q)):
        prod = bernstein_product([float(p[d]) for p in shifted], [float(h[d]) for h in hod])
        poly = prod if poly is None else [a + b for a, b in zip(poly, prod)]
    cands = {0.0, 1.0}
    if n >= 1 and any(abs(c) > 0 for c in poly):
        cands.update(bernstein_roots(poly))
    best = None
    for t in cands:
        p = de_casteljau(ctrl, t)
        d = dist(p, q)
        if best is None or d < best[2]:
            best = (t, p, d)
    return best
