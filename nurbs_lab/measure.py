"""Arc length, inverse arc length and closest point queries."""

from . import bezier as bz

# seven point Gauss Legendre nodes/weights on [-1, 1]
_GL = [
    (0.0, 0.4179591836734694),
    (0.4058451513773972, 0.3818300505051189),
    (-0.4058451513773972, 0.3818300505051189),
    (0.7415311855993945, 0.2797053914892767),
    (-0.7415311855993945, 0.2797053914892767),
    (0.9491079123427585, 0.1294849661688697),
    (-0.9491079123427585, 0.1294849661688697),
]


def _gl(f, a, b):
    h = 0.5 * (b - a)
    m = 0.5 * (a + b)
    return h * sum(w * f(m + h * x) for x, w in _GL)


def integrate(f, a, b, tol=1e-10, depth=0):
    """Adaptive Gauss Legendre quadrature (compare whole vs two halves)."""
    whole = _gl(f, a, b)
    m = 0.5 * (a + b)
    halves = _gl(f, a, m) + _gl(f, m, b)
    if abs(whole - halves) <= tol or depth >= 30:
        return halves
    return integrate(f, a, m, tol / 2, depth + 1) + integrate(f, m, b, tol / 2, depth + 1)


def bezier_length(ctrl, t0=0.0, t1=1.0, tol=1e-10):
    hod = [tuple(float(x) for x in p) for p in bz.derivative(ctrl)]
    return integrate(lambda t: bz.norm(bz.de_casteljau(hod, t)), t0, t1, tol)


def nurbs_length(curve, u0=None, u1=None, tol=1e-10):
    """Arc length of a NURBS curve, integrated knot span by knot span (the
    speed is only piecewise smooth, so spans are never straddled)."""
    a, b = curve.domain
    u0 = a if u0 is None else u0
    u1 = b if u1 is None else u1
    if u1 < u0:
        return -nurbs_length(curve, u1, u0, tol)
    breaks = [u0] + [k for k in curve.interior_knots() if u0 < k < u1] + [u1]

    def speed(u):
        return bz.norm(curve.derivatives(u, 1)[1])

    return sum(integrate(speed, float(x), float(y), tol) for x, y in zip(breaks, breaks[1:]))


def param_at_length(curve, s, tol=1e-10):
    """Parameter u with arc length s from the start (Newton with bisection
    safeguard).  ``curve`` is a NURBSCurve."""
    a, b = curve.domain
    a, b = float(a), float(b)
    total = nurbs_length(curve)
    if s <= 0:
        return a
    if s >= total:
        return b
    lo, hi = a, b
    u = a + (b - a) * s / total
    for _ in range(100):
        f = nurbs_length(curve, a, u) - s
        if abs(f) < tol:
            return u
        if f > 0:
            hi = u
        else:
            lo = u
        v = bz.norm(curve.derivatives(u, 1)[1])
        nu = u - f / v if v > 0 else 0.5 * (lo + hi)
        if not (lo < nu < hi):
            nu = 0.5 * (lo + hi)
        u = nu
    return u


def nurbs_closest_point(curve, q, samples_per_span=16):
    """Closest point on a NURBS curve: dense seeds then Newton projection
    (Piegl & Tiller 6.1).  Returns (u, point, distance)."""
    a, b = curve.domain
    breaks = [a] + curve.interior_knots() + [b]
    best = None
    for x, y in zip(breaks, breaks[1:]):
        for i in range(samples_per_span + 1):
            u = float(x) + (float(y) - float(x)) * i / samples_per_span
            d = bz.dist(curve.point(u), q)
            if best is None or d < best[0]:
                best = (d, u)
    u = best[1]
    for _ in range(30):
        C, d1, d2 = curve.derivatives(u, 2)
        r = bz.sub(C, q)
        num = bz.dot(d1, r)
        den = bz.dot(d2, r) + bz.dot(d1, d1)
        if den == 0:
            break
        nu = min(max(u - num / den, float(a)), float(b))
        if abs(nu - u) < 1e-15:
            u = nu
            break
        u = nu
    p = curve.point(u)
    return u, p, bz.dist(p, q)
