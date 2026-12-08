"""NURBS curves: evaluation, derivatives and exact knot manipulation.

Algorithms follow Piegl & Tiller, "The NURBS Book" (2nd ed.), adapted so
that everything except the constructors that need sqrt runs on exact
``Fraction`` arithmetic.  Control points are stored internally in
homogeneous form (w*x, w*y, ..., w) because knot insertion, knot removal,
decomposition and degree elevation are all linear in that space.
"""

from fractions import Fraction
from math import comb, sqrt

from . import bezier as bz


class NURBSCurve:
    """A (possibly rational) B spline curve of any degree and dimension."""

    def __init__(self, degree, ctrl, knots, weights=None):
        p = int(degree)
        ctrl = [tuple(c) for c in ctrl]
        if p < 0:
            raise ValueError("degree must be >= 0")
        if len(ctrl) < p + 1:
            raise ValueError("need at least degree+1 control points")
        if len(knots) != len(ctrl) + p + 1:
            raise ValueError(
                f"knot vector length must be {len(ctrl) + p + 1}, got {len(knots)}")
        if any(b < a for a, b in zip(knots, knots[1:])):
            raise ValueError("knot vector must be nondecreasing")
        if knots[p] == knots[len(ctrl)]:
            raise ValueError("curve domain is empty")
        if weights is None:
            weights = [1] * len(ctrl)
        if len(weights) != len(ctrl):
            raise ValueError("one weight per control point")
        if any(w <= 0 for w in weights):
            raise ValueError("weights must be positive")
        dims = {len(c) for c in ctrl}
        if len(dims) != 1:
            raise ValueError("all control points must have the same dimension")
        self.p = p
        self.knots = list(knots)
        self.pw = bz.to_homogeneous(ctrl, weights)

    # ------------------------------------------------------------------ basics
    @classmethod
    def from_homogeneous(cls, degree, pw, knots):
        obj = cls.__new__(cls)
        obj.p = degree
        obj.knots = list(knots)
        obj.pw = [tuple(q) for q in pw]
        return obj

    @property
    def ctrl(self):
        return [bz.from_homogeneous(q) for q in self.pw]

    @property
    def weights(self):
        return [q[-1] for q in self.pw]

    @property
    def dim(self):
        return len(self.pw[0]) - 1

    @property
    def n(self):
        """Index of the last control point (Piegl & Tiller convention)."""
        return len(self.pw) - 1

    @property
    def domain(self):
        return self.knots[self.p], self.knots[self.n + 1]

    @property
    def is_rational(self):
        w = self.weights
        return any(x != w[0] for x in w)

    def is_clamped(self):
        p, U = self.p, self.knots
        return len(set(U[:p + 1])) == 1 and len(set(U[-(p + 1):])) == 1

    def multiplicity(self, u):
        return sum(1 for k in self.knots if k == u)

    def __repr__(self):
        return (f"NURBSCurve(degree={self.p}, points={len(self.pw)}, "
                f"dim={self.dim}, rational={self.is_rational})")

    # -------------------------------------------------------------- evaluation
    def find_span(self, u):
        """Knot span index k with U[k] <= u < U[k+1] (A2.1), clamped to domain."""
        p, n, U = self.p, self.n, self.knots
        a, b = self.domain
        if u < a or u > b:
            raise ValueError(f"parameter {u} outside domain [{a}, {b}]")
        if u == b:
            k = n
            while k > p and U[k] == U[k + 1]:
                k -= 1
            return k
        lo, hi = p, n + 1
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if u < U[mid]:
                hi = mid
            else:
                lo = mid
        return lo

    def basis_functions(self, u):
        """The p+1 nonzero basis functions N_{k-p..k,p}(u) (A2.2) and span k."""
        p, U = self.p, self.knots
        k = self.find_span(u)
        N = [1] + [0] * p
        left = [0] * (p + 1)
        right = [0] * (p + 1)
        for j in range(1, p + 1):
            left[j] = u - U[k + 1 - j]
            right[j] = U[k + j] - u
            saved = 0
            for r in range(j):
                temp = N[r] / (right[r + 1] + left[j - r])
                N[r] = saved + right[r + 1] * temp
                saved = left[j - r] * temp
            N[j] = saved
        return k, N

    def homogeneous_point(self, u):
        """de Boor's algorithm in homogeneous space."""
        p, U = self.p, self.knots
        k = self.find_span(u)
        d = [self.pw[j + k - p] for j in range(p + 1)]
        for r in range(1, p + 1):
            for j in range(p, r - 1, -1):
                i = j + k - p
                denom = U[i + p + 1 - r] - U[i]
                alpha = (u - U[i]) / denom
                d[j] = bz.lerp(d[j - 1], d[j], alpha)
        return d[p]

    def point(self, u):
        return bz.from_homogeneous(self.homogeneous_point(u))

    __call__ = point

    def point_from_basis(self, u):
        """Evaluate by summing basis functions (independent oracle for de Boor)."""
        k, N = self.basis_functions(u)
        acc = [0] * (self.dim + 1)
        for j, Nj in enumerate(N):
            q = self.pw[k - self.p + j]
            for d in range(self.dim + 1):
                acc[d] += Nj * q[d]
        return bz.from_homogeneous(tuple(acc))

    # ------------------------------------------------------------ derivatives
    def _homogeneous_derivative(self):
        """Derivative of the (nonrational) homogeneous curve, degree p-1."""
        p, U, P = self.p, self.knots, self.pw
        if p == 0:
            raise ValueError("degree 0 curve has no derivative curve")
        Q = []
        for i in range(len(P) - 1):
            den = U[i + p + 1] - U[i + 1]
            if den == 0:
                Q.append(tuple(0 for _ in P[0]))
            else:
                factor = Fraction(p) / den if _exact(den) else p / den
                Q.append(bz.scale(bz.sub(P[i + 1], P[i]), factor))
        return NURBSCurve.from_homogeneous(p - 1, Q, U[1:-1])

    def derivative_curve(self):
        """Exact derivative as a B spline of degree p-1 (nonrational curves only)."""
        if self.is_rational:
            raise ValueError("the derivative of a rational curve is not a NURBS of lower degree; "
                             "use derivatives(u)")
        d = self._homogeneous_derivative()
        # weights stay 1 (their derivative coordinate is 0); fix the last coordinate
        d.pw = [q[:-1] + (1,) for q in d.pw]
        return d

    def derivatives(self, u, order=2):
        """[C(u), C'(u), C''(u), ...] up to ``order`` (quotient rule on A(u)/w(u))."""
        A = [self.homogeneous_point(u)]
        curve = self
        for _ in range(order):
            if curve.p == 0:
                A.append(tuple(0 for _ in A[0]))
                continue
            curve = curve._homogeneous_derivative()
            a, b = curve.domain
            uu = min(max(u, a), b)
            A.append(curve.homogeneous_point(uu))
        dim = self.dim
        w = [a[-1] for a in A]
        Aw = [a[:-1] for a in A]
        C = []
        for k in range(order + 1):
            v = list(Aw[k])
            for i in range(1, k + 1):
                c = comb(k, i) * w[i]
                for d in range(dim):
                    v[d] -= c * C[k - i][d]
            C.append(tuple(x / w[0] for x in v))
        return C

    def curvature(self, u):
        C = self.derivatives(u, 2)
        d1, d2 = C[1], C[2]
        speed = bz.norm(d1)
        if speed == 0:
            return float("inf")
        if self.dim == 2:
            cross = abs(d1[0] * d2[1] - d1[1] * d2[0])
        else:
            a = d1 + (0,) * (3 - len(d1))
            b = d2 + (0,) * (3 - len(d2))
            cx = (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])
            cross = bz.norm(cx)
        return float(cross) / speed ** 3

    # -------------------------------------------------------- knot insertion
    def insert_knot(self, u, times=1):
        """Boehm knot insertion; the curve is unchanged, exactly."""
        curve = self
        for _ in range(times):
            curve = curve._insert_once(u)
        return curve

    def _insert_once(self, u):
        p, U, P = self.p, self.knots, self.pw
        a, b = self.domain
        if not (a < u < b):
            raise ValueError("can only insert knots strictly inside the domain")
        s = self.multiplicity(u)
        if s >= p:
            raise ValueError(f"knot {u} already has multiplicity {s} >= degree {p}")
        k = self.find_span(u)
        Q = []
        for i in range(len(P) + 1):
            if i <= k - p:
                Q.append(P[i])
            elif i <= k - s:
                alpha = (u - U[i]) / (U[i + p] - U[i])
                Q.append(bz.lerp(P[i - 1], P[i], alpha))
            else:
                Q.append(P[i - 1])
        newU = U[:k + 1] + [u] + U[k + 1:]
        return NURBSCurve.from_homogeneous(p, Q, newU)

    def refine(self, new_knots):
        """Insert many knots (sorted or not)."""
        curve = self
        for u in sorted(new_knots):
            curve = curve._insert_once(u)
        return curve

    # ---------------------------------------------------------- knot removal
    def remove_knot(self, u, tol=0):
        """Remove one copy of interior knot u if the curve allows it.

        Knot removal is the inverse of insertion: we look for a control
        polygon with one fewer point which, after inserting u, gives back
        ours.  That linear system has one more equation than unknowns; we
        solve it from both ends towards the middle (for stability) and the
        leftover equation tells us whether removal is exact.  Returns the new
        curve, or None if the deviation (measured in homogeneous space)
        exceeds tol.
        """
        p, U, P = self.p, self.knots, self.pw
        s = self.multiplicity(u)
        a, b = self.domain
        if s == 0 or not (a < u < b):
            raise ValueError(f"{u} is not an interior knot")
        r = max(i for i, x in enumerate(U) if x == u)
        newU = U[:r] + U[r + 1:]
        sp = s - 1
        # span of u in the reduced knot vector
        k = max(i for i, x in enumerate(newU) if x <= u)
        lo, hi = k - p + 1, k - sp
        m = hi - lo
        R = {}
        for j in range(0, lo):
            R[j] = P[j]
        for j in range(hi, len(P) - 1):
            R[j] = P[j + 1]

        def alpha(i):
            return (u - newU[i]) / (newU[i + p] - newU[i])

        f = m // 2
        bcount = m - f
        for i in range(lo, lo + f):
            ai = alpha(i)
            R[i] = bz.scale(bz.sub(P[i], bz.scale(R[i - 1], 1 - ai)), 1 / ai)
        for i in range(hi, hi - bcount, -1):
            ai = alpha(i)
            R[i - 1] = bz.scale(bz.sub(P[i], bz.scale(R[i], ai)), 1 / (1 - ai))
        i = lo + f
        ai = alpha(i)
        check = bz.add(bz.scale(R[i], ai), bz.scale(R[i - 1], 1 - ai))
        err = bz.dist(check, P[i])
        if err > tol:
            return None
        Q = [R[j] for j in range(len(P) - 1)]
        return NURBSCurve.from_homogeneous(p, Q, newU)

    def remove_knot_max(self, u, tol=0):
        """Remove as many copies of u as possible. Returns (curve, removed)."""
        curve, removed = self, 0
        while curve.multiplicity(u) > 0:
            nxt = curve.remove_knot(u, tol)
            if nxt is None:
                break
            curve, removed = nxt, removed + 1
        return curve, removed

    # ------------------------------------------------- Bezier decomposition
    def interior_knots(self):
        a, b = self.domain
        return sorted({x for x in self.knots if a < x < b})

    def decompose(self):
        """Split into rational Bezier pieces: list of (u0, u1, homogeneous ctrl)."""
        if not self.is_clamped():
            raise ValueError("decompose() needs a clamped knot vector")
        p = self.p
        curve = self
        for u in self.interior_knots():
            need = p - curve.multiplicity(u)
            if need > 0:
                curve = curve.insert_knot(u, need)
        breaks = [self.domain[0]] + self.interior_knots() + [self.domain[1]]
        P = curve.pw
        pieces = []
        for i in range(len(breaks) - 1):
            pieces.append((breaks[i], breaks[i + 1], P[i * p:i * p + p + 1]))
        return pieces

    def bezier_segments(self):
        """Pieces as (u0, u1, ctrl, weights) in Cartesian form."""
        out = []
        for u0, u1, pw in self.decompose():
            out.append((u0, u1, [bz.from_homogeneous(q) for q in pw], [q[-1] for q in pw]))
        return out

    @classmethod
    def from_bezier_pieces(cls, degree, pieces):
        """Join homogeneous Bezier pieces [(u0, u1, pw), ...] with C0 joints."""
        p = degree
        knots = [pieces[0][0]] * (p + 1)
        pw = list(pieces[0][2])
        for u0, u1, seg in pieces[1:]:
            knots += [u0] * p
            pw += list(seg[1:])
        knots += [pieces[-1][1]] * (p + 1)
        return cls.from_homogeneous(p, pw, knots)

    # ------------------------------------------------------ degree elevation
    def elevate_degree(self, tol=None):
        """Raise the degree by one without changing the curve.

        Decompose into Bezier pieces, elevate each piece, reassemble with
        full multiplicity knots, then remove every knot copy that the
        original continuity allows: a knot of multiplicity s in a degree p
        curve gives C^(p-s) continuity, so the degree p+1 result needs
        multiplicity s+1, not p+1.  With exact arithmetic (tol=0) the
        removals are verified exactly.
        """
        p = self.p
        exact = _exact(self.pw[0][0])
        if tol is None:
            tol = 0 if exact else 1e-9 * max(1.0, max(bz.norm(q) for q in self.pw))
        pieces = [(u0, u1, bz.elevate(pw)) for u0, u1, pw in self.decompose()]
        curve = NURBSCurve.from_bezier_pieces(p + 1, pieces)
        for u in self.interior_knots():
            target = self.multiplicity(u) + 1
            while curve.multiplicity(u) > target:
                nxt = curve.remove_knot(u, tol)
                if nxt is None:
                    raise ArithmeticError(f"knot {u} could not be removed (tol={tol})")
                curve = nxt
        return curve

    # ---------------------------------------------------------- operations
    def split_at(self, u):
        """Two clamped curves covering [a, u] and [u, b]."""
        a, b = self.domain
        if not (a < u < b):
            raise ValueError("split parameter must be inside the domain")
        if not self.is_clamped():
            raise ValueError("split_at() needs a clamped knot vector")
        p = self.p
        s = self.multiplicity(u)
        if s > p:
            raise ValueError("cannot split at a knot of multiplicity > degree")
        c = self.insert_knot(u, p - s) if s < p else self
        U = c.knots
        first = U.index(u)            # p copies of u live at first .. first+p-1
        left = NURBSCurve.from_homogeneous(p, c.pw[:first], U[:first] + [u] * (p + 1))
        right = NURBSCurve.from_homogeneous(p, c.pw[first - 1:], [u] * (p + 1) + U[first + p:])
        return left, right

    def reverse(self):
        a, b = self.domain
        U = [a + b - x for x in reversed(self.knots)]
        return NURBSCurve.from_homogeneous(self.p, list(reversed(self.pw)), U)

    def transform(self, fn):
        """Apply an affine map to the control points (curves are affine invariant)."""
        return NURBSCurve(self.p, [fn(c) for c in self.ctrl], self.knots, self.weights)

    def sample(self, count):
        a, b = self.domain
        return [self.point(a + (b - a) * i / (count - 1)) for i in range(count)]

    # --------------------------------------------------------- constructors
    @classmethod
    def from_bezier(cls, ctrl, weights=None):
        p = len(ctrl) - 1
        return cls(p, ctrl, [0] * (p + 1) + [1] * (p + 1), weights)

    @classmethod
    def circle(cls, center=(0.0, 0.0), radius=1.0):
        """Exact circle: nine point quadratic NURBS with weights 1, sqrt(2)/2."""
        cx, cy = center
        r = radius
        w = sqrt(2) / 2
        pts = [(cx + r, cy), (cx + r, cy + r), (cx, cy + r), (cx - r, cy + r),
               (cx - r, cy), (cx - r, cy - r), (cx, cy - r), (cx + r, cy - r), (cx + r, cy)]
        weights = [1, w, 1, w, 1, w, 1, w, 1]
        knots = [0, 0, 0, 0.25, 0.25, 0.5, 0.5, 0.75, 0.75, 1, 1, 1]
        return cls(2, pts, knots, weights)

    @classmethod
    def arc(cls, center, radius, start, sweep):
        """Exact circular arc (angles in radians, |sweep| <= 2*pi)."""
        from math import cos, sin, pi, ceil
        if sweep == 0:
            raise ValueError("sweep must be nonzero")
        segs = max(1, ceil(abs(sweep) / (pi / 2) - 1e-12))
        dth = sweep / segs
        w = cos(dth / 2)
        cx, cy = center
        pts, weights = [], []
        knots = [0, 0, 0]
        for i in range(segs):
            t0 = start + i * dth
            tm = t0 + dth / 2
            if i == 0:
                pts.append((cx + radius * cos(t0), cy + radius * sin(t0)))
                weights.append(1)
            rm = radius / w
            pts.append((cx + rm * cos(tm), cy + rm * sin(tm)))
            weights.append(w)
            t1 = t0 + dth
            pts.append((cx + radius * cos(t1), cy + radius * sin(t1)))
            weights.append(1)
            if i < segs - 1:
                knots += [(i + 1) / segs] * 2
        knots += [1, 1, 1]
        return cls(2, pts, knots, weights)

    @classmethod
    def interpolate(cls, points, degree=3, knots_method="average"):
        """Global interpolation through points (chord length parameters, A9.1)."""
        pts = [tuple(p) for p in points]
        n = len(pts) - 1
        p = degree
        if n < p:
            raise ValueError("need more points than the degree")
        exact = all(_exact(c) for q in pts for c in q)
        if exact:
            # exact arithmetic needs rational parameters: use uniform spacing
            params = [Fraction(i, n) for i in range(n + 1)]
        else:
            chords = [bz.dist(pts[i], pts[i - 1]) for i in range(1, n + 1)]
            total = sum(chords)
            if total == 0:
                raise ValueError("all points coincide")
            params = [0.0]
            for c in chords:
                params.append(params[-1] + c / total)
            params[-1] = 1.0
        zero, one = params[0], params[-1]
        U = [zero] * (p + 1)
        for j in range(1, n - p + 1):
            U.append(sum(params[j:j + p]) / p)
        U += [one] * (p + 1)
        tmp = cls(p, pts, U)
        A = []
        for t in params:
            k, N = tmp.basis_functions(t)
            row = [0] * (n + 1)
            for j, v in enumerate(N):
                row[k - p + j] = v
            A.append(row)
        sol = _solve(A, [list(q) for q in pts])
        return cls(p, [tuple(r) for r in sol], U)


def _exact(x):
    return isinstance(x, (int, Fraction)) and not isinstance(x, bool)


def _solve(A, B):
    """Gaussian elimination with partial pivoting; B has one column per coordinate."""
    n = len(A)
    M = [row[:] + b[:] for row, b in zip(A, B)]
    m = len(B[0])
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(M[r][col]))
        if M[piv][col] == 0:
            raise ArithmeticError("singular interpolation matrix")
        M[col], M[piv] = M[piv], M[col]
        for r in range(col + 1, n):
            f = M[r][col] / M[col][col]
            if f:
                for c in range(col, n + m):
                    M[r][c] -= f * M[col][c]
    X = [[0] * m for _ in range(n)]
    for r in range(n - 1, -1, -1):
        for c in range(m):
            acc = M[r][n + c]
            for k in range(r + 1, n):
                acc -= M[r][k] * X[k][c]
            X[r][c] = acc / M[r][r]
    return X
