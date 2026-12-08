import math
import random
import unittest
from fractions import Fraction as F

from nurbs_lab import NURBSCurve
from nurbs_lab import bezier as bz


def random_curve(rnd, degree, npts, dim=2, rational=True, repeated=False):
    """Clamped curve with exact Fraction knots, points and weights."""
    inner = npts - degree - 1
    vals = sorted(F(rnd.randint(1, 99), 100) for _ in range(inner))
    if repeated and inner >= 2 and degree >= 2:
        vals[1] = vals[0]                     # an interior knot of multiplicity 2
    knots = [F(0)] * (degree + 1) + vals + [F(1)] * (degree + 1)
    ctrl = [tuple(F(rnd.randint(-40, 40), rnd.randint(1, 5)) for _ in range(dim)) for _ in range(npts)]
    w = [F(rnd.randint(1, 9), rnd.randint(1, 4)) if rational else F(1) for _ in range(npts)]
    return NURBSCurve(degree, ctrl, knots, w)


def params(n=17):
    return [F(k, n - 1) for k in range(n)]


class TestBasis(unittest.TestCase):
    def test_partition_of_unity_exact(self):
        rnd = random.Random(1)
        for degree in range(0, 6):
            c = random_curve(rnd, degree, degree + 6)
            for u in params():
                k, N = c.basis_functions(u)
                self.assertEqual(sum(N), 1)
                self.assertTrue(all(x >= 0 for x in N))

    def test_de_boor_matches_basis_sum_exactly(self):
        rnd = random.Random(2)
        for degree in range(1, 6):
            for rational in (False, True):
                c = random_curve(rnd, degree, degree + 7, dim=3, rational=rational, repeated=True)
                for u in params():
                    self.assertEqual(c.point(u), c.point_from_basis(u))

    def test_bezier_special_case(self):
        rnd = random.Random(3)
        ctrl = [tuple(F(rnd.randint(-9, 9)) for _ in range(2)) for _ in range(5)]
        c = NURBSCurve.from_bezier(ctrl)
        for u in params():
            self.assertEqual(c.point(u), bz.de_casteljau(ctrl, u))

    def test_validation(self):
        with self.assertRaises(ValueError):
            NURBSCurve(2, [(0, 0), (1, 1)], [0, 0, 0, 1, 1])
        with self.assertRaises(ValueError):
            NURBSCurve(1, [(0, 0), (1, 1)], [0, 1, 0, 1])
        with self.assertRaises(ValueError):
            NURBSCurve(1, [(0, 0), (1, 1)], [0, 0, 1, 1], [1, -1])


class TestKnotInsertion(unittest.TestCase):
    def test_insertion_preserves_curve_exactly(self):
        rnd = random.Random(4)
        for degree in range(1, 6):
            c = random_curve(rnd, degree, degree + 5, repeated=True)
            u = F(rnd.randint(1, 99), 100)
            times = degree - c.multiplicity(u)
            d = c.insert_knot(u, times)
            self.assertEqual(len(d.pw), len(c.pw) + times)
            self.assertEqual(d.multiplicity(u), degree)
            for v in params(23):
                self.assertEqual(c.point(v), d.point(v))

    def test_full_multiplicity_point_is_on_curve(self):
        rnd = random.Random(5)
        c = random_curve(rnd, 3, 8)
        u = F(1, 3)
        d = c.insert_knot(u, 3)
        idx = d.knots.index(u)
        self.assertEqual(d.ctrl[idx - 1], c.point(u))

    def test_refine(self):
        rnd = random.Random(6)
        c = random_curve(rnd, 3, 7)
        d = c.refine([F(1, 7), F(2, 7), F(5, 11), F(9, 10)])
        for v in params(29):
            self.assertEqual(c.point(v), d.point(v))

    def test_cannot_exceed_degree(self):
        c = random_curve(random.Random(7), 2, 5)
        d = c.insert_knot(F(1, 2), 2)
        with self.assertRaises(ValueError):
            d.insert_knot(F(1, 2))


class TestKnotRemoval(unittest.TestCase):
    def test_removal_inverts_insertion_exactly(self):
        rnd = random.Random(8)
        for degree in range(1, 6):
            c = random_curve(rnd, degree, degree + 5)
            u = F(rnd.randint(1, 99), 100)
            while c.multiplicity(u):
                u = F(rnd.randint(1, 99), 100)
            d = c.insert_knot(u, degree)
            back, removed = d.remove_knot_max(u)
            self.assertEqual(removed, degree)
            self.assertEqual(back.knots, c.knots)
            self.assertEqual(back.pw, c.pw)

    def test_essential_knot_is_kept(self):
        # A corner (C0 joint) of a degree-2 curve cannot be removed
        c = NURBSCurve(2, [(F(0), F(0)), (F(1), F(2)), (F(2), F(0)), (F(3), F(2)), (F(4), F(0))],
                       [0, 0, 0, F(1, 2), F(1, 2), 1, 1, 1])
        self.assertIsNone(c.remove_knot(F(1, 2)))

    def test_tolerance(self):
        c = NURBSCurve(1, [(0.0, 0.0), (1.0, 1e-7), (2.0, 0.0)], [0, 0, 0.5, 1, 1])
        self.assertIsNone(c.remove_knot(0.5, tol=1e-9))
        self.assertIsNotNone(c.remove_knot(0.5, tol=1e-6))


class TestDecompositionAndElevation(unittest.TestCase):
    def test_decompose_reproduces_curve(self):
        rnd = random.Random(9)
        for degree in range(1, 6):
            c = random_curve(rnd, degree, degree + 6, repeated=True)
            pieces = c.decompose()
            self.assertEqual(len(pieces), len(c.interior_knots()) + 1)
            for u0, u1, pw in pieces:
                self.assertEqual(len(pw), degree + 1)
                for k in range(5):
                    s = F(k, 4)
                    u = u0 + (u1 - u0) * s
                    self.assertEqual(bz.from_homogeneous(bz.de_casteljau(pw, s)), c.point(u))

    def test_degree_elevation_exact(self):
        rnd = random.Random(10)
        for degree in range(1, 5):
            for rational in (False, True):
                c = random_curve(rnd, degree, degree + 5, rational=rational, repeated=True)
                e = c.elevate_degree()
                self.assertEqual(e.p, degree + 1)
                for u in c.interior_knots():
                    self.assertEqual(e.multiplicity(u), c.multiplicity(u) + 1)
                # the textbook count: n' = n + number of distinct spans
                self.assertEqual(len(e.pw), len(c.pw) + len(c.interior_knots()) + 1)
                for v in params(19):
                    self.assertEqual(c.point(v), e.point(v))

    def test_degree_elevation_float(self):
        c = NURBSCurve.circle((1.0, -2.0), 3.0)
        e = c.elevate_degree()
        for i in range(50):
            u = i / 49
            self.assertLess(bz.dist(c.point(u), e.point(u)), 1e-12)


class TestDerivatives(unittest.TestCase):
    def test_derivative_curve_vs_finite_differences(self):
        rnd = random.Random(11)
        c = random_curve(rnd, 4, 9, rational=False)
        cf = NURBSCurve(c.p, [tuple(float(x) for x in p) for p in c.ctrl], [float(k) for k in c.knots])
        d = cf.derivative_curve()
        for u in (0.05, 0.33, 0.61, 0.95):
            h = 1e-6
            a, b = cf.point(u - h), cf.point(u + h)
            fd = [(y - x) / (2 * h) for x, y in zip(a, b)]
            for x, y in zip(fd, d.point(u)):
                self.assertAlmostEqual(x, y, delta=1e-4 * max(1, abs(y)))

    def test_rational_derivatives_vs_finite_differences(self):
        rnd = random.Random(12)
        c = random_curve(rnd, 3, 8, rational=True)
        cf = NURBSCurve(c.p, [tuple(float(x) for x in p) for p in c.ctrl],
                        [float(k) for k in c.knots], [float(w) for w in c.weights])
        for u in (0.12, 0.5, 0.77):
            C0, C1, C2 = cf.derivatives(u, 2)
            h = 1e-5
            a, m, b = cf.point(u - h), cf.point(u), cf.point(u + h)
            for d in range(2):
                self.assertAlmostEqual(C1[d], (b[d] - a[d]) / (2 * h), delta=1e-4 * max(1, abs(C1[d])))
                self.assertAlmostEqual(C2[d], (b[d] - 2 * m[d] + a[d]) / h ** 2, delta=2e-2 * max(1, abs(C2[d])))

    def test_circle_curvature(self):
        c = NURBSCurve.circle((0.0, 0.0), 2.5)
        for i in range(1, 20):
            self.assertAlmostEqual(c.curvature(i / 20), 1 / 2.5, places=10)


class TestConstructors(unittest.TestCase):
    def test_circle_is_exact(self):
        c = NURBSCurve.circle((3.0, -1.0), 7.0)
        for i in range(400):
            p = c.point(i / 399)
            self.assertAlmostEqual(math.hypot(p[0] - 3, p[1] + 1), 7.0, places=12)

    def test_arc(self):
        for sweep in (0.3, math.pi / 2, 2.0, -3.0, 2 * math.pi):
            c = NURBSCurve.arc((0.0, 0.0), 2.0, 0.4, sweep)
            self.assertLess(bz.dist(c.point(0.0), (2 * math.cos(0.4), 2 * math.sin(0.4))), 1e-12)
            end = 0.4 + sweep
            self.assertLess(bz.dist(c.point(1.0), (2 * math.cos(end), 2 * math.sin(end))), 1e-12)
            for i in range(60):
                p = c.point(i / 59)
                self.assertAlmostEqual(math.hypot(*p), 2.0, places=12)

    def test_interpolation_hits_points(self):
        rnd = random.Random(13)
        pts = [(i + rnd.uniform(-0.3, 0.3), rnd.uniform(-2, 2)) for i in range(9)]
        c = NURBSCurve.interpolate(pts, 3)
        hit = 0
        for p in pts:
            best = min(bz.dist(c.point(i / 6000), p) for i in range(6001))
            self.assertLess(best, 2e-3)
            hit += 1
        self.assertEqual(hit, len(pts))

    def test_exact_interpolation(self):
        pts = [(F(0), F(0)), (F(1), F(2)), (F(2), F(-1)), (F(4), F(3)), (F(5), F(0))]
        c = NURBSCurve.interpolate(pts, 3)
        for i, p in enumerate(pts):
            self.assertEqual(c.point(F(i, len(pts) - 1)), p)


class TestOperations(unittest.TestCase):
    def test_split_at(self):
        rnd = random.Random(14)
        c = random_curve(rnd, 3, 9)
        u = F(37, 100)
        left, right = c.split_at(u)
        self.assertEqual(left.domain, (0, u))
        self.assertEqual(right.domain, (u, 1))
        for v in params(11):
            self.assertEqual(left.point(u * v), c.point(u * v))
            w = u + (1 - u) * v
            self.assertEqual(right.point(w), c.point(w))

    def test_reverse(self):
        rnd = random.Random(15)
        c = random_curve(rnd, 3, 7)
        r = c.reverse()
        for v in params():
            self.assertEqual(r.point(1 - v), c.point(v))


if __name__ == "__main__":
    unittest.main()
