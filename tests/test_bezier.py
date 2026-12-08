import random
import unittest
from fractions import Fraction as F

from nurbs_lab import bezier as bz


def rand_poly(rnd, degree, dim=2, exact=True):
    if exact:
        return [tuple(F(rnd.randint(-50, 50), rnd.randint(1, 7)) for _ in range(dim)) for _ in range(degree + 1)]
    return [tuple(rnd.uniform(-10, 10) for _ in range(dim)) for _ in range(degree + 1)]


class TestEvaluation(unittest.TestCase):
    def test_de_casteljau_matches_bernstein_exactly(self):
        rnd = random.Random(1)
        for degree in range(0, 8):
            ctrl = rand_poly(rnd, degree, dim=3)
            for k in range(11):
                t = F(k, 10)
                self.assertEqual(bz.de_casteljau(ctrl, t), bz.evaluate_bernstein(ctrl, t))

    def test_endpoint_interpolation(self):
        ctrl = [(F(0), F(0)), (F(1), F(3)), (F(4), F(-2)), (F(5), F(1))]
        self.assertEqual(bz.de_casteljau(ctrl, 0), ctrl[0])
        self.assertEqual(bz.de_casteljau(ctrl, 1), ctrl[-1])


class TestSubdivision(unittest.TestCase):
    def test_split_reproduces_curve_exactly(self):
        rnd = random.Random(2)
        for degree in range(1, 7):
            ctrl = rand_poly(rnd, degree)
            t = F(rnd.randint(1, 9), 10)
            left, right = bz.split(ctrl, t)
            for k in range(9):
                s = F(k, 8)
                self.assertEqual(bz.de_casteljau(left, s), bz.de_casteljau(ctrl, t * s))
                self.assertEqual(bz.de_casteljau(right, s), bz.de_casteljau(ctrl, t + (1 - t) * s))

    def test_segment(self):
        rnd = random.Random(3)
        ctrl = rand_poly(rnd, 4)
        t0, t1 = F(1, 5), F(7, 9)
        seg = bz.segment(ctrl, t0, t1)
        for k in range(7):
            s = F(k, 6)
            self.assertEqual(bz.de_casteljau(seg, s), bz.de_casteljau(ctrl, t0 + (t1 - t0) * s))


class TestDegreeAndDerivative(unittest.TestCase):
    def test_elevation_is_exact(self):
        rnd = random.Random(4)
        for degree in range(0, 6):
            ctrl = rand_poly(rnd, degree)
            up = bz.elevate(bz.elevate(ctrl))
            self.assertEqual(len(up), degree + 3)
            for k in range(13):
                t = F(k, 12)
                self.assertEqual(bz.de_casteljau(up, t), bz.de_casteljau(ctrl, t))

    def test_derivative_matches_exact_difference_quotient_limit(self):
        # For a polynomial, the symmetric difference quotient of a cubic has
        # error h^2 * B'''/6, so compare against central differences with h->0
        rnd = random.Random(5)
        ctrl = rand_poly(rnd, 5, exact=False)
        hod = bz.derivative(ctrl)
        for t in (0.1, 0.37, 0.8):
            h = 1e-6
            a, b = bz.de_casteljau(ctrl, t - h), bz.de_casteljau(ctrl, t + h)
            fd = tuple((y - x) / (2 * h) for x, y in zip(a, b))
            for x, y in zip(fd, bz.de_casteljau(hod, t)):
                self.assertAlmostEqual(x, y, delta=1e-5 * max(1, abs(y)))


class TestRoots(unittest.TestCase):
    def power_to_bernstein(self, coeffs):
        # coeffs a_0..a_n of sum a_i t^i -> Bernstein coefficients
        from math import comb
        n = len(coeffs) - 1
        return [sum(F(comb(j, i), comb(n, i)) * coeffs[i] for i in range(j + 1)) for j in range(n + 1)]

    def test_known_roots(self):
        rnd = random.Random(6)
        for trial in range(40):
            k = rnd.randint(1, 6)
            roots = sorted({F(rnd.randint(1, 99), 100) for _ in range(k)})
            poly = [F(1)]
            for r in roots:  # multiply by (t - r)
                poly = [(poly[i - 1] if i > 0 else 0) - r * (poly[i] if i < len(poly) else 0)
                        for i in range(len(poly) + 1)]
            got = bz.bernstein_roots(self.power_to_bernstein(poly))
            self.assertEqual(len(got), len(roots), (roots, got))
            for g, r in zip(got, roots):
                self.assertAlmostEqual(g, float(r), places=9)

    def test_double_root_reported_once(self):
        poly = [F(1, 4), F(-1), F(1)]          # (t - 1/2)^2
        got = bz.bernstein_roots(self.power_to_bernstein(poly))
        self.assertEqual(len(got), 1)
        self.assertAlmostEqual(got[0], 0.5, places=6)

    def test_endpoint_roots(self):
        self.assertEqual(bz.bernstein_roots([0, 1, 2]), [0.0])
        self.assertEqual(bz.bernstein_roots([2, 1, 0]), [1.0])

    def test_product(self):
        rnd = random.Random(7)
        f = [F(rnd.randint(-9, 9)) for _ in range(4)]
        g = [F(rnd.randint(-9, 9)) for _ in range(3)]
        prod = bz.bernstein_product(f, g)
        for k in range(9):
            t = F(k, 8)
            fv = bz.de_casteljau([(x,) for x in f], t)[0]
            gv = bz.de_casteljau([(x,) for x in g], t)[0]
            self.assertEqual(bz.de_casteljau([(x,) for x in prod], t)[0], fv * gv)


class TestGeometry(unittest.TestCase):
    def test_tight_bbox_against_dense_sampling(self):
        rnd = random.Random(8)
        for _ in range(20):
            ctrl = rand_poly(rnd, rnd.randint(1, 6), exact=False)
            lo, hi = bz.tight_bbox(ctrl)
            pts = [bz.de_casteljau(ctrl, i / 4000) for i in range(4001)]
            for d in range(2):
                self.assertLessEqual(lo[d], min(p[d] for p in pts) + 1e-12)
                self.assertGreaterEqual(hi[d], max(p[d] for p in pts) - 1e-12)
                self.assertAlmostEqual(lo[d], min(p[d] for p in pts), delta=1e-4)
                self.assertAlmostEqual(hi[d], max(p[d] for p in pts), delta=1e-4)

    def test_flatten_respects_tolerance(self):
        rnd = random.Random(9)
        ctrl = rand_poly(rnd, 5, exact=False)
        tol = 0.01
        poly = bz.flatten(ctrl, tol)
        # every curve sample must be within tol of the polyline
        for i in range(501):
            p = bz.de_casteljau(ctrl, i / 500)
            best = min(_point_segment(p, a, b) for a, b in zip(poly, poly[1:]))
            self.assertLessEqual(best, tol + 1e-12)

    def test_closest_point_is_global(self):
        rnd = random.Random(10)
        for _ in range(25):
            ctrl = rand_poly(rnd, rnd.randint(1, 5), exact=False)
            q = (rnd.uniform(-12, 12), rnd.uniform(-12, 12))
            t, p, d = bz.closest_point(ctrl, q)
            brute = min(bz.dist(bz.de_casteljau(ctrl, i / 20000), q) for i in range(20001))
            self.assertLessEqual(d, brute + 1e-9)
            self.assertAlmostEqual(d, brute, delta=1e-4)


def _point_segment(p, a, b):
    ab = bz.sub(b, a)
    L2 = bz.dot(ab, ab)
    t = 0.0 if L2 == 0 else max(0.0, min(1.0, bz.dot(bz.sub(p, a), ab) / L2))
    return bz.dist(p, bz.lerp(a, b, t))


if __name__ == "__main__":
    unittest.main()
