import math
import random
import unittest

from nurbs_lab import (NURBSCurve, bezier_bezier, bezier_length, fit_curve, fit_error,
                       line_bezier, nurbs_closest_point, nurbs_length, nurbs_nurbs,
                       param_at_length, svg, to_nurbs)
from nurbs_lab import bezier as bz


def _seg_cross(p, q, r, s):
    d = (q[0] - p[0]) * (s[1] - r[1]) - (q[1] - p[1]) * (s[0] - r[0])
    if d == 0:
        return None
    t = ((r[0] - p[0]) * (s[1] - r[1]) - (r[1] - p[1]) * (s[0] - r[0])) / d
    u = ((r[0] - p[0]) * (q[1] - p[1]) - (r[1] - p[1]) * (q[0] - p[0])) / d
    if 0 <= t < 1 and 0 <= u < 1:
        return (p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1]))
    return None


def brute_force_intersections(A, B, n=700):
    """Oracle: intersect dense polylines of both curves."""
    pa = [bz.de_casteljau(A, i / n) for i in range(n + 1)]
    pb = [bz.de_casteljau(B, i / n) for i in range(n + 1)]
    out = []
    for i in range(n):
        x0, x1 = sorted((pa[i][0], pa[i + 1][0]))
        y0, y1 = sorted((pa[i][1], pa[i + 1][1]))
        for j in range(n):
            if max(pb[j][0], pb[j + 1][0]) < x0 or min(pb[j][0], pb[j + 1][0]) > x1:
                continue
            if max(pb[j][1], pb[j + 1][1]) < y0 or min(pb[j][1], pb[j + 1][1]) > y1:
                continue
            x = _seg_cross(pa[i], pa[i + 1], pb[j], pb[j + 1])
            if x:
                out.append(x)
    return out


class TestIntersections(unittest.TestCase):
    def test_line_cubic_known(self):
        ctrl = [(0.0, 0.0), (1.0, 2.0), (2.0, -2.0), (3.0, 0.0)]
        hits = line_bezier((-1.0, 0.0), (4.0, 0.0), ctrl)
        self.assertEqual([round(t, 12) for t, _, _ in hits], [0.0, 0.5, 1.0])

    def test_random_cubics_match_oracle(self):
        rnd = random.Random(1)
        checked = 0
        for _ in range(25):
            A = [(rnd.uniform(0, 10), rnd.uniform(0, 10)) for _ in range(4)]
            B = [(rnd.uniform(0, 10), rnd.uniform(0, 10)) for _ in range(4)]
            got = bezier_bezier(A, B)
            want = brute_force_intersections(A, B)
            # polyline crossings can double count at vertices: cluster them
            clusters = []
            for p in want:
                if not any(bz.dist(p, q) < 1e-3 for q in clusters):
                    clusters.append(p)
            self.assertEqual(len(got), len(clusters), (A, B, got, clusters))
            for s, t, p in got:
                self.assertLess(bz.dist(bz.de_casteljau(A, s), bz.de_casteljau(B, t)), 1e-9)
                self.assertTrue(any(bz.dist(p, q) < 1e-3 for q in clusters))
            checked += len(got)
        self.assertGreater(checked, 10)

    def test_rational_and_high_degree_match_oracle(self):
        rnd = random.Random(42)
        for _ in range(20):
            A = [(rnd.uniform(0, 10), rnd.uniform(0, 10)) for _ in range(rnd.randint(2, 7))]
            B = [(rnd.uniform(0, 10), rnd.uniform(0, 10)) for _ in range(rnd.randint(2, 7))]
            wA = [rnd.uniform(0.3, 3) for _ in A]
            wB = [rnd.uniform(0.3, 3) for _ in B]
            got = bezier_bezier(A, B, wA, wB)
            # oracle on the rational curves: sample, intersect polylines, cluster
            n = 500
            pa = [bz.rational_eval(A, wA, i / n) for i in range(n + 1)]
            pb = [bz.rational_eval(B, wB, i / n) for i in range(n + 1)]
            want = []
            for i in range(n):
                for j in range(n):
                    x = _seg_cross(pa[i], pa[i + 1], pb[j], pb[j + 1])
                    if x and not any(bz.dist(x, q) < 1e-3 for q in want):
                        want.append(x)
            self.assertEqual(len(got), len(want))
            for s, t, p in got:
                self.assertLess(bz.dist(bz.rational_eval(A, wA, s), bz.rational_eval(B, wB, t)), 1e-9)

    def test_many_intersections(self):
        # two high degree wiggles that cross 5 times
        A = [(0.0, 0.0), (1.0, 6.0), (2.0, -6.0), (3.0, 6.0), (4.0, -6.0), (5.0, 0.0)]
        B = [(0.0, 0.3), (5.0, 0.3)]
        self.assertEqual(len(bezier_bezier(A, B)), len(line_bezier((0.0, 0.3), (5.0, 0.3), A)))

    def test_tangency(self):
        A = [(0.0, 0.0), (1.0, 2.0), (2.0, 0.0)]          # parabola, apex (1, 1)
        B = [(0.0, 1.0), (2.0, 1.0)]
        hits = bezier_bezier(A, B)
        self.assertEqual(len(hits), 1)
        self.assertLess(bz.dist(hits[0][2], (1.0, 1.0)), 1e-6)

    def test_disjoint(self):
        A = [(0.0, 0.0), (1.0, 1.0), (2.0, 0.0)]
        B = [(0.0, 5.0), (1.0, 6.0), (2.0, 5.0)]
        self.assertEqual(bezier_bezier(A, B), [])

    def test_circle_line_exact(self):
        circle = NURBSCurve.circle((0.0, 0.0), 5.0)
        line = NURBSCurve.from_bezier([(-10.0, 3.0), (10.0, 3.0)])
        hits = nurbs_nurbs(circle, line)
        xs = sorted(p[0] for _, _, p in hits)
        self.assertEqual(len(xs), 2)
        self.assertAlmostEqual(xs[0], -4.0, places=10)
        self.assertAlmostEqual(xs[1], 4.0, places=10)

    def test_two_circles(self):
        a = NURBSCurve.circle((0.0, 0.0), 5.0)
        b = NURBSCurve.circle((6.0, 0.0), 5.0)
        hits = nurbs_nurbs(a, b)
        pts = sorted(p for _, _, p in hits)
        self.assertEqual(len(pts), 2)
        for p in pts:
            self.assertAlmostEqual(p[0], 3.0, places=9)
            self.assertAlmostEqual(abs(p[1]), 4.0, places=9)


class TestFitting(unittest.TestCase):
    def test_noisy_spiral_within_tolerance(self):
        rnd = random.Random(2)
        pts = []
        for i in range(200):
            th = i / 199 * 4 * math.pi
            r = 1 + th
            pts.append((r * math.cos(th) + rnd.uniform(-0.02, 0.02), r * math.sin(th) + rnd.uniform(-0.02, 0.02)))
        for tol in (0.5, 0.1, 0.05):
            bez = fit_curve(pts, tol)
            self.assertLessEqual(fit_error(pts, bez), tol + 1e-9)

    def test_points_from_one_cubic_need_one_segment(self):
        C = [(0.0, 0.0), (1.0, 3.0), (4.0, 3.0), (5.0, 0.0)]
        pts = [bz.de_casteljau(C, (i / 40) ** 1.3) for i in range(41)]
        # end tangents are estimated from the data (second order), so a
        # 0.2% tolerance is what one segment can promise here
        bez = fit_curve(pts, 1e-2)
        self.assertEqual(len(bez), 1)
        self.assertLessEqual(fit_error(pts, bez), 1e-2)

    def test_g1_joints(self):
        pts = [(x / 10, math.sin(x / 10) * 3) for x in range(0, 120)]
        bez = fit_curve(pts, 0.01)
        self.assertGreater(len(bez), 1)
        for a, b in zip(bez, bez[1:]):
            self.assertEqual(a[3], b[0])
            ta = bz.sub(a[3], a[2])
            tb = bz.sub(b[1], b[0])
            cross = ta[0] * tb[1] - ta[1] * tb[0]
            self.assertAlmostEqual(cross / (bz.norm(ta) * bz.norm(tb)), 0.0, places=9)
            self.assertGreater(bz.dot(ta, tb), 0)

    def test_to_nurbs(self):
        pts = [(x / 5, math.cos(x / 5)) for x in range(40)]
        bez = fit_curve(pts, 0.01)
        curve = to_nurbs(bez)
        self.assertLess(bz.dist(curve.point(0.0), pts[0]), 1e-12)
        self.assertLess(bz.dist(curve.point(1.0), pts[-1]), 1e-12)


class TestMeasure(unittest.TestCase):
    def test_line_length(self):
        # collinear quadratic with uneven control spacing: length is still the chord
        self.assertAlmostEqual(bezier_length([(0.0, 0.0), (1.0, 1.0), (3.0, 3.0)]), math.hypot(3, 3), places=10)

    def test_cubic_length_against_polyline(self):
        C = [(0.0, 0.0), (0.0, 100.0), (100.0, 100.0), (100.0, 0.0)]
        pts = [bz.de_casteljau(C, i / 100000) for i in range(100001)]
        poly = sum(bz.dist(a, b) for a, b in zip(pts, pts[1:]))
        self.assertAlmostEqual(bezier_length(C), poly, places=6)

    def test_circle_circumference(self):
        c = NURBSCurve.circle((0.0, 0.0), 3.0)
        self.assertAlmostEqual(nurbs_length(c), 2 * math.pi * 3.0, places=9)

    def test_param_at_length_on_circle(self):
        c = NURBSCurve.circle((0.0, 0.0), 1.0)
        for frac in (0.1, 0.25, 0.6, 0.9):
            u = param_at_length(c, 2 * math.pi * frac)
            p = c.point(u)
            ang = math.atan2(p[1], p[0]) % (2 * math.pi)
            self.assertAlmostEqual(ang, 2 * math.pi * frac, places=8)

    def test_nurbs_closest_point(self):
        c = NURBSCurve.circle((0.0, 0.0), 2.0)
        u, p, d = nurbs_closest_point(c, (3.0, 4.0))
        self.assertAlmostEqual(d, 3.0, places=10)
        self.assertAlmostEqual(p[0], 1.2, places=9)
        self.assertAlmostEqual(p[1], 1.6, places=9)


class TestSVG(unittest.TestCase):
    def test_parse_absolute_and_relative(self):
        a = svg.parse_path("M10 10 L20 10 C25 10 30 15 30 20 Q30 30 20 30 Z")
        b = svg.parse_path("m10 10 l10 0 c5 0 10 5 10 10 q0 10 -10 10 z")
        self.assertEqual(a, b)
        self.assertEqual([len(s) for s in a[0]], [2, 4, 3, 2])

    def test_smooth_commands_and_implicit_lineto(self):
        segs = svg.parse_path("M0 0 C0 10 10 10 10 0 S20 -10 20 0 M5 5 10 5 10 10 H0 V0")
        self.assertEqual(segs[0][1][1], (10.0, -10.0))
        self.assertEqual(len(segs[1]), 4)
        self.assertEqual(segs[1][-1], [(0.0, 10.0), (0.0, 0.0)])

    def test_roundtrip(self):
        segs = [[(0.0, 0.0), (1.5, 2.0), (3.0, 0.0)], [(3.0, 0.0), (4.0, 1.0), (5.0, 1.0), (6.0, 0.0)]]
        self.assertEqual(svg.parse_path(svg.to_path(segs))[0], segs)

    def test_arc_rejected(self):
        with self.assertRaises(ValueError):
            svg.parse_path("M0 0 A5 5 0 0 1 10 0")


if __name__ == "__main__":
    unittest.main()
