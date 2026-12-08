# nurbs-curve-lab

Bezier and NURBS curve geometry from first principles, in pure Python with zero dependencies.

![Demo: exact NURBS circle with line intersections, a noisy spiral fitted with cubic Beziers, and Bezier clipping intersections](docs/demo.svg)

Parametric curves are the backbone of vector graphics, fonts, CAD and motion paths. Most code that touches them treats the math as a black box inside a big library. This project implements the core toolkit directly, the way it is described in Piegl and Tiller's *The NURBS Book* and the classic graphics papers, and then checks every identity it can **exactly**, using `fractions.Fraction` instead of floating point tolerances.

## What it does

**Bezier curves** (`nurbs_lab.bezier`)
* de Casteljau evaluation, subdivision, sub segment extraction, hodographs, degree elevation
* rational Bezier curves through homogeneous coordinates
* a Bernstein root finder that isolates roots with the variation diminishing property (one sign change in the coefficients means exactly one root) and refines them by bisection
* exact tight bounding boxes, adaptive flattening with a guaranteed tolerance, and a **globally** correct closest point query: the stationarity condition (B(t) minus q)·B'(t) = 0 is built as a Bernstein polynomial of degree 2n minus 1 with the product rule and solved, so it never gets stuck in a local minimum

**NURBS curves** (`nurbs_lab.NURBSCurve`)
* knot span search, Cox de Boor basis functions, de Boor evaluation in homogeneous space
* derivatives of any order for rational curves (quotient rule), curvature, exact derivative curves for polynomial splines
* Boehm knot insertion and refinement
* knot removal, solved from both ends toward the middle with the leftover equation acting as the exactness check
* decomposition into rational Bezier pieces
* **degree elevation** done properly: decompose, elevate each piece, reassemble, then remove every knot copy the original continuity allows, so a knot of multiplicity s ends up with multiplicity s+1 (not full multiplicity)
* split, reverse, affine transform, exact circles and arcs, global interpolation through points

**Intersection** (`nurbs_lab.intersect`)
* line against curve: signed distance to the line is itself a Bernstein polynomial, so this is pure root finding
* curve against curve: **Bezier clipping** with fat lines (Sederberg and Nishita 1990), generalized to rational curves, with subdivision when clipping stalls (tangencies, clusters of hits) and Newton polishing at the end
* NURBS against NURBS: decomposition plus bounding box culling, then the clipper

**Fitting** (`nurbs_lab.fit`)
* Schneider's algorithm for fitting G1 continuous cubic Beziers to digitized points (pen strokes, traced outlines), with least squares control point placement, Newton reparameterization and splitting at the worst point

**Measurement and SVG** (`nurbs_lab.measure`, `nurbs_lab.svg`)
* arc length by adaptive Gauss Legendre quadrature (per knot span, because the speed is only piecewise smooth), inverse arc length (the parameter at a given distance), closest point on a NURBS curve
* an SVG path parser for M, L, H, V, C, S, Q, T, Z (absolute and relative, implicit repeats) and a path writer

## Running it

Requires Python 3.8 or newer. Nothing to install.

```
git clone https://github.com/MohammadHossinzehi/nurbs-curve-lab
cd nurbs-curve-lab
python -m unittest           # 57 tests, about 8 seconds
python -m nurbs_lab demo docs/demo.svg
```

Command line tools work on SVG path strings:

```
$ python -m nurbs_lab length "M0 0 C 0 100 100 100 100 0"
segments: 1
length:   200

$ python -m nurbs_lab bbox "M0 0 C 0 100 100 100 100 0"
min: 0 0
max: 100 75

$ python -m nurbs_lab intersect "M0 0 C 0 100 100 100 100 0" "M0 50 L100 50"
A[0] t=0.211324865405  B[0] t=0.115099820540  at (11.50998205, 50)
A[0] t=0.788675134595  B[0] t=0.884900179460  at (88.49001795, 50)

$ python -m nurbs_lab fit stroke.csv --error 0.05      # x,y per line
M0 0 C0.1487 0.3115 0.4732 0.938 0.667 1.237 C2.4493 3.9866 ...
# 30 points fitted with 4 cubic segments, max deviation 0.03431

$ python -m nurbs_lab flatten "M0 0 Q 50 100 100 0" --tol 1
```

And as a library:

```python
from fractions import Fraction as F
from nurbs_lab import NURBSCurve, nurbs_nurbs, nurbs_length, fit_curve

circle = NURBSCurve.circle((0.0, 0.0), 5.0)
line = NURBSCurve.from_bezier([(-10.0, 3.0), (10.0, 3.0)])
print(nurbs_nurbs(circle, line))        # two hits at (+/-4, 3)
print(nurbs_length(circle))             # 31.4159265358...

# exact arithmetic: insert a knot, elevate the degree, and nothing moves
c = NURBSCurve(2, [(F(0), F(0)), (F(1), F(2)), (F(3), F(1)), (F(4), F(3))],
               [0, 0, 0, F(1, 2), 1, 1, 1], [1, F(2), 1, 1])
e = c.insert_knot(F(1, 3)).elevate_degree()
assert all(c.point(F(k, 10)) == e.point(F(k, 10)) for k in range(11))
```

## Design notes

**Exact arithmetic as a test oracle.** Evaluation, subdivision, knot insertion and removal, decomposition and degree elevation only ever add, subtract, multiply and divide. Constants such as i/(n+1) are created as Fractions when the input is exact (`bezier.ratio`). That means the tests can say "inserting a knot does not change the curve" with `assertEqual`, not `assertAlmostEqual`, which is a far stronger check: an off by one in a knot index cannot hide inside a 1e-9 tolerance. Degree elevation, the trickiest algorithm here, is verified exactly on random rational curves with repeated knots, including the textbook control point count.

**Independent oracles everywhere else.** de Boor is compared to an explicit basis function sum, de Casteljau to the Bernstein formula, the root finder to polynomials built from known roots, bounding boxes and closest points to dense sampling, curve intersections to brute force polyline intersection (polynomial and rational, degrees 1 to 6), arc length to a 100k segment polyline and to 2πr, and circle/circle hits to the closed form answer.

**Rational Bezier clipping.** The textbook fat line clip assumes the distance function is a polynomial. For a rational curve it is sum(w_i e_i B_i) / sum(w_i B_i); since the denominator is positive, "distance ≥ dmin" holds exactly where the polynomial with coefficients w_i (e_i minus dmin) is nonnegative, and the convex hull argument applies to that. Both band edges are handled that way and intersected. The band is also padded by a tiny amount, because a line has a zero width fat line and round off would otherwise clip away hits that sit exactly on an endpoint (a bug the tests caught).

**Fitting tweaks.** Schneider only tries Newton reparameterization when the first fit is already within 4x the tolerance. Here it is always tried and stopped as soon as it stops helping, and end tangents come from the quadratic through the first three points (second order accurate) instead of a plain difference, so points that really come from a single cubic are fitted by a single cubic.

**Known limits.** Intersection is planar only. Overlapping (coincident) curves have infinitely many intersections; the clipper's step budget bounds the work and returns samples of the overlap. SVG elliptical arcs are rejected rather than approximated.

## Layout

```
nurbs_lab/
  bezier.py      Bezier primitives, Bernstein roots, bbox, flatten, closest point
  bspline.py     NURBSCurve: evaluation, derivatives, knot insertion/removal,
                 decomposition, degree elevation, constructors
  intersect.py   line/curve, Bezier clipping, NURBS/NURBS
  fit.py         Schneider curve fitting
  measure.py     arc length, inverse arc length, NURBS closest point
  svg.py         SVG path parsing and writing
  cli.py         command line interface and demo figure
tests/           57 unittest cases, no third party packages
```

## References

* L. Piegl and W. Tiller, *The NURBS Book*, 2nd ed., Springer, 1997
* T. W. Sederberg and T. Nishita, "Curve intersection using Bézier clipping", Computer Aided Design 22(9), 1990
* P. J. Schneider, "An Algorithm for Automatically Fitting Digitized Curves", Graphics Gems, 1990
* G. Farin, *Curves and Surfaces for CAGD*, 5th ed., 2002

## License

MIT
