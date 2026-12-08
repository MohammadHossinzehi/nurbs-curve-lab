"""nurbs_lab: Bezier and NURBS curve geometry from first principles, zero dependencies."""

from . import bezier, svg
from .bspline import NURBSCurve
from .fit import fit_curve, fit_error, to_nurbs
from .intersect import bezier_bezier, line_bezier, nurbs_nurbs
from .measure import bezier_length, nurbs_closest_point, nurbs_length, param_at_length

__all__ = [
    "NURBSCurve", "bezier", "svg", "fit_curve", "fit_error", "to_nurbs",
    "bezier_bezier", "line_bezier", "nurbs_nurbs", "bezier_length",
    "nurbs_length", "param_at_length", "nurbs_closest_point",
]
__version__ = "0.1.0"
