"""court_homography — da imagem da câmera para metros na quadra.

Biblioteca independente do pipeline do SpotAI (só NumPy, OpenCV e SciPy).
Veja libs/homography/README.md.
"""

from .calibration import CalibrationObservations, CalibrationResult, load_calibration, solve_homography
from .camera_guard import CameraGuard
from .court_model import BUILTIN_TEMPLATES, CourtModel, HalfCourtModel, resolve_template
from .evaluate import HoldoutReport, evaluate_holdout
from .point_pairs import FixedHomography, PointPairs, compute_fixed_homography, load_point_pairs
from .projection import court_region, foot_points, pixels_to_meters, points_inside_region, project_points
from .refine import line_pixels, line_residuals_cm, refine_with_lines, sample_court_lines

__version__ = "0.1.0"

__all__ = [
    "BUILTIN_TEMPLATES", "CalibrationObservations", "CalibrationResult", "CameraGuard", "CourtModel",
    "FixedHomography", "HalfCourtModel", "HoldoutReport", "PointPairs",
    "compute_fixed_homography", "court_region", "evaluate_holdout", "foot_points", "line_pixels",
    "line_residuals_cm", "load_calibration", "load_point_pairs", "pixels_to_meters", "points_inside_region",
    "project_points", "refine_with_lines", "resolve_template", "sample_court_lines", "solve_homography",
]
