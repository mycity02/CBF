"""Regression checks for the fixed-geometry 2-D projection."""
from itertools import combinations

import numpy as np
import pytest

from bmt.runtime_assurance import qp


LOWER = np.array([-6.0, -0.3])
UPPER = np.array([3.0, 0.3])
TOL = 1e-7


def row(a, b, lower, kind="road"):
    return qp.LinearConstraint([a, b], lower, "test", kind)


def scalar_projection(reference, weights, rows):
    """Independent scalar enumeration in the original candidate order."""
    scale = 1 / np.sqrt(weights)
    shifted = [(r.coefficients * scale, r.lower - r.coefficients @ reference) for r in rows]
    offsets = [np.zeros(2)]
    for normal, rhs in shifted:
        if normal @ normal > 1e-14:
            offsets.append(normal * rhs / (normal @ normal))
    for (a, x), (b, y) in combinations(shifted, 2):
        matrix = np.stack([a, b])
        if abs(np.linalg.det(matrix)) > 1e-12:
            offsets.append(np.linalg.solve(matrix, [x, y]))
    controls = (reference + scale * d for d in offsets)
    feasible = (u for u in controls if all(r.residual(u) >= -TOL for r in rows))
    return min(feasible, key=lambda u: np.sum(weights * (u - reference) ** 2), default=None)


@pytest.mark.parametrize("weights", [np.ones(2), np.array([1., 40.])])
@pytest.mark.parametrize("extra", [
    [],
    [row(0, 0, 0), row(1, 1, 1), row(2, 2, 2), row(1, 1 + 1e-13, 1)],
    [row(1, 0, 1), row(-1, 0, -1), row(0, 1, 0)],
    [row(1, 0, 2), row(-1, 0, 0)],
    [row(1, i / 40, -1 + i / 80) for i in range(36)],
])
def test_reuse_matches_scalar_edges_corners_and_degenerate_sets(weights, extra):
    rows = extra + qp._box_constraints(LOWER, UPPER)
    projector = qp._Projection2D(rows, weights, TOL)
    for ref in ([0., 0.], [1., -1.], [4., 0.9], [-7., -0.1], [3. + TOL / 2, 0.]):
        ref = np.array(ref)
        expected = scalar_projection(ref, weights, rows)
        actual = projector.project(ref)
        if expected is None:
            assert actual is None
        else:
            np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)
            assert all(r.residual(actual) >= -TOL for r in rows)


@pytest.mark.parametrize("precondition", [False, True])
def test_fallback_reuses_one_geometry_and_preserves_control(monkeypatch, precondition):
    args = dict(reference=np.array([1., 0.2]), weights=np.array([1., 40.]),
                constraints=[row(0, -1, 0), row(0.01, 1, 0.2, "vehicle")],
                lower_bounds=LOWER, upper_bounds=UPPER, precondition=precondition,
                fallback_iterations=20)
    calls = []
    original = qp._Projection2D.project

    def observe(self, reference):
        calls.append(self)
        return original(self, reference)

    monkeypatch.setattr(qp._Projection2D, "project", observe)
    actual = qp.solve_prioritized_projection(**args)
    assert len(calls) >= 20
    assert all(plan is calls[-1] for plan in calls[-20:])
    assert not actual.hard_feasible and actual.mandatory_feasible
    assert actual.fallback_mode == "relaxed_vehicle"

    def scalar(self, reference):
        rows = [row(*n, b) for n, b in zip(self.rows, self.lower)]
        return scalar_projection(reference, self.weights, rows)

    monkeypatch.setattr(qp._Projection2D, "project", scalar)
    expected = qp.solve_prioritized_projection(**args)
    np.testing.assert_allclose(actual.control, expected.control, rtol=0, atol=1e-12)
    assert actual.max_violation == pytest.approx(expected.max_violation)
