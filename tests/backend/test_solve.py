from __future__ import annotations

import numpy as np
import pytest

from pool.backend.engine.reference.solve import evaluate, first_positive_root

TOLERANCE = 1e-09


def numpy_first_positive(coefficients, lower: float = 0.0) -> float | None:
    roots = np.roots(coefficients)
    positive = [float(r.real) for r in roots if abs(r.imag) < 1e-09 and r.real > lower]
    return min(positive) if positive else None


def test_it_never_misses_a_root_in_the_range_a_shot_produces():
    rng = np.random.default_rng(3)
    worst = 0.0
    for _ in range(5000):
        roots = np.sort(10 ** rng.uniform(-4, np.log10(60), 4))
        obtained = first_positive_root(list(np.poly(roots)))
        assert obtained is not None, f"lost the root of {roots}"
        worst = max(worst, abs(obtained - roots[0]) / roots[0])
    assert worst < 1e-08, f"maximum relative error {worst:.2e}"


@pytest.mark.parametrize("gap", [0.01, 0.001, 0.0001, 1e-05, 1e-06, 1e-07])
def test_two_roots_almost_on_top_of_each_other_are_found(gap):
    obtained = first_positive_root(list(np.poly([0.5, 0.5 + gap, 3.0, 30.0])))
    assert obtained == pytest.approx(0.5, abs=1e-06)


def test_matches_numpy_on_random_quartics():
    rng = np.random.default_rng(0)
    worst = 0.0
    for _ in range(5000):
        coefficients = list(rng.normal(0, 1, 5))
        mine = first_positive_root(coefficients)
        theirs = numpy_first_positive(coefficients)
        assert (mine is None) == (theirs is None), f"diverged at {coefficients}"
        if mine is not None:
            worst = max(worst, abs(mine - theirs) / max(abs(theirs), 1e-12))
    assert worst < TOLERANCE, f"maximum relative error {worst:.2e}"


def test_matches_numpy_when_the_degree_drops():
    rng = np.random.default_rng(2)
    for _ in range(5000):
        degree = int(rng.integers(1, 5))
        coefficients = [0.0] * (4 - degree) + list(rng.normal(0, 1, degree + 1))
        mine = first_positive_root(coefficients)
        theirs = numpy_first_positive(coefficients)
        assert (mine is None) == (theirs is None)
        if mine is not None:
            assert mine == pytest.approx(theirs, rel=TOLERANCE)


def test_the_answer_is_actually_a_root():
    rng = np.random.default_rng(5)
    for _ in range(5000):
        coefficients = list(rng.normal(0, 1, 5))
        root = first_positive_root(coefficients)
        if root is None:
            continue
        scale = max(abs(c) for c in coefficients) * max(1.0, abs(root)) ** 4
        assert abs(evaluate(coefficients, root)) < 1e-09 * scale


def test_nothing_crosses_zero_before_the_answer():
    rng = np.random.default_rng(6)
    for _ in range(2000):
        coefficients = list(rng.normal(0, 1, 5))
        root = first_positive_root(coefficients)
        if root is None or root <= 0:
            continue
        start = evaluate(coefficients, 0.0)
        if start == 0.0:
            continue
        for t in np.linspace(1e-06, root * 0.999, 40):
            assert (evaluate(coefficients, t) > 0) == (start > 0), (
                f"the polynomial had already crossed zero before {root}"
            )


def test_the_lower_bound_skips_a_root_that_was_just_resolved():
    coefficients = list(np.poly([0.5, 1.5, 2.5, 3.5]))
    assert first_positive_root(coefficients) == pytest.approx(0.5)
    assert first_positive_root(coefficients, lower=1.0) == pytest.approx(1.5)
    assert first_positive_root(coefficients, lower=4.0) is None


def test_the_upper_bound_stops_the_search_early():
    coefficients = list(np.poly([2.0, 5.0]))
    assert first_positive_root([0.0, 0.0, *coefficients], upper=10.0) == pytest.approx(2.0)
    assert first_positive_root([0.0, 0.0, *coefficients], upper=1.0) is None


def test_a_polynomial_with_no_real_root_returns_none():
    assert first_positive_root([1.0, 0.0, 3.0, 0.0, 2.0]) is None


def test_only_negative_roots_returns_none():
    assert first_positive_root(list(np.poly([-1.0, -2.0, -3.0, -4.0]))) is None


def test_an_all_zero_polynomial_returns_none():
    assert first_positive_root([0.0, 0.0, 0.0, 0.0, 0.0]) is None


def test_a_constant_polynomial_returns_none():
    assert first_positive_root([0.0, 0.0, 0.0, 0.0, 3.0]) is None


def test_a_double_root_is_found():
    root = first_positive_root(list(np.poly([1.5, 1.5, -2.0, -3.0])))
    assert root == pytest.approx(1.5, abs=1e-06)


@pytest.mark.parametrize("scale", [1e-08, 0.0001, 1.0, 10000.0, 100000000.0])
def test_multiplying_the_polynomial_does_not_move_the_root(scale):
    coefficients = [c * scale for c in np.poly([0.7, 1.3, 2.1, 4.2])]
    assert first_positive_root(coefficients) == pytest.approx(0.7, rel=1e-08)


@pytest.mark.parametrize("magnitude", [1e-06, 0.0001, 0.01, 1.0])
def test_roots_of_very_different_magnitudes_are_found(magnitude):
    roots = [magnitude, magnitude * 10, magnitude * 100, magnitude * 1000]
    obtained = first_positive_root(list(np.poly(roots)))
    assert obtained == pytest.approx(magnitude, rel=1e-08)
