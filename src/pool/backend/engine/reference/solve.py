"""Robust root finding for the polynomials that give event times (up to quartics)."""

from __future__ import annotations

import math

DEGENERATE = 1e-14
_EPS = 2.220446049250313e-16


def first_positive_root(
    coefficients: list[float], *, lower: float = 0.0, upper: float | None = None
) -> float | None:
    polynomial = _trim(coefficients)
    if len(polynomial) <= 1:
        return None
    limit = upper if upper is not None else _cauchy_bound(polynomial)
    if limit <= lower:
        return None
    for start, end in _monotonic_intervals(polynomial, lower, limit):
        root = _root_in(polynomial, start, end)
        if root is not None and root > lower:
            return root
    return None


def evaluate(polynomial: list[float], x: float) -> float:
    value = 0.0
    for coefficient in polynomial:
        value = value * x + coefficient
    return value


def _derivative(polynomial: list[float]) -> list[float]:
    degree = len(polynomial) - 1
    return [coefficient * (degree - k) for k, coefficient in enumerate(polynomial[:-1])]


def _trim(coefficients: list[float]) -> list[float]:
    scale = max((abs(c) for c in coefficients), default=0.0)
    if scale == 0.0:
        return []
    limit = scale * DEGENERATE
    index = 0
    while index < len(coefficients) - 1 and abs(coefficients[index]) <= limit:
        index += 1
    return list(coefficients[index:])


def _cauchy_bound(polynomial: list[float]) -> float:
    leading = polynomial[0]
    return 1.0 + max(abs(c / leading) for c in polynomial[1:])


def _monotonic_intervals(polynomial: list[float], lower: float, upper: float):
    turning = [root for root in _real_roots(_derivative(polynomial)) if lower < root < upper]
    edges = [lower, *sorted(turning), upper]
    return zip(edges, edges[1:])


def _root_in(polynomial: list[float], start: float, end: float) -> float | None:
    low, high = (evaluate(polynomial, start), evaluate(polynomial, end))
    if low == 0.0:
        return start
    if high == 0.0:
        return end
    if (low > 0.0) == (high > 0.0):
        return None
    derivative = _derivative(polynomial)
    x = 0.5 * (start + end)
    for _ in range(80):
        value = evaluate(polynomial, x)
        if (value > 0.0) == (low > 0.0):
            start = x
        else:
            end = x
        slope = evaluate(derivative, x)
        step = value / slope if slope != 0.0 else math.inf
        candidate = x - step
        if not start < candidate < end:
            candidate = 0.5 * (start + end)
        if candidate == x or abs(end - start) <= _EPS * max(abs(x), 1e-300):
            return candidate
        x = candidate
    return x


def _real_roots(polynomial: list[float]) -> list[float]:
    polynomial = _trim(polynomial)
    if len(polynomial) <= 1:
        return []
    if len(polynomial) == 2:
        return [-polynomial[1] / polynomial[0]]
    if len(polynomial) == 3:
        return _quadratic(*polynomial)
    return _cubic(*polynomial)


def _quadratic(a: float, b: float, c: float) -> list[float]:
    discriminant = b * b - 4.0 * a * c
    tolerance = 8.0 * _EPS * max(b * b, abs(4.0 * a * c))
    if discriminant < -tolerance:
        return []
    root = math.sqrt(max(discriminant, 0.0))
    q = -0.5 * (b + math.copysign(root, b or 1.0))
    if q == 0.0:
        return [0.0]
    return sorted([q / a, c / q])


def _cubic(a: float, b: float, c: float, d: float) -> list[float]:
    b, c, d = (b / a, c / a, d / a)
    shift = b / 3.0
    p = c - b * b / 3.0
    q = 2.0 * b * b * b / 27.0 - b * c / 3.0 + d
    if abs(p) < 1e-300:
        return [math.copysign(abs(q) ** (1 / 3), -q) - shift]
    discriminant = (q / 2.0) ** 2 + (p / 3.0) ** 3
    if discriminant > 0.0:
        root = math.sqrt(discriminant)
        u = math.copysign(abs(-q / 2.0 + root) ** (1 / 3), -q / 2.0 + root)
        v = math.copysign(abs(-q / 2.0 - root) ** (1 / 3), -q / 2.0 - root)
        return [u + v - shift]
    radius = 2.0 * math.sqrt(-p / 3.0)
    phi = math.acos(max(-1.0, min(1.0, 3.0 * q / (p * radius))))
    return sorted(radius * math.cos((phi - 2.0 * math.pi * k) / 3.0) - shift for k in range(3))
