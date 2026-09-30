"""Numba kernels of the optimized engine: event search, collision resolution and motion."""

from __future__ import annotations

import math

import numpy as np
from numba import njit, prange

STOPPED, SLIDING, ROLLING = (0, 1, 2)
CUE_STRIKE, BALL_BALL, BALL_CUSHION, BALL_POCKET, SLIDE_TO_ROLL, ROLL_TO_STOP = (
    0,
    1,
    2,
    3,
    4,
    5,
)
DEGENERATE = 1e-14
EPS = 2.220446049250313e-16
ROLLING_SPEED_FRACTION = 5.0 / 7.0
NO_PARTNER = -1


@njit(cache=True, inline="always")
def _ev(a0, a1, a2, a3, a4, deg, x):
    if deg == 4:
        return (((a0 * x + a1) * x + a2) * x + a3) * x + a4
    if deg == 3:
        return ((a0 * x + a1) * x + a2) * x + a3
    if deg == 2:
        return (a0 * x + a1) * x + a2
    return a0 * x + a1


@njit(cache=True)
def _quadratic(a, b, c, out):
    discriminant = b * b - 4.0 * a * c
    tolerance = 8.0 * EPS * max(b * b, abs(4.0 * a * c))
    if discriminant < -tolerance:
        return 0
    root = math.sqrt(max(discriminant, 0.0))
    sign = b if b != 0.0 else 1.0
    q = -0.5 * (b + math.copysign(root, sign))
    if q == 0.0:
        out[0] = 0.0
        return 1
    first, second = (q / a, c / q)
    out[0] = min(first, second)
    out[1] = max(first, second)
    return 2


@njit(cache=True)
def _cubic(a, b, c, d, out):
    b, c, d = (b / a, c / a, d / a)
    shift = b / 3.0
    p = c - b * b / 3.0
    q = 2.0 * b * b * b / 27.0 - b * c / 3.0 + d
    if abs(p) < 1e-300:
        out[0] = math.copysign(abs(q) ** (1.0 / 3.0), -q) - shift
        return 1
    discriminant = (q / 2.0) ** 2 + (p / 3.0) ** 3
    if discriminant > 0.0:
        root = math.sqrt(discriminant)
        left, right = (-q / 2.0 + root, -q / 2.0 - root)
        u = math.copysign(abs(left) ** (1.0 / 3.0), left)
        v = math.copysign(abs(right) ** (1.0 / 3.0), right)
        out[0] = u + v - shift
        return 1
    radius = 2.0 * math.sqrt(-p / 3.0)
    phi = math.acos(max(-1.0, min(1.0, 3.0 * q / (p * radius))))
    for k in range(3):
        out[k] = radius * math.cos((phi - 2.0 * math.pi * k) / 3.0) - shift
    for i in range(2):
        for j in range(2 - i):
            if out[j] > out[j + 1]:
                out[j], out[j + 1] = (out[j + 1], out[j])
    return 3


@njit(cache=True)
def _real_roots(b0, b1, b2, b3, deg, out):
    scale = 0.0
    if deg >= 0:
        scale = max(scale, abs(b0))
    if deg >= 1:
        scale = max(scale, abs(b1))
    if deg >= 2:
        scale = max(scale, abs(b2))
    if deg >= 3:
        scale = max(scale, abs(b3))
    if scale == 0.0:
        return 0
    limit = scale * DEGENERATE
    while deg > 0 and abs(b0) <= limit:
        b0, b1, b2, b3 = (b1, b2, b3, 0.0)
        deg -= 1
    if deg <= 0:
        return 0
    if deg == 1:
        out[0] = -b1 / b0
        return 1
    if deg == 2:
        return _quadratic(b0, b1, b2, out)
    return _cubic(b0, b1, b2, b3, out)


@njit(cache=True)
def _root_in(a0, a1, a2, a3, a4, deg, d0, d1, d2, d3, ddeg, start, end):
    low = _ev(a0, a1, a2, a3, a4, deg, start)
    high = _ev(a0, a1, a2, a3, a4, deg, end)
    if low == 0.0:
        return start
    if high == 0.0:
        return end
    if (low > 0.0) == (high > 0.0):
        return np.nan
    x = 0.5 * (start + end)
    for _ in range(80):
        value = _ev(a0, a1, a2, a3, a4, deg, x)
        if (value > 0.0) == (low > 0.0):
            start = x
        else:
            end = x
        slope = _ev(d0, d1, d2, d3, 0.0, ddeg, x)
        candidate = x - value / slope if slope != 0.0 else np.inf
        if not start < candidate < end:
            candidate = 0.5 * (start + end)
        if candidate == x or abs(end - start) <= EPS * max(abs(x), 1e-300):
            return candidate
        x = candidate
    return x


@njit(cache=True)
def first_positive_root(c0, c1, c2, c3, c4, lower, upper, turning):
    a0, a1, a2, a3, a4 = (c0, c1, c2, c3, c4)
    scale = max(max(max(abs(a0), abs(a1)), max(abs(a2), abs(a3))), abs(a4))
    if scale == 0.0:
        return np.inf
    limit = scale * DEGENERATE
    deg = 4
    while deg > 0 and abs(a0) <= limit:
        a0, a1, a2, a3, a4 = (a1, a2, a3, a4, 0.0)
        deg -= 1
    if deg <= 0:
        return np.inf
    if deg == 4:
        d0, d1, d2, d3, ddeg = (4.0 * a0, 3.0 * a1, 2.0 * a2, a3, 3)
    elif deg == 3:
        d0, d1, d2, d3, ddeg = (3.0 * a0, 2.0 * a1, a2, 0.0, 2)
    elif deg == 2:
        d0, d1, d2, d3, ddeg = (2.0 * a0, a1, 0.0, 0.0, 1)
    else:
        d0, d1, d2, d3, ddeg = (a0, 0.0, 0.0, 0.0, 0)
    if upper == np.inf:
        bound = abs(a1 / a0)
        if deg >= 2:
            bound = max(bound, abs(a2 / a0))
        if deg >= 3:
            bound = max(bound, abs(a3 / a0))
        if deg >= 4:
            bound = max(bound, abs(a4 / a0))
        upper = 1.0 + bound
    if upper <= lower:
        return np.inf
    found = _real_roots(d0, d1, d2, d3, ddeg, turning)
    kept = 0
    for i in range(found):
        if lower < turning[i] < upper:
            turning[kept] = turning[i]
            kept += 1
    for i in range(kept):
        for j in range(kept - 1 - i):
            if turning[j] > turning[j + 1]:
                turning[j], turning[j + 1] = (turning[j + 1], turning[j])
    start = lower
    for i in range(kept + 1):
        end = turning[i] if i < kept else upper
        root = _root_in(a0, a1, a2, a3, a4, deg, d0, d1, d2, d3, ddeg, start, end)
        if not np.isnan(root) and root > lower:
            return root
        start = end
    return np.inf


@njit(cache=True, inline="always")
def _decel(mode, sliding, rolling):
    return sliding if mode == SLIDING else rolling


@njit(cache=True, inline="always")
def _horizon(mode, speed, roll_at, sliding, rolling):
    if mode == STOPPED:
        return np.inf
    if mode == SLIDING:
        return max(speed - roll_at, 0.0) / sliding
    return speed / rolling if speed > 0.0 else 0.0


@njit(cache=True, inline="always")
def _time_for_distance(speed, decel, distance):
    if speed <= 0.0 or distance < 0.0:
        return np.nan
    inside = 1.0 - 2.0 * decel * distance / (speed * speed)
    if inside < 0.0:
        return np.nan
    return speed * (1.0 - math.sqrt(inside)) / decel


@njit(cache=True, inline="always")
def _less(t, k, b, o, ax, sd, bt, bk, bb, bo, bax, bsd):
    if t != bt:
        return t < bt
    if k != bk:
        return k < bk
    if b != bb:
        return b < bb
    if o != bo:
        return o < bo
    if ax != bax:
        return ax < bax
    return sd < bsd


@njit(cache=True, inline="always")
def _mouth_at(mouths, axis, side, along):
    for m in range(mouths.shape[0]):
        if (
            int(mouths[m, 0]) == axis
            and int(mouths[m, 1]) == side
            and (abs(along - mouths[m, 2]) <= mouths[m, 3])
        ):
            return m
    return -1


@njit(cache=True)
def _advance_all(px, py, vx, vy, mode, on_table, n, dt, sliding, rolling):
    if dt <= 0.0:
        return
    for i in range(n):
        if not on_table[i] or mode[i] == STOPPED:
            continue
        speed = np.hypot(vx[i], vy[i])
        if speed <= 0.0:
            vx[i] = 0.0
            vy[i] = 0.0
            continue
        decel = _decel(mode[i], sliding, rolling)
        step = min(dt, speed / decel)
        dirx, diry = (vx[i] / speed, vy[i] / speed)
        travelled = speed * step - 0.5 * decel * step * step
        remaining = max(speed - decel * step, 0.0)
        px[i] += dirx * travelled
        py[i] += diry * travelled
        vx[i] = dirx * remaining
        vy[i] = diry * remaining


@njit(cache=True, inline="always")
def _record(
    ev_t,
    ev_kind,
    ev_a,
    ev_b,
    ev_n,
    ev_pos,
    ev_vel,
    ev_mode,
    ev_on,
    slot,
    t,
    kind,
    a,
    b,
    px,
    py,
    vx,
    vy,
    mode,
    on_table,
):
    ev_t[slot] = t
    ev_kind[slot] = kind
    ev_a[slot] = a
    ev_b[slot] = b
    ev_n[slot] = 1 if b < 0 else 2
    ev_pos[slot, 0, 0] = px[a]
    ev_pos[slot, 0, 1] = py[a]
    ev_vel[slot, 0, 0] = vx[a]
    ev_vel[slot, 0, 1] = vy[a]
    ev_mode[slot, 0] = mode[a]
    ev_on[slot, 0] = on_table[a]
    if b >= 0:
        ev_pos[slot, 1, 0] = px[b]
        ev_pos[slot, 1, 1] = py[b]
        ev_vel[slot, 1, 0] = vx[b]
        ev_vel[slot, 1, 1] = vy[b]
        ev_mode[slot, 1] = mode[b]
        ev_on[slot, 1] = on_table[b]


@njit(cache=True)
def find_next_event(
    px,
    py,
    vx,
    vy,
    mode,
    roll_at,
    on_table,
    n,
    x_min,
    y_min,
    x_max,
    y_max,
    sliding,
    rolling,
    radius,
    resting,
    mouths,
    turning,
):
    best_t = np.inf
    best_kind = 127
    best_ball = -1
    best_other = -1
    best_axis = -1
    best_side = -1
    best_mouth = -1
    for i in range(n):
        if not on_table[i] or mode[i] == STOPPED:
            continue
        si = np.hypot(vx[i], vy[i])
        dirx = vx[i] / si if si != 0.0 else 0.0
        diry = vy[i] / si if si != 0.0 else 0.0
        di = _decel(mode[i], sliding, rolling)
        reach = si * si / (2.0 * di) if si > 0.0 else 0.0
        for axis in range(2):
            step = dirx if axis == 0 else diry
            if step == 0.0:
                continue
            side = 1 if step > 0.0 else 0
            if axis == 0:
                wall = x_max if side == 1 else x_min
                distance = (wall - px[i]) / step
            else:
                wall = y_max if side == 1 else y_min
                distance = (wall - py[i]) / step
            if distance < 0.0:
                along = py[i] if axis == 0 else px[i]
                mouth = _mouth_at(mouths, axis, side, along)
                kind = BALL_CUSHION if mouth < 0 else BALL_POCKET
                if _less(
                    0.0,
                    kind,
                    i,
                    NO_PARTNER,
                    axis,
                    side,
                    best_t,
                    best_kind,
                    best_ball,
                    best_other,
                    best_axis,
                    best_side,
                ):
                    best_t, best_kind, best_ball = (0.0, kind, i)
                    best_other, best_axis, best_side = (NO_PARTNER, axis, side)
                    best_mouth = mouth
                continue
            if distance > reach:
                continue
            t = _time_for_distance(si, di, distance)
            if np.isnan(t):
                continue
            if axis == 0:
                along = py[i] + diry * distance
            else:
                along = px[i] + dirx * distance
            mouth = _mouth_at(mouths, axis, side, along)
            kind = BALL_CUSHION if mouth < 0 else BALL_POCKET
            if _less(
                t,
                kind,
                i,
                NO_PARTNER,
                axis,
                side,
                best_t,
                best_kind,
                best_ball,
                best_other,
                best_axis,
                best_side,
            ):
                best_t, best_kind, best_ball = (t, kind, i)
                best_other, best_axis, best_side = (NO_PARTNER, axis, side)
                best_mouth = mouth
        if mode[i] == SLIDING:
            t = max(si - roll_at[i], 0.0) / sliding
            if _less(
                t,
                SLIDE_TO_ROLL,
                i,
                NO_PARTNER,
                0,
                0,
                best_t,
                best_kind,
                best_ball,
                best_other,
                best_axis,
                best_side,
            ):
                best_t, best_kind, best_ball = (t, SLIDE_TO_ROLL, i)
                best_other, best_axis, best_side = (NO_PARTNER, 0, 0)
                best_mouth = -1
        t = si / di if si > 0.0 else 0.0
        if _less(
            t,
            ROLL_TO_STOP,
            i,
            NO_PARTNER,
            0,
            0,
            best_t,
            best_kind,
            best_ball,
            best_other,
            best_axis,
            best_side,
        ):
            best_t, best_kind, best_ball = (t, ROLL_TO_STOP, i)
            best_other, best_axis, best_side = (NO_PARTNER, 0, 0)
            best_mouth = -1
    limit = best_t
    for i in range(n):
        if not on_table[i]:
            continue
        si = np.hypot(vx[i], vy[i])
        hi = _horizon(mode[i], si, roll_at[i], sliding, rolling)
        di = _decel(mode[i], sliding, rolling)
        dix = vx[i] / si if si != 0.0 else 0.0
        diy = vy[i] / si if si != 0.0 else 0.0
        for j in range(i + 1, n):
            if not on_table[j]:
                continue
            if mode[i] == STOPPED and mode[j] == STOPPED:
                continue
            sj = np.hypot(vx[j], vy[j])
            reach = min(min(hi, _horizon(mode[j], sj, roll_at[j], sliding, rolling)), limit)
            if reach <= 0.0:
                continue
            dj = _decel(mode[j], sliding, rolling)
            djx = vx[j] / sj if sj != 0.0 else 0.0
            djy = vy[j] / sj if sj != 0.0 else 0.0
            ax = 0.5 * (dix * di - djx * dj)
            ay = 0.5 * (diy * di - djy * dj)
            bx, by = (vx[j] - vx[i], vy[j] - vy[i])
            cx, cy = (px[j] - px[i], py[j] - py[i])
            diameter = 2.0 * radius
            c0 = ax * ax + ay * ay
            c1 = 2.0 * (ax * bx + ay * by)
            c2 = bx * bx + by * by + 2.0 * (ax * cx + ay * cy)
            c3 = 2.0 * (bx * cx + by * cy)
            c4 = cx * cx + cy * cy - diameter * diameter
            if c4 <= 0.0:
                t = 0.0 if -c3 / (4.0 * radius) > resting else np.inf
            else:
                t = first_positive_root(c0, c1, c2, c3, c4, 0.0, reach, turning)
            if t != np.inf and _less(
                t,
                BALL_BALL,
                i,
                j,
                0,
                0,
                best_t,
                best_kind,
                best_ball,
                best_other,
                best_axis,
                best_side,
            ):
                best_t, best_kind, best_ball = (t, BALL_BALL, i)
                best_other, best_axis, best_side = (j, 0, 0)
                best_mouth = -1
    return (best_t, best_kind, best_ball, best_other, best_axis, best_side, best_mouth)


@njit(cache=True)
def apply_event(
    px,
    py,
    vx,
    vy,
    mode,
    roll_at,
    on_table,
    n,
    dt,
    kind,
    a,
    b,
    axis,
    side,
    mouth,
    x_min,
    y_min,
    x_max,
    y_max,
    sliding,
    rolling,
    mass,
    ball_restitution,
    cushion_restitution,
    resting,
    mouths,
):
    _advance_all(px, py, vx, vy, mode, on_table, n, dt, sliding, rolling)
    if kind == BALL_BALL:
        offx, offy = (px[b] - px[a], py[b] - py[a])
        distance = np.hypot(offx, offy)
        if distance == 0.0:
            return
        nx, ny = (offx / distance, offy / distance)
        approach = (vx[a] - vx[b]) * nx + (vy[a] - vy[b]) * ny
        if approach <= 0.0:
            return
        bounce = ball_restitution if approach > resting else 0.0
        impulse = (1.0 + bounce) * approach / (1.0 / mass + 1.0 / mass)
        vx[a] -= impulse / mass * nx
        vy[a] -= impulse / mass * ny
        vx[b] += impulse / mass * nx
        vy[b] += impulse / mass * ny
        for k in (a, b):
            sk = np.hypot(vx[k], vy[k])
            if sk > 0.0:
                mode[k] = SLIDING
                roll_at[k] = sk * ROLLING_SPEED_FRACTION
            else:
                vx[k] = 0.0
                vy[k] = 0.0
                mode[k] = STOPPED
                roll_at[k] = 0.0
    elif kind == BALL_POCKET:
        px[a] = mouths[mouth, 4]
        py[a] = mouths[mouth, 5]
        vx[a] = 0.0
        vy[a] = 0.0
        mode[a] = STOPPED
        roll_at[a] = 0.0
        on_table[a] = False
    elif kind == ROLL_TO_STOP:
        vx[a] = 0.0
        vy[a] = 0.0
        mode[a] = STOPPED
        roll_at[a] = 0.0
    elif kind == SLIDE_TO_ROLL:
        mode[a] = ROLLING
        roll_at[a] = 0.0
    else:
        if axis == 0:
            px[a] = x_max if side == 1 else x_min
            vx[a] = -vx[a] * cushion_restitution
        else:
            py[a] = y_max if side == 1 else y_min
            vy[a] = -vy[a] * cushion_restitution
        if np.hypot(vx[a], vy[a]) <= resting:
            vx[a] = 0.0
            vy[a] = 0.0
            mode[a] = STOPPED
            roll_at[a] = 0.0


@njit(cache=True)
def simulate_table(
    px,
    py,
    vx,
    vy,
    mode,
    roll_at,
    on_table,
    n,
    angle,
    intensity,
    x_min,
    y_min,
    x_max,
    y_max,
    sliding,
    rolling,
    radius,
    mass,
    ball_restitution,
    cushion_restitution,
    resting,
    max_cue_speed,
    cue_exponent,
    time_limit,
    event_limit,
    mouths,
    ev_t,
    ev_kind,
    ev_a,
    ev_b,
    ev_n,
    ev_pos,
    ev_vel,
    ev_mode,
    ev_on,
    turning,
):
    capacity = ev_t.shape[0]
    speed = 0.0 if intensity <= 0.0 else max_cue_speed * intensity**cue_exponent
    if speed <= 0.0 or not on_table[0]:
        return (0, 0.0, False, False)
    vx[0] = math.cos(angle) * speed
    vy[0] = math.sin(angle) * speed
    mode[0] = SLIDING
    roll_at[0] = speed * ROLLING_SPEED_FRACTION
    _record(
        ev_t,
        ev_kind,
        ev_a,
        ev_b,
        ev_n,
        ev_pos,
        ev_vel,
        ev_mode,
        ev_on,
        0,
        0.0,
        CUE_STRIKE,
        0,
        NO_PARTNER,
        px,
        py,
        vx,
        vy,
        mode,
        on_table,
    )
    count = 1
    clock = 0.0
    truncated = False
    hit_limit = True
    while count < capacity and count < event_limit:
        best_t, kind, a, b, axis, side, mouth = find_next_event(
            px,
            py,
            vx,
            vy,
            mode,
            roll_at,
            on_table,
            n,
            x_min,
            y_min,
            x_max,
            y_max,
            sliding,
            rolling,
            radius,
            resting,
            mouths,
            turning,
        )
        if best_t == np.inf:
            hit_limit = False
            break
        if clock + best_t > time_limit:
            _advance_all(px, py, vx, vy, mode, on_table, n, time_limit - clock, sliding, rolling)
            clock = time_limit
            truncated = True
            hit_limit = False
            break
        apply_event(
            px,
            py,
            vx,
            vy,
            mode,
            roll_at,
            on_table,
            n,
            best_t,
            kind,
            a,
            b,
            axis,
            side,
            mouth,
            x_min,
            y_min,
            x_max,
            y_max,
            sliding,
            rolling,
            mass,
            ball_restitution,
            cushion_restitution,
            resting,
            mouths,
        )
        clock += best_t
        _record(
            ev_t,
            ev_kind,
            ev_a,
            ev_b,
            ev_n,
            ev_pos,
            ev_vel,
            ev_mode,
            ev_on,
            count,
            clock,
            kind,
            a,
            b,
            px,
            py,
            vx,
            vy,
            mode,
            on_table,
        )
        count += 1
    overflow = count >= capacity and count < event_limit
    if hit_limit and count >= event_limit:
        truncated = True
    if truncated:
        for i in range(n):
            if mode[i] != STOPPED:
                vx[i] = 0.0
                vy[i] = 0.0
                mode[i] = STOPPED
                roll_at[i] = 0.0
                if count >= capacity:
                    overflow = True
                    break
                _record(
                    ev_t,
                    ev_kind,
                    ev_a,
                    ev_b,
                    ev_n,
                    ev_pos,
                    ev_vel,
                    ev_mode,
                    ev_on,
                    count,
                    clock,
                    ROLL_TO_STOP,
                    i,
                    NO_PARTNER,
                    px,
                    py,
                    vx,
                    vy,
                    mode,
                    on_table,
                )
                count += 1
    return (count, clock, truncated, overflow)


@njit(cache=True, parallel=True)
def simulate_batch(
    position,
    velocity,
    mode,
    on_table,
    angle,
    intensity,
    x_min,
    y_min,
    x_max,
    y_max,
    sliding,
    rolling,
    radius,
    mass,
    ball_restitution,
    cushion_restitution,
    resting,
    max_cue_speed,
    cue_exponent,
    time_limit,
    event_limit,
    mouths,
    ev_t,
    ev_kind,
    ev_a,
    ev_b,
    ev_n,
    ev_pos,
    ev_vel,
    ev_mode,
    ev_on,
    counts,
    clocks,
    truncated,
    overflow,
):
    batch, n = mode.shape
    for b in prange(batch):
        px = position[b, :, 0].copy()
        py = position[b, :, 1].copy()
        vx = velocity[b, :, 0].copy()
        vy = velocity[b, :, 1].copy()
        table_mode = mode[b].copy()
        table_on = on_table[b].copy()
        roll_at = np.zeros(n, dtype=np.float64)
        turning = np.empty(3, dtype=np.float64)
        count, clock, was_truncated, was_over = simulate_table(
            px,
            py,
            vx,
            vy,
            table_mode,
            roll_at,
            table_on,
            n,
            angle[b],
            intensity[b],
            x_min,
            y_min,
            x_max,
            y_max,
            sliding,
            rolling,
            radius,
            mass,
            ball_restitution,
            cushion_restitution,
            resting,
            max_cue_speed,
            cue_exponent,
            time_limit,
            event_limit,
            mouths,
            ev_t[b],
            ev_kind[b],
            ev_a[b],
            ev_b[b],
            ev_n[b],
            ev_pos[b],
            ev_vel[b],
            ev_mode[b],
            ev_on[b],
            turning,
        )
        counts[b] = count
        clocks[b] = clock
        truncated[b] = was_truncated
        overflow[b] = was_over
        position[b, :, 0] = px
        position[b, :, 1] = py
        velocity[b, :, 0] = vx
        velocity[b, :, 1] = vy
        mode[b] = table_mode
        on_table[b] = table_on
