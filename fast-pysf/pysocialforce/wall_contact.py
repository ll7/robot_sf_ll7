"""Swept disc against static segments, with frictionless normal projection."""

from math import sqrt

import numpy as np
from numba import njit

_CONTACT_EPS = 1e-10
_MAX_CONTACTS_PER_STEP = 8


@njit(cache=True)
def _strip_hit(x, y, dx, dy, end_x, end_y, radius):
    """Intersect the two straight sides of a capsule in segment-local coordinates.

    Returns:
        Entry fraction and outward normal, or infinity if no side is entered.
    """
    length = sqrt(end_x * end_x + end_y * end_y)
    if length == 0:
        return np.inf, 0.0, 0.0
    tx, ty = end_x / length, end_y / length
    nx, ny = -ty, tx
    inward = dx * nx + dy * ny
    if abs(inward) < _CONTACT_EPS:
        return np.inf, 0.0, 0.0
    side = -1.0 if inward > 0 else 1.0
    fraction = (side * radius - (x * nx + y * ny)) / inward
    along = (x + fraction * dx) * tx + (y + fraction * dy) * ty
    if 0 <= along <= length and fraction >= -_CONTACT_EPS:
        return max(0.0, fraction), side * nx, side * ny
    return np.inf, 0.0, 0.0


@njit(cache=True)
def _disc_hit(x, y, dx, dy, step_squared, radius):
    """Intersect the entering side of a disc centered at the origin.

    Returns:
        Entry fraction and outward normal, or infinity if the disc is missed.
    """
    approach = x * dx + y * dy
    if approach >= 0:
        return np.inf, 0.0, 0.0
    offset = x * x + y * y - radius * radius
    discriminant = approach * approach - step_squared * offset
    if discriminant <= 0:
        return np.inf, 0.0, 0.0
    # Stable form of the smaller quadratic root.
    fraction = offset / (-approach + sqrt(discriminant))
    if fraction < -_CONTACT_EPS:
        return np.inf, 0.0, 0.0
    fraction = max(fraction, 0.0)
    return fraction, (x + fraction * dx) / radius, (y + fraction * dy) / radius


@njit(cache=True)
def _first_hit(x, y, dx, dy, walls, radius):
    best, normal_x, normal_y = 1.0, 0.0, 0.0
    step_squared = dx * dx + dy * dy
    for wall in walls:
        ax, ay, bx, by = wall[:4]
        if (
            max(x, x + dx) + radius < min(ax, bx)
            or min(x, x + dx) - radius > max(ax, bx)
            or max(y, y + dy) + radius < min(ay, by)
            or min(y, y + dy) - radius > max(ay, by)
        ):
            continue
        fraction, nx, ny = _strip_hit(x - ax, y - ay, dx, dy, bx - ax, by - ay, radius)
        if fraction < best:
            best, normal_x, normal_y = fraction, nx, ny
        for cx, cy in ((ax, ay), (bx, by)):
            fraction, nx, ny = _disc_hit(x - cx, y - cy, dx, dy, step_squared, radius)
            if fraction < best:
                best, normal_x, normal_y = fraction, nx, ny
    return best, normal_x, normal_y


@njit(cache=True)
def project_wall_step(positions, displacement, velocities, walls, radius):
    """Clip a feasible start's step against every capsule and slide along contacts.

    Displacement and velocities are updated in place. If multiple contacts exhaust
    the iteration limit, keep the already checked travel and clear velocity. A map
    must spawn discs with nonnegative wall clearance before using this integrator.
    """
    if radius <= 0:
        return
    for i in range(len(positions)):
        px, py = positions[i]
        x, y = px, py
        dx, dy = displacement[i]
        vx, vy = velocities[i]
        contacted = False
        for _ in range(_MAX_CONTACTS_PER_STEP):
            if dx * dx + dy * dy < _CONTACT_EPS**2:
                break
            fraction, nx, ny = _first_hit(x, y, dx, dy, walls, radius)
            # Back off along the already checked motion, so rounding stays outside.
            advance = max(0.0, fraction - _CONTACT_EPS) if fraction < 1.0 else 1.0
            x += advance * dx
            y += advance * dy
            if fraction == 1.0:
                break
            contacted = True
            remaining = 1.0 - advance
            inward = min(0.0, dx * nx + dy * ny)
            dx = remaining * (dx - inward * nx)
            dy = remaining * (dy - inward * ny)
            inward_speed = min(0.0, vx * nx + vy * ny)
            vx -= inward_speed * nx
            vy -= inward_speed * ny
        else:
            vx, vy = 0.0, 0.0
        dx, dy = x - px, y - py
        if contacted:
            # Even a clear piecewise slide can hide a corner cut in the chord
            # used by trajectory consumers. Clip the published chord as well.
            fraction, nx, ny = _first_hit(px, py, dx, dy, walls, radius)
            if fraction < 1.0:
                advance = max(0.0, fraction - _CONTACT_EPS)
                dx *= advance
                dy *= advance
                inward_speed = min(0.0, vx * nx + vy * ny)
                vx -= inward_speed * nx
                vy -= inward_speed * ny
        displacement[i, 0], displacement[i, 1] = dx, dy
        velocities[i, 0], velocities[i, 1] = vx, vy
