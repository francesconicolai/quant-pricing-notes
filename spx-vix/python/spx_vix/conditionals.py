"""Finite conditional martingale and log-moment geometry.

Given x and v, a conditional distribution on y must have prescribed
means of y and of y-1-log(y). Its attainable moments form a polygon.
A linear objective is maximized on the upper hull lifted by the values
of the objective. Each triangular face gives at most three atoms.
"""

import numpy as np
from scipy.spatial import ConvexHull, QhullError


def fan(n, center):
    if n < 3 or not 0 <= center < n:
        raise ValueError("Invalid triangulation")
    edges = np.arange(n)
    keep = (edges != center) & ((edges + 1) % n != center)
    a = edges[keep]
    return np.sort(np.column_stack([a, (a + 1) % n, np.full_like(a, center)]), axis=1)


class Polygon:
    def __init__(self, grids, span):
        x, v, y = (np.asarray(a, float) for a in grids)
        if (
            len(y) < 3
            or not np.isfinite(span)
            or span <= 0
            or any(
                g.ndim != 1
                or not len(g)
                or not np.isfinite(g).all()
                or np.any(g <= 0)
                or np.any(np.diff(g) <= 0)
                for g in (x, v, y)
            )
        ):
            raise ValueError("Use positive, strictly increasing support and a positive clock")
        self.y = y
        self.z = y - 1.0 - np.log(y)
        low = np.interp(x, y, self.z)
        high = np.interp(x, y[[0, -1]], self.z[[0, -1]])
        target = (x - 1.0 - np.log(x))[:, None] + 0.5 * span * (v[None, :] / 100.0) ** 2
        self.i, self.j = np.nonzero(
            (target >= low[:, None] - 1e-14)
            & (target <= high[:, None] + 1e-14)
            & (x[:, None] >= y[0])
            & (x[:, None] <= y[-1])
        )
        if not len(self.i):
            raise ValueError("No feasible early state")
        self.x = x[self.i]
        self.v = v[self.j]
        self.b = target[self.i, self.j]
        self.basis = np.column_stack([np.ones(len(y)), y, self.z])

    def faces(self, value):
        """Remove an affine component before computing the upper hull."""
        value = np.asarray(value, float)
        if value.shape != self.y.shape or not np.isfinite(value).all():
            raise ValueError("Invalid terminal score")
        trend = self.basis @ np.linalg.lstsq(self.basis, value, rcond=None)[0]
        height = value - trend
        scale = np.max(np.abs(height))
        if len(value) == 3 or scale <= 1e-13 * max(1.0, np.max(abs(value))):
            return fan(len(value), 0)
        points = np.column_stack([self.y, self.z, height / scale])
        try:
            hull = ConvexHull(points)
        except QhullError:
            # This only chooses candidate faces. Every dual inequality
            # is subsequently checked at the original unperturbed values.
            hull = ConvexHull(points, qhull_options="QJ")
        top = hull.equations[:, 2] > 0
        return np.sort(hull.simplices[top], axis=1)

    def locate(self, faces, rows=None):
        """Locate each early state in the triangulated conditional moment polygon."""
        x, b = (self.x, self.b) if rows is None else (self.x[rows], self.b[rows])
        y, z = self.y, self.z
        i, j, k = faces.T
        if not len(i) or (i >= j).any() or (j >= k).any():
            raise ArithmeticError("Degenerate conditional face")
        width = y[k] - y[i]
        slope = (z[k] - z[i]) / width
        height = z[i] + slope * (y[j] - y[i]) - z[j]
        if (height <= 0).any():
            raise ArithmeticError("Unresolved terminal spacing")
        chosen = np.empty(len(x), int)
        weights = np.empty((len(x), 3))
        for start in range(0, len(x), 512):
            sl = slice(start, start + 512)
            t = x[sl, None] - y[i]
            middle = (z[i] + slope * t - b[sl, None]) / height
            right = (t - middle * (y[j] - y[i])) / width
            left = 1.0 - middle - right
            best = np.minimum(np.minimum(left, middle), right).argmax(axis=1)
            pair = (np.arange(len(best)), best)
            chosen[sl] = best
            weights[sl] = np.column_stack((left[pair], middle[pair], right[pair]))
        if not np.isfinite(weights).all() or weights.min() < -1e-7:
            raise ArithmeticError(f"Lost a conditional state ({weights.min():.3g})")
        np.maximum(weights, 0, out=weights)
        weights /= weights.sum(1)[:, None]
        ids = faces[chosen]
        for point, targets in ((y, x), (z, b)):
            if np.max(abs((weights * point[ids]).sum(1) - targets)) > 2e-10:
                raise ArithmeticError("Barycentric moment drift")
        return ids, weights, chosen

    def oracle(self, value):
        """Produce feasible columns and separately bound every feasible column from above.

        For each upper-hull triangle use its affine interpolant as a
        super-replication in cash, y and log y. Lift the plane by the
        largest shortfall at any stored y. The minimum of affine upper
        bounds is an upper bound even if the hull selection was imperfect.
        """
        y, z = self.y, self.z
        value = np.asarray(value, float)
        faces = self.faces(value)
        ids, weights, owner = self.locate(faces)
        i, j, k = faces.T
        width = y[k] - y[i]
        slope = (z[k] - z[i]) / width
        h = z[i] + slope * (y[j] - y[i]) - z[j]
        m = (value[k] - value[i]) / width
        q = (value[i] + m * (y[j] - y[i]) - value[j]) / h
        a = m - q * slope
        c = value[i] - a * y[i] - q * z[i]
        planes = np.column_stack([c, a, q])
        values = planes @ self.basis.T
        # Use a roundoff allowance based on the absolute terms. These
        # certificates are numerical, not exact interval arithmetic.
        slack = 32 * np.finfo(float).eps * (1 + np.abs(planes) @ np.abs(self.basis).T)
        gap = (value - values + slack).max(axis=1)
        # Only the chosen plane for each state is needed for certification.
        p = planes[owner]
        target = np.column_stack([np.ones(len(owner)), self.x, self.b])
        upper = (p * target).sum(1) + np.maximum(0, gap[owner])
        upper += 32 * np.finfo(float).eps * (1 + (abs(p) * abs(target)).sum(1))
        valid = (weights * value[ids]).sum(1)
        if not np.isfinite(upper).all() or np.min(upper - valid) < -1e-7:
            raise ArithmeticError("Conditional dual certificate failed")
        return ids, weights, np.maximum(upper, valid)
