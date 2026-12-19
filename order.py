"""order.py -- painting order with a wet-paint constraint.

Greedy nearest-neighbour tour over curves (each may be painted in either direction), except that a curve
may not be painted while any curve within `wet_mm` (centreline distance; bead 10 mm + gap) was painted
less than `wet_s` seconds ago: the brush would drag through wet paint. Time advances with a per-curve
estimate (contact + vertical + travel at the 35 % slider) plus a dip every `curves_per_dip` curves or
`contact_mm_per_dip` of contact, so "ago" means robot time, not tour position.

If every nearby candidate is wet, the tour jumps to the nearest dry one (that is where the time goes).
"""
import numpy as np
from scipy.spatial import cKDTree

V_CONTACT, V_TRAVEL, V_VERT = 35.0, 35.0, 28.0     # mm/s at the 35 % slider (measured, challenge01)
DIP_S = 31.0                                        # pot routine + pot trips (measured)


def curve_time(L, gap, hop, lift):
    h = hop if gap <= 60.0 else lift
    return L / V_CONTACT + 2 * h / V_VERT + gap / V_TRAVEL + 0.4


def order_wet(polys, start_xy, wet_s=300.0, wet_mm=12.0, curves_per_dip=7, contact_mm_per_dip=250.0,
              hop=30.0, lift=70.0):
    n = len(polys)
    ends = np.vstack([np.array([p[0], p[-1]]) for p in polys])
    L = np.array([np.linalg.norm(np.diff(p, axis=0), axis=1).sum() for p in polys])
    tree = cKDTree(ends)
    used = np.zeros(n, bool)
    t_done = np.full(n, -np.inf)          # robot time each curve was painted
    cur = np.asarray(start_xy, float)
    t = 0.0
    order, rev, jumps, waits = [], [], 0, 0
    in_cycle, contact = 0, 0.0
    vtrees = {}

    def vt(i):
        if i not in vtrees:
            vtrees[i] = cKDTree(polys[i])
        return vtrees[i]

    recent = []                            # indices painted within wet_s
    while len(order) < n:
        recent = [i for i in recent if t - t_done[i] < wet_s]
        rv_pts = np.vstack([polys[i] for i in recent]) if recent else None
        rv_tree = cKDTree(rv_pts) if rv_pts is not None else None
        pick = None
        k = 16
        while pick is None:
            kk = min(k, 2 * n)
            dd, ii = tree.query(cur, k=kk)
            for d, j in zip(np.atleast_1d(dd), np.atleast_1d(ii)):
                c = j // 2
                if used[c]:
                    continue
                if rv_tree is not None:
                    dmin, _ = rv_tree.query(polys[c], k=1)
                    if dmin.min() < wet_mm:
                        continue
                pick = (j, d)
                break
            if pick is None:
                if kk >= 2 * n:
                    # everything left is wet: wait until the oldest recent curve dries
                    waits += 1
                    t = min(t_done[i] for i in recent) + wet_s + 1e-3
                    recent = [i for i in recent if t - t_done[i] < wet_s]
                    rv_pts = np.vstack([polys[i] for i in recent]) if recent else None
                    rv_tree = cKDTree(rv_pts) if rv_pts is not None else None
                    k = 16
                    continue
                k *= 4
        j, d = pick
        c = j // 2
        if d > 60.0:
            jumps += 1
        if in_cycle >= curves_per_dip or contact + L[c] > contact_mm_per_dip:
            t += DIP_S
            in_cycle, contact = 0, 0.0
        t += curve_time(L[c], d, hop, lift)
        used[c] = True
        t_done[c] = t
        recent.append(c)
        order.append(c)
        rev.append(j % 2 == 1)
        in_cycle += 1
        contact += L[c]
        cur = ends[j ^ 1]
    return np.array(order), np.array(rev), dict(robot_s=t, jumps_gt60mm=jumps, waits=waits)


def wet_violations(polys, order, rev, wet_s=300.0, wet_mm=12.0, curves_per_dip=7, contact_mm_per_dip=250.0,
                   hop=30.0, lift=70.0):
    """Count curves painted within wet_mm of a curve painted < wet_s earlier (for any given order)."""
    P = [polys[i][::-1] if r else polys[i] for i, r in zip(order, rev)]
    t, times, viol = 0.0, [], 0
    in_cycle, contact, prev_end = 0, 0.0, None
    trees = [cKDTree(p) for p in P]
    for k, p in enumerate(P):
        Lk = np.linalg.norm(np.diff(p, axis=0), axis=1).sum()
        gap = 0.0 if prev_end is None else float(np.linalg.norm(p[0] - prev_end))
        if in_cycle >= curves_per_dip or contact + Lk > contact_mm_per_dip:
            t += DIP_S
            in_cycle, contact = 0, 0.0
        t += curve_time(Lk, gap, hop, lift)
        for m in range(k - 1, -1, -1):
            if t - times[m] >= wet_s:
                break
            if trees[m].query(p, k=1)[0].min() < wet_mm:
                viol += 1
                break
        times.append(t)
        in_cycle += 1
        contact += Lk
        prev_end = p[-1]
    return viol, t
