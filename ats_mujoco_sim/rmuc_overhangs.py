"""Collision generation from audited vertical layers, never navigation input.

No positive cavity-fill threshold has been proved for the complete wheel/body
assembly. Consequently g_box is zero: even low lips retain their air layer.
"""

from __future__ import annotations

import numpy as np


def _box_geometry(bounds, bottom, top, b, c):
    normal = np.array([-b, -c, 1.])
    normal /= np.linalg.norm(normal)
    tx = np.array([1., 0., b])
    tx /= np.linalg.norm(tx)
    ty = np.cross(normal, tx)
    rotation = np.column_stack([tx, ty, normal])
    x0, x1, y0, y1 = bounds
    cx, cy = (x0+x1)/2, (y0+y1)/2
    corners = np.array([[x-cx, y-cy, b*(x-cx)+c*(y-cy)]
                        for x in (x0, x1) for y in (y0, y1)])
    half = np.max(np.abs(corners @ rotation), axis=0)
    half[2] = (top-bottom) * normal[2] / 2
    return rotation, half


def partition_layers(cells, width, step, bottom_error=.003, top_error=.005):
    """Recursively tile occupied samples; never bridge holes in a cluster.

    Each leaf has parallel lower/upper fitted planes. Nonparallel or curved
    surfaces split until both error bounds hold. Single-cell leaves remain
    explicit, rather than silently dropping complex boundaries.

    A non-rectangular cluster whose single plane already meets both bounds
    passes that plane to its tiles. Independently refitted tiles would leave
    sub-millimetre steps at every shared edge, a seam the official continuous
    deck does not have; inherited tiles stay coplanar within the same bounds.
    """
    cells = np.asarray(cells, dtype=float)
    if cells.ndim != 2 or cells.shape[1] < 4 or not np.isfinite(cells[:, :4]).all():
        raise ValueError('expected finite column/floor/bottom/top records')
    if np.any(cells[:, 3] <= cells[:, 2]) or np.any(cells[:, 2] <= cells[:, 1]):
        raise ValueError('invalid layer ordering')
    ids = cells[:, 0].astype(int)
    if len(np.unique(ids)) != len(ids):
        raise ValueError('duplicate columns')
    cols, rows = ids % width, ids // width
    output = []

    def split(indices, plane=None):
        cc, rr = cols[indices], rows[indices]
        x0, x1, y0, y1 = cc.min(), cc.max(), rr.min(), rr.max()
        x, y = (cc + .5) * step, (rr + .5) * step
        cx, cy = (x0 + x1 + 1) * step / 2, (y0 + y1 + 1) * step / 2
        design = np.c_[np.ones(len(indices)), x - cx, y - cy]
        bottom = cells[indices, 2]
        if plane is None:
            fit = np.linalg.lstsq(design, bottom, rcond=None)[0]
        else:
            # plane = (bottom at origin, slope_x, slope_y, top at origin)
            fit = np.array([plane[0] + plane[1]*cx + plane[2]*cy, plane[1], plane[2]])
        residual = bottom - design @ fit
        # Both surfaces use the same normal; varying thickness triggers a split.
        top_offsets = cells[indices, 3] - design[:, 1:] @ fit[1:]
        if plane is None:
            top = (top_offsets.min() + top_offsets.max()) / 2
        else:
            top = plane[3] + plane[1]*cx + plane[2]*cy
        be = float(np.max(np.abs(residual)))
        te = float(np.max(np.abs(top_offsets - top)))
        # Thick, steep boxes can project far beyond their audited rectangle.
        # Split them; at a single sample use a vertical-sided column instead.
        # This prevents a neighbouring steep roof from shadowing valid air.
        bounds = [x0*step, (x1+1)*step, y0*step, (y1+1)*step]
        rotation, half = _box_geometry(bounds, fit[0], top, *fit[1:])
        xy_radius = np.abs(rotation[:2]) @ half
        overreach = np.max(xy_radius - [(x1-x0+1)*step/2, (y1-y0+1)*step/2])
        within = be <= bottom_error and te <= top_error and overreach < step / 8
        if len(indices) == 1 and not (plane is not None and within):
            fit = np.array([bottom[0], 0., 0.])
            top = cells[indices[0], 3]
            be = te = overreach = 0.
            within = True
        full = len(indices) == (x1 - x0 + 1) * (y1 - y0 + 1)
        if full and within:
            output.append(dict(bounds_xy=[float(x0 * step), float((x1 + 1) * step),
                                          float(y0 * step), float((y1 + 1) * step)],
                               center_xy=[float(cx), float(cy)], bottom_z=float(fit[0]),
                               top_z=float(top), slope_x=float(fit[1]),
                               slope_y=float(fit[2]), cells=len(indices),
                               bottom_error_m=be, top_error_m=te))
            return
        if not within:
            plane = None
        elif plane is None:
            plane = (fit[0] - fit[1]*cx - fit[2]*cy, fit[1], fit[2], top - fit[1]*cx - fit[2]*cy)
        if x1 - x0 >= y1 - y0:
            left = cc <= (x0 + x1) // 2
        else:
            left = rr <= (y0 + y1) // 2
        for selection in (indices[left], indices[~left]):
            if len(selection):
                split(selection, plane)

    if not len(cells):
        return output
    # Partition each continuous surface on its own, so a spatial bisection of
    # the whole field never cuts a planar deck before its single plane is tried.
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    lookup = {int(i): k for k, i in enumerate(ids)}
    pairs = [(k, lookup[int(i) + offset]) for offset in (1, width) for k, i in enumerate(ids)
             if int(i) + offset in lookup and (offset == width or cols[k] + 1 < width)]
    a, b = (np.array(v, dtype=int) for v in zip(*pairs)) if pairs else (np.zeros(0, int),) * 2
    joined = ((np.abs(cells[a, 2] - cells[b, 2]) <= bottom_error)
              & (np.abs(cells[a, 3] - cells[b, 3]) <= top_error))
    graph = coo_matrix((np.ones(joined.sum()), (a[joined], b[joined])), shape=(len(ids),) * 2)
    _, labels = connected_components(graph, directed=False)
    for label in np.unique(labels):
        split(np.flatnonzero(labels == label))
    return output


def perimeter_xml(bounds_xy, floor_z, height=2.4, thickness=0.05):
    """Rule-book 4.1 steel barrier around the battlefield, outside its edge.

    The official STL ends at the battlefield boundary with no barrier, so
    without it the robot could leave the scene and LiDAR would see no wall.
    The top edge sits ``height`` above the battlefield floor.
    """
    top = floor_z + height
    geoms = [f'  <geom name="perimeter_barrier_{name}" type="box" '
             f'pos="{(a+b)/2:.6f} {(c+d)/2:.6f} {top/2:.6f}" '
             f'size="{(b-a)/2:.6f} {(d-c)/2:.6f} {top/2:.6f}" rgba="0.05 0.05 0.05 1" '
             'contype="1" conaffinity="1" friction="1.2 0.08 0.02" group="0"/>'
             for name, (a, b, c, d) in perimeter_walls(bounds_xy, thickness).items()]
    return ('<body name="rmuc_2027_perimeter_barrier">\n' + '\n'.join(geoms) + '\n</body>\n')


def perimeter_walls(bounds_xy, thickness=0.05):
    """Footprints (x0, x1, y0, y1) of the four walls just outside the edge."""
    x0, x1, y0, y1 = bounds_xy
    t = thickness
    return {'south': (x0 - t, x1 + t, y0 - t, y0), 'north': (x0 - t, x1 + t, y1, y1 + t),
            'west': (x0 - t, x0, y0, y1), 'east': (x1, x1 + t, y0, y1)}


def perimeter_triangles(bounds_xy, floor_z, height=2.4, thickness=0.05):
    """Outward-facing triangles of the same walls, from z=0 to the top edge."""
    top = floor_z + height
    triangles = []
    for a, b, c, d in perimeter_walls(bounds_xy, thickness).values():
        v = np.array([[x, y, z] for z in (0., top) for y in (c, d) for x in (a, b)])
        # Corner index = 4*z + 2*y + x; each quad is wound counter-clockwise from outside.
        for q in ((0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)):
            triangles += [v[[q[0], q[1], q[2]]], v[[q[0], q[2], q[3]]]]
    return np.array(triangles)


def roof_xml(plates):
    """Two-axis tilted boxes; quat uses MuJoCo's w,x,y,z convention."""
    from scipy.spatial.transform import Rotation

    geoms = []
    for index, plate in enumerate(plates):
        b, c = plate['slope_x'], plate['slope_y']
        rotation, half = _box_geometry(plate['bounds_xy'], plate['bottom_z'], plate['top_z'], b, c)
        cx, cy = plate['center_xy']
        mid = (plate['bottom_z'] + plate['top_z']) / 2
        # Sub-micron seam closure avoids a floating-point no-hit at the exact
        # shared edge of two boxes (e.g. the D1 probe y=1.500000).
        half[:2] += 1.e-7
        quat = Rotation.from_matrix(rotation).as_quat()[[3, 0, 1, 2]]
        values = lambda a: ' '.join(f'{v:.9f}' for v in a)
        geoms.append(f'  <geom name="audited_roof_{index}" type="box" '
                     f'pos="{values([cx, cy, mid])}" quat="{values(quat)}" '
                     f'size="{values(half)}" rgba="0.2 0.4 0.9 0.35" '
                     'contype="1" conaffinity="1" friction="1.2 0.08 0.02" group="3"/>')
    return ('<!-- Generated from official-mesh audit; do not edit. -->\n'
            '<body name="rmuc_2027_tunnel_roofs">\n' + '\n'.join(geoms) + '\n</body>\n')
