"""Read-only contour geometry helpers; plot styling lives in notebook cells."""
import numpy as np


def comparison_band_polygon(first, second, transform, angle_tolerance):
    """Join actual contour polylines only over their shared ray coverage."""
    origin = np.array([transform["density_origin_over_n0"], 0.0])
    scale = np.array([transform["density_scale_over_n0"], transform["temperature_scale_MeV"]])
    paths = []
    for vertices in (first, second):
        vertices = np.asarray(vertices, dtype=float)
        if len(vertices) < 2 or not np.all(np.isfinite(vertices)):
            return None
        normalized = (vertices - origin) / scale
        angles = np.arctan2(normalized[:, 1], normalized[:, 0])
        if angles[-1] < angles[0]:
            vertices, angles = vertices[::-1], angles[::-1]
        if np.any(np.diff(angles) < -angle_tolerance):
            raise ValueError("Contour is not monotonic in the internal ray angle")
        paths.append((vertices, angles))
    lower = max(angles[0] for _, angles in paths)
    upper = min(angles[-1] for _, angles in paths)
    if upper - lower <= angle_tolerance:
        return None
    clipped = []
    for vertices, angles in paths:
        def endpoint(angle):
            match = np.flatnonzero(np.abs(angles - angle) <= angle_tolerance)
            if len(match):
                return vertices[match[0]]
            index = np.searchsorted(angles, angle)
            start = (vertices[index - 1] - origin) / scale
            delta = (vertices[index] - vertices[index - 1]) / scale
            direction = np.array([np.cos(angle), np.sin(angle)])
            fraction = ((direction[0] * start[1] - direction[1] * start[0]) /
                        (delta[0] * direction[1] - delta[1] * direction[0]))
            return vertices[index - 1] + fraction * (vertices[index] - vertices[index - 1])
        interior = (angles > lower + angle_tolerance) & (angles < upper - angle_tolerance)
        clipped.append(np.vstack((endpoint(lower), vertices[interior], endpoint(upper))))
    return np.vstack((clipped[0], clipped[1][::-1]))


def segments(payload, method, level):
    """Only connect adjacent resolved rays. Missing crossings split the line."""
    result, current = [], []
    for theta, row in sorted(payload['methods'][method].items()):
        contour = row['contours'][level]
        if contour['status'] == 'resolved':
            point = contour['point']
            current.append((point['nB_0minus_over_n0'], point['T_0minus_MeV']))
        else:
            if len(current) >= 2:
                result.append(np.array(current))
            current = []
    if len(current) >= 2:
        result.append(np.array(current))
    return result


def boundary_segments(payload, method, name):
    result, current = [], []
    for theta, row in sorted(payload['methods'][method].items()):
        boundary = row['boundaries'].get(name)
        if boundary and boundary['resolved']:
            p = boundary['point']
            current.append((p['nB_0minus_over_n0'],p['T_0minus_MeV']))
        else:
            if len(current) >= 2:
                result.append(np.array(current))
            current = []
    if len(current) >= 2:
        result.append(np.array(current))
    return result


def excluded_polygons(payload, method, x_limits, y_limits):
    """Individual model shading, built only from resolved adjacent boundaries."""
    for curve in boundary_segments(payload, method, 'stable_matter'):
        yield np.vstack(([x_limits[0],y_limits[0]],curve))
    for curve in boundary_segments(payload, method, 'composition_ceiling'):
        outer=[]
        for density,temperature in curve[::-1]:
            theta=np.arctan2(temperature/120,(density-1)/4.5)
            rho=min((x_limits[1]-1)/(4.5*max(np.cos(theta),1e-16)),
                    y_limits[1]/(120*max(np.sin(theta),1e-16)))
            outer.append((1+4.5*rho*np.cos(theta),120*rho*np.sin(theta)))
        yield np.vstack((curve,outer))


def label_point(curve, target_temperature, x_limits, y_limits):
    index = int(np.argmin(abs(curve[:,1]-target_temperature)))
    index = min(max(index,1),len(curve)-2) if len(curve)>2 else 0
    before, after = curve[max(0,index-1)], curve[min(len(curve)-1,index+1)]
    delta = (after-before)/np.array([x_limits[1]-x_limits[0],y_limits[1]-y_limits[0]])
    angle = np.degrees(np.arctan2(delta[1],delta[0]))
    if angle > 90:
        angle -= 180
    if angle < -90:
        angle += 180
    return curve[index],angle
