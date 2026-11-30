"""Read-only loading and geometry for the saved nonrelativistic contour grid."""
import hashlib

import numpy as np


def load_contour_data(base_path, domain_path, extension_path, temperature):
    base = np.load(base_path, allow_pickle=True).item()
    domain = np.load(domain_path, allow_pickle=True).item()
    extension = np.load(extension_path, allow_pickle=True).item()
    assert base["all_targets_successful"] and extension["complete"]
    assert base["hydrodynamic_model"] == "nonrelativistic_isobaric"
    assert base["closure"] == "adiabatic"
    assert np.array_equal(base["T_0plus_values_MeV"], [temperature])
    assert base["calibration"] == domain["calibration"]
    assert extension["identity"]["base_sha256"] == hashlib.sha256(base_path.read_bytes()).hexdigest()
    assert np.all(base["numerical_outward_success_grid"])
    grid = tuple(np.asarray(base[key], dtype=float)[..., 0] for key in (
        "nB_0minus_over_n0_grid", "T_0minus_MeV_grid", "numerical_outward_u_0minus_m_s_grid"))
    assert all(np.all(np.isfinite(array)) for array in grid)
    rays = [extension["rays"][i] for i in range(grid[0].shape[0])]
    assert all(row["success"] and row["inner"]["speed"] < 50 and
               row["lower"]["speed"] < 5000 < row["upper"]["speed"] for row in rays)
    fields = ("nB_0minus_over_n0", "T_0minus_MeV", "speed")
    body = tuple(np.column_stack(([row["inner"][field] for row in rays], array))
                 for field, array in zip(fields, grid))
    outer = tuple(np.array([[row[end][field] for end in ("lower", "upper")] for row in rays])
                  for field in fields)
    return dict(body=body, outer=outer, calibration=base["calibration"],
                model=base["hydrodynamic_model"], transform=domain["transform"],
                boundary=domain["boundary_diagnostics"]["semi_analytic"],
                base_points=grid[0].size, extra_points=sum(len(row["accepted"]) for row in rays))


def boundary_curve(records, transform, samples):
    ordered = sorted(records, key=lambda row: row["theta_rad"])
    nodes = np.array([row["theta_rad"] for row in ordered])
    theta = np.linspace(nodes[0], nodes[-1], samples)
    rho = np.interp(theta, nodes, [row["rho"] for row in ordered])
    return (transform["density_origin_over_n0"] + transform["density_scale_over_n0"] * rho * np.cos(theta),
            transform["temperature_scale_MeV"] * rho * np.sin(theta))


def label_positions(contours, temperature_targets):
    positions = []
    for level, curves in zip(contours.levels, contours.allsegs):
        curves = [curve for curve in curves if len(curve) >= 2]
        if not curves:
            continue
        curve = max(curves, key=len)
        order = np.argsort(curve[:, 1])
        temperature = float(np.clip(temperature_targets[float(level)], curve[:, 1].min(), curve[:, 1].max()))
        density = float(np.interp(temperature, curve[order, 1], curve[order, 0]))
        positions.append((density, temperature))
    return positions
